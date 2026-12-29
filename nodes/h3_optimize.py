"""Validated MiniMax H3 optimization profile for NVIDIA V100 / SM70."""
import logging
import torch
from ..memory.native_dynamic_vbar import NativeDynamicVBARPolicy, CONTROLLER_KEY
from ..quantization.weight_profile import WINDOWED_VIDEO_PROFILES, FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE, W6A8_PROFILE, WEIGHT_PROFILE_OPTION_KEY, detect_h3_weight_profile
from ..memory.phase_model_release import PriorStageDynamicModelReleaser, install_load_phase_guard, mark_phase_managed
from ..attention.flash_attention import V100FlashAttention
from ..quantization.h3_mixed_precision import H3V100MixedPrecision, PROJECTION_WEIGHT_REUSE_OPTION_KEY
from ..memory.h3_prefetch_guard import H3RuntimePrefetchGuard
from ..attention.sol_attention import MODE_FLASH
from ..core.tokenwise_chunking import H3TokenwiseMLPChunking
from ..attention.sol_adaptive_policy import POLICY_KEY as ADAPTIVE_POLICY_KEY
from ..cache.h3_easycache import patch_model_for_h3_easycache
from ..memory.runtime_memory import install_runtime_memory_policy, patch_model_for_runtime_memory_lifecycle
SOURCE_MODEL_FINGERPRINT_KEY = 'v100_h3_source_model_fingerprint'
FLASH_MIN_TOKENS = 1024
EASYCACHE_QUALITY_VIDEO_THRESHOLD = 0.15
EASYCACHE_QUALITY_VIDEO_FRAME_P95_THRESHOLD = 0.18
EASYCACHE_QUALITY_AUDIO_THRESHOLD = 0.1
EASYCACHE_SPEED_VIDEO_THRESHOLD = 0.2
EASYCACHE_SPEED_VIDEO_FRAME_P95_THRESHOLD = 0.25
EASYCACHE_SPEED_AUDIO_THRESHOLD = 0.2
MLP_CHUNK_TOKENS = 640
CACHE_TRIM_THRESHOLD_MIB = 2048
FP16_PROJECTION_PATHS = (('attn', 'qkv_proj'), ('attn', 'out_proj'), ('mlp', 'fc1'), ('mlp', 'fc2'))

def _diffusion_model(model):
    try:
        return model.get_model_object('diffusion_model')
    except Exception:
        return None

def _is_h3(diffusion_model, *, image=False):
    model_type = type(diffusion_model)
    expected_type = 'MiniMaxH3ImageModel' if image else 'MiniMaxH3Model'
    if hasattr(diffusion_model, 'audio_patch_proj') == image:
        return False
    if not (model_type.__module__ == 'comfy.ldm.minimax.model' and model_type.__name__ == expected_type and (getattr(diffusion_model, 'hidden_size', None) == 5376) and hasattr(diffusion_model, 'token_refiner') and hasattr(diffusion_model, 'rope') and hasattr(diffusion_model, 'video_patch_proj')):
        return False
    blocks = getattr(diffusion_model, 'blocks', None)
    if not blocks or len(blocks) != 50:
        return False
    for block in blocks:
        attention = getattr(block, 'attn', None)
        if not (attention is not None and getattr(attention, 'head_dim', None) == 128 and (getattr(attention, 'heads', None) == 56) and all((hasattr(attention, name) for name in ('qkv_proj', 'q_norm', 'k_norm', 'out_proj', 'heads')))):
            return False
    return True

def _source_model_fingerprint(model, weight_profile=None):
    """Stable across optimization clones, different across LoRA patch sets."""
    clone_base_uuid = getattr(model, 'clone_base_uuid', None)
    patches_uuid = getattr(model, 'patches_uuid', None)
    return (str(clone_base_uuid) if clone_base_uuid is not None else f'id:{id(model)}', str(patches_uuid) if patches_uuid is not None else 'unpatched', str(weight_profile) if weight_profile is not None else 'unknown-weight-profile')

def _force_dynamic_projection_casts(model):
    """Force compressed projections into the validated compute-precision path."""
    patched = model.clone()
    for index in range(50):
        for owner, projection in FP16_PROJECTION_PATHS:
            patched.add_object_patch(f'diffusion_model.blocks.{index}.{owner}.{projection}.comfy_force_cast_weights', True)
    return patched

def _require_dynamic_model(model):
    """Reject legacy patchers before installing DynamicVRAM-only policies."""
    is_dynamic = getattr(model, 'is_dynamic', None)
    if not callable(is_dynamic) or not bool(is_dynamic()):
        raise RuntimeError(
            'H3 V100 requires a ComfyUI DynamicVRAM ModelPatcher for this MODEL. '
            'The supplied model reports is_dynamic()=False. Check the startup log for '
            '"DynamicVRAM support detected and enabled", use a compatible ComfyUI/'
            'comfy-aimdo installation and model loader, remove --disable-dynamic-vram '
            'and --lowvram, then restart and reload the model. --disable-cuda-malloc '
            'is independent and may remain enabled on V100. Do not bypass this check.'
        )

def _require_wddm_dual_allocator():
    """Require Comfy's graph hook for cudaMallocAsync dual-GPU isolation."""
    backend = torch.cuda.get_allocator_backend()
    if str(backend).lower() == 'cudamallocasync':
        try:
            import comfy.model_prefetch as model_prefetch
        except ImportError as error:
            raise RuntimeError('H3 V100 dual GPU with cudaMallocAsync requires ComfyUI model_prefetch graph control.') from error
        if not callable(getattr(model_prefetch, 'malloc_graph_enabled', None)):
            raise RuntimeError('H3 V100 dual GPU with cudaMallocAsync requires ComfyUI malloc_graph_enabled().')

def _dual_gpu_secondary_options():
    from ..multigpu.dual_attention import available_secondary_device_options
    return available_secondary_device_options()

def _patch_model_for_dual_attention(model, secondary_device):
    from ..multigpu.dual_attention import patch_model_for_dual_attention
    return patch_model_for_dual_attention(model, secondary_device=secondary_device)

LOG = logging.getLogger("H3V100Unified")
GPU_MODES = ("Auto", "Single", "Dual")
SOL_MODES = ("Off", "Ultra Fast", "Speed", "Balanced", "Quality")
CACHE_MODES = ("Off", "Quality", "Speed")


def _video_devices(mode, secondary):
    if mode == "Single":
        return False, "auto"
    choices = _dual_gpu_secondary_options()
    if mode == "Dual":
        if len(choices) <= 1:
            raise RuntimeError("Dual GPU requires another visible V100/SM70 device.")
        if secondary not in choices:
            raise RuntimeError(f"Secondary GPU {secondary!r} is not a compatible visible V100. Choose from {choices!r}.")
        _require_wddm_dual_allocator()
        return True, secondary
    if len(choices) > 1:
        try:
            _require_wddm_dual_allocator()
        except RuntimeError as exc:
            LOG.warning("Auto using one GPU because dual allocation is unavailable. %s", type(exc).__name__)
        else:
            return True, "auto"
    return False, "auto"


class H3V100Unified:
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "MiniMax H3/V100"
    DESCRIPTION = ("Use after LoRA and before the sampler(s). EasyCache may skip video steps. "
                   "Active steps use optimized Flash with optional calibrated weighted SOL. "
                   "Output projections are selected automatically and can change fixed-seed results. "
                   "W4A8 images use one GPU, Flash and no EasyCache. Video VAE is independent.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "gpu_mode": (GPU_MODES, {"default": "Auto", "tooltip":
                "Auto detects a second V100. Single uses the Comfy primary. Dual requires a valid second GPU. Per-layer memory and cost checks stay active."}),
            "sol_mode": (SOL_MODES, {"default": "Off", "tooltip":
                "FP8/W6A8/INT8 ConvRot video. Off uses optimized Flash. Ultra Fast 6.25% (experimental preview, lower detail), Speed 25%, Balanced 31.25%, Quality 34.375%. Weighted SOL uses Spark and falls back to Flash."}),
            "easycache_mode": (CACHE_MODES, {"default": "Off", "tooltip":
                "Video only. A cache hit skips the model evaluation for either attention mode."}),
        }, "optional": {
            "dual_gpu_secondary": (_dual_gpu_secondary_options(), {"default": "auto",
                "tooltip": "Dual only. ComfyUI chooses the primary GPU."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, dual_gpu_secondary="auto"):
        # A saved CUDA ID may no longer be visible. Only Dual consumes it.
        # The optimizer checks current hardware before applying any dual patch.
        return isinstance(dual_gpu_secondary, str) or "Expected a secondary GPU name"

    def patch(self, model, gpu_mode="Auto", sol_mode="Off", easycache_mode="Off",
              dual_gpu_secondary="auto"):
        if gpu_mode not in GPU_MODES or sol_mode not in SOL_MODES or easycache_mode not in CACHE_MODES:
            raise ValueError("Invalid H3 GPU, SOL or EasyCache selection.")
        if CONTROLLER_KEY in model.model_options.get("transformer_options", {}):
            raise ValueError("Use one H3 V100 Optimize node per MODEL branch.")
        if not torch.cuda.is_available() or not any((torch.cuda.get_device_capability(index) == (7, 0) for index in range(torch.cuda.device_count()))):
            raise RuntimeError('H3 V100 Optimize requires an SM70 CUDA device.')
        diffusion_model = _diffusion_model(model)
        image = _is_h3(diffusion_model, image=True)
        if image:
            if gpu_mode == "Dual":
                raise ValueError("H3-Image W4A8 supports Auto or Single. Dual is for H3 video.")
            if sol_mode != "Off" or easycache_mode != "Off":
                LOG.warning("H3-Image uses single GPU Flash. Video SOL and EasyCache are inactive.")
            from ..image.image_w4a8 import patch_image
            return (patch_image(model, diffusion_model),)
        if not _is_h3(diffusion_model):
            model_type = type(diffusion_model)
            raise RuntimeError(f'H3 V100 Optimize accepts only the validated MiniMax H3 model; received {model_type.__module__}.{model_type.__name__}.')
        weight_profile = detect_h3_weight_profile(diffusion_model)
        dual_gpu, dual_gpu_secondary = _video_devices(gpu_mode, dual_gpu_secondary)
        if dual_gpu and weight_profile not in (FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE, W6A8_PROFILE):
            raise RuntimeError(f"Unsupported dual GPU H3 core {weight_profile!r}.")
        configured = model.clone()
        _require_dynamic_model(configured)
        configured.set_model_compute_dtype(torch.float16)
        configured = _force_dynamic_projection_casts(configured)
        configured_options = configured.model_options.setdefault('transformer_options', {})
        inherited_adaptive = configured_options.get(ADAPTIVE_POLICY_KEY)
        if isinstance(inherited_adaptive, dict) and inherited_adaptive.get('owner') == 'main':
            configured_options.pop(ADAPTIVE_POLICY_KEY)
        dynamic_vbar_controller = NativeDynamicVBARPolicy(0.0, base_model=getattr(configured, 'model', None))
        configured_options[CONTROLLER_KEY] = dynamic_vbar_controller
        configured_options[WEIGHT_PROFILE_OPTION_KEY] = weight_profile
        install_runtime_memory_policy(configured_options, soft_free_floor_mib=CACHE_TRIM_THRESHOLD_MIB, hard_free_floor_mib=512, minimum_reclaimable_mib=512, cooldown_checks=12)
        if weight_profile == INT8_CONVROT_PROFILE:
            from comfy.patcher_extension import WrappersMP
            from ..quantization.video_int8_decode import BACKEND, compatible_model, video_decode_wrapper
            if compatible_model(diffusion_model):
                configured.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BACKEND, video_decode_wrapper)
            if not dual_gpu:
                from ..quantization.fp8_residual import install_final_windows
                install_final_windows(configured, diffusion_model)
        if weight_profile == W6A8_PROFILE:
            from comfy.patcher_extension import WrappersMP
            from ..quantization.video_w6_decode import BACKEND, compatible_model, video_decode_wrapper
            if compatible_model(diffusion_model):
                from ..quantization.video_w6_final import install as install_video_head
                configured.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BACKEND, video_decode_wrapper)
                install_video_head(configured, diffusion_model)
                if not dual_gpu:
                    from ..quantization.fp8_residual import install_final_windows
                    install_final_windows(configured, diffusion_model)
        if weight_profile == FP8_E4M3_PROFILE:
            if not dual_gpu:
                # Covers explicit Single and Auto when only one device is
                # available. The dual wrapper installs this patch itself.
                from ..quantization.fp8_residual import install_final_windows
                install_final_windows(configured, diffusion_model)
            from ..quantization.fp8_output_projection import OPTION as FP8_OUTPUT_OPTION, PATCHED, MERGED, SINGLE
            configured_options[PATCHED] = any(
                key.endswith('.attn.out_proj.weight') for key in getattr(model, 'patches', {})
            )
            # Request the appropriate path. Per-layer weight verification and
            # device-local memory admission retain the final decision.
            configured_options[MERGED] = configured_options[PATCHED]
            configured_options[SINGLE] = bool(not dual_gpu and configured_options[MERGED])
            configured_options[FP8_OUTPUT_OPTION] = True
        configured_options[SOURCE_MODEL_FINGERPRINT_KEY] = _source_model_fingerprint(model, weight_profile)
        configured_options[PROJECTION_WEIGHT_REUSE_OPTION_KEY] = True
        optimized, = H3V100MixedPrecision().patch(configured, enabled=True, v100_only=True)
        optimized, = H3TokenwiseMLPChunking().patch(optimized, adaptive=True, chunk_tokens=MLP_CHUNK_TOKENS, cache_trim=True, cache_trim_threshold_mb=CACHE_TRIM_THRESHOLD_MIB, experimental_fp16=True, scaled_fp16_swiglu=True, dynamic_vbar_controller=dynamic_vbar_controller)
        optimized, = V100FlashAttention().patch(optimized, enabled=True, min_tokens=FLASH_MIN_TOKENS, attention_mode=MODE_FLASH, allow_sol=False)
        optimized = optimized.clone()
        transformer_options = optimized.model_options.setdefault('transformer_options', {})
        transformer_options['prefetch_dynamic_vbars'] = False
        transformer_options[PROJECTION_WEIGHT_REUSE_OPTION_KEY] = True
        transformer_options['v100_h3_selected_attention_backend'] = MODE_FLASH
        install_load_phase_guard()
        phase_model_releaser = PriorStageDynamicModelReleaser()
        optimized, = H3RuntimePrefetchGuard().patch(optimized, enabled=False, adaptive_memory=True, experimental_fp16=True, projection_weight_reuse=True, phase_model_releaser=phase_model_releaser)
        if easycache_mode != "Off":
            speed = easycache_mode == "Speed"
            optimized, _ = patch_model_for_h3_easycache(
                optimized, mode="active", refresh_backend=MODE_FLASH,
                video_threshold=EASYCACHE_SPEED_VIDEO_THRESHOLD if speed else EASYCACHE_QUALITY_VIDEO_THRESHOLD,
                video_frame_p95_threshold=EASYCACHE_SPEED_VIDEO_FRAME_P95_THRESHOLD if speed else EASYCACHE_QUALITY_VIDEO_FRAME_P95_THRESHOLD,
                audio_threshold=EASYCACHE_SPEED_AUDIO_THRESHOLD if speed else EASYCACHE_QUALITY_AUDIO_THRESHOLD,
                start_percent=0.15, end_percent=0.85, video_storage="int8", memory_limit_mib=512,
                quality_profile=easycache_mode.lower())
        optimized = patch_model_for_runtime_memory_lifecycle(optimized)
        optimized = mark_phase_managed(optimized)
        if bool(dual_gpu):
            optimized = _patch_model_for_dual_attention(optimized, str(dual_gpu_secondary))
        if weight_profile in (W6A8_PROFILE, INT8_CONVROT_PROFILE):
            from ..quantization.grouped_cast import OPTION as POSTCAST, sample
            optimized.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, POSTCAST, sample)
        if sol_mode != "Off":
            if weight_profile not in WINDOWED_VIDEO_PROFILES:
                LOG.warning("Weighted SOL requires a supported H3 video model. Keeping optimized Flash.")
            else:
                try:
                    from ..attention.weighted.node import patch_weighted
                except (ImportError, OSError) as exc:
                    LOG.warning("Weighted SOL unavailable. Keeping optimized Flash. %s", type(exc).__name__)
                else:
                    optimized = patch_weighted(optimized, sol_mode)
        return (optimized,)
