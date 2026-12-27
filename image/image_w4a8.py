"""V100 mixed precision for the image DiT; retain native packing, PDD and residual dtype."""
import types
from contextvars import ContextVar
import torch

from ..attention.flash_attention import V100FlashAttention
from ..quantization.h3_mixed_precision import h3_v100_attention_forward
from ..core.tokenwise_chunking import BOUNDED_FULL_KEY, H3TokenwiseMLPChunking
from ..quantization.weight_profile import _projection_modules, WEIGHT_PROFILE_OPTION_KEY, W4A8_IMAGE_PROFILE
from ..memory.native_dynamic_vbar import NativeDynamicVBARPolicy
from ..memory.block_lifetime import compatible, grouped_block
from ..quantization.grouped_mlp import MIN_WINDOW_ROWS


_pending = ContextVar('h3_image_preload', default=None)


def _reserve_changed_adapter(patcher, options, previous):
    """Leave room for the first group rewrite when switching image adapters.

    A hot unpatched model can occupy the pages needed to merge and repack
    a new LoRA. Let Comfy discard only unpinned pages belonging to this
    model. Never count graph memory as free and never run this per layer.
    """
    model = getattr(patcher, 'model', None)
    new = getattr(patcher, 'patches_uuid', None)
    dev = getattr(patcher, 'load_device', None)
    if (previous is None or new is None or previous == new
            or getattr(dev, 'type', None) != 'cuda' or torch.is_grad_enabled()
            or options.get(WEIGHT_PROFILE_OPTION_KEY) != W4A8_IMAGE_PROFILE
            or not options.get('v100_h3_image_no_audio') or getattr(model, 'comfy_writable', False)
            or not options.get('v100_h3_image_switch_headroom', True)
            or not any(k.startswith('diffusion_model.blocks.') and k.endswith('.weight')
                       for k in getattr(patcher, 'patches', {}))):
        return None
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return None
        controller = NativeDynamicVBARPolicy(0., base_model=model)
        if not controller.loaded_size(dev):
            return None
        from ..memory.native_dynamic_vbar import CONTROLLER_KEY
        from ..memory.runtime_memory import request_cuda_headroom
        # Two adjacent grouped blocks, the packed output, a rewrite scratch
        # and the allocator reserve. The check only runs on a patch change.
        return request_cuda_headroom(dev, {CONTROLLER_KEY: controller},
                                     required_free_bytes=2304 * 2**20,
                                     reason='image-adapter-rewrite', allow_vbar_release=True,
                                     minimum_reclaimable_mib=128)


def _outer_image_sample(executor, *args, **kwargs):
    guider = getattr(executor, 'class_obj', None)
    patcher = getattr(guider, 'model_patcher', None)
    previous = getattr(getattr(patcher, 'model', None), 'current_weight_patches_uuid', None)
    token = _pending.set((guider, patcher, previous))
    try:
        return executor(*args, **kwargs)
    finally:
        _pending.reset(token)


def _loaded_image_sample(executor, *args, **kwargs):
    # ModelPatcherDynamic.load reprioritizes its VBAR, undoing a pre-load
    # release. Recheck on the way into the sampler, before the first block.
    pending = _pending.get()
    guider = args[0] if args else kwargs.get('model_wrap')
    if (pending is not None and guider is not None and pending[0] is guider
            and getattr(guider, 'model_patcher', None) is pending[1]):
        options = getattr(guider, 'model_options', {}).get('transformer_options', {})
        _reserve_changed_adapter(pending[1], options, pending[2])
    return executor(*args, **kwargs)


def _image_block(original,index,count):
    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        options = transformer_options if isinstance(transformer_options, dict) else {}
        from .image_reference import SESSION
        state=SESSION.get()
        if (state is not None and not torch.is_grad_enabled() and x.is_cuda and x.ndim==2
                and x.dtype==torch.float32 and attention is None):
            result=state.execute(self,index,count,x,t_emb,mod_segments,rope_freqs,options)
            if result is not None:return result
        if (options.get(WEIGHT_PROFILE_OPTION_KEY) == W4A8_IMAGE_PROFILE
                and options.get('v100_h3_image_no_audio') and not torch.is_grad_enabled()
                and x.is_cuda and x.ndim == 2 and x.dtype == torch.float32
                and len(x) >= MIN_WINDOW_ROWS and attention is None):
            return grouped_block(self, x, t_emb, mod_segments, rope_freqs, options)
        return original(x, t_emb, mod_segments, rope_freqs, transformer_options=options, attention=attention)
    return forward


def patch_image(model, diffusion):
    from ..nodes.h3_optimize import _force_dynamic_projection_casts, _require_dynamic_model
    _require_dynamic_model(model)
    if model.get_model_object('manual_cast_dtype') != torch.float32:
        raise ValueError('H3-Image W4A8 requires the native FP32 compute dtype on V100. Set the diffusion loader to default.')
    for index, owner, name, layer in _projection_modules(diffusion):
        params = getattr(layer.weight, '_params', None)
        if (getattr(layer, 'quant_format', None) != 'asym_w4a8_int8'
                or getattr(params, 'scale', None) is None or getattr(params, 's_channel', None) is None
                or getattr(layer, 'pre_quant_scale', None) is not None):
            raise ValueError(f'H3-Image expects a Comfy W4A8 projection at blocks.{index}.{owner}.{name}')
    patched = _force_dynamic_projection_casts(model)
    options = patched.model_options.setdefault('transformer_options', {})
    options['v100_h3_image_no_audio'] = True
    options[WEIGHT_PROFILE_OPTION_KEY] = W4A8_IMAGE_PROFILE
    options[BOUNDED_FULL_KEY] = True
    allow_reference=True
    for i, block in enumerate(diffusion.blocks):
        path = f'diffusion_model.blocks.{i}.attn.forward'
        if path in patched.object_patches:
            raise ValueError(f'H3-Image found an existing attention patch at {path}')
        patched.add_object_patch(path, types.MethodType(h3_v100_attention_forward, block.attn))
        key = f'diffusion_model.blocks.{i}.forward'
        # Clones share live modules. A different LoRA can still have its
        # forwards mounted while Comfy builds this graph. Use this clone's
        # unpatched methods, never the running wrapper from the last graph.
        original = patched.get_model_object(key)
        if (key not in patched.object_patches and getattr(original,'__self__',None) is block
                and compatible(getattr(original, '__func__', original), with_attention=True)):
            patched.add_object_patch(key, types.MethodType(_image_block(original,i,len(diffusion.blocks)), block))
        else:
            allow_reference=False
    controller = NativeDynamicVBARPolicy(0.0, base_model=getattr(patched, 'model', None))
    patched, = H3TokenwiseMLPChunking().patch(patched, chunk_tokens=4096, adaptive=False,
                                               cache_trim=False, experimental_fp16=True, scaled_fp16_swiglu=True,
                                               dynamic_vbar_controller=controller)
    patched, = V100FlashAttention().patch(patched, enabled=True, min_tokens=1024, allow_sol=False)
    from comfy.patcher_extension import WrappersMP
    from .image_w4_decode import BACKEND, image_decode_wrapper
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BACKEND, image_decode_wrapper)
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, BACKEND + '_switch', _outer_image_sample)
    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, BACKEND + '_loaded', _loaded_image_sample)
    if allow_reference:
        from .image_reference import sample
        from . import image_direct
        image_direct.install(patched,diffusion)
        patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, BACKEND+'_refcache', sample)
    return patched
