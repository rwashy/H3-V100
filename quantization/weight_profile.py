"""Validated compressed-weight profiles for the H3 V100 runtime."""
from __future__ import annotations
WEIGHT_PROFILE_OPTION_KEY = 'v100_h3_weight_profile'
INT8_CONVROT_PROFILE = 'int8_convrot'
FP8_E4M3_PROFILE = 'fp8_e4m3_scaled'
W6A8_PROFILE = 'w6a8_convrot_g32'
W4A8_IMAGE_PROFILE = 'w4a8_image_convrot_g16'
WINDOWED_VIDEO_PROFILES = (FP8_E4M3_PROFILE, W6A8_PROFILE, INT8_CONVROT_PROFILE)
_BLOCK_COUNT = 50
_PROJECTIONS = (('attn', 'qkv_proj'), ('attn', 'out_proj'), ('mlp', 'fc1'), ('mlp', 'fc2'))

def _projection_modules(diffusion_model):
    blocks = getattr(diffusion_model, 'blocks', None)
    if blocks is None or len(blocks) != _BLOCK_COUNT:
        raise RuntimeError('H3 V100 compressed-weight admission requires exactly 50 blocks.')
    for block_index, block in enumerate(blocks):
        for owner_name, projection_name in _PROJECTIONS:
            owner = getattr(block, owner_name, None)
            projection = getattr(owner, projection_name, None)
            if projection is None:
                raise RuntimeError(f'H3 V100 compressed-weight admission is missing blocks.{block_index}.{owner_name}.{projection_name}.')
            yield (block_index, owner_name, projection_name, projection)

def detect_h3_weight_profile(diffusion_model) -> str:
    """Classify all 200 core projections without materializing weight data."""
    formats = set()
    projections = []
    for block_index, owner_name, projection_name, projection in _projection_modules(diffusion_model):
        path = f'blocks.{block_index}.{owner_name}.{projection_name}'
        quant_format = getattr(projection, 'quant_format', None)
        if quant_format not in ('float8_e4m3fn', 'int8_tensorwise', 'w6a8_int8'):
            raise RuntimeError(
                f'H3 V100 does not support the core-weight format at {path}: '
                f'quant_format={quant_format!r}. Expected scaled FP8 E4M3, INT8 ConvRot '
                'or Comfy W6A8 ConvRot video weights; GGUF/Q4_K is not supported.'
            )
        formats.add(quant_format)
        params = getattr(getattr(projection, 'weight', None), '_params', None)
        if params is None or getattr(params, 'scale', None) is None:
            raise RuntimeError(
                f'H3 V100 {quant_format} core weight at {path} has no required '
                'scale metadata. Check the checkpoint and loader; do not fabricate '
                'a scale or bypass weight-profile validation.'
            )
        if getattr(projection, 'pre_quant_scale', None) is not None:
            raise RuntimeError(f'H3 V100 does not support pre_quant_scale on prepared-weight projections: {path}.')
        if quant_format == 'w6a8_int8':
            raw = getattr(projection.weight, '_qdata', None)
            shape = getattr(params, 'orig_shape', ())
            if len(shape) != 2:
                raise RuntimeError(f'Missing W6A8 matrix geometry at {path}.')
            rows, cols = shape
            channel_scale = getattr(params, 's_channel', None)
            if (getattr(params, 'group_size', None) != 32 or getattr(params, 'convrot_groupsize', None) != 256
                    or getattr(params, 'codebook', None) is not None or getattr(params, 'mma_packed', False)
                    or getattr(params, 'transposed', False) or getattr(params, 'correction', None) is not None
                    or raw is None or tuple(raw.shape) != (rows, cols * 3 // 4)
                    or tuple(params.scale.shape) != (rows, cols // 32)
                    or channel_scale is None or channel_scale.numel() != rows):
                raise RuntimeError(f'Unsupported W6A8 packed weights or scales at {path}.')
        projections.append((path, params))
    if formats == {'w6a8_int8'}:
        return W6A8_PROFILE
    if formats == {'float8_e4m3fn'}:
        return FP8_E4M3_PROFILE
    if formats == {'int8_tensorwise'}:
        for path, params in projections:
            if not bool(getattr(params, 'convrot', False)):
                raise RuntimeError(f'H3 V100 accepts INT8 core projections only with ConvRot: {path}.')
            if int(getattr(params, 'convrot_groupsize', 0)) != 256:
                raise RuntimeError(f'H3 V100 accepts INT8 ConvRot group size 256 only: {path}.')
        return INT8_CONVROT_PROFILE
    printable = sorted(('dense' if value is None else str(value) for value in formats))
    raise RuntimeError(f'H3 V100 requires a uniform supported core-weight profile; received formats={printable}.')

def weight_profile_from_options(options) -> str:
    """Keep direct helper tests and old patched models on the frozen INT8 policy."""
    if not isinstance(options, dict):
        return INT8_CONVROT_PROFILE
    return str(options.get(WEIGHT_PROFILE_OPTION_KEY, INT8_CONVROT_PROFILE))

def qkv_native_reserve_bytes(options, *, extreme: bool) -> int:
    """Driver-visible reserve for source-page faulting and weight expansion.

    Actual cuda:0 probes of the installed FP8 E4M3 checkpoint measured about
    502 MiB driver growth for QKV->FP16.  Keep a 2x normal margin and a 3x
    extreme margin. INT8 only receives tile credit inside the validated decoder.
    """
    profile = weight_profile_from_options(options)
    if profile == INT8_CONVROT_PROFILE:
        from .video_int8_decode import active
        if active():
            # 110 MiB source, 221 MiB result, <=96 MiB scratch, plus cast,
            # adapter and allocator slack. Keep more slack for long sequences.
            return (2048 if extreme else 1280) * 1024 ** 2
    if profile == W6A8_PROFILE:
        from .video_w6_decode import active
        if active():
            return (1536 if extreme else 1024) * 1024 ** 2
    if profile == FP8_E4M3_PROFILE:
        mib = 1536 if extreme else 1024
    else:
        mib = 4096 if extreme else 2048
    return mib * 1024 ** 2

def dual_attention_decode_extra_bytes(profile, *, heads=56, head_dim=128, hidden=5376):
    """Additional primary workspace beyond the dual planner's FP8 baseline.

    ConvRot may use the portable inverse: INT8 source plus two full FP32
    buffers. The existing QKV baseline includes source plus FP16 output (3
    bytes/element); cover the extra 6 bytes and Hadamard/scale metadata even
    when this machine can select a lower-memory native decoder. Shard math
    must start only after inverse rotation in the original full weight basis.
    """
    if profile == FP8_E4M3_PROFILE:
        return 0
    if profile == W6A8_PROFILE:
        if min(heads, head_dim, hidden) <= 0:
            raise ValueError('Invalid dual attention geometry')
        from .video_w6_decode import active
        # The planner already reserves 3 bytes per dense QKV element.
        # The G32 source is < 0.79 B, FP16 output is 2 B. Include extra
        # room for a rotation tile, staging and the portable 256-row path.
        # Outside our scope the eager decoder can peak at 15 B/element.
        extra = 0 if active() else 12 * 3 * heads * head_dim * hidden
        return extra + 128 * 1024**2
    if profile != INT8_CONVROT_PROFILE:
        raise ValueError(f'Unsupported dual attention weight profile: {profile!r}')
    if min(heads, head_dim, hidden) <= 0:
        raise ValueError('Invalid dual attention geometry')
    qkv_elements = 3 * heads * head_dim * hidden
    if (heads, head_dim, hidden) == (56, 128, 5376):
        from .video_int8_decode import active
        if active():
            # Base plan pays source and FP16 destination. Allow a 96 MiB
            # scratch tile plus metadata, matmul workspace and alignment.
            return 192 * 1024 ** 2
    return 6 * qkv_elements + 256 * 256 * 4 + 3 * heads * head_dim * 4
