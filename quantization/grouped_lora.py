"""Validate and merge only ordinary LoRAs over original packed ConvRot weights."""
import torch
from .weight_profile import W4A8_IMAGE_PROFILE, W6A8_PROFILE

OPTION = 'v100_h3_grouped_lora'
DEFAULT_PROFILES = (W6A8_PROFILE, W4A8_IMAGE_PROFILE)
GEOMETRY = {(21504, 5376): torch.float16, (28672, 5376): torch.float16,
            (5376, 14336): torch.float16, (5376, 7168): torch.float32}


def supports(linear, dtype, options, profile):
    if (not options.get(OPTION, profile in DEFAULT_PROFILES)
            or profile not in (W6A8_PROFILE, W4A8_IMAGE_PROFILE)
            or not getattr(linear, 'comfy_force_cast_weights', False)
            or not hasattr(linear, '_forward') or 'forward' in vars(linear)
            or getattr(linear, '_forward_hooks', None) or getattr(linear, '_forward_pre_hooks', None)
            or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks):
        return False
    image = profile == W4A8_IMAGE_PROFILE
    if image:
        from ..image.image_w4_decode import _active
        # Comfy sets prefetch_dynamic_vbars on the call even for layers with
        # no external cast. Preserve its cast owner and request the same
        # quantized result for both a pinned page and a synchronous miss.
        if (_active.get() is None
                or (dtype == torch.float32 and not isinstance(getattr(linear, '_full_precision_mm', None), bool))):
            return False
        if hasattr(linear, '_prefetch'):
            page = linear._prefetch
            if (not isinstance(page, dict) or 'signature' not in page
                    or not isinstance(page.get('resident'), bool)):
                return False
    else:
        from .video_w6_decode import active
        if not active():
            return False
    if bool(options.get('v100_h3_image_no_audio')) != image:
        return False
    fmt, group, bits = ('asym_w4a8_int8', 16, 4) if image else ('w6a8_int8', 32, 6)
    weight = getattr(linear, 'weight', None)
    shape = tuple(getattr(weight, 'shape', ()))
    params = getattr(weight, '_params', None)
    if (getattr(linear, 'quant_format', None) != fmt or GEOMETRY.get(shape) != dtype
            or getattr(weight, '_layout_cls', None) != 'AsymW4A8Int8Layout'
            or weight.dtype != torch.float32 or weight.device.type != 'cpu'
            or getattr(params, 'group_size', None) != group or getattr(params, 'convrot_groupsize', None) != 256
            or getattr(params, 'transposed', False) or getattr(params, 'mma_packed', False)
            or getattr(params, 'correction', None) is not None or not callable(getattr(params,'to_device',None))):
        return False
    n, k = shape
    fields = [(getattr(weight, '_qdata', None), torch.int8, (n, k * bits // 8)),
              (getattr(params, 'scale', None), torch.float8_e4m3fn, (n, k // group)),
              (getattr(params, 's_channel', None), torch.float32, (n,))]
    book = getattr(params, 'codebook', None)
    if image:
        fields.append((book, torch.float32, (16,)))
    elif book is not None:
        return False
    return all(isinstance(v, torch.Tensor) and v.device.type == 'cpu' and v.dtype == dt
               and v.shape == size and v.is_contiguous() for v, dt, size in fields)


def from_clean_pin(linear, device, dtype):
    """Use a preexisting, immutable source only when Comfy owns no pending cast."""
    if (hasattr(linear, '_prefetch') or torch.cuda.is_current_stream_capturing()
            or getattr(linear.weight_lowvram_function, 'prepared_patches', True) is not None):
        return None
    from .lora_host import from_existing_pin
    from .lora_precision import _from_source, _UnsupportedSource
    try:
        source = from_existing_pin(linear, device)
        if source is not None:
            return _from_source(linear, device, dtype, source=source)
    except (torch.cuda.OutOfMemoryError, _UnsupportedSource):
        pass
    return None
