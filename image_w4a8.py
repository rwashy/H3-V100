"""V100 mixed precision for the image DiT; retain native packing, PDD and residual dtype."""
import types
import torch

from .flash_attention import V100FlashAttention
from .h3_mixed_precision import h3_v100_attention_forward
from .tokenwise_chunking import BOUNDED_FULL_KEY, H3TokenwiseMLPChunking
from .weight_profile import _projection_modules


def patch_image(model, diffusion):
    from .h3_optimize import _force_dynamic_projection_casts, _require_dynamic_model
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
    options[BOUNDED_FULL_KEY] = True
    for i, block in enumerate(diffusion.blocks):
        path = f'diffusion_model.blocks.{i}.attn.forward'
        if path in patched.object_patches:
            raise ValueError(f'H3-Image found an existing attention patch at {path}')
        patched.add_object_patch(path, types.MethodType(h3_v100_attention_forward, block.attn))
    patched, = H3TokenwiseMLPChunking().patch(patched, chunk_tokens=4096, adaptive=False,
                                               cache_trim=False, experimental_fp16=True, scaled_fp16_swiglu=True)
    patched, = V100FlashAttention().patch(patched, enabled=True, min_tokens=1024, allow_sol=False)
    from comfy.patcher_extension import WrappersMP
    from .image_w4_decode import BACKEND, image_decode_wrapper
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, BACKEND, image_decode_wrapper)
    return patched
