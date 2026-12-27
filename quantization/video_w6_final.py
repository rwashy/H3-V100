"""Bound the temporary ConvRot/A8 buffers of the final W6 video head.

Keep Comfy's cast / uncast and all per-token arithmetic. The input has already
been modulated. Only the row axis can be split without changing the A8 scale.
"""
from types import MethodType

import torch

from .video_w6_decode import _ACTIVE, _valid

MIN_BYTES = 1024 ** 3
ROWS = 4096
MIN_ROWS = 256
KEY = 'diffusion_model.final_layer.video_out._forward'


def _eligible(layer, x, w, bias):
    resources = _ACTIVE.get()
    if (resources is None or not isinstance(x, torch.Tensor)
            or x.ndim != 2 or x.shape[1] != 5376 or x.dtype != torch.float32
            or x.numel() * x.element_size() < MIN_BYTES
            or not x.is_contiguous() or x.device != resources.device
            or torch.is_grad_enabled() or torch.is_autocast_enabled()
            or torch.cuda.is_current_stream_capturing()
            or getattr(layer, 'quant_format', None) != 'w6a8_int8'
            or getattr(layer, '_full_precision_mm', True)
            or getattr(layer, 'comfy_force_forward', False)
            or any(getattr(layer, attr, None) is not None for attr in (
                'pre_quant_scale', '_combined_linear', 'weight_lowvram_function', 'bias_lowvram_function'))
            or any(getattr(layer, attr, None) for attr in (
                'weight_function', 'bias_function', '_forward_hooks', '_forward_pre_hooks'))
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
            or getattr(w, '_layout_cls', None) != 'AsymW4A8Int8Layout'
            or w.dtype != x.dtype or w.shape != (96, 5376)
            or not isinstance(bias, torch.Tensor) or bias.shape != (96,)
            or bias.device != x.device or bias.dtype != x.dtype):
        return False
    p = getattr(w, '_params', None)
    return (p is not None and not getattr(p, 'transposed', False)
            and not getattr(p, 'mma_packed', False)
            and _valid(dict(qdata=getattr(w, '_qdata', None), s_rel=getattr(p, 'scale', None),
                            s_channel=getattr(p, 's_channel', None), output_dtype=x.dtype,
                            group_size=getattr(p, 'group_size', None),
                            convrot_groupsize=getattr(p, 'convrot_groupsize', None),
                            codebook=getattr(p, 'codebook', None), correction=getattr(p, 'correction', None)),
                       resources, shapes=((96, 4032),)))


def _windows(linear, x, weight, bias):
    out = x.new_empty((len(x), weight.shape[0]))
    start, rows = 0, ROWS
    while start < len(x):
        stop = min(start + rows, len(x))
        part = x[start:stop]
        try:
            # Avoid switching the rotation GEMM for a tiny last range.
            if len(part) < MIN_ROWS:
                part = torch.nn.functional.pad(part, (0, 0, 0, MIN_ROWS - len(part)))
            out[start:stop].copy_(linear(part, weight, bias)[:stop - start])
        except torch.cuda.OutOfMemoryError:
            if rows <= MIN_ROWS:
                raise
            rows //= 2
            continue
        start = stop
    return out


def install(model, diffusion):
    from comfy.ldm.minimax.model import FinalLayer
    final = getattr(diffusion, 'final_layer', None)
    layer = getattr(final, 'video_out', None)
    original = getattr(layer, '_forward', None)
    if (type(final) is not FinalLayer or KEY in model.object_patches or original is None
            or getattr(layer, 'quant_format', None) != 'w6a8_int8'
            or getattr(layer, 'out_features', None) != 96 or final.pdd_steps != 1
            or 'forward' in vars(layer) or '_forward' in vars(layer)
            or getattr(original, '__module__', None) != 'comfy.ops'
            or getattr(original, '__func__', None) is not getattr(type(layer), '_forward', None)):
        return

    def forward(self, input, weight, bias):
        if not _eligible(self, input, weight, bias):
            return original(input, weight, bias)
        return _windows(original, input, weight, bias)

    model.add_object_patch(KEY, MethodType(forward, layer))
