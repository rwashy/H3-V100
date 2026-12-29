"""V100 INT8 ConvRot. Limit intermediate FP32 storage, without changing the rotation."""
from contextvars import ContextVar
from functools import lru_cache
import sys
import torch

BACKEND = 'h3_v100_int8_convrot'
OP = 'dequantize_int8_convrot_weight_dtype'
_SHAPES = {(21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336)}
_ACTIVE = ContextVar(BACKEND, default=None)


def _valid(raw, scale):
    return (isinstance(raw, torch.Tensor) and tuple(raw.shape) in _SHAPES
            and raw.dtype == torch.int8 and raw.is_contiguous()
            and isinstance(scale, torch.Tensor) and scale.device == raw.device
            and scale.dtype == torch.float32 and scale.shape == (raw.shape[0], 1)
            and scale.is_contiguous())


def compatible_model(model):
    from .weight_profile import _projection_modules
    for _, _, _, layer in _projection_modules(model):
        w = layer.weight
        p = getattr(w, '_params', None)
        if (getattr(w, '_layout_cls', None) != 'TensorWiseINT8Layout'
                or not getattr(p, 'convrot', False) or getattr(p, 'convrot_groupsize', None) != 256
                or getattr(p, 'transposed', False)
                or not _valid(getattr(w, '_qdata', None), getattr(p, 'scale', None))):
            return False
    return True


def active():
    return _ACTIVE.get() is not None


def _eligible(args):
    from comfy_kitchen.constraints import ValidationResult
    from comfy_kitchen.backends.eager.quantization import DTYPE_CODE_TO_DTYPE
    q = args.get('q')
    if (active() and _valid(q, args.get('scale')) and q.device == _ACTIVE.get()
            and args.get('group_size') == 256
            and DTYPE_CODE_TO_DTYPE.get(args.get('output_dtype_code')) in (torch.float16, torch.float32)
            and not torch.is_grad_enabled() and not torch.cuda.is_current_stream_capturing()):
        return ValidationResult.ok()
    return ValidationResult.fail('q', 'outside scoped H3 INT8 ConvRot')


def _scratch(q, dtype, rows):
    shape = (min(rows, q.shape[0]), q.shape[1])
    tmp = q.new_empty(shape, dtype=torch.float32)
    return tmp, torch.empty_like(tmp) if dtype != torch.float32 else None


def decode(q, scale, dtype, rows=2048):
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    ops = None
    if __package__ and active() and _valid(q, scale):
        from . import int8_io
        ops = int8_io.resources(q)
    rotation = _build_hadamard(256, device=q.device, dtype=torch.float32).T
    out = torch.empty(q.shape, dtype=dtype, device=q.device)
    # Limit the two temporaries together to 96 MiB. Retry only before any write.
    rows = min(rows, (96 * 1024 ** 2 // (8 * q.shape[1]) // 256) * 256)
    while True:
        try:
            tmp, result = _scratch(q, dtype, rows)
            break
        except torch.cuda.OutOfMemoryError:
            if rows <= 64:
                raise
        rows = max(64, rows // 2)
    for start in range(0, len(q), rows):
        dest = out[start:start + rows]
        a = tmp[:len(dest)]
        if ops is None:
            a.copy_(q[start:start + rows]).mul_(scale[start:start + rows])
        else:
            int8_io.scale(ops, q[start:start + rows], scale[start:start + rows], a)
        b = dest if result is None else result[:len(dest)]
        torch.mm(a.view(-1, 256), rotation, out=b.view(-1, 256))
        if result is not None:
            dest.copy_(b)
    return out


def dequantize_int8_convrot_weight_dtype(q, scale, group_size, output_dtype_code):
    from comfy_kitchen.backends.eager.quantization import DTYPE_CODE_TO_DTYPE
    return decode(q, scale, DTYPE_CODE_TO_DTYPE[output_dtype_code])


@lru_cache(maxsize=1)
def _registry():
    from comfy_kitchen.constraints import FunctionConstraints
    from comfy_kitchen.registry import registry
    from comfy_kitchen.backends.eager.quantization import DTYPE_CODE_TO_DTYPE
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    registry.register(BACKEND, sys.modules[__name__], {OP: FunctionConstraints(call_rules=(_eligible,))})
    return registry


def video_decode_wrapper(executor, x, *args, **kwargs):
    video = x[0] if isinstance(x, (tuple, list)) and x else x
    if (not isinstance(video, torch.Tensor) or not video.is_cuda or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(video.device) != (7, 0)
            or torch.cuda.is_current_stream_capturing()):
        return executor(x, *args, **kwargs)
    try:
        registry = _registry()
        enabled = registry.is_available(BACKEND) and not getattr(registry._thread_local, 'backend_override', None)
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError):
        enabled = False
    if not enabled:
        return executor(x, *args, **kwargs)
    from contextlib import nullcontext
    scope = nullcontext() if not __package__ else _pipe_scope()
    token = _ACTIVE.set(video.device)
    try:
        with scope, registry.use_backend(BACKEND):
            return executor(x, *args, **kwargs)
    finally:
        _ACTIVE.reset(token)


from contextlib import contextmanager

@contextmanager
def _pipe_scope():
    from ..attention.qkv_pipeline import INT8_PIPE
    from types import SimpleNamespace
    from collections import Counter
    pipe = SimpleNamespace(stats=Counter(), rope_table=None)
    token = INT8_PIPE.set(pipe)
    try:
        yield
    finally:
        INT8_PIPE.reset(token)
        if pipe.rope_table is not None:
            pipe.rope_table.close()
