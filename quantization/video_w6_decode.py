"""Model-scoped W6A8 ConvRot decoding. Never materialize the full INT8 grid."""
from contextvars import ContextVar
from functools import lru_cache
import logging
from pathlib import Path
import sys

import numpy as np
import torch

LOG = logging.getLogger('H3VideoW6')
BACKEND = 'h3_v100_video_w6'
OP = 'dequantize_w4a8_int8_weight'
PACK_OP = 'quantize_w4a8_int8_weight'
SHAPES = {(21504, 4032), (28672, 4032), (5376, 10752), (5376, 5376)}
TILE_ROWS = 1024
_ACTIVE = ContextVar('h3_w6_resources', default=None)


def _valid(args, resources, *, shapes=SHAPES):
    raw = args.get('qdata')
    if (resources is None or not isinstance(raw, torch.Tensor)
            or tuple(raw.shape) not in shapes or raw.device != resources.device
            or args.get('group_size') != 32 or args.get('convrot_groupsize') != 256
            or args.get('output_dtype') not in resources.dtypes
            or args.get('codebook') is not None or args.get('correction') is not None):
        return False
    rows, packed = raw.shape
    expected = ((raw, torch.int8, raw.shape),
                (args.get('s_rel'), torch.float8_e4m3fn, (rows, packed // 24)),
                (args.get('s_channel'), torch.float32, (rows,)))
    return all(isinstance(t, torch.Tensor) and t.device == raw.device
               and t.shape == shape and t.dtype == dtype and t.is_contiguous()
               for t, dtype, shape in expected)


def compatible_model(model):
    """Only grant the tiled workspace budget to a fully matching core."""
    from .weight_profile import _projection_modules
    for _, _, _, layer in _projection_modules(model):
        w = layer.weight
        params = getattr(w, '_params', None)
        data = getattr(w, '_qdata', None)
        if (getattr(w, '_layout_cls', None) != 'AsymW4A8Int8Layout'
                or not isinstance(data, torch.Tensor) or tuple(data.shape) not in SHAPES
                or data.dtype != torch.int8 or not data.is_contiguous()
                or getattr(params, 'transposed', False) or getattr(params, 'mma_packed', False)
                or getattr(params, 'correction', None) is not None
                or getattr(params, 'codebook', None) is not None
                or getattr(params, 'group_size', None) != 32
                or getattr(params, 'convrot_groupsize', None) != 256):
            return False
        n, packed = data.shape
        if tuple(w.shape) != (n, packed * 4 // 3):
            return False
        for attr, dtype, shape in (('scale', torch.float8_e4m3fn, (n, packed // 24)),
                                   ('s_channel', torch.float32, (n,))):
            t = getattr(params, attr, None)
            if (not isinstance(t, torch.Tensor) or t.shape != shape or not t.is_contiguous()
                    or t.dtype != dtype or t.device != data.device):
                return False
    return True


def _eligible(args):
    from comfy_kitchen.constraints import ValidationResult
    if _valid(args, _ACTIVE.get()):
        return ValidationResult.ok()
    return ValidationResult.fail('qdata', 'outside H3 W6 symmetric G32 ConvRot256 layout')


@lru_cache(maxsize=8)
def _repacker(device):
    try:
        import cupy
        from .video_w6_repack import VideoRepack
        with cupy.cuda.Device(device.index):
            packer = VideoRepack(cupy)
            packer.check_compatibility(device)
        return packer
    except Exception as error:
        LOG.warning('H3 W6 writeback unavailable, using Comfy (%s)', type(error).__name__)
        return None


def _eligible_pack(args):
    from comfy_kitchen.constraints import ValidationResult
    weight = args.get('weight')
    current = _ACTIVE.get()
    if (current is not None and isinstance(weight, torch.Tensor) and weight.device == current.device
            and weight.dtype in current.dtypes and weight.ndim == 2 and weight.shape[1] % 256 == 0
            and (weight.shape[0], weight.shape[1] * 3 // 4) in SHAPES
            and args.get('group_size') == 32 and args.get('convrot_groupsize') == 256
            and args.get('bits') == 6 and args.get('symmetric') is True
            and args.get('codebook') is False and args.get('codebook_tensor') is None
            and args.get('scale_search') is False and args.get('scale_dtype') == torch.float8_e4m3fn
            and type(args.get('stochastic_rounding')) is int and args['stochastic_rounding'] > 0
            and _repacker(weight.device) is not None):
        return ValidationResult.ok()
    return ValidationResult.fail('weight', 'outside validated H3 W6 LoRA writeback')


def quantize_w4a8_int8_weight(weight, stochastic_rounding, **kwargs):
    return _repacker(weight.device).encode(weight, stochastic_rounding)


@lru_cache(maxsize=1)
def _registry():
    from comfy_kitchen.constraints import FunctionConstraints
    from comfy_kitchen.registry import registry
    registry.register(BACKEND, sys.modules[__name__], {
        OP: FunctionConstraints(call_rules=(_eligible,)),
        PACK_OP: FunctionConstraints(call_rules=(_eligible_pack,)),
    })
    return registry


class Resources:
    def __init__(self, device):
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
        self.device = device
        self.eager = dequantize_w4a8_int8_weight
        self.dtypes = (torch.float16, torch.float32)
        self.kernel = {}
        try:
            import cupy
            from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
            with cupy.cuda.Device(device.index):
                src = Path(__file__).with_suffix('.cu').read_text(encoding='utf-8')
                ops = {}
                for dtype, name in ((torch.float16, 'expand6_half'), (torch.float32, 'expand6_float')):
                    op = cupy.RawKernel(src, name, options=('--std=c++14',))
                    op.compile()
                    ops[dtype] = (op, _build_hadamard(256, device=device, dtype=dtype).T)
                self.table = torch.arange(256, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
                self.cupy, self.kernel = cupy, ops
                from . import grouped_rotation
                grouped_rotation.setup(self, 6)
        except Exception as error:
            LOG.warning('H3 W6 CUDA decoder unavailable, using bounded Comfy decode (%s)', type(error).__name__)
        self.ready = torch.cuda.Event()
        self.ready.record(torch.cuda.current_stream(device))

    def decode(self, raw, rel, channel, dtype, rows=TILE_ROWS):
        # Both paths restore whole rows, before the dual path partitions heads.
        n, packed = raw.shape
        width = packed * 4 // 3
        out = torch.empty((n, width), dtype=dtype, device=raw.device)
        if dtype not in self.kernel:
            for start in range(0, n, 256):
                part = slice(start, start + 256)
                out[part].copy_(self.eager(raw[part], rel[part], channel[part], group_size=32,
                                           convrot_groupsize=256, output_dtype=dtype))
            return out
        if dtype == torch.float16:
            from . import grouped_rotation
            if grouped_rotation.run(self, raw, rel, channel, None, out):
                return out
        op, rotation = self.kernel[dtype]
        scratch = out.new_empty((min(n, rows), width))
        cupy = self.cupy
        stream = torch.cuda.current_stream(raw.device)
        with cupy.cuda.Device(raw.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            for start in range(0, n, rows):
                size = min(rows, n - start)
                ptrs = (raw.data_ptr() + start * packed,
                        rel.data_ptr() + start * rel.stride(0),
                        channel.data_ptr() + start * channel.element_size(),
                        self.table.data_ptr(), scratch.data_ptr())
                op((width // 256, size), (256,), tuple(map(np.uint64, ptrs)) + (np.int32(width),))
                torch.mm(scratch[:size].view(-1, 256), rotation,
                         out=out[start:start + size].view(-1, 256))
        return out


def dequantize_w4a8_int8_weight(qdata, s_rel, s_channel, codebook=None, **kwargs):
    resources = _ACTIVE.get()
    dtype = kwargs['output_dtype']
    try:
        return resources.decode(qdata, s_rel, s_channel, dtype)
    except torch.cuda.OutOfMemoryError:
        if not resources.kernel:
            raise
    # The first output and scratch must be released before the smaller retry.
    return resources.decode(qdata, s_rel, s_channel, dtype, rows=128)


@lru_cache(maxsize=8)
def _setup(device):
    try:
        return _registry(), Resources(device)
    except (ImportError, AttributeError, TypeError, ValueError, OSError, RuntimeError) as error:
        LOG.warning('H3 W6 decoder unavailable, preserving normal Comfy dispatch (%s)', type(error).__name__)
        return None


def active():
    return _ACTIVE.get() is not None


def video_decode_wrapper(executor, x, *args, **kwargs):
    # H3 video supplies [video, audio]. Keep both inputs intact for the executor.
    video = x[0] if isinstance(x, (tuple, list)) and x else x
    if (not isinstance(video, torch.Tensor) or not video.is_cuda or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(video.device) != (7, 0)
            or torch.cuda.is_current_stream_capturing()):
        return executor(x, *args, **kwargs)
    setup = _setup(video.device)
    if setup is None:
        return executor(x, *args, **kwargs)
    registry, resources = setup
    if not registry.is_available(BACKEND) or getattr(registry._thread_local, 'backend_override', None):
        return executor(x, *args, **kwargs)
    torch.cuda.current_stream(video.device).wait_event(resources.ready)
    token = _ACTIVE.set(resources)
    try:
        with registry.use_backend(BACKEND):
            return executor(x, *args, **kwargs)
    finally:
        _ACTIVE.reset(token)
