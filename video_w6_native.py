"""Preserve W6A8 row quantization when attention returns queries in ranges.

A partial set of heads cannot define the row's maximum. The primary restores
the original head order first. The only persistent tensors are a rotation
matrix and a 256-entry conversion table on the owning device.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np
import torch

from .weight_profile import W6A8_PROFILE, weight_profile_from_options

LOG = logging.getLogger('H3VideoW6A8')
OPTION = 'v100_h3_w6_native_readout'
INNER = 7168
OUTPUT = 5376
TILE = 4096
# A short terminal range can select a different reduction in the 256-wide
# rotation GEMM. Only pad its independent rows, before quantizing the input.
MIN_ROTATION_ROWS = 256


def eligible(linear, options):
    if (
        weight_profile_from_options(options) != W6A8_PROFILE
        or not options.get(OPTION, True)
        or not options.get('v100_h3_w6_shared_readout', True)
        or options.get('v100_h3_token_refiner_attention')
        or options.get('v100_h3_image_no_audio')
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
        or getattr(linear, 'quant_format', None) != 'w6a8_int8'
        or not getattr(linear, 'comfy_force_cast_weights', False)
        or getattr(linear, '_full_precision_mm', True)
        or getattr(linear, 'comfy_force_forward', False)
        or 'forward' in vars(linear)
        or '_forward' in vars(linear)
        or not callable(getattr(linear, '_forward', None))
        or any(
            getattr(linear, f, None) is not None
            for f in (
                'pre_quant_scale',
                '_combined_linear',
                'weight_lowvram_function',
                'bias_lowvram_function',
                'bias',
            )
        )
        or any(
            getattr(linear, f, None)
            for f in ('weight_function', 'bias_function', '_forward_hooks', '_forward_pre_hooks')
        )
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return False
    from .video_w6_decode import active

    w = getattr(linear, 'weight', None)
    return (
        active()
        and getattr(w, '_layout_cls', None) == 'AsymW4A8Int8Layout'
        and w.dtype == torch.float32
        and tuple(w.shape) == (OUTPUT, INNER)
    )


def _valid(weight):
    from .video_w6_decode import _valid as valid_decode, _ACTIVE

    if (
        getattr(weight, '_layout_cls', None) != 'AsymW4A8Int8Layout'
        or weight.dtype != torch.float32
        or tuple(weight.shape) != (OUTPUT, INNER)
        or not weight.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.get_device_capability(weight.device) != (7, 0)
    ):
        return False
    p = weight._params
    return (
        not getattr(p, 'transposed', False)
        and not getattr(p, 'mma_packed', False)
        and weight._qdata.shape == (OUTPUT, INNER * 3 // 4)
        and valid_decode(
            dict(
                qdata=weight._qdata,
                s_rel=p.scale,
                s_channel=p.s_channel,
                group_size=p.group_size,
                convrot_groupsize=p.convrot_groupsize,
                codebook=p.codebook,
                correction=p.correction,
                output_dtype=weight.dtype,
            ),
            _ACTIVE.get(),
        )
    )


@dataclass(frozen=True)
class HeadRows:
    """Local return contract. No weight or foreign GPU tensor on the peer."""

    device: torch.device
    width: int
    readout: object = None

    def check(self, value):
        if (
            value.device != self.device
            or value.dtype != torch.float32
            or value.shape[1:] != (self.width,)
        ):
            raise RuntimeError('Unexpected W6A8 head range')
        return value


def _ptr(*ts):
    return tuple(np.uint64(t.data_ptr()) for t in ts)


class _Kernels:
    def __init__(self, device):
        import cupy
        from comfy_kitchen.backends.eager import quantization as quant

        self.cp = cupy
        self.torch_ops = quant
        self.device = device
        with cupy.cuda.Device(device.index):
            module = cupy.RawModule(
                code=Path(__file__).with_suffix('.cu').read_text(encoding='utf8'),
                options=('--std=c++14', '--fmad=false'),
            )
            self.unpack = module.get_function('w6_int8_rhs')
            self.scale = module.get_function('w6_int8_store')
            self.quantize = module.get_function('w6_int8_rows')
        self.table = torch.arange(256, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        self.rot = quant._build_hadamard(256, device=device, dtype=torch.float32)
        self.reciprocal = self._check_quantizer()
        self._check_layout()
        self.ready = torch.cuda.Event()
        self.ready.record(torch.cuda.current_stream(device))

    @contextmanager
    def scope(self):
        stream = torch.cuda.current_stream(self.device)
        with self.cp.cuda.Device(self.device.index), self.cp.cuda.ExternalStream(stream.cuda_stream):
            yield

    def rhs(self, q, s):
        n, packed = q.shape
        k = packed * 4 // 3
        rhs = torch.empty((k, n), device=q.device, dtype=torch.int8)
        self.unpack(
            ((k + 31) // 32, (n + 31) // 32),
            (32, 8),
            _ptr(q, s, self.table, rhs) + (np.int32(n), np.int32(k)),
        )
        return rhs

    def rows(self, x, reciprocal):
        if reciprocal is None:
            return self.torch_ops.quantize_int8_rowwise(x)
        m, k = x.shape
        out = torch.empty((m, k), device=x.device, dtype=torch.int8)
        scale = x.new_empty((m, 1))
        self.quantize((m,), (256,), _ptr(x, out, scale) + (np.int32(k), np.int32(reciprocal)))
        return out, scale

    def _check_quantizer(self):
        gen = torch.Generator(device=self.device).manual_seed(89137)
        x = torch.randn((64, 7168), generator=gen, device=self.device)
        x[0].zero_()
        x[1].mul_(1e-31)
        x[2, :256] = torch.arange(-128, 128, device=x.device).float().add_(0.5).clamp_(-127.0, 127.0)
        ref = self.torch_ops.quantize_int8_rowwise(x)
        with self.scope():
            for reciprocal in (1, 0):
                if all(torch.equal(a, b) for a, b in zip(self.rows(x, reciprocal), ref)):
                    return reciprocal
        return None

    def _check_layout(self):
        from comfy_kitchen.backends.eager import w4a8_int8 as eager

        with self.scope():
            gen = torch.Generator(device=self.device).manual_seed(12345)
            # Compare the selected operations against this installation. Do
            # not change or consume the user's sampler random-number stream.
            q = torch.randint(
                -128, 128, (256, INNER * 3 // 4), dtype=torch.int8, device=self.device, generator=gen
            )
            rel = torch.rand((256, INNER // 32), device=self.device, dtype=torch.float32, generator=gen)
            rel = rel.mul_(4.0).to(torch.float8_e4m3fn)
            channel = torch.rand(256, device=self.device, dtype=torch.float32, generator=gen)
            rhs = self.rhs(q, rel)
            if not torch.equal(rhs.T, eager._dequant_int4_grouped_to_int8(q, rel, None, 32)):
                raise ValueError('Unexpected W6A8 operand conversion')
            x = torch.randn((289, INNER), device=self.device, dtype=torch.float32, generator=gen)
            ref = eager.w4a8_int8_linear(
                x, q, rel, channel, group_size=32, convrot_groupsize=256, out_dtype=torch.float32
            )
            test = torch.cat(
                (self.calculate(x[:256], rhs, channel), self.calculate(x[256:], rhs, channel))
            )
            if not torch.equal(test.view(torch.uint8), ref.view(torch.uint8)):
                raise ValueError('Unexpected W6A8 accumulation or scaling')

    def calculate(self, x, rhs, channel):
        src = _pad(x)
        h = self.torch_ops._rotate_activation(src, self.rot, 256)[: len(x)].contiguous()
        del src
        a, scales = self.rows(h, self.reciprocal)
        del h
        acc = self.torch_ops._int8_matmul_accumulate(a, rhs)
        n = rhs.shape[1]
        if (
            acc.dtype != torch.int32
            or acc.shape != (len(x), n)
            or acc.stride(1) != 1
            or acc.device != self.device
            or acc.stride(0) < n
            or acc.stride(0) > 2 * n
            or scales.dtype != torch.float32
            or scales.shape != (len(x), 1)
            or scales.device != self.device
            or not scales.is_contiguous()
        ):
            raise ValueError('Unrecognized integer readout layout')
        dst = x.new_empty((len(x), n))
        self.scale(
            ((n + 255) // 256, len(x)),
            (256,),
            _ptr(acc, scales, channel, dst) + (np.int32(n), np.int32(acc.stride(0))),
        )
        return dst


def _pad(x):
    if len(x) < MIN_ROTATION_ROWS:
        return torch.nn.functional.pad(x, (0, 0, 0, MIN_ROTATION_ROWS - len(x)))
    return x


@lru_cache(maxsize=8)
def _setup(device):
    try:
        with torch.cuda.device(device):
            return _Kernels(device)
    except Exception as exc:
        LOG.warning('W6A8 readout using native Comfy operations (%s)', type(exc).__name__)
        return None


class Readout:
    """The cast's pin can end after preparation. Never retain live VBAR views."""

    def __init__(self, w, kernels):
        self.device = w.device
        self.kernels = kernels
        if kernels is None:
            from comfy.quant_ops import QuantizedTensor

            self.weight = QuantizedTensor(w._qdata.clone(), w._layout_cls, w._params.clone())
        else:
            torch.cuda.current_stream(self.device).wait_event(kernels.ready)
            with kernels.scope():
                self.rhs = kernels.rhs(w._qdata, w._params.scale)
                self.channel = w._params.s_channel.clone()

    def _tile(self, x):
        if self.kernels is None:
            return torch.nn.functional.linear(_pad(x), self.weight)[: len(x)]
        with self.kernels.scope():
            return self.kernels.calculate(x, self.rhs, self.channel)

    def project(self, x):
        if x.device != self.device or x.dtype != torch.float32 or x.shape[1:] != (INNER,) or not len(x):
            raise RuntimeError('Unexpected W6A8 input')
        offset = 0
        limit = TILE
        out = None
        while offset < len(x):
            try:
                span = x[offset : offset + limit]
                part = self._tile(span)
            except torch.cuda.OutOfMemoryError:
                if limit <= MIN_ROTATION_ROWS:
                    raise
                limit //= 2
                continue
            if len(part) == len(x):
                return part
            if out is None:
                out = x.new_empty((len(x), OUTPUT))
            out[offset : offset + len(part)].copy_(part)
            offset += len(part)
            del part
        return out

    def heads(self, heads, width, primary_heads):
        if (
            heads * width != INNER
            or width != 128
            or not 0 < primary_heads < heads
            or (heads - primary_heads) * width > OUTPUT
        ):
            raise RuntimeError('Unexpected W6A8 head split')
        return HeadRows(self.device, primary_heads * width, self)

    def joint(self, left, right):
        if right.dtype == torch.float16:
            # copy_ casts into the final rotation input, no temporary right.float().
            joined = left.new_empty((len(left), INNER))
            joined[:, :left.shape[1]].copy_(left)
            joined[:, left.shape[1]:].copy_(right)
            return self.project(joined)
        return self.project(torch.cat((left, right), dim=1))


def prepare(linear, weight, options):
    if eligible(linear, options) and _valid(weight):
        return Readout(weight, _setup(weight.device))
    return None
