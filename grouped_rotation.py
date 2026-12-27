"""Optional fused ConvRot256 unpack for FP16 projections on SM70."""
import logging
from pathlib import Path

import numpy as np
import torch

LOG = logging.getLogger('H3GroupedRotation')
THREADS = 128


def _geometry(bits, raw, relative, channel, table, book, dest):
    if bits not in (4, 6) or dest.ndim != 2:
        return False
    rows, width = dest.shape
    # A warp handles two whole rotations. The vector loads require 8-byte
    # alignment even for a contiguous view into a larger Comfy allocation.
    if (dest.dtype != torch.float16 or not dest.is_cuda or width % 256 or rows <= 0
            or width <= 0 or rows*width >= 2**31 or rows*width % (16 * THREADS)
            or (bits == 6 and book is not None) or torch.backends.cuda.matmul.allow_fp16_accumulation):
        return False
    operands = [(raw, torch.int8, (rows, width * bits // 8), 8),
                (relative, torch.float8_e4m3fn, (rows, width // (16 if bits == 4 else 32)), 1),
                (channel, torch.float32, (rows,), 4),
                (table, torch.float32, (256,), 4),
                (dest, torch.float16, (rows, width), 16)]
    if bits == 4:
        operands.append((book, torch.float32, (16,), 4))
    return all(isinstance(t, torch.Tensor) and t.device == dest.device and t.dtype == dt
               and tuple(t.shape) == shape and t.is_contiguous() and not t.data_ptr() % align
               for t, dt, shape, align in operands)


def run(resources, raw, relative, channel, book, dest):
    plan = getattr(resources, 'rotation_plan', None)
    if plan is None or dest.dtype != torch.float16:
        return False
    bits, op = plan
    if (resources.device != dest.device or torch.is_grad_enabled()
            or not _geometry(bits, raw, relative, channel, resources.table, book, dest)):
        return False
    cupy = resources.cupy
    stream = torch.cuda.current_stream(dest.device)
    with cupy.cuda.Device(dest.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
        ptrs = tuple(np.uint64(t.data_ptr() if t is not None else 0)
                     for t in (raw, relative, channel, resources.table, book, dest))
        op((dest.numel() // (16 * THREADS),), (THREADS,), ptrs + (np.int32(dest.size(1)),))
    return True


def setup(resources, bits):
    """Validate the installed rotation and quantization before initial use."""
    resources.rotation_plan = None
    device = resources.device
    if (torch.cuda.get_device_capability(device) != (7, 0) or torch.cuda.is_current_stream_capturing()
            or torch.backends.cuda.matmul.allow_fp16_accumulation):
        return
    try:
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
        source = Path(__file__).with_suffix('.cu').read_text(encoding='utf8')
        op = resources.cupy.RawKernel(source, 'rot' + str(bits), options=('--std=c++14', '--fmad=false'))
        op.compile()
        # Use a local generator. Never change workflow RNG state for a probe.
        with torch.no_grad():
            gen = torch.Generator(device=device).manual_seed(917)
            raw = torch.randint(-128, 128, (128, 512*bits//8), device=device, dtype=torch.int8, generator=gen)
            group = 16 if bits == 4 else 32
            scale = 128. if bits == 4 else 4.
            rel = (torch.rand((128, 512//group), device=device, generator=gen)*scale).to(torch.float8_e4m3fn)
            channel = torch.rand(128, device=device, generator=gen) * .0003
            channel[0] = 0.
            book = torch.linspace(-1., 1., 16, device=device) if bits == 4 else None
            ref = dequantize_w4a8_int8_weight(raw, rel, channel, codebook=book, group_size=group,
                                             convrot_groupsize=256, output_dtype=torch.float16)
            dest = torch.empty((128, 512), device=device, dtype=torch.float16)
            resources.rotation_plan = (bits, op)
            if not run(resources, raw, rel, channel, book, dest) or not torch.equal(
                    ref.view(torch.int16), dest.view(torch.int16)):
                raise ValueError('installed ConvRot256 output differs')
    except Exception as error:
        resources.rotation_plan = None
        LOG.warning('W%d rotation fusion unavailable, using the tiled decoder (%s)',
                    bits, type(error).__name__)
