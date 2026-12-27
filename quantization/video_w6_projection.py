"""Two FP16 products for W6 video rows. Keep the FP32 audio path intact."""
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np
import torch

LOG = logging.getLogger('H3VideoW6Projection')


@lru_cache(maxsize=8)
def _setup(device):
    try:
        import cupy
        with cupy.cuda.Device(device.index):
            source = Path(__file__).with_suffix('.cu').read_text(encoding='utf8')
            op = cupy.RawKernel(source, 'split_dense', options=('--std=c++14',))
            op.compile()
        return cupy, op
    except Exception as error:
        LOG.warning('W6 video split unavailable, using dense FP32 (%s)', type(error).__name__)
        return None


def prepare(dense):
    from .fp8_output_projection import Prepared, _RESIDUAL_FACTOR
    if (type(dense) is not torch.Tensor or dense.dtype != torch.float32 or not dense.is_cuda
            or dense.ndim != 2 or dense.size(0) != 5376 or not 128 <= dense.size(1) <= 7168
            or dense.size(1) % 128 or dense.stride(1) != 1 or dense.stride(0) > 7168
            or dense.stride(0) < dense.size(1) or torch.is_grad_enabled()
            or _RESIDUAL_FACTOR != 4096. or torch.backends.cuda.matmul.allow_fp16_accumulation
            or torch.cuda.get_device_capability(dense.device) != (7, 0)
            or torch.cuda.is_current_stream_capturing()):
        return dense
    setup = _setup(dense.device)
    if not setup:
        return dense
    cupy, op = setup
    rows, width = dense.shape
    try:
        high = torch.empty(dense.shape, dtype=torch.float16, device=dense.device)
        low = torch.empty_like(high)
        bad = torch.zeros((), dtype=torch.int32, device=dense.device)
        stream = torch.cuda.current_stream(dense.device)
        with cupy.cuda.Device(dense.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            ptrs = tuple(np.uint64(t.data_ptr()) for t in (dense, high, low, bad))
            op(((width + 255) // 256, rows), (256,),
               ptrs + (np.int32(width), np.int32(dense.stride(0)), np.int32(rows)))
        if not bad.item():
            return Prepared(dense, high, 1., low)
    except torch.cuda.OutOfMemoryError:
        pass
    return dense
