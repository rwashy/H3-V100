"""Fused ALS weight-scale refinement. Enabled by individual packer parity checks."""
from pathlib import Path

import numpy as np
import torch


def build(cupy, bits):
    source = Path(__file__).with_suffix('.cu').read_text(encoding='utf8')
    op = cupy.RawKernel(source, 'refine_w' + str(bits), options=('--std=c++14', '--fmad=false'))
    op.compile()
    return op


def run(op, rotated, book=None):
    n, groups, width = rotated.shape
    if (rotated.dtype != torch.float32 or not rotated.is_contiguous() or not rotated.is_cuda
            or not n or not groups or width != (32 if book is None else 16)
            or groups * width % 256 or rotated.numel() >= 2**31):
        raise ValueError('Unexpected W4/W6 group layout')
    if book is not None and (book.device != rotated.device or book.dtype != torch.float32
                             or not book.is_contiguous() or book.numel() != 16):
        raise ValueError('Invalid W4 level table')
    scale = rotated.new_empty((n, groups))
    peaks = torch.empty_like(scale)
    args = tuple(np.uint64(t.data_ptr() if t is not None else 0)
                 for t in (rotated, book, scale, peaks)) + (np.int32(rotated.numel()),)
    op((rotated.numel() // 256,), (256,), args)
    channel = (peaks.amax(1) / 127.).clamp_(min=1.e-8)
    return scale.unsqueeze(-1), channel
