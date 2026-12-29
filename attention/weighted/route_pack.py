"""Create a 32-bit membership map, then materialize ordered CSR after Spark."""
from functools import lru_cache
from pathlib import Path
import logging
import math
import threading

import torch

LOG = logging.getLogger("H3WeightedSOL")
_LOCK = threading.Lock()
_INT_MAX = 2**31 - 1
RANK_ROWS = 160


@lru_cache(maxsize=1)
def _load():
    with _LOCK:
        try:
            ops = torch.ops.h3_sol_compact_v1
            if not hasattr(ops, "emit"):
                torch.ops.load_library(str(Path(__file__).resolve().parents[2] / "native/h3_sol_compact_v1.dll"))
            if not all(hasattr(ops, name) for name in ("emit", "expand")):
                raise RuntimeError("Incomplete compact SOL extension")
            return ops
        except (AttributeError, OSError, RuntimeError) as exc:
            LOG.warning("Compact SOL unavailable. Keeping original mask packing. %s", type(exc).__name__)
            return None


def supported(tokens, heads, prefix, budget):
    # Same bounds as the weighted node, plus the native indexing limits.
    if heads < 1 or not 0 <= prefix < tokens or not 0 < budget < 1:
        return False
    blocks, p = math.ceil(tokens / 64), math.ceil(prefix / 64)
    video = blocks - p
    target = math.ceil(budget * video)
    if tokens // 64 - p < 16 or target < 3 or blocks > 65536:
        return False
    if heads * blocks >= _INT_MAX // 32 or heads * blocks * math.ceil(blocks / 32) > _INT_MAX:
        return False
    return heads * video * (p + target) <= _INT_MAX and heads * min(video, RANK_ROWS) * blocks <= _INT_MAX


def available(tokens, heads, prefix, budget, device):
    return (device is not None and supported(tokens, heads, prefix, budget)
            and torch.cuda.get_device_capability(device) == (7, 0) and _load() is not None)


def verified_tensor(t):
    return t.is_contiguous() or (t.stride(-1)==1 and t.stride(1)==128
                                 and t.stride(2)==t.size(1)*128)

def verified_layout(q,k,v):
    return verified_tensor(q) and verified_tensor(k) and verified_tensor(v)


def buffers(q, blocks):
    heads = q.size(1)
    bits = torch.zeros((1, heads, blocks, math.ceil(blocks / 32)), device=q.device, dtype=torch.int32)
    counts = bits.new_zeros((heads * blocks,))
    return bits, counts


def emit(order, high, ranked, buffers, first, low, average):
    _load().emit(order.contiguous(), high.contiguous(), ranked.contiguous(),
                 *buffers, first, low, average)


def finish(packed):
    (bits, counts), entries = packed
    row = counts.new_empty((counts.numel() + 1,))
    row[:1].zero_()
    torch.cumsum(counts, dim=0, out=row[1:], dtype=torch.int32)
    offsets = _load().expand(bits, row, entries)
    return row, offsets, bits
