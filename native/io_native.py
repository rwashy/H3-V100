"""Optional SM70 stores for H3. Only the final window commit can change the residual."""
import logging
import threading
from functools import lru_cache
from pathlib import Path

import torch

from ..core.device_support import is_sm70_device

ENABLE_QKV = True
ENABLE_QK_INPLACE = True
ENABLE_MLP = True
ENABLE_MOD_HALF = True
_lock = threading.Lock()
_loaded = None
_attempted = False
_LIBRARY = Path(__file__).with_name("h3_v100_io_v1.dll")


def operators(device):
    global _attempted, _loaded
    if torch.is_grad_enabled() or not is_sm70_device(device):
        return None
    if _attempted:
        return _loaded
    with _lock:
        if not _attempted:
            try:
                ns = torch.ops.h3_v100_io_v1
                if not hasattr(ns, "fc2_gate"):
                    if not _LIBRARY.is_file():
                        _attempted = True
                        return None
                    torch.ops.load_library(str(_LIBRARY))
                if all(hasattr(ns, name) for name in ("qkv_out", "qk_inplace", "mod_half", "fc2_gate")):
                    _loaded = ns
            except (ImportError, OSError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("H3 fused stores unavailable: %s", type(exc).__name__)
            _attempted = True
    return _loaded


def qk_ops(device):
    from . import qk_native
    ops = operators(device)
    return ops if ops is not None and qk_native.available_for(device) else None


class RetryWindow(Exception):
    """A precondition changed before commit. Rebuild this window from the original rows."""


@lru_cache(maxsize=None)
def _matching_arithmetic(device):
    # Different PyTorch builds can contract addcmul. Test the installed rounding
    # once per GPU, without consuming the user's generation RNG.
    ops = operators(device)
    a = torch.arange(512, device=device, dtype=torch.float32).reshape(4, 128)
    x = (a - 299.75) / 257.
    g = (a[0] + .25) / 191.
    fc = ((a - 103.75) / 30151.).half()
    y = torch.empty_like(x)
    if not ops.fc2_gate(fc, x, g, y):
        return False
    expected = x.clone().addcmul_(fc.float().mul_(256.), g)
    if not torch.equal(y.view(torch.int32), expected.view(torch.int32)):
        return False
    return (ops.mod_half(x, g, g, fc) and
            torch.equal(fc.view(torch.int16), (x * (1. + g) + g).half().view(torch.int16)))


def mlp_ops(plan, x):
    if not ENABLE_MLP or x.dtype != torch.float32 or x.ndim != 2 or x.size(1) % 4:
        return None
    ops = operators(x.device)
    if ops is None or torch.cuda.is_current_stream_capturing():
        return None
    for table in (plan.gate, plan.shift, plan.scale):
        if (not torch.is_tensor(table) or table.device != x.device or table.ndim != 2
                or table.size(1) != x.size(1) or table.stride(1) != 1
                or table.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
            return None
    count = min(len(plan.gate), len(plan.shift), len(plan.scale))
    if any(type(r) is not int or not 0 <= r < count for _, _, r in plan.segments):
        return None
    return ops if _matching_arithmetic(x.device) else None


class Window:
    def __init__(self, ops, plan, rows, segments):
        self.ops, self.rows = ops, rows
        self.slices = [(a, b, plan.shift[r].float(), plan.scale[r].float(), plan.gate[r].float())
                       for a, b, r in segments]

    def input(self, h, start):
        if not ENABLE_MOD_HALF:
            return h
        out = torch.empty_like(h, dtype=torch.float16)
        if len(self.slices) == 1:
            _, _, shift, scale, _ = self.slices[0]
            if not self.ops.mod_half(h, shift, scale, out):
                raise RetryWindow
        else:
            for a, b, shift, scale, _ in self.slices:
                lo, hi = max(a-start, 0), min(b-start, len(h))
                if lo < hi and not self.ops.mod_half(h[lo:hi], shift, scale, out[lo:hi]):
                    raise RetryWindow
        return out

    def store(self, fc, out, start):
        if len(self.slices) == 1:
            gate = self.slices[0][-1]
            if not self.ops.fc2_gate(fc, self.rows[start:start+len(fc)], gate, out):
                raise RetryWindow
        else:
            for a, b, _, _, gate in self.slices:
                lo, hi = max(a-start, 0), min(b-start, len(fc))
                if lo < hi and not self.ops.fc2_gate(
                        fc[lo:hi], self.rows[start+lo:start+hi], gate, out[lo:hi]):
                    raise RetryWindow
