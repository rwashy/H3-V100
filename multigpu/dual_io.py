"""Optional SM70 input packing and output merge for the two-GPU H3 path.

Only the disposable Norm1 result may be packed, after admission. The residual
stays in its root allocation until the original transaction has completed.
"""
import logging
import threading
from functools import lru_cache
from pathlib import Path

import torch
from ..core.device_support import is_sm70_device
from ..quantization.weight_profile import WINDOWED_VIDEO_PROFILES

ENABLE_PACK = True
ENABLE_MERGE = True
_LIBRARY = (Path(__file__).resolve().parents[1] / "native" / "h3_v100_dual_io_v1.dll")
_lock = threading.Lock()
_attempted = False
_loaded = None


def operators(device):
    global _attempted, _loaded
    if not is_sm70_device(device) or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing():
        return None
    if _attempted:
        return _loaded
    with _lock:
        if not _attempted:
            try:
                ns = torch.ops.h3_v100_dual_io_v1
                if not hasattr(ns, 'pack'):
                    if not _LIBRARY.is_file():
                        _attempted = True
                        return None
                    torch.ops.load_library(str(_LIBRARY))
                if hasattr(ns, 'pack') and hasattr(ns, 'merge'):
                    _loaded = ns
            except (ImportError, OSError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("H3 dual I/O unavailable: %s", type(exc).__name__)
            _attempted = True
    return _loaded


def _half_view(h):
    return h.view(torch.float16).view(-1)[:h.numel()].view(h.shape)


@lru_cache(maxsize=None)
def compatible(device):
    ops = operators(device)
    if ops is None:
        return False
    v = torch.arange(17*128, device=device, dtype=torch.float32).reshape(17,128)
    h = (v - 197.25) / 271.
    s, g = (v[:2] - 117.75) / 179., (v[:2] - 52.5) / 211.
    expected = h.clone()
    for a,b,r in ((0,3,1),(3,17,0)):
        expected[a:b].mul_(1.+g[r]).add_(s[r])
    scratch = torch.empty_like(h[:2])
    if not ops.pack(h,s,g,scratch,[3,1,17,0]):
        return False
    if not torch.equal(_half_view(h).view(torch.int16),expected.mul_(.0625).half().view(torch.int16)):
        return False
    return (ops.merge(v,expected,None,None,h)
            and torch.equal(h.view(torch.int32), (v+expected).mul_(16.).view(torch.int32)))


def checked_ops(device):
    ops = operators(device)
    return ops if ops is not None and compatible(device) else None


def original(plan, h):
    if plan is None:
        return h
    from comfy.ldm.minimax.model import _mod_scale_shift
    return _mod_scale_shift(h, plan.shift, plan.scale, plan.segments)


class Input:
    def __init__(self, ops, shift, scale, segments, spans):
        self.ops, self.shift, self.scale = ops, shift, scale
        self.segments, self.spans = segments, spans

    def prepare(self, h, scratch, transaction):
        # Construct the alias before any mutation. Only the FP16 prefix will
        # be consumed, and both GPUs finish QKV before h receives FP32 ranges.
        view = _half_view(h)
        shift = self.shift.float().contiguous()
        scale = self.scale.float().contiguous()
        if self.ops.pack(h, shift, scale, scratch, self.spans):
            transaction.mark_partial_target_write()
            return view
        original(self, h)
        return None


def plan(block, state, x, h, shift, scale, segments, options):
    if (not ENABLE_PACK or state is None or not h.is_cuda or h.dtype != torch.float32
            or torch.is_grad_enabled() or h.ndim != 2 or h.shape != x.shape
            or x.device != h.device or not h.is_contiguous() or not x.is_contiguous()
            or h.size(1) % 4 or not h.numel() or h._base is not None
            or abs(h.data_ptr()-x.data_ptr()) < h.numel()*h.element_size()
            or getattr(state, 'weight_profile', None) not in WINDOWED_VIDEO_PROFILES
            or getattr(state, 'active_residual_checkpoint', None) is not None):
        return None
    # A wrapped attention call or hook must see the normal modulated input.
    attn = block.attn
    fn = getattr(attn.forward, '__func__', None)
    if (fn is None or getattr(fn, '_dual_io_code', None) is not getattr(fn, '__code__', False)
            or getattr(fn, '_dual_io_state', None) is not state
            or attn._forward_hooks or attn._forward_pre_hooks
            or block.norm1._forward_hooks or block.norm1._forward_pre_hooks
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
            or state._base_bypass_reason(h, options) is not None):
        return None
    if (not isinstance(segments, (list,tuple)) or not segments
            or not all(torch.is_tensor(t) and t.device == x.device and t.ndim == 2
                       and t.size(1) == h.size(1) and t.dtype in (torch.float32,torch.float16,torch.bfloat16)
                       for t in (shift, scale)) or shift.shape != scale.shape):
        return None
    spans = []
    cursor = 0
    for a,b,r in segments:
        if (type(a) is not int or type(b) is not int or type(r) is not int
                or a != cursor or not a <= b <= len(h) or not 0 <= r < len(shift)):
            return None
        if a != b:
            spans.extend((b,r))
        cursor = b
    if cursor != len(h):
        return None
    ops = checked_ops(h.device)
    return Input(ops, shift, scale, segments, spans) if ops is not None else None


def output_ops(target, residual_sink):
    if (not ENABLE_MERGE or residual_sink is not None or not torch.is_tensor(target)
            or not target.is_cuda or target.dtype != torch.float32 or target.ndim != 2
            or target.size(1) % 4 or not target.is_contiguous()):
        return None
    return checked_ops(target.device)
