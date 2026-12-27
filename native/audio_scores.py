"""Fused FP32 score update for the streaming H3 audio path on Volta."""
import ctypes
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def library():
    try:
        op = ctypes.CDLL(str(Path(__file__).with_name("h3_audio_scores.dll"))).apply
        p, i = ctypes.c_void_p, ctypes.c_int
        op.argtypes = [p, p, p, i, i, ctypes.c_float, i, p]
        op.restype = i
        return op
    except (OSError, AttributeError):
        return None

def fused(scores, prior, scale):
    # Only private, temporary score and running-max buffers are overwritten.
    if (not scores.is_cuda or scores.device != prior.device or
            scores.dtype != torch.float32 or prior.dtype != torch.float32 or
            scores.requires_grad or prior.requires_grad or
            scores.ndim != 4 or not 0 < scores.size(-1) <= 1024 or
            prior.shape != (*scores.shape[:-1], 1) or not 0 < prior.numel() < 2**31 or
            not scores.is_contiguous() or not prior.is_contiguous() or
            torch.cuda.get_device_capability(scores.device) != (7, 0)):
        return None
    op = library()
    if op is None:
        return None
    with torch.cuda.device(scores.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        correction = torch.empty_like(prior)
        status = op(scores.data_ptr(), prior.data_ptr(), correction.data_ptr(),
                    prior.numel(), scores.size(-1), scale, 0,
                    torch.cuda.current_stream().cuda_stream)
        if status:
            # Do not retry with possibly mutated buffers after a launch error.
            raise RuntimeError(f"H3 audio score update failed ({status})")
    return scores, prior, correction

def update(scores, prior, scale):
    out = fused(scores, prior, scale)
    if out is not None:
        return out
    scores.mul_(scale)
    new = torch.maximum(prior, scores.amax(dim=-1, keepdim=True))
    return torch.exp(scores - new), new, torch.exp(prior - new)
