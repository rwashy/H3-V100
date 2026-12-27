"""W4 reference replay on SM70. Keep the packed GEMM and original RoPE positions."""
from functools import lru_cache
from pathlib import Path
import logging
import math
import numpy as np
import torch
from ..core.device_support import is_sm70_device

ENABLED = True

@lru_cache(maxsize=4)
def _kernel(device):
    try:
        import cupy
        with cupy.cuda.Device(device.index):
            # Pass bytes so CUDA does not have to open a non-ASCII installation path.
            mod = cupy.cuda.function.Module()
            mod.load((Path(__file__).resolve().parents[1] / "native" / 'compact_qk.cubin').read_bytes())
            return cupy, mod, mod.get_function('image_compact_qk')
    except Exception as error:
        logging.getLogger(__name__).warning('W4 compact QKV unavailable: %s', type(error).__name__)
        return None

def compact(q,k,v,rope,qw,kw,eps,span):
    # Called exclusively after the W4 QK, rope and architecture checks in prepare.
    if not isinstance(span, tuple) or len(span)!=2 or any(type(n) is not int for n in span):
        return None
    a,b = span
    t,d = q.shape
    if (not 0<=a<b<=t or b-a>=t or t*3*d>2147483647 or not is_sm70_device(q.device)
            or not math.isfinite(eps) or eps<=0 or rope.is_neg()
            or any(w.numel()!=128 or w.dtype!=torch.float32 or w.device!=q.device
                   or w.is_neg() or not w.is_contiguous() for w in (qw,kw))
            or any(x.is_neg() or x.stride()!=(3*d,1) for x in (q,k,v))
            or k.data_ptr()!=q.data_ptr()+2*d or v.data_ptr()!=q.data_ptr()+4*d):
        return None
    kernel = _kernel(q.device)
    if kernel is None:
        return None
    cupy,_,fn = kernel
    try:
        qc=q.new_empty((t-(b-a),56,128))
        kc=q.new_empty((t,56,128))
        vc=q.new_empty((t,56,128))
    except torch.cuda.OutOfMemoryError:
        return None
    args=tuple(np.uint64(x.data_ptr()) for x in (q,rope,qw,kw,qc,kc,vc))
    args+=tuple(np.int32(x) for x in (t,56,a,b,rope.size(3)*2))+(np.float32(eps),)
    with cupy.cuda.Device(q.device.index), cupy.cuda.ExternalStream(torch.cuda.current_stream(q.device).cuda_stream):
        fn(((t*56+3)//4,), (128,), args)
    return qc,kc,vc
