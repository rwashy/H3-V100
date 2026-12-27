"""Optional single-stream SM70 kernels, with eager fallbacks for unsupported layouts."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def library():
    try:
        lib=c.CDLL(str(Path(__file__).with_name('volta_checks.dll')))
        p,i,f=c.c_void_p,c.c_int,c.c_float
        lib.verify_tile.argtypes=[p,p,p,f,f,i,p,p]
        lib.top.argtypes=[p,p,i,i,i,i,i,i,p]
        return lib
    except (OSError,AttributeError):
        return None

def verify(dense,raw,scale,terms,tile):
    if (len(terms)!=1 or not dense.is_cuda or dense.ndim!=2 or dense.shape!=raw.shape
            or dense.dtype!=torch.float32 or raw.dtype!=torch.float16
            or not raw.is_contiguous() or not dense.is_contiguous() or dense.device!=raw.device
            or torch.cuda.get_device_capability(dense.device)!=(7,0)
            or tile<=0 or tile*dense.shape[1]>=2**31 or type(scale) not in (int,float)):
        return None
    up,down,gain=terms[0]
    if (up.ndim!=2 or down.ndim!=2 or up.shape[0]!=dense.size(0) or down.shape[1]!=dense.size(1) or
        type(gain) not in (int,float) or up.dtype!=torch.float32 or down.dtype!=torch.float32
        or up.device!=dense.device or down.device!=dense.device or torch.is_autocast_enabled()
        or torch.cuda.is_current_stream_capturing() or library() is None):
        return None
    with torch.cuda.device(dense.device):
        stream=torch.cuda.current_stream().cuda_stream
        bad=torch.zeros(1,device=dense.device,dtype=torch.int32)
        for i in range(0,len(dense),tile):
            sl=slice(i,i+tile)
            delta=(up[sl]@down).contiguous()
            err=library().verify_tile(dense[sl].data_ptr(),raw[sl].data_ptr(),delta.data_ptr(),
                scale,gain,delta.numel(),bad.data_ptr(),stream)
            del delta
            if err:return None
        return not bool(bad.item())

def top(score,keep,prefix,first):
    if (not score.is_cuda or score.ndim!=4 or score.size(0)!=1 or score.dtype!=torch.float32
            or not score.is_contiguous() or not 0<keep<=score.size(3)<=2048
            or score.numel()>=2**31 or torch.cuda.get_device_capability(score.device)!=(7,0)
            or library() is None):
        return None
    with torch.cuda.device(score.device):
        out=score.new_empty((*score.shape[:-1],keep),dtype=torch.int64)
        err=library().top(score.data_ptr(),out.data_ptr(),*score.shape[1:],keep,prefix,first,
                          torch.cuda.current_stream().cuda_stream)
        return None if err else out
