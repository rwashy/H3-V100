"""SM70 only. Consume the existing FP16 adapter GEMM output in place."""
import ctypes as c
from functools import lru_cache
import math
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def library():
    try:
        lib=c.CDLL(str((Path(__file__).resolve().parents[1] / "native" / "fp8_merge.dll")))
        p=c.c_void_p
        lib.merge_fp8.argtypes=[p,p,p,c.c_float,c.c_int,p]
        lib.merge_fp8.restype=c.c_int
        return lib
    except (OSError,AttributeError):
        return None

def finish(raw,scale,delta,gain):
    if (raw.dtype!=torch.float8_e4m3fn or scale.dtype!=torch.float32 or scale.numel()!=1
            or delta.dtype!=torch.float16 or raw.shape!=delta.shape or raw.numel()%4
            or not 0<raw.numel()<2**31 or not raw.is_contiguous() or not delta.is_contiguous()
            or not raw.is_cuda or raw.device!=delta.device or raw.device!=scale.device
            or not math.isfinite(gain) or abs(gain)>65504 or library() is None):
        return None
    with torch.cuda.device(raw.device):
        if torch.cuda.get_device_capability(raw.device)!=(7,0) or torch.cuda.is_current_stream_capturing():
            return None
        rc=library().merge_fp8(raw.data_ptr(),delta.data_ptr(),scale.data_ptr(),gain,
                               raw.numel(),torch.cuda.current_stream().cuda_stream)
        return delta if rc==0 else None

def eligible(patch):
    # Only called for ordinary LoRA entries validated by lora_precision._policy.
    if (patch.prepared_patches is not None or torch.is_grad_enabled() or torch.is_autocast_enabled()
            or library() is None):return None
    entries=patch.patches[patch.key]
    if len(entries)!=1:return None
    strength,op,model,offset,fn=entries[0]
    up,down,alpha,mid,dora,reshape=op.weights
    if (model!=1 or any(t is not None for t in (offset,fn,mid,dora,reshape))
            or type(strength) not in (float,int) or not 0<down.size(0)<=1024
            or (alpha is not None and type(alpha) not in (float,int))
            or any(t.device.type!='cpu' or t.layout!=torch.strided
                   or t.dtype not in (torch.float16,torch.bfloat16,torch.float32) for t in (up,down))):
        return None
    gain=strength*(alpha/down.size(0) if alpha is not None else 1.)
    if not math.isfinite(gain) or abs(gain)>65504:return None
    return up,down,gain

def apply(linear,src,device):
    values=eligible(linear.weight_lowvram_function)
    if values is None:return None
    from .fp8_pages import ACTIVE
    state=ACTIVE.get()
    if state is not None:
        from .fp8_triplet import compact,multiply
        buf=compact(linear,device,values,state)
        if buf is not None:
            result=multiply(src,device,buf,values[2],state)
            if result is not None:return result
        from .fp8_factors import packed
        moved=packed(linear.weight_lowvram_function,device,values,state)
        if moved is not None:values=moved
    return merge(src,device,*values)

def merge(src,device,up,down,gain):
    if (src._qdata.device!=device or src._qdata.dtype!=torch.float8_e4m3fn
            or src._qdata.ndim!=2):return None
    from comfy.model_management import cast_to_device
    left=cast_to_device(up,device,torch.float16)
    right=cast_to_device(down,device,torch.float16)
    delta=torch.mm(left,right)
    return finish(src._qdata,src._params.scale,delta,gain)
