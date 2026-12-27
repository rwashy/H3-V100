"""Reconstruct the secondary FP32 columns from the current unmerged adapter.

No persistent weight or relay cache. The original FP32 shard lives until
the worker accepts its reconstruction. Only CPU data crosses the boundary.
"""
import ctypes as c
from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
import torch
from . import fp8_output_projection as fp
from .fp8_pages import ACTIVE

@lru_cache(maxsize=1)
def kernel():
    try:
        fn=c.CDLL(str((Path(__file__).resolve().parents[1] / "native" / 'h3_weight_compare.dll'))).compare_words
        fn.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_void_p]
        fn.restype=c.c_int
        return fn
    except (OSError,AttributeError):
        return None

def signature(dense):
    n=dense.numel()
    if (not dense.is_cuda or dense.dtype!=torch.float32 or not dense.is_contiguous()
            or not 0<n<=100000000 or kernel() is None
            or torch.cuda.current_device()!=dense.device.index):return None
    words=torch.empty(((n+4095)//4096)*16,dtype=torch.int32,device=dense.device)
    if kernel()(dense.data_ptr(),words.data_ptr(),n,torch.cuda.current_stream().cuda_stream):
        return None
    return words.cpu()

@dataclass(frozen=True)
class Packet:
    data: torch.Tensor
    factors: fp.HostFactors
    expected: torch.Tensor

def packet(source,pool,left,right):
    if (ACTIVE.get() is None or not isinstance(left.factors,fp.HostFactors)
            or not isinstance(right.factors,fp.HostFactors)
            or not left.factors.base.is_cuda or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(source.device)!=(7,0)
            or torch.is_autocast_enabled()):
        return None
    host=right.factors
    parts=(host.base,host.up,host.down)
    if (host.base.shape!=source.shape or host.base.dtype!=torch.float8_e4m3fn
            or any(t.device.type!='cpu' for t in parts)
            or host.up.dtype!=torch.bfloat16 or host.down.dtype!=torch.bfloat16
            or host.up.shape[0]!=source.size(0) or host.down.shape[1]!=source.size(1)
            or host.up.shape[1]!=host.down.shape[0] or torch.is_autocast_enabled()
            or source.size(1)%128 or source.numel()<1024**2):return None
    size=sum(t.nbytes for t in parts)
    if size*2>source.nbytes or size>pool.weight_bytes:return None
    expected=signature(source)
    if expected is None:return None
    buf=pool.raw_view(torch.uint8,(size,))
    if not buf.is_pinned():return None
    for dst,t in zip(buf.split([p.nbytes for p in parts]),parts):
        dst.view(t.dtype).view(t.shape).copy_(t)
    return Packet(buf,host,expected)

def rebuild(device,p):
    if (torch.cuda.get_device_capability(device)!=(7,0)
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled()
            or torch.cuda.mem_get_info(device)[0]<fp._prepare_bytes(p.factors.base.numel(),True,True)+p.data.nbytes):
        return False
    host=p.factors
    parts=(host.base,host.up,host.down)
    data=p.data.to(device=device,non_blocking=True)
    raw,u,v=[b.view(t.dtype).view(t.shape) for b,t in zip(data.split([t.nbytes for t in parts]),parts)]
    up,down=u.float(),v.float()
    dense=(up@down).mul_(host.gain)
    # Preserve separate FP32 scale, gain and addition, also for audio.
    for i in range(0,len(dense),1024):
        sl=slice(i,i+1024)
        dense[sl].add_(raw[sl].half().float().mul_(host.base_scale))
    actual=signature(dense)
    if actual is None or not torch.equal(p.expected,actual):return False
    # Retain the ordinary finite/adapter verification and downcast guard.
    factors=replace(host,base=raw,up=up,down=down)
    result=fp.prepare(dense,fp.MergedScale(host.base_scale,factors))
    return result if isinstance(result,fp.Prepared) and result.adapter is not None else False

def receive(device,p):
    with torch.cuda.device(device):
        try:
            return rebuild(device,p)
        except torch.cuda.OutOfMemoryError:
            return False
        finally:
            torch.cuda.synchronize(device)

def send(source,pool,left,right,out0,submit,local=None):
    from ..multigpu import dual_projection as dp
    if local is not None:
        from . import fp8_relay
        pair=fp8_relay.prepare(out0,source,left,local,submit)
        if pair is not None:return pair
    state=ACTIVE.get()
    try:
        item=packet(source,pool,left,right)
    except torch.cuda.OutOfMemoryError:
        item=None
    if item is not None:
        future=submit(item)
        try:
            primary=fp.prepare(out0,left)
        finally:
            secondary=future.result()
        if secondary is not False:
            state.stats['peer_verified']+=1
            state.stats['peer_payload_bytes']+=item.data.numel()
            state.stats['peer_source_bytes']+=source.nbytes
            return primary,secondary
        state.stats['peer_retry']+=1
        ordinary=dp.stage(source,pool,left,right)
        return primary,submit(replace(ordinary,left=None)).result()
    return dp.finish(out0,dp.stage(source,pool,left,right),submit)
