"""Bit-exact storage on the secondary owner. Keep the native Q/K API unchanged."""
from functools import lru_cache
import torch

_SOURCE = r"""
extern "C" __global__ void pack_pairs(const uint4* src, uint2* dst, int n, int* bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 t = src[i];
    if (t.x != t.w || t.y != (t.z ^ 0x80000000u)) atomicExch(bad,1);
    dst[i] = make_uint2(t.x,t.z);
}
extern "C" __global__ void expand_pairs(const uint2* src, uint4* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint2 t = src[i];
    dst[i] = make_uint4(t.x,t.y ^ 0x80000000u,t.y,t.x);
}
"""

@lru_cache(maxsize=8)
def _ops(index):
    try:
        import cupy as cp
        import numpy as np
        with cp.cuda.Device(index):
            mod=cp.RawModule(code=_SOURCE,options=('--std=c++14',))
            return cp,np,mod.get_function('pack_pairs'),mod.get_function('expand_pairs')
    except Exception:
        return None

def _run(ops,x,out,bad=None):
    cp,np,pack,expand=ops
    n=x.numel()//(4 if bad is not None else 2)
    args=(np.uint64(x.data_ptr()),np.uint64(out.data_ptr()),np.int32(n))
    if bad is not None:args+=(np.uint64(bad.data_ptr()),)
    stream=torch.cuda.current_stream(x.device)
    with cp.cuda.Device(x.device.index),cp.cuda.ExternalStream(stream.cuda_stream):
        (pack if bad is not None else expand)(((n+255)//256,), (256,), args)

class Packed:
    """All secondary consumers slice on the token axis before normalization."""
    def __init__(self,ops,data):
        self.ops,self.data=ops,data
        self.window=None
        self.start=0

    def __getitem__(self,key):
        # Adjacent projection tiles share an immutable 6 MiB expansion.
        # Never overwrite a page that may still be read on a CUDA stream.
        axis,rows=key
        if axis!=slice(None) or not isinstance(rows,slice) or rows.step not in (1,None):
            raise IndexError('Expected a contiguous RoPE token window')
        lo,hi,_=rows.indices(self.data.size(1))
        if self.window is not None and self.start<=lo and hi<=self.start+self.window.size(1):
            return self.window[:,lo-self.start:hi-self.start]
        self.window=None
        stop=min(self.data.size(1),max(hi,lo+8192))
        try:
            page=self._expand(self.data[:,lo:stop])
        except torch.cuda.OutOfMemoryError:
            if stop<=hi:raise
            return self._expand(self.data[key])
        self.start,self.window=lo,page
        return page[:,:hi-lo]

    def _expand(self,part):
        out=part.new_empty((*part.shape[:-1],2,2))
        if part.numel():_run(self.ops,part,out)
        return out

def compress(table):
    if (table.ndim!=6 or table.shape[0]!=1 or tuple(table.shape[2:])!=(1,48,2,2)
            or not table.is_cuda or table.dtype!=torch.float32 or not table.is_contiguous()
            or table.data_ptr()%16 or not table.numel() or torch.is_grad_enabled()):
        return None
    with torch.cuda.device(table.device):
        if torch.cuda.is_current_stream_capturing():return None
        ops=_ops(table.device.index)
        if ops is None:return None
        try:
            data=table.new_empty(table.shape[:-1])
            bad=table.new_zeros((),dtype=torch.int32)
        except torch.cuda.OutOfMemoryError:
            return None
        _run(ops,table,data,bad)
        if bad.item():return None
        return Packed(ops,data)
