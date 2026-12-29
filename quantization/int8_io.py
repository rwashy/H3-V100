"""Optional SM70 IO fusion. Keep Comfy's inverse GEMM and patch order."""
from functools import lru_cache
import math
import torch

# NVRTC, deliberately header-free. Preserve both FP16 roundings, no FMA.
_SOURCE = r"""
extern "C" __global__ void scale_rows(const signed char* q, const float* s, float* dst, int n, int cols) {
    int i = (blockIdx.x*blockDim.x + threadIdx.x)*4;
    if(i >= n) return;
    char4 x = *reinterpret_cast<const char4*>(q+i);
    float a = s[i/cols];
    *reinterpret_cast<float4*>(dst+i) = make_float4(x.x*a,x.y*a,x.z*a,x.w*a);
}
extern "C" __global__ void add32(float* w, const float* d, float gain, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < n) w[i] = __fadd_rn(w[i], __fmul_rn(d[i],gain));
}
__device__ __forceinline__ unsigned short update(unsigned short b,unsigned short d,float g) {
    float t;
    unsigned short h,r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(t) : "h"(d));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(t*g));
    asm("add.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(b), "h"(h));
    return r;
}
extern "C" __global__ void add16(ushort2* w, const ushort2* d, float gain, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i*2 >= n) return;
    ushort2 b=w[i], v=d[i];
    w[i]=make_ushort2(update(b.x,v.x,gain),update(b.y,v.y,gain));
}
"""

@lru_cache(maxsize=4)
def _kernels(index):
    try:
        import cupy
        import numpy
        with cupy.cuda.Device(index):
            mod = cupy.RawModule(code=_SOURCE, options=('--std=c++14',))
            return (cupy, numpy, mod.get_function('scale_rows'),
                    mod.get_function('add16'), mod.get_function('add32'))
    except Exception:
        # No tensors have been changed. A missing compiler is optional.
        return None


def resources(x):
    from .video_int8_decode import _ACTIVE
    if (_ACTIVE.get() != x.device or not x.is_cuda or torch.is_grad_enabled()
            or not x.is_contiguous() or x.data_ptr() % 4
            or torch.cuda.get_device_capability(x.device) != (7, 0)):
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        return _kernels(x.device.index)


def scale(ops, q, s, dst):
    cp, np, kernel, _, _ = ops
    stream = torch.cuda.current_stream(q.device)
    with cp.cuda.Device(q.device.index), cp.cuda.ExternalStream(stream.cuda_stream):
        kernel(((q.numel()+1023)//1024,), (256,),
               (np.uint64(q.data_ptr()), np.uint64(s.data_ptr()), np.uint64(dst.data_ptr()),
                np.int32(q.numel()), np.int32(q.shape[1])))


def merge(patch, w):
    from .video_int8_decode import _SHAPES
    if (tuple(w.shape) not in _SHAPES or w.dtype not in (torch.float16, torch.float32)
            or patch.prepared_patches is not None or torch.is_autocast_enabled()):
        return False
    ops = resources(w)
    if ops is None:
        return False
    from comfy.weight_adapter.lora import LoRAAdapter
    from comfy.model_management import cast_to_device
    from .lora_precision import _ordinary_entries
    entries = patch.patches[patch.key]
    if not _ordinary_entries(entries, w, LoRAAdapter):
        return False
    # Validate the entire stack before committing anything. No derived tensors
    # or adapter identities survive this call. Never retry a mutated output.
    args = []
    for strength, op, _, _, _ in entries:
        up, down, alpha = op.weights[:3]
        if (not isinstance(strength, (float,int)) or not (-1e8 < strength < 1e8)
                or (alpha is not None and (not isinstance(alpha,(float,int)) or not (-1e8 < alpha < 1e8)))
                or any(type(f) is not torch.Tensor or f.dtype not in
                       (torch.bfloat16, torch.float16, torch.float32) for f in (up,down))):
            return False
        gain = strength * (1.0 if alpha is None else alpha/down.shape[0])
        if not math.isfinite(gain):
            return False
        args.append((up, down, gain))
    cp, np, _, add16, add32 = ops
    op, size = (add16,512) if w.dtype == torch.float16 else (add32,256)
    stream = torch.cuda.current_stream(w.device)
    for up, down, gain in args:
        left = cast_to_device(up, w.device, w.dtype)
        right = cast_to_device(down, w.device, w.dtype)
        delta = torch.mm(left, right)
        del left, right
        with cp.cuda.Device(w.device.index), cp.cuda.ExternalStream(stream.cuda_stream):
            op(((w.numel()+size-1)//size,), (256,),
               (np.uint64(w.data_ptr()),np.uint64(delta.data_ptr()),np.float32(gain),np.int32(w.numel())))
        del delta
    return True
