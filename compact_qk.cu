// SM70 compact reference replay. Loaded by image_compact.py from the matching cubin.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
// 128 threads. One warp per (original token, head). Packed half [T,3,H,128].
extern "C" __global__ void image_compact_qk(const half* x, const float* rope,
    const float* qw, const float* kw, half* q, half* k, half* v, int tokens,
    int heads, int first_ref, int after_ref, int rot, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= tokens * heads) return;
    const int t = row / heads, h = row - t * heads;
    const int width=heads*128, src=(3*t*heads+h)*128, dst=row*128;
    const bool keep=t<first_ref || t>=after_ref;
    const int qdst=dst-(t>=after_ref ? (after_ref-first_ref)*width : 0);
    float a[4], b[4], qa = 0.f, kb = 0.f;
    #pragma unroll
    for (int j = 0; j != 4; ++j) {
        const int d = lane + 32*j;
        a[j] = keep ? __half2float(x[src+d]) : 0.f;
        b[j] = __half2float(x[src+width+d]);
        if (keep) qa = fmaf(a[j], a[j], qa);
        kb = fmaf(b[j], b[j], kb);
    }
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        if (keep) qa += __shfl_down_sync(0xffffffffu,qa,i);
        kb += __shfl_down_sync(0xffffffffu,kb,i);
    }
    if (keep) qa = __shfl_sync(0xffffffffu,qa,0);
    kb = __shfl_sync(0xffffffffu,kb,0);
    const float qi = keep ? rsqrtf(qa * (1.f/128.f) + eps) : 0.f;
    const float ki = rsqrtf(kb * (1.f/128.f) + eps);
    __shared__ float qr[4][128], kr[4][128];
    #pragma unroll
    for (int j = 0; j != 4; ++j) {
        const int d = lane+32*j;
        if (keep) qr[warp][d] = a[j] * qi * qw[d];
        kr[warp][d] = b[j] * ki * kw[d];
    }
    __syncwarp();
    const int half_rot = rot >> 1;
    #pragma unroll
    for (int j = 0; j != 4; ++j) {
        const int d = lane+32*j;
        float qv = keep ? qr[warp][d] : 0.f, kv = kr[warp][d];
        if (d < rot) {
            const bool second = d >= half_rot;
            const int p = second ? d-half_rot : d;
            const int m = (t * half_rot + p) * 4 + (second ? 2 : 0);
            const float u = rope[m], w = rope[m+1];
            if (keep) qv = fmaf(w,qr[warp][p+half_rot],u*qr[warp][p]);
            kv = fmaf(w,kr[warp][p+half_rot],u*kr[warp][p]);
        }
        if (keep) q[qdst+d] = __float2half_rn(qv);
        k[dst+d] = __float2half_rn(kv);
        v[dst+d] = x[src+2*width+d];
    }
}
