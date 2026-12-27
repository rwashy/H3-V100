#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Keep the same FP16 rounding points as eager dequantize, scale and add.
// The FP8 exponent bias is eight below FP16, including for subnormals.
__device__ __forceinline__ half decode(unsigned u) {
    if ((u&127u)==127u) return __ushort_as_half(0x7fffu);
    const unsigned bits=((u&128u)<<8)|((u&127u)<<7);
    return __hmul_rn(__ushort_as_half(bits),__float2half_rn(256.f));
}
template<bool Unit>
__global__ void merge(const uint32_t* __restrict__ raw, uint2* __restrict__ delta,
                      const float* scale, float gain, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const uint32_t in=raw[i];
    const half2 s=__float2half2_rn(*scale);
    uint2 out=delta[i];
    #pragma unroll
    for (int pair=0;pair<2;pair++) {
        const unsigned u=in>>(16*pair);
        half2 b=__halves2half2(decode(u&255u),decode((u>>8)&255u));
        half2 d=__halves2half2(__ushort_as_half((pair?out.y:out.x)&65535u),
                               __ushort_as_half((pair?out.y:out.x)>>16));
        if (!Unit) {
            float2 f=__half22float2(d);
            d=__floats2half2_rn(__fmul_rn(f.x,gain),__fmul_rn(f.y,gain));
        }
        half2 result=__hadd2_rn(__hmul2_rn(b,s),d);
        unsigned code=__half_as_ushort(result.x)|(unsigned(__half_as_ushort(result.y))<<16);
        if(pair)out.y=code;
        else out.x=code;
    }
    delta[i]=out;
}
extern "C" __declspec(dllexport) int merge_fp8(const uint32_t* raw,uint2* delta,const float* scale,
                                                float gain,int n,cudaStream_t stream){
    if(n<=0 || n%4 || (uintptr_t(raw)&3) || (uintptr_t(delta)&7))return -1;
    const int groups=n/4, blocks=(groups+255)/256;
    if(gain==1.f)merge<true><<<blocks,256,0,stream>>>(raw,delta,scale,gain,groups);
    else merge<false><<<blocks,256,0,stream>>>(raw,delta,scale,gain,groups);
    return cudaGetLastError();
}
