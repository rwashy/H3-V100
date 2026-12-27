#include <cuda_fp16.h>

// Regular H4 = sum of each pair plus an oriented difference from the other.
// Two local H4s and two 16-lane subgroup H4s evaluate kron(H4,H4,H4,H4).
__device__ __forceinline__ void h4(float &a,float &b,float &c,float &d){
    const float s=a+b, t=c+d, x=a-b, y=c-d;
    a=s+y; b=s-y; c=t+x; d=t-x;
}
template<int stride>
__device__ __forceinline__ float lane4(float a) {
    const float other = __shfl_xor_sync(0xffffffff, a, stride, 16);
    const float diff = a - other;
    return (a + other) + __shfl_xor_sync(0xffffffff, diff, 2*stride, 16);
}

template<int bits>
__device__ __forceinline__ void expand(const unsigned char* raw,const unsigned char* scale,
                                       const float* channel,const float* lut,const float* book,
                                       __half* dest,int width) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = index / (width / 16);
    const int tile = index - row * (width / 16);
    const unsigned char* p = raw + row * (width * bits / 8);
    const uint2 low = reinterpret_cast<const uint2*>(p)[tile];
    unsigned high = 0;
    if (bits == 6) high = reinterpret_cast<const unsigned*>(p + width / 2)[tile];
    const float step = lut[scale[index / (bits==6 ? 2 : 1)]];
    const float s = channel[row];
    float part[16];
    #pragma unroll
    for (int j=0;j<16;++j) {
        unsigned code = ((j<8 ? low.x : low.y) >> (4*(j&7))) & 15;
        float m;
        if (bits==6) m = (int)(code | (((high >> (2*j))&3)<<4)) - 32;
        else m = book[code];
        const float v = step * m;
        int q = isnan(v) ? 0 : __float2int_rn(fminf(127.f,fmaxf(-127.f,v)));
        part[j] = __half2float(__float2half_rn(q * s));
    }
    #pragma unroll
    for (int j=0;j<16;j+=4) h4(part[j],part[j+1],part[j+2],part[j+3]);
    #pragma unroll
    for (int j=0;j<4;++j) h4(part[j],part[j+4],part[j+8],part[j+12]);
    #pragma unroll
    for (int r=0;r<16;r+=8) {
        __align__(16) __half result[8];
        #pragma unroll
        for (int j=0;j<8;++j) {
            float v=lane4<4>(lane4<1>(part[r+j]));
            result[j]=__float2half_rn(v*0.0625f);
        }
        *reinterpret_cast<uint4*>(dest + 16*index + r)=*reinterpret_cast<uint4*>(result);
    }
}

extern "C" __global__ void rot4(const unsigned char* raw,const unsigned char* scale,
                               const float* channel,const float* lut,const float* book,
                               __half* dest,int width) {
    expand<4>(raw,scale,channel,lut,book,dest,width);
}
extern "C" __global__ void rot6(const unsigned char* raw,const unsigned char* scale,
                               const float* channel,const float* lut,const float* book,
                               __half* dest,int width) {
    expand<6>(raw,scale,channel,lut,book,dest,width);
}
