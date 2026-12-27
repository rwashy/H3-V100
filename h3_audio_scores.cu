#include <cuda_runtime.h>
#include <math_constants.h>
// Reduce one row at a time. Preserve torch's FP32 round points and propagate NaNs.
__device__ __forceinline__ float mx(float a,float b) {
    return isnan(a)?a:(isnan(b)?b:fmaxf(a,b));
}
__device__ __forceinline__ float warp_max(float a) {
    #pragma unroll
    for(int i=16;i;i>>=1)a=mx(a,__shfl_xor_sync(0xffffffffu,a,i));
    return a;
}
template<bool Fast>
__device__ __forceinline__ float expo(float x){return Fast?__expf(x):expf(x);}
template<bool Fast>
__global__ void reduce_exp(float* __restrict__ scores,float* __restrict__ prior,float* __restrict__ corr,
                           int n,float scale){
    int r=blockIdx.x,t=threadIdx.x;
    float *data=scores+(size_t)r*n;
    float s[4],v=-CUDART_INF_F;
    #pragma unroll
    for(int a=0;a<4;++a){
        int j=a*256+t;
        s[a]=j<n?__fmul_rn(data[j],scale):-CUDART_INF_F;
        v=mx(v,s[a]);
    }
    __shared__ float part[8];
    __shared__ float m;
    v=warp_max(v);
    if(!(t&31))part[t/32]=v;
    __syncthreads();
    if(t<32){
        v=warp_max(t<8?part[t]:-CUDART_INF_F);
        if(!t){
            float old=prior[r];
            m=mx(old,v);
            corr[r]=expo<Fast>(__fsub_rn(old,m));
            prior[r]=m;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int a=0;a<4;++a){
        int j=a*256+t;
        if(j<n)data[j]=expo<Fast>(__fsub_rn(s[a],m));
    }
}
extern "C" __declspec(dllexport) int apply(float*s,float*m,float*c,int rows,int width,float scale,int fast,cudaStream_t stream){
    if(rows<=0||width<=0||width>1024)return -1;
    if(fast)reduce_exp<true><<<rows,256,0,stream>>>(s,m,c,width,scale);
    else reduce_exp<false><<<rows,256,0,stream>>>(s,m,c,width,scale);
    return cudaGetLastError();
}
