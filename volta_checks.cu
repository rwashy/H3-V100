#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <cstdint>
#define API extern "C" __declspec(dllexport)
// Keep the same FP32 rounding boundaries as three separate eager operations.
__global__ void check_rows(const float* dense,const half* raw,const float* delta,
                          float scale,float gain,int count,int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool mismatch=false;
    if(i<count) {
        float a=__fmul_rn(__half2float(raw[i]),scale);
        float b=__fmul_rn(delta[i],gain);
        mismatch=!isfinite(dense[i]) || __fadd_rn(a,b)!=dense[i];
    }
    if(__syncthreads_or(mismatch) && threadIdx.x==0) atomicExch(bad,1);
}
API int verify_tile(const float*d,const half*w,const float*delta,float scale,float gain,int n,int*bad,cudaStream_t s){
    check_rows<<<(n+255)/256,256,0,s>>>(d,w,delta,scale,gain,n,bad);
    return cudaGetLastError();
}
// One CTA per query block. Prefix/adjacent entries are mandatory. Only write
// the upper budget, avoiding a full int64 permutation of the score matrix.
template<int T,int I>
__global__ void select_rows(const float* scores,int64_t* out,int rows,int width,int keep,int prefix,int first) {
    using Sort=cub::BlockRadixSort<float,T,I,int>;
    __shared__ typename Sort::TempStorage tmp;
    int r=blockIdx.x, query=first+r%rows;
    float keys[I]; int index[I];
    #pragma unroll
    for(int i=0;i<I;i++){
        int j=threadIdx.x+i*T;
        index[i]=j;
        // Reserve infinities for compulsory entries and padding. An invalid
        // score must never emit an out-of-bounds column into compact CSR.
        float key=j<width ? scores[r*width+j] : 0.f;
        if(!isfinite(key))key=-CUDART_MAX_NORMAL_F;
        keys[i]=j>=width ? -CUDART_INF_F : (j<prefix || abs(j-query)<=1 ? CUDART_INF_F : key);
    }
    Sort(tmp).SortDescendingBlockedToStriped(keys,index);
    #pragma unroll
    for(int i=0;i<I;i++){
        int pos=threadIdx.x+i*T;
        if(pos<keep)out[r*keep+pos]=index[i];
    }
}
API int top(const float* scores,int64_t* out,int heads,int rows,int width,int keep,int prefix,int first,cudaStream_t s) {
    if(width<=128)select_rows<64,2><<<heads*rows,64,0,s>>>(scores,out,rows,width,keep,prefix,first);
    else if(width<=256)select_rows<64,4><<<heads*rows,64,0,s>>>(scores,out,rows,width,keep,prefix,first);
    else if(width<=512)select_rows<128,4><<<heads*rows,128,0,s>>>(scores,out,rows,width,keep,prefix,first);
    else if(width<=1024)select_rows<128,8><<<heads*rows,128,0,s>>>(scores,out,rows,width,keep,prefix,first);
    else if(width<=2048)select_rows<256,8><<<heads*rows,256,0,s>>>(scores,out,rows,width,keep,prefix,first);
    else return -1;
    return cudaGetLastError();
}
