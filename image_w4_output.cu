extern "C" __global__ void unpack_t(const unsigned char* packed,const unsigned char* scales,
    const float* book,const float* lut,signed char* dst,int n,int k) {
    __shared__ signed char tile[32][33];
    int x=blockIdx.x*32+threadIdx.x;
    for(int j=threadIdx.y;j<32;j+=8){
        int row=blockIdx.y*32+j;
        if(row<n && x<k){
            int i=row*k+x;
            int code=(packed[i/2]>>(4*(i&1)))&15;
            float v=book[code]*lut[scales[i/16]];
            tile[j][threadIdx.x]=isnan(v)?0:__float2int_rn(fminf(127.f,fmaxf(-127.f,v)));
        }
    }
    __syncthreads();
    int outcol=blockIdx.y*32+threadIdx.x;
    for(int j=threadIdx.y;j<32;j+=8){
        int outrow=blockIdx.x*32+j;
        if(outrow<k && outcol<n) dst[outrow*n+outcol]=tile[threadIdx.x][j];
    }
}
extern "C" __global__ void epilogue(const int* acc,const float* rows,const float* cols,float* out,int count,int n,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        int r=i/n,c=i-r*n;
        out[i]=__fmul_rn(__int2float_rn(acc[r*stride+c]),__fmul_rn(rows[r],cols[c]));
    }
}

