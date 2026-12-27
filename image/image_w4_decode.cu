#include <cuda_fp16.h>

template<typename T>
__device__ __forceinline__ void expand_w4(const unsigned char* packed, const unsigned char* scale,
                                         const float* channel, const float* book, const float* scale_table,
                                         T* output, int count, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned int code = (packed[i / 2] >> (4 * (i & 1))) & 15u;
    float value = book[code] * scale_table[scale[i / 16]];
    float bounded = fminf(127.0f, fmaxf(-127.0f, value));
    int rounded = isnan(value) ? 0 : __float2int_rn(bounded);
    output[i] = T(rounded * channel[i / width]);
}

extern "C" __global__ void decode_w4_half(const unsigned char* p, const unsigned char* s,
                                         const float* c, const float* b, const float* table,
                                         __half* out, int count, int width) {
    expand_w4(p, s, c, b, table, out, count, width);
}

extern "C" __global__ void decode_w4_float(const unsigned char* p, const unsigned char* s,
                                          const float* c, const float* b, const float* table,
                                          float* out, int count, int width) {
    expand_w4(p, s, c, b, table, out, count, width);
}
