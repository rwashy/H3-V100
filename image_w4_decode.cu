#include <cuda_fp16.h>

extern "C" __global__ void decode_w4_half(const unsigned char* packed, const unsigned char* scale,
                                         const float* channel, const float* book, const float* scale_table,
                                         __half* output, int count, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned int code = (packed[i / 2] >> (4 * (i & 1))) & 15u;
    float value = book[code] * scale_table[scale[i / 16]];
    float bounded = fminf(127.0f, fmaxf(-127.0f, value));
    int rounded = isnan(value) ? 0 : __float2int_rn(bounded);
    output[i] = __float2half_rn(rounded * channel[i / width]);
}
