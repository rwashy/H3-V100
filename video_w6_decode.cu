#include <cuda_fp16.h>

// K*3/4 bytes per row: four low bits then two high bits. The quantizer
// and zero point differ from the W4 codebook, despite the shared op name.
template<typename T>
__device__ __forceinline__ void expand(const unsigned char *raw, const unsigned char *scale,
                                       const float *channel, const float *lut, T *tile, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const unsigned char *row = raw + r * (3 * width / 4);
    const int low = (row[c >> 1] >> (4 * (c & 1))) & 15;
    const int high = (row[width / 2 + (c >> 2)] >> (2 * (c & 3))) & 3;
    const int idx = r * width + c;
    const float value = ((low | (high << 4)) - 32) * lut[scale[idx >> 5]];
    const float bounded = fminf(127.f, fmaxf(-127.f, value));
    const int v = isnan(value) ? 0 : __float2int_rn(bounded);
    tile[idx] = T(v * channel[r]);
}

extern "C" __global__ void expand6_half(const unsigned char *raw, const unsigned char *scale,
                                       const float *channel, const float *lut, __half *tile, int width) {
    expand(raw, scale, channel, lut, tile, width);
}

extern "C" __global__ void expand6_float(const unsigned char *raw, const unsigned char *scale,
                                        const float *channel, const float *lut, float *tile, int width) {
    expand(raw, scale, channel, lut, tile, width);
}
