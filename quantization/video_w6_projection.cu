#include <cuda_fp16.h>

// The dense FP32 matrix remains the reference for audio. Both products
// accumulate to FP32. Detect overflow explicitly instead of clipping weights.
extern "C" __global__ void split_dense(const float* src, half* hi, half* lo, int* bad,
                                      int width, int stride, int rows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= rows || col >= width) return;
    const int index = row * width + col;
    const float v = src[row * stride + col];
    const half h = __float2half_rn(v);
    const half l = __float2half_rn((v - __half2float(h)) * 4096.f);
    if (!isfinite(v) || !isfinite(__half2float(h)) || !isfinite(__half2float(l))) {
        atomicExch(bad, 1);
    }
    hi[index] = h;
    lo[index] = l;
}
