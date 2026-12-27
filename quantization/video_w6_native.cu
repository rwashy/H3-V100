// Preserve per-row INT8 activation quantization, integer accumulation, then FP32 scaling.
// Input stores complete 6-bit rows: K/2 low bytes followed by K/4 high bytes.
extern "C" __global__ void w6_int8_rhs(
        const unsigned char* q, const unsigned char* s, const float* lut, signed char* out,
        int n, int k) {
    __shared__ signed char tile[32][33];
    int c = blockIdx.x * 32 + threadIdx.x;
    for (int y = threadIdx.y; y < 32; y += 8) {
        int r = blockIdx.y * 32 + y;
        if (c < k && r < n) {
            const unsigned char* row = q + r * (3 * k / 4);
            int lo = (row[c >> 1] >> ((c & 1) * 4)) & 15;
            int hi = (row[(k >> 1) + (c >> 2)] >> ((c & 3) * 2)) & 3;
            float v = ((lo | (hi << 4)) - 32) * lut[s[(r * k + c) >> 5]];
            float f = fminf(127.f, fmaxf(-127.f, v));
            tile[y][threadIdx.x] = isnan(v) ? 0 : __float2int_rn(f);
        }
    }
    __syncthreads();
    int j = blockIdx.y * 32 + threadIdx.x;
    for (int y = threadIdx.y; y < 32; y += 8) {
        int i = blockIdx.x * 32 + y;
        if (i < k && j < n) out[i * n + j] = tile[threadIdx.x][y];
    }
}

__device__ __forceinline__ float fmax_propagate(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : fmaxf(a, b));
}
__device__ __forceinline__ float warp_max(float v) {
    for (int d = 16; d; d >>= 1)
        v = fmax_propagate(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

extern "C" __global__ void w6_int8_rows(const float* input, signed char* out,
                                         float* scale, int k, int reciprocal) {
    __shared__ float maxima[8];
    int i = threadIdx.x;
    int row = blockIdx.x;
    int start = row * k;
    float high = 0.f;
    for (int c = i; c < k; c += blockDim.x)
        high = fmax_propagate(high, fabsf(input[start + c]));
    high = warp_max(high);
    if ((i & 31) == 0) maxima[i >> 5] = high;
    __syncthreads();
    high = warp_max((i & 31) < 8 ? maxima[i & 31] : 0.f);
    float s = reciprocal ? __fmul_rn(high, 1.f / 127.f) : __fdiv_rn(high, 127.f);
    if (s < 1.e-30f) s = 1.e-30f;
    if (!i) scale[row] = s;
    for (int c = i; c < k; c += blockDim.x) {
        float x = __fdiv_rn(input[start + c], s);
        out[start + c] = isnan(x) ? 0 : __float2int_rn(fminf(127.f, fmaxf(-128.f, x)));
    }
}

extern "C" __global__ void w6_int8_store(
        const int* acc, const float* per_row, const float* per_channel, float* out, int n, int stride) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (j < n) {
        float scale = __fmul_rn(per_row[r], per_channel[j]);
        out[r * n + j] = __fmul_rn(__int2float_rn(acc[r * stride + j]), scale);
    }
}
