// Fit one ConvRot scale per group. Match the reduction order used for
// contiguous float32 reductions of 16 or 32 values in the checked runtime.
template<int G>
__device__ __forceinline__ float row_max(float x) {
    #pragma unroll
    for (int d = 1; d < G; d *= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d, G));
    return x;
}

template<int G>
__device__ __forceinline__ float row_sum(float x) {
    #pragma unroll
    for (int d = 1; d < G; d *= 2)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, d, G));
    return x;
}

template<int G>
__device__ __forceinline__ float nearest(float normalized, const float* book) {
    if (G == 32) return rintf(fmaxf(-31.f, fminf(31.f, normalized)));
    int start = 0, end = 16;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        if (start == end) break;
        int mid = (start + end) >> 1;
        if (book[mid] >= normalized) end = mid;
        else start = mid + 1;
    }
    const float a = book[max(0, start - 1)], b = book[min(15, start)];
    return fabsf(normalized - b) < fabsf(normalized - a) ? b : a;
}

template<int G>
__device__ void refine(const float* value, const float* book, float* scales, float* peaks, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The launcher accepts only whole 256-column rotation groups.
    if (i >= size) return;
    float v = value[i];
    float scale = row_max<G>(fabsf(v));
    if (G == 32) scale *= 1.f / 31.f;
    scale = fmaxf(scale, 1.e-8f);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        float level = nearest<G>(__fdiv_rn(v,scale), book);
        float num = row_sum<G>(__fmul_rn(v,level));
        float den = row_sum<G>(__fmul_rn(level,level));
        scale = fmaxf(__fdiv_rn(num, fmaxf(den, 1.e-8f)), 1.e-8f);
    }
    float level = nearest<G>(__fdiv_rn(v,scale), book);
    float peak = row_max<G>(fabsf(level * scale));
    if (i % G == 0) {
        scales[i/G] = scale;
        peaks[i/G] = peak;
    }
}

extern "C" __global__ void refine_w6(const float* x, const float* book, float* scales, float* peaks, int size) {
    refine<32>(x, book, scales, peaks, size);
}
extern "C" __global__ void refine_w4(const float* x, const float* book, float* scales, float* peaks, int size) {
    refine<16>(x, book, scales, peaks, size);
}
