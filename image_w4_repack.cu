// Lookups for the fixed 16-level H3 Image codebook.
__device__ int insertion(const float* levels, float x) {
    int lo = 0, hi = 16;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (levels[mid] >= x) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

extern "C" __global__ void nearest_levels(const float* weight, const float* scale,
                                        const float* book, float* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = __fdiv_rn(weight[i], scale[i / 16]);
    int pos = insertion(book, x);
    int lo = max(0, pos - 1), hi = min(15, pos);
    output[i] = fabsf(x - book[hi]) < fabsf(x - book[lo]) ? book[hi] : book[lo];
}

extern "C" __global__ void pack_pairs(const float* weight, const float* levels,
                                    const float* channel, const float* noise,
                                    unsigned char* packed, int width, int pairs) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    const float* grid = levels + ((2*p) / 16)*16;
    int byte = 0;
    for (int lane = 0; lane < 2; ++lane) {
        int i = 2*p + lane;
        float x = __fdiv_rn(weight[i], channel[i / width]);
        int lo = min(14, max(0, insertion(grid, x) - 1));
        float boundary = __fadd_rn(__fmul_rn(noise[i], grid[lo+1] - grid[lo]), grid[lo]);
        byte |= (lo + (x > boundary)) << (4*lane);
    }
    packed[p] = byte;
}

// Exactly one 16-lane group per W4 codebook search. Each lane contributes one
// rounded level. Sharing values rather than materializing the per-group table
// avoids a full FP32 weight-sized intermediate and dependent global lookups.
// All launches cover whole 256-value rotation groups, including the last tile.
extern "C" __global__ void pack_four_warp(const float* weight, const float* step,
                                         const float* channel, const float* noise,
                                         const float* book, unsigned char* packed, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned mask = 0xffffffffu;
    const float x = __fdiv_rn(weight[i], channel[i / width]);
    const float raw = __fmul_rn(book[threadIdx.x & 15], step[i / 16]);
    const float level = isnan(raw) ? raw : fminf(127.f, fmaxf(-127.f, rintf(raw)));
    // Equivalent to lower_bound(levels, x) - 1 with both endpoint clamps,
    // including ties between adjacent rounded levels.
    int lo = 0;
    #pragma unroll
    for (int bit = 8; bit > 0; bit >>= 1) {
        int k = lo | bit;
        float y = __shfl_sync(mask, level, k, 16);
        if (!(y >= x)) lo = k;
    }
    lo = min(14, lo);
    float a = __shfl_sync(mask, level, lo, 16);
    float b = __shfl_sync(mask, level, lo + 1, 16);
    float threshold = __fadd_rn(__fmul_rn(noise[i], b - a), a);
    unsigned int code = lo + (x > threshold);
    unsigned int next = __shfl_down_sync(mask, code, 1);
    if (!(i & 1)) packed[i / 2] = code | (next << 4);
}
