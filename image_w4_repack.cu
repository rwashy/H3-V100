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
