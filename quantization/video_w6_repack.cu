// ConvRot group size 32. Use the rounded, clipped INT8 ladder, not a
// uniform approximation of the stored scales. Upper/lower ties follow
// searchsorted(..., right=False). All 4 values in a lane share a scale.
__device__ __forceinline__ float decoded(const int index, const float step) {
    return rintf(fmaxf(-127.f, fminf(127.f, float(index - 31) * step)));
}

__device__ __forceinline__ unsigned int code6(float v, float sr, float channel, float step) {
    float target = __fdiv_rn(v, channel);
    int lo = 0, hi = 63;
    #pragma unroll
    for (int iter = 0; iter < 6; ++iter) {
        int mid = (lo + hi) >> 1;
        if (decoded(mid, step) >= target) hi = mid;
        else lo = mid + 1;
    }
    lo = max(0, min(lo - 1, 61));
    float a = decoded(lo, step), b = decoded(lo + 1, step);
    const float threshold = __fadd_rn(__fmul_rn(sr, b - a), a);
    return 1 + lo + (target > threshold);
}

extern "C" __global__ void pack_six(const float4* values, const float* relative,
                                    const float* channel, const float4* noise,
                                    unsigned char* packed, int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = i / (width / 4);
    int pos = i - row * (width / 4);
    float step = relative[i / 8];
    float scale = channel[row];
    float4 v = values[i], z = noise[i];
    unsigned int a = code6(v.x, z.x, scale, step);
    unsigned int b = code6(v.y, z.y, scale, step);
    unsigned int c = code6(v.z, z.z, scale, step);
    unsigned int d = code6(v.w, z.w, scale, step);
    unsigned char* p = packed + row * (width / 4 * 3);
    reinterpret_cast<unsigned short*>(p)[pos] =
           (a & 15) | ((b & 15) << 4) | ((c & 15) << 8) | ((d & 15) << 12);
    p[width / 2 + pos] = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6);
}
