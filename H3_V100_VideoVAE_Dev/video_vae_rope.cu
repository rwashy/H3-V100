#include <cuda_fp16.h>
extern "C" __global__ void norm_rotate_qk(half* q, half* k, const half* table,
    int tokens, int heads, int pairs, int batch, int sb, int st, int sh, int fb, int ft, float eps) {
    int inner = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int warp = blockIdx.x * 8 + inner;
    if (warp >= batch * tokens * heads * 2) return;
    bool key = warp % 2;
    int head = warp / 2 % heads;
    int token = warp / (2 * heads) % tokens;
    int b = warp / (2 * heads * tokens);
    half* row = (key ? k : q) + b * sb + token * st + head * sh;
    float a = __half2float(row[lane]), v = __half2float(row[lane + 32]);
    float acc = a*a + v*v;
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff,acc,d);
    float inv = rsqrtf(__shfl_sync(0xffffffff,acc,0) * (1.f / 64.f) + eps);
    __shared__ half values[8][64];
    values[inner][lane] = __float2half_rn(a * inv);
    values[inner][lane+32] = __float2half_rn(v * inv);
    __syncwarp();
    for (int ch = lane; ch < 64; ch += 32) {
        half value = values[inner][ch];
        if (ch < 2 * pairs) {
            bool upper = ch >= pairs;
            int j = upper ? ch - pairs : ch;
            const half* rotation = table + b * fb + token * ft + j * 4;
            half diag = __hmul(value, rotation[upper ? 3 : 0]);
            half other = values[inner][upper ? ch - pairs : ch + pairs];
            value = __float2half_rn(fmaf(__half2float(other),__half2float(rotation[upper ? 2 : 1]),__half2float(diag)));
        }
        row[ch] = value;
    }
}
