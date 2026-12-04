#include <stdint.h>

extern "C" __global__ void toy_once_pos_scale(
    float* dst,
    uint32_t max_ctx,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = max_ctx * hidden;
    if (idx < total) {
        uint32_t p = idx / hidden;
        uint32_t d = idx % hidden;
        int32_t bucket = (int32_t)(((p + 1u) * (d + 1u)) % 17u) - 8;
        dst[idx] = (float)bucket * 0.03125f;
    }
}

extern "C" __global__ void toy_derive_scale_copy(
    const float* src,
    float* dst,
    uint32_t count,
    float scale
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = src[idx] * scale;
    }
}
