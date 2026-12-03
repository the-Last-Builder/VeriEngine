#include <stdint.h>

extern "C" __global__ void toy_residual_add_alt(
    const float* a,
    const float* b,
    float* out,
    uint32_t count
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float lhs = a[idx];
        float rhs = b[idx];
        out[idx] = rhs + lhs;
    }
}
