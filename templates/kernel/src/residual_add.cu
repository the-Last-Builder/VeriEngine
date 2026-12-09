#include <stdint.h>

// Vectorized FP32 elementwise residual addition matching Toy's `residual_add` ABI.
// Uses 128-bit coalesced `float4` loads/stores when pointers are 16-byte aligned and falls back
// cleanly to scalar indexing for unaligned addresses or non-multiple-of-4 tail elements.
extern "C" __global__ void toy_residual_add_vec4(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t count
) {
    const uintptr_t align_mask =
        (reinterpret_cast<uintptr_t>(a) |
         reinterpret_cast<uintptr_t>(b) |
         reinterpret_cast<uintptr_t>(out)) & 0xFu;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (align_mask == 0u) {
        const uint32_t vec_count = count >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4* out4 = reinterpret_cast<float4*>(out);

        for (uint32_t i = tid; i < vec_count; i += stride) {
            float4 va = a4[i];
            float4 vb = b4[i];
            out4[i] = make_float4(
                va.x + vb.x,
                va.y + vb.y,
                va.z + vb.z,
                va.w + vb.w
            );
        }

        const uint32_t tail_base = vec_count << 2;
        for (uint32_t idx = tail_base + tid; idx < count; idx += stride) {
            out[idx] = a[idx] + b[idx];
        }
        return;
    }

    for (uint32_t idx = tid; idx < count; idx += stride) {
        out[idx] = a[idx] + b[idx];
    }
}
