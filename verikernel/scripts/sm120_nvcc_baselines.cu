// Reference CUDA C++ (`nvcc -O3 -arch=sm_120a`) baselines for all flagship kernels.
//
// Baseline classification (matched in `sm120_flagship_bench.py`):
// - `same_isa_nvcc` (sustained parity benchmarks):
//     residual_rmsnorm_bf16, causal_conv1d_pdl, decode_gemv_bf16_pdl,
//     cluster_decode_gemv_dsmem, online_softmax_swa_attn_bf16
// - `scalar_cuda_ref` (fixed-tile correctness-only references; no speedup claim):
//     tiled_gemm_bf16, block_scaled_gemm_nvfp4, block_scaled_gemm_mxfp8

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace cg = cooperative_groups;

__device__ __forceinline__ float dev_e2m1(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float dev_e4m3(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xf;
    int mant = b & 0x7;
    if (exp == 0 && mant == 0) return sign ? -0.0f : 0.0f;
    float v = (exp == 0) ? ldexpf(static_cast<float>(mant), -9)
                         : ldexpf(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    return sign ? -v : v;
}

__device__ __forceinline__ float dev_ue4m3(uint8_t b) {
    int exp = (b >> 3) & 0xf;
    int mant = b & 0x7;
    if (exp == 0 && mant == 0) return 0.0f;
    return (exp == 0) ? ldexpf(static_cast<float>(mant), -9)
                      : ldexpf(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

__device__ __forceinline__ float dev_ue8m0(uint8_t b) {
    return ldexpf(1.0f, static_cast<int>(b) - 127);
}

extern "C" __global__ void residual_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    uint32_t n_rows
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t idx = row * 32u + tid;
    float h = __bfloat162float(x[idx]) + __bfloat162float(r[idx]);
    float sq = h * h;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    float inv = rsqrtf(sq * (1.0f / 32.0f) + 1e-5f);
    float out = h * inv * __bfloat162float(w[tid]);
    y[idx] = __float2bfloat16(out);
}

extern "C" __global__ void causal_conv1d_pdl(
    float* __restrict__ state_inout,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ positions,
    float* __restrict__ y,
    uint32_t n_tok,
    uint32_t n_slots
) {
    uint32_t tok = blockIdx.x;
    if (tok >= n_tok) return;
    uint32_t tid = threadIdx.x;
    float w0 = w[tid * 2u + 0u];
    float w1 = w[tid * 2u + 1u];
    asm volatile("griddepcontrol.wait;");
    float xv = x[tok * 32u + tid];
    uint32_t slot = slot_ids[tok];
    uint32_t pos = positions[tok];
    float tap = 0.0f;
    if (slot != 0u && slot < n_slots) {
        if (pos > 0u) {
            tap = state_inout[slot * 32u + tid];
        }
        state_inout[slot * 32u + tid] = xv;
    }
    y[tok * 32u + tid] = fmaf(w0, tap, w1 * xv);
    asm volatile("griddepcontrol.launch_dependents;");
}

extern "C" __global__ void decode_gemv_bf16_pdl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    uint32_t n_out
) {
    uint32_t row = blockIdx.x;
    if (row >= n_out) return;
    uint32_t tid = threadIdx.x;
    float wv = __bfloat162float(w[row * 32u + tid]);
    asm volatile("griddepcontrol.wait;");
    float xv = __bfloat162float(x[tid]);
    float prod = xv * wv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xffffffffu, prod, off);
    }
    if (tid == 0u) {
        y[row] = prod;
    }
    asm volatile("griddepcontrol.launch_dependents;");
}

extern "C" __global__ void __cluster_dims__(2, 1, 1) cluster_decode_gemv_dsmem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint32_t n_out
) {
    __shared__ float partial[1];
    cg::cluster_group cluster = cg::this_cluster();
    uint32_t rank = cluster.block_rank();
    uint32_t row = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (row < n_out) {
        uint32_t k = rank * 32u + tid;
        float prod = x[k] * w[row * 64u + k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xffffffffu, prod, off);
        }
        if (tid == 0u) {
            partial[0] = prod;
        }
    }
    cluster.sync();
    if (row < n_out && rank == 0u && tid == 0u) {
        float* peer = cluster.map_shared_rank(partial, 1u);
        y[row] = partial[0] + peer[0];
    }
    cluster.sync();
}

extern "C" __global__ void tiled_gemm_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c
) {
    uint32_t m_base = blockIdx.y * 16u;
    uint32_t n_base = blockIdx.x * 8u;
    uint32_t tid = threadIdx.x;
    uint32_t gid = tid >> 2;
    uint32_t tid4 = tid & 3u;
    uint32_t rows[2] = {m_base + gid, m_base + gid + 8u};
    uint32_t cols[2] = {n_base + tid4 * 2u, n_base + tid4 * 2u + 1u};
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                acc = fmaf(__bfloat162float(a[rows[ri] * 32u + k]),
                           __bfloat162float(b[cols[ci] * 32u + k]), acc);
            }
            c[rows[ri] * 16u + cols[ci]] = acc;
        }
    }
}

extern "C" __global__ void block_scaled_gemm_nvfp4(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ b_codes,
    const uint8_t* __restrict__ b_scales,
    const float* __restrict__ tensor_scale,
    float* __restrict__ c
) {
    uint32_t m_base = blockIdx.y * 16u;
    uint32_t n_base = blockIdx.x * 8u;
    uint32_t tid = threadIdx.x;
    uint32_t gid = tid >> 2;
    uint32_t tid4 = tid & 3u;
    uint32_t rows[2] = {m_base + gid, m_base + gid + 8u};
    uint32_t cols[2] = {n_base + tid4 * 2u, n_base + tid4 * 2u + 1u};
    float ts = tensor_scale[0];
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            float acc = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float sa = dev_ue4m3(a_scales[rows[ri] * 4u + blk]);
                float sb = dev_ue4m3(b_scales[cols[ci] * 4u + blk]);
                float sub = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t ab = a_codes[rows[ri] * 32u + blk * 8u + j];
                    uint8_t bb = b_codes[cols[ci] * 32u + blk * 8u + j];
                    sub = fmaf(dev_e2m1(ab & 0xfu), dev_e2m1(bb & 0xfu), sub);
                    sub = fmaf(dev_e2m1(ab >> 4), dev_e2m1(bb >> 4), sub);
                }
                acc = fmaf(sub, sa * sb, acc);
            }
            c[rows[ri] * 16u + cols[ci]] = acc * ts;
        }
    }
}

extern "C" __global__ void block_scaled_gemm_mxfp8(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ b_codes,
    const uint8_t* __restrict__ b_scales,
    float* __restrict__ c
) {
    uint32_t m_base = blockIdx.y * 16u;
    uint32_t n_base = blockIdx.x * 8u;
    uint32_t tid = threadIdx.x;
    uint32_t gid = tid >> 2;
    uint32_t tid4 = tid & 3u;
    uint32_t rows[2] = {m_base + gid, m_base + gid + 8u};
    uint32_t cols[2] = {n_base + tid4 * 2u, n_base + tid4 * 2u + 1u};
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            float sa = dev_ue8m0(a_scales[rows[ri]]);
            float sb = dev_ue8m0(b_scales[cols[ci]]);
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                acc = fmaf(dev_e4m3(a_codes[rows[ri] * 32u + k]),
                           dev_e4m3(b_codes[cols[ci] * 32u + k]), acc);
            }
            c[rows[ri] * 16u + cols[ci]] = acc * sa * sb;
        }
    }
}

extern "C" __global__ void online_softmax_swa_attn_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_tok
) {
    uint32_t q_pos = blockIdx.x;
    if (q_pos >= n_tok) return;
    uint32_t tid = threadIdx.x;
    const float scale_log2e = (1.0f / sqrtf(32.0f)) * 1.4426950408889634f;
    float qv = __bfloat162float(q[q_pos * 32u + tid]);
    float m = -3.1691265e29f;
    float l = 0.0f;
    float o = 0.0f;
    int kv_start = static_cast<int>(q_pos) - 7;
    if (kv_start < 0) kv_start = 0;
    for (int kv = kv_start; kv <= static_cast<int>(q_pos); ++kv) {
        float kv_v = __bfloat162float(k[kv * 32u + tid]);
        float vv = __bfloat162float(v[kv * 32u + tid]);
        float dot = qv * kv_v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float score = dot * scale_log2e;
        float m_new = fmaxf(m, score);
        float alpha = exp2f(m - m_new);
        float pw = exp2f(score - m_new);
        l = fmaf(l, alpha, pw);
        o = fmaf(o, alpha, pw * vv);
        m = m_new;
    }
    out[q_pos * 32u + tid] = __float2bfloat16(o / l);
}
