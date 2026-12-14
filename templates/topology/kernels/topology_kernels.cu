#include <math.h>
#include <stdint.h>

extern "C" __global__ void topo_embed_f32(
    const uint32_t* in_tok,
    const uint32_t* in_pos,
    const float* embed_w,
    float* out_h,
    uint32_t n_toks,
    uint32_t d
) {
    uint32_t t = blockIdx.x;
    uint32_t c = threadIdx.x;
    if (t < n_toks && c < d) {
        uint32_t tok = in_tok[t];
        uint32_t pos = in_pos[t];
        out_h[t * d + c] = embed_w[tok * d + c] + 0.01f * static_cast<float>(pos);
    }
}

extern "C" __global__ void topo_write_kv_f32(
    const float* h,
    const uint32_t* in_pos,
    const uint32_t* in_seq_idx,
    const uint32_t* in_kv_pt,
    const float* w_k,
    const float* w_v,
    float* kv_state,
    uint32_t n_toks,
    uint32_t d_in,
    uint32_t d_local,
    uint32_t tpp,
    uint32_t max_pages,
    uint32_t page_stride_f32
) {
    uint32_t t = blockIdx.x;
    uint32_t c = threadIdx.x;
    if (t >= n_toks || c >= d_local) {
        return;
    }
    uint32_t seq = in_seq_idx[t];
    uint32_t pos = in_pos[t];
    uint32_t page_idx = pos / tpp;
    uint32_t off = pos % tpp;
    uint32_t phys_page = in_kv_pt[seq * max_pages + page_idx];

    float k_acc = 0.0f;
    float v_acc = 0.0f;
    const float* h_row = h + t * d_in;
    const float* wk_row = w_k + c * d_in;
    const float* wv_row = w_v + c * d_in;
    for (uint32_t j = 0; j < d_in; ++j) {
        float x = h_row[j];
        k_acc += x * wk_row[j];
        v_acc += x * wv_row[j];
    }

    uint32_t base = phys_page * page_stride_f32 + off * (2u * d_local);
    kv_state[base + c] = k_acc;
    kv_state[base + d_local + c] = v_acc;
}

extern "C" __global__ void topo_attend_kv_f32(
    const float* h,
    const uint32_t* in_pos,
    const uint32_t* in_seq_idx,
    const uint32_t* in_kv_pt,
    const float* w_q,
    const float* kv_state,
    float* out_attn,
    uint32_t n_toks,
    uint32_t d_in,
    uint32_t d_local,
    uint32_t head_dim,
    uint32_t tpp,
    uint32_t max_pages,
    uint32_t page_stride_f32
) {
    uint32_t t = blockIdx.x;
    uint32_t h_idx = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (t >= n_toks || lane >= head_dim) {
        return;
    }
    uint32_t c = h_idx * head_dim + lane;
    uint32_t seq = in_seq_idx[t];
    uint32_t pos = in_pos[t];

    __shared__ float s_q[16];
    __shared__ float s_k[16];
    __shared__ float s_scores[128];

    float q_val = 0.0f;
    const float* h_row = h + t * d_in;
    const float* wq_row = w_q + c * d_in;
    for (uint32_t j = 0; j < d_in; ++j) {
        q_val += h_row[j] * wq_row[j];
    }
    s_q[lane] = q_val;
    __syncthreads();

    float inv_sqrt = rsqrtf(static_cast<float>(head_dim));
    for (uint32_t p = 0; p <= pos; ++p) {
        uint32_t p_page = in_kv_pt[seq * max_pages + (p / tpp)];
        uint32_t p_off = p % tpp;
        uint32_t base = p_page * page_stride_f32 + p_off * (2u * d_local);
        s_k[lane] = kv_state[base + c];
        __syncthreads();
        if (lane == 0) {
            float dot = 0.0f;
            for (uint32_t l = 0; l < head_dim; ++l) {
                dot += s_q[l] * s_k[l];
            }
            s_scores[p] = dot * inv_sqrt;
        }
        __syncthreads();
    }

    if (lane == 0) {
        float max_s = s_scores[0];
        for (uint32_t p = 1; p <= pos; ++p) {
            if (s_scores[p] > max_s) {
                max_s = s_scores[p];
            }
        }
        float sum_e = 0.0f;
        for (uint32_t p = 0; p <= pos; ++p) {
            float e = expf(s_scores[p] - max_s);
            s_scores[p] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (uint32_t p = 0; p <= pos; ++p) {
            s_scores[p] *= inv_sum;
        }
    }
    __syncthreads();

    float acc = 0.0f;
    for (uint32_t p = 0; p <= pos; ++p) {
        uint32_t p_page = in_kv_pt[seq * max_pages + (p / tpp)];
        uint32_t p_off = p % tpp;
        uint32_t base = p_page * page_stride_f32 + p_off * (2u * d_local);
        float v_val = kv_state[base + d_local + c];
        acc += s_scores[p] * v_val;
    }
    out_attn[t * d_local + c] = acc;
}

extern "C" __global__ void topo_row_proj_f32(
    const float* in_x,
    const float* w_row,
    float* out_y,
    uint32_t n_toks,
    uint32_t d_local,
    uint32_t d_out
) {
    uint32_t t = blockIdx.x;
    uint32_t o = threadIdx.x;
    if (t >= n_toks || o >= d_out) {
        return;
    }
    float acc = 0.0f;
    const float* x_row = in_x + t * d_local;
    const float* w_r = w_row + o * d_local;
    for (uint32_t j = 0; j < d_local; ++j) {
        acc += x_row[j] * w_r[j];
    }
    out_y[t * d_out + o] = acc;
}

extern "C" __global__ void topo_residual_add_f32(
    const float* a,
    const float* b,
    float* out,
    uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = a[i] + b[i];
    }
}

extern "C" __global__ void topo_recurrent_step_f32(
    const float* h,
    const uint32_t* in_seq_idx,
    const uint32_t* in_rec_slot,
    const float* w_rec,
    float* rec_state,
    float* out_h,
    uint32_t n_toks,
    uint32_t n_seqs,
    uint32_t d,
    uint32_t slot_stride_f32
) {
    uint32_t s = blockIdx.x;
    uint32_t c = threadIdx.x;
    if (s >= n_seqs || c >= d) {
        return;
    }
    uint32_t slot_id = in_rec_slot[s];
    if (slot_id == 0u) {
        for (uint32_t t = 0; t < n_toks; ++t) {
            if (in_seq_idx[t] == s) {
                out_h[t * d + c] = h[t * d + c];
            }
        }
        return;
    }
    uint32_t state_idx = slot_id * slot_stride_f32 + c;
    float st = rec_state[state_idx];
    float w = w_rec[c];
    for (uint32_t t = 0; t < n_toks; ++t) {
        if (in_seq_idx[t] == s) {
            float x = h[t * d + c];
            st = 0.75f * st + 0.25f * (x * w);
            out_h[t * d + c] = x + st;
        }
    }
    rec_state[state_idx] = st;
}

extern "C" __global__ void topo_lm_head_f32(
    const float* h,
    const float* lm_head_w,
    float* out_logits,
    uint32_t n_toks,
    uint32_t d,
    uint32_t vocab
) {
    uint32_t t = blockIdx.x;
    uint32_t v = threadIdx.x;
    if (t >= n_toks || v >= vocab) {
        return;
    }
    float acc = 0.0f;
    const float* h_row = h + t * d;
    const float* w_row = lm_head_w + v * d;
    for (uint32_t c = 0; c < d; ++c) {
        acc += h_row[c] * w_row[c];
    }
    out_logits[t * vocab + v] = acc;
}

extern "C" __global__ void topo_stall_f32(
    const float* in_x,
    float* out_y,
    uint32_t count,
    uint32_t spin_millions
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && spin_millions > 0u) {
        long long start = clock64();
        long long target = static_cast<long long>(spin_millions) * 1000000LL;
        while ((clock64() - start) < target) {
        }
    }
    __syncthreads();
    if (i < count) {
        out_y[i] = in_x[i];
    }
}
