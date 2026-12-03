#include <math.h>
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

extern "C" __global__ void toy_embed_pos(
    const uint32_t* tok,
    const uint32_t* pos,
    const float* embed,
    const float* pos_scale,
    float* out,
    uint32_t tokens,
    uint32_t hidden
) {
    uint32_t t = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (t < tokens && d < hidden) {
        uint32_t token_id = tok[t];
        uint32_t position = pos[t];
        out[t * hidden + d] = embed[token_id * hidden + d] + pos_scale[position * hidden + d];
    }
}

extern "C" __global__ void toy_kv_write(
    const float* qkv,
    const uint32_t* pos,
    const uint32_t* seq_idx,
    const uint32_t* page_table,
    float* kv_state,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t tokens_per_page,
    uint32_t max_pages
) {
    uint32_t t = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (t < tokens && d < hidden) {
        uint32_t seq = seq_idx[t];
        uint32_t p = pos[t];
        uint32_t page_id = page_table[seq * max_pages + (p / tokens_per_page)];
        uint32_t off_in_page = p % tokens_per_page;
        uint32_t page_stride = tokens_per_page * 2u * hidden;
        uint32_t dst_base = page_id * page_stride + off_in_page * 2u * hidden;
        const float* row = qkv + (t * 3u * hidden);
        kv_state[dst_base + d] = row[hidden + d];
        kv_state[dst_base + hidden + d] = row[2u * hidden + d];
    }
}

extern "C" __global__ void toy_paged_attn(
    const float* qkv,
    const uint32_t* pos,
    const uint32_t* seq_idx,
    const uint32_t* page_table,
    const uint32_t* seq_lens,
    const float* kv_state,
    float* out,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t tokens_per_page,
    uint32_t max_pages,
    float inv_sqrt_d
) {
    uint32_t t = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (t >= tokens || d >= hidden) {
        return;
    }

    uint32_t seq = seq_idx[t];
    uint32_t cur_pos = pos[t];
    uint32_t seq_len = seq_lens[seq];
    uint32_t max_p = (seq_len > 0u) ? (seq_len - 1u) : 0u;
    uint32_t attend_end = (cur_pos < max_p) ? cur_pos : max_p;

    const float* q = qkv + (t * 3u * hidden);
    uint32_t page_stride = tokens_per_page * 2u * hidden;

    float max_score = -INFINITY;
    for (uint32_t p = 0u; p <= attend_end; ++p) {
        uint32_t page_id = page_table[seq * max_pages + (p / tokens_per_page)];
        uint32_t off_in_page = p % tokens_per_page;
        const float* k = kv_state + (page_id * page_stride + off_in_page * 2u * hidden);
        float dot = 0.0f;
        for (uint32_t j = 0u; j < hidden; ++j) {
            dot += q[j] * k[j];
        }
        float s = dot * inv_sqrt_d;
        if (s > max_score) {
            max_score = s;
        }
    }

    float denom = 0.0f;
    float acc_v = 0.0f;
    for (uint32_t p = 0u; p <= attend_end; ++p) {
        uint32_t page_id = page_table[seq * max_pages + (p / tokens_per_page)];
        uint32_t off_in_page = p % tokens_per_page;
        const float* kv_tok = kv_state + (page_id * page_stride + off_in_page * 2u * hidden);
        float dot = 0.0f;
        for (uint32_t j = 0u; j < hidden; ++j) {
            dot += q[j] * kv_tok[j];
        }
        float w = expf(dot * inv_sqrt_d - max_score);
        denom += w;
        acc_v += w * kv_tok[hidden + d];
    }

    out[t * hidden + d] = acc_v / denom;
}

extern "C" __global__ void toy_recurrent_mix(
    const float* ug,
    const uint32_t* seq_idx,
    const uint32_t* slot_ids,
    float* rec_state,
    float* out,
    uint32_t tokens,
    uint32_t seqs,
    uint32_t hidden,
    float decay
) {
    uint32_t s = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (s >= seqs || d >= hidden) {
        return;
    }

    uint32_t slot = slot_ids[s];
    float one_minus_decay = 1.0f - decay;
    float h = (slot != 0u) ? rec_state[slot * hidden + d] : 0.0f;

    for (uint32_t t = 0u; t < tokens; ++t) {
        if (seq_idx[t] != s) {
            continue;
        }
        if (slot == 0u) {
            out[t * hidden + d] = 0.0f;
            continue;
        }
        float u = ug[t * 2u * hidden + d];
        float g = ug[t * 2u * hidden + hidden + d];
        float gate = 1.0f / (1.0f + expf(-g));
        h = decay * h + one_minus_decay * u;
        out[t * hidden + d] = h * gate;
    }

    if (slot != 0u) {
        rec_state[slot * hidden + d] = h;
    }
}

extern "C" __global__ void toy_residual_add(
    const float* a,
    const float* b,
    float* out,
    uint32_t count
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = a[idx] + b[idx];
    }
}
