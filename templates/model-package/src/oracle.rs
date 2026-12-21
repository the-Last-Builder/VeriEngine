//! Pure-Rust exact reference oracle for the 2-layer Toy model (Layer 0 Paged KV Attention +
//! Layer 1 Per-Sequence Recurrent State Mixing).

use std::collections::BTreeMap;

use veriengine::model::{NULL_SLOT_ID, StepBatch};

use crate::config::ToyModelConfig;
use crate::state::{KV_STATE_NAME, REC_STATE_NAME};
use crate::weights::ToyWeights;

/// Exact pure-Rust 2-layer Toy model state and forward evaluator.
///
/// Mirrors the GPU kernels and `cuBLASLt` GEMM math operation-for-operation so GPU outputs
/// (eager, CUDA Graph, `swap_graph`, forked leases, and `VeriCache`-hydrated states) can be
/// checked directly against ground truth.
#[derive(Clone, Debug)]
pub struct ToyOracle {
    cfg: ToyModelConfig,
    weights: ToyWeights,
    pos_scale: Vec<f32>,
    lm_head_derived: Vec<f32>,
    /// Physical KV pages indexed by `page_id -> Vec<f32>` of length `tokens_per_page * 2 * hidden`.
    kv_pages: BTreeMap<u32, Vec<f32>>,
    /// Physical PerSeq recurrent slots indexed by `slot_id -> Vec<f32>` of length `hidden`.
    rec_slots: BTreeMap<u32, Vec<f32>>,
}

impl ToyOracle {
    /// Initializes the exact Toy oracle from `cfg` and `weights` (including `Once` `pos_scale`
    /// and `Derive` `lm_head` scaling).
    pub fn new(cfg: ToyModelConfig, weights: ToyWeights) -> Self {
        let d = cfg.hidden_size as usize;
        let max_ctx = cfg.max_context_tokens;
        let mut pos_scale = vec![0.0f32; max_ctx * d];
        for p in 0..max_ctx {
            for dim in 0..d {
                let bucket = (((p + 1) * (dim + 1)) % 17) as i32 - 8;
                pos_scale[p * d + dim] = (bucket as f32) * 0.03125;
            }
        }
        let lm_head_derived: Vec<f32> = weights
            .lm_head_raw
            .iter()
            .map(|&v| v * cfg.derive_head_scale)
            .collect();

        Self {
            cfg,
            weights,
            pos_scale,
            lm_head_derived,
            kv_pages: BTreeMap::new(),
            rec_slots: BTreeMap::new(),
        }
    }

    /// Mirrors page/slot copy and zeroing actions in the oracle's physical page/slot tables.
    pub fn apply_state_copies(
        &mut self,
        page_copies: &[(u32, u32)],
        slot_copy: Option<(u32, u32)>,
        zero_slots: &[u32],
    ) {
        let page_elems = (self.cfg.tokens_per_page as usize) * 2 * (self.cfg.hidden_size as usize);
        for &(src_page, dst_page) in page_copies {
            let copied = self
                .kv_pages
                .get(&src_page)
                .cloned()
                .unwrap_or_else(|| vec![0.0f32; page_elems]);
            self.kv_pages.insert(dst_page, copied);
        }
        if let Some((src_slot, dst_slot)) = slot_copy {
            let copied = self
                .rec_slots
                .get(&src_slot)
                .cloned()
                .unwrap_or_else(|| vec![0.0f32; self.cfg.hidden_size as usize]);
            self.rec_slots.insert(dst_slot, copied);
        }
        for &slot_id in zero_slots {
            if slot_id != NULL_SLOT_ID {
                self.rec_slots
                    .insert(slot_id, vec![0.0f32; self.cfg.hidden_size as usize]);
            }
        }
    }

    /// Executes one forward step matching the GPU `StepGraph`, updating `kv_pages` and
    /// `rec_slots` in place and returning `[tokens, vocab_size]` logits.
    pub fn forward_step(&mut self, batch: &StepBatch) -> Vec<f32> {
        let d = self.cfg.hidden_size as usize;
        let v = self.cfg.vocab_size as usize;
        let tpp = self.cfg.tokens_per_page as usize;
        let max_pages = self.cfg.max_pages_per_seq() as usize;
        let tokens = batch.tokens.len();
        let seqs = batch.seq_lens.len();

        let pt = &batch.page_tables[KV_STATE_NAME];
        let slots = &batch.slot_ids[REC_STATE_NAME];

        // 1. Embedding + Once position scale table -> h0[tokens, d].
        let mut h0 = vec![0.0f32; tokens * d];
        for t in 0..tokens {
            let tok = batch.tokens[t] as usize;
            let pos = batch.positions[t] as usize;
            for dim in 0..d {
                h0[t * d + dim] = self.weights.embed[tok * d + dim] + self.pos_scale[pos * d + dim];
            }
        }

        // 2. Layer 0 QKV projection: qkv = h0 @ [Wq; Wk; Wv]^T -> [tokens, 3*d].
        let mut qkv_w = Vec::with_capacity(3 * d * d);
        qkv_w.extend_from_slice(&self.weights.l0_wq);
        qkv_w.extend_from_slice(&self.weights.l0_wk);
        qkv_w.extend_from_slice(&self.weights.l0_wv);
        let qkv = matmul_nt(&h0, &qkv_w, tokens, 3 * d, d);

        // 3a. Write K and V into physical paged KV pool for every token in the batch.
        let page_elems = tpp * 2 * d;
        for t in 0..tokens {
            let seq = batch.token_seq_indices[t] as usize;
            let pos = batch.positions[t] as usize;
            let page_id = pt[seq * max_pages + (pos / tpp)];
            let off_in_page = pos % tpp;
            let page = self
                .kv_pages
                .entry(page_id)
                .or_insert_with(|| vec![0.0f32; page_elems]);
            let dst_base = off_in_page * 2 * d;
            page[dst_base..dst_base + d].copy_from_slice(&qkv[t * 3 * d + d..t * 3 * d + 2 * d]);
            page[dst_base + d..dst_base + 2 * d]
                .copy_from_slice(&qkv[t * 3 * d + 2 * d..t * 3 * d + 3 * d]);
        }

        // 3b. Causal single-head scaled dot-product attention reading from `kv_pages`.
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut attn_out = vec![0.0f32; tokens * d];
        for t in 0..tokens {
            let seq = batch.token_seq_indices[t] as usize;
            let pos = batch.positions[t] as usize;
            let seq_len = batch.seq_lens[seq] as usize;
            let attend_end = pos.min(seq_len.saturating_sub(1));
            let q = &qkv[t * 3 * d..t * 3 * d + d];

            let mut scores = Vec::with_capacity(attend_end + 1);
            let mut max_score = f32::NEG_INFINITY;
            for p in 0..=attend_end {
                let page_id = pt[seq * max_pages + (p / tpp)];
                let off_in_page = p % tpp;
                let page = &self.kv_pages[&page_id];
                let k = &page[off_in_page * 2 * d..off_in_page * 2 * d + d];
                let mut dot = 0.0f32;
                for dim in 0..d {
                    dot += q[dim] * k[dim];
                }
                let s = dot * inv_sqrt_d;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }

            let mut denom = 0.0f32;
            let mut weights_p = Vec::with_capacity(scores.len());
            for s in scores {
                let w = (s - max_score).exp();
                denom += w;
                weights_p.push(w);
            }
            for (p, w) in weights_p.into_iter().enumerate() {
                let prob = w / denom;
                let page_id = pt[seq * max_pages + (p / tpp)];
                let off_in_page = p % tpp;
                let page = &self.kv_pages[&page_id];
                let val = &page[off_in_page * 2 * d + d..off_in_page * 2 * d + 2 * d];
                for dim in 0..d {
                    attn_out[t * d + dim] += prob * val[dim];
                }
            }
        }

        // 4. Layer 0 output projection + residual: h1 = h0 + attn_out @ Wo^T.
        let l0_proj = matmul_nt(&attn_out, &self.weights.l0_wo, tokens, d, d);
        let mut h1 = vec![0.0f32; tokens * d];
        for i in 0..h1.len() {
            h1[i] = h0[i] + l0_proj[i];
        }

        // 5. Layer 1 input projection: ug = h1 @ Win^T -> [tokens, 2*d].
        let ug = matmul_nt(&h1, &self.weights.l1_win, tokens, 2 * d, d);

        // 6. Layer 1 causal PerSeq recurrent state mixing (honoring NULL_SLOT_ID == 0).
        let decay = self.cfg.rec_decay;
        let one_minus_decay = 1.0f32 - decay;
        let mut rec_out = vec![0.0f32; tokens * d];
        for (s, &slot_id) in slots.iter().enumerate().take(seqs) {
            for t in 0..tokens {
                if batch.token_seq_indices[t] as usize != s {
                    continue;
                }
                if slot_id == NULL_SLOT_ID {
                    for dim in 0..d {
                        rec_out[t * d + dim] = 0.0;
                    }
                    continue;
                }
                let state_vec = self
                    .rec_slots
                    .entry(slot_id)
                    .or_insert_with(|| vec![0.0f32; d]);
                for dim in 0..d {
                    let u = ug[t * 2 * d + dim];
                    let g = ug[t * 2 * d + d + dim];
                    let gate = 1.0f32 / (1.0f32 + (-g).exp());
                    let next_h = decay * state_vec[dim] + one_minus_decay * u;
                    state_vec[dim] = next_h;
                    rec_out[t * d + dim] = next_h * gate;
                }
            }
        }

        // 7. Layer 1 output projection + residual: h2 = h1 + rec_out @ Wout^T.
        let l1_proj = matmul_nt(&rec_out, &self.weights.l1_wout, tokens, d, d);
        let mut h2 = vec![0.0f32; tokens * d];
        for i in 0..h2.len() {
            h2[i] = h1[i] + l1_proj[i];
        }

        // 8. LM head projection using derived `lm_head_w`: logits = h2 @ lm_head^T.
        matmul_nt(&h2, &self.lm_head_derived, tokens, v, d)
    }
}

/// Row-major `D[m, n] = A[m, k] @ B[n, k]^T` accumulated in `f32`.
fn matmul_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[row * k + p] * b[col * k + p];
            }
            out[row * n + col] = acc;
        }
    }
    out
}
