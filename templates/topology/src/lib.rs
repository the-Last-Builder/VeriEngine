#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Multi-GPU parallelism (`TP`, `EP`, heterogeneous `PP`) and single-channel RDMA P/D handoff
//! reference template built strictly on the public `veriengine` SDK.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use veriengine::Diagnostic;
use veriengine::app::{
    DistributedTopology, PdController, PdEndpointConfig, PdHandoffToken, RankStageSpec,
};
use veriengine::model::{
    BatchRole, Capabilities, History, InputRole, ModelPackage, OutputRole, ServingBindings,
    StepBatch, StepDispatch, StepInputs,
};
use veriengine::step::{
    Access, CollectiveOp, DType, DimExpr, KernelArg, ModuleId, ModuleKind, OpId, ResourceSlice,
    StateKind, StateShardDecl, StepBuilder, StepGraph,
};
use veriengine::weights::{RankAssignment, WeightBind, WeightBindings, write_safetensors};

/// Canonical step program name for all topology graphs.
pub const TOPO_STEP_PROGRAM: &str = "forward_step";

/// Persistent state names.
pub const KV_STATE_NAME: &str = "kv_cache";
pub const REC_STATE_NAME: &str = "rec_state";

/// External input and output buffer names projected via [`ServingBindings`].
pub const BUF_TOK_IN: &str = "in_tok";
pub const BUF_POS_IN: &str = "in_pos";
pub const BUF_SEQ_IDX_IN: &str = "in_seq_idx";
pub const BUF_KV_PT_IN: &str = "in_kv_pt";
pub const BUF_REC_SLOT_IN: &str = "in_rec_slot";
pub const BUF_LOGITS_OUT: &str = "out_logits";

/// Kernel artifact descriptor used when compiling `StepGraph`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopologyKernelArtifact {
    pub sha256: String,
    pub source: String,
    pub kind: ModuleKind,
    pub target_sm: String,
}

impl TopologyKernelArtifact {
    /// Deterministic placeholder descriptor for pure-CPU static verification.
    #[must_use]
    pub fn cpu_placeholder(target_sm: &str) -> Self {
        Self {
            sha256: std::iter::repeat_n('0', 64).collect(),
            source: "topology_kernels.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: target_sm.to_owned(),
        }
    }
}

/// Geometry and mode configuration for the multi-GPU exact-oracle reference model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopologyModelConfig {
    pub vocab_size: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub tokens_per_page: u32,
    pub max_context_tokens: usize,
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    pub tp_world: u32,
    pub include_per_seq: bool,
    pub stall_millions: u32,
}

impl Default for TopologyModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32,
            num_heads: 2,
            head_dim: 8,
            tokens_per_page: 4,
            max_context_tokens: 64,
            max_batch_tokens: 64,
            max_batch_seqs: 8,
            tp_world: 1,
            include_per_seq: true,
            stall_millions: 0,
        }
    }
}

impl TopologyModelConfig {
    /// Total model hidden dimension (`num_heads * head_dim`).
    #[must_use]
    pub const fn hidden_size(&self) -> u32 {
        self.num_heads * self.head_dim
    }

    /// Number of attention heads owned by each tensor-parallel rank.
    #[must_use]
    pub const fn local_heads(&self) -> u32 {
        self.num_heads / self.tp_world
    }

    /// Local attention hidden dimension (`local_heads * head_dim`).
    #[must_use]
    pub const fn d_local(&self) -> u32 {
        self.local_heads() * self.head_dim
    }

    /// Maximum pages required per sequence.
    #[must_use]
    pub const fn max_pages_per_seq(&self) -> u32 {
        (self.max_context_tokens as u32).div_ceil(self.tokens_per_page)
    }

    /// Validates configuration divisibility and bounds.
    pub fn validate(&self) -> Result<(), Diagnostic> {
        if self.tp_world == 0 || !self.num_heads.is_multiple_of(self.tp_world) {
            return Err(Diagnostic::verify(
                "TopologyModelConfig.tp_world",
                "positive divisor of num_heads",
                format!("tp_world={}, num_heads={}", self.tp_world, self.num_heads),
                "num_heads must be divisible by tp_world",
            ));
        }
        if self.tokens_per_page == 0 || self.max_context_tokens == 0 || self.vocab_size == 0 {
            return Err(Diagnostic::verify(
                "TopologyModelConfig",
                "positive vocab_size, tokens_per_page, and max_context_tokens",
                format!(
                    "vocab={}, tpp={}, max_ctx={}",
                    self.vocab_size, self.tokens_per_page, self.max_context_tokens
                ),
                "model geometry dimensions must be positive",
            ));
        }
        Ok(())
    }

    /// Returns advertised [`Capabilities`] matching this configuration.
    pub fn capabilities(&self) -> Capabilities {
        Capabilities {
            supports_sampling: true,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: self.max_context_tokens,
            tool_parser_hint: None,
            requires_turn_boundaries: self.include_per_seq,
            max_speculative_tokens: 0,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        }
    }
}

/// Deterministic `F32` reference weights shared across single-GPU, `TP=2`, `PP=2`, and P/D runs.
#[derive(Clone, Debug)]
pub struct TopologyWeights {
    pub vocab: usize,
    pub d: usize,
    pub embed_w: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub lm_head_w: Vec<f32>,
}

impl TopologyWeights {
    /// Generates deterministic, well-conditioned weights for `cfg`.
    #[must_use]
    pub fn deterministic(cfg: &TopologyModelConfig) -> Self {
        let vocab = cfg.vocab_size as usize;
        let d = cfg.hidden_size() as usize;
        let fill = |len: usize, seed: u32, scale: f32| -> Vec<f32> {
            let mut out = Vec::with_capacity(len);
            let mut x = seed ^ 0x9E37_79B9;
            for _ in 0..len {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let norm = ((x & 0xFFFF) as f32 / 32768.0) - 1.0;
                out.push(norm * scale);
            }
            out
        };
        Self {
            vocab,
            d,
            embed_w: fill(vocab * d, 11, 0.50),
            w_q: fill(d * d, 23, 0.25),
            w_k: fill(d * d, 37, 0.25),
            w_v: fill(d * d, 53, 0.25),
            w_o: fill(d * d, 71, 0.25),
            w_rec: fill(d, 89, 0.60),
            lm_head_w: fill(vocab * d, 107, 0.40),
        }
    }

    /// Writes all weight tensors to a safetensors file at `path`.
    pub fn write_safetensors_file(&self, path: &Path) -> Result<(), Diagnostic> {
        let to_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let vocab = self.vocab as u64;
        let d = self.d as u64;
        let mut tensors: BTreeMap<String, (DType, Vec<u64>, Vec<u8>)> = BTreeMap::new();
        tensors.insert(
            "embed.weight".to_owned(),
            (DType::F32, vec![vocab, d], to_bytes(&self.embed_w)),
        );
        tensors.insert(
            "attn.wq".to_owned(),
            (DType::F32, vec![d, d], to_bytes(&self.w_q)),
        );
        tensors.insert(
            "attn.wk".to_owned(),
            (DType::F32, vec![d, d], to_bytes(&self.w_k)),
        );
        tensors.insert(
            "attn.wv".to_owned(),
            (DType::F32, vec![d, d], to_bytes(&self.w_v)),
        );
        tensors.insert(
            "attn.wo".to_owned(),
            (DType::F32, vec![d, d], to_bytes(&self.w_o)),
        );
        tensors.insert(
            "rec.weight".to_owned(),
            (DType::F32, vec![d], to_bytes(&self.w_rec)),
        );
        tensors.insert(
            "lm_head.weight".to_owned(),
            (DType::F32, vec![vocab, d], to_bytes(&self.lm_head_w)),
        );
        write_safetensors(path, &tensors)
    }

    /// Exact pure-CPU forward oracle returning logits for every token position in `tokens`.
    #[must_use]
    pub fn oracle_forward(&self, cfg: &TopologyModelConfig, tokens: &[u32]) -> Vec<Vec<f32>> {
        let d = self.d;
        let num_heads = cfg.num_heads as usize;
        let head_dim = cfg.head_dim as usize;
        let inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();

        let mut ks: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut vs: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut rec_state = vec![0.0f32; d];
        let mut all_logits = Vec::with_capacity(tokens.len());

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut h = vec![0.0f32; d];
            for (c, slot) in h.iter_mut().enumerate() {
                *slot = self.embed_w[tok as usize * d + c] + 0.01f32 * (pos as f32);
            }

            let mut q = vec![0.0f32; d];
            let mut k = vec![0.0f32; d];
            let mut v = vec![0.0f32; d];
            for c in 0..d {
                let mut qa = 0.0f32;
                let mut ka = 0.0f32;
                let mut va = 0.0f32;
                for (j, &xj) in h.iter().enumerate() {
                    qa += xj * self.w_q[c * d + j];
                    ka += xj * self.w_k[c * d + j];
                    va += xj * self.w_v[c * d + j];
                }
                q[c] = qa;
                k[c] = ka;
                v[c] = va;
            }
            ks.push(k);
            vs.push(v);

            let mut attn = vec![0.0f32; d];
            for head in 0..num_heads {
                let off = head * head_dim;
                let mut scores = Vec::with_capacity(pos + 1);
                let mut max_s = f32::NEG_INFINITY;
                for kp in &ks {
                    let mut dot = 0.0f32;
                    for l in 0..head_dim {
                        dot += q[off + l] * kp[off + l];
                    }
                    let sc = dot * inv_sqrt;
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0f32 / sum_e;
                for s in &mut scores {
                    *s *= inv;
                }
                for (p, &w) in scores.iter().enumerate() {
                    for l in 0..head_dim {
                        attn[off + l] += w * vs[p][off + l];
                    }
                }
            }

            let mut h1 = vec![0.0f32; d];
            for o in 0..d {
                let mut acc = 0.0f32;
                for (j, &aj) in attn.iter().enumerate() {
                    acc += aj * self.w_o[o * d + j];
                }
                h1[o] = h[o] + acc;
            }

            let h_final = if cfg.include_per_seq {
                let mut h2 = vec![0.0f32; d];
                for c in 0..d {
                    rec_state[c] = 0.75f32 * rec_state[c] + 0.25f32 * (h1[c] * self.w_rec[c]);
                    h2[c] = h1[c] + rec_state[c];
                }
                h2
            } else {
                h1
            };

            let mut logits = vec![0.0f32; self.vocab];
            for (v_idx, out) in logits.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (c, &hc) in h_final.iter().enumerate() {
                    acc += hc * self.lm_head_w[v_idx * d + c];
                }
                *out = acc;
            }
            all_logits.push(logits);
        }
        all_logits
    }

    /// Greedy token generation from the pure-CPU exact oracle.
    #[must_use]
    pub fn oracle_generate(
        &self,
        cfg: &TopologyModelConfig,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Vec<u32> {
        let mut seq = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let logits = self.oracle_forward(cfg, &seq);
            let last = &logits[logits.len() - 1];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in last.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = i;
                }
            }
            generated.push(best_id as u32);
            seq.push(best_id as u32);
        }
        generated
    }
}

/// Builds external [`ServingBindings`] for an SPMD (`TP=1` or `TP=2`) graph.
pub fn spmd_serving_bindings(include_per_seq: bool) -> ServingBindings {
    let mut sb = ServingBindings::new()
        .input(InputRole::TokenIds, BUF_TOK_IN)
        .input(InputRole::Positions, BUF_POS_IN)
        .input(InputRole::TokenSeqIndices, BUF_SEQ_IDX_IN)
        .input(
            InputRole::PageTable {
                state: KV_STATE_NAME.to_owned(),
            },
            BUF_KV_PT_IN,
        )
        .output(OutputRole::Logits, BUF_LOGITS_OUT)
        .program_batch(
            TOPO_STEP_PROGRAM,
            BatchRole::tokens_and_seqs("tokens", "seqs"),
        );
    if include_per_seq {
        sb = sb.input(
            InputRole::SlotIds {
                state: REC_STATE_NAME.to_owned(),
            },
            BUF_REC_SLOT_IN,
        );
    }
    sb
}

/// Builds checkpoint [`WeightBindings`] for an SPMD (`TP=1` or `TP=2`) model.
pub fn spmd_weight_bindings(tp_world: u32, include_per_seq: bool) -> WeightBindings {
    let mut wb = WeightBindings::new().bind("embed_w", WeightBind::tensor("embed.weight"));
    if tp_world > 1 {
        wb = wb
            .bind("w_q", WeightBind::tensor("attn.wq").shard("tp", 0))
            .bind("w_k", WeightBind::tensor("attn.wk").shard("tp", 0))
            .bind("w_v", WeightBind::tensor("attn.wv").shard("tp", 0))
            .bind("w_o", WeightBind::tensor("attn.wo").shard("tp", 1));
    } else {
        wb = wb
            .bind("w_q", WeightBind::tensor("attn.wq"))
            .bind("w_k", WeightBind::tensor("attn.wk"))
            .bind("w_v", WeightBind::tensor("attn.wv"))
            .bind("w_o", WeightBind::tensor("attn.wo"));
    }
    if include_per_seq {
        wb = wb.bind("w_rec", WeightBind::tensor("rec.weight"));
    }
    wb.bind("lm_head_w", WeightBind::tensor("lm_head.weight"))
}

struct KvOpDims {
    d: u64,
    d_local: u64,
    d_local_u32: u32,
    local_heads: u64,
    head_dim: u32,
    tpp: u64,
    max_pages: u64,
    page_stride_f32: u64,
}

fn add_embed_op(b: &mut StepBuilder, kmod: ModuleId, d_u32: u32) -> OpId {
    let d = u64::from(d_u32);
    b.op("embed", |o| {
        let p_tok = o.buf("tok", DType::U32, Access::In);
        let p_pos = o.buf("pos", DType::U32, Access::In);
        let p_w = o.buf("w", DType::F32, Access::In);
        let p_out = o.buf("out", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.kernel_1d(
            kmod,
            "topo_embed_f32",
            p_n,
            d_u32,
            vec![
                KernelArg::param(p_tok),
                KernelArg::param(p_pos),
                KernelArg::param(p_w),
                KernelArg::param(p_out),
                KernelArg::dim_u32(p_n),
                KernelArg::dim_u32(d),
            ],
        );
    })
}

fn add_kv_ops(b: &mut StepBuilder, kmod: ModuleId, dims: &KvOpDims) -> (OpId, OpId) {
    let op_write = b.op("write_kv", |o| {
        let p_h = o.buf("h", DType::F32, Access::In);
        let p_pos = o.buf("pos", DType::U32, Access::In);
        let p_seq = o.buf("seq", DType::U32, Access::In);
        let p_pt = o.buf("pt", DType::U32, Access::In);
        let p_wk = o.buf("wk", DType::F32, Access::In);
        let p_wv = o.buf("wv", DType::F32, Access::In);
        let p_kv = o.state("kv", Access::InOut);
        let p_n = o.dim("n");
        o.kernel_1d(
            kmod,
            "topo_write_kv_f32",
            p_n,
            dims.d_local_u32,
            vec![
                KernelArg::param(p_h),
                KernelArg::param(p_pos),
                KernelArg::param(p_seq),
                KernelArg::param(p_pt),
                KernelArg::param(p_wk),
                KernelArg::param(p_wv),
                KernelArg::param(p_kv),
                KernelArg::dim_u32(p_n),
                KernelArg::dim_u32(dims.d),
                KernelArg::dim_u32(dims.d_local),
                KernelArg::dim_u32(dims.tpp),
                KernelArg::dim_u32(dims.max_pages),
                KernelArg::dim_u32(dims.page_stride_f32),
            ],
        );
    });
    let op_attend = b.op("attend_kv", |o| {
        let p_h = o.buf("h", DType::F32, Access::In);
        let p_pos = o.buf("pos", DType::U32, Access::In);
        let p_seq = o.buf("seq", DType::U32, Access::In);
        let p_pt = o.buf("pt", DType::U32, Access::In);
        let p_wq = o.buf("wq", DType::F32, Access::In);
        let p_kv = o.state("kv", Access::In);
        let p_out = o.buf("out", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.kernel(
            kmod,
            "topo_attend_kv_f32",
            [
                DimExpr::from(p_n),
                DimExpr::Const(dims.local_heads),
                DimExpr::Const(1),
            ],
            [dims.head_dim, 1, 1],
            vec![
                KernelArg::param(p_h),
                KernelArg::param(p_pos),
                KernelArg::param(p_seq),
                KernelArg::param(p_pt),
                KernelArg::param(p_wq),
                KernelArg::param(p_kv),
                KernelArg::param(p_out),
                KernelArg::dim_u32(p_n),
                KernelArg::dim_u32(dims.d),
                KernelArg::dim_u32(dims.d_local),
                KernelArg::dim_u32(u64::from(dims.head_dim)),
                KernelArg::dim_u32(dims.tpp),
                KernelArg::dim_u32(dims.max_pages),
                KernelArg::dim_u32(dims.page_stride_f32),
            ],
        );
    });
    (op_write, op_attend)
}

fn add_row_proj_and_res_ops(
    b: &mut StepBuilder,
    kmod: ModuleId,
    d_local: u64,
    d_u32: u32,
) -> (OpId, OpId) {
    let d = u64::from(d_u32);
    let op_proj = b.op("row_proj", |o| {
        let p_x = o.buf("x", DType::F32, Access::In);
        let p_w = o.buf("w", DType::F32, Access::In);
        let p_y = o.buf("y", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.kernel_1d(
            kmod,
            "topo_row_proj_f32",
            p_n,
            d_u32,
            vec![
                KernelArg::param(p_x),
                KernelArg::param(p_w),
                KernelArg::param(p_y),
                KernelArg::dim_u32(p_n),
                KernelArg::dim_u32(d_local),
                KernelArg::dim_u32(d),
            ],
        );
    });
    let op_res = b.op("residual_add", |o| {
        let p_a = o.buf("a", DType::F32, Access::In);
        let p_b = o.buf("b", DType::F32, Access::In);
        let p_out = o.buf("out", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.kernel_1d(
            kmod,
            "topo_residual_add_f32",
            p_n,
            d_u32,
            vec![
                KernelArg::param(p_a),
                KernelArg::param(p_b),
                KernelArg::param(p_out),
                KernelArg::dim_u32(DimExpr::from(p_n) * d),
            ],
        );
    });
    (op_proj, op_res)
}

fn add_rec_op(b: &mut StepBuilder, kmod: ModuleId, d_u32: u32, slot_stride_f32: u64) -> OpId {
    let d = u64::from(d_u32);
    b.op("recurrent_step", |o| {
        let p_h = o.buf("h", DType::F32, Access::In);
        let p_seq = o.buf("seq", DType::U32, Access::In);
        let p_slot = o.buf("slot", DType::U32, Access::In);
        let p_w = o.buf("w", DType::F32, Access::In);
        let p_st = o.state("st", Access::InOut);
        let p_out = o.buf("out", DType::F32, Access::Out);
        let p_n = o.dim("n");
        let p_s = o.dim("s");
        o.kernel_1d(
            kmod,
            "topo_recurrent_step_f32",
            p_s,
            d_u32,
            vec![
                KernelArg::param(p_h),
                KernelArg::param(p_seq),
                KernelArg::param(p_slot),
                KernelArg::param(p_w),
                KernelArg::param(p_st),
                KernelArg::param(p_out),
                KernelArg::dim_u32(p_n),
                KernelArg::dim_u32(p_s),
                KernelArg::dim_u32(d),
                KernelArg::dim_u32(slot_stride_f32),
            ],
        );
    })
}

fn add_lm_head_op(b: &mut StepBuilder, kmod: ModuleId, d_u32: u32, vocab_size: u32) -> OpId {
    let d = u64::from(d_u32);
    let vocab = u64::from(vocab_size);
    b.op("lm_head", |o| {
        let p_h = o.buf("h", DType::F32, Access::In);
        let p_w = o.buf("w", DType::F32, Access::In);
        let p_out = o.buf("out", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.kernel_1d(
            kmod,
            "topo_lm_head_f32",
            p_n,
            vocab_size,
            vec![
                KernelArg::param(p_h),
                KernelArg::param(p_w),
                KernelArg::param(p_out),
                KernelArg::dim_u32(p_n),
                KernelArg::dim_u32(d),
                KernelArg::dim_u32(vocab),
            ],
        );
    })
}

/// Builds the SPMD `StepGraph` (`TP=1` or `TP=2`, hybrid `Paged + PerSeq` or pure `Paged`).
pub fn build_spmd_step_graph(
    cfg: &TopologyModelConfig,
    kernel: &TopologyKernelArtifact,
) -> Result<StepGraph, Diagnostic> {
    cfg.validate()?;
    let d = u64::from(cfg.hidden_size());
    let d_u32 = cfg.hidden_size();
    let d_local = u64::from(cfg.d_local());
    let vocab = u64::from(cfg.vocab_size);
    let max_pages = u64::from(cfg.max_pages_per_seq());

    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", cfg.max_batch_tokens as u64);
    let v_seq = b.var("seqs", cfg.max_batch_seqs as u64);
    let tp_group = b.group("tp", cfg.tp_world);

    let in_tok = b.input(BUF_TOK_IN, DType::U32, [v_tok]);
    let in_pos = b.input(BUF_POS_IN, DType::U32, [v_tok]);
    let in_seq_idx = b.input(BUF_SEQ_IDX_IN, DType::U32, [v_tok]);
    let in_kv_pt = b.input(
        BUF_KV_PT_IN,
        DType::U32,
        [DimExpr::from(v_seq), max_pages.into()],
    );
    let in_rec_slot = cfg
        .include_per_seq
        .then(|| b.input(BUF_REC_SLOT_IN, DType::U32, [v_seq]));
    let out_logits = b.output(
        BUF_LOGITS_OUT,
        DType::F32,
        [DimExpr::from(v_tok), vocab.into()],
    );

    let embed_w = b.weight("embed_w", DType::F32, [vocab, d]);
    let w_q = b.weight("w_q", DType::F32, [d_local, d]);
    let w_k = b.weight("w_k", DType::F32, [d_local, d]);
    let w_v = b.weight("w_v", DType::F32, [d_local, d]);
    let w_o = b.weight("w_o", DType::F32, [d, d_local]);
    let w_rec = cfg
        .include_per_seq
        .then(|| b.weight("w_rec", DType::F32, [d]));
    let lm_head_w = b.weight("lm_head_w", DType::F32, [vocab, d]);

    let ws_h0 = b.workspace("ws_h0", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_attn = b.workspace(
        "ws_attn",
        DType::F32,
        [DimExpr::from(v_tok), d_local.into()],
    );
    let ws_proj = b.workspace("ws_proj", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_reduced = (cfg.tp_world > 1)
        .then(|| b.workspace("ws_reduced", DType::F32, [DimExpr::from(v_tok), d.into()]));
    let ws_h1 = b.workspace("ws_h1", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_h2 = cfg
        .include_per_seq
        .then(|| b.workspace("ws_h2", DType::F32, [DimExpr::from(v_tok), d.into()]));
    let ws_stalled = (cfg.stall_millions > 0)
        .then(|| b.workspace("ws_stalled", DType::F32, [DimExpr::from(v_tok), d.into()]));

    let kv_bytes_per_tok = 2 * d_local * 4;
    let kv_state = if cfg.tp_world > 1 {
        b.state(
            KV_STATE_NAME,
            StateKind::Paged {
                bytes_per_token: kv_bytes_per_tok,
                tokens_per_page: cfg.tokens_per_page,
            },
            false,
            Some(StateShardDecl::ByHeads {
                group: tp_group,
                segments: 1,
            }),
        )
    } else {
        b.paged_state(KV_STATE_NAME, kv_bytes_per_tok, cfg.tokens_per_page)
    };
    let rec_state = cfg
        .include_per_seq
        .then(|| b.per_seq_state(REC_STATE_NAME, d * 4));

    let page_stride_f32 = b.paged_frame_bytes()?.unwrap_or(0) / 4;
    let slot_stride_f32 = b.per_seq_frame_bytes()?.unwrap_or(0) / 4;
    let kmod = b.module(
        "topo_mod",
        &kernel.sha256,
        &kernel.source,
        kernel.kind,
        &kernel.target_sm,
    );

    let op_embed = add_embed_op(&mut b, kmod, d_u32);
    let (op_write_kv, op_attend_kv) = add_kv_ops(
        &mut b,
        kmod,
        &KvOpDims {
            d,
            d_local,
            d_local_u32: cfg.d_local(),
            local_heads: u64::from(cfg.local_heads()),
            head_dim: cfg.head_dim,
            tpp: u64::from(cfg.tokens_per_page),
            max_pages,
            page_stride_f32,
        },
    );
    let (op_row_proj, op_res) = add_row_proj_and_res_ops(&mut b, kmod, d_local, d_u32);
    let op_all_reduce = (cfg.tp_world > 1).then(|| {
        b.op("tp_all_reduce", |o| {
            let p_src = o.buf("src", DType::F32, Access::In);
            let p_dst = o.buf("dst", DType::F32, Access::Out);
            let p_n = o.dim("n");
            o.collective(
                CollectiveOp::AllReduce,
                tp_group,
                ResourceSlice::param(p_src),
                ResourceSlice::param(p_dst),
                DimExpr::from(p_n) * d,
            );
        })
    });
    let op_rec = cfg
        .include_per_seq
        .then(|| add_rec_op(&mut b, kmod, d_u32, slot_stride_f32));
    let op_stall = (cfg.stall_millions > 0).then(|| {
        let spin = cfg.stall_millions;
        b.op("fault_stall", |o| {
            let p_x = o.buf("x", DType::F32, Access::In);
            let p_y = o.buf("y", DType::F32, Access::Out);
            let p_n = o.dim("n");
            o.kernel_1d(
                kmod,
                "topo_stall_f32",
                p_n,
                d_u32,
                vec![
                    KernelArg::param(p_x),
                    KernelArg::param(p_y),
                    KernelArg::dim_u32(DimExpr::from(p_n) * d),
                    KernelArg::dim_u32(u64::from(spin)),
                ],
            );
        })
    });
    let op_lm_head = add_lm_head_op(&mut b, kmod, d_u32, cfg.vocab_size);

    b.step_program(TOPO_STEP_PROGRAM, true, |p| {
        p.call(op_embed, |c| {
            c.buf(in_tok).buf(in_pos).buf(embed_w).buf(ws_h0).dim(v_tok);
        });
        p.call(op_write_kv, |c| {
            c.buf(ws_h0)
                .buf(in_pos)
                .buf(in_seq_idx)
                .buf(in_kv_pt)
                .buf(w_k)
                .buf(w_v)
                .state(kv_state)
                .dim(v_tok);
        });
        p.call(op_attend_kv, |c| {
            c.buf(ws_h0)
                .buf(in_pos)
                .buf(in_seq_idx)
                .buf(in_kv_pt)
                .buf(w_q)
                .state(kv_state)
                .buf(ws_attn)
                .dim(v_tok);
        });
        p.call(op_row_proj, |c| {
            c.buf(ws_attn).buf(w_o).buf(ws_proj).dim(v_tok);
        });
        let attn_final = if let (Some(ar_op), Some(red_buf)) = (op_all_reduce, ws_reduced) {
            p.call(ar_op, |c| {
                c.lane(0).buf(ws_proj).buf(red_buf).dim(v_tok);
            });
            red_buf
        } else {
            ws_proj
        };
        p.call(op_res, |c| {
            c.buf(ws_h0).buf(attn_final).buf(ws_h1).dim(v_tok);
        });
        let mut head_in =
            if let (Some(rec_op), Some(slot_buf), Some(rec_w), Some(rec_st), Some(h2)) =
                (op_rec, in_rec_slot, w_rec, rec_state, ws_h2)
            {
                p.call(rec_op, |c| {
                    c.buf(ws_h1)
                        .buf(in_seq_idx)
                        .buf(slot_buf)
                        .buf(rec_w)
                        .state(rec_st)
                        .buf(h2)
                        .dim(v_tok)
                        .dim(v_seq);
                });
                h2
            } else {
                ws_h1
            };
        if let (Some(stall_op), Some(stalled_buf)) = (op_stall, ws_stalled) {
            p.call(stall_op, |c| {
                c.buf(head_in).buf(stalled_buf).dim(v_tok);
            });
            head_in = stalled_buf;
        }
        p.call(op_lm_head, |c| {
            c.buf(head_in).buf(lm_head_w).buf(out_logits).dim(v_tok);
        });
    });

    Ok(b.build())
}

/// Builds a statically verifiable Expert-Parallel (`EP=2`) MoE `StepGraph` demonstrating a fixed
/// `AllToAll` collective chain on `lane 0`.
pub fn build_ep_step_graph(
    cfg: &TopologyModelConfig,
    kernel: &TopologyKernelArtifact,
) -> Result<StepGraph, Diagnostic> {
    let d = u64::from(cfg.hidden_size());
    let d_u32 = cfg.hidden_size();
    let vocab = u64::from(cfg.vocab_size);
    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", cfg.max_batch_tokens as u64);
    let ep_group = b.group("ep", 2);
    let in_tok = b.input(BUF_TOK_IN, DType::U32, [v_tok]);
    let in_pos = b.input(BUF_POS_IN, DType::U32, [v_tok]);
    let out_logits = b.output(
        BUF_LOGITS_OUT,
        DType::F32,
        [DimExpr::from(v_tok), vocab.into()],
    );
    let embed_w = b.weight("embed_w", DType::F32, [vocab, d]);
    let lm_head_w = b.weight("lm_head_w", DType::F32, [vocab, d]);
    let ws_h0 = b.workspace("ws_h0", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_disp = b.workspace("ws_disp", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_comb = b.workspace("ws_comb", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let kmod = b.module(
        "topo_mod",
        &kernel.sha256,
        &kernel.source,
        kernel.kind,
        &kernel.target_sm,
    );

    let op_embed = add_embed_op(&mut b, kmod, d_u32);
    let op_dispatch = b.op("ep_dispatch_a2a", |o| {
        let p_src = o.buf("src", DType::F32, Access::In);
        let p_dst = o.buf("dst", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.collective(
            CollectiveOp::AllToAll,
            ep_group,
            ResourceSlice::param(p_src),
            ResourceSlice::param(p_dst),
            DimExpr::from(p_n) * (d / 2),
        );
    });
    let op_combine = b.op("ep_combine_a2a", |o| {
        let p_src = o.buf("src", DType::F32, Access::In);
        let p_dst = o.buf("dst", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.collective(
            CollectiveOp::AllToAll,
            ep_group,
            ResourceSlice::param(p_src),
            ResourceSlice::param(p_dst),
            DimExpr::from(p_n) * (d / 2),
        );
    });
    let op_lm = add_lm_head_op(&mut b, kmod, d_u32, cfg.vocab_size);

    b.step_program(TOPO_STEP_PROGRAM, true, |p| {
        p.call(op_embed, |c| {
            c.buf(in_tok).buf(in_pos).buf(embed_w).buf(ws_h0).dim(v_tok);
        });
        p.call(op_dispatch, |c| {
            c.lane(0).buf(ws_h0).buf(ws_disp).dim(v_tok);
        });
        p.call(op_combine, |c| {
            c.lane(0).buf(ws_disp).buf(ws_comb).dim(v_tok);
        });
        p.call(op_lm, |c| {
            c.buf(ws_comb).buf(lm_head_w).buf(out_logits).dim(v_tok);
        });
    });
    Ok(b.build())
}

fn build_pp2_stage0_graph(
    base_cfg: &TopologyModelConfig,
    kernel: &TopologyKernelArtifact,
) -> Result<StepGraph, Diagnostic> {
    let d = u64::from(base_cfg.hidden_size());
    let d_u32 = base_cfg.hidden_size();
    let vocab = u64::from(base_cfg.vocab_size);
    let max_pages = u64::from(base_cfg.max_pages_per_seq());

    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", base_cfg.max_batch_tokens as u64);
    let v_seq = b.var("seqs", base_cfg.max_batch_seqs as u64);
    let pp_group = b.group("pp", 2);

    let in_tok = b.input(BUF_TOK_IN, DType::U32, [v_tok]);
    let in_pos = b.input(BUF_POS_IN, DType::U32, [v_tok]);
    let in_seq_idx = b.input(BUF_SEQ_IDX_IN, DType::U32, [v_tok]);
    let in_kv_pt = b.input(
        BUF_KV_PT_IN,
        DType::U32,
        [DimExpr::from(v_seq), max_pages.into()],
    );

    let embed_w = b.weight("embed_w", DType::F32, [vocab, d]);
    let w_q = b.weight("w_q", DType::F32, [d, d]);
    let w_k = b.weight("w_k", DType::F32, [d, d]);
    let w_v = b.weight("w_v", DType::F32, [d, d]);
    let w_o = b.weight("w_o", DType::F32, [d, d]);

    let ws_h0 = b.workspace("ws_h0", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_attn = b.workspace("ws_attn", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_proj = b.workspace("ws_proj", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_h1 = b.workspace("ws_h1", DType::F32, [DimExpr::from(v_tok), d.into()]);

    let kv_state = b.paged_state(KV_STATE_NAME, 2 * d * 4, base_cfg.tokens_per_page);
    let page_stride_f32 = b.paged_frame_bytes()?.unwrap_or(0) / 4;
    let kmod = b.module(
        "topo_mod",
        &kernel.sha256,
        &kernel.source,
        kernel.kind,
        &kernel.target_sm,
    );

    let op_embed = add_embed_op(&mut b, kmod, d_u32);
    let (op_write_kv, op_attend_kv) = add_kv_ops(
        &mut b,
        kmod,
        &KvOpDims {
            d,
            d_local: d,
            d_local_u32: d_u32,
            local_heads: u64::from(base_cfg.num_heads),
            head_dim: base_cfg.head_dim,
            tpp: u64::from(base_cfg.tokens_per_page),
            max_pages,
            page_stride_f32,
        },
    );
    let (op_row_proj, op_res) = add_row_proj_and_res_ops(&mut b, kmod, d, d_u32);
    let op_send = b.op("pp_send_stage1", |o| {
        let p_src = o.buf("src", DType::F32, Access::In);
        let p_n = o.dim("n");
        o.send(
            pp_group,
            1,
            ResourceSlice::param(p_src),
            DimExpr::from(p_n) * d,
        );
    });

    b.step_program(TOPO_STEP_PROGRAM, true, |p| {
        p.call(op_embed, |c| {
            c.buf(in_tok).buf(in_pos).buf(embed_w).buf(ws_h0).dim(v_tok);
        });
        p.call(op_write_kv, |c| {
            c.buf(ws_h0)
                .buf(in_pos)
                .buf(in_seq_idx)
                .buf(in_kv_pt)
                .buf(w_k)
                .buf(w_v)
                .state(kv_state)
                .dim(v_tok);
        });
        p.call(op_attend_kv, |c| {
            c.buf(ws_h0)
                .buf(in_pos)
                .buf(in_seq_idx)
                .buf(in_kv_pt)
                .buf(w_q)
                .state(kv_state)
                .buf(ws_attn)
                .dim(v_tok);
        });
        p.call(op_row_proj, |c| {
            c.buf(ws_attn).buf(w_o).buf(ws_proj).dim(v_tok);
        });
        p.call(op_res, |c| {
            c.buf(ws_h0).buf(ws_proj).buf(ws_h1).dim(v_tok);
        });
        p.call(op_send, |c| {
            c.lane(0).buf(ws_h1).dim(v_tok);
        });
    });
    Ok(b.build())
}

fn build_pp2_stage1_graph(
    base_cfg: &TopologyModelConfig,
    kernel: &TopologyKernelArtifact,
) -> Result<StepGraph, Diagnostic> {
    let d = u64::from(base_cfg.hidden_size());
    let d_u32 = base_cfg.hidden_size();
    let vocab = u64::from(base_cfg.vocab_size);

    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", base_cfg.max_batch_tokens as u64);
    let v_seq = b.var("seqs", base_cfg.max_batch_seqs as u64);
    let pp_group = b.group("pp", 2);

    let in_seq_idx = b.input(BUF_SEQ_IDX_IN, DType::U32, [v_tok]);
    let in_rec_slot = b.input(BUF_REC_SLOT_IN, DType::U32, [v_seq]);
    let out_logits = b.output(
        BUF_LOGITS_OUT,
        DType::F32,
        [DimExpr::from(v_tok), vocab.into()],
    );

    let w_rec = b.weight("w_rec", DType::F32, [d]);
    let lm_head_w = b.weight("lm_head_w", DType::F32, [vocab, d]);
    let ws_h1 = b.workspace("ws_h1", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_h2 = b.workspace("ws_h2", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let rec_state = b.per_seq_state(REC_STATE_NAME, d * 4);
    let slot_stride_f32 = b.per_seq_frame_bytes()?.unwrap_or(0) / 4;
    let kmod = b.module(
        "topo_mod",
        &kernel.sha256,
        &kernel.source,
        kernel.kind,
        &kernel.target_sm,
    );

    let op_recv = b.op("pp_recv_stage0", |o| {
        let p_dst = o.buf("dst", DType::F32, Access::Out);
        let p_n = o.dim("n");
        o.recv(
            pp_group,
            0,
            ResourceSlice::param(p_dst),
            DimExpr::from(p_n) * d,
        );
    });
    let op_rec = add_rec_op(&mut b, kmod, d_u32, slot_stride_f32);
    let op_lm = add_lm_head_op(&mut b, kmod, d_u32, base_cfg.vocab_size);

    b.step_program(TOPO_STEP_PROGRAM, true, |p| {
        p.call(op_recv, |c| {
            c.lane(0).buf(ws_h1).dim(v_tok);
        });
        p.call(op_rec, |c| {
            c.buf(ws_h1)
                .buf(in_seq_idx)
                .buf(in_rec_slot)
                .buf(w_rec)
                .state(rec_state)
                .buf(ws_h2)
                .dim(v_tok)
                .dim(v_seq);
        });
        p.call(op_lm, |c| {
            c.buf(ws_h2).buf(lm_head_w).buf(out_logits).dim(v_tok);
        });
    });
    Ok(b.build())
}

/// Builds heterogeneous 2-stage Pipeline Parallel (`PP=2`) [`RankStageSpec`]s matching the exact
/// single-GPU 2-layer hybrid model (`Stage 0: Paged KV + Send -> Stage 1: Recv + PerSeq + Logits`).
pub fn build_pp2_stage_specs(
    cfg: &TopologyModelConfig,
    kernel: &TopologyKernelArtifact,
) -> Result<Vec<RankStageSpec>, Diagnostic> {
    let mut base_cfg = cfg.clone();
    base_cfg.tp_world = 1;
    base_cfg.include_per_seq = true;
    base_cfg.validate()?;

    let stage0_graph = build_pp2_stage0_graph(&base_cfg, kernel)?;
    let stage0_wb = WeightBindings::new()
        .bind("embed_w", WeightBind::tensor("embed.weight"))
        .bind("w_q", WeightBind::tensor("attn.wq"))
        .bind("w_k", WeightBind::tensor("attn.wk"))
        .bind("w_v", WeightBind::tensor("attn.wv"))
        .bind("w_o", WeightBind::tensor("attn.wo"));
    let stage0_sb = ServingBindings::new()
        .input(InputRole::TokenIds, BUF_TOK_IN)
        .input(InputRole::Positions, BUF_POS_IN)
        .input(InputRole::TokenSeqIndices, BUF_SEQ_IDX_IN)
        .input(
            InputRole::PageTable {
                state: KV_STATE_NAME.to_owned(),
            },
            BUF_KV_PT_IN,
        )
        .program_batch(
            TOPO_STEP_PROGRAM,
            BatchRole::tokens_and_seqs("tokens", "seqs"),
        );

    let stage1_graph = build_pp2_stage1_graph(&base_cfg, kernel)?;
    let stage1_wb = WeightBindings::new()
        .bind("w_rec", WeightBind::tensor("rec.weight"))
        .bind("lm_head_w", WeightBind::tensor("lm_head.weight"));
    let stage1_sb = ServingBindings::new()
        .input(InputRole::TokenSeqIndices, BUF_SEQ_IDX_IN)
        .input(
            InputRole::SlotIds {
                state: REC_STATE_NAME.to_owned(),
            },
            BUF_REC_SLOT_IN,
        )
        .output(OutputRole::Logits, BUF_LOGITS_OUT)
        .program_batch(
            TOPO_STEP_PROGRAM,
            BatchRole::tokens_and_seqs("tokens", "seqs"),
        );

    Ok(vec![
        RankStageSpec::new(stage0_graph, stage0_wb, stage0_sb),
        RankStageSpec::new(stage1_graph, stage1_wb, stage1_sb),
    ])
}

/// Concrete [`ModelPackage`] for single-GPU, `TP=2`, or `PP=2` reference topology execution.
#[derive(Clone, Debug)]
pub struct TopologyModelPackage {
    config: TopologyModelConfig,
    reference_graph: StepGraph,
}

impl TopologyModelPackage {
    /// Validates `config`, constructs the reference `StepGraph`, and returns the package.
    pub fn try_new(
        config: TopologyModelConfig,
        kernel: &TopologyKernelArtifact,
    ) -> Result<Self, Diagnostic> {
        let reference_graph = build_spmd_step_graph(&config, kernel)?;
        Ok(Self {
            config,
            reference_graph,
        })
    }

    /// Borrows the model configuration.
    #[must_use]
    pub const fn config(&self) -> &TopologyModelConfig {
        &self.config
    }
}

impl ModelPackage for TopologyModelPackage {
    fn package_id(&self) -> &str {
        env!("CARGO_PKG_NAME")
    }

    fn capabilities(&self) -> Capabilities {
        self.config.capabilities()
    }

    fn serving_bindings(&self) -> ServingBindings {
        spmd_serving_bindings(self.config.include_per_seq)
    }

    fn weight_bindings(&self) -> WeightBindings {
        spmd_weight_bindings(self.config.tp_world, self.config.include_per_seq)
    }

    fn reference_graph(&self) -> StepGraph {
        self.reference_graph.clone()
    }

    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
        out.set_var("tokens", batch.tokens.len() as u64);
        out.set_var("seqs", batch.seq_lens.len() as u64);
        out.set_u32_slice(BUF_TOK_IN, &batch.tokens);
        out.set_u32_slice(BUF_POS_IN, &batch.positions);
        out.set_u32_slice(BUF_SEQ_IDX_IN, &batch.token_seq_indices);
        if let Some(pt) = batch.page_tables.get(KV_STATE_NAME) {
            out.set_u32_slice(BUF_KV_PT_IN, pt);
        }
        if let Some(slots) = batch.slot_ids.get(REC_STATE_NAME) {
            out.set_u32_slice(BUF_REC_SLOT_IN, slots);
        }
        StepDispatch::program(TOPO_STEP_PROGRAM)
    }
}

/// Builds a validated `TP=W` [`DistributedTopology`] over `devices` with optional step timeout.
pub fn build_tp_topology(
    devices: Vec<i32>,
    step_timeout: Option<Duration>,
) -> Result<DistributedTopology, Diagnostic> {
    let world = devices.len() as u32;
    let mut ranks = Vec::with_capacity(devices.len());
    for r in 0..world {
        ranks.push(RankAssignment::single_gpu().with_group("tp", r, world)?);
    }
    let mut topo = DistributedTopology::spmd(devices, ranks)?;
    if let Some(timeout) = step_timeout {
        topo = topo.with_step_timeout(timeout)?;
    }
    Ok(topo)
}

/// Builds a validated heterogeneous 2-stage `PP=2` [`DistributedTopology`] over `[dev0, dev1]`.
pub fn build_pp2_topology(
    devices: [i32; 2],
    cfg: &TopologyModelConfig,
    kernel: &TopologyKernelArtifact,
) -> Result<DistributedTopology, Diagnostic> {
    let ranks = vec![
        RankAssignment::single_gpu().with_group("pp", 0, 2)?,
        RankAssignment::single_gpu().with_group("pp", 1, 2)?,
    ];
    let stages = build_pp2_stage_specs(cfg, kernel)?;
    DistributedTopology::spmd(devices.to_vec(), ranks)?
        .with_rank_stages(stages)?
        .with_logits_rank(1)
}

/// Constructs a paired `PdEndpointConfig` and unbound `PdController` for disaggregated P/D serving.
pub fn build_pd_pair(
    node_id: u64,
    bind_addr: SocketAddr,
    rdma_device: Option<String>,
    gid_index: u32,
) -> (PdEndpointConfig, PdController) {
    let mut ep = PdEndpointConfig::new(node_id, bind_addr).with_rdma_gid_index(gid_index);
    if let Some(dev) = rdma_device {
        ep = ep.with_rdma_device(dev);
    }
    (ep, PdController::new())
}

/// Formats consumer submission inputs `(prompt_tokens, history)` from a serialized [`PdHandoffToken`].
pub fn decode_pd_handoff_for_consumer(
    raw_json: &str,
    has_per_seq: bool,
) -> Result<(PdHandoffToken, Vec<u32>, History), Diagnostic> {
    let token = PdHandoffToken::from_json(raw_json)?;
    let prompt = token.consumer_prompt_tokens();
    let history = token.consumer_history(has_per_seq);
    Ok((token, prompt, history))
}
