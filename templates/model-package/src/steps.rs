//! Pure-Rust typed-ID `StepBuilder` construction of the 2-layer Toy `StepGraph` (`Init` + `Step`),
//! external [`ServingBindings`], dynamic `plan_step` input staging, and [`OpCandidate`] builder
//! for `swap_graph` hot reload.

use makos::model::{
    BatchRole, InputRole, OutputRole, ServingBindings, StepBatch, StepDispatch, StepInputs,
    recommended_frame_size, recommended_per_seq_frame_size,
};
use makos::opt::{OpCandidate, OpPatch, PatchProvenance, ProvenanceKind};
use makos::step::{
    Access, DType, DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId, ModuleKind,
    ParamIdx, ResourceSlice, StateKind, StepBuilder, StepGraph, VerifyErrors,
};

use crate::config::ToyModelConfig;
use crate::state::{
    KV_STATE_NAME, REC_STATE_NAME, kv_bytes_per_token, rec_bytes_per_seq, toy_state_specs,
};

/// Canonical graph key inside [`makos::model::ModelPackage::build_reference_graphs`].
pub const TOY_GRAPH_NAME: &str = "reference";
/// Canonical `ProgramKind::Step` name inside the Toy `StepGraph`.
pub const TOY_STEP_PROGRAM: &str = "forward_step";

/// Input / output buffer names bound via [`ServingBindings`].
pub const BUF_TOK_IN: &str = "in_tok";
pub const BUF_POS_IN: &str = "in_pos";
pub const BUF_SEQ_IDX_IN: &str = "in_seq_idx";
pub const BUF_KV_PT_IN: &str = "in_kv_pt";
pub const BUF_REC_SLOT_IN: &str = "in_rec_slot";
pub const BUF_SEQ_LENS_IN: &str = "in_seq_lens";
pub const BUF_LOGITS_OUT: &str = "out_logits";

/// Module artifact descriptor supplied when building the Toy `StepGraph`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToyKernelArtifact {
    pub sha256: String,
    pub source: String,
    pub kind: ModuleKind,
    pub target_sm: String,
}

impl ToyKernelArtifact {
    /// Deterministic placeholder descriptor for pure-CPU static verification tests (no GPU binary required).
    pub fn cpu_placeholder(target_sm: &str) -> Self {
        Self {
            sha256: std::iter::repeat_n('0', 64).collect(),
            source: "toy_kernels.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: target_sm.to_owned(),
        }
    }

    fn to_module_decl(&self, name: &str) -> ModuleDecl {
        ModuleDecl {
            name: name.to_owned(),
            sha256: self.sha256.clone(),
            source: self.source.clone(),
            kind: self.kind,
            target_sm: self.target_sm.clone(),
        }
    }
}

/// Pair of init (`Init`) and runtime step (`Step`) kernel modules.
///
/// Separating load-time init kernels (`toy_init_mod`) from runtime step kernels (`toy_mod`)
/// allows step-kernel recompilation and optimization to hot-swap cleanly via `Engine::swap_graph`
/// without altering the `Init` compatibility digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToyKernelBundle {
    pub init: ToyKernelArtifact,
    pub step: ToyKernelArtifact,
}

impl ToyKernelBundle {
    /// Deterministic placeholder bundle for pure-CPU static verification tests (no GPU binary required).
    pub fn cpu_placeholder(target_sm: &str) -> Self {
        Self {
            init: ToyKernelArtifact {
                sha256: std::iter::repeat_n('1', 64).collect(),
                source: "toy_init_kernels.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: target_sm.to_owned(),
            },
            step: ToyKernelArtifact::cpu_placeholder(target_sm),
        }
    }
}

/// External northbound serving-role bindings for the Toy `StepGraph`.
pub fn toy_serving_bindings() -> ServingBindings {
    ServingBindings::new()
        .input(InputRole::TokenIds, BUF_TOK_IN)
        .input(InputRole::Positions, BUF_POS_IN)
        .input(
            InputRole::Custom("token_seq_indices".to_owned()),
            BUF_SEQ_IDX_IN,
        )
        .input(
            InputRole::PageTable {
                state: KV_STATE_NAME.to_owned(),
            },
            BUF_KV_PT_IN,
        )
        .input(
            InputRole::SlotIds {
                state: REC_STATE_NAME.to_owned(),
            },
            BUF_REC_SLOT_IN,
        )
        .input(InputRole::SeqLens, BUF_SEQ_LENS_IN)
        .output(OutputRole::Logits, BUF_LOGITS_OUT)
        .program_batch(
            TOY_STEP_PROGRAM,
            BatchRole::tokens_and_seqs("tokens", "seqs"),
        )
}

/// Builds the complete 2-layer Toy `StepGraph` (`Init` + `Step` programs) with typed IDs.
pub fn build_toy_step_graph(
    cfg: &ToyModelConfig,
    kernels: &ToyKernelBundle,
) -> Result<StepGraph, VerifyErrors> {
    let d = u64::from(cfg.hidden_size);
    let v = u64::from(cfg.vocab_size);
    let max_ctx = cfg.max_context_tokens as u64;
    let max_pages = u64::from(cfg.max_pages_per_seq());
    let tpp = u64::from(cfg.tokens_per_page);
    let specs = toy_state_specs(cfg);
    let page_stride_bytes = recommended_frame_size(&specs)
        .map(|sz| sz as u64)
        .unwrap_or_else(|_| (tpp * 2 * d * 4).next_multiple_of(4096));
    let page_stride_elems = page_stride_bytes / 4;
    let slot_stride_bytes = recommended_per_seq_frame_size(&specs)
        .ok()
        .flatten()
        .map(|sz| sz as u64)
        .unwrap_or_else(|| (d * 4).next_multiple_of(4096));
    let slot_stride_elems = slot_stride_bytes / 4;
    let inv_sqrt_d = 1.0f32 / (cfg.hidden_size as f32).sqrt();
    let d_u32 = cfg.hidden_size;

    let mut b = StepBuilder::new();
    let v_tok = b.var("tokens", cfg.max_batch_tokens);
    let v_seq = b.var("seqs", cfg.max_batch_seqs);
    let _tp = b.group("tp", 1);

    // Step inputs & output logits.
    let in_tok = b.input(BUF_TOK_IN, DType::U32, [v_tok]);
    let in_pos = b.input(BUF_POS_IN, DType::U32, [v_tok]);
    let in_seq_idx = b.input(BUF_SEQ_IDX_IN, DType::U32, [v_tok]);
    let in_kv_pt = b.input(
        BUF_KV_PT_IN,
        DType::U32,
        [DimExpr::from(v_seq), max_pages.into()],
    );
    let in_rec_slot = b.input(BUF_REC_SLOT_IN, DType::U32, [v_seq]);
    let in_seq_lens = b.input(BUF_SEQ_LENS_IN, DType::U32, [v_seq]);
    let out_logits = b.output(BUF_LOGITS_OUT, DType::F32, [DimExpr::from(v_tok), v.into()]);

    // Load-time staging buffer (read only in `Init`, freed immediately after).
    let lm_head_src = b.staging("lm_head_src", DType::F32, [v, d]);

    // Resident weights (bound externally via WeightBindings or derived during Init).
    let embed_w = b.weight("embed_w", DType::F32, [v, d]);
    let pos_scale_w = b.weight_derived("pos_scale_w", DType::F32, [max_ctx, d]);
    let l0_qkv_w = b.weight("l0_qkv_w", DType::F32, [3 * d, d]);
    let l0_o_w = b.weight("l0_o_w", DType::F32, [d, d]);
    let l1_in_w = b.weight("l1_in_w", DType::F32, [2 * d, d]);
    let l1_out_w = b.weight("l1_out_w", DType::F32, [d, d]);
    let lm_head_w = b.weight_derived("lm_head_w", DType::F32, [v, d]);

    // Step-local workspaces (automatically packed into shared 256B-aligned arena).
    let ws_h0 = b.workspace("ws_h0", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_qkv = b.workspace("ws_qkv", DType::F32, [DimExpr::from(v_tok), (3 * d).into()]);
    let ws_attn = b.workspace("ws_attn", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_proj = b.workspace("ws_proj", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_h1 = b.workspace("ws_h1", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_ug = b.workspace("ws_ug", DType::F32, [DimExpr::from(v_tok), (2 * d).into()]);
    let ws_rec = b.workspace("ws_rec", DType::F32, [DimExpr::from(v_tok), d.into()]);
    let ws_h2 = b.workspace("ws_h2", DType::F32, [DimExpr::from(v_tok), d.into()]);

    // Persistent opaque dynamic state pools.
    let kv_state = b.state(
        KV_STATE_NAME,
        StateKind::Paged {
            bytes_per_token: kv_bytes_per_token(cfg),
            tokens_per_page: cfg.tokens_per_page,
        },
        false,
        None,
    );
    let rec_state = b.state(
        REC_STATE_NAME,
        StateKind::PerSeq {
            bytes_per_seq: rec_bytes_per_seq(cfg),
        },
        false,
        None,
    );

    // Modules.
    let init_mod = b.module(
        "toy_init_mod",
        &kernels.init.sha256,
        &kernels.init.source,
        kernels.init.kind,
        &kernels.init.target_sm,
    );
    let step_mod = b.module(
        "toy_mod",
        &kernels.step.sha256,
        &kernels.step.source,
        kernels.step.kind,
        &kernels.step.target_sm,
    );

    // Ops (100% self-contained with op-local Dim params; zero global var leakage).
    let once_pos_scale = b.op("once_pos_scale", |o| {
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            init_mod,
            "toy_once_pos_scale",
            (max_ctx * d).div_ceil(128),
            128,
            vec![
                KernelArg::param(dst),
                KernelArg::dim_u32(max_ctx),
                KernelArg::dim_u32(d),
            ],
        );
    });
    let derive_scale_copy = b.op("derive_scale_copy", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            init_mod,
            "toy_derive_scale_copy",
            (v * d).div_ceil(128),
            128,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(v * d),
                KernelArg::const_f32(cfg.derive_head_scale),
            ],
        );
    });
    let embed_pos = b.op("embed_pos", |o| {
        let tok = o.buf("tok", DType::U32, Access::In);
        let pos = o.buf("pos", DType::U32, Access::In);
        let embed = o.buf("embed", DType::F32, Access::In);
        let pos_scale = o.buf("pos_scale", DType::F32, Access::In);
        let out = o.buf("out", DType::F32, Access::Out);
        let n_tok = o.dim("tokens");
        o.kernel_1d(
            step_mod,
            "toy_embed_pos",
            n_tok,
            d_u32,
            vec![
                KernelArg::param(tok),
                KernelArg::param(pos),
                KernelArg::param(embed),
                KernelArg::param(pos_scale),
                KernelArg::param(out),
                KernelArg::dim_u32(n_tok),
                KernelArg::dim_u32(d),
            ],
        );
    });
    let linear_f32 = b.op("linear_f32", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let w = o.buf("w", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        let m = o.dim("tokens");
        let n = o.dim("out_dim");
        let k = o.dim("in_dim");
        o.gemm(
            ResourceSlice::param(x),
            ResourceSlice::param(w),
            ResourceSlice::param(y),
            m,
            n,
            k,
        )
        .with_gemm_flags(false, true, false);
    });
    let paged_attn = b.op("paged_attn", |o| {
        let qkv = o.buf("qkv", DType::F32, Access::In);
        let pos = o.buf("pos", DType::U32, Access::In);
        let seq_idx = o.buf("seq_idx", DType::U32, Access::In);
        let page_table = o.buf("page_table", DType::U32, Access::In);
        let seq_lens = o.buf("seq_lens", DType::U32, Access::In);
        let kv = o.state("kv_state", Access::InOut);
        let out = o.buf("out", DType::F32, Access::Out);
        let n_tok = o.dim("tokens");
        o.kernel_1d(
            step_mod,
            "toy_kv_write",
            n_tok,
            d_u32,
            vec![
                KernelArg::param(qkv),
                KernelArg::param(pos),
                KernelArg::param(seq_idx),
                KernelArg::param(page_table),
                KernelArg::param(kv),
                KernelArg::dim_u32(n_tok),
                KernelArg::dim_u32(d),
                KernelArg::dim_u32(tpp),
                KernelArg::dim_u32(max_pages),
                KernelArg::dim_u32(page_stride_elems),
            ],
        );
        o.kernel_1d(
            step_mod,
            "toy_paged_attn",
            n_tok,
            d_u32,
            vec![
                KernelArg::param(qkv),
                KernelArg::param(pos),
                KernelArg::param(seq_idx),
                KernelArg::param(page_table),
                KernelArg::param(seq_lens),
                KernelArg::param(kv),
                KernelArg::param(out),
                KernelArg::dim_u32(n_tok),
                KernelArg::dim_u32(d),
                KernelArg::dim_u32(tpp),
                KernelArg::dim_u32(max_pages),
                KernelArg::dim_u32(page_stride_elems),
                KernelArg::const_f32(inv_sqrt_d),
            ],
        );
    });
    let recurrent_mix = b.op("recurrent_mix", |o| {
        let ug = o.buf("ug", DType::F32, Access::In);
        let seq_idx = o.buf("seq_idx", DType::U32, Access::In);
        let slot_ids = o.buf("slot_ids", DType::U32, Access::In);
        let rec = o.state("rec_state", Access::InOut);
        let out = o.buf("out", DType::F32, Access::Out);
        let n_tok = o.dim("tokens");
        let n_seq = o.dim("seqs");
        o.kernel_1d(
            step_mod,
            "toy_recurrent_mix",
            n_seq,
            d_u32,
            vec![
                KernelArg::param(ug),
                KernelArg::param(seq_idx),
                KernelArg::param(slot_ids),
                KernelArg::param(rec),
                KernelArg::param(out),
                KernelArg::dim_u32(n_tok),
                KernelArg::dim_u32(n_seq),
                KernelArg::dim_u32(d),
                KernelArg::dim_u32(slot_stride_elems),
                KernelArg::const_f32(cfg.rec_decay),
            ],
        );
    });
    let residual_add = b.op("residual_add", |o| {
        let a = o.buf("a", DType::F32, Access::In);
        let b_in = o.buf("b", DType::F32, Access::In);
        let out = o.buf("out", DType::F32, Access::Out);
        let n_tok = o.dim("tokens");
        o.kernel_1d(
            step_mod,
            "toy_residual_add",
            n_tok,
            d_u32,
            vec![
                KernelArg::param(a),
                KernelArg::param(b_in),
                KernelArg::param(out),
                KernelArg::dim_u32(DimExpr::from(n_tok) * d),
            ],
        );
    });

    // Load-time Init programs: derive `lm_head_w` (staging freed automatically) + initialize `pos_scale_w`.
    b.init_program("derive_head", |p| {
        p.call(derive_scale_copy, |c| {
            c.buf(lm_head_src).buf(lm_head_w);
        });
    });
    b.init_program("init_once", |p| {
        p.call(once_pos_scale, |c| {
            c.buf(pos_scale_w);
        });
    });

    // Main per-step forward program (CUDA Graph capturable).
    b.step_program(TOY_STEP_PROGRAM, true, |p| {
        // 0. Embed + position scale -> ws_h0
        p.call(embed_pos, |c| {
            c.buf(in_tok)
                .buf(in_pos)
                .buf(embed_w)
                .buf(pos_scale_w)
                .buf(ws_h0)
                .dim(v_tok);
        });
        // 1. Layer 0 QKV linear -> ws_qkv
        p.call(linear_f32, |c| {
            c.buf(ws_h0)
                .buf(l0_qkv_w)
                .buf(ws_qkv)
                .dim(v_tok)
                .dim(3 * d)
                .dim(d);
        });
        // 2. Layer 0 paged KV update + causal attention -> ws_attn
        p.call(paged_attn, |c| {
            c.buf(ws_qkv)
                .buf(in_pos)
                .buf(in_seq_idx)
                .buf(in_kv_pt)
                .buf(in_seq_lens)
                .state(kv_state)
                .buf(ws_attn)
                .dim(v_tok);
        });
        // 3. Layer 0 output projection -> ws_proj
        p.call(linear_f32, |c| {
            c.buf(ws_attn)
                .buf(l0_o_w)
                .buf(ws_proj)
                .dim(v_tok)
                .dim(d)
                .dim(d);
        });
        // 4. Layer 0 residual -> ws_h1
        p.call(residual_add, |c| {
            c.buf(ws_h0).buf(ws_proj).buf(ws_h1).dim(v_tok);
        });
        // 5. Layer 1 input projection -> ws_ug
        p.call(linear_f32, |c| {
            c.buf(ws_h1)
                .buf(l1_in_w)
                .buf(ws_ug)
                .dim(v_tok)
                .dim(2 * d)
                .dim(d);
        });
        // 6. Layer 1 PerSeq recurrent mixing -> ws_rec
        p.call(recurrent_mix, |c| {
            c.buf(ws_ug)
                .buf(in_seq_idx)
                .buf(in_rec_slot)
                .state(rec_state)
                .buf(ws_rec)
                .dim(v_tok)
                .dim(v_seq);
        });
        // 7. Layer 1 output projection -> ws_proj
        p.call(linear_f32, |c| {
            c.buf(ws_rec)
                .buf(l1_out_w)
                .buf(ws_proj)
                .dim(v_tok)
                .dim(d)
                .dim(d);
        });
        // 8. Layer 1 residual -> ws_h2
        p.call(residual_add, |c| {
            c.buf(ws_h1).buf(ws_proj).buf(ws_h2).dim(v_tok);
        });
        // 9. LM head projection -> out_logits
        p.call(linear_f32, |c| {
            c.buf(ws_h2)
                .buf(lm_head_w)
                .buf(out_logits)
                .dim(v_tok)
                .dim(v)
                .dim(d);
        });
    });

    Ok(b.build())
}

/// Builds an [`OpCandidate`] splicing an alternate `residual_add` kernel module for step-boundary
/// `Engine::swap_graph` weight-reusing hot reload.
pub fn build_alt_residual_candidate(
    cfg: &ToyModelConfig,
    alt_kernel: &ToyKernelArtifact,
) -> OpCandidate {
    let d = u64::from(cfg.hidden_size);
    OpCandidate {
        op: "residual_add".to_owned(),
        patch: OpPatch {
            provenance: PatchProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: alt_kernel.target_sm.clone(),
                repro_cmd: format!("kernels/build_kernels.sh {}", alt_kernel.target_sm),
            },
            modules: vec![alt_kernel.to_module_decl("toy_alt_mod")],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                action: LaunchAction::Kernel {
                    module: ModuleId(0),
                    entry: "toy_residual_add_alt".to_owned(),
                    grid: [
                        DimExpr::Param(ParamIdx(3)),
                        DimExpr::Const(1),
                        DimExpr::Const(1),
                    ],
                    block: [cfg.hidden_size, 1, 1],
                    shared_mem: DimExpr::Const(0),
                    cluster: None,
                    pdl: false,
                    args: vec![
                        KernelArg::param(ParamIdx(0)),
                        KernelArg::param(ParamIdx(1)),
                        KernelArg::param(ParamIdx(2)),
                        KernelArg::dim_u32(DimExpr::Param(ParamIdx(3)) * d),
                    ],
                },
                when: None,
            }],
        },
    }
}

/// Host-side dynamic step planner populating `StepInputs` from a [`StepBatch`].
pub fn plan_toy_step(batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
    out.clear();
    out.set_var("tokens", batch.tokens.len() as u64);
    out.set_var("seqs", batch.seq_lens.len() as u64);
    out.set_u32_slice(BUF_TOK_IN, &batch.tokens);
    out.set_u32_slice(BUF_POS_IN, &batch.positions);
    out.set_u32_slice(BUF_SEQ_IDX_IN, &batch.token_seq_indices);
    out.set_u32_slice(BUF_SEQ_LENS_IN, &batch.seq_lens);
    if let Some(pt) = batch.page_tables.get(KV_STATE_NAME) {
        out.set_u32_slice(BUF_KV_PT_IN, pt);
    }
    if let Some(slots) = batch.slot_ids.get(REC_STATE_NAME) {
        out.set_u32_slice(BUF_REC_SLOT_IN, slots);
    }
    StepDispatch {
        graph_name: TOY_GRAPH_NAME.to_owned(),
        program_name: TOY_STEP_PROGRAM.to_owned(),
    }
}
