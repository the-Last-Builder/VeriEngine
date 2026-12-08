//! `StepBuilder` + `OpManifest` construction of the 2-layer Toy `StepGraph` (`Derive` + `Once` +
//! `Step`), dynamic `plan_step` input staging, and `Candidate` builder for `swap_graph` hot reload.

use std::collections::BTreeMap;

use makos_contract::{StepBatch, StepDispatch, StepInputs};
use makos_pool::{recommended_frame_size, recommended_per_seq_frame_size};
use makos_step::{
    BatchRole, Candidate, CandidateProvenance, CandidateTarget, DType, InputRole, LaunchArg,
    LaunchDecl, LaunchTarget, ManifestBindings, ModuleDecl, ModuleKind, OpImpl, OutputRole,
    ProvenanceKind, ScalarExpr, StepBuilder, StepGraph, VerifyErrors, WeightBind,
    parse_op_manifest_toml,
};

use crate::config::ToyModelConfig;
use crate::state::{KV_STATE_NAME, REC_STATE_NAME, toy_state_specs, toy_step_state_decls};
use crate::weights::l0_qkv_weight_bind;

const TOY_OPS_TOML: &str = include_str!("../kernels/ops.toml");

/// Canonical graph key inside [`makos_contract::ModelPackage::build_reference_graphs`].
pub const TOY_GRAPH_NAME: &str = "reference";
/// Canonical `ProgramKind::Step` name inside the Toy `StepGraph`.
pub const TOY_STEP_PROGRAM: &str = "forward_step";

/// Input / output buffer names projected via `InputRole` / `OutputRole`.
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

    fn to_module_decl(&self) -> ModuleDecl {
        ModuleDecl {
            sha256: self.sha256.clone(),
            source: self.source.clone(),
            kind: self.kind,
            target_sm: self.target_sm.clone(),
        }
    }
}

/// Pair of init (`Once`/`Derive`) and runtime step kernel modules.
///
/// Separating load-time init kernels (`toy_init_mod`) from runtime step kernels (`toy_mod`)
/// allows step-kernel recompilation and optimization to hot-swap cleanly via `Engine::swap_graph`
/// without altering the `Derive`/`Once` compatibility digest.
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

/// Builds the complete 2-layer Toy `StepGraph` (`Derive`, `Once`, and `Step` programs).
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

    let bindings = ManifestBindings::new()
        .u64("d", d)
        .u64("v", v)
        .u64("max_ctx", max_ctx)
        .u64("max_pages", max_pages)
        .u64("tpp", tpp)
        .u64("page_stride_elems", page_stride_elems)
        .u64("slot_stride_elems", slot_stride_elems)
        .f32("derive_head_scale", cfg.derive_head_scale)
        .f32("inv_sqrt_d", inv_sqrt_d)
        .f32("rec_decay", cfg.rec_decay);
    let ops = parse_op_manifest_toml(TOY_OPS_TOML, "kernels/ops.toml")?.materialize(&bindings)?;

    let tok = || ScalarExpr::var("tokens");
    let seq = || ScalarExpr::var("seqs");

    let graph = StepBuilder::new()
        .var("tokens", cfg.max_batch_tokens)
        .var("seqs", cfg.max_batch_seqs)
        .topology_group("tp", 1)
        // Step inputs (annotated with semantic InputRoles for model-agnostic GraphRoleBindings).
        .input_buf(BUF_TOK_IN, InputRole::TokenIds, DType::U32, tok() * 4)
        .input_buf(BUF_POS_IN, InputRole::Positions, DType::U32, tok() * 4)
        .input_buf(
            BUF_SEQ_IDX_IN,
            InputRole::Custom("token_seq_indices".to_owned()),
            DType::U32,
            tok() * 4,
        )
        .input_buf(
            BUF_KV_PT_IN,
            InputRole::PageTable {
                state: KV_STATE_NAME.to_owned(),
            },
            DType::U32,
            seq() * (max_pages * 4),
        )
        .input_buf(
            BUF_REC_SLOT_IN,
            InputRole::SlotIds {
                state: REC_STATE_NAME.to_owned(),
            },
            DType::U32,
            seq() * 4,
        )
        .input_buf(BUF_SEQ_LENS_IN, InputRole::SeqLens, DType::U32, seq() * 4)
        // Load-time Source buffer (read only in `Derive`, freed immediately after).
        .source_buf(
            "lm_head_src",
            DType::F32,
            v * d * 4,
            WeightBind::tensor("lm_head.weight"),
        )
        // Resident weights (bound from safetensors or initialized by Derive / Once).
        .weight_bound(
            "embed_w",
            DType::F32,
            v * d * 4,
            WeightBind::tensor("model.embed.weight"),
        )
        .weight_derived("pos_scale_w", DType::F32, max_ctx * d * 4)
        .weight_bound("l0_qkv_w", DType::F32, 3 * d * d * 4, l0_qkv_weight_bind())
        .weight_bound(
            "l0_o_w",
            DType::F32,
            d * d * 4,
            WeightBind::tensor("model.layers.0.attn.w_o.weight"),
        )
        .weight_bound(
            "l1_in_w",
            DType::F32,
            2 * d * d * 4,
            WeightBind::tensor("model.layers.1.rec.w_in.weight"),
        )
        .weight_bound(
            "l1_out_w",
            DType::F32,
            d * d * 4,
            WeightBind::tensor("model.layers.1.rec.w_out.weight"),
        )
        .weight_derived("lm_head_w", DType::F32, v * d * 4)
        // Step-local workspaces and output logits.
        .workspace("ws_h0", DType::F32, tok() * (d * 4))
        .workspace("ws_qkv", DType::F32, tok() * (3 * d * 4))
        .workspace("ws_attn", DType::F32, tok() * (d * 4))
        .workspace("ws_proj", DType::F32, tok() * (d * 4))
        .workspace("ws_h1", DType::F32, tok() * (d * 4))
        .workspace("ws_ug", DType::F32, tok() * (2 * d * 4))
        .workspace("ws_rec", DType::F32, tok() * (d * 4))
        .workspace("ws_h2", DType::F32, tok() * (d * 4))
        .output_buf(
            BUF_LOGITS_OUT,
            OutputRole::Logits,
            DType::F32,
            tok() * (v * 4),
        )
        .module("toy_init_mod", kernels.init.to_module_decl())
        .module("toy_mod", kernels.step.to_module_decl())
        .states(toy_step_state_decls(cfg))
        .load_manifest(ops)
        // Load-time Derive program: scales `lm_head_src` into resident `lm_head_w` (then frees Source).
        .derive_program("derive_head", |p| {
            p.call("derive_scale_copy", |c| {
                c.bufs([("src", "lm_head_src"), ("dst", "lm_head_w")])
            });
        })
        // Load-time Once program: initializes constant `pos_scale_w` directly on GPU.
        .once_program("init_once", |p| {
            p.call("once_pos_scale", |c| c.buf("dst", "pos_scale_w"));
        })
        // Main per-step forward program (CUDA Graph capturable).
        .step_program(
            TOY_STEP_PROGRAM,
            true,
            Some(BatchRole::tokens_and_seqs("tokens", "seqs")),
            |p| {
                // 0. Embed + position scale -> ws_h0
                p.call("embed_pos", |c| {
                    c.bufs([
                        ("tok", BUF_TOK_IN),
                        ("pos", BUF_POS_IN),
                        ("embed", "embed_w"),
                        ("pos_scale", "pos_scale_w"),
                        ("out", "ws_h0"),
                    ])
                });
                // 1. Layer 0 QKV linear -> ws_qkv
                p.call("linear_f32", |c| {
                    c.bufs([("x", "ws_h0"), ("w", "l0_qkv_w"), ("y", "ws_qkv")])
                        .scalar_const("out_dim", 3 * d)
                        .scalar_const("in_dim", d)
                });
                // 2. Layer 0 paged KV update + causal attention -> ws_attn
                p.call("paged_attn", |c| {
                    c.bufs([
                        ("qkv", "ws_qkv"),
                        ("pos", BUF_POS_IN),
                        ("seq_idx", BUF_SEQ_IDX_IN),
                        ("page_table", BUF_KV_PT_IN),
                        ("seq_lens", BUF_SEQ_LENS_IN),
                        ("out", "ws_attn"),
                    ])
                    .state("kv_state", KV_STATE_NAME)
                });
                // 3. Layer 0 output projection -> ws_proj
                p.call("linear_f32", |c| {
                    c.bufs([("x", "ws_attn"), ("w", "l0_o_w"), ("y", "ws_proj")])
                        .scalar_const("out_dim", d)
                        .scalar_const("in_dim", d)
                });
                // 4. Layer 0 residual -> ws_h1
                p.call("residual_add", |c| {
                    c.bufs([("a", "ws_h0"), ("b", "ws_proj"), ("out", "ws_h1")])
                });
                // 5. Layer 1 input projection -> ws_ug
                p.call("linear_f32", |c| {
                    c.bufs([("x", "ws_h1"), ("w", "l1_in_w"), ("y", "ws_ug")])
                        .scalar_const("out_dim", 2 * d)
                        .scalar_const("in_dim", d)
                });
                // 6. Layer 1 PerSeq recurrent mixing -> ws_rec
                p.call("recurrent_mix", |c| {
                    c.bufs([
                        ("ug", "ws_ug"),
                        ("seq_idx", BUF_SEQ_IDX_IN),
                        ("slot_ids", BUF_REC_SLOT_IN),
                        ("out", "ws_rec"),
                    ])
                    .state("rec_state", REC_STATE_NAME)
                });
                // 7. Layer 1 output projection -> ws_proj
                p.call("linear_f32", |c| {
                    c.bufs([("x", "ws_rec"), ("w", "l1_out_w"), ("y", "ws_proj")])
                        .scalar_const("out_dim", d)
                        .scalar_const("in_dim", d)
                });
                // 8. Layer 1 residual -> ws_h2
                p.call("residual_add", |c| {
                    c.bufs([("a", "ws_h1"), ("b", "ws_proj"), ("out", "ws_h2")])
                });
                // 9. LM head projection -> out_logits
                p.call("linear_f32", |c| {
                    c.bufs([("x", "ws_h2"), ("w", "lm_head_w"), ("y", BUF_LOGITS_OUT)])
                        .scalar_const("out_dim", v)
                        .scalar_const("in_dim", d)
                });
            },
        )
        .build();

    Ok(graph)
}

/// Builds a [`Candidate`] splicing an alternate `residual_add` kernel module for step-boundary
/// `Engine::swap_graph` weight-reusing hot reload.
pub fn build_alt_residual_candidate(
    cfg: &ToyModelConfig,
    alt_kernel: &ToyKernelArtifact,
) -> Candidate {
    let d = u64::from(cfg.hidden_size);
    Candidate {
        target: CandidateTarget::Op("residual_add".to_owned()),
        provenance: CandidateProvenance {
            kind: ProvenanceKind::Authored,
            target_sm: alt_kernel.target_sm.clone(),
            repro_cmd: format!("kernels/build_kernels.sh {}", alt_kernel.target_sm),
        },
        modules: BTreeMap::from([("toy_alt_mod".to_owned(), alt_kernel.to_module_decl())]),
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "toy_alt_mod".to_owned(),
                    entry: "toy_residual_add_alt".to_owned(),
                },
                grid: [
                    ScalarExpr::var("tokens"),
                    ScalarExpr::constant(1),
                    ScalarExpr::constant(1),
                ],
                block: [cfg.hidden_size, 1, 1],
                shared_mem: ScalarExpr::constant(0),
                cluster: None,
                pdl: false,
                when: None,
                args: vec![
                    LaunchArg::Param {
                        name: "a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "b".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "out".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::scalar_u32(ScalarExpr::var("tokens") * d),
                ],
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
