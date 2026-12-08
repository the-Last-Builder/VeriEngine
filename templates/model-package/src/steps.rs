//! `StepBuilder` construction of the 2-layer Toy `StepGraph` (`Derive` + `Once` + `Step`),
//! dynamic `plan_step` input staging, and `Candidate` builder for `swap_graph` hot swapping.

use std::collections::BTreeMap;

use makos_contract::{StepBatch, StepDispatch, StepInputs};
use makos_step::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, Candidate, CandidateProvenance,
    CandidateTarget, DType, ExternOp, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl,
    ModuleKind, OpDecl, OpImpl, OpParam, OutputRole, ParamAccess, ParamKind, ProgramDecl,
    ProgramKind, ProvenanceKind, ScalarExpr, StepBuilder, StepGraph, WeightBind,
};

use makos_pool::{recommended_frame_size, recommended_per_seq_frame_size};

use crate::config::ToyModelConfig;
use crate::state::{KV_STATE_NAME, REC_STATE_NAME, toy_state_specs, toy_step_state_decls};
use crate::weights::l0_qkv_weight_bind;

/// Canonical graph key inside [`makos_contract::ModelPackage::build_reference_graphs`].
pub const TOY_GRAPH_NAME: &str = "reference";
/// Canonical `ProgramKind::Step` name inside the Toy `StepGraph`.
pub const TOY_STEP_PROGRAM: &str = "forward_step";

/// Input buffer names (projected via `InputRole`, kept centralized here for `plan_step`).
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
pub fn build_toy_step_graph(cfg: &ToyModelConfig, kernels: &ToyKernelBundle) -> StepGraph {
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

    let mut builder = StepBuilder::new()
        .var("tokens", cfg.max_batch_tokens)
        .var("seqs", cfg.max_batch_seqs)
        .topology_group("tp", 1)
        // Step inputs (annotated with semantic InputRoles for model-agnostic GraphRoleBindings).
        .buffer(
            BUF_TOK_IN,
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::TokenIds),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 4),
                export: false,
            },
        )
        .buffer(
            BUF_POS_IN,
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::Positions),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 4),
                export: false,
            },
        )
        .buffer(
            BUF_SEQ_IDX_IN,
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::Custom("token_seq_indices".to_owned())),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 4),
                export: false,
            },
        )
        .buffer(
            BUF_KV_PT_IN,
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::PageTable {
                        state: KV_STATE_NAME.to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("seqs"), max_pages * 4),
                export: false,
            },
        )
        .buffer(
            BUF_REC_SLOT_IN,
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SlotIds {
                        state: REC_STATE_NAME.to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("seqs"), 4),
                export: false,
            },
        )
        .buffer(
            BUF_SEQ_LENS_IN,
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SeqLens),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("seqs"), 4),
                export: false,
            },
        )
        // Load-time Source buffer (read only in `Derive`, freed immediately after!).
        .buffer(
            "lm_head_src",
            BufferDecl {
                kind: BufferKind::Source {
                    bind: WeightBind::Tensor {
                        source_name: "lm_head.weight".to_owned(),
                        shard: None,
                    },
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(v * d * 4),
                export: false,
            },
        )
        // Resident weights (bound from safetensors or initialized by Derive / Once).
        .buffer(
            "embed_w",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "model.embed.weight".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(v * d * 4),
                export: false,
            },
        )
        .buffer(
            "pos_scale_w",
            BufferDecl {
                kind: BufferKind::Weight { bind: None },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(max_ctx * d * 4),
                export: false,
            },
        )
        .buffer(
            "l0_qkv_w",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(l0_qkv_weight_bind()),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(3 * d * d * 4),
                export: false,
            },
        )
        .buffer(
            "l0_o_w",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "model.layers.0.attn.w_o.weight".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(d * d * 4),
                export: false,
            },
        )
        .buffer(
            "l1_in_w",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "model.layers.1.rec.w_in.weight".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(2 * d * d * 4),
                export: false,
            },
        )
        .buffer(
            "l1_out_w",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "model.layers.1.rec.w_out.weight".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(d * d * 4),
                export: false,
            },
        )
        .buffer(
            "lm_head_w",
            BufferDecl {
                kind: BufferKind::Weight { bind: None },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(v * d * 4),
                export: false,
            },
        )
        // Step-local workspaces.
        .buffer(
            "ws_h0",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_qkv",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 3 * d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_attn",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_proj",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_h1",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_ug",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 2 * d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_rec",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), d * 4),
                export: false,
            },
        )
        .buffer(
            "ws_h2",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), d * 4),
                export: false,
            },
        )
        // Output logits buffer.
        .buffer(
            BUF_LOGITS_OUT,
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), v * 4),
                export: false,
            },
        )
        .module(
            "toy_init_mod",
            ModuleDecl {
                sha256: kernels.init.sha256.clone(),
                source: kernels.init.source.clone(),
                kind: kernels.init.kind,
                target_sm: kernels.init.target_sm.clone(),
            },
        )
        .module(
            "toy_mod",
            ModuleDecl {
                sha256: kernels.step.sha256.clone(),
                source: kernels.step.source.clone(),
                kind: kernels.step.kind,
                target_sm: kernels.step.target_sm.clone(),
            },
        );

    for (name, decl) in toy_step_state_decls(cfg) {
        builder = builder.state(name, decl);
    }

    // Ops:
    builder
        .op(
            "once_pos_scale",
            OpDecl {
                params: vec![OpParam {
                    name: "dst".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::Out,
                }],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "toy_init_mod".to_owned(),
                            entry: "toy_once_pos_scale".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant((max_ctx * d).div_ceil(128)),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "dst".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(max_ctx)),
                            LaunchArg::scalar_u32(ScalarExpr::constant(d)),
                        ],
                    }],
                },
            },
        )
        .op(
            "derive_scale_copy",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "src".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "dst".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "toy_init_mod".to_owned(),
                            entry: "toy_derive_scale_copy".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant((v * d).div_ceil(128)),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "src".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "dst".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(v * d)),
                            LaunchArg::const_f32(cfg.derive_head_scale),
                        ],
                    }],
                },
            },
        )
        .op(
            "embed_pos",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "tok".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "pos".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "embed".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "pos_scale".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "toy_mod".to_owned(),
                            entry: "toy_embed_pos".to_owned(),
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
                                name: "tok".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pos".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "embed".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pos_scale".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::var("tokens")),
                            LaunchArg::scalar_u32(ScalarExpr::constant(d)),
                        ],
                    }],
                },
            },
        )
        .op(
            "linear_f32",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                    OpParam {
                        name: "out_dim".to_owned(),
                        kind: ParamKind::Scalar { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "in_dim".to_owned(),
                        kind: ParamKind::Scalar { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Extern(ExternOp::CublasLtGemm {
                            trans_a: false,
                            trans_b: true,
                            accumulate: false,
                        }),
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [1, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "x".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "w".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "y".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::var("tokens")),
                            LaunchArg::Param {
                                name: "out_dim".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "in_dim".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        // Multi-launch OpImpl: Launch 0 writes all batch (K, V) to `kv_pages`; Launch 1 runs causal attention.
        .op(
            "paged_attn",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "qkv".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "pos".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "seq_idx".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "page_table".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "seq_lens".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "kv_state".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "toy_mod".to_owned(),
                                entry: "toy_kv_write".to_owned(),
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
                                    name: "qkv".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "pos".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "seq_idx".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "page_table".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "kv_state".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::scalar_u32(ScalarExpr::var("tokens")),
                                LaunchArg::scalar_u32(ScalarExpr::constant(d)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(tpp)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(max_pages)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(page_stride_elems)),
                            ],
                        },
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "toy_mod".to_owned(),
                                entry: "toy_paged_attn".to_owned(),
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
                                    name: "qkv".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "pos".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "seq_idx".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "page_table".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "seq_lens".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "kv_state".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::scalar_u32(ScalarExpr::var("tokens")),
                                LaunchArg::scalar_u32(ScalarExpr::constant(d)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(tpp)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(max_pages)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(page_stride_elems)),
                                LaunchArg::const_f32(inv_sqrt_d),
                            ],
                        },
                    ],
                },
            },
        )
        .op(
            "recurrent_mix",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "ug".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "seq_idx".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "slot_ids".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "rec_state".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "toy_mod".to_owned(),
                            entry: "toy_recurrent_mix".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("seqs"),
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
                                name: "ug".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "seq_idx".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "slot_ids".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "rec_state".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::var("tokens")),
                            LaunchArg::scalar_u32(ScalarExpr::var("seqs")),
                            LaunchArg::scalar_u32(ScalarExpr::constant(d)),
                            LaunchArg::scalar_u32(ScalarExpr::constant(slot_stride_elems)),
                            LaunchArg::const_f32(cfg.rec_decay),
                        ],
                    }],
                },
            },
        )
        .op(
            "residual_add",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "a".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "b".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "toy_mod".to_owned(),
                            entry: "toy_residual_add".to_owned(),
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
                            LaunchArg::scalar_u32(ScalarExpr::mul_const(
                                ScalarExpr::var("tokens"),
                                d,
                            )),
                        ],
                    }],
                },
            },
        )
        // Load-time Derive program: scales `lm_head_src` into resident `lm_head_w` (then frees Source).
        .program(
            "derive_head",
            ProgramDecl {
                kind: ProgramKind::Derive,
                calls: vec![CallDecl {
                    op: "derive_scale_copy".to_owned(),
                    args: BTreeMap::from([
                        ("src".to_owned(), buf_arg("lm_head_src")),
                        ("dst".to_owned(), buf_arg("lm_head_w")),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        // Load-time Once program: initializes constant `pos_scale_w` directly on GPU.
        .program(
            "init_once",
            ProgramDecl {
                kind: ProgramKind::Once,
                calls: vec![CallDecl {
                    op: "once_pos_scale".to_owned(),
                    args: BTreeMap::from([("dst".to_owned(), buf_arg("pos_scale_w"))]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        // Main per-step forward program (CUDA Graph capturable!).
        .program(
            TOY_STEP_PROGRAM,
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "tokens".to_owned(),
                        seqs_var: Some("seqs".to_owned()),
                    }),
                },
                calls: vec![
                    // 0. Embed + position scale -> ws_h0
                    CallDecl {
                        op: "embed_pos".to_owned(),
                        args: BTreeMap::from([
                            ("tok".to_owned(), buf_arg(BUF_TOK_IN)),
                            ("pos".to_owned(), buf_arg(BUF_POS_IN)),
                            ("embed".to_owned(), buf_arg("embed_w")),
                            ("pos_scale".to_owned(), buf_arg("pos_scale_w")),
                            ("out".to_owned(), buf_arg("ws_h0")),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 1. Layer 0 QKV linear -> ws_qkv
                    CallDecl {
                        op: "linear_f32".to_owned(),
                        args: BTreeMap::from([
                            ("x".to_owned(), buf_arg("ws_h0")),
                            ("w".to_owned(), buf_arg("l0_qkv_w")),
                            ("y".to_owned(), buf_arg("ws_qkv")),
                            (
                                "out_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(3 * d)),
                            ),
                            (
                                "in_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 2. Layer 0 paged KV update + causal attention -> ws_attn
                    CallDecl {
                        op: "paged_attn".to_owned(),
                        args: BTreeMap::from([
                            ("qkv".to_owned(), buf_arg("ws_qkv")),
                            ("pos".to_owned(), buf_arg(BUF_POS_IN)),
                            ("seq_idx".to_owned(), buf_arg(BUF_SEQ_IDX_IN)),
                            ("page_table".to_owned(), buf_arg(BUF_KV_PT_IN)),
                            ("seq_lens".to_owned(), buf_arg(BUF_SEQ_LENS_IN)),
                            (
                                "kv_state".to_owned(),
                                CallArg::State {
                                    name: KV_STATE_NAME.to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            ("out".to_owned(), buf_arg("ws_attn")),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 3. Layer 0 output projection -> ws_proj
                    CallDecl {
                        op: "linear_f32".to_owned(),
                        args: BTreeMap::from([
                            ("x".to_owned(), buf_arg("ws_attn")),
                            ("w".to_owned(), buf_arg("l0_o_w")),
                            ("y".to_owned(), buf_arg("ws_proj")),
                            (
                                "out_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                            (
                                "in_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 4. Layer 0 residual -> ws_h1
                    CallDecl {
                        op: "residual_add".to_owned(),
                        args: BTreeMap::from([
                            ("a".to_owned(), buf_arg("ws_h0")),
                            ("b".to_owned(), buf_arg("ws_proj")),
                            ("out".to_owned(), buf_arg("ws_h1")),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 5. Layer 1 input projection -> ws_ug
                    CallDecl {
                        op: "linear_f32".to_owned(),
                        args: BTreeMap::from([
                            ("x".to_owned(), buf_arg("ws_h1")),
                            ("w".to_owned(), buf_arg("l1_in_w")),
                            ("y".to_owned(), buf_arg("ws_ug")),
                            (
                                "out_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(2 * d)),
                            ),
                            (
                                "in_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 6. Layer 1 PerSeq recurrent mixing -> ws_rec
                    CallDecl {
                        op: "recurrent_mix".to_owned(),
                        args: BTreeMap::from([
                            ("ug".to_owned(), buf_arg("ws_ug")),
                            ("seq_idx".to_owned(), buf_arg(BUF_SEQ_IDX_IN)),
                            ("slot_ids".to_owned(), buf_arg(BUF_REC_SLOT_IN)),
                            (
                                "rec_state".to_owned(),
                                CallArg::State {
                                    name: REC_STATE_NAME.to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            ("out".to_owned(), buf_arg("ws_rec")),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 7. Layer 1 output projection -> ws_proj
                    CallDecl {
                        op: "linear_f32".to_owned(),
                        args: BTreeMap::from([
                            ("x".to_owned(), buf_arg("ws_rec")),
                            ("w".to_owned(), buf_arg("l1_out_w")),
                            ("y".to_owned(), buf_arg("ws_proj")),
                            (
                                "out_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                            (
                                "in_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 8. Layer 1 residual -> ws_h2
                    CallDecl {
                        op: "residual_add".to_owned(),
                        args: BTreeMap::from([
                            ("a".to_owned(), buf_arg("ws_h1")),
                            ("b".to_owned(), buf_arg("ws_proj")),
                            ("out".to_owned(), buf_arg("ws_h2")),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // 9. LM head projection -> out_logits
                    CallDecl {
                        op: "linear_f32".to_owned(),
                        args: BTreeMap::from([
                            ("x".to_owned(), buf_arg("ws_h2")),
                            ("w".to_owned(), buf_arg("lm_head_w")),
                            ("y".to_owned(), buf_arg(BUF_LOGITS_OUT)),
                            (
                                "out_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(v)),
                            ),
                            (
                                "in_dim".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(d)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                ],
            },
        )
        .build()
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
        modules: BTreeMap::from([(
            "toy_alt_mod".to_owned(),
            ModuleDecl {
                sha256: alt_kernel.sha256.clone(),
                source: alt_kernel.source.clone(),
                kind: alt_kernel.kind,
                target_sm: alt_kernel.target_sm.clone(),
            },
        )]),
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
                    LaunchArg::scalar_u32(ScalarExpr::mul_const(ScalarExpr::var("tokens"), d)),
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

fn buf_arg(name: &str) -> CallArg {
    CallArg::Buffer {
        name: name.to_owned(),
        byte_offset: ScalarExpr::constant(0),
    }
}
