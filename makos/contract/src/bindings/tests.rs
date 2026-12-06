use std::collections::BTreeMap;

use makos_step::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, InputRole, LaunchArg, LaunchDecl,
    LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam, OutputRole, ParamAccess,
    ParamKind, ProgramDecl, ProgramKind, ScalarExpr, StepBuilder,
};

use super::*;

#[test]
fn driver_projects_arbitrary_buffer_and_program_names_by_role() {
    let sha: String = std::iter::repeat_n('c', 64).collect();
    let verified = StepBuilder::new()
        .var("n_tok", 64)
        .buffer(
            "arbitrary_in_a",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::TokenIds),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "arbitrary_seeds",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SamplingSeeds),
                },
                dtype: DType::U64,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 8),
                export: false,
            },
        )
        .buffer(
            "arbitrary_temps",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SamplingTemps),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "arbitrary_out_z",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 128),
                export: false,
            },
        )
        .module(
            "m_exec",
            ModuleDecl {
                sha256: sha,
                source: "blobs/exec.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "step_kernel",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "a".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "seeds".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U64 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "temps".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "z".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m_exec".to_owned(),
                            entry: "run".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("n_tok"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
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
                                name: "seeds".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "temps".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "z".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "custom_entry_prog",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "step_kernel".to_owned(),
                    args: BTreeMap::from([
                        (
                            "a".to_owned(),
                            CallArg::Buffer {
                                name: "arbitrary_in_a".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "seeds".to_owned(),
                            CallArg::Buffer {
                                name: "arbitrary_seeds".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "temps".to_owned(),
                            CallArg::Buffer {
                                name: "arbitrary_temps".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "z".to_owned(),
                            CallArg::Buffer {
                                name: "arbitrary_out_z".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .verify()
        .unwrap();

    let projected =
        GraphRoleBindings::from_verified(&verified, 4096, Some("json-tools".to_owned())).unwrap();
    assert_eq!(
        projected
            .inputs
            .get(&InputRole::TokenIds)
            .map(String::as_str),
        Some("arbitrary_in_a")
    );
    assert_eq!(
        projected
            .outputs
            .get(&OutputRole::Logits)
            .map(String::as_str),
        Some("arbitrary_out_z")
    );
    assert_eq!(projected.step_programs.len(), 1);
    assert_eq!(projected.step_programs[0].name, "custom_entry_prog");
    assert!(projected.capabilities.supports_sampling);
    assert!(!projected.capabilities.supports_logprobs);
    assert!(!projected.capabilities.supports_logit_mask);
    assert_eq!(projected.capabilities.max_context_tokens, 4096);
}

#[test]
fn projection_collects_all_errors_in_single_pass_including_states_sampling_and_batch_role() {
    let sha: String = std::iter::repeat_n('d', 64).collect();
    let verified = StepBuilder::new()
        .var("n_tok", 32)
        .buffer(
            "only_temps",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SamplingTemps),
                },
                dtype: DType::U32, // invalid dtype for SamplingTemps (expects F32/F16/BF16)
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "raw_out",
            BufferDecl {
                kind: BufferKind::Output { role: None },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .state(
            "kv_pages",
            makos_step::StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 64,
                    tokens_per_page: 16,
                },
                export: false,
                shard: None,
            },
        )
        .module(
            "m",
            ModuleDecl {
                sha256: sha,
                source: "blobs/m.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "op1",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "t".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "o".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m".to_owned(),
                            entry: "k".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("n_tok"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "t".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "o".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "p_no_role",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: None,
                },
                calls: vec![CallDecl {
                    op: "op1".to_owned(),
                    args: BTreeMap::from([
                        (
                            "t".to_owned(),
                            CallArg::Buffer {
                                name: "only_temps".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "st".to_owned(),
                            CallArg::State {
                                name: "kv_pages".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "o".to_owned(),
                            CallArg::Buffer {
                                name: "raw_out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .verify()
        .unwrap();

    let errs = GraphRoleBindings::from_verified(&verified, 0, None).unwrap_err();
    let text = errs.to_string();
    for expected in [
        "max_context_tokens must be >= 1",
        "InputRole::TokenIds",
        "OutputRole::Logits or OutputRole::SampledTokens",
        "paged state `kv_pages` has no InputRole::PageTable binding",
        "Step program `p_no_role` must declare batch_role",
        "incomplete sampling roles",
        "has invalid dtype U32 (expected F32, F16, or BF16)",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
    }
}

#[test]
fn projection_rejects_second_step_program_missing_required_roles() {
    let sha: String = std::iter::repeat_n('e', 64).collect();
    let verified = StepBuilder::new()
        .var("n_tok", 32)
        .buffer(
            "in_a",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::TokenIds),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "aux_in",
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "out_logits",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 64),
                export: false,
            },
        )
        .buffer(
            "aux_out",
            BufferDecl {
                kind: BufferKind::Output { role: None },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 64),
                export: false,
            },
        )
        .module(
            "m",
            ModuleDecl {
                sha256: sha,
                source: "blobs/m.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "op_step",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m".to_owned(),
                            entry: "k".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("n_tok"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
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
                                name: "y".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "prog_primary",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "op_step".to_owned(),
                    args: BTreeMap::from([
                        (
                            "x".to_owned(),
                            CallArg::Buffer {
                                name: "in_a".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "y".to_owned(),
                            CallArg::Buffer {
                                name: "out_logits".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .program(
            "prog_incomplete",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "op_step".to_owned(),
                    args: BTreeMap::from([
                        (
                            "x".to_owned(),
                            CallArg::Buffer {
                                name: "aux_in".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "y".to_owned(),
                            CallArg::Buffer {
                                name: "aux_out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .verify()
        .unwrap();

    let err = GraphRoleBindings::from_verified(&verified, 2048, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Step program `prog_incomplete` does not read projected role TokenIds"));
}

#[test]
fn projection_supports_heterogeneous_multi_step_programs() {
    let sha: String = std::iter::repeat_n('f', 64).collect();
    let verified = StepBuilder::new()
        .var("n_tok", 64)
        .buffer(
            "ids_buf",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::TokenIds),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "pt_buf",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::PageTable {
                        state: "kv_pool".to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "seeds_buf",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SamplingSeeds),
                },
                dtype: DType::U64,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 8),
                export: false,
            },
        )
        .buffer(
            "temps_buf",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SamplingTemps),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "mask_buf",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::LogitMask),
                },
                dtype: DType::U8,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 16),
                export: false,
            },
        )
        .buffer(
            "sampled_buf",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::SampledTokens),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "lp_buf",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logprobs),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .state(
            "kv_pool",
            makos_step::StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 64,
                    tokens_per_page: 16,
                },
                export: false,
                shard: None,
            },
        )
        .module(
            "m",
            ModuleDecl {
                sha256: sha,
                source: "blobs/m.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "ingest_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "ids".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "pt".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m".to_owned(),
                            entry: "ingest".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("n_tok"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "ids".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pt".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .op(
            "sample_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "ids".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "pt".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "seeds".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U64 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "temps".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "mask".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U8 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out_tok".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::Out,
                    },
                    OpParam {
                        name: "out_lp".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m".to_owned(),
                            entry: "sample".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("n_tok"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "ids".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pt".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "seeds".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "temps".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "mask".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out_tok".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out_lp".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        // Program 1: state-only chunk ingestion (no sampling/mask/logprobs/output buffer).
        .program(
            "prog_chunk_ingest",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "ingest_op".to_owned(),
                    args: BTreeMap::from([
                        (
                            "ids".to_owned(),
                            CallArg::Buffer {
                                name: "ids_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "pt".to_owned(),
                            CallArg::Buffer {
                                name: "pt_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "st".to_owned(),
                            CallArg::State {
                                name: "kv_pool".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        // Program 2: graph-captured sampling step with full optional capability roles.
        .program(
            "prog_sample_step",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "sample_op".to_owned(),
                    args: BTreeMap::from([
                        (
                            "ids".to_owned(),
                            CallArg::Buffer {
                                name: "ids_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "pt".to_owned(),
                            CallArg::Buffer {
                                name: "pt_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "st".to_owned(),
                            CallArg::State {
                                name: "kv_pool".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "seeds".to_owned(),
                            CallArg::Buffer {
                                name: "seeds_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "temps".to_owned(),
                            CallArg::Buffer {
                                name: "temps_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "mask".to_owned(),
                            CallArg::Buffer {
                                name: "mask_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "out_tok".to_owned(),
                            CallArg::Buffer {
                                name: "sampled_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "out_lp".to_owned(),
                            CallArg::Buffer {
                                name: "lp_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .verify()
        .unwrap();

    let projected = GraphRoleBindings::from_verified(&verified, 4096, None).unwrap();
    assert_eq!(projected.step_programs.len(), 2);
    assert!(projected.capabilities.supports_sampling);
    assert!(projected.capabilities.supports_logprobs);
    assert!(projected.capabilities.supports_logit_mask);

    let ingest = projected
        .step_programs
        .iter()
        .find(|p| p.name == "prog_chunk_ingest")
        .unwrap();
    assert!(!ingest.supports_sampling);
    assert!(!ingest.supports_logit_mask);
    assert!(ingest.writes_outputs.is_empty());

    let sample = projected
        .step_programs
        .iter()
        .find(|p| p.name == "prog_sample_step")
        .unwrap();
    assert!(sample.supports_sampling);
    assert!(sample.supports_logprobs);
    assert!(sample.supports_logit_mask);
    assert!(sample.writes_outputs.contains(&OutputRole::SampledTokens));
}
