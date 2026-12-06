use super::*;
use crate::builder::StepBuilder;
use crate::ir::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, ErrorCategory, ExternOp,
    InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl,
    OpParam, OutputRole, PackField, PackStruct, ParamAccess, ParamKind, ProgramDecl, ProgramKind,
    ScalarExpr, ScratchDecl, ShardAxis, StateDecl, StateKind, StateShardDecl, SwizzleMode,
    TensorMapBase, TensorMapDecl, VarDecl, WeightBind, WeightShard, WhenRange,
};

fn sample_sha(fill: char) -> String {
    std::iter::repeat_n(fill, 64).collect()
}

fn valid_multi_lane_graph() -> StepGraph {
    StepBuilder::new()
        .var("tokens", 128)
        .var("seqs", 16)
        .topology_group("tp", 2)
        .buffer(
            "in_ids",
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
            "raw_weight",
            BufferDecl {
                kind: BufferKind::Source {
                    bind: WeightBind::Tensor {
                        source_name: "layer0.proj.weight".to_owned(),
                        shard: Some(WeightShard {
                            group: "tp".to_owned(),
                            axis: ShardAxis::Col,
                        }),
                    },
                },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(4096),
                export: false,
            },
        )
        .buffer(
            "weight_proj",
            BufferDecl {
                // Derived at load time from `raw_weight` by `load_derive` (no checkpoint bind).
                kind: BufferKind::Weight { bind: None },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(4096),
                export: false,
            },
        )
        .buffer(
            "weight_by_group",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::ByGroup {
                        group: "tp".to_owned(),
                        per_rank: vec![
                            WeightBind::Tensor {
                                source_name: "rank0.w".to_owned(),
                                shard: None,
                            },
                            WeightBind::Tensor {
                                source_name: "rank1.w".to_owned(),
                                shard: None,
                            },
                        ],
                    }),
                },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(4096),
                export: false,
            },
        )
        .buffer(
            "ws_a",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        )
        .buffer(
            "ws_b",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        )
        .buffer(
            "peer_addrs",
            BufferDecl {
                kind: BufferKind::Peer {
                    group: "tp".to_owned(),
                },
                dtype: DType::U64,
                size_bytes: ScalarExpr::constant(16),
                export: false,
            },
        )
        .buffer(
            "out_logits",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        )
        .state(
            "paged_cache",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 256,
                    tokens_per_page: 16,
                },
                export: true,
                shard: Some(StateShardDecl::ByPosition {
                    group: "tp".to_owned(),
                }),
            },
        )
        .module(
            "mod_pack",
            ModuleDecl {
                sha256: sample_sha('a'),
                source: "blobs/pack.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .module(
            "mod_core",
            ModuleDecl {
                sha256: sample_sha('b'),
                source: "blobs/core.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "repack_weight",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "src".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "dst".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "mod_pack".to_owned(),
                            entry: "repack_bf16".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(16),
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
                        ],
                    }],
                },
            },
        )
        .op(
            "embed_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "ids".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "mod_core".to_owned(),
                                entry: "embed_small".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("tokens"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [128, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: true,
                            when: Some(WhenRange {
                                var: "tokens".to_owned(),
                                min: 1,
                                max: 32,
                            }),
                            args: vec![
                                LaunchArg::Pack(PackStruct {
                                    total_bytes: 24,
                                    fields: vec![
                                        PackField {
                                            byte_offset: 0,
                                            width_bytes: 8,
                                            value: Box::new(LaunchArg::Param {
                                                name: "ids".to_owned(),
                                                byte_offset: ScalarExpr::constant(0),
                                            }),
                                        },
                                        PackField {
                                            byte_offset: 8,
                                            width_bytes: 8,
                                            value: Box::new(LaunchArg::Param {
                                                name: "w".to_owned(),
                                                byte_offset: ScalarExpr::constant(0),
                                            }),
                                        },
                                        PackField {
                                            byte_offset: 16,
                                            width_bytes: 8,
                                            value: Box::new(LaunchArg::Param {
                                                name: "out".to_owned(),
                                                byte_offset: ScalarExpr::constant(0),
                                            }),
                                        },
                                    ],
                                }),
                                LaunchArg::TensorMap(TensorMapDecl {
                                    base: TensorMapBase::Param("w".to_owned()),
                                    dtype: DType::BF16,
                                    dims: vec![32, 64],
                                    box_dims: vec![16, 16],
                                    strides: vec![64],
                                    swizzle: SwizzleMode::B64,
                                }),
                            ],
                        },
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "mod_core".to_owned(),
                                entry: "embed_large".to_owned(),
                            },
                            grid: [
                                ScalarExpr::ceil_div(ScalarExpr::var("tokens"), 4),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [256, 1, 1],
                            shared_mem: ScalarExpr::constant(2048),
                            cluster: Some([2, 1, 1]),
                            pdl: true,
                            when: Some(WhenRange {
                                var: "tokens".to_owned(),
                                min: 33,
                                max: 128,
                            }),
                            args: vec![
                                LaunchArg::Param {
                                    name: "ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "w".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        },
                    ],
                },
            },
        )
        .op(
            "proj_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![
                        LaunchDecl {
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
                                LaunchArg::scalar_u32(ScalarExpr::constant(32)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(32)),
                            ],
                        },
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "mod_core".to_owned(),
                                entry: "state_touch".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("tokens"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [32, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "st".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        },
                    ],
                },
            },
        )
        .op(
            "reduce_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "peers".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U64 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Extern(ExternOp::NcclAllReduce {
                            group: "tp".to_owned(),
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
                                name: "peers".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "load_derive",
            ProgramDecl {
                kind: ProgramKind::Derive,
                calls: vec![CallDecl {
                    op: "repack_weight".to_owned(),
                    args: BTreeMap::from([
                        (
                            "src".to_owned(),
                            CallArg::Buffer {
                                name: "raw_weight".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "dst".to_owned(),
                            CallArg::Buffer {
                                name: "weight_proj".to_owned(),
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
            "forward",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "tokens".to_owned(),
                        seqs_var: Some("seqs".to_owned()),
                    }),
                },
                calls: vec![
                    CallDecl {
                        op: "embed_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "ids".to_owned(),
                                CallArg::Buffer {
                                    name: "in_ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "w".to_owned(),
                                CallArg::Buffer {
                                    name: "weight_proj".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    // Runs on lane 1 with explicit `after: [0]` ordering against lane 0.
                    CallDecl {
                        op: "proj_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "w".to_owned(),
                                CallArg::Buffer {
                                    name: "weight_proj".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "paged_cache".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_b".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 1,
                        after: vec![0],
                    },
                    // Returns to lane 0 for collective + peer access with `after: [1]`.
                    CallDecl {
                        op: "reduce_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "ws_b".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "peers".to_owned(),
                                CallArg::Buffer {
                                    name: "peer_addrs".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out".to_owned(),
                                CallArg::Buffer {
                                    name: "out_logits".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![1],
                    },
                ],
            },
        )
        .build()
}

#[test]
fn valid_graph_verifies_roundtrips_json_and_has_stable_digest() {
    let graph = valid_multi_lane_graph();
    let json = serde_json::to_string(&graph).unwrap();
    let reparsed: StepGraph = serde_json::from_str(&json).unwrap();
    let verified_orig = verify(graph).unwrap();
    let verified_reparsed = verify(reparsed).unwrap();
    assert_eq!(verified_orig.digest(), verified_reparsed.digest());
}

#[test]
fn single_pass_verifier_collects_all_concurrent_static_errors() {
    let mut g = valid_multi_lane_graph();

    // 1. Var with max == 0 (also left unused -> triggers var max error + unused var)
    g.vars.insert("bad_zero_var".to_owned(), VarDecl { max: 0 });
    // 2. Invalid module sha256 & target_sm
    g.modules.insert(
        "bad_mod".to_owned(),
        ModuleDecl {
            sha256: "not-a-sha256".to_owned(),
            source: "blobs/bad.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "gfx942".to_owned(),
        },
    );
    // 3. WeightBind referencing undeclared topology group
    g.buffers.insert(
        "bad_weight".to_owned(),
        BufferDecl {
            kind: BufferKind::Weight {
                bind: Some(WeightBind::ByGroup {
                    group: "missing_group".to_owned(),
                    per_rank: vec![],
                }),
            },
            dtype: DType::F32,
            size_bytes: ScalarExpr::constant(64),
            export: false,
        },
    );
    // 4. Unused Workspace buffer
    g.buffers.insert(
        "unused_ws".to_owned(),
        BufferDecl {
            kind: BufferKind::Workspace,
            dtype: DType::BF16,
            size_bytes: ScalarExpr::constant(64),
            export: false,
        },
    );
    // 5. Op with when coverage gap, overlapping PackStruct, invalid TMA stride/footprint, and private scratch
    g.ops.insert(
        "faulty_op".to_owned(),
        OpDecl {
            params: vec![
                OpParam {
                    name: "x".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::BF16 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "y".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::BF16 },
                    access: ParamAccess::Out,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::from([(
                    "tmp".to_owned(),
                    ScratchDecl {
                        dtype: DType::BF16,
                        size_bytes: ScalarExpr::constant(64),
                    },
                )]),
                launches: vec![
                    LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "bad_mod".to_owned(),
                            entry: "k1".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("tokens"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: Some(WhenRange {
                            var: "tokens".to_owned(),
                            min: 1,
                            max: 16,
                        }),
                        args: vec![
                            LaunchArg::Pack(PackStruct {
                                total_bytes: 16,
                                fields: vec![
                                    PackField {
                                        byte_offset: 0,
                                        width_bytes: 8,
                                        value: Box::new(LaunchArg::Param {
                                            name: "x".to_owned(),
                                            byte_offset: ScalarExpr::constant(0),
                                        }),
                                    },
                                    PackField {
                                        byte_offset: 4, // overlaps 0..8!
                                        width_bytes: 8,
                                        value: Box::new(LaunchArg::Param {
                                            name: "y".to_owned(),
                                            byte_offset: ScalarExpr::constant(0),
                                        }),
                                    },
                                ],
                            }),
                            LaunchArg::TensorMap(TensorMapDecl {
                                base: TensorMapBase::Scratch("tmp".to_owned()),
                                dtype: DType::BF16,
                                dims: vec![16, 16],
                                box_dims: vec![32, 8], // box_dim 32 > dim 16!
                                strides: vec![34],     // not 16-byte aligned + footprint > 64!
                                swizzle: SwizzleMode::None,
                            }),
                        ],
                    },
                    LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "bad_mod".to_owned(),
                            entry: "k2".to_owned(),
                        },
                        grid: [
                            ScalarExpr::var("tokens"),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        // Gap 17..=32 uncovered!
                        when: Some(WhenRange {
                            var: "tokens".to_owned(),
                            min: 33,
                            max: 128,
                        }),
                        args: vec![],
                    },
                ],
            },
        },
    );

    let fwd = g.programs.get_mut("forward").unwrap();
    // 6. Remove `after: [0]` on call 1 -> multi-lane race on ws_a between call 0 (lane 0) & call 1 (lane 1)!
    fwd.calls[1].after.clear();
    // 7. Move collective + peer call 2 onto lane 2 -> violates lane 0 discipline!
    fwd.calls[2].lane = 2;
    // 8. Add call reading Source buffer in Step, writing Weight buffer in Step, dtype mismatch, offset OOB, and RBW!
    fwd.calls.push(CallDecl {
        op: "faulty_op".to_owned(),
        args: BTreeMap::from([
            (
                "x".to_owned(),
                CallArg::Buffer {
                    name: "raw_weight".to_owned(),           // Source in Step!
                    byte_offset: ScalarExpr::constant(9999), // OOB!
                },
            ),
            (
                "y".to_owned(),
                CallArg::Buffer {
                    name: "bad_weight".to_owned(), // Weight write in Step + F32 != BF16!
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
        ]),
        lane: 3,
        after: vec![],
    });
    // 9. Second concurrent call to `faulty_op` on lane 4 -> op-private scratch race + RBW on ws_uninit!
    g.buffers.insert(
        "ws_uninit".to_owned(),
        BufferDecl {
            kind: BufferKind::Workspace,
            dtype: DType::BF16,
            size_bytes: ScalarExpr::constant(128),
            export: false,
        },
    );
    fwd.calls.push(CallDecl {
        op: "faulty_op".to_owned(),
        args: BTreeMap::from([
            (
                "x".to_owned(),
                CallArg::Buffer {
                    name: "ws_uninit".to_owned(), // Read-before-write!
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "y".to_owned(),
                CallArg::Buffer {
                    name: "ws_uninit".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
        ]),
        lane: 4,
        after: vec![],
    });

    let err = verify(g).expect_err("graph with multiple errors must fail verification");
    assert!(
        err.diagnostics
            .iter()
            .all(|d| d.category == ErrorCategory::Verify),
        "all static diagnostics must be ErrorCategory::Verify"
    );
    let full = err.to_string();

    // Confirm every single class of error was gathered in the SAME single pass!
    let expected_fragments = [
        "var upper bound must be at least 1",
        "64-character lowercase hexadecimal digest",
        "module target_sm must begin with `sm_`",
        "ByGroup weight binding references undeclared topology group",
        "declared Workspace buffer is never used",
        "packed parameter struct fields overlap",
        "TMA box dimension is zero, exceeds 256, or exceeds global dimension",
        "TMA global stride must be a positive multiple of 16 bytes",
        "TMA tensor map footprint exceeds scratch buffer capacity",
        "op when-dispatch intervals leave an uncovered shape gap",
        "multi-lane data race detected without happens-before ordering",
        "all cross-GPU collective ops must execute on lane 0",
        "all Peer buffer accesses must execute on lane 0",
        "load-time Source buffers may only be read in Derive programs",
        "call buffer byte_offset reaches or exceeds buffer size bound",
        "Weight buffers are read-only during Step execution",
        "dtype does not match parameter",
        "read-before-write on uninitialized Workspace or Output buffer",
        "multi-lane op-private scratch race detected",
    ];
    for frag in expected_fragments {
        assert!(
            full.contains(frag),
            "missing expected single-pass diagnostic `{frag}` in:\n{full}"
        );
    }
}

#[test]
fn transitive_after_edges_across_three_lanes_eliminate_data_race() {
    let mut g = valid_multi_lane_graph();
    // Add a third lane (lane 2) reading `ws_a` (written on lane 0 at call 0) with `after: [1]`,
    // where call 1 on lane 1 already has `after: [0]`. Transitivity proves 0 -> 1 -> 3!
    g.buffers.insert(
        "ws_c".to_owned(),
        BufferDecl {
            kind: BufferKind::Workspace,
            dtype: DType::BF16,
            size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
            export: false,
        },
    );
    let fwd = g.programs.get_mut("forward").unwrap();
    fwd.calls.push(CallDecl {
        op: "proj_op".to_owned(),
        args: BTreeMap::from([
            (
                "x".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "w".to_owned(),
                CallArg::Buffer {
                    name: "weight_proj".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "st".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "y".to_owned(),
                CallArg::Buffer {
                    name: "ws_c".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
        ]),
        lane: 2,
        after: vec![1],
    });
    assert!(verify(g).is_ok());
}

#[test]
fn verifier_catches_launch_offset_tma_overflow_collective_when_peer_and_phase_errors() {
    let mut g = valid_multi_lane_graph();

    // 1. Target SM validation: reject sm_120aaa and sm_0, accept sm_120f.
    assert!(is_valid_target_sm("sm_120f"));
    assert!(!is_valid_target_sm("sm_120aaa"));
    assert!(!is_valid_target_sm("sm_0"));

    // 2. Collective launch with host-side `when` predicate violates EP Free-Running.
    g.ops.get_mut("reduce_op").unwrap().implementation.launches[0].when = Some(WhenRange {
        var: "tokens".to_owned(),
        min: 1,
        max: 128,
    });

    // 3. Peer buffer with wrong dtype and wrong size.
    g.buffers.get_mut("peer_addrs").unwrap().dtype = DType::U32;
    g.buffers.get_mut("peer_addrs").unwrap().size_bytes = ScalarExpr::constant(8);

    // 4. PageTable role pointing to a PerSeq state and SlotIds pointing to a Paged state.
    g.states.insert(
        "rec_state".to_owned(),
        StateDecl {
            kind: StateKind::PerSeq { bytes_per_seq: 128 },
            export: false,
            shard: None,
        },
    );
    g.buffers.insert(
        "bad_pt".to_owned(),
        BufferDecl {
            kind: BufferKind::Input {
                fill: Some(InputRole::PageTable {
                    state: "rec_state".to_owned(),
                }),
            },
            dtype: DType::U32,
            size_bytes: ScalarExpr::constant(64),
            export: false,
        },
    );
    g.buffers.insert(
        "bad_slots".to_owned(),
        BufferDecl {
            kind: BufferKind::Input {
                fill: Some(InputRole::SlotIds {
                    state: "paged_cache".to_owned(),
                }),
            },
            dtype: DType::U32,
            size_bytes: ScalarExpr::constant(64),
            export: false,
        },
    );

    // 5. Combined call_offset + launch_offset >= buf_cap and grid dim 0.
    g.ops.get_mut("proj_op").unwrap().implementation.launches[0].args[0] = LaunchArg::Param {
        name: "x".to_owned(),
        byte_offset: ScalarExpr::constant(100_000),
    };
    g.ops.get_mut("proj_op").unwrap().implementation.launches[0].grid[0] = ScalarExpr::constant(0);

    // 6. TMA u64 footprint overflow + non-16B aligned innermost row + non-Buffer TMA base.
    g.ops.get_mut("embed_op").unwrap().implementation.launches[0]
        .args
        .push(LaunchArg::TensorMap(TensorMapDecl {
            base: TensorMapBase::Param("w".to_owned()),
            dtype: DType::BF16,
            dims: vec![16, u64::MAX],
            box_dims: vec![8, 8],
            strides: vec![u64::MAX - 15],
            swizzle: SwizzleMode::None,
        }));
    g.ops.get_mut("embed_op").unwrap().implementation.launches[0]
        .args
        .push(LaunchArg::TensorMap(TensorMapDecl {
            base: TensorMapBase::Param("w".to_owned()),
            dtype: DType::BF16,
            dims: vec![5, 4], // 10 bytes: not 16-byte aligned
            box_dims: vec![4, 4],
            strides: vec![16],
            swizzle: SwizzleMode::None,
        }));

    // 7. Mixed `when` (one guarded, one unguarded) on an op.
    g.ops.get_mut("embed_op").unwrap().implementation.launches[1].when = None;

    // 8. Derive program referencing step Input buffer and runtime var + unused state `rec_state`.
    g.programs
        .get_mut("load_derive")
        .unwrap()
        .calls
        .push(CallDecl {
            op: "embed_op".to_owned(),
            args: BTreeMap::from([
                (
                    "ids".to_owned(),
                    CallArg::Buffer {
                        name: "in_ids".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "w".to_owned(),
                    CallArg::Buffer {
                        name: "weight_proj".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "out".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 0,
            after: vec![],
        });

    // 9. Intra-call write aliasing: same buffer bound to In and Out at offset 0.
    g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
        op: "proj_op".to_owned(),
        args: BTreeMap::from([
            (
                "x".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "st".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "y".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
        ]),
        lane: 0,
        after: vec![2],
    });

    let err = verify(g).unwrap_err().to_string();
    for expected in [
        "cross-GPU collective launches must execute unconditionally",
        "peer base-address table buffer must have dtype U64",
        "peer base-address table buffer size must equal 8 * group_size",
        "PageTable input role must reference a Paged state",
        "SlotIds input role must reference a PerSeq state",
        "combined call and launch byte_offset reaches or exceeds buffer size bound",
        "CUDA launch grid dimension upper bound must be positive",
        "TMA tensor map byte footprint overflows u64",
        "TMA innermost row byte width must be 16-byte aligned",
        "op cannot mix unconditional launches with when-guarded launches",
        "step Input buffers are not available in load-time Derive/Once programs",
        "load-time Derive and Once programs cannot depend on runtime step vars",
        "declared state is never used",
        "call aliases the same resource across multiple parameters with write access",
    ] {
        assert!(
            err.contains(expected),
            "missing expected diagnostic `{expected}` in:\n{err}"
        );
    }
}

#[test]
fn verifier_rejects_dynamic_tma_offset_block_z_zero_grid_dynamic_alias_and_load_phase_leaks() {
    let mut g = valid_multi_lane_graph();

    // 1. Dynamic byte_offset on a TMA base parameter (even when var.max is 16-byte aligned).
    g.programs.get_mut("forward").unwrap().calls[0].args.insert(
        "w".to_owned(),
        CallArg::Buffer {
            name: "weight_proj".to_owned(),
            byte_offset: ScalarExpr::var("tokens"),
        },
    );

    // 2. CUDA blockDim.z > 64 hardware limit and grid Clamp that evaluates to 0 at var=1.
    g.ops.get_mut("proj_op").unwrap().implementation.launches[0].block = [1, 1, 128];
    g.ops.get_mut("proj_op").unwrap().implementation.launches[0].grid[0] =
        ScalarExpr::clamp(ScalarExpr::var("tokens"), 10, 5);

    // 3. Dynamic Weight size_bytes + unwritten Output + unused Input.
    g.buffers.insert(
        "dyn_weight".to_owned(),
        BufferDecl {
            kind: BufferKind::Weight {
                bind: Some(WeightBind::Tensor {
                    source_name: "w.dyn".to_owned(),
                    shard: None,
                }),
            },
            dtype: DType::BF16,
            size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
            export: false,
        },
    );
    g.buffers.insert(
        "unwritten_out".to_owned(),
        BufferDecl {
            kind: BufferKind::Output {
                role: Some(OutputRole::Logprobs),
            },
            dtype: DType::F32,
            size_bytes: ScalarExpr::constant(64),
            export: false,
        },
    );
    g.buffers.insert(
        "unused_in".to_owned(),
        BufferDecl {
            kind: BufferKind::Input { fill: None },
            dtype: DType::U32,
            size_bytes: ScalarExpr::constant(64),
            export: false,
        },
    );

    // 4. Intra-call write aliasing with dynamic offset (`Var("tokens")` vs `Const(8)`).
    g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
        op: "proj_op".to_owned(),
        args: BTreeMap::from([
            (
                "x".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::var("tokens"),
                },
            ),
            (
                "st".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "y".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::constant(8),
                },
            ),
        ]),
        lane: 0,
        after: vec![2],
    });

    // 5. Load-time Once program accessing Step Output buffer and dynamic-sized buffer.
    g.programs.insert(
        "load_once".to_owned(),
        ProgramDecl {
            kind: ProgramKind::Once,
            calls: vec![CallDecl {
                op: "repack_weight".to_owned(),
                args: BTreeMap::from([
                    (
                        "src".to_owned(),
                        CallArg::Buffer {
                            name: "weight_proj".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "dst".to_owned(),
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
    );

    let err = verify(g).unwrap_err().to_string();
    for expected in [
        "TMA tensor map base buffer byte_offset must be constant",
        "invalid CUDA thread block dimensions",
        "CUDA launch grid dimension can evaluate to 0 at runtime",
        "Weight and Source buffer size_bytes must be constant",
        "declared Output buffer is never written by any Step program",
        "declared Input buffer is never used",
        "call aliases the same resource across multiple parameters with write access",
        "step Output buffers are not available in load-time Derive/Once programs",
        "cannot bind buffers whose size_bytes depends on runtime step vars",
    ] {
        assert!(
            err.contains(expected),
            "missing expected diagnostic `{expected}` in:\n{err}"
        );
    }

    // Distinct constant offsets on the same buffer remain allowed for non-aliasing sub-slices.
    let mut g_ok = valid_multi_lane_graph();
    g_ok.buffers.get_mut("ws_a").unwrap().size_bytes =
        ScalarExpr::add_const(ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64), 64);
    g_ok.programs
        .get_mut("forward")
        .unwrap()
        .calls
        .push(CallDecl {
            op: "proj_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "w".to_owned(),
                    CallArg::Buffer {
                        name: "weight_proj".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "st".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(64),
                    },
                ),
            ]),
            lane: 0,
            after: vec![2],
        });
    assert!(verify(g_ok).is_ok());
}

#[test]
fn verifier_catches_sm_incompat_tma_swizzle_pack_align_grid_limit_carry_and_multi_step_gaps() {
    assert!(target_sms_compatible(["sm_120", "sm_120a"]));
    assert!(target_sms_compatible(["sm_120", "sm_120f"]));
    assert!(target_sms_compatible(["sm_80", "sm_86"]));
    assert!(!target_sms_compatible(["sm_100a", "sm_120"]));
    assert!(!target_sms_compatible(["sm_80a", "sm_86"]));
    assert!(verify(StepGraph::default()).is_err());

    let mut g = valid_multi_lane_graph();

    // 1. Cross-architecture module mix (`sm_100a` alongside `sm_120`).
    g.modules.get_mut("mod_pack").unwrap().target_sm = "sm_100a".to_owned();

    // 2. TMA SwizzleMode::B32 with 64-byte inner box width + misaligned 64B packed TensorMap.
    g.ops.get_mut("embed_op").unwrap().implementation.launches[0]
        .args
        .push(LaunchArg::Pack(PackStruct {
            total_bytes: 160,
            fields: vec![
                PackField {
                    byte_offset: 0,
                    width_bytes: 8,
                    value: Box::new(LaunchArg::Param {
                        name: "ids".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    }),
                },
                PackField {
                    byte_offset: 8,   // not 64-byte aligned!
                    width_bytes: 136, // must be exact 128 bytes!
                    value: Box::new(LaunchArg::TensorMap(TensorMapDecl {
                        base: TensorMapBase::Param("w".to_owned()),
                        dtype: DType::BF16,
                        dims: vec![32, 64],
                        box_dims: vec![32, 8], // 64 bytes > B32 max 32 bytes!
                        strides: vec![64],
                        swizzle: SwizzleMode::B32,
                    })),
                },
            ],
        }));

    // 3. Hardware gridDim.y > 65535 and Buffer smaller than 1 element of U64.
    g.ops.get_mut("proj_op").unwrap().implementation.launches[0].grid[1] =
        ScalarExpr::constant(70_000);
    g.buffers.insert(
        "tiny_u64".to_owned(),
        BufferDecl {
            kind: BufferKind::Carry,
            dtype: DType::U64,
            size_bytes: ScalarExpr::constant(4),
            export: false,
        },
    );
    // Read `tiny_u64` Carry buffer without ever writing it, plus Peer/Nccl in Derive.
    g.ops.insert(
        "read_carry".to_owned(),
        OpDecl {
            params: vec![OpParam {
                name: "c".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::U64 },
                access: ParamAccess::In,
            }],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "mod_core".to_owned(),
                        entry: "read_c".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![LaunchArg::Param {
                        name: "c".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    }],
                }],
            },
        },
    );
    // Second Step program that writes zero Output buffers.
    g.programs.insert(
        "second_step".to_owned(),
        ProgramDecl {
            kind: ProgramKind::Step {
                graph_capture: false,
                batch_role: Some(BatchRole {
                    tokens_var: "tokens".to_owned(),
                    seqs_var: None,
                }),
            },
            calls: vec![CallDecl {
                op: "read_carry".to_owned(),
                args: BTreeMap::from([(
                    "c".to_owned(),
                    CallArg::Buffer {
                        name: "tiny_u64".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                )]),
                lane: 0,
                after: vec![],
            }],
        },
    );
    // Collective + Peer in load-time Derive program.
    g.programs
        .get_mut("load_derive")
        .unwrap()
        .calls
        .push(CallDecl {
            op: "reduce_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "weight_proj".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "peers".to_owned(),
                    CallArg::Buffer {
                        name: "peer_addrs".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "out".to_owned(),
                    CallArg::Buffer {
                        name: "weight_proj".to_owned(),
                        byte_offset: ScalarExpr::constant(64),
                    },
                ),
            ]),
            lane: 0,
            after: vec![],
        });
    // Intra-call write aliasing via launch-level offset shift: call passes x@0 and y@64,
    // launch shifts x by +64 -> collides with y@64!
    g.ops.get_mut("proj_op").unwrap().implementation.launches[0].args[0] = LaunchArg::Param {
        name: "x".to_owned(),
        byte_offset: ScalarExpr::constant(64),
    };
    g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
        op: "proj_op".to_owned(),
        args: BTreeMap::from([
            (
                "x".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "st".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "y".to_owned(),
                CallArg::Buffer {
                    name: "ws_a".to_owned(),
                    byte_offset: ScalarExpr::constant(64),
                },
            ),
        ]),
        lane: 0,
        after: vec![2],
    });

    let err = verify(g).unwrap_err().to_string();
    for expected in [
        "declared modules target incompatible NVIDIA SM architectures",
        "packed TensorMap field width must be exactly 128 bytes",
        "packed TensorMap field byte_offset must be 64-byte aligned",
        "TMA innermost box byte width is incompatible with declared swizzle mode",
        "CUDA launch grid dimension exceeds hardware limit",
        "buffer maximum byte size is smaller than one element of its dtype",
        "declared Carry buffer is read but never written or initialized",
        "Step program writes no Output, InOut, Carry, or State",
        "cross-GPU collective ops are not available in load-time Derive/Once programs",
        "Peer base-address table buffers are not available in load-time Derive/Once programs",
        "call aliases the same resource across multiple parameters with write access",
    ] {
        assert!(
            err.contains(expected),
            "missing expected diagnostic `{expected}` in:\n{err}"
        );
    }
}

#[test]
fn verifier_catches_uninitialized_derived_weight_unused_op_params_scalar_bounds_sm86_tma_and_u64_max_when()
 {
    // 1. Seamless `when` coverage all the way to `u64::MAX` must NOT falsely report a tail gap.
    let mut g_max = StepBuilder::new()
        .var("big_var", u64::MAX)
        .buffer(
            "in_x",
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        )
        .buffer(
            "out_y",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        )
        .module(
            "m_big",
            ModuleDecl {
                sha256: sample_sha('c'),
                source: "blobs/big.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "big_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m_big".to_owned(),
                            entry: "k".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: Some(WhenRange {
                            var: "big_var".to_owned(),
                            min: 1,
                            max: u64::MAX,
                        }),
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
            "step_big",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: None,
                },
                calls: vec![CallDecl {
                    op: "big_op".to_owned(),
                    args: BTreeMap::from([
                        (
                            "x".to_owned(),
                            CallArg::Buffer {
                                name: "in_x".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "y".to_owned(),
                            CallArg::Buffer {
                                name: "out_y".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .build();
    assert!(verify(g_max.clone()).is_ok());

    // 2. Now inject: uninitialized derived weight (`bind: None`), unused op param + missing
    //    writable param in a `when` tile, non-integer scalar dtype + scalar overflow,
    //    `sm_86` using TMA/cluster/PDL, oversized cluster, non-multiple grid/cluster,
    //    and TMA outer stride < row0_bytes / > 40-bit limit / dim > 2^32.
    g_max.buffers.insert(
        "uninit_derived_w".to_owned(),
        BufferDecl {
            kind: BufferKind::Weight { bind: None },
            dtype: DType::BF16,
            size_bytes: ScalarExpr::constant(128),
            export: false,
        },
    );
    g_max.modules.get_mut("m_big").unwrap().target_sm = "sm_86".to_owned();
    let op = g_max.ops.get_mut("big_op").unwrap();
    op.params.push(OpParam {
        name: "unused_p".to_owned(),
        kind: ParamKind::Buffer { dtype: DType::BF16 },
        access: ParamAccess::In,
    });
    op.params.push(OpParam {
        name: "bad_fp4_scalar".to_owned(),
        kind: ParamKind::Scalar {
            dtype: DType::FP4E2M1,
        },
        access: ParamAccess::In,
    });
    op.params.push(OpParam {
        name: "small_u8".to_owned(),
        kind: ParamKind::Scalar { dtype: DType::U8 },
        access: ParamAccess::In,
    });
    let launch = &mut op.implementation.launches[0];
    launch.when = Some(WhenRange {
        var: "big_var".to_owned(),
        min: 1,
        max: 10,
    });
    launch.pdl = true;
    launch.cluster = Some([3, 1, 1]);
    launch.grid[0] = ScalarExpr::constant(5); // not a multiple of cluster[0] = 3
    launch.args.push(LaunchArg::Param {
        name: "bad_fp4_scalar".to_owned(),
        byte_offset: ScalarExpr::constant(0),
    });
    launch.args.push(LaunchArg::Param {
        name: "small_u8".to_owned(),
        byte_offset: ScalarExpr::constant(0),
    });
    launch.args.push(LaunchArg::TensorMap(TensorMapDecl {
        base: TensorMapBase::Param("x".to_owned()),
        dtype: DType::BF16,
        dims: vec![16, 4, (1u64 << 32) + 1],
        box_dims: vec![8, 4, 1],
        strides: vec![32, 16], // strides[1] = 16 < row0_bytes (32)!
        swizzle: SwizzleMode::None,
    }));
    // Second tile forgets to bind writable param `y`!
    let mut second = launch.clone();
    second.when = Some(WhenRange {
        var: "big_var".to_owned(),
        min: 11,
        max: u64::MAX,
    });
    second.cluster = Some([4, 4, 2]); // product 32 > 16!
    second.args = vec![LaunchArg::Param {
        name: "x".to_owned(),
        byte_offset: ScalarExpr::constant(0),
    }];
    op.implementation.launches.push(second);

    let call = &mut g_max.programs.get_mut("step_big").unwrap().calls[0];
    call.args.insert(
        "unused_p".to_owned(),
        CallArg::Buffer {
            name: "in_x".to_owned(),
            byte_offset: ScalarExpr::constant(0),
        },
    );
    call.args.insert(
        "bad_fp4_scalar".to_owned(),
        CallArg::Scalar(ScalarExpr::constant(1)),
    );
    call.args.insert(
        "small_u8".to_owned(),
        CallArg::Scalar(ScalarExpr::constant(500)),
    );

    let err = verify(g_max).unwrap_err().to_string();
    for expected in [
        "derived Weight buffer with bind = None is never written by any Derive or Once program",
        "declared op parameter is never bound by any launch",
        "when-dispatch tile does not bind declared writable op parameter",
        "scalar op parameters bound by ScalarExpr must have an integer dtype",
        "scalar expression upper bound exceeds parameter dtype range",
        "thread-block clusters require sm_90 or newer",
        "programmatic dependent launch (PDL) requires sm_90 or newer",
        "TMA tensor map descriptors require sm_90 or newer",
        "constant CUDA grid dimension must be a multiple of cluster dimension",
        "invalid CUDA thread-block cluster dimensions",
        "TMA global dimension exceeds hardware limit",
        "TMA outer stride is smaller than innermost row byte width",
    ] {
        assert!(
            err.contains(expected),
            "missing expected diagnostic `{expected}` in:\n{err}"
        );
    }
}

#[test]
fn cublaslt_gemm_and_typed_scalar_and_device_sm_compatibility_checks() {
    // SM compatibility matrix (including sm_100a rejected on sm_120).
    assert!(target_sm_compatible_with_device("sm_120", 12, 0));
    assert!(target_sm_compatible_with_device("sm_120a", 12, 0));
    assert!(target_sm_compatible_with_device("sm_120f", 12, 0));
    assert!(!target_sm_compatible_with_device("sm_100a", 12, 0));
    assert!(!target_sm_compatible_with_device("sm_100", 12, 0));
    assert!(!target_sm_compatible_with_device("sm_90a", 12, 0));
    assert!(target_sm_compatible_with_device("sm_90a", 9, 0));
    assert!(target_sm_compatible_with_device("sm_90", 9, 0));
    assert!(target_sm_compatible_with_device("sm_80", 8, 6));
    assert!(!target_sm_compatible_with_device("sm_89", 8, 6));
    assert!(!target_sm_compatible_with_device("sm_86", 9, 0));

    // Negative CublasLtGemm checks: accumulate requires InOut, dimension overflow exceeds buffer cap,
    // and non-const float scalar launch arg is rejected.
    let mut g = valid_multi_lane_graph();
    let proj = g.ops.get_mut("proj_op").unwrap();
    let gemm = &mut proj.implementation.launches[0];
    gemm.target = LaunchTarget::Extern(ExternOp::CublasLtGemm {
        trans_a: false,
        trans_b: true,
        accumulate: true, // `y` is Out, not InOut!
    });
    gemm.args[4] = LaunchArg::scalar_u32(ScalarExpr::constant(1024)); // 128 * 1024 * 2 > ws_b cap!
    let touch = &mut proj.implementation.launches[1];
    touch.args.push(LaunchArg::Scalar {
        expr: ScalarExpr::var("tokens"),
        dtype: DType::F32, // non-const float scalar must be rejected!
    });
    touch.args.push(LaunchArg::Scalar {
        expr: ScalarExpr::constant(300),
        dtype: DType::U8, // exceeds u8::MAX (255)!
    });

    let err = verify(g).unwrap_err().to_string();
    for expected in [
        "CublasLtGemm with accumulate = true requires D parameter to be InOut",
        "CublasLtGemm matrix footprint exceeds bound buffer capacity",
        "float scalar launch arguments must be constant raw IEEE-754 bit patterns",
        "scalar launch expression upper bound exceeds declared dtype range",
    ] {
        assert!(
            err.contains(expected),
            "missing expected diagnostic `{expected}` in:\n{err}"
        );
    }
}

#[test]
fn state_byte_offset_bounds_alignment_aliasing_and_uniform_tpp() {
    // 1. Valid disjoint static offsets on the same merged paged state pass verification.
    let mut g = valid_multi_lane_graph();
    g.ops.insert(
        "dual_plane_op".to_owned(),
        OpDecl {
            params: vec![
                OpParam {
                    name: "plane_a".to_owned(),
                    kind: ParamKind::State,
                    access: ParamAccess::InOut,
                },
                OpParam {
                    name: "plane_b".to_owned(),
                    kind: ParamKind::State,
                    access: ParamAccess::InOut,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "mod_core".to_owned(),
                        entry: "dual_plane_kernel".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "plane_a".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "plane_b".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        },
    );
    g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
        op: "dual_plane_op".to_owned(),
        args: BTreeMap::from([
            (
                "plane_a".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ),
            (
                "plane_b".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(128),
                },
            ),
        ]),
        lane: 0,
        after: vec![1],
    });
    assert!(
        verify(g.clone()).is_ok(),
        "disjoint static state offsets must pass"
    );

    // 2. Out-of-bounds offset, overlapping write alias, and mismatched tokens_per_page fail in one pass.
    let mut bad = g;
    bad.states.insert(
        "bad_paged".to_owned(),
        StateDecl {
            kind: StateKind::Paged {
                bytes_per_token: 64,
                tokens_per_page: 32, // mismatches paged_cache's 16
            },
            export: false,
            shard: None,
        },
    );
    let calls = &mut bad.programs.get_mut("forward").unwrap().calls;
    let last = calls.last_mut().unwrap();
    last.args.insert(
        "plane_b".to_owned(),
        CallArg::State {
            name: "paged_cache".to_owned(),
            byte_offset: ScalarExpr::constant(0), // aliases plane_a!
        },
    );
    calls[1].args.insert(
        "st".to_owned(),
        CallArg::State {
            name: "paged_cache".to_owned(),
            byte_offset: ScalarExpr::constant(8192), // >= 256 * 16 = 4096!
        },
    );

    let err = verify(bad).unwrap_err().to_string();
    for expected in [
        "all Paged states in a StepGraph must share the same tokens_per_page",
        "call aliases the same resource across multiple parameters with write access",
        "call state byte_offset reaches or exceeds state unit byte size",
    ] {
        assert!(
            err.contains(expected),
            "missing expected diagnostic `{expected}` in:\n{err}"
        );
    }

    // 3. Unaligned TMA state byte_offset is rejected.
    let mut tma_bad = valid_multi_lane_graph();
    tma_bad.ops.insert(
        "tma_state_op".to_owned(),
        OpDecl {
            params: vec![OpParam {
                name: "st".to_owned(),
                kind: ParamKind::State,
                access: ParamAccess::In,
            }],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "mod_core".to_owned(),
                        entry: "tma_state_k".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![LaunchArg::TensorMap(TensorMapDecl {
                        base: TensorMapBase::Param("st".to_owned()),
                        dtype: DType::BF16,
                        dims: vec![16, 16],
                        strides: vec![32],
                        box_dims: vec![16, 16],
                        swizzle: SwizzleMode::None,
                    })],
                }],
            },
        },
    );
    tma_bad
        .programs
        .get_mut("forward")
        .unwrap()
        .calls
        .push(CallDecl {
            op: "tma_state_op".to_owned(),
            args: BTreeMap::from([(
                "st".to_owned(),
                CallArg::State {
                    name: "paged_cache".to_owned(),
                    byte_offset: ScalarExpr::constant(8), // not 16-byte aligned!
                },
            )]),
            lane: 0,
            after: vec![1],
        });
    let tma_err = verify(tma_bad).unwrap_err().to_string();
    assert!(
        tma_err.contains("TMA tensor map base state byte_offset must be 16-byte aligned"),
        "missing TMA state alignment diagnostic:\n{tma_err}"
    );
}

#[test]
fn fp8_e8m0_weight_buffer_and_tma_verify_cleanly() {
    assert_eq!(DType::FP8E8M0.element_bits(), 8);
    assert_eq!(DType::FP8E8M0.scalar_bytes(), Some(1));
    assert_eq!(DType::FP8E8M0.max_int_value(), None);
    assert_eq!(DType::FP8E8M0.bytes_for_elements(32), Some(32));

    let mut g = valid_multi_lane_graph();
    g.buffers.insert(
        "w_scale_e8m0".to_owned(),
        BufferDecl {
            kind: BufferKind::Weight {
                bind: Some(WeightBind::Tensor {
                    source_name: "layer.scale.e8m0".to_owned(),
                    shard: None,
                }),
            },
            dtype: DType::FP8E8M0,
            size_bytes: ScalarExpr::constant(256),
            export: false,
        },
    );
    g.ops.insert(
        "consume_e8m0".to_owned(),
        OpDecl {
            params: vec![OpParam {
                name: "scale".to_owned(),
                kind: ParamKind::Buffer {
                    dtype: DType::FP8E8M0,
                },
                access: ParamAccess::In,
            }],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "mod_core".to_owned(),
                        entry: "consume_scale_e8m0".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![LaunchArg::TensorMap(TensorMapDecl {
                        base: TensorMapBase::Param("scale".to_owned()),
                        dtype: DType::FP8E8M0,
                        dims: vec![16, 16],
                        strides: vec![16],
                        box_dims: vec![16, 16],
                        swizzle: SwizzleMode::None,
                    })],
                }],
            },
        },
    );
    g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
        op: "consume_e8m0".to_owned(),
        args: BTreeMap::from([(
            "scale".to_owned(),
            CallArg::Buffer {
                name: "w_scale_e8m0".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            },
        )]),
        lane: 0,
        after: vec![1],
    });

    let _ = verify(g).expect("FP8E8M0 weight buffer and TMA descriptor must verify");
}
