use super::*;
use crate::builder::StepBuilder;
use crate::ir::{
    BufferDecl, BufferKind, DType, LaunchArg, LaunchDecl, ModuleKind, OutputRole, ParamAccess,
    ParamKind, ProgramDecl, ProgramKind, ScalarExpr,
};

fn sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn two_stage_graph() -> StepGraph {
    StepBuilder::new()
        .var("tokens", 64)
        .buffer(
            "x",
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        )
        .buffer(
            "mid",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        )
        .buffer(
            "y",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        )
        .module(
            "orig_mod",
            ModuleDecl {
                sha256: sha('1'),
                source: "blobs/orig.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )
        .op(
            "stage_a",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "in_buf".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out_buf".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "orig_mod".to_owned(),
                            entry: "stage_a_entry".to_owned(),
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
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "in_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .op(
            "stage_b",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "in_buf".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out_buf".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "orig_mod".to_owned(),
                            entry: "stage_b_entry".to_owned(),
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
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "in_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out_buf".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "main_step",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: None,
                },
                calls: vec![
                    CallDecl {
                        op: "stage_a".to_owned(),
                        args: BTreeMap::from([
                            (
                                "in_buf".to_owned(),
                                CallArg::Buffer {
                                    name: "x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out_buf".to_owned(),
                                CallArg::Buffer {
                                    name: "mid".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    CallDecl {
                        op: "stage_b".to_owned(),
                        args: BTreeMap::from([
                            (
                                "in_buf".to_owned(),
                                CallArg::Buffer {
                                    name: "mid".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out_buf".to_owned(),
                                CallArg::Buffer {
                                    name: "y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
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

fn make_op_candidate(op: &str, mod_name: &str, sha_char: char, entry: &str) -> Candidate {
    Candidate {
        target: CandidateTarget::Op(op.to_owned()),
        provenance: CandidateProvenance {
            kind: ProvenanceKind::Authored,
            target_sm: "sm_120".to_owned(),
            repro_cmd: "python3 build.py --arch sm_120".to_owned(),
        },
        modules: BTreeMap::from([(
            mod_name.to_owned(),
            ModuleDecl {
                sha256: sha(sha_char),
                source: format!("blobs/{mod_name}.cubin"),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        )]),
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: mod_name.to_owned(),
                    entry: entry.to_owned(),
                },
                grid: [
                    ScalarExpr::var("tokens"),
                    ScalarExpr::constant(1),
                    ScalarExpr::constant(1),
                ],
                block: [256, 1, 1],
                shared_mem: ScalarExpr::constant(0),
                cluster: None,
                pdl: true,
                when: None,
                args: vec![
                    LaunchArg::Param {
                        name: "in_buf".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "out_buf".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    }
}

#[test]
fn splice_op_replacement_and_when_tiling_verify_cleanly() {
    let base = two_stage_graph();
    assert!(verify(base.clone()).is_ok());

    // Single op replacement
    let fast_a = make_op_candidate("stage_a", "fast_a_mod", '2', "stage_a_fast");
    let replaced = splice_and_verify(&base, &fast_a).unwrap();
    assert!(replaced.graph().modules.contains_key("fast_a_mod"));
    assert!(replaced.graph().modules.contains_key("orig_mod")); // still used by stage_b

    // Multi-tile when dispatch across 1..=16 and 17..=64 on stage_a
    let tile_lo = make_op_candidate("stage_a", "tile_lo_mod", '3', "stage_a_lo");
    let tile_hi = make_op_candidate("stage_a", "tile_hi_mod", '4', "stage_a_hi");
    let tiled = tile_and_verify(
        &base,
        "stage_a",
        "tokens",
        &[(1, 16, tile_lo), (17, 64, tile_hi)],
    )
    .unwrap();
    assert_eq!(
        tiled.graph().ops["stage_a"].implementation.launches.len(),
        2
    );

    // Uncovered gap in tiling is rejected by verifier.
    let bad_lo = make_op_candidate("stage_a", "tile_lo_mod", '3', "stage_a_lo");
    let bad_hi = make_op_candidate("stage_a", "tile_hi_mod", '4', "stage_a_hi");
    assert!(
        tile_and_verify(
            &base,
            "stage_a",
            "tokens",
            &[(1, 16, bad_lo), (20, 64, bad_hi)]
        )
        .is_err()
    );
}

#[test]
fn splice_call_span_fuses_calls_and_prunes_orphaned_ops_modules_and_workspace() {
    let base = two_stage_graph();
    let fused = Candidate {
        target: CandidateTarget::CallSpan {
            program: "main_step".to_owned(),
            start: 0,
            end: 2,
            op_name: "fused_ab".to_owned(),
            params: vec![
                OpParam {
                    name: "in_buf".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::BF16 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "out_buf".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::BF16 },
                    access: ParamAccess::Out,
                },
            ],
            args: BTreeMap::from([
                (
                    "in_buf".to_owned(),
                    CallArg::Buffer {
                        name: "x".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "out_buf".to_owned(),
                    CallArg::Buffer {
                        name: "y".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
        },
        provenance: CandidateProvenance {
            kind: ProvenanceKind::Mined {
                upstream: "vendor-lib-1.0".to_owned(),
                license: "Apache-2.0".to_owned(),
                evidence_sha256: sha('9'),
            },
            target_sm: "sm_120".to_owned(),
            repro_cmd: "python3 mine.py".to_owned(),
        },
        modules: BTreeMap::from([(
            "fused_mod".to_owned(),
            ModuleDecl {
                sha256: sha('5'),
                source: "blobs/fused.cubin".to_owned(),
                kind: ModuleKind::NvFatbin,
                target_sm: "sm_120".to_owned(),
            },
        )]),
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "fused_mod".to_owned(),
                    entry: "fused_ab_entry".to_owned(),
                },
                grid: [
                    ScalarExpr::var("tokens"),
                    ScalarExpr::constant(1),
                    ScalarExpr::constant(1),
                ],
                block: [256, 1, 1],
                shared_mem: ScalarExpr::constant(0),
                cluster: None,
                pdl: true,
                when: None,
                args: vec![
                    LaunchArg::Param {
                        name: "in_buf".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "out_buf".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ],
            }],
        },
    };

    let verified = splice_and_verify(&base, &fused).unwrap();
    let g = verified.graph();
    assert_eq!(g.programs["main_step"].calls.len(), 1);
    assert_eq!(g.programs["main_step"].calls[0].op, "fused_ab");
    // Replaced ops, unused intermediate workspace `mid`, and `orig_mod` were cleanly pruned.
    assert!(!g.ops.contains_key("stage_a"));
    assert!(!g.ops.contains_key("stage_b"));
    assert!(!g.modules.contains_key("orig_mod"));
    assert!(!g.buffers.contains_key("mid"));
}

#[test]
fn tile_and_verify_supports_multi_launch_candidates_and_rejects_mismatched_target_sm() {
    let base = two_stage_graph();

    // Build a 2-launch candidate for the lower shape tile (e.g., split-K + combine).
    let mut multi_lo = make_op_candidate("stage_a", "tile_lo_mod", '3', "stage_a_part1");
    let mut second_launch = multi_lo.implementation.launches[0].clone();
    second_launch.target = LaunchTarget::Kernel {
        module: "tile_lo_mod".to_owned(),
        entry: "stage_a_combine".to_owned(),
    };
    multi_lo.implementation.launches.push(second_launch);

    let single_hi = make_op_candidate("stage_a", "tile_hi_mod", '4', "stage_a_hi");
    let tiled = tile_and_verify(
        &base,
        "stage_a",
        "tokens",
        &[(1, 16, multi_lo), (17, 64, single_hi)],
    )
    .unwrap();
    assert_eq!(
        tiled.graph().ops["stage_a"].implementation.launches.len(),
        3
    );

    // Duplicate tile interval across two separate tiles must still be rejected.
    let dup_a = make_op_candidate("stage_a", "tile_a", '5', "a");
    let dup_b = make_op_candidate("stage_a", "tile_b", '6', "b");
    assert!(
        tile_and_verify(
            &base,
            "stage_a",
            "tokens",
            &[(1, 64, dup_a), (1, 64, dup_b)]
        )
        .is_err()
    );

    // Candidate targeting wrong op_name in tile_op_when must be rejected.
    let wrong_op = make_op_candidate("stage_b", "tile_x", '7', "x");
    assert!(tile_and_verify(&base, "stage_a", "tokens", &[(1, 64, wrong_op)]).is_err());

    // Deploying an sm_100a module inside an sm_120 candidate must be rejected.
    let mut bad_sm = make_op_candidate("stage_a", "bad_sm_mod", '8', "bad_kernel");
    bad_sm.modules.get_mut("bad_sm_mod").unwrap().target_sm = "sm_100a".to_owned();
    let err = splice_and_verify(&base, &bad_sm).unwrap_err().to_string();
    assert!(err.contains("target_sm does not match provenance target_sm"));

    // CallSpan must reject colliding op_name still referenced elsewhere.
    let colliding = Candidate {
        target: CandidateTarget::CallSpan {
            program: "main_step".to_owned(),
            start: 0,
            end: 1,
            op_name: "stage_b".to_owned(),
            params: base.ops["stage_a"].params.clone(),
            args: base.programs["main_step"].calls[0].args.clone(),
        },
        provenance: CandidateProvenance {
            kind: ProvenanceKind::Authored,
            target_sm: "sm_120".to_owned(),
            repro_cmd: "build".to_owned(),
        },
        modules: BTreeMap::new(),
        implementation: base.ops["stage_a"].implementation.clone(),
    };
    let col_err = splice_candidate(&base, &colliding).unwrap_err().to_string();
    assert!(col_err.contains("collides with an existing op"));

    // Empty-launch tile candidate must be rejected explicitly by tile_op_when.
    let mut empty_tile = make_op_candidate("stage_a", "empty_mod", '9', "unused");
    empty_tile.implementation.launches.clear();
    let empty_err = tile_op_when(&base, "stage_a", "tokens", &[(1, 64, empty_tile)])
        .unwrap_err()
        .to_string();
    assert!(empty_err.contains("must contain at least one launch"));
}

#[test]
fn splice_rejects_cross_sm_candidate_reuses_dead_module_name_and_namespaces_tile_scratch() {
    let base = two_stage_graph();

    // 1. Candidate whose provenance AND module are both `sm_100a` must be rejected
    //    when spliced into an `sm_120` base graph with surviving `sm_120` modules.
    let mut sm100_cand = make_op_candidate("stage_a", "sm100_mod", 'a', "fast_b200");
    sm100_cand.provenance.target_sm = "sm_100a".to_owned();
    sm100_cand.modules.get_mut("sm100_mod").unwrap().target_sm = "sm_100a".to_owned();
    let sm_err = splice_and_verify(&base, &sm100_cand)
        .unwrap_err()
        .to_string();
    assert!(sm_err.contains("incompatible with surviving base graph modules"));

    // 2. Reusing a module name that is ONLY referenced by the replaced op succeeds,
    //    while colliding with a module still used by another op fails.
    let mut base_two_mods = base.clone();
    base_two_mods.modules.insert(
        "only_a_mod".to_owned(),
        ModuleDecl {
            sha256: sha('7'),
            source: "blobs/only_a.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_120".to_owned(),
        },
    );
    base_two_mods
        .ops
        .get_mut("stage_a")
        .unwrap()
        .implementation
        .launches[0]
        .target = LaunchTarget::Kernel {
        module: "only_a_mod".to_owned(),
        entry: "old_a".to_owned(),
    };
    let reuse_dead = make_op_candidate("stage_a", "only_a_mod", '8', "new_a");
    let replaced = splice_and_verify(&base_two_mods, &reuse_dead).unwrap();
    assert_eq!(replaced.graph().modules["only_a_mod"].sha256, sha('8'));

    let collide_live = make_op_candidate("stage_a", "orig_mod", '8', "bad_a");
    let col_err = splice_candidate(&base_two_mods, &collide_live)
        .unwrap_err()
        .to_string();
    assert!(col_err.contains("collides with a different module still used in base graph"));

    // 3. Independent tiles declaring the same scratch name `tmp` with different sizes
    //    compose cleanly via automatic scratch namespacing.
    let mut t_lo = make_op_candidate("stage_a", "t_lo_mod", 'b', "lo_k");
    t_lo.implementation.scratch.insert(
        "tmp".to_owned(),
        crate::ir::ScratchDecl {
            dtype: DType::BF16,
            size_bytes: ScalarExpr::constant(128),
        },
    );
    t_lo.implementation.launches[0]
        .args
        .push(LaunchArg::Scratch {
            name: "tmp".to_owned(),
            byte_offset: ScalarExpr::constant(0),
        });

    let mut t_hi = make_op_candidate("stage_a", "t_hi_mod", 'c', "hi_k");
    t_hi.implementation.scratch.insert(
        "tmp".to_owned(),
        crate::ir::ScratchDecl {
            dtype: DType::F32,
            size_bytes: ScalarExpr::constant(512),
        },
    );
    t_hi.implementation.launches[0]
        .args
        .push(LaunchArg::Scratch {
            name: "tmp".to_owned(),
            byte_offset: ScalarExpr::constant(0),
        });

    let tiled =
        tile_and_verify(&base, "stage_a", "tokens", &[(1, 16, t_lo), (17, 64, t_hi)]).unwrap();
    assert_eq!(tiled.graph().ops["stage_a"].implementation.scratch.len(), 2);
}
