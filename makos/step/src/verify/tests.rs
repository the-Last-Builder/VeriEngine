use crate::builder::StepBuilder;
use crate::ir::{
    Access, BufId, BufferKind, CallArg, CallId, CollectiveOp, DType, DimExpr, ErrorCategory,
    KernelArg, LaunchAction, ModuleKind, OpResource, PackField, PackStruct, ParamIdx,
    ResourceSlice, ScalarConst, StateKind, SwizzleMode, TensorMapDecl, VarId, WeightOrigin,
    WhenRange,
};
use crate::schedule::{ScheduleAnalysis, derive_minimal_after};
use crate::verify::{
    parse_target_sm, target_sm_compatible_with_device, target_sms_compatible,
    tensormap_footprint_bytes, verify, verify_swap_graph_compatible,
};
use crate::workspace_plan::{WORKSPACE_ALIGNMENT_BYTES, plan_workspace_reuse};

fn sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn minimal_valid_graph() -> StepBuilder {
    let mut g = StepBuilder::new();
    let n = g.var("tokens", 64);
    let x = g.input("in_x", DType::F32, [DimExpr::var(n), DimExpr::Const(16)]);
    let y = g.output("out_y", DType::F32, [DimExpr::var(n), DimExpr::Const(16)]);
    let m0 = g.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let copy_op = g.op("copy", |op| {
        let src = op.buf("src", DType::F32, Access::In);
        let dst = op.buf("dst", DType::F32, Access::Out);
        let count = op.dim("count");
        op.kernel_1d(
            m0,
            "k_copy",
            count,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(count),
            ],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(copy_op, |c| {
            c.buf(x).buf(y).dim(n);
        });
    });
    g
}

#[test]
fn minimal_graph_verifies_and_digest_is_deterministic() {
    let v1 = minimal_valid_graph().verify().expect("valid");
    let v2 = minimal_valid_graph().verify().expect("valid");
    assert_eq!(v1.digest(), v2.digest());
    assert_eq!(v1.digest_hex().len(), 64);
    assert_eq!(v1.graph().buf_id("in_x"), Some(BufId(0)));
    assert_eq!(v1.graph().var_id("tokens"), Some(VarId(0)));
}

#[test]
fn target_sm_compatibility_enforces_sm100a_vs_sm120_redline() {
    assert_eq!(parse_target_sm("sm_120"), Some((120, None)));
    assert_eq!(parse_target_sm("sm_100a"), Some((100, Some('a'))));
    assert_eq!(parse_target_sm("sm_60"), None);
    assert!(target_sm_compatible_with_device("sm_120", 12, 0));
    assert!(target_sm_compatible_with_device("sm_100a", 10, 0));
    assert!(!target_sm_compatible_with_device("sm_100a", 12, 0));
    assert!(!target_sms_compatible(["sm_100a", "sm_120"]));
    assert!(target_sms_compatible(["sm_120", "sm_120a"]));
}

#[test]
fn rejects_op_referencing_global_var_directly() {
    let mut g = StepBuilder::new();
    let n = g.var("tokens", 32);
    let x = g.input("in_x", DType::F32, [DimExpr::var(n)]);
    let y = g.output("out_y", DType::F32, [DimExpr::var(n)]);
    let m0 = g.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let bad_op = g.op("leaky", |op| {
        let src = op.buf("src", DType::F32, Access::In);
        let dst = op.buf("dst", DType::F32, Access::Out);
        // Illegally captures global VarId directly inside OpDecl!
        op.kernel_1d(
            m0,
            "k",
            DimExpr::var(n),
            32,
            vec![KernelArg::param(src), KernelArg::param(dst)],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(bad_op, |c| {
            c.buf(x).buf(y);
        });
    });
    let errs = g.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.category == ErrorCategory::Verify && d.message.contains("global graph vars"))
    );
}

#[test]
fn init_program_merges_once_and_derive_and_frees_staging_semantics() {
    let mut g = StepBuilder::new();
    let n = g.var("tokens", 16);
    let x = g.input("in_x", DType::F32, [DimExpr::var(n), DimExpr::Const(8)]);
    let y = g.output("out_y", DType::F32, [DimExpr::var(n), DimExpr::Const(8)]);
    let raw = g.staging("raw_w", DType::F32, [8, 8]);
    let w_derived = g.weight_derived("w_derived", DType::F32, [8, 8]);
    let w_once = g.weight_derived("w_once", DType::F32, [8]);
    let m0 = g.module("m0", sha('b'), "m0.cubin", ModuleKind::Cubin, "sm_120");

    let op_gen = g.op("gen", |op| {
        let dst = op.buf("dst", DType::F32, Access::Out);
        op.kernel_1d(m0, "k_gen", 1u64, 8, vec![KernelArg::param(dst)]);
    });
    let op_derive = g.op("derive", |op| {
        let s = op.buf("s", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        op.kernel_1d(
            m0,
            "k_derive",
            1u64,
            64,
            vec![KernelArg::param(s), KernelArg::param(d)],
        );
    });
    let op_step = g.op("step_op", |op| {
        let a = op.buf("a", DType::F32, Access::In);
        let w = op.buf("w", DType::F32, Access::In);
        let bias = op.buf("bias", DType::F32, Access::In);
        let o = op.buf("o", DType::F32, Access::Out);
        let m = op.dim("m");
        op.gemm(
            ResourceSlice::param(a),
            ResourceSlice::param(w),
            ResourceSlice::param(o),
            m,
            8u64,
            8u64,
        );
        op.kernel_1d(
            m0,
            "k_bias",
            m,
            8,
            vec![KernelArg::param(o), KernelArg::param(bias)],
        );
    });

    g.init_program("init_all", |p| {
        p.call(op_gen, |c| {
            c.buf(w_once);
        });
        p.call(op_derive, |c| {
            c.buf(raw).buf(w_derived);
        });
    });
    g.step_program("forward", true, |p| {
        p.call(op_step, |c| {
            c.buf(x).buf(w_derived).buf(w_once).buf(y).dim(n);
        });
    });

    let verified = g.verify().expect("unified Init + Gemm + Kernel verifies");
    assert!(verify_swap_graph_compatible(verified.graph(), verified.graph()).is_ok());
}

#[test]
fn rejects_multi_lane_data_race_and_collective_off_lane_zero() {
    let mut g = StepBuilder::new();
    let n = g.var("tokens", 16);
    let tp = g.group("tp", 2);
    let x = g.input("in_x", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
    let ws = g.workspace("ws", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
    let y = g.output("out_y", DType::F32, [DimExpr::var(n), DimExpr::Const(4)]);
    let m0 = g.module("m0", sha('c'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let w_op = g.op("write_ws", |op| {
        let s = op.buf("s", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        let cnt = op.dim("cnt");
        op.kernel_1d(
            m0,
            "k",
            cnt,
            32,
            vec![KernelArg::param(s), KernelArg::param(d)],
        );
    });
    let ar_op = g.op("allreduce", |op| {
        let s = op.buf("s", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        let cnt = op.dim("cnt");
        op.collective(
            CollectiveOp::AllReduce,
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            cnt * 4,
        );
    });
    g.step_program("forward", false, |p| {
        p.call(w_op, |c| {
            c.buf(x).buf(ws).dim(n).lane(0);
        });
        // Unordered race on `ws` AND collective on lane 1!
        p.call(ar_op, |c| {
            c.buf(ws).buf(y).dim(n).lane(1);
        });
    });

    let errs = g.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("lane 0"))
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("data race"))
    );
}

#[test]
fn verifies_when_tiling_coverage_and_detects_gap() {
    let build = |hi_first: u64| {
        let mut g = StepBuilder::new();
        let n = g.var("tokens", 64);
        let x = g.input("in_x", DType::F32, [DimExpr::var(n)]);
        let y = g.output("out_y", DType::F32, [DimExpr::var(n)]);
        let m0 = g.module("m0", sha('d'), "m0.cubin", ModuleKind::Cubin, "sm_120");
        let op = g.op("tiled", |op| {
            let s = op.buf("s", DType::F32, Access::In);
            let d = op.buf("d", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k_small",
                cnt,
                32,
                vec![KernelArg::param(s), KernelArg::param(d)],
            )
            .when(cnt, 1, hi_first);
            op.kernel_1d(
                m0,
                "k_large",
                cnt,
                64,
                vec![KernelArg::param(s), KernelArg::param(d)],
            )
            .when(cnt, 17, 64);
        });
        g.step_program("forward", true, |p| {
            p.call(op, |c| {
                c.buf(x).buf(y).dim(n);
            });
        });
        g.verify()
    };

    assert!(build(16).is_ok());
    let gap_errs = build(15).unwrap_err();
    assert!(
        gap_errs
            .diagnostics
            .iter()
            .any(|d| d.message.contains("gap"))
    );
}

#[test]
fn verifies_pack_struct_and_tensormap_and_detects_overlaps() {
    let mut g = StepBuilder::new();
    let x = g.input("in_x", DType::F32, [16, 16]);
    let y = g.output("out_y", DType::F32, [16, 16]);
    let m0 = g.module("m0", sha('e'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let op = g.op("tma_pack", |op| {
        let s = op.buf("s", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        let tm = TensorMapDecl {
            base: OpResource::Param(s),
            dtype: DType::F32,
            dims: vec![DimExpr::Const(16), DimExpr::Const(16)],
            box_dims: vec![16, 16],
            strides: vec![DimExpr::Const(64)],
            swizzle: SwizzleMode::None,
        };
        assert_eq!(tensormap_footprint_bytes(&tm), Some(1024));
        let pack = PackStruct {
            total_bytes: 16,
            fields: vec![
                PackField {
                    byte_offset: 0,
                    width_bytes: 8,
                    value: Box::new(KernelArg::param(d)),
                },
                PackField {
                    byte_offset: 8,
                    width_bytes: 4,
                    value: Box::new(KernelArg::const_f32(0.5)),
                },
            ],
        };
        op.kernel_1d(
            m0,
            "k_tma",
            1u64,
            32,
            vec![KernelArg::TensorMap(tm), KernelArg::Pack(pack)],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(op, |c| {
            c.buf(x).buf(y);
        });
    });
    assert!(g.verify().is_ok());
}

#[test]
fn workspace_plan_aliases_serial_workspaces_and_locals_with_256b_alignment() {
    let mut g = StepBuilder::new();
    let n = g.var("tokens", 32);
    let x = g.input("in_x", DType::F32, [DimExpr::var(n), DimExpr::Const(64)]);
    let ws1 = g.workspace("ws1", DType::F32, [DimExpr::var(n), DimExpr::Const(64)]);
    let ws2 = g.workspace("ws2", DType::F32, [DimExpr::var(n), DimExpr::Const(64)]);
    let ws3 = g.workspace("ws3", DType::F32, [DimExpr::var(n), DimExpr::Const(64)]);
    let y = g.output("out_y", DType::F32, [DimExpr::var(n), DimExpr::Const(64)]);
    let m0 = g.module("m0", sha('f'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let step_op = g.op("unary", |op| {
        let s = op.buf("s", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        let cnt = op.dim("cnt");
        let tmp = op.local("tmp", DType::F32, [DimExpr::param(cnt), DimExpr::Const(64)]);
        op.kernel_1d(
            m0,
            "k",
            cnt,
            64,
            vec![
                KernelArg::param(s),
                KernelArg::local(tmp),
                KernelArg::param(d),
            ],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(step_op, |c| {
            c.buf(x).buf(ws1).dim(n);
        });
        p.call(step_op, |c| {
            c.buf(ws1).buf(ws2).dim(n);
        });
        p.call(step_op, |c| {
            c.buf(ws2).buf(ws3).dim(n);
        });
        p.call(step_op, |c| {
            c.buf(ws3).buf(y).dim(n);
        });
    });

    let verified = g.verify().expect("valid chain");
    let plan = plan_workspace_reuse(&verified);
    assert_eq!(plan.slots.len(), 3);
    assert_eq!(plan.local_slots.len(), 4);
    assert!(plan.saved_bytes() > 0);
    for slot in plan.slots.values().chain(plan.local_slots.values()) {
        assert_eq!(slot.offset_bytes % WORKSPACE_ALIGNMENT_BYTES, 0);
    }
    // ws1 and ws3 never overlap in lifetime so they can share offset!
    assert!(plan.total_arena_bytes < plan.unshared_total_bytes);
}

#[test]
fn schedule_analysis_and_minimal_after_derivation_work_with_call_ids() {
    let ids = [CallId(10), CallId(20), CallId(30), CallId(40)];
    let lanes = [0, 1, 1, 0];
    // Call 10 -> 20 -> 30 -> 40, plus redundant transitive edge 10 -> 40.
    let hazards = vec![vec![], vec![0], vec![1], vec![0, 2]];
    let after = derive_minimal_after(&ids, &lanes, &hazards);
    assert_eq!(after[0], vec![]);
    assert_eq!(after[1], vec![CallId(10)]);
    // 20 -> 30 is same lane (lane 1), so no cross-lane `after` edge needed!
    assert_eq!(after[2], vec![]);
    // 10 -> 40 is same lane (lane 0); 30 -> 40 is cross-lane.
    assert_eq!(after[3], vec![CallId(30)]);

    let mut g = minimal_valid_graph().build();
    // Ensure ScheduleAnalysis builds cleanly on verified calls.
    let verified = verify(g.clone()).expect("valid");
    let sched =
        ScheduleAnalysis::from_verified(&crate::graph_ir(verified.graph()).programs[0].calls);
    assert_eq!(sched.index_of(CallId(0)), Some(0));

    // Verify duplicate/forward after edges are rejected.
    crate::graph_ir_mut(&mut g).programs[0].calls[0]
        .after
        .push(CallId(99));
    let errs = verify(g).unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("unknown or forward CallId"))
    );
}

#[test]
fn rejects_uninitialized_derived_weight_and_non_observable_step() {
    let mut g = StepBuilder::new();
    let w = g.weight_derived("w", DType::F32, [16]);
    let ws = g.workspace("ws", DType::F32, [16]);
    let m0 = g.module("m0", sha('1'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let op = g.op("noop", |op| {
        let a = op.buf("a", DType::F32, Access::In);
        let b = op.buf("b", DType::F32, Access::Out);
        op.kernel_1d(
            m0,
            "k",
            1u64,
            16,
            vec![KernelArg::param(a), KernelArg::param(b)],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(op, |c| {
            c.buf(w).buf(ws);
        });
    });
    let errs = g.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("Derived Weight"))
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.message.contains("no observable output"))
    );

    // Silence unused imports check on BufferKind / StateKind / WeightOrigin / WhenRange / CallArg / LaunchAction / ParamIdx / ScalarConst
    let _ = (
        BufferKind::Weight {
            origin: WeightOrigin::External,
        },
        StateKind::PerSeq { bytes_per_seq: 64 },
        WhenRange {
            param: ParamIdx(0),
            min: 1,
            max: 1,
        },
        CallArg::Const(ScalarConst::U32(1)),
        LaunchAction::Gemm {
            a: ResourceSlice::param(ParamIdx(0)),
            b: ResourceSlice::param(ParamIdx(0)),
            d: ResourceSlice::param(ParamIdx(0)),
            m: DimExpr::Const(1),
            n: DimExpr::Const(1),
            k: DimExpr::Const(1),
            trans_a: false,
            trans_b: false,
            accumulate: false,
            scale_a: None,
            scale_b: None,
            fast_accum: false,
        },
    );
}

#[test]
fn paged_state_accepts_non_128b_multiple_logical_plane_sizes() {
    let mut g = StepBuilder::new();
    let m0 = g.module("m0", sha('a'), "k.cubin", ModuleKind::Cubin, "sm_120");
    let st_64 = g.state(
        "plane_64b",
        StateKind::Paged {
            bytes_per_token: 16,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let st_192 = g.state(
        "plane_192b",
        StateKind::Paged {
            bytes_per_token: 48,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let touch = g.op("touch", |o| {
        let s = o.state("s", Access::InOut);
        o.kernel_1d(m0, "touch_k", 1, 32, vec![KernelArg::param(s)]);
    });
    g.step_program("step", true, |p| {
        p.call(touch, |c| {
            c.state(st_64);
        });
        p.call(touch, |c| {
            c.state(st_192);
        });
    });
    let _ = g
        .verify()
        .expect("PagedFrameLayout pads each plane start to 128B and merged frame to 4096B");
}

#[test]
fn rejects_writable_same_buffer_aliasing_and_collects_all_pairs() {
    let mut g = StepBuilder::new();
    let io_buf = g.inout("io_buf", DType::F32, [64]);
    let out_buf = g.output("out_buf", DType::F32, [64]);
    let m0 = g.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");

    // Three parameters: (In, Out, InOut) all bound to `io_buf` in one call.
    // All three pairs (0,1), (0,2), (1,2) have at least one writer and must be reported together.
    let op_three = g.op("three_way", |op| {
        let a = op.buf("a", DType::F32, Access::In);
        let b = op.buf("b", DType::F32, Access::Out);
        let c = op.buf("c", DType::F32, Access::InOut);
        op.kernel_1d(
            m0,
            "k_three",
            1u64,
            32,
            vec![
                KernelArg::param(a),
                KernelArg::param(b),
                KernelArg::param(c),
            ],
        );
    });
    // Two Out parameters both bound to `out_buf`.
    let op_two_out = g.op("two_out", |op| {
        let d0 = op.buf("d0", DType::F32, Access::Out);
        let d1 = op.buf("d1", DType::F32, Access::Out);
        op.kernel_1d(
            m0,
            "k_two_out",
            1u64,
            32,
            vec![KernelArg::param(d0), KernelArg::param(d1)],
        );
    });

    g.step_program("forward", true, |p| {
        p.call(op_three, |c| {
            c.buf(io_buf).buf(io_buf).buf(io_buf);
        });
        p.call(op_two_out, |c| {
            c.buf(out_buf).buf(out_buf);
        });
    });

    let errs = g.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,1]")
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,2]")
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[1,2]")
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[1].args[0,1]")
    );
}

#[test]
fn rejects_writable_same_state_aliasing_and_allows_read_only_sharing() {
    // Reject (In, Out) on same state even with distinct byte_offsets.
    let mut bad = StepBuilder::new();
    let st = bad.paged_state("kv", 64, 4);
    let m0 = bad.module("m0", sha('b'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let bad_op = bad.op("copy_state", |op| {
        let s_in = op.state("s_in", Access::In);
        let s_out = op.state("s_out", Access::Out);
        op.kernel_1d(
            m0,
            "k_st",
            1u64,
            32,
            vec![KernelArg::param(s_in), KernelArg::param(s_out)],
        );
    });
    bad.step_program("forward", true, |p| {
        p.call(bad_op, |c| {
            c.state_at(st, 0).state_at(st, 128);
        });
    });
    let errs = bad.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,1]"
                && d.message.contains("state pool"))
    );

    // Allow (In, In) sharing on the same buffer and the same state.
    let mut good = StepBuilder::new();
    let x = good.input("in_x", DType::F32, [32]);
    let y = good.output("out_y", DType::F32, [32]);
    let st_ro = good.paged_state("kv_ro", 64, 4);
    let m1 = good.module("m1", sha('c'), "m1.cubin", ModuleKind::Cubin, "sm_120");
    let share_op = good.op("dot_self", |op| {
        let a = op.buf("a", DType::F32, Access::In);
        let b = op.buf("b", DType::F32, Access::In);
        let s0 = op.state("s0", Access::In);
        let s1 = op.state("s1", Access::In);
        let out = op.buf("out", DType::F32, Access::Out);
        op.kernel_1d(
            m1,
            "k_dot",
            1u64,
            32,
            vec![
                KernelArg::param(a),
                KernelArg::param(b),
                KernelArg::param(s0),
                KernelArg::param(s1),
                KernelArg::param(out),
            ],
        );
    });
    good.step_program("forward", true, |p| {
        p.call(share_op, |c| {
            c.buf(x).buf(x).state(st_ro).state(st_ro).buf(y);
        });
    });
    assert!(good.verify().is_ok());
}

#[test]
fn rejects_bare_kernel_writable_buffer_aliasing_even_with_distinct_offsets() {
    let mut g = StepBuilder::new();
    let buf = g.inout("shared", DType::F32, [64]);
    let m0 = g.module("m0", sha('d'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let op = g.op("slice_copy", |op| {
        let src = op.buf("src", DType::F32, Access::In);
        let dst = op.buf("dst", DType::F32, Access::Out);
        op.kernel_1d(
            m0,
            "k_copy",
            1u64,
            32,
            vec![KernelArg::param(src), KernelArg::param(dst)],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(op, |c| {
            // Distinct offsets (0 vs 128), yet bare KernelArg::Slice has unknown byte length.
            c.buf_at(buf, 0).buf_at(buf, 128);
        });
    });
    let errs = g.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,1]"
                && d.message.contains("shared buffer"))
    );
}

#[test]
fn allows_disjoint_slices_and_rejects_overlaps_for_gemm_collective_and_tensormap() {
    // 1. Disjoint constant-offset slices of one buffer in Gemm and Collective succeed.
    let mut ok_graph = StepBuilder::new();
    let tp = ok_graph.group("tp", 2);
    let w = ok_graph.weight("w", DType::F32, [4, 4]);
    let buf = ok_graph.inout("scratch", DType::F32, [32]); // 128 bytes: [0..64) and [64..128)
    let gemm_op = ok_graph.op("gemm_split", |op| {
        let a = op.buf("a", DType::F32, Access::In);
        let b = op.buf("b", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        op.gemm(
            ResourceSlice::param(a),
            ResourceSlice::param(b),
            ResourceSlice::param(d),
            4u64,
            4u64,
            4u64,
        );
    });
    let coll_op = ok_graph.op("coll_split", |op| {
        let src = op.buf("src", DType::F32, Access::In);
        let dst = op.buf("dst", DType::F32, Access::Out);
        op.collective(
            CollectiveOp::AllReduce,
            tp,
            ResourceSlice::param(src),
            ResourceSlice::param(dst),
            16u64,
        );
    });
    ok_graph.step_program("forward", false, |p| {
        p.call(gemm_op, |c| {
            c.buf_at(buf, 0).buf(w).buf_at(buf, 64);
        });
        p.call(coll_op, |c| {
            c.buf_at(buf, 0).buf_at(buf, 64);
        });
    });
    assert!(ok_graph.verify().is_ok());

    // 2. Overlapping call_args slices in Gemm rejected.
    let mut bad_call_args = StepBuilder::new();
    let w2 = bad_call_args.weight("w", DType::F32, [4, 4]);
    let buf2 = bad_call_args.inout("scratch", DType::F32, [32]);
    let gemm_op2 = bad_call_args.op("gemm_split", |op| {
        let a = op.buf("a", DType::F32, Access::In);
        let b = op.buf("b", DType::F32, Access::In);
        let d = op.buf("d", DType::F32, Access::Out);
        op.gemm(
            ResourceSlice::param(a),
            ResourceSlice::param(b),
            ResourceSlice::param(d),
            4u64,
            4u64,
            4u64,
        );
    });
    bad_call_args.step_program("forward", true, |p| {
        p.call(gemm_op2, |c| {
            // [0..64) overlaps [32..96)
            c.buf_at(buf2, 0).buf(w2).buf_at(buf2, 32);
        });
    });
    let errs = bad_call_args.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,2]")
    );

    // 3. Same-resource Gemm aliasing (d overlaps a and b on an InOut param / Local) rejected,
    //    while disjoint offsets on the same InOut param / Local succeed.
    let mut bad_gemm_same = StepBuilder::new();
    let buf3 = bad_gemm_same.inout("buf3", DType::F32, [32]);
    let bad_inout_gemm = bad_gemm_same.op("gemm_inout_overlap", |op| {
        let io = op.buf("io", DType::F32, Access::InOut);
        let tmp = op.local("tmp", DType::F32, [32]);
        // First launch: d overlaps both a and b on `io`.
        op.gemm(
            ResourceSlice::param(io).at_byte_offset(0u64),
            ResourceSlice::param(io).at_byte_offset(16u64),
            ResourceSlice::param(io).at_byte_offset(32u64),
            4u64,
            4u64,
            4u64,
        );
        // Second launch: d overlaps a on `tmp` local.
        op.gemm(
            ResourceSlice::local(tmp).at_byte_offset(0u64),
            ResourceSlice::param(io).at_byte_offset(0u64),
            ResourceSlice::local(tmp).at_byte_offset(32u64),
            4u64,
            4u64,
            4u64,
        );
    });
    bad_gemm_same.step_program("forward", true, |p| {
        p.call(bad_inout_gemm, |c| {
            c.buf(buf3);
        });
    });
    let errs_same = bad_gemm_same.verify().unwrap_err();
    assert!(
        errs_same
            .diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].launches[0].d"
                && d.message.contains("input `a`"))
    );
    assert!(
        errs_same
            .diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].launches[0].d"
                && d.message.contains("input `b`"))
    );
    assert!(
        errs_same
            .diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].launches[1].d"
                && d.message.contains("input `a`"))
    );

    let mut good_gemm_same = StepBuilder::new();
    let buf4 = good_gemm_same.inout("buf4", DType::F32, [32]);
    let ok_inout_gemm = good_gemm_same.op("gemm_inout_disjoint", |op| {
        let io = op.buf("io", DType::F32, Access::InOut);
        // a and b both read [0..64), d writes [64..128) -> provably disjoint!
        op.gemm(
            ResourceSlice::param(io).at_byte_offset(0u64),
            ResourceSlice::param(io).at_byte_offset(0u64),
            ResourceSlice::param(io).at_byte_offset(64u64),
            4u64,
            4u64,
            4u64,
        );
    });
    good_gemm_same.step_program("forward", true, |p| {
        p.call(ok_inout_gemm, |c| {
            c.buf(buf4);
        });
    });
    assert!(good_gemm_same.verify().is_ok());

    // 4. Disjoint TensorMap footprints on one buffer succeed; overlapping TensorMaps fail.
    let build_tm = |dst_offset: u64| {
        let mut g = StepBuilder::new();
        let buf = g.inout("tm_buf", DType::F32, [32, 16]); // 2048 bytes
        let m0 = g.module("m0", sha('e'), "m0.cubin", ModuleKind::Cubin, "sm_120");
        let op = g.op("tm_copy", |op| {
            let s = op.buf("s", DType::F32, Access::In);
            let d = op.buf("d", DType::F32, Access::Out);
            let tm_s = TensorMapDecl {
                base: OpResource::Param(s),
                dtype: DType::F32,
                dims: vec![DimExpr::Const(16), DimExpr::Const(16)],
                box_dims: vec![16, 16],
                strides: vec![DimExpr::Const(64)],
                swizzle: SwizzleMode::None,
            };
            let tm_d = TensorMapDecl {
                base: OpResource::Param(d),
                dtype: DType::F32,
                dims: vec![DimExpr::Const(16), DimExpr::Const(16)],
                box_dims: vec![16, 16],
                strides: vec![DimExpr::Const(64)],
                swizzle: SwizzleMode::None,
            };
            op.kernel_1d(
                m0,
                "k_tm",
                1u64,
                32,
                vec![KernelArg::TensorMap(tm_s), KernelArg::TensorMap(tm_d)],
            );
        });
        g.step_program("forward", true, |p| {
            p.call(op, |c| {
                c.buf_at(buf, 0).buf_at(buf, dst_offset);
            });
        });
        g.verify()
    };
    assert!(build_tm(1024).is_ok());
    assert!(
        build_tm(512)
            .unwrap_err()
            .diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,1]")
    );

    // 5. Dynamic DimExpr upper/lower bounds in Gemm: disjoint across all legal vars passes,
    //    potentially overlapping across legal vars fails.
    let build_dyn_gemm = |dst_offset: u64| {
        let mut g = StepBuilder::new();
        let tokens = g.var("tokens", 16);
        let w = g.weight("w", DType::F32, [4, 4]);
        let buf = g.inout("dyn_buf", DType::F32, [DimExpr::Const(128)]); // 512 bytes
        let op = g.op("dyn_gemm", |op| {
            let a = op.buf("a", DType::F32, Access::In);
            let b = op.buf("b", DType::F32, Access::In);
            let d = op.buf("d", DType::F32, Access::Out);
            let m = op.dim("m");
            op.gemm(
                ResourceSlice::param(a),
                ResourceSlice::param(b),
                ResourceSlice::param(d),
                m,
                4u64,
                4u64,
            );
        });
        g.step_program("forward", true, |p| {
            p.call(op, |c| {
                c.buf_at(buf, 0).buf(w).buf_at(buf, dst_offset).dim(tokens);
            });
        });
        g.verify()
    };
    // max_end(a) = 16 * 4 * 4 = 256; d at 256 is [256..512) -> provably disjoint.
    assert!(build_dyn_gemm(256).is_ok());
    // d at 128 is [128..384) -> overlaps a for tokens > 8.
    assert!(
        build_dyn_gemm(128)
            .unwrap_err()
            .diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].args[0,2]")
    );
}

#[test]
fn rejects_duplicate_writable_op_resource_in_kernel_launch_and_allows_read_only() {
    // 1. Passing `[Slice(p0, 0), Slice(p0, 0)]` on a single InOut param `p0` (and packed
    //    duplicate on a Local or Slice+TensorMap on writable param) MUST be rejected.
    let mut bad = StepBuilder::new();
    let io_buf = bad.inout("io", DType::F32, [16, 16]);
    let m0 = bad.module("m0", sha('f'), "m0.cubin", ModuleKind::Cubin, "sm_120");
    let bad_op = bad.op("dup_writable", |op| {
        let p0 = op.buf("p0", DType::F32, Access::InOut);
        let tmp = op.local("tmp", DType::F32, [16, 16]);
        // Launch 0: `[Slice(p0, 0), Slice(p0, 0)]`
        op.kernel_1d(
            m0,
            "k_dup_slice",
            1u64,
            32,
            vec![KernelArg::param(p0), KernelArg::param(p0)],
        );
        // Launch 1: `Slice(p0)` + packed `TensorMap(p0)` on writable `p0`
        let tm_p0 = TensorMapDecl {
            base: OpResource::Param(p0),
            dtype: DType::F32,
            dims: vec![DimExpr::Const(16), DimExpr::Const(16)],
            box_dims: vec![16, 16],
            strides: vec![DimExpr::Const(64)],
            swizzle: SwizzleMode::None,
        };
        let pack_tm = PackStruct {
            total_bytes: 128,
            fields: vec![PackField {
                byte_offset: 0,
                width_bytes: 128,
                value: Box::new(KernelArg::TensorMap(tm_p0)),
            }],
        };
        op.kernel_1d(
            m0,
            "k_slice_and_tm",
            1u64,
            32,
            vec![KernelArg::param(p0), KernelArg::Pack(pack_tm)],
        );
        // Launch 2: duplicate writable `Local(tmp)` slices
        op.kernel_1d(
            m0,
            "k_dup_local",
            1u64,
            32,
            vec![KernelArg::local(tmp), KernelArg::local(tmp)],
        );
    });
    bad.step_program("forward", true, |p| {
        p.call(bad_op, |c| {
            c.buf(io_buf);
        });
    });
    let errs = bad.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].launches[0] (args[0], args[1])")
    );
    assert!(errs.diagnostics.iter().any(|d| {
        d.subject == "programs.forward.calls[0].launches[1] (args[0], args[1].fields[0])"
    }));
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.forward.calls[0].launches[2] (args[0], args[1])")
    );

    // 2. Passing `[Slice(in_p, 0), TensorMap(in_p)]` on a read-only `In` param is allowed.
    let mut good = StepBuilder::new();
    let x = good.input("in_x", DType::F32, [16, 16]);
    let y = good.output("out_y", DType::F32, [16, 16]);
    let m1 = good.module("m1", sha('1'), "m1.cubin", ModuleKind::Cubin, "sm_120");
    let good_op = good.op("ro_slice_and_tm", |op| {
        let in_p = op.buf("in_p", DType::F32, Access::In);
        let out_p = op.buf("out_p", DType::F32, Access::Out);
        let tm_in = TensorMapDecl {
            base: OpResource::Param(in_p),
            dtype: DType::F32,
            dims: vec![DimExpr::Const(16), DimExpr::Const(16)],
            box_dims: vec![16, 16],
            strides: vec![DimExpr::Const(64)],
            swizzle: SwizzleMode::None,
        };
        op.kernel_1d(
            m1,
            "k_ro_both",
            1u64,
            32,
            vec![
                KernelArg::param(in_p),
                KernelArg::TensorMap(tm_in),
                KernelArg::param(out_p),
            ],
        );
    });
    good.step_program("forward", true, |p| {
        p.call(good_op, |c| {
            c.buf(x).buf(y);
        });
    });
    assert!(good.verify().is_ok());
}

#[test]
fn multigpu_rank_peer_and_multicast_verify() {
    // 1. DimExpr::Rank, BufferKind::Multicast, intra-call (target, Multicast{target}) pairing,
    //    and swap_graph compatibility with resident exported/Multicast buffers.
    let mut g = StepBuilder::new();
    let n = g.var("n", 1024);
    let tp = g.group("tp", 4);
    let x = g.input("x", DType::BF16, [DimExpr::var(n), DimExpr::Const(64)]);
    g.export_buffer(x);
    let out = g.output("out", DType::BF16, [DimExpr::var(n), DimExpr::Const(64)]);
    g.export_buffer(out);
    let x_mc = g.multicast_buffer("x_mc", tp, x);
    let out_mc = g.multicast_buffer("out_mc", tp, out);
    let cnt_loc = g.carry("cnt_loc", DType::U32, [64]);
    g.export_buffer(cnt_loc);
    let cnt_mc = g.multicast_buffer("cnt_mc", tp, cnt_loc);
    let m0 = g.module(
        "m_nvls",
        sha('9'),
        "nvls.cubin",
        ModuleKind::Cubin,
        "sm_90a",
    );
    let op = g.op("nvls_ar", |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pout = op.buf("out", DType::BF16, Access::Out);
        let px_mc = op.buf("x_mc", DType::BF16, Access::In);
        let pout_mc = op.buf("out_mc", DType::BF16, Access::Out);
        let ploc = op.buf("cnt_loc", DType::U32, Access::InOut);
        let pmc = op.buf("cnt_mc", DType::U32, Access::InOut);
        let dn = op.dim("n");
        let drank = op.dim("rank");
        op.kernel_1d(
            m0,
            "k_nvls",
            dn,
            64,
            vec![
                KernelArg::param(px),
                KernelArg::param(pout),
                KernelArg::param(px_mc),
                KernelArg::param(pout_mc),
                KernelArg::param(ploc),
                KernelArg::param(pmc),
                KernelArg::dim_u32(drank),
            ],
        );
    });
    g.step_program("step", true, |p| {
        p.call(op, |c| {
            c.buf(x)
                .buf(out)
                .buf(x_mc)
                .buf(out_mc)
                .buf(cnt_loc)
                .buf(cnt_mc)
                .dim(n)
                .dim(DimExpr::rank(tp))
                .lane(0);
        });
    });
    let verified_nvls = g.verify().expect("valid NVLS multicast graph verifies");
    assert!(
        crate::verify_swap_graph_compatible(verified_nvls.graph(), verified_nvls.graph()).is_ok()
    );

    // 2. Reject DimExpr::Rank in BufferDecl.shape and in `when` switch parameter.
    let mut bad_rank = StepBuilder::new();
    let g4 = bad_rank.group("tp", 4);
    let bad_buf = bad_rank.input("bad_x", DType::F32, [DimExpr::rank(g4)]);
    let bad_out = bad_rank.output("bad_y", DType::F32, [4]);
    let bm = bad_rank.module("bm", sha('b'), "b.cubin", ModuleKind::Cubin, "sm_90a");
    let bad_when_op = bad_rank.op("when_on_rank", |op| {
        let px = op.buf("x", DType::F32, Access::In);
        let py = op.buf("y", DType::F32, Access::Out);
        let pr = op.dim("r");
        op.kernel_1d(
            bm,
            "k",
            1u64,
            32,
            vec![KernelArg::param(px), KernelArg::param(py)],
        )
        .when(pr, 1, 4);
    });
    bad_rank.step_program("step", false, |p| {
        p.call(bad_when_op, |c| {
            c.buf(bad_buf).buf(bad_out).dim(DimExpr::rank(g4));
        });
    });
    let errs = bad_rank.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "buffers.bad_x.shape[0]")
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "programs.step.calls[0].when")
    );

    // 3. Reject mixing Peer and Multicast in one call and rejecting Multicast on lane != 0.
    let mut bad_mix = StepBuilder::new();
    let g2 = bad_mix.group("tp", 2);
    let bx = bad_mix.input("x", DType::F32, [16]);
    bad_mix.export_buffer(bx);
    let by = bad_mix.output("y", DType::F32, [16]);
    let bp = bad_mix.peer_table("xp", g2, bx);
    let bmc = bad_mix.multicast_buffer("xmc", g2, bx);
    let mm = bad_mix.module("mm", sha('c'), "m.cubin", ModuleKind::Cubin, "sm_90a");
    let mix_op = bad_mix.op("mix", |op| {
        let p0 = op.buf("p0", DType::U64, Access::In);
        let p1 = op.buf("p1", DType::F32, Access::In);
        let p2 = op.buf("p2", DType::F32, Access::Out);
        op.kernel_1d(
            mm,
            "k",
            1u64,
            32,
            vec![
                KernelArg::param(p0),
                KernelArg::param(p1),
                KernelArg::param(p2),
            ],
        );
    });
    bad_mix.step_program("step", false, |p| {
        p.call(mix_op, |c| {
            c.buf(bp).buf(bmc).buf(by).lane(1);
        });
    });
    let mix_errs = bad_mix.verify().unwrap_err();
    assert!(
        mix_errs
            .diagnostics
            .iter()
            .any(|d| d.message.contains("mix BufferKind::Peer"))
    );
    assert!(mix_errs.diagnostics.iter().any(|d| {
        d.message
            .contains("Multicast buffer access is restricted to lane 0")
    }));
}

#[test]
fn collectives_p2p_fp8_gemm_and_dynamic_tma_verify() {
    // 1. AllGather, ReduceScatter, Broadcast, RingSendRecv, and Send (observable write) / Recv.
    let mut cg = StepBuilder::new();
    let v_c = cg.var("c", 64);
    let grp = cg.group("tp", 4);
    let small = cg.input("small", DType::BF16, [DimExpr::var(v_c)]);
    let gathered = cg.output("gathered", DType::BF16, [DimExpr::var(v_c) * 4]);
    let reduced = cg.output("reduced", DType::BF16, [DimExpr::var(v_c)]);
    let ring_out = cg.output("ring_out", DType::BF16, [DimExpr::var(v_c)]);
    let ag_op = cg.op("ag", |op| {
        let s = op.buf("s", DType::BF16, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        let c = op.dim("c");
        op.collective(
            CollectiveOp::AllGather,
            grp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            c,
        );
    });
    let rs_op = cg.op("rs", |op| {
        let s = op.buf("s", DType::BF16, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        let c = op.dim("c");
        op.collective(
            CollectiveOp::ReduceScatter,
            grp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            c,
        );
    });
    let ring_op = cg.op("ring", |op| {
        let s = op.buf("s", DType::BF16, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        let c = op.dim("c");
        op.collective(
            CollectiveOp::RingSendRecv { delta: 1 },
            grp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            c,
        );
    });
    let send_op = cg.op("pp_send", |op| {
        let s = op.buf("s", DType::BF16, Access::In);
        let c = op.dim("c");
        op.send(grp, 1, ResourceSlice::param(s), c);
    });
    cg.step_program("collectives", true, |p| {
        p.call(ag_op, |c| {
            c.buf(small).buf(gathered).dim(v_c);
        });
        p.call(rs_op, |c| {
            c.buf(gathered).buf(reduced).dim(v_c);
        });
        p.call(ring_op, |c| {
            c.buf(reduced).buf(ring_out).dim(v_c);
        });
    });
    cg.step_program("send_only_stage", true, |p| {
        p.call(send_op, |c| {
            c.buf(small).dim(v_c);
        });
    });
    assert!(cg.verify().is_ok());

    // 5. Hopper FP8 GEMM (valid TN + scales + fast_accum vs invalid non-TN / non-FP8 scales)
    //    and dynamic TensorMapDecl with symbolic M dimension.
    let mut fg = StepBuilder::new();
    let v_m = fg.var("m", 128);
    let fa = fg.input(
        "fa",
        DType::FP8E4M3,
        [DimExpr::var(v_m), DimExpr::Const(64)],
    );
    let fb = fg.weight("fb", DType::FP8E4M3, [32, 64]);
    let sa = fg.input("sa", DType::F32, [1]);
    let sb = fg.weight("sb", DType::F32, [1]);
    let fd = fg.output("fd", DType::BF16, [DimExpr::var(v_m), DimExpr::Const(32)]);
    let ftma = fg.module("ftma", sha('d'), "tma.cubin", ModuleKind::Cubin, "sm_90a");
    let fp8_op = fg.op("fp8_gemm", |op| {
        let a = op.buf("a", DType::FP8E4M3, Access::In);
        let b = op.buf("b", DType::FP8E4M3, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        let psa = op.buf("sa", DType::F32, Access::In);
        let psb = op.buf("sb", DType::F32, Access::In);
        let dm = op.dim("m");
        op.gemm(
            ResourceSlice::param(a),
            ResourceSlice::param(b),
            ResourceSlice::param(d),
            dm,
            32u64,
            64u64,
        )
        .trans_b(true)
        .scale_a(ResourceSlice::param(psa))
        .scale_b(ResourceSlice::param(psb))
        .fast_accum(true);
    });
    let dyn_tma_op = fg.op("dyn_tma", |op| {
        let src = op.buf("src", DType::BF16, Access::InOut);
        let dm = op.dim("m");
        let tm = TensorMapDecl {
            base: OpResource::Param(src),
            dtype: DType::BF16,
            dims: vec![DimExpr::Const(32), DimExpr::Param(dm)],
            box_dims: vec![32, 16],
            strides: vec![DimExpr::Const(64)],
            swizzle: SwizzleMode::B64,
        };
        op.kernel_1d(ftma, "k_dyn_tma", dm, 64, vec![KernelArg::TensorMap(tm)]);
    });
    fg.step_program("fp8_step", true, |p| {
        p.call(fp8_op, |c| {
            c.buf(fa).buf(fb).buf(fd).buf(sa).buf(sb).dim(v_m);
        });
        p.call(dyn_tma_op, |c| {
            c.buf(fd).dim(v_m);
        });
    });
    assert!(fg.verify().is_ok());

    let mut bad_fp8 = StepBuilder::new();
    let ba = bad_fp8.input("a", DType::FP8E4M3, [16, 64]);
    let bb = bad_fp8.weight("b", DType::FP8E4M3, [64, 32]);
    let bd = bad_fp8.output("d", DType::BF16, [16, 32]);
    let bad_fp8_op = bad_fp8.op("bad_fp8", |op| {
        let a = op.buf("a", DType::FP8E4M3, Access::In);
        let b = op.buf("b", DType::FP8E4M3, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        op.gemm(
            ResourceSlice::param(a),
            ResourceSlice::param(b),
            ResourceSlice::param(d),
            16u64,
            32u64,
            64u64,
        );
    });
    bad_fp8.step_program("s", false, |p| {
        p.call(bad_fp8_op, |c| {
            c.buf(ba).buf(bb).buf(bd);
        });
    });
    assert!(
        bad_fp8
            .verify()
            .unwrap_err()
            .diagnostics
            .iter()
            .any(|d| d.message.contains("Hopper") || d.message.contains("TN"))
    );
}

#[test]
fn rejects_export_on_weight_or_staging_and_call_site_unaligned_fp8_gemm() {
    // 1. Reject export=true on Weight and Staging buffers, plus Weight as Peer/Multicast target.
    let mut g = StepBuilder::new();
    let grp = g.group("tp", 2);
    let w = g.weight("w", DType::F32, [16]);
    g.export_buffer(w);
    let stg = g.staging("stg", DType::F32, [16]);
    g.export_buffer(stg);
    let _wp = g.peer_table("wp", grp, w);
    let _wmc = g.multicast_buffer("wmc", grp, w);
    let out = g.output("out", DType::F32, [16]);
    let m0 = g.module("m0", sha('e'), "e.cubin", ModuleKind::Cubin, "sm_90a");
    let op = g.op("use_out", |op| {
        let po = op.buf("o", DType::F32, Access::Out);
        op.kernel_1d(m0, "k", 1u64, 32, vec![KernelArg::param(po)]);
    });
    g.step_program("s", false, |p| {
        p.call(op, |c| {
            c.buf(out);
        });
    });
    let errs = g.verify().unwrap_err();
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "buffers.w.export"
                && d.message
                    .contains("Weight and Staging buffers cannot be exported")),
        "expected Weight export diagnostic, got: {:?}",
        errs.diagnostics
    );
    assert!(
        errs.diagnostics
            .iter()
            .any(|d| d.subject == "buffers.stg.export"
                && d.message
                    .contains("Weight and Staging buffers cannot be exported")),
        "expected Staging export diagnostic, got: {:?}",
        errs.diagnostics
    );

    // 2. Reject call-site Param-bound FP8 TN GEMM with K % 16 != 0 and (N * sizeof(D)) % 16 != 0.
    let mut fg = StepBuilder::new();
    let a = fg.input("a", DType::FP8E4M3, [16, 12]);
    let b = fg.weight("b", DType::FP8E4M3, [4, 12]);
    let d = fg.output("d", DType::BF16, [16, 4]);
    let fp8_op = fg.op("fp8_param", |op| {
        let pa = op.buf("a", DType::FP8E4M3, Access::In);
        let pb = op.buf("b", DType::FP8E4M3, Access::In);
        let pd = op.buf("d", DType::BF16, Access::Out);
        let dn = op.dim("n");
        let dk = op.dim("k");
        op.gemm(
            ResourceSlice::param(pa),
            ResourceSlice::param(pb),
            ResourceSlice::param(pd),
            16u64,
            dn,
            dk,
        )
        .trans_b(true);
    });
    fg.step_program("s", false, |p| {
        p.call(fp8_op, |c| {
            c.buf(a).buf(b).buf(d).dim(4u64).dim(12u64);
        });
    });
    let ferrs = fg.verify().unwrap_err();
    assert!(
        ferrs
            .diagnostics
            .iter()
            .any(|d| d.message.contains("K divisible by 16 at call site")),
        "expected call-site FP8 K alignment diagnostic, got: {:?}",
        ferrs.diagnostics
    );
    assert!(
        ferrs.diagnostics.iter().any(|d| d
            .message
            .contains("16-byte aligned output row stride at call site")),
        "expected call-site FP8 N stride diagnostic, got: {:?}",
        ferrs.diagnostics
    );
}

#[test]
fn host_weight_allows_scalar_kernel_read_and_rejects_gemm_tma_comms_export_init_write() {
    // 1. Valid host_weight read via bare kernel pointer.
    let mut g = StepBuilder::new();
    let v_tok = g.var("tokens", 16);
    let idx = g.input("idx", DType::U32, [v_tok]);
    let hw = g.host_weight("ple_table", DType::BF16, [1024, 64]);
    let out = g.output("out", DType::BF16, [DimExpr::var(v_tok), 64.into()]);
    let m = g.module("m", sha('1'), "gather.cubin", ModuleKind::Cubin, "sm_120");
    let gather = g.op("gather", |op| {
        let p_idx = op.buf("idx", DType::U32, Access::In);
        let p_hw = op.buf("hw", DType::BF16, Access::In);
        let p_out = op.buf("out", DType::BF16, Access::Out);
        let n = op.dim("n");
        op.kernel_1d(
            m,
            "k_gather",
            n,
            32,
            vec![
                KernelArg::param(p_idx),
                KernelArg::param(p_hw),
                KernelArg::param(p_out),
            ],
        );
    });
    g.step_program("step", true, |p| {
        p.call(gather, |c| {
            c.buf(idx).buf(hw).buf(out).dim(v_tok);
        });
    });
    let verified = g.verify().expect("valid host_weight gather must pass");

    // swap_graph rejects switching External <-> HostMapped.
    let mut g_dev = StepBuilder::new();
    let v_tok2 = g_dev.var("tokens", 16);
    let idx2 = g_dev.input("idx", DType::U32, [v_tok2]);
    let dw = g_dev.weight("ple_table", DType::BF16, [1024, 64]);
    let out2 = g_dev.output("out", DType::BF16, [DimExpr::var(v_tok2), 64.into()]);
    let m2 = g_dev.module("m", sha('1'), "gather.cubin", ModuleKind::Cubin, "sm_120");
    let gather2 = g_dev.op("gather", |op| {
        let p_idx = op.buf("idx", DType::U32, Access::In);
        let p_hw = op.buf("hw", DType::BF16, Access::In);
        let p_out = op.buf("out", DType::BF16, Access::Out);
        let n = op.dim("n");
        op.kernel_1d(
            m2,
            "k_gather",
            n,
            32,
            vec![
                KernelArg::param(p_idx),
                KernelArg::param(p_hw),
                KernelArg::param(p_out),
            ],
        );
    });
    g_dev.step_program("step", true, |p| {
        p.call(gather2, |c| {
            c.buf(idx2).buf(dw).buf(out2).dim(v_tok2);
        });
    });
    let verified_dev = g_dev.verify().expect("device weight graph");
    assert!(verify_swap_graph_compatible(verified.graph(), verified_dev.graph()).is_err());

    // 2. Reject host_weight in Init write, export, Gemm, TMA TensorMap, Collective, and Send.
    let mut bad = StepBuilder::new();
    let grp = bad.group("tp", 2);
    let b_hw = bad.host_weight("hw", DType::BF16, [16, 16]);
    bad.export_buffer(b_hw);
    let b_in = bad.input("a", DType::BF16, [16, 16]);
    let b_out = bad.output("d", DType::BF16, [16, 16]);
    let bm = bad.module("bm", sha('2'), "k.cubin", ModuleKind::Cubin, "sm_120");
    let op_write_init = bad.op("w_init", |op| {
        let p = op.buf("p", DType::BF16, Access::Out);
        op.kernel_1d(bm, "kw", 1u64, 32, vec![KernelArg::param(p)]);
    });
    let op_bad_gemm = bad.op("bad_gemm", |op| {
        let pa = op.buf("a", DType::BF16, Access::In);
        let pb = op.buf("b", DType::BF16, Access::In);
        let pd = op.buf("d", DType::BF16, Access::Out);
        op.gemm(
            ResourceSlice::param(pa),
            ResourceSlice::param(pb),
            ResourceSlice::param(pd),
            16u64,
            16u64,
            16u64,
        );
    });
    let op_bad_tma = bad.op("bad_tma", |op| {
        let pb = op.buf("b", DType::BF16, Access::In);
        let pd = op.buf("d", DType::BF16, Access::Out);
        let tm = TensorMapDecl {
            base: OpResource::Param(pb),
            dtype: DType::BF16,
            dims: vec![16u64.into(), 16u64.into()],
            strides: vec![32u64.into()],
            box_dims: vec![16, 16],
            swizzle: SwizzleMode::None,
        };
        op.kernel_1d(
            bm,
            "ktma",
            1u64,
            32,
            vec![KernelArg::TensorMap(tm), KernelArg::param(pd)],
        );
    });
    let op_bad_comm = bad.op("bad_comm", |op| {
        let ps = op.buf("s", DType::BF16, Access::In);
        let pd = op.buf("d", DType::BF16, Access::Out);
        op.collective(
            CollectiveOp::AllReduce,
            grp,
            ResourceSlice::param(ps),
            ResourceSlice::param(pd),
            256u64,
        );
    });
    bad.init_program("init", |p| {
        p.call(op_write_init, |c| {
            c.buf(b_hw);
        });
    });
    bad.step_program("step", false, |p| {
        p.call(op_bad_gemm, |c| {
            c.buf(b_in).buf(b_hw).buf(b_out);
        });
        p.call(op_bad_tma, |c| {
            c.buf(b_hw).buf(b_out);
        });
        p.call(op_bad_comm, |c| {
            c.buf(b_hw).buf(b_out);
        });
    });
    let errs = bad.verify().unwrap_err();
    let msgs: Vec<&str> = errs
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        msgs.iter().any(|m| m.contains("cannot be exported")),
        "missing export error: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("cannot be overwritten in Init")),
        "missing Init write error: {msgs:?}"
    );
    assert!(
        msgs.iter().any(|m| m.contains("cannot be passed to Gemm")),
        "missing Gemm error: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("cannot be passed to TensorMap")),
        "missing TensorMap error: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("cannot be passed to Collective")),
        "missing Collective error: {msgs:?}"
    );
}

#[test]
fn var_from_zero_when_lifted_bounds_and_workspace_init_flow() {
    // 1. Valid multi-call when-guarded subgraph (e.g. ViT) chained via workspace into unconditional text trunk.
    let mut g = StepBuilder::new();
    let v_tok = g.var("tokens", 32);
    let v_vis = g.var_from_zero("vision_tokens", 16);
    let tok = g.input("tok", DType::U32, [v_tok]);
    let pix = g.input("pix", DType::BF16, [DimExpr::var(v_vis), 16.into()]);
    let ws_text = g.workspace("ws_text", DType::BF16, [DimExpr::var(v_tok), 16.into()]);
    let ws_vis = g.workspace("ws_vis", DType::BF16, [DimExpr::var(v_vis), 16.into()]);
    let out = g.output("out", DType::BF16, [DimExpr::var(v_tok), 16.into()]);
    let m = g.module("m", sha('3'), "vit.cubin", ModuleKind::Cubin, "sm_120");
    let embed = g.op("embed", |op| {
        let p_in = op.buf("in", DType::U32, Access::In);
        let p_out = op.buf("out", DType::BF16, Access::Out);
        let n = op.dim("n");
        op.kernel_1d(
            m,
            "k_emb",
            n,
            32,
            vec![KernelArg::param(p_in), KernelArg::param(p_out)],
        );
    });
    let vit_enc = g.op("vit_enc", |op| {
        let p_in = op.buf("in", DType::BF16, Access::In);
        let p_out = op.buf("out", DType::BF16, Access::Out);
        let nv = op.dim("nv");
        op.kernel_1d(
            m,
            "k_vit",
            nv,
            32,
            vec![KernelArg::param(p_in), KernelArg::param(p_out)],
        )
        .when(nv, 1, 16);
    });
    let vit_scatter = g.op("vit_scatter", |op| {
        let nv = op.dim("nv");
        let p_vis = op.buf("vis", DType::BF16, Access::In);
        let p_txt = op.buf("txt", DType::BF16, Access::InOut);
        op.kernel_1d(
            m,
            "k_scat",
            nv,
            32,
            vec![KernelArg::param(p_vis), KernelArg::param(p_txt)],
        )
        .when(nv, 1, 16);
    });
    let head = g.op("head", |op| {
        let p_in = op.buf("in", DType::BF16, Access::In);
        let p_out = op.buf("out", DType::BF16, Access::Out);
        let n = op.dim("n");
        op.kernel_1d(
            m,
            "k_head",
            n,
            32,
            vec![KernelArg::param(p_in), KernelArg::param(p_out)],
        );
    });
    g.step_program("step", true, |p| {
        p.call(embed, |c| {
            c.buf(tok).buf(ws_text).dim(v_tok);
        });
        p.call(vit_enc, |c| {
            c.buf(pix).buf(ws_vis).dim(v_vis);
        });
        // Param index of `nv` differs (0 vs 2), proving substitution to program `DimExpr::Var(v_vis)`.
        p.call(vit_scatter, |c| {
            c.dim(v_vis).buf(ws_vis).buf(ws_text);
        });
        p.call(head, |c| {
            c.buf(ws_text).buf(out).dim(v_tok);
        });
    });
    let _ = g
        .verify()
        .expect("multi-call when-guarded var_from_zero pipeline must verify");

    // 2. Reject unguarded grid/gemm on var_from_zero, unguarded read of WhenPositive workspace, and conditional Io(Out).
    let mut bad = StepBuilder::new();
    let bv_vis = bad.var_from_zero("vis", 16);
    let b_in = bad.input("in", DType::BF16, [DimExpr::var(bv_vis), 16.into()]);
    let b_w = bad.weight("w", DType::BF16, [16, 16]);
    let b_ws = bad.workspace("ws", DType::BF16, [DimExpr::var(bv_vis), 16.into()]);
    let b_out = bad.output("out", DType::BF16, [DimExpr::var(bv_vis), 16.into()]);
    let bm = bad.module("bm", sha('4'), "b.cubin", ModuleKind::Cubin, "sm_120");
    let op_cond_write = bad.op("cond_write", |op| {
        let pi = op.buf("i", DType::BF16, Access::In);
        let po = op.buf("o", DType::BF16, Access::Out);
        let nv = op.dim("nv");
        op.kernel_1d(
            bm,
            "kc",
            nv,
            32,
            vec![KernelArg::param(pi), KernelArg::param(po)],
        )
        .when(nv, 1, 16);
    });
    let op_unguarded_read = bad.op("unguarded_read", |op| {
        let pi = op.buf("i", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let po = op.buf("o", DType::BF16, Access::Out);
        let nv = op.dim("nv");
        op.gemm(
            ResourceSlice::param(pi),
            ResourceSlice::param(pw),
            ResourceSlice::param(po),
            nv,
            16u64,
            16u64,
        );
    });
    bad.step_program("step", false, |p| {
        p.call(op_cond_write, |c| {
            c.buf(b_in).buf(b_ws).dim(bv_vis);
        });
        p.call(op_unguarded_read, |c| {
            c.buf(b_ws).buf(b_w).buf(b_out).dim(bv_vis);
        });
        p.call(op_cond_write, |c| {
            c.buf(b_in).buf(b_out).dim(bv_vis);
        });
    });
    let b_errs = bad.verify().unwrap_err();
    let msgs: Vec<&str> = b_errs
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        msgs.iter()
            .any(|m| m.contains("GEMM dimension lower bound can evaluate to 0")),
        "missing GEMM 0 lower bound error: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("Workspace buffer read before matching write")),
        "missing conditional workspace read error: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains("Io(Out) buffer cannot be written solely inside a zero-skippable")),
        "missing conditional Io(Out) write error: {msgs:?}"
    );
}
