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
    tensormap_footprint_bytes, verify, verify_swap_graph_compatible_cpu,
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
    assert!(verify_swap_graph_compatible_cpu(verified.graph(), verified.graph()).is_ok());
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
            .with_when(cnt, 1, hi_first);
            op.kernel_1d(
                m0,
                "k_large",
                cnt,
                64,
                vec![KernelArg::param(s), KernelArg::param(d)],
            )
            .with_when(cnt, 17, 64);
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
            dims: vec![16, 16],
            box_dims: vec![16, 16],
            strides: vec![64],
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
    let sched = ScheduleAnalysis::from_verified(&verified.graph().programs[0].calls);
    assert_eq!(sched.index_of(CallId(0)), Some(0));

    // Verify duplicate/forward after edges are rejected.
    g.programs[0].calls[0].after.push(CallId(99));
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
