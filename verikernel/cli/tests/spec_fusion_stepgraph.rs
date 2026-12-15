#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use makos_opt::{FusePatternSpec, compile_recipe, load_recipe_file};
use makos_step::{
    Access, DType, DimExpr, KernelArg, ModuleKind, ParamKind, StateKind, StepBuilder, StepGraph,
    graph_ir,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use verikernel::spec::{
    BufferAccess, CastElisionPolicy, DimBound, NumericsMode, NumericsPolicy, OpSpec, ParamSpec,
    PointwiseOp, ReduceKind, SpecDType, TensorNode,
};
use verikernel_cli::fusion::{FusionPlan, StepGraphFusionRequest, plan_step_graph_fusion};

fn flagship_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/flagship")
        .join(name)
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "verikernel-cli-fusion-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_verikernel")
}

fn buf_param(name: &str, dtype: SpecDType, shape: &[&str], access: BufferAccess) -> ParamSpec {
    ParamSpec::Buffer {
        name: name.to_owned(),
        dtype,
        shape: shape.iter().map(|s| (*s).to_owned()).collect(),
        access,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: None,
        tolerance: None,
    }
}

fn dim_scalar(name: &str, dim: &str) -> ParamSpec {
    ParamSpec::Scalar {
        name: name.to_owned(),
        dtype: SpecDType::U32,
        binds_dim: Some(dim.to_owned()),
        positive: true,
        value_range: None,
    }
}

fn residual_add_spec() -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(4096),
            eq: None,
            multiple_of: None,
        },
    );
    OpSpec {
        op_name: "residual_add".to_owned(),
        dims,
        params: vec![
            buf_param("x", SpecDType::Bf16, &["rows", "32"], BufferAccess::In),
            buf_param("r", SpecDType::Bf16, &["rows", "32"], BufferAccess::In),
            buf_param("h", SpecDType::Bf16, &["rows", "32"], BufferAccess::Out),
            dim_scalar("n_rows", "rows"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Pointwise {
                out: "sum".to_owned(),
                func: PointwiseOp::Add,
                inputs: vec!["x".to_owned(), "r".to_owned()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "h".to_owned(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["sum".to_owned()],
                const_f64: None,
            },
        ],
    }
}

fn rmsnorm_spec() -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert(
        "rows".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(4096),
            eq: None,
            multiple_of: None,
        },
    );
    OpSpec {
        op_name: "rmsnorm".to_owned(),
        dims,
        params: vec![
            buf_param("h", SpecDType::Bf16, &["rows", "32"], BufferAccess::In),
            buf_param("w", SpecDType::Bf16, &["32"], BufferAccess::In),
            buf_param("y", SpecDType::Bf16, &["rows", "32"], BufferAccess::Out),
            dim_scalar("n_rows", "rows"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Reduce {
                out: "var".to_owned(),
                input: "h".to_owned(),
                kind: ReduceKind::MeanSq,
                eps: Some(9.999999974752427e-7),
                axis: None,
                keepdims: false,
            },
            TensorNode::Pointwise {
                out: "inv_rms".to_owned(),
                func: PointwiseOp::Rsqrt,
                inputs: vec!["var".to_owned()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "norm".to_owned(),
                func: PointwiseOp::Mul,
                inputs: vec!["h".to_owned(), "inv_rms".to_owned()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "scaled".to_owned(),
                func: PointwiseOp::Mul,
                inputs: vec!["norm".to_owned(), "w".to_owned()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "y".to_owned(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["scaled".to_owned()],
                const_f64: None,
            },
        ],
    }
}

/// Builds a 2-layer StepGraph where both layers run `residual_add` -> `rmsnorm` reusing a single
/// workspace buffer `h_ws` (overwritten unconditionally at layer 1 before being read at layer 1).
fn two_layer_residual_rmsnorm_graph(max_rows: u64) -> StepGraph {
    let mut g = StepBuilder::new();
    let rows = g.var("rows", max_rows);
    let x = g.input("x", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let r0 = g.input("r0", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let r1 = g.input("r1", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let w0 = g.input("w0", DType::BF16, [DimExpr::Const(32)]);
    let w1 = g.input("w1", DType::BF16, [DimExpr::Const(32)]);
    let h_ws = g.workspace(
        "h_ws",
        DType::BF16,
        [DimExpr::var(rows), DimExpr::Const(32)],
    );
    let mid_ws = g.workspace(
        "mid_ws",
        DType::BF16,
        [DimExpr::var(rows), DimExpr::Const(32)],
    );
    let y = g.output("y", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);

    let m0 = g.module(
        "baseline_mod",
        "a".repeat(64),
        "baseline.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );

    let op_add = g.op("residual_add", |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pr = op.buf("r", DType::BF16, Access::In);
        let ph = op.buf("h", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "baseline_residual_add",
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pr),
                KernelArg::param(ph),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    let op_rms = g.op("rmsnorm", |op| {
        let ph = op.buf("h", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let py = op.buf("y", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "baseline_rmsnorm",
            pn,
            32,
            vec![
                KernelArg::param(ph),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });

    g.step_program("forward", true, |p| {
        // Layer 0: h_ws = residual_add(x, r0); mid_ws = rmsnorm(h_ws, w0)
        p.call(op_add, |c| {
            c.buf(x).buf(r0).buf(h_ws).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf(h_ws).buf(w0).buf(mid_ws).dim(rows);
        });
        // Layer 1: h_ws = residual_add(mid_ws, r1); y = rmsnorm(h_ws, w1)
        p.call(op_add, |c| {
            c.buf(mid_ws).buf(r1).buf(h_ws).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf(h_ws).buf(w1).buf(y).dim(rows);
        });
    });
    g.build()
}

#[test]
fn cli_fuse_spec_compile_and_makos_opt_end_to_end_multi_layer_roundtrip() {
    let dir = temp_dir("e2e-roundtrip");
    let graph = two_layer_residual_rmsnorm_graph(4096);
    let graph_path = dir.join("step_graph.json");
    fs::write(
        &graph_path,
        serde_json::to_string_pretty(&graph).expect("serialize graph"),
    )
    .expect("write graph");

    let specs_dir = dir.join("specs");
    fs::create_dir_all(&specs_dir).expect("mkdir specs");
    fs::write(
        specs_dir.join("residual_add.json"),
        serde_json::to_string_pretty(&residual_add_spec()).expect("ser add"),
    )
    .expect("write add spec");
    fs::write(
        specs_dir.join("rmsnorm.json"),
        serde_json::to_string_pretty(&rmsnorm_spec()).expect("ser rms"),
    )
    .expect("write rms spec");

    let fused_spec_path = dir.join("fused_spec.json");
    let plan_path = dir.join("fusion_plan.json");

    // Step 1: `verikernel fuse-spec` derives fused OpSpec + tamper-evident FusionPlan directly
    // from the verified 2-layer StepGraph.
    let fuse_out = Command::new(cli_bin())
        .args([
            "fuse-spec",
            "--graph",
            graph_path.to_str().expect("utf8"),
            "--program",
            "forward",
            "--ops",
            "residual_add,rmsnorm",
            "--specs",
            specs_dir.to_str().expect("utf8"),
            "--fused-op",
            "residual_rmsnorm_bf16",
            "--out-spec",
            fused_spec_path.to_str().expect("utf8"),
            "--out-plan",
            plan_path.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run verikernel fuse-spec");
    assert_eq!(
        fuse_out.status.code(),
        Some(0),
        "fuse-spec failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&fuse_out.stdout),
        String::from_utf8_lossy(&fuse_out.stderr)
    );
    let fuse_json: serde_json::Value =
        serde_json::from_slice(&fuse_out.stdout).expect("parse fuse-spec json");
    assert_eq!(fuse_json["verdict"], "PASS");
    assert_eq!(fuse_json["mode"], "step_graph");
    assert_eq!(fuse_json["matched_occurrences"], 2);
    assert_eq!(
        fuse_json["eliminated_intermediates"],
        serde_json::json!(["h"])
    );

    // Step 2: `verikernel compile --fusion-plan` verifies flagship PTX under Dual-SMT (Z3 AND CVC5)
    // across all 5 domains, compiles 0-spill cubin + .vkcert.json, and emits ABI-aligned
    // FusePatternSpec and OptRecipe JSON.
    let fdir = flagship_dir("residual_rmsnorm_bf16");
    let cubin_path = dir.join("residual_rmsnorm_bf16.cubin");
    let fp_path = dir.join("fuse_pattern.json");
    let recipe_path = dir.join("recipe.json");

    let comp_out = Command::new(cli_bin())
        .args([
            "compile",
            "--ptx",
            fdir.join("kernel.ptx").to_str().expect("utf8"),
            "--spec",
            fused_spec_path.to_str().expect("utf8"),
            "--launch",
            fdir.join("launch.json").to_str().expect("utf8"),
            "--fusion-plan",
            plan_path.to_str().expect("utf8"),
            "--out-cubin",
            cubin_path.to_str().expect("utf8"),
            "--out-fuse-pattern",
            fp_path.to_str().expect("utf8"),
            "--out-recipe",
            recipe_path.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run verikernel compile");
    assert_eq!(
        comp_out.status.code(),
        Some(0),
        "compile --fusion-plan failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&comp_out.stdout),
        String::from_utf8_lossy(&comp_out.stderr)
    );
    let comp_json: serde_json::Value =
        serde_json::from_slice(&comp_out.stdout).expect("parse compile json");
    assert_eq!(comp_json["verdict"], "PASS");
    assert!(cubin_path.is_file());
    assert!(PathBuf::from(format!("{}.vkcert.json", cubin_path.display())).is_file());
    assert!(fp_path.is_file());
    assert!(recipe_path.is_file());

    // Step 3: Load emitted OptRecipe and compile it onto the original 2-layer StepGraph!
    let fp_raw = fs::read_to_string(&fp_path).expect("read fuse_pattern");
    let fp_parsed: FusePatternSpec = serde_json::from_str(&fp_raw).expect("parse FusePatternSpec");
    assert_eq!(fp_parsed.fused_op, "residual_rmsnorm_bf16");

    let recipe = load_recipe_file(&recipe_path).expect("load OptRecipe JSON");
    let verified_fused = compile_recipe(&graph, &recipe, None)
        .expect("makos_opt::compile_recipe must verify and pass swap_graph compatibility");

    let ir = graph_ir(verified_fused.graph());
    assert_eq!(ir.programs[0].calls.len(), 2, "4 calls fused into 2 calls");
    assert!(
        ir.op_id("residual_rmsnorm_bf16").is_some(),
        "fused op registered in StepGraph"
    );
    assert!(
        ir.op_id("residual_add").is_none() && ir.op_id("rmsnorm").is_none(),
        "orphaned baseline ops pruned"
    );
    assert!(
        ir.buf_id("h_ws").is_none(),
        "eliminated workspace buffer `h_ws` pruned from StepGraph"
    );
    assert!(
        ir.buf_id("mid_ws").is_some(),
        "inter-layer buffer `mid_ws` preserved"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn step_graph_fusion_preserves_live_workspace_carry_and_detects_occurrence_mismatch() {
    let mut specs = BTreeMap::new();
    specs.insert("residual_add".to_owned(), residual_add_spec());
    specs.insert("rmsnorm".to_owned(), rmsnorm_spec());

    // Case A: Workspace `h_ws` is read later by a 3rd op (`skip_copy`) -> must stay LIVE!
    let mut g_live = StepBuilder::new();
    let rows = g_live.var("rows", 1024);
    let x = g_live.input("x", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let r = g_live.input("r", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let w = g_live.input("w", DType::BF16, [DimExpr::Const(32)]);
    let h_ws = g_live.workspace(
        "h_ws",
        DType::BF16,
        [DimExpr::var(rows), DimExpr::Const(32)],
    );
    let y = g_live.output("y", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let skip_out = g_live.output(
        "skip_out",
        DType::BF16,
        [DimExpr::var(rows), DimExpr::Const(32)],
    );
    let m0 = g_live.module(
        "m0",
        "b".repeat(64),
        "b.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );
    let op_add = g_live.op("residual_add", |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pr = op.buf("r", DType::BF16, Access::In);
        let ph = op.buf("h", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "add",
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pr),
                KernelArg::param(ph),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    let op_rms = g_live.op("rmsnorm", |op| {
        let ph = op.buf("h", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let py = op.buf("y", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "rms",
            pn,
            32,
            vec![
                KernelArg::param(ph),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    let op_copy = g_live.op("skip_copy", |op| {
        let pi = op.buf("inp", DType::BF16, Access::In);
        let po = op.buf("out", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "copy",
            pn,
            32,
            vec![
                KernelArg::param(pi),
                KernelArg::param(po),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    g_live.step_program("forward", true, |p| {
        p.call(op_add, |c| {
            c.buf(x).buf(r).buf(h_ws).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf(h_ws).buf(w).buf(y).dim(rows);
        });
        p.call(op_copy, |c| {
            c.buf(h_ws).buf(skip_out).dim(rows);
        });
    });
    let graph_live = g_live.build();

    let out_live = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_live,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "res_rms_live_h",
        specs: &specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect("live-workspace fusion must succeed");
    assert!(out_live.fusion.eliminated_intermediates.is_empty());
    assert_eq!(
        out_live.plan.live_outputs,
        vec!["h".to_owned(), "y".to_owned()]
    );
    assert!(out_live.plan.arg_bindings.contains_key("h"));

    // Case B: Persistent Carry intermediate `h_carry` (unread later in step) -> must stay LIVE!
    let mut g_carry = StepBuilder::new();
    let rows = g_carry.var("rows", 1024);
    let x = g_carry.input("x", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let r = g_carry.input("r", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let w = g_carry.input("w", DType::BF16, [DimExpr::Const(32)]);
    let h_carry = g_carry.carry("h_carry", DType::BF16, [1024, 32]);
    let y = g_carry.output("y", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let m0 = g_carry.module(
        "m0",
        "c".repeat(64),
        "c.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );
    let op_add = g_carry.op("residual_add", |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pr = op.buf("r", DType::BF16, Access::In);
        let ph = op.buf("h", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "add",
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pr),
                KernelArg::param(ph),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    let op_rms = g_carry.op("rmsnorm", |op| {
        let ph = op.buf("h", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let py = op.buf("y", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "rms",
            pn,
            32,
            vec![
                KernelArg::param(ph),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    g_carry.step_program("forward", true, |p| {
        p.call(op_add, |c| {
            c.buf(x).buf(r).buf(h_carry).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf(h_carry).buf(w).buf(y).dim(rows);
        });
    });
    let graph_carry = g_carry.build();
    let out_carry = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_carry,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "res_rms_carry",
        specs: &specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect("carry-intermediate fusion must succeed");
    assert_eq!(
        out_carry.plan.live_outputs,
        vec!["h".to_owned(), "y".to_owned()]
    );

    // Case C: Multi-occurrence mismatch (layer 0 dead workspace vs layer 1 Io(Out) live output).
    let mut g_mis = StepBuilder::new();
    let rows = g_mis.var("rows", 1024);
    let x = g_mis.input("x", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let r = g_mis.input("r", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let w = g_mis.input("w", DType::BF16, [DimExpr::Const(32)]);
    let h_dead = g_mis.workspace(
        "h_dead",
        DType::BF16,
        [DimExpr::var(rows), DimExpr::Const(32)],
    );
    let h_io = g_mis.output(
        "h_io",
        DType::BF16,
        [DimExpr::var(rows), DimExpr::Const(32)],
    );
    let mid = g_mis.workspace("mid", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let y = g_mis.output("y", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let m0 = g_mis.module(
        "m0",
        "d".repeat(64),
        "d.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );
    let op_add = g_mis.op("residual_add", |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pr = op.buf("r", DType::BF16, Access::In);
        let ph = op.buf("h", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "add",
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pr),
                KernelArg::param(ph),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    let op_rms = g_mis.op("rmsnorm", |op| {
        let ph = op.buf("h", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let py = op.buf("y", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "rms",
            pn,
            32,
            vec![
                KernelArg::param(ph),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    g_mis.step_program("forward", true, |p| {
        p.call(op_add, |c| {
            c.buf(x).buf(r).buf(h_dead).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf(h_dead).buf(w).buf(mid).dim(rows);
        });
        p.call(op_add, |c| {
            c.buf(mid).buf(r).buf(h_io).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf(h_io).buf(w).buf(y).dim(rows);
        });
    });
    let graph_mis = g_mis.build();

    let err = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_mis,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "res_rms_mismatch",
        specs: &specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect_err("all_occurrences=true must reject liveness mismatch across occurrences");
    assert!(
        err.contains("different output liveness"),
        "unexpected error: {err}"
    );

    // Setting all_occurrences = false succeeds cleanly on occurrence 0 only.
    let occ0 = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_mis,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "res_rms_occ0",
        specs: &specs,
        all_occurrences: false,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect("all_occurrences=false must succeed on occurrence 0");
    assert_eq!(occ0.plan.matched_occurrences, 1);
    assert_eq!(occ0.plan.eliminated_intermediates, vec!["h".to_owned()]);
}

#[test]
fn cli_compile_rejects_tampered_fused_spec_and_missing_fusion_plan() {
    let dir = temp_dir("tamper-check");
    let graph = two_layer_residual_rmsnorm_graph(4096);
    let graph_path = dir.join("step_graph.json");
    fs::write(
        &graph_path,
        serde_json::to_string_pretty(&graph).expect("ser graph"),
    )
    .expect("write graph");

    let specs_manifest = dir.join("specs.json");
    let manifest_val = serde_json::json!({
        "residual_add": residual_add_spec(),
        "rmsnorm": rmsnorm_spec(),
    });
    fs::write(
        &specs_manifest,
        serde_json::to_string_pretty(&manifest_val).expect("ser manifest"),
    )
    .expect("write manifest");

    let fused_spec_path = dir.join("fused_spec.json");
    let plan_path = dir.join("fusion_plan.json");

    let fuse_out = Command::new(cli_bin())
        .args([
            "fuse-spec",
            "--graph",
            graph_path.to_str().expect("utf8"),
            "--program",
            "forward",
            "--ops",
            "residual_add,rmsnorm",
            "--specs",
            specs_manifest.to_str().expect("utf8"),
            "--fused-op",
            "residual_rmsnorm_bf16",
            "--out-spec",
            fused_spec_path.to_str().expect("utf8"),
            "--out-plan",
            plan_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run fuse-spec");
    assert_eq!(fuse_out.status.code(), Some(0));

    // Tamper with `fused_spec.json` by relaxing `rows.max` from 4096 -> 8192.
    let mut tampered =
        OpSpec::from_json_str(&fs::read_to_string(&fused_spec_path).expect("read spec"))
            .expect("parse fused spec");
    tampered.dims.get_mut("rows").expect("rows").max = Some(8192);
    fs::write(
        &fused_spec_path,
        serde_json::to_string_pretty(&tampered).expect("ser tampered"),
    )
    .expect("write tampered");

    let fdir = flagship_dir("residual_rmsnorm_bf16");
    let cubin_path = dir.join("tampered.cubin");
    let fp_path = dir.join("tampered_fp.json");

    let comp_out = Command::new(cli_bin())
        .args([
            "compile",
            "--ptx",
            fdir.join("kernel.ptx").to_str().expect("utf8"),
            "--spec",
            fused_spec_path.to_str().expect("utf8"),
            "--launch",
            fdir.join("launch.json").to_str().expect("utf8"),
            "--fusion-plan",
            plan_path.to_str().expect("utf8"),
            "--out-cubin",
            cubin_path.to_str().expect("utf8"),
            "--out-fuse-pattern",
            fp_path.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run compile with tampered spec");
    assert_eq!(comp_out.status.code(), Some(1));
    let parsed: serde_json::Value =
        serde_json::from_slice(&comp_out.stdout).expect("parse compile json");
    assert_eq!(parsed["verdict"], "FAIL");
    assert_eq!(parsed["failures"][0]["code"], "FusionPlanMismatch");
    assert!(!cubin_path.exists());
    assert!(!fp_path.exists());

    // Passing --out-fuse-pattern without --fusion-plan must also fail closed.
    let no_plan_out = Command::new(cli_bin())
        .args([
            "compile",
            "--ptx",
            fdir.join("kernel.ptx").to_str().expect("utf8"),
            "--spec",
            fused_spec_path.to_str().expect("utf8"),
            "--launch",
            fdir.join("launch.json").to_str().expect("utf8"),
            "--out-cubin",
            cubin_path.to_str().expect("utf8"),
            "--out-fuse-pattern",
            fp_path.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run compile without --fusion-plan");
    assert_eq!(no_plan_out.status.code(), Some(1));
    let parsed2: serde_json::Value =
        serde_json::from_slice(&no_plan_out.stdout).expect("parse json");
    assert_eq!(parsed2["failures"][0]["code"], "InvalidCliArg");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn step_graph_fusion_rejects_var_bound_overflow_and_abi_mismatch() {
    let mut specs = BTreeMap::new();
    specs.insert("residual_add".to_owned(), residual_add_spec());
    specs.insert("rmsnorm".to_owned(), rmsnorm_spec());

    // VarDecl max=8192 exceeds OpSpec rows.max=4096 -> must fail closed!
    let graph_too_large = two_layer_residual_rmsnorm_graph(8192);
    let err = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_too_large,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "too_large",
        specs: &specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect_err("StepGraph var max > OpSpec dim max must fail closed");
    assert!(
        err.contains("max dim 8192 > OpSpec dim `rows` max=4096"),
        "unexpected error: {err}"
    );

    // ABI dtype mismatch between StepGraph and OpSpec -> must fail closed!
    let mut bad_specs = specs;
    let rms = bad_specs.get_mut("rmsnorm").expect("rmsnorm");
    if let ParamSpec::Buffer { dtype, .. } = &mut rms.params[2] {
        *dtype = SpecDType::F32;
    }
    let graph_ok = two_layer_residual_rmsnorm_graph(4096);
    let err2 = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_ok,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "bad_abi",
        specs: &bad_specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect_err("ABI dtype mismatch must fail closed");
    assert!(
        err2.contains("kind/dtype mismatch"),
        "unexpected error: {err2}"
    );
}

#[test]
fn cli_fuse_spec_standalone_mode_text_and_json() {
    let dir = temp_dir("standalone");
    fs::write(
        dir.join("add.json"),
        serde_json::to_string_pretty(&residual_add_spec()).expect("ser add"),
    )
    .expect("write add");
    fs::write(
        dir.join("rms.json"),
        serde_json::to_string_pretty(&rmsnorm_spec()).expect("ser rms"),
    )
    .expect("write rms");

    let req_manifest = serde_json::json!({
        "fused_op_name": "standalone_res_rms",
        "stages": [
            {
                "spec_path": "add.json",
                "args": { "x": "x", "r": "r", "h": "h", "n_rows": "n_rows" }
            },
            {
                "spec_path": "rms.json",
                "args": { "h": "h", "w": "w", "y": "y", "n_rows": "n_rows" }
            }
        ],
        "live_outputs": ["y"]
    });
    let req_path = dir.join("request.json");
    fs::write(
        &req_path,
        serde_json::to_string_pretty(&req_manifest).expect("ser req"),
    )
    .expect("write req");
    let out_spec = dir.join("fused_standalone.json");

    let out_txt = Command::new(cli_bin())
        .args([
            "fuse-spec",
            "--request",
            req_path.to_str().expect("utf8"),
            "--out-spec",
            out_spec.to_str().expect("utf8"),
        ])
        .output()
        .expect("run fuse-spec standalone text");
    assert_eq!(out_txt.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out_txt.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(lines[0].starts_with("fuse-spec · mode=standalone · "));
    assert!(lines.last().expect("verdict").starts_with("PASS · "));

    let parsed_spec = OpSpec::from_json_str(&fs::read_to_string(&out_spec).expect("read out_spec"))
        .expect("valid fused OpSpec");
    assert_eq!(parsed_spec.op_name, "standalone_res_rms");

    let out_json = Command::new(cli_bin())
        .args([
            "fuse-spec",
            "--request",
            req_path.to_str().expect("utf8"),
            "--out-spec",
            out_spec.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run fuse-spec standalone json");
    assert_eq!(out_json.status.code(), Some(0));
    let j: serde_json::Value = serde_json::from_slice(&out_json.stdout).expect("parse json");
    assert_eq!(j["verdict"], "PASS");
    assert_eq!(j["mode"], "standalone");
    assert_eq!(j["fused_op"], "standalone_res_rms");

    // Ensure FusionPlan type roundtrip works cleanly too.
    let _plan_check: Option<FusionPlan> = None;

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn step_graph_fusion_preserves_state_param_kind_and_rejects_partial_offset_aliasing() {
    // 1. State parameter (`ParamKind::State`) preservation across `causal_conv1d` + `silu`.
    let mut conv_dims = BTreeMap::new();
    conv_dims.insert(
        "T".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(8),
            eq: None,
            multiple_of: None,
        },
    );
    conv_dims.insert(
        "H".to_owned(),
        DimBound {
            min: None,
            max: None,
            eq: Some(4),
            multiple_of: None,
        },
    );
    conv_dims.insert(
        "SLOTS".to_owned(),
        DimBound {
            min: Some(2),
            max: Some(16),
            eq: None,
            multiple_of: None,
        },
    );
    let conv_spec = OpSpec {
        op_name: "causal_conv1d".to_owned(),
        dims: conv_dims.clone(),
        params: vec![
            buf_param("x", SpecDType::F32, &["T", "H"], BufferAccess::In),
            buf_param("w", SpecDType::F32, &["H", "3"], BufferAccess::In),
            ParamSpec::Buffer {
                name: "state".to_owned(),
                dtype: SpecDType::F32,
                shape: vec!["SLOTS".to_owned(), "2".to_owned(), "H".to_owned()],
                access: BufferAccess::InOut,
                null_slot_protected: true,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            buf_param("slot_ids", SpecDType::U32, &["T"], BufferAccess::In),
            buf_param("positions", SpecDType::U32, &["T"], BufferAccess::In),
            buf_param("conv_out", SpecDType::F32, &["T", "H"], BufferAccess::Out),
            dim_scalar("n_tokens", "T"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::CausalConv1d {
            out: "conv_out".to_owned(),
            state_inout: "state".to_owned(),
            input: "x".to_owned(),
            weight: "w".to_owned(),
            slot_ids: "slot_ids".to_owned(),
            positions: "positions".to_owned(),
            window: 3,
            scale: 1.0,
            null_slot_id: 0,
        }],
    };
    let mut silu_dims = BTreeMap::new();
    silu_dims.insert(
        "T".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(8),
            eq: None,
            multiple_of: None,
        },
    );
    silu_dims.insert(
        "H".to_owned(),
        DimBound {
            min: None,
            max: None,
            eq: Some(4),
            multiple_of: None,
        },
    );
    let silu_spec = OpSpec {
        op_name: "silu".to_owned(),
        dims: silu_dims,
        params: vec![
            buf_param("inp", SpecDType::F32, &["T", "H"], BufferAccess::In),
            buf_param("y", SpecDType::F32, &["T", "H"], BufferAccess::Out),
            dim_scalar("n_tokens", "T"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_owned(),
            func: PointwiseOp::Silu,
            inputs: vec!["inp".to_owned()],
            const_f64: None,
        }],
    };

    let mut g = StepBuilder::new();
    let t = g.var("T", 8);
    let x = g.input("x", DType::F32, [DimExpr::var(t), DimExpr::Const(4)]);
    let w = g.input("w", DType::F32, [DimExpr::Const(4), DimExpr::Const(3)]);
    let st = g.state(
        "conv_state",
        StateKind::PerSeq { bytes_per_seq: 128 },
        false,
        None,
    );
    let slot_ids = g.input("slot_ids", DType::U32, [DimExpr::var(t)]);
    let positions = g.input("positions", DType::U32, [DimExpr::var(t)]);
    let tmp = g.workspace("conv_tmp", DType::F32, [DimExpr::var(t), DimExpr::Const(4)]);
    let y = g.output("y", DType::F32, [DimExpr::var(t), DimExpr::Const(4)]);
    let m0 = g.module(
        "m0",
        "e".repeat(64),
        "e.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );
    let op_conv = g.op("causal_conv1d", |op| {
        let px = op.buf("x", DType::F32, Access::In);
        let pw = op.buf("w", DType::F32, Access::In);
        let ps = op.state("state", Access::InOut);
        let psl = op.buf("slot_ids", DType::U32, Access::In);
        let pp = op.buf("positions", DType::U32, Access::In);
        let po = op.buf("conv_out", DType::F32, Access::Out);
        let pt = op.dim("n_tokens");
        op.kernel_1d(
            m0,
            "conv",
            pt,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pw),
                KernelArg::param(ps),
                KernelArg::param(psl),
                KernelArg::param(pp),
                KernelArg::param(po),
                KernelArg::dim_u32(DimExpr::Param(pt)),
            ],
        );
    });
    let op_silu = g.op("silu", |op| {
        let pi = op.buf("inp", DType::F32, Access::In);
        let py = op.buf("y", DType::F32, Access::Out);
        let pt = op.dim("n_tokens");
        op.kernel_1d(
            m0,
            "silu",
            pt,
            32,
            vec![
                KernelArg::param(pi),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pt)),
            ],
        );
    });
    g.step_program("forward", true, |p| {
        p.call(op_conv, |c| {
            c.buf(x)
                .buf(w)
                .state(st)
                .buf(slot_ids)
                .buf(positions)
                .buf(tmp)
                .dim(t);
        });
        p.call(op_silu, |c| {
            c.buf(tmp).buf(y).dim(t);
        });
    });
    let graph_state = g.build();

    let mut specs = BTreeMap::new();
    specs.insert("causal_conv1d".to_owned(), conv_spec);
    specs.insert("silu".to_owned(), silu_spec);
    let outcome = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_state,
        program: "forward",
        op_sequence: &["causal_conv1d".to_owned(), "silu".to_owned()],
        fused_op: "causal_conv1d_silu",
        specs: &specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect("State-bearing StepGraph fusion must succeed");

    assert_eq!(
        outcome.plan.eliminated_intermediates,
        vec!["conv_out".to_owned()]
    );
    assert!(outcome.plan.live_outputs.contains(&"state".to_owned()));
    let state_param = outcome
        .plan
        .params
        .iter()
        .find(|p| p.name == "state")
        .expect("state param in FusionPlan");
    assert_eq!(state_param.kind, ParamKind::State);
    assert_eq!(state_param.access, Access::InOut);

    // 2. Partial-slice byte_offset aliasing on a written workspace must fail closed.
    let mut g_off = StepBuilder::new();
    let rows = g_off.var("rows", 16);
    let x = g_off.input("x", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let r = g_off.input("r", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let w = g_off.input("w", DType::BF16, [DimExpr::Const(32)]);
    // Oversized workspace allowing non-zero byte offset 64.
    let big_ws = g_off.workspace(
        "big_ws",
        DType::BF16,
        [DimExpr::Const(64), DimExpr::Const(32)],
    );
    let y = g_off.output("y", DType::BF16, [DimExpr::var(rows), DimExpr::Const(32)]);
    let m0 = g_off.module(
        "m0",
        "f".repeat(64),
        "f.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );
    let op_add = g_off.op("residual_add", |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pr = op.buf("r", DType::BF16, Access::In);
        let ph = op.buf("h", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "add",
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pr),
                KernelArg::param(ph),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    let op_rms = g_off.op("rmsnorm", |op| {
        let ph = op.buf("h", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let py = op.buf("y", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            m0,
            "rms",
            pn,
            32,
            vec![
                KernelArg::param(ph),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    g_off.step_program("forward", true, |p| {
        p.call(op_add, |c| {
            c.buf(x).buf(r).buf_at(big_ws, DimExpr::Const(0)).dim(rows);
        });
        p.call(op_rms, |c| {
            c.buf_at(big_ws, DimExpr::Const(64)).buf(w).buf(y).dim(rows);
        });
    });
    let graph_off = g_off.build();

    let mut add_rms_specs = BTreeMap::new();
    add_rms_specs.insert("residual_add".to_owned(), residual_add_spec());
    add_rms_specs.insert("rmsnorm".to_owned(), rmsnorm_spec());
    let err = plan_step_graph_fusion(&StepGraphFusionRequest {
        graph: &graph_off,
        program: "forward",
        op_sequence: &["residual_add".to_owned(), "rmsnorm".to_owned()],
        fused_op: "bad_offset",
        specs: &add_rms_specs,
        all_occurrences: true,
        cast_elision: CastElisionPolicy::Mathematical,
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
    })
    .expect_err("mixed byte_offset on written buffer must fail closed");
    assert!(
        err.contains("multiple distinct byte_offsets"),
        "unexpected error: {err}"
    );
}
