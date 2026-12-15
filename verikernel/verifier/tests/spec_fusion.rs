#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use verikernel::hw_numerics::f32_to_bf16_rn;
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BlockQuantFormat, BufferAccess, BufferElemInvariant, CastElisionPolicy, ConcreteInputs,
    DimBound, ErrorTolerance, FusionStage, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec,
    ParamSpec, PointwiseOp, ReduceKind, SpecDType, SpecFusionRequest, StageDimRef, TensorNode,
    ToleranceScale, ValueRange, check_fusion_eval_equivalence, fuse_op_specs,
};
use verikernel::verify::{Verdict, VerifyConfig, verify_ptx};

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn args_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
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

fn residual_add_bf16_spec() -> OpSpec {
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
        op_name: "residual_add_bf16".to_owned(),
        dims,
        params: vec![
            buf_param("x", SpecDType::Bf16, &["rows", "32"], BufferAccess::In),
            buf_param("r", SpecDType::Bf16, &["rows", "32"], BufferAccess::In),
            buf_param("out", SpecDType::Bf16, &["rows", "32"], BufferAccess::Out),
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
                out: "out".to_owned(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["sum".to_owned()],
                const_f64: None,
            },
        ],
    }
}

fn rmsnorm_bf16_spec() -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert(
        "m_rows".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(8192),
            eq: None,
            multiple_of: None,
        },
    );
    OpSpec {
        op_name: "rmsnorm_bf16".to_owned(),
        dims,
        params: vec![
            buf_param("inp", SpecDType::Bf16, &["m_rows", "32"], BufferAccess::In),
            buf_param("w", SpecDType::Bf16, &["32"], BufferAccess::In),
            buf_param("y", SpecDType::Bf16, &["m_rows", "32"], BufferAccess::Out),
            dim_scalar("n_rows", "m_rows"),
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
                input: "inp".to_owned(),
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
                inputs: vec!["inp".to_owned(), "inv_rms".to_owned()],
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

#[test]
fn fuse_residual_add_rmsnorm_elides_internal_cast_and_verifies_flagship_ptx_dual_smt() {
    let req = SpecFusionRequest {
        fused_op_name: "residual_rmsnorm_bf16".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: rmsnorm_bf16_spec(),
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };

    let fusion = fuse_op_specs(&req).expect("residual_add + rmsnorm fusion must succeed");
    assert_eq!(fusion.eliminated_intermediates, vec!["h".to_owned()]);
    assert_eq!(fusion.elided_casts.len(), 1);

    // Dim bounds intersected: min = max(1,1) = 1, max = min(4096, 8192) = 4096.
    assert_eq!(fusion.spec.dims.len(), 1);
    let rows_bound = fusion.spec.dims.get("rows").expect("canonical dim `rows`");
    assert_eq!(rows_bound.min, Some(1));
    assert_eq!(rows_bound.max, Some(4096));

    // Only root output `y` retains `CastBf16`; internal `h` cast was pruned cleanly.
    let cast_count = fusion
        .spec
        .math
        .iter()
        .filter(|n| {
            matches!(
                n,
                TensorNode::Pointwise {
                    func: PointwiseOp::CastBf16,
                    ..
                }
            )
        })
        .count();
    assert_eq!(cast_count, 1);

    // Bit-exact f64 equivalence against sequential mathematical evaluation.
    let rows = 3usize;
    let x_vals: Vec<f32> = (0..rows * 32).map(|i| ((i as f32) * 0.125) - 2.0).collect();
    let r_vals: Vec<f32> = (0..rows * 32)
        .map(|i| ((i as f32) * -0.0625) + 0.5)
        .collect();
    let w_vals: Vec<f32> = (0..32).map(|i| 0.75 + (i as f32) * 0.03125).collect();
    let mut inputs = ConcreteInputs::default();
    inputs.dims.insert("rows".to_owned(), rows);
    inputs
        .raw_buffers
        .insert("x".to_owned(), bf16_bytes(&x_vals));
    inputs
        .raw_buffers
        .insert("r".to_owned(), bf16_bytes(&r_vals));
    inputs
        .raw_buffers
        .insert("w".to_owned(), bf16_bytes(&w_vals));
    inputs.scalars_u64.insert("n_rows".to_owned(), rows as u64);

    check_fusion_eval_equivalence(&req, &fusion, &inputs, 0.0, 0.0)
        .expect("fused spec must match sequential mathematical evaluation bit-for-bit");

    // End-to-end Dual-SMT (Z3 AND CVC5) verification of real flagship PTX against the
    // machine-derived fused OpSpec!
    let fdir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/flagship/residual_rmsnorm_bf16");
    let ptx = std::fs::read_to_string(fdir.join("kernel.ptx")).expect("read flagship ptx");
    let launch_raw =
        std::fs::read_to_string(fdir.join("launch.json")).expect("read flagship launch");
    let launch = LaunchBinding::from_json_str(&launch_raw).expect("parse flagship launch");
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let report = verify_ptx(&ptx, &fusion.spec, &launch, &cfg);
    assert_eq!(
        report.verdict,
        Verdict::Pass,
        "flagship residual_rmsnorm_bf16 PTX must pass all 5 domains under Dual-SMT against machine-fused spec:\n{:#?}",
        report.failures
    );
}

#[test]
fn fuse_preserves_live_intermediate_with_root_cast_while_wiring_precast_internally() {
    let req = SpecFusionRequest {
        fused_op_name: "residual_rmsnorm_dual_out".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: rmsnorm_bf16_spec(),
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["h".to_owned(), "y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };

    let fusion = fuse_op_specs(&req).expect("dual-output fusion must succeed");
    assert!(fusion.eliminated_intermediates.is_empty());
    assert_eq!(fusion.elided_casts.len(), 1);

    // Both `h` and `y` must be `Out` buffers with root `CastBf16`, and `mean_sq` must read the
    // pre-cast SSA sum rather than `h` (so `CastBf16` is NEVER an interior depth > 0 node).
    let mean_sq_input = fusion
        .spec
        .math
        .iter()
        .find_map(|n| match n {
            TensorNode::Reduce {
                input,
                kind: ReduceKind::MeanSq,
                ..
            } => Some(input.as_str()),
            _ => None,
        })
        .expect("mean_sq node");
    assert_ne!(
        mean_sq_input, "h",
        "internal consumer must wire to pre-cast mathematical sum, not post-cast `h`"
    );

    let rows = 2usize;
    let x_vals: Vec<f32> = (0..rows * 32).map(|i| 0.5 + (i as f32) * 0.05).collect();
    let r_vals: Vec<f32> = (0..rows * 32).map(|i| -0.25 + (i as f32) * 0.02).collect();
    let w_vals: Vec<f32> = vec![1.25; 32];
    let mut inputs = ConcreteInputs::default();
    inputs.dims.insert("rows".to_owned(), rows);
    inputs
        .raw_buffers
        .insert("x".to_owned(), bf16_bytes(&x_vals));
    inputs
        .raw_buffers
        .insert("r".to_owned(), bf16_bytes(&r_vals));
    inputs
        .raw_buffers
        .insert("w".to_owned(), bf16_bytes(&w_vals));
    inputs.scalars_u64.insert("n_rows".to_owned(), rows as u64);

    check_fusion_eval_equivalence(&req, &fusion, &inputs, 0.0, 0.0)
        .expect("dual-output fusion must match sequential evaluation bit-for-bit");
}

#[test]
fn fuse_three_stage_gemm_swiglu_dag_with_shared_input_and_dim_aliases() {
    let make_gemm = |op_name: &str, m_dim: &str, k_dim: &str, n_dim: &str| {
        let mut dims = BTreeMap::new();
        dims.insert(
            m_dim.to_owned(),
            DimBound {
                min: Some(1),
                max: Some(128),
                eq: None,
                multiple_of: Some(2),
            },
        );
        dims.insert(
            k_dim.to_owned(),
            DimBound {
                min: None,
                max: None,
                eq: Some(8),
                multiple_of: None,
            },
        );
        dims.insert(
            n_dim.to_owned(),
            DimBound {
                min: Some(4),
                max: Some(64),
                eq: None,
                multiple_of: Some(4),
            },
        );
        OpSpec {
            op_name: op_name.to_owned(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &[m_dim, k_dim], BufferAccess::In),
                buf_param("b", SpecDType::F32, &[n_dim, k_dim], BufferAccess::In),
                buf_param("c", SpecDType::F32, &[m_dim, n_dim], BufferAccess::Out),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::Contract {
                out: "c".to_owned(),
                lhs: "a".to_owned(),
                rhs: "b".to_owned(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            }],
        }
    };

    let mut swiglu_dims = BTreeMap::new();
    swiglu_dims.insert(
        "rows".to_owned(),
        DimBound {
            min: Some(2),
            max: Some(64),
            eq: None,
            multiple_of: Some(3),
        },
    );
    swiglu_dims.insert(
        "cols".to_owned(),
        DimBound {
            min: Some(4),
            max: Some(32),
            eq: None,
            multiple_of: Some(2),
        },
    );
    let swiglu = OpSpec {
        op_name: "swiglu".to_owned(),
        dims: swiglu_dims,
        params: vec![
            buf_param("g", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
            buf_param("u", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
            buf_param("out", SpecDType::F32, &["rows", "cols"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Pointwise {
                out: "act".to_owned(),
                func: PointwiseOp::Silu,
                inputs: vec!["g".to_owned()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "out".to_owned(),
                func: PointwiseOp::Mul,
                inputs: vec!["act".to_owned(), "u".to_owned()],
                const_f64: None,
            },
        ],
    };

    let mut dim_aliases = BTreeMap::new();
    dim_aliases.insert(
        "M".to_owned(),
        vec![StageDimRef {
            stage: 0,
            dim: "m0".to_owned(),
        }],
    );

    let req = SpecFusionRequest {
        fused_op_name: "fused_gate_up_swiglu".to_owned(),
        stages: vec![
            FusionStage {
                spec: make_gemm("gate_proj", "m0", "k0", "n0"),
                args: args_map(&[("a", "x"), ("b", "w_gate"), ("c", "gate")]),
            },
            FusionStage {
                spec: make_gemm("up_proj", "m1", "k1", "n1"),
                args: args_map(&[("a", "x"), ("b", "w_up"), ("c", "up")]),
            },
            FusionStage {
                spec: swiglu,
                args: args_map(&[("g", "gate"), ("u", "up"), ("out", "y")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases,
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };

    let fusion = fuse_op_specs(&req).expect("3-stage DAG fusion must succeed");
    assert_eq!(
        fusion.eliminated_intermediates,
        vec!["gate".to_owned(), "up".to_owned()]
    );
    // M bound = intersection of [1,128] mult 2 and [2,64] mult 3 -> [2,64] mult lcm(2,3)=6!
    let m_b = fusion.spec.dims.get("M").expect("canonical dim M");
    assert_eq!(m_b.min, Some(2));
    assert_eq!(m_b.max, Some(64));
    assert_eq!(m_b.multiple_of, Some(6));

    // Evaluate concrete equivalence at M=6, K=8, N=4.
    let m = 6usize;
    let k = 8usize;
    let n = 4usize;
    let x: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.05 - 0.5).collect();
    let wg: Vec<f32> = (0..n * k).map(|i| (i as f32) * 0.03 - 0.2).collect();
    let wu: Vec<f32> = (0..n * k).map(|i| (i as f32) * -0.02 + 0.4).collect();
    let mut inputs = ConcreteInputs::default();
    inputs.dims.insert("M".to_owned(), m);
    inputs.dims.insert("k0".to_owned(), k);
    inputs.dims.insert("n0".to_owned(), n);
    inputs.raw_buffers.insert("x".to_owned(), f32_bytes(&x));
    inputs
        .raw_buffers
        .insert("w_gate".to_owned(), f32_bytes(&wg));
    inputs.raw_buffers.insert("w_up".to_owned(), f32_bytes(&wu));

    check_fusion_eval_equivalence(&req, &fusion, &inputs, 0.0, 0.0)
        .expect("3-stage DAG fusion must match sequential evaluation bit-for-bit");
}

#[test]
fn fuse_inout_repeated_mutation_and_dead_inout_demotion_to_in() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(1024),
            eq: None,
            multiple_of: None,
        },
    );
    let add_inplace = OpSpec {
        op_name: "add_inplace".to_owned(),
        dims: dims.clone(),
        params: vec![
            buf_param("acc", SpecDType::F32, &["N"], BufferAccess::InOut),
            buf_param("delta", SpecDType::F32, &["N"], BufferAccess::In),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "acc".to_owned(),
            func: PointwiseOp::Add,
            inputs: vec!["acc".to_owned(), "delta".to_owned()],
            const_f64: None,
        }],
    };
    let scale_inplace = OpSpec {
        op_name: "scale_inplace".to_owned(),
        dims: dims.clone(),
        params: vec![
            buf_param("acc", SpecDType::F32, &["N"], BufferAccess::InOut),
            buf_param("w", SpecDType::F32, &["N"], BufferAccess::In),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "acc".to_owned(),
            func: PointwiseOp::Mul,
            inputs: vec!["acc".to_owned(), "w".to_owned()],
            const_f64: None,
        }],
    };
    let copy_out = OpSpec {
        op_name: "silu_out".to_owned(),
        dims,
        params: vec![
            buf_param("x", SpecDType::F32, &["N"], BufferAccess::In),
            buf_param("y", SpecDType::F32, &["N"], BufferAccess::Out),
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
            inputs: vec!["x".to_owned()],
            const_f64: None,
        }],
    };

    // Case A: Repeated InOut mutation on live `r`.
    let req_live = SpecFusionRequest {
        fused_op_name: "add_scale_inplace".to_owned(),
        stages: vec![
            FusionStage {
                spec: add_inplace.clone(),
                args: args_map(&[("acc", "r"), ("delta", "x")]),
            },
            FusionStage {
                spec: scale_inplace,
                args: args_map(&[("acc", "r"), ("w", "w")]),
            },
        ],
        live_outputs: vec!["r".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };
    let res_live = fuse_op_specs(&req_live).expect("repeated InOut fusion must succeed");
    assert!(matches!(
        res_live.spec.params[0],
        ParamSpec::Buffer {
            ref name,
            access: BufferAccess::InOut,
            ..
        } if name == "r"
    ));

    let mut inputs = ConcreteInputs::default();
    inputs.dims.insert("N".to_owned(), 4);
    inputs
        .raw_buffers
        .insert("r".to_owned(), f32_bytes(&[1.0, -2.0, 3.5, 0.25]));
    inputs
        .raw_buffers
        .insert("x".to_owned(), f32_bytes(&[0.5, 1.5, -1.0, 2.0]));
    inputs
        .raw_buffers
        .insert("w".to_owned(), f32_bytes(&[2.0, 0.5, -1.0, 4.0]));
    check_fusion_eval_equivalence(&req_live, &res_live, &inputs, 0.0, 0.0)
        .expect("repeated InOut fusion must evaluate identically");

    // Case B: `r` mutated in-place by stage 0, read by stage 1, NOT in live_outputs ->
    // `r` demotes cleanly to pure `In` in fused op!
    let req_demote = SpecFusionRequest {
        fused_op_name: "add_silu_no_writeback".to_owned(),
        stages: vec![
            FusionStage {
                spec: add_inplace,
                args: args_map(&[("acc", "r"), ("delta", "x")]),
            },
            FusionStage {
                spec: copy_out,
                args: args_map(&[("x", "r"), ("y", "y")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };
    let res_demote = fuse_op_specs(&req_demote).expect("dead InOut demotion must succeed");
    assert!(matches!(
        res_demote.spec.params[0],
        ParamSpec::Buffer {
            ref name,
            access: BufferAccess::In,
            ..
        } if name == "r"
    ));
    check_fusion_eval_equivalence(&req_demote, &res_demote, &inputs, 0.0, 0.0)
        .expect("dead InOut demotion must evaluate identically");
}

#[test]
fn fuse_preserves_explicit_quantize_dequant_pipeline() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "M".to_owned(),
        DimBound {
            min: None,
            max: None,
            eq: Some(2),
            multiple_of: None,
        },
    );
    dims.insert(
        "K".to_owned(),
        DimBound {
            min: None,
            max: None,
            eq: Some(32),
            multiple_of: Some(32),
        },
    );
    let quant_stage = OpSpec {
        op_name: "quantize_mxfp8".to_owned(),
        dims: dims.clone(),
        params: vec![
            buf_param("x", SpecDType::F32, &["M", "K"], BufferAccess::In),
            buf_param("codes", SpecDType::E4m3, &["M", "K"], BufferAccess::Out),
            buf_param(
                "scales",
                SpecDType::Ue8m0,
                &["M", "K / 32"],
                BufferAccess::Out,
            ),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Quantize {
            out_codes: "codes".to_owned(),
            out_scales: "scales".to_owned(),
            out_tensor_scale: None,
            input: "x".to_owned(),
            format: BlockQuantFormat::Mxfp8Ue8m0B32,
        }],
    };
    let dequant_stage = OpSpec {
        op_name: "dequant_mxfp8".to_owned(),
        dims,
        params: vec![
            buf_param("codes", SpecDType::E4m3, &["M", "K"], BufferAccess::In),
            buf_param(
                "scales",
                SpecDType::Ue8m0,
                &["M", "K / 32"],
                BufferAccess::In,
            ),
            buf_param("y", SpecDType::F32, &["M", "K"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Dequant {
            out: "y".to_owned(),
            codes: "codes".to_owned(),
            scales: "scales".to_owned(),
            format: BlockQuantFormat::Mxfp8Ue8m0B32,
            tensor_scale: None,
        }],
    };

    let req = SpecFusionRequest {
        fused_op_name: "quant_dequant_mxfp8".to_owned(),
        stages: vec![
            FusionStage {
                spec: quant_stage,
                args: args_map(&[("x", "x"), ("codes", "q_codes"), ("scales", "q_scales")]),
            },
            FusionStage {
                spec: dequant_stage,
                args: args_map(&[("codes", "q_codes"), ("scales", "q_scales"), ("y", "y")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };

    let fusion = fuse_op_specs(&req).expect("quantize + dequant fusion must succeed");
    assert_eq!(
        fusion.eliminated_intermediates,
        vec!["q_codes".to_owned(), "q_scales".to_owned()]
    );
    assert!(fusion.elided_casts.is_empty());
    assert!(
        fusion
            .spec
            .math
            .iter()
            .any(|n| matches!(n, TensorNode::Quantize { .. })),
        "explicit Quantize node must never be silently stripped"
    );

    let x_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect();
    let mut inputs = ConcreteInputs::default();
    inputs.dims.insert("M".to_owned(), 2);
    inputs.dims.insert("K".to_owned(), 32);
    inputs
        .raw_buffers
        .insert("x".to_owned(), f32_bytes(&x_vals));
    check_fusion_eval_equivalence(&req, &fusion, &inputs, 0.0, 0.0)
        .expect("quantize + dequant fusion must match sequential evaluation bit-for-bit");
}

#[test]
fn fuse_exact_bitwise_never_elides_cast_and_preserve_policy_keeps_casts() {
    let mut s0 = residual_add_bf16_spec();
    s0.numerics.mode = NumericsMode::ExactBitwise;
    let mut s1 = rmsnorm_bf16_spec();
    s1.numerics.mode = NumericsMode::ExactBitwise;

    let req_bw = SpecFusionRequest {
        fused_op_name: "bitwise_pair".to_owned(),
        stages: vec![
            FusionStage {
                spec: s0,
                args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: s1,
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };
    let res_bw = fuse_op_specs(&req_bw).expect("ExactBitwise fusion must succeed");
    assert_eq!(res_bw.spec.numerics.mode, NumericsMode::ExactBitwise);
    assert!(res_bw.elided_casts.is_empty());
    let cast_count = res_bw
        .spec
        .math
        .iter()
        .filter(|n| {
            matches!(
                n,
                TensorNode::Pointwise {
                    func: PointwiseOp::CastBf16,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        cast_count, 2,
        "ExactBitwise must preserve intermediate CastBf16"
    );

    // Explicit CastElisionPolicy::Preserve on ExactAlgebraic also preserves intermediate cast.
    let req_preserve = SpecFusionRequest {
        fused_op_name: "preserve_cast_pair".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: rmsnorm_bf16_spec(),
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Preserve,
    };
    let res_preserve = fuse_op_specs(&req_preserve).expect("Preserve fusion must succeed");
    assert!(res_preserve.elided_casts.is_empty());
    let cast_count_p = res_preserve
        .spec
        .math
        .iter()
        .filter(|n| {
            matches!(
                n,
                TensorNode::Pointwise {
                    func: PointwiseOp::CastBf16,
                    ..
                }
            )
        })
        .count();
    assert_eq!(cast_count_p, 2);
}

#[test]
fn fuse_propagates_value_ranges_elem_invariants_null_slot_and_tolerances() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(64),
            eq: None,
            multiple_of: None,
        },
    );
    let tol_s0 = ErrorTolerance {
        abs_tol: 1e-4,
        rel_tol: 1e-3,
        scale: ToleranceScale::Exact,
    };
    let tol_override = ErrorTolerance {
        abs_tol: 5e-4,
        rel_tol: 2e-3,
        scale: ToleranceScale::Magnitude,
    };

    let s0 = OpSpec {
        op_name: "s0".to_owned(),
        dims: dims.clone(),
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_owned(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::In,
                null_slot_protected: true,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -10.0,
                    max: 10.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "idx".to_owned(),
                dtype: SpecDType::U32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::UniqueExcept { value: 0 }),
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "h".to_owned(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::Out,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: Some(tol_s0),
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F16,
            require_finite: false,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "h".to_owned(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_owned()],
            const_f64: Some(2.0),
        }],
    };
    let s1 = OpSpec {
        op_name: "s1".to_owned(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "x".to_owned(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 20.0,
                }),
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "h".to_owned(),
                dtype: SpecDType::F32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: None,
                value_range: None,
                tolerance: None,
            },
            ParamSpec::Buffer {
                name: "idx".to_owned(),
                dtype: SpecDType::U32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::UniqueExcept { value: 1 }),
                value_range: None,
                tolerance: None,
            },
            buf_param("y", SpecDType::F32, &["N"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_owned(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_owned(), "h".to_owned()],
            const_f64: None,
        }],
    };

    let mut output_tolerances = BTreeMap::new();
    output_tolerances.insert("y".to_owned(), tol_override);

    let req = SpecFusionRequest {
        fused_op_name: "precond_test".to_owned(),
        stages: vec![
            FusionStage {
                spec: s0,
                args: args_map(&[("x", "x"), ("idx", "idx"), ("h", "h")]),
            },
            FusionStage {
                spec: s1,
                args: args_map(&[("x", "x"), ("h", "h"), ("idx", "idx"), ("y", "y")]),
            },
        ],
        live_outputs: vec!["h".to_owned(), "y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances,
        cast_elision: CastElisionPolicy::Mathematical,
    };

    let res = fuse_op_specs(&req).expect("precondition fusion must succeed");
    assert_eq!(res.spec.numerics.min_acc_dtype, SpecDType::F32);
    assert!(res.spec.numerics.require_finite);
    assert_eq!(res.spec.effective_tolerance("h"), Some(tol_s0));
    assert_eq!(res.spec.effective_tolerance("y"), Some(tol_override));

    // x: intersected value_range [-4, 10], null_slot_protected = true
    let x_param = res
        .spec
        .params
        .iter()
        .find(|p| p.name() == "x")
        .expect("param x");
    match x_param {
        ParamSpec::Buffer {
            null_slot_protected,
            value_range,
            ..
        } => {
            assert!(*null_slot_protected);
            assert_eq!(
                *value_range,
                Some(ValueRange {
                    min: -4.0,
                    max: 10.0
                })
            );
        }
        ParamSpec::Scalar { .. } => panic!("expected buffer"),
    }

    // idx: UniqueExcept(0) && UniqueExcept(1) -> Unique!
    assert_eq!(
        res.spec.effective_elem_invariant("idx"),
        Some(BufferElemInvariant::Unique)
    );
}

#[test]
fn fuse_stateful_causal_conv1d_with_silu_epilogue_and_rejects_dead_state() {
    let mut dims = BTreeMap::new();
    dims.insert(
        "T".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(8),
            eq: None,
            multiple_of: None,
        },
    );
    dims.insert(
        "H".to_owned(),
        DimBound {
            min: None,
            max: None,
            eq: Some(4),
            multiple_of: None,
        },
    );
    dims.insert(
        "SLOTS".to_owned(),
        DimBound {
            min: Some(2),
            max: Some(16),
            eq: None,
            multiple_of: None,
        },
    );

    let conv = OpSpec {
        op_name: "causal_conv1d".to_owned(),
        dims: dims.clone(),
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
            buf_param("y", SpecDType::F32, &["T", "H"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::CausalConv1d {
            out: "y".to_owned(),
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
    let silu = OpSpec {
        op_name: "silu".to_owned(),
        dims: silu_dims,
        params: vec![
            buf_param("x", SpecDType::F32, &["T", "H"], BufferAccess::In),
            buf_param("out", SpecDType::F32, &["T", "H"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_owned(),
            func: PointwiseOp::Silu,
            inputs: vec!["x".to_owned()],
            const_f64: None,
        }],
    };

    // Valid fusion with `state` and `out` in live_outputs.
    let req_ok = SpecFusionRequest {
        fused_op_name: "causal_conv1d_silu".to_owned(),
        stages: vec![
            FusionStage {
                spec: conv.clone(),
                args: args_map(&[
                    ("x", "x"),
                    ("w", "w"),
                    ("state", "state"),
                    ("slot_ids", "slot_ids"),
                    ("positions", "positions"),
                    ("y", "conv_y"),
                ]),
            },
            FusionStage {
                spec: silu.clone(),
                args: args_map(&[("x", "conv_y"), ("out", "out")]),
            },
        ],
        live_outputs: vec!["state".to_owned(), "out".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    };
    let res_ok = fuse_op_specs(&req_ok).expect("CausalConv1d + SiLU fusion must succeed");
    assert_eq!(res_ok.eliminated_intermediates, vec!["conv_y".to_owned()]);

    let mut inputs = ConcreteInputs::default();
    inputs.dims.insert("T".to_owned(), 2);
    inputs.dims.insert("H".to_owned(), 4);
    inputs.dims.insert("SLOTS".to_owned(), 3);
    inputs.raw_buffers.insert(
        "x".to_owned(),
        f32_bytes(&[1.0, 2.0, -1.0, 0.5, 0.25, -0.5, 1.5, 0.0]),
    );
    inputs.raw_buffers.insert(
        "w".to_owned(),
        f32_bytes(&[0.5, 0.25, 1.0, 0.2, 0.4, 0.6, 0.1, 0.3, 0.9, 0.7, 0.2, 0.8]),
    );
    inputs
        .raw_buffers
        .insert("state".to_owned(), f32_bytes(&[0.25f32; 3 * 2 * 4]));
    inputs
        .raw_buffers
        .insert("slot_ids".to_owned(), u32_bytes(&[1, 2]));
    inputs
        .raw_buffers
        .insert("positions".to_owned(), u32_bytes(&[0, 0]));
    check_fusion_eval_equivalence(&req_ok, &res_ok, &inputs, 0.0, 0.0)
        .expect("CausalConv1d + SiLU fusion must match sequential evaluation bit-for-bit");

    // Dropping `state` from live_outputs must fail closed.
    let mut req_bad = req_ok;
    req_bad.live_outputs = vec!["out".to_owned()];
    let err = fuse_op_specs(&req_bad).expect_err("dropping CausalConv1d state_inout must fail");
    assert!(
        err.to_string().contains("CausalConv1d state_inout"),
        "unexpected error: {err}"
    );
}

#[test]
fn fuse_rejects_invalid_requests_fail_closed() {
    // 1. Fewer than 2 stages.
    let err = fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "one".to_owned(),
        stages: vec![FusionStage {
            spec: residual_add_bf16_spec(),
            args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
        }],
        live_outputs: vec!["h".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    })
    .expect_err("single stage must fail");
    assert!(err.to_string().contains("at least 2 stages"));

    // 2. Dtype mismatch across internal edge.
    let mut bad_rms = rmsnorm_bf16_spec();
    if let ParamSpec::Buffer { dtype, .. } = &mut bad_rms.params[0] {
        *dtype = SpecDType::F32;
    }
    let err = fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "bad_dtype".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: bad_rms,
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    })
    .expect_err("dtype mismatch must fail");
    assert!(err.to_string().contains("dtype mismatch"));

    // 3. Unsatisfiable intersected dim bounds (min > max).
    let mut high_min_rms = rmsnorm_bf16_spec();
    high_min_rms.dims.get_mut("m_rows").expect("m_rows").min = Some(5000);
    let err = fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "bad_dims".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[("x", "x"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: high_min_rms,
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    })
    .expect_err("unsatisfiable dim intersection must fail");
    assert!(err.to_string().contains("empty intersected range"));

    // 4. Disconnected dead stage (does not contribute to any live_output).
    let err = fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "dead_stage".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[
                    ("x", "x"),
                    ("r", "r"),
                    ("out", "h_unused"),
                    ("n_rows", "n_rows"),
                ]),
            },
            FusionStage {
                spec: rmsnorm_bf16_spec(),
                args: args_map(&[("inp", "z"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    })
    .expect_err("disconnected dead stage must fail");
    assert!(err.to_string().contains("does not contribute"));

    // 5. Intra-stage writable buffer aliasing (`out` aliased to `x`).
    let err = fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "intra_alias".to_owned(),
        stages: vec![
            FusionStage {
                spec: residual_add_bf16_spec(),
                args: args_map(&[("x", "h"), ("r", "r"), ("out", "h"), ("n_rows", "n_rows")]),
            },
            FusionStage {
                spec: rmsnorm_bf16_spec(),
                args: args_map(&[("inp", "h"), ("w", "w"), ("y", "y"), ("n_rows", "n_rows")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    })
    .expect_err("intra-stage writable alias must fail");
    assert!(err.to_string().contains("aliases writable logical buffer"));

    // 6. Consumer requires elem_invariant on an intermediate produced by an earlier stage.
    let mut dims = BTreeMap::new();
    dims.insert(
        "N".to_owned(),
        DimBound {
            min: Some(1),
            max: Some(16),
            eq: None,
            multiple_of: None,
        },
    );
    let prod_u32 = OpSpec {
        op_name: "prod_u32".to_owned(),
        dims: dims.clone(),
        params: vec![
            buf_param("a", SpecDType::U32, &["N"], BufferAccess::In),
            buf_param("idx", SpecDType::U32, &["N"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactBitwise,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "idx".to_owned(),
            func: PointwiseOp::Add,
            inputs: vec!["a".to_owned(), "a".to_owned()],
            const_f64: None,
        }],
    };
    let cons_u32 = OpSpec {
        op_name: "cons_u32".to_owned(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "idx".to_owned(),
                dtype: SpecDType::U32,
                shape: vec!["N".to_owned()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::Unique),
                value_range: None,
                tolerance: None,
            },
            buf_param("y", SpecDType::U32, &["N"], BufferAccess::Out),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactBitwise,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_owned(),
            func: PointwiseOp::Add,
            inputs: vec!["idx".to_owned(), "idx".to_owned()],
            const_f64: None,
        }],
    };
    let err = fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "bad_inv".to_owned(),
        stages: vec![
            FusionStage {
                spec: prod_u32,
                args: args_map(&[("a", "a"), ("idx", "mid_idx")]),
            },
            FusionStage {
                spec: cons_u32,
                args: args_map(&[("idx", "mid_idx"), ("y", "y")]),
            },
        ],
        live_outputs: vec!["y".to_owned()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Mathematical,
    })
    .expect_err("elem_invariant on computed intermediate must fail closed");
    assert!(err.to_string().contains("elem_invariant"));
}
