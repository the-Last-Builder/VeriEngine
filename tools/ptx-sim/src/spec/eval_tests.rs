//! Unit tests for the pure mathematical `OpSpec` N-D reference evaluator.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

#[cfg(test)]
mod tests {
    use super::super::eval::decode_buffer_f64;
    use super::super::*;
    use crate::hw_numerics::{
        bf16_to_f32, erf_f64, f32_to_bf16_rn, f32_to_e2m1_rn_satfinite, f32_to_ue4m3_rn_sat,
        ue8m0_to_f32,
    };
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_rn(v).to_le_bytes())
            .collect()
    }

    fn u32_bytes(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn buf_param(name: &str, dtype: SpecDType, shape: &[&str], access: BufferAccess) -> ParamSpec {
        ParamSpec::Buffer {
            name: name.to_string(),
            dtype,
            shape: shape.iter().map(|s| (*s).to_string()).collect(),
            access,
            null_slot_protected: false,
            elem_invariant: None,
            value_range: None,
            tolerance: None,
        }
    }

    fn default_numerics() -> NumericsPolicy {
        NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        }
    }

    #[test]
    fn shape_dim_expr_parse_validate_and_eval() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                min: Some(32),
                max: None,
                eq: None,
                multiple_of: Some(32),
            },
        );
        dims.insert(
            "Q".into(),
            DimBound {
                eq: Some(128),
                ..Default::default()
            },
        );
        dims.insert(
            "KV".into(),
            DimBound {
                eq: Some(32),
                ..Default::default()
            },
        );

        let e_qkv = ShapeDimExpr::parse("Q + 2 * KV").expect("parse Q + 2 * KV");
        assert_eq!(
            e_qkv,
            ShapeDimExpr::Add(vec![
                ShapeDimExpr::Sym("Q".into()),
                ShapeDimExpr::Mul(
                    Box::new(ShapeDimExpr::Const(2)),
                    Box::new(ShapeDimExpr::Sym("KV".into())),
                ),
            ])
        );
        e_qkv.validate(&dims, false).expect("valid Q + 2 * KV");

        let e_cdiv = ShapeDimExpr::parse("cdiv(K + 15, 16)").expect("parse cdiv(K + 15, 16)");
        assert_eq!(
            e_cdiv,
            ShapeDimExpr::CeilDiv(
                Box::new(ShapeDimExpr::Add(vec![
                    ShapeDimExpr::Sym("K".into()),
                    ShapeDimExpr::Const(15),
                ])),
                16,
            )
        );
        e_cdiv.validate(&dims, false).expect("valid cdiv");

        let e_div = ShapeDimExpr::parse("K / 16").expect("parse K / 16");
        assert_eq!(
            e_div,
            ShapeDimExpr::DivConst {
                sym: "K".into(),
                divisor: 16
            }
        );
        e_div
            .validate(&dims, false)
            .expect("K multiple_of 32 is divisible by 16");

        // DivConst rejected when neither eq nor multiple_of is divisible by divisor.
        let bad_div = ShapeDimExpr::parse("K / 64").expect("parse K / 64");
        assert!(bad_div.validate(&dims, false).is_err());
        let bad_m_div = ShapeDimExpr::parse("M / 2").expect("parse M / 2");
        assert!(bad_m_div.validate(&dims, false).is_err());

        // Zero handling via allow_zero.
        let z = ShapeDimExpr::parse("0").expect("parse 0");
        assert!(z.validate(&dims, false).is_err());
        assert!(z.validate(&dims, true).is_ok());

        let mut syms = BTreeSet::new();
        e_qkv.referenced_syms(&mut syms);
        assert_eq!(
            syms.into_iter().collect::<Vec<_>>(),
            vec!["KV".to_string(), "Q".to_string()]
        );

        let mut concrete = BTreeMap::new();
        concrete.insert("M".into(), 130);
        concrete.insert("K".into(), 64);
        concrete.insert("Q".into(), 128);
        concrete.insert("KV".into(), 32);
        assert_eq!(e_qkv.eval(&concrete).expect("eval qkv"), 192);
        assert_eq!(e_cdiv.eval(&concrete).expect("eval cdiv"), 5);
        assert_eq!(e_div.eval(&concrete).expect("eval div"), 4);
        assert_eq!(
            ShapeDimExpr::parse("cdiv(M, 128)")
                .expect("parse cdiv(M, 128)")
                .eval(&concrete)
                .expect("eval cdiv(M, 128)"),
            2
        );
    }

    #[test]
    fn all_corpus_specs_validate_and_roundtrip() {
        let corpus_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("corpus");
        let mut spec_paths = Vec::new();
        for sub in ["sota_sm90a", "sota_sm120a"] {
            let dir = corpus_root.join(sub);
            for entry in std::fs::read_dir(&dir).expect("read corpus subdir") {
                let path = entry.expect("dir entry").path().join("spec.json");
                if path.is_file() {
                    spec_paths.push(path);
                }
            }
        }
        spec_paths.sort();
        assert_eq!(
            spec_paths.len(),
            4,
            "expected all 4 certified flagship corpus spec.json files (2 sm_90a + 2 sm_120a)"
        );

        for path in &spec_paths {
            let raw = std::fs::read_to_string(path).expect("read spec.json");
            let spec = OpSpec::from_json_str(&raw)
                .unwrap_or_else(|e| panic!("failed to validate {}: {e}", path.display()));
            let serialized = serde_json::to_string_pretty(&spec).expect("serialize OpSpec");
            let reparsed = OpSpec::from_json_str(&serialized)
                .unwrap_or_else(|e| panic!("failed to round-trip {}: {e}", path.display()));
            assert_eq!(spec, reparsed, "round-trip mismatch for {}", path.display());
        }
    }

    #[test]
    fn legacy_residual_rmsnorm_broadcasts_rows_along_axis0_even_when_rows_eq_cols() {
        let raw = r#"{
  "op_name": "residual_rmsnorm_bf16",
  "dims": { "rows": { "min": 1, "max": 4096 } },
  "params": [
    { "kind": "buffer", "name": "x", "dtype": "bf16", "shape": ["rows", "32"], "access": "in" },
    { "kind": "buffer", "name": "r", "dtype": "bf16", "shape": ["rows", "32"], "access": "in" },
    { "kind": "buffer", "name": "w", "dtype": "bf16", "shape": ["32"], "access": "in" },
    { "kind": "buffer", "name": "y", "dtype": "bf16", "shape": ["rows", "32"], "access": "out" },
    { "kind": "scalar", "name": "n_rows", "dtype": "u32", "binds_dim": "rows", "positive": true }
  ],
  "numerics": { "mode": "exact_algebraic", "min_acc_dtype": "f32", "require_finite": true },
  "math": [
    { "op": "pointwise", "out": "h", "func": "add", "inputs": ["x", "r"] },
    { "op": "reduce", "out": "var", "input": "h", "kind": "mean_sq", "eps": 9.999999974752427e-7 },
    { "op": "pointwise", "out": "inv_rms", "func": "rsqrt", "inputs": ["var"] },
    { "op": "pointwise", "out": "norm", "func": "mul", "inputs": ["h", "inv_rms"] },
    { "op": "pointwise", "out": "scaled", "func": "mul", "inputs": ["norm", "w"] },
    { "op": "pointwise", "out": "y", "func": "cast_bf16", "inputs": ["scaled"] }
  ]
}"#;
        let spec = OpSpec::from_json_str(raw).expect("validate residual_rmsnorm_bf16");

        // Deliberately pick rows == 32 == cols to verify legacy Reduce 1D broadcasts along axis 0
        // (`[rows, 1]`), NOT axis 1 (`[1, 32]`), while `w` (`[32]`) broadcasts along axis 1.
        let rows = 32usize;
        let cols = 32usize;
        let mut x = vec![0.0f32; rows * cols];
        let r = vec![0.0f32; rows * cols];
        for row in 0..rows {
            let val = (row as f32) + 1.0;
            for col in 0..cols {
                x[row * cols + col] = val;
            }
        }
        let w: Vec<f32> = (0..cols).map(|c| (c as f32 + 1.0) * 0.25).collect();

        let mut dims = BTreeMap::new();
        dims.insert("rows".into(), rows);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), bf16_bytes(&x));
        raw_buffers.insert("r".into(), bf16_bytes(&r));
        raw_buffers.insert("w".into(), bf16_bytes(&w));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval residual_rmsnorm_bf16");

        let y = &out["y"];
        assert_eq!(y.len(), rows * cols);
        // Since x[row, :] is constant `(row + 1)`, h / rms(h) == 1.0 (modulo tiny eps=1e-6),
        // so y[row, col] ≈ w[col] for every row!
        for row in 0..rows {
            for col in 0..cols {
                let expected = f64::from(bf16_to_f32(f32_to_bf16_rn(w[col])));
                assert!(
                    (y[row * cols + col] - expected).abs() < 1e-2,
                    "mismatch at ({row}, {col}): got {}, expected {expected}",
                    y[row * cols + col]
                );
            }
        }
    }

    #[test]
    fn erf_and_gelu_precision_within_1e_15() {
        let refs: [(f64, f64); 10] = [
            (0.0, 0.0),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
            (3.0, 0.9999779095030014),
            (3.5, 0.9999992569016276),
            (3.6, 0.999999644137007),
            (4.0, 0.9999999845827421),
            (5.0, 0.9999999999984626),
            (-1.0, -0.8427007929497149),
        ];
        for (x, expected) in refs {
            let got = erf_f64(x);
            assert!(
                (got - expected).abs() < 1e-15,
                "erf({x}): got {got:.17}, expected {expected:.17}"
            );
        }
    }

    #[test]
    fn rope_composition_slice_pointwise_concat_validates_and_evaluates() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "T".into(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "H".into(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "D".into(),
            DimBound {
                min: Some(2),
                max: None,
                eq: None,
                multiple_of: Some(2),
            },
        );

        let spec = OpSpec {
            op_name: "rotary_embedding".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["T", "H", "D"], BufferAccess::In),
                buf_param(
                    "cos",
                    SpecDType::F32,
                    &["T", "1", "D / 2"],
                    BufferAccess::In,
                ),
                buf_param(
                    "sin",
                    SpecDType::F32,
                    &["T", "1", "D / 2"],
                    BufferAccess::In,
                ),
                buf_param("y", SpecDType::F32, &["T", "H", "D"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Slice {
                    out: "x0".into(),
                    input: "x".into(),
                    axis: -1,
                    start: "0".into(),
                    end: "D / 2".into(),
                },
                TensorNode::Slice {
                    out: "x1".into(),
                    input: "x".into(),
                    axis: -1,
                    start: "D / 2".into(),
                    end: "D".into(),
                },
                TensorNode::Pointwise {
                    out: "x0_cos".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x0".into(), "cos".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x1_sin".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x1".into(), "sin".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "y0".into(),
                    func: PointwiseOp::Sub,
                    inputs: vec!["x0_cos".into(), "x1_sin".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x0_sin".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x0".into(), "sin".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x1_cos".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x1".into(), "cos".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "y1".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["x0_sin".into(), "x1_cos".into()],
                    const_f64: None,
                },
                TensorNode::Concat {
                    out: "y".into(),
                    inputs: vec!["y0".into(), "y1".into()],
                    axis: -1,
                },
            ],
        };
        spec.validate().expect("RoPE OpSpec must validate");

        // T=2, H=2, D=4
        let t = 2usize;
        let h = 2usize;
        let d = 4usize;
        let x_vals: Vec<f32> = (0..(t * h * d)).map(|i| (i as f32) + 1.0).collect();
        let angles: Vec<f32> = vec![0.0, 0.5, 1.0, 1.5]; // [T, 1, D/2]
        let cos_vals: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin_vals: Vec<f32> = angles.iter().map(|a| a.sin()).collect();

        let mut in_dims = BTreeMap::new();
        in_dims.insert("T".into(), t);
        in_dims.insert("H".into(), h);
        in_dims.insert("D".into(), d);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&x_vals));
        raw_buffers.insert("cos".into(), f32_bytes(&cos_vals));
        raw_buffers.insert("sin".into(), f32_bytes(&sin_vals));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval RoPE");
        let y = &out["y"];
        assert_eq!(y.len(), t * h * d);
        for ti in 0..t {
            for hi in 0..h {
                for di in 0..(d / 2) {
                    let x0 = f64::from(x_vals[(ti * h + hi) * d + di]);
                    let x1 = f64::from(x_vals[(ti * h + hi) * d + (d / 2) + di]);
                    let c = f64::from(cos_vals[ti * (d / 2) + di]);
                    let s = f64::from(sin_vals[ti * (d / 2) + di]);
                    let got0 = y[(ti * h + hi) * d + di];
                    let got1 = y[(ti * h + hi) * d + (d / 2) + di];
                    assert!((got0 - (x0 * c - x1 * s)).abs() < 1e-6);
                    assert!((got1 - (x0 * s + x1 * c)).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn moe_biased_selection_unbiased_weight_topk_indexed_contract_scatter_reduce() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "T".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "E".into(),
            DimBound {
                min: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "H".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );

        let spec = OpSpec {
            op_name: "moe_routed_mlp".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["T", "H"], BufferAccess::In),
                buf_param("logits", SpecDType::F32, &["T", "E"], BufferAccess::In),
                buf_param("router_bias", SpecDType::F32, &["E"], BufferAccess::In),
                buf_param(
                    "w_experts",
                    SpecDType::F32,
                    &["E", "N", "H"],
                    BufferAccess::In,
                ),
                buf_param("tok_idx", SpecDType::U32, &["T", "K"], BufferAccess::In),
                buf_param("zeros", SpecDType::F32, &["T", "N"], BufferAccess::In),
                buf_param("y_reduce", SpecDType::F32, &["T", "N"], BufferAccess::Out),
                buf_param("y_scatter", SpecDType::F32, &["T", "N"], BufferAccess::Out),
                buf_param(
                    "top_indices",
                    SpecDType::U32,
                    &["T", "K"],
                    BufferAccess::Out,
                ),
            ],
            numerics: default_numerics(),
            math: vec![
                // Unbiased probabilities via sigmoid.
                TensorNode::Pointwise {
                    out: "probs".into(),
                    func: PointwiseOp::Sigmoid,
                    inputs: vec!["logits".into()],
                    const_f64: None,
                },
                // Biased scores for expert selection.
                TensorNode::Pointwise {
                    out: "biased".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["probs".into(), "router_bias".into()],
                    const_f64: None,
                },
                TensorNode::TopK {
                    out_values: None,
                    out_indices: Some("top_indices".into()),
                    input: "biased".into(),
                    k: "K".into(),
                    axis: -1,
                    largest: true,
                },
                // Gather unbiased weights from `probs` using `top_indices`.
                TensorNode::Gather {
                    out: "raw_w".into(),
                    table: "probs".into(),
                    indices: "top_indices".into(),
                    axis: Some(1),
                    batch_dims: 1,
                },
                TensorNode::Reduce {
                    out: "w_sum".into(),
                    input: "raw_w".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Pointwise {
                    out: "norm_w".into(),
                    func: PointwiseOp::Div,
                    inputs: vec!["raw_w".into(), "w_sum".into()],
                    const_f64: None,
                },
                // Indexed Contraction: [T, K, N] from x[tok_idx[t, k], :] @ w_experts[top_indices[t, k], :, :]^T
                TensorNode::Contract {
                    out: "expert_out".into(),
                    lhs: "x".into(),
                    rhs: "w_experts".into(),
                    transpose_rhs: true,
                    lhs_index: Some("tok_idx".into()),
                    rhs_index: Some("top_indices".into()),
                },
                TensorNode::Reshape {
                    out: "norm_w_3d".into(),
                    input: "norm_w".into(),
                    shape: vec!["T".into(), "K".into(), "1".into()],
                },
                TensorNode::Pointwise {
                    out: "weighted".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["expert_out".into(), "norm_w_3d".into()],
                    const_f64: None,
                },
                // Route 1: Reduce over top-K axis.
                TensorNode::Reduce {
                    out: "y_reduce".into(),
                    input: "weighted".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(1),
                    keepdims: false,
                },
                // Route 2: Scatter-Add back into token slots.
                TensorNode::Scatter {
                    out: "y_scatter".into(),
                    base: "zeros".into(),
                    indices: "tok_idx".into(),
                    values: "weighted".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Add,
                    null_index: None,
                },
            ],
        };
        spec.validate().expect("MoE OpSpec must validate");

        // Verify TopK output_ports helper.
        assert_eq!(
            spec.math[2].output_ports(),
            vec![("top_indices", OutputPort::Indices)]
        );

        // T=2, E=4, K=2, H=2, N=2
        // Token 0: logits=[0,0,0,0] (all probs=0.5), bias=[0.0, 0.2, 0.2, -0.1] -> tie between E=1 & E=2;
        //          lowest-index tie-breaking selects [1, 2]!
        // Token 1: logits=[1, 0, -1, 2], bias=[0, 5, 0, 0] -> selects [1, 3] (biased!),
        //          but weights come from unbiased sigmoid([0, 2])!
        let mut in_dims = BTreeMap::new();
        in_dims.insert("T".into(), 2);
        in_dims.insert("E".into(), 4);
        in_dims.insert("K".into(), 2);
        in_dims.insert("H".into(), 2);
        in_dims.insert("N".into(), 2);

        let x = [1.0f32, 2.0, 3.0, 4.0];
        let logits = [0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 2.0];
        let bias = [0.0f32, 0.2, 0.2, -0.1];
        // E=4, N=2, H=2: expert e scales x by (e + 1) on col 0 and -(e + 1) on col 1.
        let mut w_exp = Vec::new();
        for e in 0..4 {
            let s = (e + 1) as f32;
            w_exp.extend_from_slice(&[s, 0.0, 0.0, -s]);
        }
        let tok_idx = [0u32, 0, 1, 1];
        let zeros = [0.0f32; 4];

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&x));
        raw_buffers.insert("logits".into(), f32_bytes(&logits));
        raw_buffers.insert("router_bias".into(), f32_bytes(&bias));
        raw_buffers.insert("w_experts".into(), f32_bytes(&w_exp));
        raw_buffers.insert("tok_idx".into(), u32_bytes(&tok_idx));
        raw_buffers.insert("zeros".into(), f32_bytes(&zeros));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval MoE");

        // Token 0 selects experts [1, 2] (tie broken by lowest index); Token 1:
        // sigmoid([1, 0, -1, 2]) ≈ [0.731, 0.5, 0.269, 0.881], + bias [0, 0.2, 0.2, -0.1]
        // = [0.731, 0.7, 0.469, 0.781] -> selects [3, 0]!
        assert_eq!(out["top_indices"], vec![1.0, 2.0, 3.0, 0.0]);
        // Reduce and Scatter-Add routes must match identically!
        for (&r_val, &s_val) in out["y_reduce"].iter().zip(out["y_scatter"].iter()) {
            assert!((r_val - s_val).abs() < 1e-12);
        }
        // Token 0: experts 1 (scale 2) and 2 (scale 3) with equal unbiased weight 0.5 each -> avg scale 2.5
        assert!((out["y_reduce"][0] - 2.5).abs() < 1e-12);
        assert!((out["y_reduce"][1] - (-5.0)).abs() < 1e-12);

        // Token 1: experts 3 (scale 4) and 0 (scale 1) weighted by unbiased sigmoid(2) and sigmoid(1).
        let p3 = 1.0 / (1.0 + (-2.0f64).exp());
        let p0 = 1.0 / (1.0 + (-1.0f64).exp());
        let w3 = p3 / (p3 + p0);
        let w0 = p0 / (p3 + p0);
        let expected_t1_0 = w3 * (4.0 * 3.0) + w0 * 3.0;
        let expected_t1_1 = w3 * (-4.0 * 4.0) + w0 * (-4.0);
        assert!((out["y_reduce"][2] - expected_t1_0).abs() < 1e-12);
        assert!((out["y_reduce"][3] - expected_t1_1).abs() < 1e-12);
    }

    #[test]
    fn paged_kv_scatter_and_3d_gqa_paged_attention_with_lse_softcap_and_sinks() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "B".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "H_q".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        dims.insert(
            "H_kv".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "D".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "num_pages".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        dims.insert(
            "page_size".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "max_pages".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );

        let spec = OpSpec {
            op_name: "paged_kv_update_and_gqa_decode".into(),
            dims,
            params: vec![
                buf_param("q", SpecDType::F32, &["B", "H_q", "D"], BufferAccess::In),
                buf_param(
                    "new_k",
                    SpecDType::F32,
                    &["B", "H_kv", "D"],
                    BufferAccess::In,
                ),
                buf_param(
                    "new_v",
                    SpecDType::F32,
                    &["B", "H_kv", "D"],
                    BufferAccess::In,
                ),
                buf_param("write_slots", SpecDType::I32, &["B"], BufferAccess::In),
                buf_param(
                    "k_cache",
                    SpecDType::F32,
                    &["num_pages", "page_size", "H_kv", "D"],
                    BufferAccess::InOut,
                ),
                buf_param(
                    "v_cache",
                    SpecDType::F32,
                    &["num_pages", "page_size", "H_kv", "D"],
                    BufferAccess::InOut,
                ),
                buf_param(
                    "page_table",
                    SpecDType::U32,
                    &["B", "max_pages"],
                    BufferAccess::In,
                ),
                buf_param("kv_lens", SpecDType::U32, &["B"], BufferAccess::In),
                buf_param("sinks", SpecDType::F32, &["H_q"], BufferAccess::In),
                buf_param("out", SpecDType::F32, &["B", "H_q", "D"], BufferAccess::Out),
                buf_param("lse", SpecDType::F32, &["B", "H_q"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Reshape {
                    out: "k_flat".into(),
                    input: "k_cache".into(),
                    shape: vec!["num_pages * page_size".into(), "H_kv".into(), "D".into()],
                },
                TensorNode::Reshape {
                    out: "v_flat".into(),
                    input: "v_cache".into(),
                    shape: vec!["num_pages * page_size".into(), "H_kv".into(), "D".into()],
                },
                TensorNode::Scatter {
                    out: "k_updated_flat".into(),
                    base: "k_flat".into(),
                    indices: "write_slots".into(),
                    values: "new_k".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Write,
                    null_index: Some(-1),
                },
                TensorNode::Scatter {
                    out: "v_updated_flat".into(),
                    base: "v_flat".into(),
                    indices: "write_slots".into(),
                    values: "new_v".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Write,
                    null_index: Some(-1),
                },
                TensorNode::Reshape {
                    out: "k_cache".into(),
                    input: "k_updated_flat".into(),
                    shape: vec![
                        "num_pages".into(),
                        "page_size".into(),
                        "H_kv".into(),
                        "D".into(),
                    ],
                },
                TensorNode::Reshape {
                    out: "v_cache".into(),
                    input: "v_updated_flat".into(),
                    shape: vec![
                        "num_pages".into(),
                        "page_size".into(),
                        "H_kv".into(),
                        "D".into(),
                    ],
                },
                TensorNode::Attention {
                    out: "out".into(),
                    q: "q".into(),
                    k: "k_cache".into(),
                    v: "v_cache".into(),
                    scale: 0.5,
                    causal: true,
                    swa_window: None,
                    varlen_cu_seqlens: None,
                    out_lse: Some("lse".into()),
                    page_table: Some("page_table".into()),
                    kv_lens: Some("kv_lens".into()),
                    score_softcap: Some(10.0),
                    score_bias: None,
                    sinks: Some("sinks".into()),
                },
            ],
        };
        spec.validate()
            .expect("paged KV + GQA Attention must validate");

        let mut in_dims = BTreeMap::new();
        in_dims.insert("B".into(), 2);
        in_dims.insert("H_q".into(), 4);
        in_dims.insert("H_kv".into(), 2);
        in_dims.insert("D".into(), 2);
        in_dims.insert("num_pages".into(), 4);
        in_dims.insert("page_size".into(), 2);
        in_dims.insert("max_pages".into(), 2);

        // Pre-populate KV cache: 4 pages * 2 slots * 2 kv_heads * 2 D = 32 floats.
        let mut k_cache = vec![0.0f32; 32];
        let mut v_cache = vec![0.0f32; 32];
        // Put existing token at physical page 2, offset 0 (slot 4) for seq 0.
        // Slot 4, h_kv=0: k=[1, 0], v=[10, 20]; h_kv=1: k=[0, 1], v=[30, 40].
        k_cache[4 * 4..4 * 4 + 4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
        v_cache[4 * 4..4 * 4 + 4].copy_from_slice(&[10.0, 20.0, 30.0, 40.0]);
        // Put existing token at physical page 1, offset 0 (slot 2) for seq 1.
        k_cache[2 * 4..2 * 4 + 4].copy_from_slice(&[2.0, 0.0, 0.0, 2.0]);
        v_cache[2 * 4..2 * 4 + 4].copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);

        // Seq 0 writes new token to slot 5 (page 2, off 1); seq 1 has null_index = -1 (suppressed!).
        let write_slots = [5i32, -1];
        let new_k = [
            // seq 0: h_kv=0 [0, 1], h_kv=1 [1, 0]
            0.0f32, 1.0, 1.0, 0.0, // seq 1 (suppressed)
            99.0, 99.0, 99.0, 99.0,
        ];
        let new_v = [100.0f32, 200.0, 300.0, 400.0, 99.0, 99.0, 99.0, 99.0];

        // Page table: seq 0 -> [page 2, page 0]; seq 1 -> [page 1, page 3].
        let page_table = [2u32, 0, 1, 3];
        // kv_lens: seq 0 has 2 tokens (page 2 slots 0 & 1); seq 1 has 1 token (page 1 slot 0).
        let kv_lens = [2u32, 1];
        // Query: all [2.0, 0.0] for simplicity across B=2, H_q=4, D=2.
        let q = [2.0f32, 0.0].repeat(8);
        // Sinks per query head: [0.0, 1.0, -1.0, 0.5].
        let sinks = [0.0f32, 1.0, -1.0, 0.5];

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("q".into(), f32_bytes(&q));
        raw_buffers.insert("new_k".into(), f32_bytes(&new_k));
        raw_buffers.insert("new_v".into(), f32_bytes(&new_v));
        raw_buffers.insert("write_slots".into(), i32_bytes(&write_slots));
        raw_buffers.insert("k_cache".into(), f32_bytes(&k_cache));
        raw_buffers.insert("v_cache".into(), f32_bytes(&v_cache));
        raw_buffers.insert("page_table".into(), u32_bytes(&page_table));
        raw_buffers.insert("kv_lens".into(), u32_bytes(&kv_lens));
        raw_buffers.insert("sinks".into(), f32_bytes(&sinks));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval paged KV + GQA attention");

        // Verify Scatter updated slot 5 and left other slots untouched.
        assert_eq!(&out["k_cache"][5 * 4..5 * 4 + 4], &[0.0, 1.0, 1.0, 0.0]);
        assert_eq!(
            &out["v_cache"][5 * 4..5 * 4 + 4],
            &[100.0, 200.0, 300.0, 400.0]
        );
        assert_eq!(&out["k_cache"][0..4], &[0.0, 0.0, 0.0, 0.0]);

        // Verify Seq 0, h_q = 0 (maps to h_kv = 0, sink = 0.0):
        // k_pos=0: dot([2,0],[1,0])*0.5 = 1.0 -> softcap = 10*tanh(0.1)
        // k_pos=1: dot([2,0],[0,1])*0.5 = 0.0 -> softcap = 0.0
        let s0 = 10.0 * (1.0f64 / 10.0).tanh();
        let s1 = 0.0f64;
        let sink0 = 0.0f64;
        let denom = s0.exp() + s1.exp() + sink0.exp();
        let expected_lse = denom.ln();
        let expected_o0 = (s0.exp() / denom) * 10.0 + (s1.exp() / denom) * 100.0;
        let expected_o1 = (s0.exp() / denom) * 20.0 + (s1.exp() / denom) * 200.0;
        assert!((out["lse"][0] - expected_lse).abs() < 1e-12);
        assert!((out["out"][0] - expected_o0).abs() < 1e-12);
        assert!((out["out"][1] - expected_o1).abs() < 1e-12);

        // Verify Seq 0, h_q = 1 (also maps to h_kv = 0 due to GQA group=2, but sink = 1.0!):
        let denom1 = s0.exp() + s1.exp() + 1.0f64.exp();
        assert!((out["lse"][1] - denom1.ln()).abs() < 1e-12);

        // Verify Seq 1, h_q = 2 (maps to h_kv = 1, kv_len = 1 -> only k_pos=0: k=[0,2], v=[7,8], dot=0):
        let denom_s1_h2 = 0.0f64.exp() + (-1.0f64).exp();
        assert!((out["lse"][4 + 2] - denom_s1_h2.ln()).abs() < 1e-12);
        assert!((out["out"][(4 + 2) * 2] - (1.0 / denom_s1_h2) * 7.0).abs() < 1e-12);
    }

    #[test]
    fn quantize_dequant_roundtrip_and_encoded_bytes_mxfp8_and_nvfp4() {
        // 1. MXFP8 Quantize -> Dequant round-trip + eval_op_spec_encoded.
        let mut mx_dims = BTreeMap::new();
        mx_dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        mx_dims.insert(
            "K".into(),
            DimBound {
                min: Some(32),
                multiple_of: Some(32),
                ..Default::default()
            },
        );
        let mx_spec = OpSpec {
            op_name: "mxfp8_roundtrip".into(),
            dims: mx_dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param("codes", SpecDType::E4m3, &["M", "K"], BufferAccess::Out),
                buf_param(
                    "scales",
                    SpecDType::Ue8m0,
                    &["M", "K / 32"],
                    BufferAccess::Out,
                ),
                buf_param("x_dq", SpecDType::F32, &["M", "K"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Quantize {
                    out_codes: "codes".into(),
                    out_scales: "scales".into(),
                    out_tensor_scale: None,
                    input: "x".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                },
                TensorNode::Dequant {
                    out: "x_dq".into(),
                    codes: "codes".into(),
                    scales: "scales".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                    tensor_scale: None,
                },
            ],
        };
        mx_spec.validate().expect("mxfp8 roundtrip must validate");

        let mut x_mx = vec![0.0f32; 2 * 64];
        for (i, slot) in x_mx.iter_mut().enumerate().take(64) {
            *slot = ((i as f32) - 31.5) * 0.5;
        }
        // Row 1 block 0 all zeros; Row 1 block 1 large scale (~1000.0).
        for i in 32..64 {
            x_mx[64 + i] = ((i as f32) - 48.0) * 64.0;
        }

        let mut in_dims = BTreeMap::new();
        in_dims.insert("M".into(), 2);
        in_dims.insert("K".into(), 64);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&x_mx));
        let mx_inp = ConcreteInputs {
            dims: in_dims,
            raw_buffers,
            ..Default::default()
        };
        let mx_out = eval_op_spec(&mx_spec, &mx_inp).expect("eval mxfp8 roundtrip");
        let mx_enc = eval_op_spec_encoded(&mx_spec, &mx_inp).expect("encode mxfp8 roundtrip");
        assert_eq!(mx_enc["codes"].len(), 2 * 64);
        assert_eq!(mx_enc["scales"].len(), 2 * 2);
        assert_eq!(mx_enc["x_dq"].len(), 2 * 64 * 4);
        for (i, (&orig, &dq)) in x_mx.iter().zip(mx_out["x_dq"].iter()).enumerate() {
            let tol = (f64::from(orig.abs()) * 0.08).max(1e-6);
            assert!(
                (dq - f64::from(orig)).abs() <= tol,
                "mxfp8 roundtrip[{i}]: orig={orig}, dq={dq}"
            );
        }

        // 2. NVFP4 Quantize (with per-row out_tensor_scale) -> Dequant round-trip + packed e2m1x2 encoding.
        let mut nv_dims = BTreeMap::new();
        nv_dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        nv_dims.insert(
            "K".into(),
            DimBound {
                min: Some(16),
                multiple_of: Some(16),
                ..Default::default()
            },
        );
        let nv_spec = OpSpec {
            op_name: "nvfp4_roundtrip".into(),
            dims: nv_dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param(
                    "codes",
                    SpecDType::E2m1x2,
                    &["M", "K / 2"],
                    BufferAccess::Out,
                ),
                buf_param(
                    "scales",
                    SpecDType::Ue4m3,
                    &["M", "K / 16"],
                    BufferAccess::Out,
                ),
                buf_param("tscale", SpecDType::F32, &["M", "1"], BufferAccess::Out),
                buf_param("x_dq", SpecDType::F32, &["M", "K"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Quantize {
                    out_codes: "codes".into(),
                    out_scales: "scales".into(),
                    out_tensor_scale: Some("tscale".into()),
                    input: "x".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                },
                TensorNode::Dequant {
                    out: "x_dq".into(),
                    codes: "codes".into(),
                    scales: "scales".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                    tensor_scale: Some("tscale".into()),
                },
            ],
        };
        nv_spec.validate().expect("nvfp4 roundtrip must validate");

        // Exact e2m1 representable multiples on row 0, all zeros on row 1.
        let mut x_nv = vec![0.0f32; 2 * 32];
        let pat = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            0.0,
        ];
        x_nv[0..16].copy_from_slice(&pat);
        for i in 0..16 {
            x_nv[16 + i] = pat[i] * 8.0;
        }
        let mut nv_in_dims = BTreeMap::new();
        nv_in_dims.insert("M".into(), 2);
        nv_in_dims.insert("K".into(), 32);
        let mut nv_raw = BTreeMap::new();
        nv_raw.insert("x".into(), f32_bytes(&x_nv));
        let nv_inp = ConcreteInputs {
            dims: nv_in_dims,
            raw_buffers: nv_raw,
            ..Default::default()
        };
        let nv_out = eval_op_spec(&nv_spec, &nv_inp).expect("eval nvfp4 roundtrip");
        let nv_enc = eval_op_spec_encoded(&nv_spec, &nv_inp).expect("encode nvfp4 roundtrip");
        assert_eq!(nv_enc["codes"].len(), 2 * 16);
        assert_eq!(nv_enc["scales"].len(), 2 * 2);
        assert_eq!(nv_enc["tscale"].len(), 2 * 4);
        // Row 1 (all zeros) must have tscale == 1.0 and dequant == 0.0.
        assert_eq!(nv_out["tscale"][1], 1.0);
        assert!(nv_out["x_dq"][32..64].iter().all(|&v| v == 0.0));
        // Row 0 values must reconstruct closely within NVFP4 quantization tolerance.
        for (i, (&orig, &dq)) in x_nv[0..32]
            .iter()
            .zip(nv_out["x_dq"][0..32].iter())
            .enumerate()
        {
            let tol = (f64::from(orig.abs()) * 0.2).max(0.5);
            assert!(
                (dq - f64::from(orig)).abs() <= tol,
                "nvfp4 roundtrip[{i}]: orig={orig}, dq={dq}"
            );
        }
        // Decoding packed `codes` from `eval_op_spec_encoded` must match `eval_op_spec["codes"]` bit-for-bit!
        let decoded_codes =
            decode_buffer_f64(&nv_enc["codes"], SpecDType::E2m1x2, 2 * 16).expect("decode e2m1x2");
        assert_eq!(decoded_codes, nv_out["codes"]);
    }

    #[test]
    fn causal_conv1d_suppresses_null_and_oob_slots_even_when_pos_positive() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "tokens".into(),
            DimBound {
                eq: None,
                min: Some(1),
                max: Some(8),
                multiple_of: None,
            },
        );
        dims.insert(
            "slots".into(),
            DimBound {
                eq: None,
                min: Some(2),
                max: Some(8),
                multiple_of: None,
            },
        );
        let spec = OpSpec {
            op_name: "causal_conv1d_guard_test".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["tokens", "2"], BufferAccess::In),
                buf_param("w", SpecDType::F32, &["2", "2"], BufferAccess::In),
                ParamSpec::Buffer {
                    name: "state".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["slots".into(), "2".into()],
                    access: BufferAccess::InOut,
                    null_slot_protected: true,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                buf_param("slot_ids", SpecDType::U32, &["tokens"], BufferAccess::In),
                buf_param("positions", SpecDType::U32, &["tokens"], BufferAccess::In),
                buf_param("y", SpecDType::F32, &["tokens", "2"], BufferAccess::Out),
            ],
            math: vec![TensorNode::CausalConv1d {
                out: "y".into(),
                state_inout: "state".into(),
                input: "x".into(),
                weight: "w".into(),
                slot_ids: "slot_ids".into(),
                positions: "positions".into(),
                window: 2,
                null_slot_id: 0,
                scale: 1.0,
            }],
            numerics: default_numerics(),
        };

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".into(), f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        raw_buffers.insert("w".into(), f32_bytes(&[10.0, 1.0, 20.0, 1.0]));
        raw_buffers.insert(
            "state".into(),
            f32_bytes(&[100.0, 200.0, 7.0, 8.0, 9.0, 10.0]),
        );
        raw_buffers.insert("slot_ids".into(), u32_bytes(&[0, 5, 2]));
        raw_buffers.insert("positions".into(), u32_bytes(&[2, 2, 1]));
        raw_buffers.insert("y".into(), vec![0u8; 3 * 2 * 4]);

        let mut in_dims = BTreeMap::new();
        in_dims.insert("tokens".into(), 3);
        in_dims.insert("slots".into(), 3);

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                scalars_f64: BTreeMap::new(),
                scalars_u64: BTreeMap::new(),
            },
        )
        .expect("eval_op_spec must suppress OOB and null slots cleanly");

        let y = &out["y"];
        assert_eq!(
            y,
            &[1.0, 2.0, 3.0, 4.0, 5.0 + 10.0 * 9.0, 6.0 + 20.0 * 10.0]
        );
        let st = &out["state"];
        assert_eq!(st, &[100.0, 200.0, 7.0, 8.0, 5.0, 6.0]);
    }

    #[test]
    fn pointwise_new_ops_reduce_min_absmax_transpose_and_topk_tiebreak() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "M".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                min: Some(1),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "ops_coverage".into(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["M", "N"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["M", "N"], BufferAccess::In),
                buf_param("gelu_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("where_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("mod_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("fdiv_out", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("cast16_out", SpecDType::F16, &["M", "N"], BufferAccess::Out),
                buf_param("min_out", SpecDType::F32, &["M", "1"], BufferAccess::Out),
                buf_param("absmax_out", SpecDType::F32, &["M", "1"], BufferAccess::Out),
                buf_param("tr_out", SpecDType::F32, &["N", "M"], BufferAccess::Out),
                buf_param("sm_vals", SpecDType::F32, &["M", "2"], BufferAccess::Out),
                buf_param("sm_idx", SpecDType::U32, &["M", "2"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Pointwise {
                    out: "gelu_out".into(),
                    func: PointwiseOp::Gelu,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "lt_mask".into(),
                    func: PointwiseOp::CmpLt,
                    inputs: vec!["a".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "neg_a".into(),
                    func: PointwiseOp::Neg,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "abs_a".into(),
                    func: PointwiseOp::Abs,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "where_out".into(),
                    func: PointwiseOp::Where,
                    inputs: vec!["lt_mask".into(), "neg_a".into(), "abs_a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "fdiv_out".into(),
                    func: PointwiseOp::FloorDiv,
                    inputs: vec!["a".into()],
                    const_f64: Some(2.0),
                },
                TensorNode::Pointwise {
                    out: "mod_out".into(),
                    func: PointwiseOp::Mod,
                    inputs: vec!["a".into()],
                    const_f64: Some(2.0),
                },
                TensorNode::Pointwise {
                    out: "cast16_out".into(),
                    func: PointwiseOp::CastF16,
                    inputs: vec!["a".into()],
                    const_f64: None,
                },
                TensorNode::Reduce {
                    out: "min_out".into(),
                    input: "a".into(),
                    kind: ReduceKind::Min,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "absmax_out".into(),
                    input: "a".into(),
                    kind: ReduceKind::AbsMax,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Transpose {
                    out: "tr_out".into(),
                    input: "a".into(),
                    perm: vec![1, 0],
                },
                TensorNode::TopK {
                    out_values: Some("sm_vals".into()),
                    out_indices: Some("sm_idx".into()),
                    input: "b".into(),
                    k: "2".into(),
                    axis: -1,
                    largest: false,
                },
            ],
        };
        spec.validate().expect("ops_coverage spec must validate");

        let mut in_dims = BTreeMap::new();
        in_dims.insert("M".into(), 2);
        in_dims.insert("N".into(), 3);
        let a = [-3.0f32, 1.0, 2.5, 0.0, -4.0, 2.0];
        let b = [1.0f32, -0.0, 0.0, 5.0, 5.0, 5.0];
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".into(), f32_bytes(&a));
        raw_buffers.insert("b".into(), f32_bytes(&b));
        let inp = ConcreteInputs {
            dims: in_dims,
            raw_buffers,
            ..Default::default()
        };
        let out = eval_op_spec(&spec, &inp).expect("eval ops_coverage");
        let enc = eval_op_spec_encoded(&spec, &inp).expect("encode ops_coverage");

        // Gelu(1.0) = 0.5 * (1 + erf(1/sqrt(2))) ≈ 0.8413447460685429
        assert!((out["gelu_out"][1] - 0.8413447460685429).abs() < 1e-12);
        // FloorDiv(-3.0, 2.0) = -2.0, Mod(-3.0, 2.0) = 1.0
        assert_eq!(out["fdiv_out"][0], -2.0);
        assert_eq!(out["mod_out"][0], 1.0);
        // Min / AbsMax
        assert_eq!(out["min_out"], vec![-3.0, -4.0]);
        assert_eq!(out["absmax_out"], vec![3.0, 4.0]);
        // Transpose [2, 3] -> [3, 2]
        assert_eq!(out["tr_out"], vec![-3.0, 0.0, 1.0, -4.0, 2.5, 2.0]);
        // TopK smallest with tie-breaking: row 0 has [1.0, -0.0, 0.0] -> lowest-index tie-break picks [1, 2];
        // row 1 has [5.0, 5.0, 5.0] -> picks [0, 1].
        assert_eq!(out["sm_idx"], vec![1.0, 2.0, 0.0, 1.0]);
        assert_eq!(enc["cast16_out"].len(), 6 * 2);
        assert_eq!(enc["sm_idx"], u32_bytes(&[1, 2, 0, 1]));
    }

    #[test]
    fn dequant_rank3_with_1d_expert_tensor_scale_and_batched_contract() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "E".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                eq: Some(32),
                multiple_of: Some(32),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "rank3_dequant_batched_contract".into(),
            dims,
            params: vec![
                buf_param(
                    "w_codes",
                    SpecDType::E4m3,
                    &["E", "N", "K"],
                    BufferAccess::In,
                ),
                buf_param(
                    "w_scales",
                    SpecDType::Ue8m0,
                    &["E", "N", "K / 32"],
                    BufferAccess::In,
                ),
                buf_param("w_ts", SpecDType::F32, &["E"], BufferAccess::In),
                buf_param("x", SpecDType::F32, &["E", "1", "K"], BufferAccess::In),
                buf_param("y", SpecDType::F32, &["E", "1", "N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Dequant {
                    out: "w_dq".into(),
                    codes: "w_codes".into(),
                    scales: "w_scales".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                    tensor_scale: Some("w_ts".into()),
                },
                TensorNode::Contract {
                    out: "y".into(),
                    lhs: "x".into(),
                    rhs: "w_dq".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
            ],
        };
        spec.validate()
            .expect("rank3 dequant + batched contract must validate");

        let mut in_dims = BTreeMap::new();
        in_dims.insert("E".into(), 2);
        in_dims.insert("N".into(), 2);
        in_dims.insert("K".into(), 32);
        let mut raw_buffers = BTreeMap::new();
        // e4m3 0x38 = 1.0; ue8m0 127 = 1.0; w_ts = [2.0, 5.0]; x = all 1.0.
        raw_buffers.insert("w_codes".into(), vec![0x38u8; 2 * 2 * 32]);
        raw_buffers.insert("w_scales".into(), vec![127u8; 2 * 2]);
        raw_buffers.insert("w_ts".into(), f32_bytes(&[2.0, 5.0]));
        raw_buffers.insert("x".into(), f32_bytes(&[1.0f32; 2 * 32]));

        let out = eval_op_spec(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval rank3 dequant + batched contract");
        // Expert 0: 32 * 1.0 * 2.0 = 64.0; Expert 1: 32 * 1.0 * 5.0 = 160.0.
        assert_eq!(out["y"], vec![64.0, 64.0, 160.0, 160.0]);
    }

    #[test]
    fn validation_rejects_empty_topk_outputs_and_duplicate_multi_outputs() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let bad_empty_topk = OpSpec {
            op_name: "bad_topk".into(),
            dims: dims.clone(),
            params: vec![buf_param("x", SpecDType::F32, &["N"], BufferAccess::In)],
            numerics: default_numerics(),
            math: vec![TensorNode::TopK {
                out_values: None,
                out_indices: None,
                input: "x".into(),
                k: "2".into(),
                axis: -1,
                largest: true,
            }],
        };
        assert!(bad_empty_topk.validate().is_err());

        let bad_dup_topk = OpSpec {
            op_name: "bad_dup_topk".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["N"], BufferAccess::In),
                buf_param("dup", SpecDType::F32, &["2"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::TopK {
                out_values: Some("dup".into()),
                out_indices: Some("dup".into()),
                input: "x".into(),
                k: "2".into(),
                axis: -1,
                largest: true,
            }],
        };
        assert!(bad_dup_topk.validate().is_err());
    }

    #[test]
    fn value_range_and_error_tolerance_json_roundtrip_and_corpus_compat() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "bounded_scale".into(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".into(),
                    dtype: SpecDType::Bf16,
                    shape: vec!["N".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: Some(ValueRange {
                        min: -8.0,
                        max: 8.0,
                    }),
                    tolerance: None,
                },
                ParamSpec::Scalar {
                    name: "alpha".into(),
                    dtype: SpecDType::F32,
                    binds_dim: None,
                    positive: true,
                    value_range: Some(ValueRange {
                        min: 0.25,
                        max: 4.0,
                    }),
                },
                ParamSpec::Buffer {
                    name: "y".into(),
                    dtype: SpecDType::Bf16,
                    shape: vec!["N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: Some(ErrorTolerance {
                        abs_tol: 1e-3,
                        rel_tol: 1e-2,
                        scale: ToleranceScale::Magnitude,
                    }),
                },
                ParamSpec::Buffer {
                    name: "z".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "idx".into(),
                    dtype: SpecDType::U32,
                    shape: vec!["N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 1e-5,
                    rel_tol: 1e-4,
                    scale: ToleranceScale::Exact,
                }),
            },
            math: vec![
                TensorNode::Pointwise {
                    out: "y".into(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x".into(), "alpha".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "z".into(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["y".into()],
                    const_f64: Some(2.0),
                },
                TensorNode::Pointwise {
                    out: "idx".into(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["x".into()],
                    const_f64: Some(0.0),
                },
            ],
        };

        spec.validate().expect("bounded_scale spec must validate");
        assert!(spec.has_explicit_numerics_bounds());
        assert_eq!(
            spec.effective_tolerance("y"),
            Some(ErrorTolerance {
                abs_tol: 1e-3,
                rel_tol: 1e-2,
                scale: ToleranceScale::Magnitude,
            })
        );
        assert_eq!(
            spec.effective_tolerance("z"),
            Some(ErrorTolerance {
                abs_tol: 1e-5,
                rel_tol: 1e-4,
                scale: ToleranceScale::Exact,
            })
        );
        assert_eq!(spec.effective_tolerance("x"), None);
        assert_eq!(spec.effective_tolerance("idx"), None);
        assert_eq!(spec.effective_tolerance("alpha"), None);
        assert_eq!(spec.effective_tolerance("unknown"), None);

        let serialized = serde_json::to_string_pretty(&spec).expect("serialize OpSpec");
        assert!(
            serialized.contains("\"scale\": \"magnitude\""),
            "Magnitude scale must serialize explicitly"
        );
        assert!(
            !serialized.contains("\"scale\": \"exact\""),
            "Default Exact scale must be omitted during serialization"
        );
        let reparsed = OpSpec::from_json_str(&serialized).expect("reparse OpSpec");
        assert_eq!(spec, reparsed);

        // Verify omitted abs_tol / rel_tol / scale default cleanly on deserialization.
        let tol_default: ErrorTolerance =
            serde_json::from_str("{}").expect("deserialize default ErrorTolerance");
        assert_eq!(
            tol_default,
            ErrorTolerance {
                abs_tol: 0.0,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            }
        );

        // Verify exact finite bounds across all SpecDType variants.
        assert_eq!(SpecDType::E4m3.min_finite_f64(), Some(-448.0));
        assert_eq!(SpecDType::E4m3.max_finite_f64(), Some(448.0));
        assert_eq!(SpecDType::E2m1x2.min_finite_f64(), Some(-6.0));
        assert_eq!(SpecDType::E2m1x2.max_finite_f64(), Some(6.0));
        assert_eq!(SpecDType::Ue4m3.min_finite_f64(), Some(0.0));
        assert_eq!(SpecDType::Ue4m3.max_finite_f64(), Some(448.0));
        assert_eq!(
            SpecDType::Ue8m0.min_finite_f64(),
            Some(f64::from(ue8m0_to_f32(0)))
        );
        assert_eq!(
            SpecDType::Ue8m0.max_finite_f64(),
            Some(f64::from(ue8m0_to_f32(254)))
        );
        assert_eq!(SpecDType::F16.min_finite_f64(), Some(-65_504.0));
        assert_eq!(SpecDType::F16.max_finite_f64(), Some(65_504.0));
        assert_eq!(
            SpecDType::Bf16.max_finite_f64(),
            Some(f64::from(bf16_to_f32(0x7f7f)))
        );
        assert_eq!(SpecDType::F32.max_finite_f64(), Some(f64::from(f32::MAX)));
        assert_eq!(SpecDType::I32.min_finite_f64(), Some(f64::from(i32::MIN)));
        assert_eq!(SpecDType::I32.max_finite_f64(), Some(f64::from(i32::MAX)));
        assert_eq!(SpecDType::U32.min_finite_f64(), Some(0.0));
        assert_eq!(SpecDType::U32.max_finite_f64(), Some(f64::from(u32::MAX)));

        // Verify backward compatibility with all 4 certified corpus spec.json files.
        let corpus_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("corpus");
        let mut count = 0usize;
        for sub in ["sota_sm90a", "sota_sm120a"] {
            let dir = corpus_root.join(sub);
            for entry in std::fs::read_dir(&dir).expect("read corpus subdir") {
                let path = entry.expect("dir entry").path().join("spec.json");
                if path.is_file() {
                    count += 1;
                    let raw = std::fs::read_to_string(&path).expect("read spec.json");
                    let parsed = OpSpec::from_json_str(&raw).expect("validate corpus spec");
                    let serialized = serde_json::to_string(&parsed).expect("serialize corpus spec");
                    if !raw.contains("value_range") {
                        assert!(
                            !serialized.contains("value_range"),
                            "{} unexpectedly serialized value_range",
                            path.display()
                        );
                    }
                    if !raw.contains("tolerance") {
                        assert!(
                            !serialized.contains("tolerance"),
                            "{} unexpectedly serialized tolerance",
                            path.display()
                        );
                    }
                }
            }
        }
        assert_eq!(count, 4, "expected all 4 certified corpus spec.json files");
    }

    #[test]
    fn validation_rejects_invalid_value_range_and_error_tolerance() {
        let base_spec = || -> OpSpec {
            let mut dims = BTreeMap::new();
            dims.insert(
                "N".into(),
                DimBound {
                    eq: Some(4),
                    ..Default::default()
                },
            );
            OpSpec {
                op_name: "range_tol_validation".into(),
                dims,
                params: vec![
                    buf_param("x", SpecDType::E4m3, &["N"], BufferAccess::In),
                    buf_param("y", SpecDType::F32, &["N"], BufferAccess::Out),
                    buf_param("idx", SpecDType::U32, &["N"], BufferAccess::Out),
                    ParamSpec::Scalar {
                        name: "scale".into(),
                        dtype: SpecDType::F32,
                        binds_dim: None,
                        positive: true,
                        value_range: None,
                    },
                ],
                numerics: default_numerics(),
                math: vec![
                    TensorNode::Pointwise {
                        out: "y".into(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".into(), "scale".into()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "idx".into(),
                        func: PointwiseOp::Scale,
                        inputs: vec!["x".into()],
                        const_f64: Some(0.0),
                    },
                ],
            }
        };

        // 1. value_range on pure Out buffer is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[1] {
            *value_range = Some(ValueRange {
                min: -1.0,
                max: 1.0,
            });
        }
        let err = s.validate().expect_err("value_range on Out must fail");
        assert!(err.message.contains("in` or `in_out"));

        // 2. Inverted value_range (min > max) is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: 2.0,
                max: -2.0,
            });
        }
        let err = s.validate().expect_err("inverted value_range must fail");
        assert!(err.message.contains("min (2) > max (-2)"));

        // 3. NaN / Inf value_range is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: f64::NAN,
                max: 1.0,
            });
        }
        assert!(s.validate().is_err());

        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: -1.0,
                max: f64::INFINITY,
            });
        }
        assert!(s.validate().is_err());

        // 4. Out-of-dtype value_range (e4m3 max is 448.0; ue8m0 min is 2^-127).
        let mut s = base_spec();
        if let ParamSpec::Buffer { value_range, .. } = &mut s.params[0] {
            *value_range = Some(ValueRange {
                min: -10.0,
                max: 500.0,
            });
        }
        let err = s.validate().expect_err("out-of-dtype e4m3 range must fail");
        assert!(err.message.contains("448"));

        let mut s = base_spec();
        if let ParamSpec::Buffer {
            dtype, value_range, ..
        } = &mut s.params[0]
        {
            *dtype = SpecDType::Ue8m0;
            *value_range = Some(ValueRange { min: 0.0, max: 1.0 });
        }
        let err = s
            .validate()
            .expect_err("ue8m0 min=0.0 below 2^-127 must fail");
        assert!(err.message.contains("Ue8m0"));

        // 5. Positive scalar with value_range permitting <= 0.0 is rejected.
        let mut s = base_spec();
        if let ParamSpec::Scalar { value_range, .. } = &mut s.params[3] {
            *value_range = Some(ValueRange { min: 0.0, max: 2.0 });
        }
        let err = s
            .validate()
            .expect_err("positive scalar with min=0 must fail");
        assert!(err.message.contains("positive scalar"));

        let mut s = base_spec();
        if let ParamSpec::Scalar { value_range, .. } = &mut s.params[3] {
            *value_range = Some(ValueRange {
                min: -3.0,
                max: -1.0,
            });
        }
        assert!(s.validate().is_err());

        // 6. tolerance on In buffer is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[0] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: 1e-4,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            });
        }
        let err = s.validate().expect_err("tolerance on In must fail");
        assert!(err.message.contains("out` or `in_out"));

        // 7. tolerance on integer Out buffer is rejected.
        let mut s = base_spec();
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[2] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: 1e-4,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            });
        }
        let err = s
            .validate()
            .expect_err("tolerance on integer buffer must fail");
        assert!(err.message.contains("float or quantized dtype"));

        // 8. Negative / non-finite tolerance is rejected (both per-buffer and numerics).
        let mut s = base_spec();
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[1] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: -1e-6,
                rel_tol: 0.0,
                scale: ToleranceScale::Exact,
            });
        }
        assert!(s.validate().is_err());

        let mut s = base_spec();
        s.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: f64::NAN,
            scale: ToleranceScale::Exact,
        });
        assert!(s.validate().is_err());

        // 9. Non-zero tolerance under ExactBitwise is rejected, while zero tolerance is accepted.
        let mut s = base_spec();
        s.numerics.mode = NumericsMode::ExactBitwise;
        s.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-7,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        let err = s
            .validate()
            .expect_err("non-zero numerics tolerance under exact_bitwise must fail");
        assert!(err.message.contains("exact_bitwise"));

        let mut s = base_spec();
        s.numerics.mode = NumericsMode::ExactBitwise;
        if let ParamSpec::Buffer { tolerance, .. } = &mut s.params[1] {
            *tolerance = Some(ErrorTolerance {
                abs_tol: 0.0,
                rel_tol: 1e-7,
                scale: ToleranceScale::Exact,
            });
        }
        assert!(s.validate().is_err());

        let mut s = base_spec();
        s.numerics.mode = NumericsMode::ExactBitwise;
        s.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        s.validate()
            .expect("zero tolerance under exact_bitwise must pass");
    }

    #[test]
    fn eval_op_spec_enforces_buffer_and_scalar_value_ranges() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "range_checked_eval".into(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["N".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: Some(ValueRange {
                        min: -2.0,
                        max: 2.0,
                    }),
                    tolerance: None,
                },
                ParamSpec::Scalar {
                    name: "alpha".into(),
                    dtype: SpecDType::F32,
                    binds_dim: None,
                    positive: true,
                    value_range: Some(ValueRange { min: 0.5, max: 3.0 }),
                },
                buf_param("y", SpecDType::F32, &["N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::Pointwise {
                out: "y".into(),
                func: PointwiseOp::Mul,
                inputs: vec!["x".into(), "alpha".into()],
                const_f64: None,
            }],
        };

        let make_inputs = |xs: &[f32], alpha: f64| -> ConcreteInputs {
            let mut in_dims = BTreeMap::new();
            in_dims.insert("N".into(), 4);
            let mut raw_buffers = BTreeMap::new();
            raw_buffers.insert("x".into(), f32_bytes(xs));
            let mut scalars_f64 = BTreeMap::new();
            scalars_f64.insert("alpha".into(), alpha);
            ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                scalars_f64,
                scalars_u64: BTreeMap::new(),
            }
        };

        // Boundary values inside [min, max] succeed in both eval_op_spec and eval_op_spec_encoded.
        let valid_inp = make_inputs(&[-2.0, 0.0, 1.5, 2.0], 0.5);
        let out = eval_op_spec(&spec, &valid_inp).expect("in-range inputs must pass");
        assert_eq!(out["y"], vec![-1.0, 0.0, 0.75, 1.0]);
        let enc = eval_op_spec_encoded(&spec, &valid_inp).expect("encoded eval must pass");
        assert_eq!(enc["y"], f32_bytes(&[-1.0, 0.0, 0.75, 1.0]));

        // Out-of-range buffer element (> max) fails with buffer name, index, value, and range.
        let bad_hi = make_inputs(&[-1.0, 0.0, 2.5, 1.0], 1.0);
        let err = eval_op_spec(&spec, &bad_hi).expect_err("buffer element > max must fail");
        assert!(err.message.contains("`x`[2]"));
        assert!(err.message.contains("2.5"));
        assert!(err.message.contains("[-2, 2]"));
        assert!(eval_op_spec_encoded(&spec, &bad_hi).is_err());

        // Non-finite buffer element (NaN) fails value_range check.
        let bad_nan = make_inputs(&[0.0, f32::NAN, 0.0, 0.0], 1.0);
        let err = eval_op_spec(&spec, &bad_nan).expect_err("NaN buffer element must fail");
        assert!(err.message.contains("`x`[1]"));

        // Out-of-range scalar (< min) fails with scalar name, value, and range.
        let bad_scalar = make_inputs(&[0.0, 1.0, -1.0, 2.0], 0.25);
        let err = eval_op_spec(&spec, &bad_scalar).expect_err("scalar < min must fail");
        assert!(err.message.contains("`alpha`"));
        assert!(err.message.contains("0.25"));
        assert!(err.message.contains("[0.5, 3]"));
    }

    fn assert_magnitude_dominates(name: &str, out: &EvalOutputWithMagnitude) {
        assert_eq!(
            out.exact.len(),
            out.magnitude.len(),
            "output `{name}` exact/magnitude length mismatch"
        );
        for (i, (&ex, &mg)) in out.exact.iter().zip(out.magnitude.iter()).enumerate() {
            if ex.is_finite() {
                assert!(
                    mg >= 0.0 && ex.abs() <= mg + 1e-15,
                    "output `{name}`[{i}] violated 0 <= |exact| <= mag: exact={ex}, mag={mg}"
                );
            }
        }
    }

    #[test]
    fn eval_with_magnitude_pointwise_and_structural_ops() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "R".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "C".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "mag_pointwise_structural".into(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("cond", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("idx", SpecDType::U32, &["R"], BufferAccess::In),
                buf_param("out_div", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_where", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_sqrt", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_silu", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_cmp", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param("out_cat", SpecDType::F32, &["R", "C"], BufferAccess::Out),
                buf_param(
                    "out_scatter",
                    SpecDType::F32,
                    &["R", "C"],
                    BufferAccess::Out,
                ),
                buf_param("out_topk", SpecDType::F32, &["R", "1"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                // Cancel a - a => exact 0, mag = 2 * |a|.
                TensorNode::Pointwise {
                    out: "diff".into(),
                    func: PointwiseOp::Sub,
                    inputs: vec!["a".into(), "a".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "scaled".into(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["diff".into()],
                    const_f64: Some(-2.5),
                },
                TensorNode::Pointwise {
                    out: "negated".into(),
                    func: PointwiseOp::Neg,
                    inputs: vec!["scaled".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_div".into(),
                    func: PointwiseOp::Div,
                    inputs: vec!["negated".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_where".into(),
                    func: PointwiseOp::Where,
                    inputs: vec!["cond".into(), "diff".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "abs_diff".into(),
                    func: PointwiseOp::Abs,
                    inputs: vec!["diff".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_sqrt".into(),
                    func: PointwiseOp::Sqrt,
                    inputs: vec!["abs_diff".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "sum_ab".into(),
                    func: PointwiseOp::Add,
                    inputs: vec!["a".into(), "b".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_silu".into(),
                    func: PointwiseOp::Silu,
                    inputs: vec!["sum_ab".into()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "out_cmp".into(),
                    func: PointwiseOp::CmpLt,
                    inputs: vec!["a".into(), "b".into()],
                    const_f64: None,
                },
                // Structural propagation: Transpose -> Slice -> Concat.
                TensorNode::Transpose {
                    out: "diff_t".into(),
                    input: "diff".into(),
                    perm: vec![1, 0],
                },
                TensorNode::Slice {
                    out: "s0".into(),
                    input: "diff_t".into(),
                    axis: 1,
                    start: "0".into(),
                    end: "1".into(),
                },
                TensorNode::Slice {
                    out: "s1".into(),
                    input: "diff_t".into(),
                    axis: 1,
                    start: "1".into(),
                    end: "2".into(),
                },
                TensorNode::Concat {
                    out: "out_cat".into(),
                    inputs: vec!["s1".into(), "s0".into()],
                    axis: 1,
                },
                // Gather -> Scatter(Add) propagates upstream cancellation magnitude.
                TensorNode::Gather {
                    out: "gathered".into(),
                    table: "diff".into(),
                    indices: "idx".into(),
                    axis: Some(0),
                    batch_dims: 0,
                },
                TensorNode::Scatter {
                    out: "out_scatter".into(),
                    base: "diff".into(),
                    indices: "idx".into(),
                    values: "gathered".into(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Add,
                    null_index: None,
                },
                TensorNode::TopK {
                    out_values: Some("out_topk".into()),
                    out_indices: None,
                    input: "sum_ab".into(),
                    k: "1".into(),
                    axis: -1,
                    largest: true,
                },
            ],
        };

        let mut in_dims = BTreeMap::new();
        in_dims.insert("R".into(), 2);
        in_dims.insert("C".into(), 2);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".into(), f32_bytes(&[2.0, -3.0, 4.0, -1.0]));
        raw_buffers.insert("b".into(), f32_bytes(&[-2.0, 2.0, -4.0, 0.5]));
        raw_buffers.insert("cond".into(), f32_bytes(&[1.0, 0.0, 1.0, 0.0]));
        raw_buffers.insert("idx".into(), u32_bytes(&[1, 0]));
        let inputs = ConcreteInputs {
            dims: in_dims,
            raw_buffers,
            ..Default::default()
        };

        let plain = eval_op_spec(&spec, &inputs).expect("eval_op_spec");
        let with_mag =
            eval_op_spec_with_magnitude(&spec, &inputs).expect("eval_op_spec_with_magnitude");

        assert_eq!(plain.len(), with_mag.len());
        for (name, out) in &with_mag {
            assert_eq!(plain[name], out.exact, "exact mismatch for `{name}`");
            assert_magnitude_dominates(name, out);
        }

        // diff = [0, 0, 0, 0], diff.mag = [4, 6, 8, 2].
        // out_div = diff * (-2.5) * (-1) / b => exact 0, mag = (diff.mag * 2.5) / |b|
        // = [10/2, 15/2, 20/4, 5/0.5] = [5.0, 7.5, 5.0, 10.0].
        assert_eq!(with_mag["out_div"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(with_mag["out_div"].magnitude, vec![5.0, 7.5, 5.0, 10.0]);

        // out_where selects diff when cond != 0 else b.
        assert_eq!(with_mag["out_where"].exact, vec![0.0, 2.0, 0.0, 0.5]);
        assert_eq!(with_mag["out_where"].magnitude, vec![4.0, 2.0, 8.0, 0.5]);

        // out_sqrt = sqrt(|diff|) => exact 0, mag = sqrt(diff.mag).
        assert_eq!(with_mag["out_sqrt"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert!((with_mag["out_sqrt"].magnitude[0] - 2.0).abs() < 1e-15);

        // out_silu and out_cmp and out_topk use |out_val|.
        for (&ex, &mg) in with_mag["out_silu"]
            .exact
            .iter()
            .zip(with_mag["out_silu"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }
        assert_eq!(with_mag["out_cmp"].exact, vec![0.0, 1.0, 0.0, 1.0]);
        assert_eq!(with_mag["out_cmp"].magnitude, vec![0.0, 1.0, 0.0, 1.0]);
        for (&ex, &mg) in with_mag["out_topk"]
            .exact
            .iter()
            .zip(with_mag["out_topk"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }

        // Transpose(diff.mag=[[4,6],[8,2]]) = [[4,8],[6,2]]; swap cols => [[8,4],[2,6]].
        assert_eq!(with_mag["out_cat"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(with_mag["out_cat"].magnitude, vec![8.0, 4.0, 2.0, 6.0]);

        // Scatter(Add) adds row 0 of gathered (= row 1 of diff, mag [8,2]) to row 1 (mag [8,2])
        // and row 1 of gathered (= row 0 of diff, mag [4,6]) to row 0 (mag [4,6]).
        assert_eq!(with_mag["out_scatter"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            with_mag["out_scatter"].magnitude,
            vec![8.0, 12.0, 16.0, 4.0]
        );
    }

    #[test]
    fn eval_with_magnitude_contract_orthogonal_cancellation_and_indexed() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "M".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "K".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        dims.insert(
            "G".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );

        let spec = OpSpec {
            op_name: "mag_contract".into(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["N", "K"], BufferAccess::In),
                buf_param("bg", SpecDType::F32, &["G", "N", "K"], BufferAccess::In),
                buf_param("row_idx", SpecDType::U32, &["M"], BufferAccess::In),
                buf_param("grp_idx", SpecDType::U32, &["M"], BufferAccess::In),
                buf_param("c", SpecDType::F32, &["M", "N"], BufferAccess::Out),
                buf_param("cg", SpecDType::F32, &["M", "N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Contract {
                    out: "c".into(),
                    lhs: "a".into(),
                    rhs: "b".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
                TensorNode::Contract {
                    out: "cg".into(),
                    lhs: "a".into(),
                    rhs: "bg".into(),
                    transpose_rhs: true,
                    lhs_index: Some("row_idx".into()),
                    rhs_index: Some("grp_idx".into()),
                },
            ],
        };

        let mut in_dims = BTreeMap::new();
        in_dims.insert("M".into(), 2);
        in_dims.insert("N".into(), 2);
        in_dims.insert("K".into(), 4);
        in_dims.insert("G".into(), 2);
        let mut raw_buffers = BTreeMap::new();
        // Row 0 of a = [1, -1, 2, -2] is orthogonal to Row 0 of b = [3, 3, 4, 4]:
        // exact = 3 - 3 + 8 - 8 = 0.0, mag = 3 + 3 + 8 + 8 = 22.0.
        raw_buffers.insert(
            "a".into(),
            f32_bytes(&[1.0, -1.0, 2.0, -2.0, 0.5, 1.5, -0.5, 2.0]),
        );
        raw_buffers.insert(
            "b".into(),
            f32_bytes(&[3.0, 3.0, 4.0, 4.0, 2.0, -1.0, 1.0, -0.5]),
        );
        // Group 0 repeats b; Group 1 negates b.
        raw_buffers.insert(
            "bg".into(),
            f32_bytes(&[
                3.0, 3.0, 4.0, 4.0, 2.0, -1.0, 1.0, -0.5, -3.0, -3.0, -4.0, -4.0, -2.0, 1.0, -1.0,
                0.5,
            ]),
        );
        raw_buffers.insert("row_idx".into(), u32_bytes(&[0, 1]));
        raw_buffers.insert("grp_idx".into(), u32_bytes(&[1, 0]));

        let out = eval_op_spec_with_magnitude(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval contract with magnitude");

        assert_magnitude_dominates("c", &out["c"]);
        assert_magnitude_dominates("cg", &out["cg"]);

        // Orthogonal cancellation entry (0, 0): exact == 0.0, magnitude == 22.0 > 0.0.
        assert_eq!(out["c"].exact[0], 0.0);
        assert_eq!(out["c"].magnitude[0], 22.0);
        // Entry (0, 1): 1*2 + (-1)*(-1) + 2*1 + (-2)*(-0.5) = 6.0; mag = 2 + 1 + 2 + 1 = 6.0.
        assert_eq!(out["c"].exact[1], 6.0);
        assert_eq!(out["c"].magnitude[1], 6.0);
        // Entry (1, 0): 1.5 + 4.5 - 2.0 + 8.0 = 12.0; mag = 1.5 + 4.5 + 2.0 + 8.0 = 16.0.
        assert_eq!(out["c"].exact[2], 12.0);
        assert_eq!(out["c"].magnitude[2], 16.0);

        // Indexed Contract row 0 uses group 1 (negated b): still exact 0.0, mag 22.0.
        assert_eq!(out["cg"].exact[0], 0.0);
        assert_eq!(out["cg"].magnitude[0], 22.0);
        assert_eq!(out["cg"].exact[1], -6.0);
        assert_eq!(out["cg"].magnitude[1], 6.0);

        // Epilogue CastBf16 preserves upstream cancellation-free magnitude while keeping mag >= |exact|.
        let mut cast_dims = BTreeMap::new();
        cast_dims.insert(
            "M".into(),
            DimBound {
                eq: Some(1),
                ..Default::default()
            },
        );
        cast_dims.insert(
            "K".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        cast_dims.insert(
            "N".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let cast_spec = OpSpec {
            op_name: "mag_contract_cast_bf16".into(),
            dims: cast_dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["M", "K"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["N", "K"], BufferAccess::In),
                buf_param("out", SpecDType::Bf16, &["M", "N"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Contract {
                    out: "acc".into(),
                    lhs: "a".into(),
                    rhs: "b".into(),
                    transpose_rhs: true,
                    lhs_index: None,
                    rhs_index: None,
                },
                TensorNode::Pointwise {
                    out: "out".into(),
                    func: PointwiseOp::CastBf16,
                    inputs: vec!["acc".into()],
                    const_f64: None,
                },
            ],
        };
        let mut c_dims = BTreeMap::new();
        c_dims.insert("M".into(), 1);
        c_dims.insert("K".into(), 4);
        c_dims.insert("N".into(), 2);
        let mut c_bufs = BTreeMap::new();
        // Row 0: orthogonal against col 0 (exact 0, mag 22); col 1 sums to 1.0 + 3/512 -> rounds up to 1.0 + 2^-7.
        c_bufs.insert("a".into(), f32_bytes(&[1.0, -1.0, 2.0, -2.0]));
        c_bufs.insert(
            "b".into(),
            f32_bytes(&[3.0, 3.0, 4.0, 4.0, 1.0, -(3.0 / 512.0), 0.0, 0.0]),
        );
        let cast_out = eval_op_spec_with_magnitude(
            &cast_spec,
            &ConcreteInputs {
                dims: c_dims,
                raw_buffers: c_bufs,
                ..Default::default()
            },
        )
        .expect("eval contract cast bf16");
        assert_magnitude_dominates("out", &cast_out["out"]);
        assert_eq!(cast_out["out"].exact[0], 0.0);
        assert_eq!(cast_out["out"].magnitude[0], 22.0);
        assert!(cast_out["out"].exact[1] > 1.0 + 3.0 / 512.0);
        assert!(cast_out["out"].magnitude[1] >= cast_out["out"].exact[1].abs());
    }

    #[test]
    fn eval_with_magnitude_reduce_sum_meansq_and_extrema() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "R".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        dims.insert(
            "C".into(),
            DimBound {
                eq: Some(4),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "mag_reduce".into(),
            dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["R", "C"], BufferAccess::In),
                buf_param("sum_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("msq_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("max_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("min_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
                buf_param("amax_out", SpecDType::F32, &["R", "1"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Reduce {
                    out: "sum_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                // Cancel x - x first so MeanSq tests mag_x > |x| propagation + |eps|.
                TensorNode::Pointwise {
                    out: "cancelled".into(),
                    func: PointwiseOp::Sub,
                    inputs: vec!["x".into(), "x".into()],
                    const_f64: None,
                },
                TensorNode::Reduce {
                    out: "msq_out".into(),
                    input: "cancelled".into(),
                    kind: ReduceKind::MeanSq,
                    eps: Some(1e-5),
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "max_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::Max,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "min_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::Min,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
                TensorNode::Reduce {
                    out: "amax_out".into(),
                    input: "x".into(),
                    kind: ReduceKind::AbsMax,
                    eps: None,
                    axis: Some(-1),
                    keepdims: true,
                },
            ],
        };

        let mut in_dims = BTreeMap::new();
        in_dims.insert("R".into(), 2);
        in_dims.insert("C".into(), 4);
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert(
            "x".into(),
            f32_bytes(&[3.0, -3.0, 2.0, -2.0, -5.0, 1.0, 2.0, -1.0]),
        );

        let out = eval_op_spec_with_magnitude(
            &spec,
            &ConcreteInputs {
                dims: in_dims,
                raw_buffers,
                ..Default::default()
            },
        )
        .expect("eval reduce with magnitude");

        for (name, val) in &out {
            assert_magnitude_dominates(name, val);
        }

        // Row 0 sum cancels to 0.0 with magnitude 10.0; Row 1 sum = -3.0 with magnitude 9.0.
        assert_eq!(out["sum_out"].exact, vec![0.0, -3.0]);
        assert_eq!(out["sum_out"].magnitude, vec![10.0, 9.0]);

        // MeanSq on cancelled (mag = 2*|x|): exact = 1e-5, mag = mean(4 * x^2) + 1e-5.
        // Row 0: 4*(9+9+4+4)/4 + 1e-5 = 26.0 + 1e-5.
        // Row 1: 4*(25+1+4+1)/4 + 1e-5 = 31.0 + 1e-5.
        assert_eq!(out["msq_out"].exact, vec![1e-5, 1e-5]);
        assert!((out["msq_out"].magnitude[0] - (26.0 + 1e-5)).abs() < 1e-12);
        assert!((out["msq_out"].magnitude[1] - (31.0 + 1e-5)).abs() < 1e-12);

        // Extrema magnitudes equal max |x| per row: [3.0, 5.0].
        assert_eq!(out["max_out"].exact, vec![3.0, 2.0]);
        assert_eq!(out["max_out"].magnitude, vec![3.0, 5.0]);
        assert_eq!(out["min_out"].exact, vec![-3.0, -5.0]);
        assert_eq!(out["min_out"].magnitude, vec![3.0, 5.0]);
        assert_eq!(out["amax_out"].exact, vec![3.0, 5.0]);
        assert_eq!(out["amax_out"].magnitude, vec![3.0, 5.0]);
    }

    #[test]
    fn eval_with_magnitude_attention_causal_conv1d_and_dequant() {
        // 1. Attention (2D + out_lse) with V cancellation under uniform softmax weights.
        let mut attn_dims = BTreeMap::new();
        attn_dims.insert(
            "S".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        attn_dims.insert(
            "D".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let attn_spec = OpSpec {
            op_name: "mag_attention".into(),
            dims: attn_dims,
            params: vec![
                buf_param("q", SpecDType::F32, &["S", "D"], BufferAccess::In),
                buf_param("k", SpecDType::F32, &["S", "D"], BufferAccess::In),
                buf_param("v", SpecDType::F32, &["S", "D"], BufferAccess::In),
                buf_param("o", SpecDType::F32, &["S", "D"], BufferAccess::Out),
                buf_param("lse", SpecDType::F32, &["S"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::Attention {
                out: "o".into(),
                q: "q".into(),
                k: "k".into(),
                v: "v".into(),
                scale: 1.0,
                causal: false,
                swa_window: None,
                varlen_cu_seqlens: None,
                out_lse: Some("lse".into()),
                page_table: None,
                kv_lens: None,
                score_softcap: None,
                score_bias: None,
                sinks: None,
            }],
        };
        let mut a_in_dims = BTreeMap::new();
        a_in_dims.insert("S".into(), 2);
        a_in_dims.insert("D".into(), 2);
        let mut a_bufs = BTreeMap::new();
        a_bufs.insert("q".into(), f32_bytes(&[0.0, 0.0, 0.0, 0.0]));
        a_bufs.insert("k".into(), f32_bytes(&[0.0, 0.0, 0.0, 0.0]));
        a_bufs.insert("v".into(), f32_bytes(&[4.0, -2.0, -4.0, 2.0]));
        let a_out = eval_op_spec_with_magnitude(
            &attn_spec,
            &ConcreteInputs {
                dims: a_in_dims,
                raw_buffers: a_bufs,
                ..Default::default()
            },
        )
        .expect("eval attention with magnitude");
        assert_magnitude_dominates("o", &a_out["o"]);
        assert_magnitude_dominates("lse", &a_out["lse"]);
        // P = [0.5, 0.5] and V rows cancel: exact = 0, magnitude = 0.5*4 + 0.5*4 = 4.0 and 2.0.
        assert_eq!(a_out["o"].exact, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(a_out["o"].magnitude, vec![4.0, 2.0, 4.0, 2.0]);
        for (&ex, &mg) in a_out["lse"].exact.iter().zip(a_out["lse"].magnitude.iter()) {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }

        // 2. CausalConv1d with cancelling taps, negative scale, and rolling state_inout.
        let mut conv_dims = BTreeMap::new();
        conv_dims.insert(
            "T".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        conv_dims.insert(
            "H".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        conv_dims.insert(
            "SLOTS".into(),
            DimBound {
                eq: Some(2),
                ..Default::default()
            },
        );
        let conv_spec = OpSpec {
            op_name: "mag_causal_conv1d".into(),
            dims: conv_dims,
            params: vec![
                buf_param("x", SpecDType::F32, &["T", "H"], BufferAccess::In),
                buf_param("w", SpecDType::F32, &["H", "3"], BufferAccess::In),
                buf_param(
                    "state",
                    SpecDType::F32,
                    &["SLOTS", "2", "H"],
                    BufferAccess::InOut,
                ),
                buf_param("slot_ids", SpecDType::U32, &["T"], BufferAccess::In),
                buf_param("positions", SpecDType::U32, &["T"], BufferAccess::In),
                buf_param("y", SpecDType::F32, &["T", "H"], BufferAccess::Out),
            ],
            numerics: default_numerics(),
            math: vec![TensorNode::CausalConv1d {
                out: "y".into(),
                state_inout: "state".into(),
                input: "x".into(),
                weight: "w".into(),
                slot_ids: "slot_ids".into(),
                positions: "positions".into(),
                window: 3,
                scale: -0.5,
                null_slot_id: 0,
            }],
        };
        let mut c_in_dims = BTreeMap::new();
        c_in_dims.insert("T".into(), 2);
        c_in_dims.insert("H".into(), 2);
        c_in_dims.insert("SLOTS".into(), 2);
        let mut c_bufs = BTreeMap::new();
        // Token 0 (slot 1, pos 2): x = [2.0, -3.0], state[slot 1] = [[1.0, 2.0], [-3.0, 1.0]].
        // w = [[1, 1, 1], [1, 1, 1]] -> ch0: 1*1 + 1*(-3) + 1*2 = 0.0 (mag 6.0 * 0.5 = 3.0).
        // ch1: 1*2 + 1*1 + 1*(-3) = 0.0 (mag 6.0 * 0.5 = 3.0).
        // Token 1 (slot 0 = null_slot_id, pos 0): x = [-4.0, 5.0], state untouched.
        c_bufs.insert("x".into(), f32_bytes(&[2.0, -3.0, -4.0, 5.0]));
        c_bufs.insert("w".into(), f32_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
        c_bufs.insert(
            "state".into(),
            f32_bytes(&[
                9.0, -9.0, 8.0, -8.0, // slot 0 (null_slot_id)
                1.0, 2.0, -3.0, 1.0, // slot 1: hist 0 = [1, 2], hist 1 = [-3, 1]
            ]),
        );
        c_bufs.insert("slot_ids".into(), u32_bytes(&[1, 0]));
        c_bufs.insert("positions".into(), u32_bytes(&[2, 0]));
        let c_out = eval_op_spec_with_magnitude(
            &conv_spec,
            &ConcreteInputs {
                dims: c_in_dims,
                raw_buffers: c_bufs,
                ..Default::default()
            },
        )
        .expect("eval causal_conv1d with magnitude");
        assert_magnitude_dominates("y", &c_out["y"]);
        assert_magnitude_dominates("state", &c_out["state"]);
        assert_eq!(c_out["y"].exact, vec![0.0, 0.0, 2.0, -2.5]);
        assert_eq!(c_out["y"].magnitude, vec![3.0, 3.0, 2.0, 2.5]);
        // Slot 0 untouched; Slot 1 shifted to [[-3, 1], [2, -3]].
        assert_eq!(
            c_out["state"].exact,
            vec![9.0, -9.0, 8.0, -8.0, -3.0, 1.0, 2.0, -3.0]
        );
        assert_eq!(
            c_out["state"].magnitude,
            vec![9.0, 9.0, 8.0, 8.0, 3.0, 1.0, 2.0, 3.0]
        );

        // 3. Dequant (NVFP4 + tensor_scale) + Quantize round-trip.
        let mut dq_dims = BTreeMap::new();
        dq_dims.insert(
            "M".into(),
            DimBound {
                eq: Some(1),
                ..Default::default()
            },
        );
        dq_dims.insert(
            "K".into(),
            DimBound {
                eq: Some(16),
                ..Default::default()
            },
        );
        let dq_spec = OpSpec {
            op_name: "mag_dequant_quant".into(),
            dims: dq_dims,
            params: vec![
                buf_param(
                    "codes",
                    SpecDType::E2m1x2,
                    &["M", "K / 2"],
                    BufferAccess::In,
                ),
                buf_param(
                    "scales",
                    SpecDType::Ue4m3,
                    &["M", "K / 16"],
                    BufferAccess::In,
                ),
                buf_param("ts", SpecDType::F32, &["1"], BufferAccess::In),
                buf_param("deq", SpecDType::F32, &["M", "K"], BufferAccess::Out),
                buf_param("q_codes", SpecDType::E4m3, &["M", "K"], BufferAccess::Out),
                buf_param(
                    "q_scales",
                    SpecDType::Ue8m0,
                    &["M", "cdiv(K, 32)"],
                    BufferAccess::Out,
                ),
            ],
            numerics: default_numerics(),
            math: vec![
                TensorNode::Dequant {
                    out: "deq".into(),
                    codes: "codes".into(),
                    scales: "scales".into(),
                    format: BlockQuantFormat::Nvfp4Ue4m3B16,
                    tensor_scale: Some("ts".into()),
                },
                TensorNode::Quantize {
                    out_codes: "q_codes".into(),
                    out_scales: "q_scales".into(),
                    out_tensor_scale: None,
                    input: "deq".into(),
                    format: BlockQuantFormat::Mxfp8Ue8m0B32,
                },
            ],
        };
        let mut dq_in_dims = BTreeMap::new();
        dq_in_dims.insert("M".into(), 1);
        dq_in_dims.insert("K".into(), 16);
        // Each byte packs lo = +2.0 (nibble 0x4) and hi = -2.0 (nibble 0xc).
        let packed_byte =
            (f32_to_e2m1_rn_satfinite(2.0) & 0x0f) | ((f32_to_e2m1_rn_satfinite(-2.0) & 0x0f) << 4);
        let scale_byte = f32_to_ue4m3_rn_sat(1.5);
        let mut dq_bufs = BTreeMap::new();
        dq_bufs.insert("codes".into(), vec![packed_byte; 8]);
        dq_bufs.insert("scales".into(), vec![scale_byte; 1]);
        dq_bufs.insert("ts".into(), f32_bytes(&[-2.0]));
        let dq_out = eval_op_spec_with_magnitude(
            &dq_spec,
            &ConcreteInputs {
                dims: dq_in_dims,
                raw_buffers: dq_bufs,
                ..Default::default()
            },
        )
        .expect("eval dequant+quantize with magnitude");

        for (name, val) in &dq_out {
            assert_magnitude_dominates(name, val);
        }
        // code = ±2.0, scale = 1.5, ts = -2.0 => deq.exact alternates [-6.0, +6.0], mag = 6.0.
        for i in 0..16 {
            let expected = if i % 2 == 0 { -6.0 } else { 6.0 };
            assert_eq!(dq_out["deq"].exact[i], expected);
            assert_eq!(dq_out["deq"].magnitude[i], 6.0);
        }
        for (&ex, &mg) in dq_out["q_codes"]
            .exact
            .iter()
            .zip(dq_out["q_codes"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }
        for (&ex, &mg) in dq_out["q_scales"]
            .exact
            .iter()
            .zip(dq_out["q_scales"].magnitude.iter())
        {
            assert!((mg - ex.abs()).abs() < 1e-15);
        }
    }

    #[test]
    fn check_output_tolerance_handles_cancellation_and_rejects_invalid_inputs() {
        let mut reference = EvalOutputWithMagnitude {
            exact: vec![2.0, 0.0],
            magnitude: vec![2.0, 8.0],
        };
        let mut tolerance = ErrorTolerance {
            abs_tol: 0.25,
            rel_tol: 0.125,
            scale: ToleranceScale::Exact,
        };
        assert!(check_output_tolerance(&[2.5, 0.25], &reference, tolerance).is_ok());
        let err =
            check_output_tolerance(&[2.5, 1.25], &reference, tolerance).expect_err("exact scale");
        assert!(err.message.contains("output[1]"));
        tolerance.scale = ToleranceScale::Magnitude;
        assert!(check_output_tolerance(&[2.5, 1.25], &reference, tolerance).is_ok());
        assert!(check_output_tolerance(&[2.5, 1.25_f64.next_up()], &reference, tolerance).is_err());
        assert!(check_output_tolerance(&[2.0], &reference, tolerance).is_err());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(check_output_tolerance(&[invalid, 0.0], &reference, tolerance).is_err());
        }
        for invalid in [-0.5, f64::NAN, f64::INFINITY] {
            let bad = ErrorTolerance {
                rel_tol: invalid,
                ..tolerance
            };
            assert!(check_output_tolerance(&reference.exact, &reference, bad).is_err());
            let bad = ErrorTolerance {
                abs_tol: invalid,
                ..tolerance
            };
            assert!(check_output_tolerance(&reference.exact, &reference, bad).is_err());
            reference.magnitude[1] = invalid;
            assert!(check_output_tolerance(&reference.exact, &reference, tolerance).is_err());
        }
        reference.magnitude.clear();
        assert!(check_output_tolerance(&reference.exact, &reference, tolerance).is_err());
    }
}
