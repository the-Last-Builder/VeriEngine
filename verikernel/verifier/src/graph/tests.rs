use super::*;
use crate::hw_numerics::f32_to_bf16_rn;
use crate::spec::{
    CastElisionPolicy, ConcreteInputs, ErrorTolerance, FusionStage, SpecFusionRequest,
    ToleranceScale, ValueRange, check_fusion_eval_equivalence, eval_op_spec, fuse_op_specs,
};

fn source() -> OpSpec {
    OpSpec::from_json_str(include_str!(
        "../../../corpus/flagship/residual_rmsnorm_bf16/spec.json"
    ))
    .unwrap()
}

fn inputs(rows: usize) -> ConcreteInputs {
    let bytes = |n: usize, seed: usize| {
        (0..n)
            .flat_map(|i| {
                let v = ((i * 17 + seed) % 113) as f32 / 19.0 - 3.0;
                f32_to_bf16_rn(v).to_le_bytes()
            })
            .collect()
    };
    ConcreteInputs {
        dims: BTreeMap::from([("rows".into(), rows)]),
        scalars_u64: BTreeMap::from([("n_rows".into(), rows as u64)]),
        raw_buffers: BTreeMap::from([
            ("x".into(), bytes(rows * 32, 7)),
            ("r".into(), bytes(rows * 32, 13)),
            ("w".into(), bytes(32, 43)),
        ]),
        ..Default::default()
    }
}

fn recompose(stages: &[OpSpec; 2]) -> SpecFusionRequest {
    SpecFusionRequest {
        fused_op_name: "recomposed".into(),
        stages: stages
            .iter()
            .map(|s| FusionStage {
                spec: s.clone(),
                args: s
                    .params
                    .iter()
                    .map(|p| (p.name().into(), p.name().into()))
                    .collect(),
            })
            .collect(),
        live_outputs: vec!["y".into()],
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Preserve,
    }
}

fn assert_matches_source(cut: &Partition<'_>) {
    let req = recompose(cut.stages());
    let proof = check_model_math(cut.source(), req.stages.clone()).unwrap();
    assert_eq!(proof.outputs()["y"].launches, BTreeSet::from([0, 1]));
    let fused = fuse_op_specs(&req).unwrap();
    for rows in [1, 3, 32] {
        let data = inputs(rows);
        check_fusion_eval_equivalence(&req, &fused, &data, 0., 0.).unwrap();
        assert_eq!(
            eval_op_spec(cut.source(), &data).unwrap()["y"],
            eval_op_spec(&fused.spec, &data).unwrap()["y"]
        );
    }
}

#[test]
fn every_internal_cut_preserves_the_ordered_dag_and_ideal_values() {
    let src = source();
    for (after, names) in [
        ("h", vec!["h"]),
        ("var", vec!["h", "var"]),
        ("inv_rms", vec!["h", "inv_rms"]),
        ("norm", vec!["norm"]),
        ("scaled", vec!["scaled"]),
    ] {
        let p = partition_after(&src, after, &BTreeMap::new()).unwrap();
        assert_eq!(
            p.intermediates().map(ParamSpec::name).collect::<Vec<_>>(),
            names
        );
        assert_eq!(
            p.stages().iter().flat_map(|s| &s.math).collect::<Vec<_>>(),
            src.math.iter().collect::<Vec<_>>()
        );
        for wire in p.intermediates() {
            let ParamSpec::Buffer {
                name,
                dtype,
                shape,
                value_range,
                tolerance,
                ..
            } = wire
            else {
                unreachable!()
            };
            assert_eq!(*dtype, SpecDType::F32);
            assert!(value_range.is_none() && tolerance.is_none());
            let cols = if matches!(name.as_str(), "var" | "inv_rms") {
                "1"
            } else {
                "32"
            };
            assert_eq!(shape, &["rows", cols]);
        }
        assert_matches_source(&p);
    }
}

#[test]
fn square_shapes_can_hide_a_row_to_column_swap_even_after_recomposition() {
    let mut src = source();
    src.dims.get_mut("rows").unwrap().eq = Some(32);
    let mut p = partition_after(&src, "inv_rms", &BTreeMap::new()).unwrap();
    for stage in &mut p.stages {
        for arg in &mut stage.params {
            if let ParamSpec::Buffer { name, shape, .. } = arg
                && name == "inv_rms"
            {
                shape.pop();
            }
        }
        stage.validate().unwrap();
    }
    let req = recompose(&p.stages);
    let fused = fuse_op_specs(&req).unwrap();
    let i = inputs(32);
    assert_eq!(
        eval_op_spec(&src, &i).unwrap()["y"],
        eval_op_spec(&fused.spec, &i).unwrap()["y"]
    );
    assert!(check_fusion_eval_equivalence(&req, &fused, &i, 0.0, 0.0).is_err());
    let issue = check_model_math(&src, req.stages).unwrap_err();
    assert!(issue.to_string().contains("axes"), "{issue}");
    let mut errors = Vec::new();
    let consumer = &p.stages[1];
    check_coordinates(
        consumer,
        &src.infer_shapes().unwrap(),
        &consumer.infer_shapes().unwrap(),
        &mut errors,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("inv_rms") && e.contains("axes")),
        "{errors:?}"
    );
}

#[test]
fn explicit_storage_changes_only_the_wire_contract() {
    let mut src = source();
    let ParamSpec::Buffer { value_range, .. } = &mut src.params[0] else {
        unreachable!()
    };
    *value_range = Some(ValueRange { min: -3., max: 3. });
    let p = partition_after(&src, "h", &BTreeMap::from([("h".into(), SpecDType::Bf16)])).unwrap();
    let [a, b] = p.stages();
    assert_eq!(a.math, src.math[..1]);
    assert_eq!(b.math, src.math[1..]);
    assert_eq!(a.params[0], src.params[0]);
    assert_eq!(
        a.params.iter().map(ParamSpec::name).collect::<Vec<_>>(),
        ["x", "r", "h", "n_rows"]
    );
    assert_eq!(
        b.params.iter().map(ParamSpec::name).collect::<Vec<_>>(),
        ["h", "w", "y", "n_rows"]
    );
    for (param, mode) in [
        (&a.params[2], BufferAccess::Out),
        (&b.params[0], BufferAccess::In),
    ] {
        assert!(matches!(param,ParamSpec::Buffer{dtype:SpecDType::Bf16,access,..}if *access==mode));
    }
}

#[test]
fn invalid_requests_collect_independent_errors() {
    let mut src = source();
    for name in ["x", "absent", "y"] {
        assert!(partition_after(&src, name, &BTreeMap::new()).is_err());
    }
    src.numerics.mode = NumericsMode::ExactBitwise;
    let overrides = BTreeMap::from([
        ("h".into(), SpecDType::U32),
        ("absent".into(), SpecDType::F16),
    ]);
    let e = partition_after(&src, "h", &overrides)
        .unwrap_err()
        .to_string();
    for s in ["exact_algebraic", "U32", "absent"] {
        assert!(e.contains(s), "{e}");
    }
    let mut src = source();
    let ParamSpec::Buffer { access, .. } = &mut src.params[3] else {
        unreachable!()
    };
    *access = BufferAccess::InOut;
    assert!(
        partition_after(&src, "h", &BTreeMap::new())
            .unwrap_err()
            .to_string()
            .contains("mutable")
    );
}

#[test]
fn never_reinterpret_a_graph_tolerance_as_a_stage_tolerance() {
    let tol = ErrorTolerance {
        abs_tol: 0.1,
        rel_tol: 0.1,
        scale: ToleranceScale::Exact,
    };
    for per_output in [false, true] {
        let mut src = source();
        if per_output {
            let ParamSpec::Buffer { tolerance, .. } = &mut src.params[3] else {
                unreachable!()
            };
            *tolerance = Some(tol);
        } else {
            src.numerics.tolerance = Some(tol);
        }
        let cut = partition_after(&src, "h", &BTreeMap::new()).unwrap();
        assert_eq!(cut.source().effective_tolerance("y"), Some(tol));
        for stage in cut.stages() {
            assert!(
                stage
                    .params
                    .iter()
                    .all(|p| stage.effective_tolerance(p.name()).is_none())
            );
        }
    }
}

#[test]
fn keep_only_the_dimension_arguments_and_bounds_used_by_each_stage() {
    let mut src = source();
    src.dims.insert(
        "width".into(),
        DimBound {
            eq: Some(32),
            ..Default::default()
        },
    );
    let ParamSpec::Buffer { shape, .. } = &mut src.params[2] else {
        unreachable!()
    };
    *shape = vec!["2 * (width / 2)".into()];
    src.params.push(ParamSpec::Scalar {
        name: "n_width".into(),
        dtype: SpecDType::U32,
        binds_dim: Some("width".into()),
        positive: true,
        value_range: None,
    });
    let partition = partition_after(&src, "h", &BTreeMap::new()).unwrap();
    let [a, b] = partition.stages();
    assert!(!a.dims.contains_key("width"));
    assert!(!a.params.iter().any(|p| p.name() == "n_width"));
    assert_eq!(b.dims["width"].eq, Some(32));
    assert!(b.params.iter().any(|p| p.name() == "n_width"));
    src.params.push(ParamSpec::Scalar {
        name: "another_rows".into(),
        dtype: SpecDType::U32,
        binds_dim: Some("rows".into()),
        positive: true,
        value_range: None,
    });
    let msg = partition_after(&src, "h", &BTreeMap::new())
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("another_rows") && msg.contains("n_rows"),
        "{msg}"
    );
}

#[test]
fn an_observable_crossing_the_cut_retains_its_external_storage() {
    let mut src = source();
    src.params.remove(3);
    let err = partition_after(&src, "h", &BTreeMap::new())
        .unwrap_err()
        .to_string();
    assert!(err.contains("external output"), "{err}");
    let mut src = source();
    let mut out = src.params[3].clone();
    let ParamSpec::Buffer { name, .. } = &mut out else {
        unreachable!()
    };
    *name = "h".into();
    src.params.push(out);
    let cut = partition_after(&src, "h", &BTreeMap::new()).unwrap();
    assert_eq!(cut.intermediates().count(), 0);
    let [before, after] = cut.stages();
    for (stage, mode) in [(before, BufferAccess::Out), (after, BufferAccess::In)] {
        assert!(stage.params.iter().any(|p| matches!(p, ParamSpec::Buffer {
            name, dtype: SpecDType::Bf16, access, ..
        } if name == "h" && *access == mode)));
    }
    let checked = check_model_math(&src, vec![bound_stage(before), bound_stage(after)]).unwrap();
    assert_eq!(checked.outputs()["h"].launches, BTreeSet::from([0]));
    assert_eq!(checked.outputs()["y"].launches, BTreeSet::from([0, 1]));
    let err = partition_after(&src, "h", &BTreeMap::from([("h".into(), SpecDType::F32)]))
        .unwrap_err()
        .to_string();
    assert!(err.contains("external output `h`"), "{err}");
}

#[test]
fn an_explicit_cast_at_the_boundary_survives_fp32_materialization() {
    let mut src = source();
    let TensorNode::Pointwise { out, .. } = &mut src.math[0] else {
        unreachable!()
    };
    *out = "sum".into();
    src.math.insert(
        1,
        TensorNode::Pointwise {
            out: "h".into(),
            func: crate::spec::PointwiseOp::CastBf16,
            inputs: vec!["sum".into()],
            const_f64: None,
        },
    );
    let cut = partition_after(&src, "h", &BTreeMap::new()).unwrap();
    assert_eq!(cut.stages()[0].math, src.math[..2]);
    assert!(matches!(
        cut.intermediates().next(),
        Some(ParamSpec::Buffer {
            dtype: SpecDType::F32,
            ..
        })
    ));
    assert_matches_source(&cut);
}

#[test]
fn crossing_order_follows_definitions_and_repeated_uses_share_one_buffer() {
    use crate::spec::PointwiseOp;
    let mut src = source();
    let binary = |out: &str, func, lhs: &str, rhs: &str| TensorNode::Pointwise {
        out: out.into(),
        func,
        inputs: vec![lhs.into(), rhs.into()],
        const_f64: None,
    };
    src.math = vec![
        binary("sum", PointwiseOp::Add, "x", "r"),
        binary("product", PointwiseOp::Mul, "x", "w"),
        binary("diff", PointwiseOp::Sub, "product", "sum"),
        binary("y", PointwiseOp::Mul, "sum", "diff"),
    ];
    let storage = BTreeMap::from([
        ("product".into(), SpecDType::F16),
        ("sum".into(), SpecDType::Bf16),
    ]);
    let cut = partition_after(&src, "product", &storage).unwrap();
    assert_eq!(
        cut.intermediates().map(ParamSpec::name).collect::<Vec<_>>(),
        ["sum", "product"]
    );
    assert_eq!(
        cut.stages()[1]
            .params
            .iter()
            .map(ParamSpec::name)
            .collect::<Vec<_>>(),
        ["sum", "product", "y", "n_rows"]
    );
    assert_matches_source(&cut);
}

fn bound_stage(spec: &OpSpec) -> FusionStage {
    FusionStage {
        spec: spec.clone(),
        args: spec
            .params
            .iter()
            .map(|p| (p.name().to_owned(), p.name().to_owned()))
            .collect(),
    }
}

#[test]
fn reassociate_and_distribute_only_in_a_shared_algebraic_domain() {
    use crate::spec::PointwiseOp::{Add, Mul, Sub};
    let mut model = source();
    let ParamSpec::Buffer { shape, .. } = &mut model.params[2] else {
        unreachable!()
    };
    *shape = vec!["rows".into(), "32".into()];
    let op = |out: &str, func, a: &str, b: &str| TensorNode::Pointwise {
        out: out.into(),
        func,
        inputs: vec![a.into(), b.into()],
        const_f64: None,
    };
    model.math = vec![op("sum", Add, "x", "r"), op("y", Mul, "sum", "w")];
    let mut expanded = model.clone();
    expanded.math = vec![
        op("a", Mul, "w", "x"),
        op("b", Mul, "r", "w"),
        op("y", Add, "b", "a"),
    ];
    let p = partition_after(&expanded, "a", &BTreeMap::new()).unwrap();
    let stages = recompose(p.stages()).stages;
    let proof = check_model_math(&model, stages).unwrap();
    assert_eq!(proof.outputs()["y"].launches, BTreeSet::from([0, 1]));
    expanded.math[2] = op("y", Sub, "b", "a");
    assert_eq!(
        check_model_math(&model, vec![bound_stage(&expanded)])
            .unwrap_err()
            .verdict(),
        crate::verify::Verdict::Inconclusive
    );
    expanded.math[2] = op("y", Add, "b", "a");
    model.numerics.mode = NumericsMode::ExactBitwise;
    expanded.numerics.mode = NumericsMode::ExactBitwise;
    assert_eq!(
        check_model_math(&model, vec![bound_stage(&expanded)])
            .unwrap_err()
            .verdict(),
        crate::verify::Verdict::Inconclusive
    );
}

#[test]
fn stages_cannot_tighten_the_models_input_domain() {
    let mut model = source();
    let mut stage = bound_stage(&model);
    model.numerics.require_finite = false;
    let err = check_model_math(&model, vec![stage.clone()]).unwrap_err();
    assert!(
        err.to_string().contains("requires finite values for `x`"),
        "{err}"
    );
    for p in &mut model.params {
        if let ParamSpec::Buffer {
            access: BufferAccess::In,
            value_range,
            ..
        } = p
        {
            *value_range = Some(ValueRange { min: -2., max: 2. });
        }
    }
    check_model_math(&model, vec![stage.clone()]).unwrap();
    let ParamSpec::Buffer { value_range, .. } = &mut stage.spec.params[0] else {
        unreachable!()
    };
    *value_range = Some(ValueRange { min: -1., max: 1. });
    let err = check_model_math(&model, vec![stage]).unwrap_err();
    assert!(err.to_string().contains("parameter `x` expected"), "{err}");
}

#[test]
fn a_long_shared_dag_stays_compact_at_polynomial_overflow() {
    let mut model = source();
    model.math.truncate(1);
    let mut input = "h".to_owned();
    for i in 0..128 {
        let out = if i == 127 {
            "y".into()
        } else {
            format!("square_{i}")
        };
        model.math.push(TensorNode::Pointwise {
            out: out.clone(),
            func: crate::spec::PointwiseOp::Mul,
            inputs: vec![input.clone(), input],
            const_f64: None,
        });
        input = out;
    }
    model.params.retain(|p| p.name() != "w");
    let proof = check_model_math(&model, vec![bound_stage(&model)]).unwrap();
    assert_eq!(proof.outputs()["y"].launches, BTreeSet::from([0]));
}

#[test]
fn a_sample_obeys_the_model_domain_before_dispatch() {
    use serde_json::json;

    let mut model = source();
    let d = model.dims.get_mut("rows").unwrap();
    d.multiple_of = Some(2);
    let ParamSpec::Buffer { value_range, .. } = &mut model.params[0] else {
        unreachable!()
    };
    *value_range = Some(ValueRange { min: -1., max: 1. });
    let data = json!({"dims":{"rows":2},"buffers":{
        "x":vec![1.;64],"r":vec![0.;64],"w":vec![1.;32]
    }});
    let check = |v: &serde_json::Value| Sample::from_json_str(&model, &v.to_string());
    assert_eq!(check(&data).unwrap().dims()["rows"], 2);
    for (path, value, problem) in [
        ("/dims/rows", json!(1), "dimension `rows`"),
        ("/dims/rows", json!(8192), "dimension `rows`"),
        ("/buffers/x/1", json!(1.5), "value_range"),
        ("/buffers/x", json!([1]), "expected 64"),
        ("/buffers/w/0", json!(1.0e100), "cannot be stored"),
        ("/buffers", json!({}), "missing input"),
    ] {
        let mut bad = data.clone();
        *bad.pointer_mut(path).unwrap() = value;
        let issue = check(&bad).err().unwrap();
        assert!(issue.message.contains(problem), "{issue}");
    }
    let mut bad = data.clone();
    bad["buffers"]["y"] = json!([]);
    assert!(
        check(&bad)
            .err()
            .unwrap()
            .message
            .contains("unexpected input")
    );
    let mut bad = data;
    bad["dims"]["length"] = json!(2);
    assert!(
        check(&bad)
            .err()
            .unwrap()
            .message
            .contains("unknown sample dimension")
    );
}
