#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::*;
use verikernel::spec::{
    CastElisionPolicy, FusionStage, SpecFusionRequest, eval_op_spec_encoded, fuse_op_specs,
};
use verikernel::verify::{Verdict, VerifyConfig, verify_ptx};

fn two_histories(spec: &OpSpec) -> OpSpec {
    let stage = |suffix: &str| FusionStage {
        spec: spec.clone(),
        args: spec
            .params
            .iter()
            .map(|p| {
                let name = p.name();
                let actual = match name {
                    "state_inout" | "slot_ids" | "y" => format!("{name}{suffix}"),
                    _ => name.into(),
                };
                (name.to_owned(), actual)
            })
            .collect(),
    };
    fuse_op_specs(&SpecFusionRequest {
        fused_op_name: "history".into(),
        stages: vec![stage("_a"), stage("_b")],
        live_outputs: ["y_a", "y_b", "state_inout_a", "state_inout_b"]
            .map(String::from)
            .into(),
        dim_aliases: BTreeMap::new(),
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Preserve,
    })
    .unwrap()
    .spec
}

fn history_graph(c: &OpCandidate, swap: bool, fixed: Option<u64>) -> StepGraph {
    let mut g = StepBuilder::new();
    let slots = fixed
        .map(DimExpr::Const)
        .unwrap_or_else(|| DimExpr::var(g.var("slots", 256)));
    let tokens = g.var("tokens", 1024);
    let shape = [DimExpr::var(tokens), DimExpr::Const(32)];
    let state_shape = [slots.clone(), DimExpr::Const(1), DimExpr::Const(32)];
    let x = g.input("x", DType::F32, shape.clone());
    let w = g.weight("w", DType::F32, [32, 2]);
    let positions = g.input("positions", DType::U32, [tokens]);
    let indices = ["slot_ids_a", "slot_ids_b"].map(|n| g.input(n, DType::U32, [tokens]));
    let state = ["state_inout_a", "state_inout_b"].map(|n| {
        if fixed.is_some() {
            g.carry(n, DType::F32, [4, 1, 32])
        } else {
            g.inout(n, DType::F32, state_shape.clone())
        }
    });
    let y = ["y_a", "y_b"].map(|n| g.output(n, DType::F32, shape.clone()));
    let m = &c.patch.modules[0];
    let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
    let op = g.op(&c.op, |op| {
        let mut args = vec![
            KernelArg::param(op.buf("history", DType::F32, Access::InOut)),
            KernelArg::param(op.buf("input", DType::F32, Access::In)),
            KernelArg::param(op.buf("weight", DType::F32, Access::In)),
            KernelArg::param(op.buf("index", DType::U32, Access::In)),
            KernelArg::param(op.buf("position", DType::U32, Access::In)),
            KernelArg::param(op.buf("result", DType::F32, Access::Out)),
        ];
        let n = op.dim("n_tok");
        let capacity = op.dim("n_slots");
        args.push(KernelArg::dim_u32(DimExpr::Param(n)));
        args.push(KernelArg::dim_u32(DimExpr::Param(capacity)));
        op.kernel_1d(module, &c.op, n, 32, args);
    });
    g.step_program("forward", false, |p| {
        for j in 0..2 {
            p.call(op, |c| {
                let idx = if swap { 1 - j } else { j };
                c.buf(state[j])
                    .buf(x)
                    .buf(w)
                    .buf(indices[idx])
                    .buf(positions)
                    .buf(y[j])
                    .dim(tokens)
                    .dim(slots.clone());
            });
        }
    });
    g.verify().unwrap().into_inner()
}

#[test]
fn distinguish_history_writes_even_when_the_current_output_agrees() {
    example("state", |dir| {
        let source = flagship_dir("causal_conv1d_pdl");
        let mut kernel = Kernel::load(&source, "");
        // Standalone dispatch exercises the same convolution without PDL.
        kernel.launch.pdl = false;
        kernel.launch.pdl_dependent.clear();
        kernel.ptx = kernel
            .ptx
            .lines()
            .filter(|line| !line.contains("griddepcontrol."))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let model = dir.join("reference.json");
        write(&model, &two_histories(&kernel.spec));
        let ptx = dir.join("conv.ptx");
        let spec = dir.join("conv.spec.json");
        let launch = dir.join("conv.launch.json");
        fs::write(&ptx, &kernel.ptx).unwrap();
        write(&spec, &kernel.spec);
        write(&launch, &kernel.launch);
        let c = compile_kernel(&dir, "conv", &ptx, &spec, &launch);
        let sample = dir.join("sample.json");
        write(
            &sample,
            &json!({"dims":{"tokens":1,"slots":4},"buffers":{
                "x":vec![3.;32],"w":vec![1.;64],"slot_ids_a":[1],"slot_ids_b":[2],"positions":[0],
                "state_inout_a":vec![0.;128],"state_inout_b":vec![0.;128]
            }}),
        );
        let args = ["--sample", sample.to_str().unwrap()];
        let path = dir.join("program.json");
        write_local_graph(&path, &history_graph(&c, false, None));
        let r = run_model(&model, &path, &args, 0);
        write(path.with_extension("report.json"), &r);
        assert_eq!(
            r["sample"]["outputs"]["state_inout_a"]["absolute_error"],
            0.
        );
        assert_eq!(
            r["cases"][0]["outputs"]["state_inout_a"]["launches"],
            json!([0])
        );
        assert_eq!(
            r["cases"][0]["outputs"]["state_inout_b"]["launches"],
            json!([1])
        );
        let conditional = run_model(&model, &path, &["--inductive"], 2);
        assert_eq!(conditional["state_induction"]["one_step_verdict"], "PASS");
        assert!(
            conditional["failures"]
                .to_string()
                .contains("strict finite")
        );
        for (radius, closed) in [(3., true), (8., false)] {
            let mut bounded: Value = read(&model);
            bounded["numerics"]["tolerance"] =
                json!({"abs_tol":1e-5, "rel_tol":0., "scale":"exact"});
            for p in bounded["params"].as_array_mut().unwrap() {
                let max = match p["name"].as_str().unwrap() {
                    "state_inout_a" | "state_inout_b" => 4.,
                    "x" => radius,
                    "w" => 1.,
                    _ => continue,
                };
                p["value_range"] = json!({"min":-max,"max":max});
            }
            let contract = dir.join(if closed { "bounded.json" } else { "wider.json" });
            write(&contract, &bounded);
            let report = run_model(&contract, &path, &[], 0);
            write(contract.with_extension("report.json"), &report);
            assert!(report.get("state_induction").is_none());
            let sequence = run_model(
                &contract,
                &path,
                &["--inductive"],
                if closed { 0 } else { 2 },
            );
            write(contract.with_extension("inductive.report.json"), &sequence);
            assert_eq!(sequence["state_induction"]["one_step_verdict"], "PASS");
            assert_eq!(sequence["state_induction"]["verdict"], sequence["verdict"]);
            assert_eq!(sequence["cases"], report["cases"]);
            for y in ["y_a", "y_b"] {
                assert_eq!(sequence["cases"][0]["error_bounds"][y]["certified"], true);
            }
            for state in ["state_inout_a", "state_inout_b"] {
                let range = &report["cases"][0]["state_ranges"][state];
                assert_eq!(range["next_input_range_certified"], closed, "{report}");
                assert_eq!(range["zero_error_certified"], true);
                assert_eq!(range["max_abs_error"], 0.);
                if !closed {
                    assert!(sequence["failures"].to_string().contains(state));
                }
                assert_eq!(
                    range["post_step"]["max"],
                    json!(if closed { 4. } else { 8. })
                );
            }
        }
        // Consecutive calls can move between the single-token and batch
        // paths. The same state relation must hold on both sides of the cut.
        let mut dispatch: Value = read(&path);
        let launch = &dispatch["ops"][0]["launches"][0];
        let guarded = |min, max| {
            let mut l = launch.clone();
            l["when"] = json!({"param":6,"min":min,"max":max});
            l
        };
        dispatch["ops"][0]["launches"] = json!([guarded(1, 1), guarded(2, 1024)]);
        let split = dir.join("dispatch.json");
        write(&split, &dispatch);
        let r = run_model(&dir.join("bounded.json"), &split, &["--inductive"], 0);
        write(split.with_extension("inductive.report.json"), &r);
        assert_eq!(r["state_induction"]["relation"], "exact");
        assert_eq!(r["cases"][0]["bounds"]["tokens"], json!([1, 1]));
        assert_eq!(r["cases"][1]["bounds"]["tokens"], json!([2, 1024]));
        for case in r["cases"].as_array().unwrap() {
            for state in ["state_inout_a", "state_inout_b"] {
                assert_eq!(case["state_ranges"][state]["zero_error_certified"], true);
            }
        }
        let fixed = dir.join("fixed.json");
        let mut fixed_model: Value = read(&model);
        fixed_model["dims"]["slots"] = json!({"eq":4});
        write(&fixed, &fixed_model);
        let path = dir.join("carry.json");
        write_local_graph(&path, &history_graph(&c, false, Some(4)));
        let r = run_model(&fixed, &path, &[], 0);
        write(path.with_extension("report.json"), &r);
        assert_eq!(
            r["cases"][0]["state_ranges"]["state_inout_a"]["next_input_range_certified"],
            true
        );
        let path = dir.join("wrong_capacity.json");
        write_local_graph(&path, &history_graph(&c, false, Some(5)));
        let wrong = run_model(&fixed, &path, &[], 1);
        assert!(wrong["failures"].to_string().contains("slots"), "{wrong}");
        write(path.with_extension("report.json"), &wrong);
        let path = dir.join("swapped.json");
        write_local_graph(&path, &history_graph(&c, true, None));
        let wrong = run_model(&model, &path, &args, 1);
        write(path.with_extension("report.json"), &wrong);
        let failed = run_model(&dir.join("bounded.json"), &path, &["--inductive"], 1);
        assert_eq!(failed["state_induction"]["one_step_verdict"], "FAIL");
        let replay = &wrong["sample"]["outputs"];
        assert_eq!(replay["y_a"]["absolute_error"], 0.);
        assert_eq!(replay["y_b"]["absolute_error"], 0.);
        assert_eq!(replay["state_inout_a"]["flat_index"], 32);
        assert_eq!(replay["state_inout_a"]["reference"], 3.);
        assert_eq!(replay["state_inout_a"]["stored"], 0.);
        assert_eq!(replay["state_inout_b"]["absolute_error"], 3.);
        let failures = wrong["failures"].to_string();
        for name in ["state_inout_a", "state_inout_b", "slot_ids_a", "slot_ids_b"] {
            assert!(failures.contains(name), "{wrong}");
        }

        let run = |state: Vec<u8>, slot: u32, pos: u32, x: f32| {
            let inputs = ConcreteInputs {
                dims: BTreeMap::from([("tokens".into(), 1), ("slots".into(), 4)]),
                scalars_u64: BTreeMap::from([("n_tok".into(), 1), ("n_slots".into(), 4)]),
                raw_buffers: BTreeMap::from([
                    ("state_inout".into(), state),
                    ("slot_ids".into(), slot.to_le_bytes().to_vec()),
                    ("positions".into(), pos.to_le_bytes().to_vec()),
                    ("x".into(), x.to_le_bytes().repeat(32)),
                    ("w".into(), 1f32.to_le_bytes().repeat(64)),
                    ("y".into(), vec![0; 128]),
                ]),
                ..Default::default()
            };
            let reference = eval_op_spec_encoded(&kernel.spec, &inputs).unwrap();
            let actual = kernel.simulate(&inputs);
            for name in ["state_inout", "y"] {
                assert_eq!(actual[name], reference[name]);
            }
            (actual["state_inout"].clone(), actual["y"].clone())
        };
        let initial = 0f32.to_le_bytes().repeat(4 * 32);
        let (correct, ya) = run(initial.clone(), 1, 0, 3.);
        let (misdirected, yb) = run(initial.clone(), 2, 0, 3.);
        assert_eq!(ya, yb);
        assert_ne!(correct, misdirected);
        assert_eq!(&correct[..128], &initial[..128]);
        assert_eq!(&correct[256..], &initial[256..]);
        assert_eq!(run(correct.clone(), 0, 1, 7.).0, correct);
        assert_eq!(run(correct.clone(), 4, 1, 7.).0, correct);
        assert_eq!(run(correct, 1, 1, 2.).1, 5f32.to_le_bytes().repeat(32));
        assert_eq!(run(misdirected, 1, 1, 2.).1, 2f32.to_le_bytes().repeat(32));
    });
}

#[test]
fn reject_omitted_history_updates_wrong_values_and_late_loads() {
    let k = Kernel::load(&flagship_dir("causal_conv1d_pdl"), "");
    let write = "st.global.f32 [%rd18], %f2;";
    let load = "ld.global.f32 %f4, [%rd18];";
    for (ptx, verdict, code) in [
        (
            k.ptx.replace(write, "st.global.f32 [%rd18], %f0;"),
            Verdict::Fail,
            "StoredExprMismatch",
        ),
        (
            k.ptx.replace(write, &format!("@%p3 {write}")),
            Verdict::Fail,
            "IncompleteOutputCoverage",
        ),
        (
            k.ptx
                .replace(write, "")
                .replace("setp.ne.u32 %p3", &format!("{write}\n    setp.ne.u32 %p3")),
            Verdict::Inconclusive,
            "UnprovedStateUpdate",
        ),
    ] {
        assert!(ptx.contains(load));
        let report = verify_ptx(&ptx, &k.spec, &k.launch, &VerifyConfig::default());
        assert_eq!(report.verdict, verdict, "{report:#?}");
        assert!(
            report
                .failures
                .iter()
                .any(|d| d.code == code && d.message.contains("state_inout")),
            "{report:#?}"
        );
    }
}
