#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::*;
use verikernel::graph::partition_after;
use verikernel::spec::SpecDType;

fn graph(c: &OpCandidate, residual: Option<(&OpCandidate, usize)>) -> StepGraph {
    let mut g = StepBuilder::new();
    let t = g.var("T", 128);
    let shape = [DimExpr::var(t), DimExpr::Const(32)];
    let mut args = ["q", "k", "v"].map(|name| g.input(name, DType::BF16, shape.clone()));
    let add = residual.map(|(addition, position)| {
        let m = &addition.patch.modules[0];
        let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
        let op = g.op("add_residual", |op| {
            let x = op.buf("x", DType::BF16, Access::In);
            let r = op.buf("r", DType::BF16, Access::In);
            let y = op.buf("y", DType::BF16, Access::Out);
            let n = op.dim("count");
            op.kernel_1d(
                module,
                "residual_add",
                n,
                32,
                vec![
                    KernelArg::param(x),
                    KernelArg::param(r),
                    KernelArg::param(y),
                    KernelArg::dim_u32(DimExpr::Param(n)),
                ],
            );
        });
        let r = g.input("r", DType::BF16, shape.clone());
        let tmp = g.workspace("temporary", DType::BF16, shape.clone());
        let x = std::mem::replace(&mut args[position], tmp);
        (op, x, r, tmp)
    });
    let [q, k, v] = args;
    let out = g.output("out", DType::BF16, shape);
    let m = &c.patch.modules[0];
    let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
    let op = g.op("attention", |op| {
        let mut args: Vec<_> = ["query", "key", "value"]
            .map(|name| KernelArg::param(op.buf(name, DType::BF16, Access::In)))
            .into();
        args.push(KernelArg::param(op.buf("result", DType::BF16, Access::Out)));
        let n = op.dim("length");
        args.push(KernelArg::dim_u32(DimExpr::Param(n)));
        op.kernel_1d(module, &c.op, n, 32, args);
    });
    g.step_program("forward", false, |p| {
        if let Some((add, x, r, tmp)) = add {
            p.call(add, |c| {
                c.buf(x).buf(r).buf(tmp).dim(t);
            });
        }
        p.call(op, |c| {
            c.buf(q).buf(k).buf(v).buf(out).dim(t);
        });
    });
    g.verify().unwrap().into_inner()
}

// Derive both interfaces directly from the attention model. The same PTX
// is also checked independently as two separate ops with different names.
fn compile_attention_cut(dir: &Path, model: &Path, input: &str, position: usize) -> Value {
    let mut first: Value = read(dir.join("addition.launch.json"));
    first["grid"][0] = json!("T");
    first["arg_map"] = json!([input, "r", "sum", "n_tok"]);
    let mut second: Value = read(dir.join("online.launch.json"));
    second["arg_map"] = json!(["q", "k", "v", "out", "n_tok"]);
    second["arg_map"][position] = json!("sum");
    write(dir.join("first.json"), &first);
    write(dir.join("second.json"), &second);
    let req = dir.join("request.json");
    write(
        &req,
        &json!({"after":"sum","storage":{"sum":"bf16"},"stages":[
            {"ptx":"addition.ptx","launch":"first.json"},
            {"ptx":"online.ptx","launch":"second.json"}
        ]}),
    );
    let output = dir.join("unproved");
    let result = compile(model, &req, &output, 2);
    assert!(!output.exists());
    result
}

// The attention kernel alone receives exact BF16 inputs. Feeding it a
// rounded sum changes the score or accumulator bound even for the same
// ideal input range. Reuse the existing residual implementation.
fn check_residual(dir: &Path, model: &Value, online: &OpCandidate, standalone: &Value) {
    let source = read(fixture().join("spec.json"));
    let cut = partition_after(
        &source,
        "h",
        &BTreeMap::from([("h".into(), SpecDType::Bf16)]),
    )
    .unwrap();
    let spec = dir.join("addition.spec.json");
    write(&spec, &cut.stages()[0]);
    let ptx = dir.join("addition.ptx");
    let launch = dir.join("addition.launch.json");
    fs::copy(template().join("residual_add_bf16.ptx"), &ptx).unwrap();
    fs::copy(template().join("residual_add.launch.json"), &launch).unwrap();
    let add = compile_kernel(dir, "addition", &ptx, &spec, &launch);
    // K is zero, so the second row is the exact mean of the two values.
    // For the V sum only the first addition rounds to BF16.
    let sample = dir.join("sample.json");
    let rows = |x: f64, y: f64| [vec![x; 32], vec![y; 32]].concat();
    write(
        &sample,
        &json!({"dims":{"T":2},"buffers":{
            "q":rows(0.,0.),"k":rows(0.,0.),"v":rows(1.,-1.),"r":rows(1.0078125,-0.9921875)
        }}),
    );
    for (name, input, position) in [("query_sum", "q", 0), ("value_sum", "v", 2)] {
        let mut reference = model.clone();
        reference["params"][position]["value_range"] = json!({"min":-2.0,"max":2.0});
        let mut residual = reference["params"][position].clone();
        residual["name"] = json!("r");
        reference["params"].as_array_mut().unwrap().push(residual);
        reference["math"][0][input] = json!("sum");
        reference["math"].as_array_mut().unwrap().insert(
            0,
            json!({
                "op":"pointwise","out":"sum","func":"add","inputs":[input,"r"]
            }),
        );
        let contract = dir.join(format!("{name}.spec.json"));
        write(&contract, &reference);
        let path = dir.join(format!("{name}.json"));
        write_local_graph(&path, &graph(online, Some((&add, position))));
        let r = run_model(&contract, &path, &[], 2);
        write(path.with_extension("report.json"), &r);
        let case = &r["cases"][0];
        let from_cut = compile_attention_cut(dir, &contract, input, position);
        assert_eq!(from_cut["error_bounds"], case["error_bounds"], "{from_cut}");
        assert_eq!(case["math_verdict"], "PASS", "{r}");
        assert_eq!(case["outputs"]["out"]["launches"], json!([0, 1]));
        assert_eq!(case["budget_verdict"], "INCONCLUSIVE", "{r}");
        let error = case["error_bounds"]["out"]["max_abs_error"]
            .as_f64()
            .unwrap_or_else(|| panic!("missing bound: {r}"));
        assert!(
            error > standalone["max_abs_error"].as_f64().unwrap(),
            "{name} {error}"
        );
        let args = ["--sample", sample.to_str().unwrap()];
        let replay = run_model(&contract, &path, &args, if input == "v" { 1 } else { 2 });
        write(path.with_extension("sample.report.json"), &replay);
        assert_eq!(replay["cases"], r["cases"]);
        let sample = &replay["sample"];
        assert_eq!(
            sample["input_sha256"],
            sha256_hex(&fs::read(dir.join("sample.json")).unwrap())
        );
        let y = &sample["outputs"]["out"];
        if input == "v" {
            assert_eq!(sample["budget_verdict"], "FAIL");
            assert_eq!(y["flat_index"], 32);
            assert_eq!(y["reference"], 1. / 128.);
            assert_eq!(y["stored"], 1. / 256.);
            assert_eq!(y["absolute_error"], 1. / 256.);
            assert_eq!(y["allowed_error"], 0.002 + 0.005 / 128.);
            assert!(y["absolute_error"].as_f64().unwrap() <= error);
            assert!(
                replay["failures"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|d| d["code"] == "SampleToleranceExceeded")
            );
        } else {
            assert_eq!(sample["budget_verdict"], "PASS");
            assert_eq!(y["absolute_error"], 0.);
        }
    }
}

#[test]
fn online_attention_meets_the_direct_sliding_window_contract() {
    example("attention", |dir| {
        let kernel = flagship_dir("online_softmax_swa_attn_bf16");
        for (src, dst) in [
            ("kernel.ptx", "online.ptx"),
            ("launch.json", "online.launch.json"),
            ("spec.json", "online.spec.json"),
        ] {
            fs::copy(kernel.join(src), dir.join(dst)).unwrap();
        }
        let c = compile_kernel(
            &dir,
            "online",
            &dir.join("online.ptx"),
            &dir.join("online.spec.json"),
            &dir.join("online.launch.json"),
        );
        let mut model: Value = read(kernel.join("spec.json"));
        model["op_name"] = json!("attention");
        for p in &mut model["params"].as_array_mut().unwrap()[..3] {
            p["value_range"] = json!({"min":-4.0,"max":4.0});
        }
        model["numerics"]["tolerance"] = json!({"abs_tol":2.0e-3,"rel_tol":5.0e-3});
        let spec = dir.join("model.json");
        write(&spec, &model);

        let path = dir.join("step.json");
        write_local_graph(&path, &graph(&c, None));
        let report = run_model(&spec, &path, &[], 0);
        write(path.with_extension("report.json"), &report);
        let region = &report["cases"][0];
        assert_eq!(region["outputs"]["out"]["launches"], json!([0]));
        assert_eq!(region["error_bounds"]["out"]["certified"], true);
        check_residual(&dir, &model, &c, &region["error_bounds"]["out"]);
        // Matching leaves are insufficient when the mathematical window changes.
        model["math"][0]["swa_window"] = json!(16);
        let spec = dir.join("wide.json");
        write(&spec, &model);
        let changed = run_model(&spec, &path, &[], 1);
        write(spec.with_extension("report.json"), &changed);
        assert_eq!(changed["cases"][0]["direct_ptx_check"], true);
        assert!(
            changed["failures"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["code"] == "MissingSwaWindowBound"),
            "{changed}"
        );
    });
}
