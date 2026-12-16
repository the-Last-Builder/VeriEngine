#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::*;

// Reuse the three existing implementations of the normalization. Give
// each the same two FP32 output stores, including the live residual branch.
fn branch_kernel(path: &Path) -> String {
    let src = fs::read_to_string(path)
        .unwrap()
        .replace(
            "y, .param .u32 n_rows",
            "y, .param .u64 z, .param .u32 n_rows",
        )
        .replace("%rd<11>", "%rd<13>")
        .replace(
            "ld.param.u64 %rd3, [y];",
            "ld.param.u64 %rd3, [y];\n    ld.param.u64 %rd11, [z];",
        );
    let (body, _) = src.split_once("    cvt.rn.bf16.f32 %h3").unwrap();
    body.to_owned()
        + r#"    mul.wide.u32 %rd4, %r1, 128;
    mad.wide.u32 %rd5, %r2, 4, %rd4;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd12, %rd11, %rd5;
    st.global.f32 [%rd8], %f15;
    add.f32 %f4, %f3, %f15;
    st.global.f32 [%rd12], %f4;
L_DONE:
    ret;
}
"#
}

fn fused(dir: &Path, model: &Path) -> OpCandidate {
    fs::write(
        dir.join("whole.ptx"),
        branch_kernel(&fixture().join("kernel.ptx")),
    )
    .unwrap();
    fs::copy(fixture().join("launch.json"), dir.join("whole.launch.json")).unwrap();
    fs::copy(model, dir.join("whole.spec.json")).unwrap();
    compile_kernel(
        dir,
        "whole",
        &dir.join("whole.ptx"),
        model,
        &dir.join("whole.launch.json"),
    )
}

fn split(dir: &Path, model: &Path, request_name: &str) -> OpCandidate {
    let mut req = request(request_name);
    let src = Path::new(req["stages"][1]["ptx"].as_str().unwrap());
    let after = req["after"].as_str().unwrap().to_owned();
    let ptx = dir.join(format!("{after}.ptx"));
    fs::write(&ptx, branch_kernel(src)).unwrap();
    req["stages"][1]["ptx"] = json!(ptx);
    let manifest = dir.join(format!("{after}.json"));
    write(&manifest, &req);
    let output = dir.join(after);
    compile(model, &manifest, &output, 0);
    read(output.join("candidate.json"))
}

// Keep the normalization's y store in the producer, send h through one
// local and move the final addition into an ordinary two-input kernel.
fn split_after_y(dir: &Path, model: &Path) -> OpCandidate {
    let producer = branch_kernel(&fixture().join("kernel.ptx"))
        .replace("add.f32 %f4, %f3, %f15;", "mov.f32 %f4, %f3;");
    let mut first: Value = read(fixture().join("launch.json"));
    first["arg_map"] = json!(["x", "r", "w", "y", "h", "n_rows"]);
    fs::write(dir.join("norm.ptx"), producer).unwrap();
    write(dir.join("norm.launch.json"), &first);
    let addition = fs::read_to_string(template().join("residual_add_f32.ptx")).unwrap();
    let (head, _) = addition.split_once("    ld.global.b16").unwrap();
    let consumer = head
        .replace(" %r1, 64;", " %r1, 128;")
        .replace(" %r2, 2,", " %r2, 4,")
        + r#"    ld.global.f32 %f0, [%rd6];
    ld.global.f32 %f1, [%rd7];
    add.f32 %f3, %f0, %f1;
    st.global.f32 [%rd8], %f3;
L_DONE:
    ret;
}
"#;
    let mut second: Value = read(template().join("residual_add.launch.json"));
    second["arg_map"] = json!(["h", "y", "z", "n_rows"]);
    fs::write(dir.join("sum.ptx"), consumer).unwrap();
    write(dir.join("sum.launch.json"), &second);
    let manifest = dir.join("y.json");
    write(
        &manifest,
        &json!({"after":"y","stages":[
            {"ptx":"norm.ptx","launch":"norm.launch.json"},
            {"ptx":"sum.ptx","launch":"sum.launch.json"}
        ]}),
    );
    let output = dir.join("y");
    compile(model, &manifest, &output, 0);
    let candidate: OpCandidate = read(output.join("candidate.json"));
    assert_eq!(candidate.patch.locals.len(), 1);
    assert_eq!(candidate.patch.locals[0].name, "h");
    candidate
}

// Split the first stage a second time. The original residual is already
// visible at that stage's boundary, so the nested cut must add no locals.
fn split_normalization(dir: &Path) -> OpCandidate {
    let mut req = request("request.json");
    let normalizer = fs::read_to_string(template().join("rmsnorm_f32.ptx"))
        .unwrap()
        .replace(" %r1, 64;", " %r1, 128;")
        .replace(" %r2, 2,", " %r2, 4,")
        .replace(
            "    cvt.rn.bf16.f32 %h3, %f15;\n    st.global.b16 [%rd8], %h3;",
            "    st.global.f32 [%rd8], %f15;",
        );
    fs::write(dir.join("normalize.ptx"), normalizer).unwrap();
    req["stages"][1]["ptx"] = json!("normalize.ptx");
    let manifest = dir.join("normalize.json");
    write(&manifest, &req);
    let output = dir.join("normalize");
    compile(&dir.join("y/producer.spec.json"), &manifest, &output, 0);
    let prefix: OpCandidate = read(output.join("candidate.json"));
    assert!(prefix.patch.locals.is_empty());
    prefix
}

// Use an ordinary workspace for a residual shared by independent calls.
// A supplied tail moves the final addition into its own call.
fn graph(c: &OpCandidate, tail: Option<&OpCandidate>) -> StepGraph {
    let separate = c.patch.modules.len() == 2;
    let mut g = StepBuilder::new();
    let rows = g.var("rows", 4096);
    let shape = [DimExpr::var(rows), DimExpr::Const(32)];
    let x = g.input("x", DType::BF16, shape.clone());
    let r = g.input("r", DType::BF16, shape.clone());
    let w = g.weight("w", DType::BF16, [32]);
    let y = g.output("y", DType::F32, shape.clone());
    let z = g.output("z", DType::F32, shape.clone());
    let modules: Vec<_> = c
        .patch
        .modules
        .iter()
        .map(|m| g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm))
        .collect();
    let first = if separate {
        let tmp = g.workspace("temporary", DType::F32, shape);
        let add = g.op("addition", |op| {
            let lhs = op.buf("lhs", DType::BF16, Access::In);
            let rhs = op.buf("rhs", DType::BF16, Access::In);
            let sum = op.buf("sum", DType::F32, Access::Out);
            let n = op.dim("count");
            op.kernel_1d(
                modules[0],
                "residual_add",
                n,
                32,
                vec![
                    KernelArg::param(lhs),
                    KernelArg::param(rhs),
                    KernelArg::param(sum),
                    KernelArg::dim_u32(DimExpr::Param(n)),
                ],
            );
        });
        Some((add, tmp))
    } else {
        None
    };
    let sum = tail.map(|tail| {
        let m = &tail.patch.modules[1];
        let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
        g.op("final_addition", |op| {
            let h = op.buf("residual", DType::F32, Access::In);
            let y = op.buf("normalized", DType::F32, Access::In);
            let z = op.buf("sum", DType::F32, Access::Out);
            let n = op.dim("count");
            op.kernel_1d(
                module,
                "residual_add",
                n,
                32,
                vec![
                    KernelArg::param(h),
                    KernelArg::param(y),
                    KernelArg::param(z),
                    KernelArg::dim_u32(DimExpr::Param(n)),
                ],
            );
        })
    });
    let norm = g.op(&c.op, |op| {
        let mut args = Vec::new();
        if separate {
            args.push(KernelArg::param(op.buf("sum", DType::F32, Access::In)));
        } else {
            args.push(KernelArg::param(op.buf("x", DType::BF16, Access::In)));
            args.push(KernelArg::param(op.buf("r", DType::BF16, Access::In)));
        }
        args.push(KernelArg::param(op.buf("w", DType::BF16, Access::In)));
        args.push(KernelArg::param(op.buf("y", DType::F32, Access::Out)));
        if sum.is_none() {
            args.push(KernelArg::param(op.buf("z", DType::F32, Access::Out)));
        }
        let n = op.dim("n_rows");
        args.push(KernelArg::dim_u32(DimExpr::Param(n)));
        op.kernel_1d(
            *modules.last().unwrap(),
            if separate {
                "rmsnorm"
            } else {
                "residual_rmsnorm_bf16"
            },
            n,
            32,
            args,
        );
    });
    g.step_program("forward", false, |p| {
        if let Some((add, tmp)) = first {
            p.call(add, |c| {
                c.buf(x).buf(r).buf(tmp).dim(rows);
            });
            p.call(norm, |c| {
                c.buf(tmp).buf(w).buf(y);
                if sum.is_none() {
                    c.buf(z);
                }
                c.dim(rows);
            });
            if let Some(sum) = sum {
                p.call(sum, |c| {
                    c.buf(tmp).buf(y).buf(z).dim(rows);
                });
            }
        } else {
            p.call(norm, |c| {
                c.buf(x).buf(r).buf(w).buf(y).buf(z).dim(rows);
            });
        }
    });
    g.verify().unwrap().into_inner()
}

// Change just the final sum from h + y to h + h. All three kernels
// remain valid, and the observable y retains its correct binding.
fn check_wrong_sum(dir: &Path) {
    let mut wrong: Value = read(dir.join("independent.json"));
    let args = &mut wrong["programs"][0]["calls"][2]["args"];
    args[1] = args[0].clone();
    let path = dir.join("wrong_sum.json");
    write(&path, &wrong);
    let invalid = run_model(&dir.join("model.json"), &path, &[], 1);
    write(path.with_extension("report.json"), &invalid);
    let bounded = run_model(&dir.join("bounded.json"), &path, &[], 1);
    write(path.with_extension("bounded.report.json"), &bounded);
    assert_eq!(
        bounded["cases"][0]["outputs"],
        invalid["cases"][0]["outputs"]
    );
    assert!(bounded["cases"][0]["budget_verdict"].is_null());
    assert_eq!(invalid["failures"][0]["code"], "ModelFunction", "{invalid}");
    let outputs = &invalid["cases"][0]["outputs"];
    assert_eq!(outputs["y"]["math_verdict"], "PASS");
    assert_eq!(outputs["z"]["math_verdict"], "FAIL");
    assert_eq!(outputs["z"]["expected_inputs"], json!(["r", "w", "x"]));
    assert_eq!(outputs["z"]["actual_inputs"], json!(["r", "x"]));
    assert_eq!(outputs["z"]["launches"], json!([0, 2]));
    let issue = invalid["failures"][0]["message"].as_str().unwrap();
    assert!(
        issue.contains("output `z`") && issue.contains("missing [\"w\"]"),
        "{issue}"
    );
}

// One row uses the fused kernel. Larger inputs dispatch a pair of kernels
// with a rounded intermediate. Exercise both sides of the inclusive guard.
fn check_dispatch(dir: &Path) {
    let single: Value = read(dir.join("fused.json"));
    let mut graph: Value = read(dir.join("bf16.json"));
    graph["modules"]
        .as_array_mut()
        .unwrap()
        .push(single["modules"][0].clone());
    let launches = graph["ops"][0]["launches"].as_array_mut().unwrap();
    for launch in &mut *launches {
        launch["when"] = json!({"param":5,"min":2,"max":4096});
    }
    let mut fast = single["ops"][0]["launches"][0].clone();
    fast["action"]["Kernel"]["module"] = json!(2);
    fast["when"] = json!({"param":5,"min":1,"max":1});
    launches.insert(0, fast);
    let path = dir.join("dispatch.json");
    write(&path, &graph);
    let contract = dir.join("bounded.json");
    let sample = dir.join("sample.json");
    for n in [1, 2] {
        write(
            &sample,
            &json!({"dims":{"rows":n},"buffers":{
                "x":vec![1.;n*32],"r":([1.,1.0078125].repeat(n*16)),"w":vec![1.;32]
            }}),
        );
        let r = run_model(&contract, &path, &["--sample", sample.to_str().unwrap()], 2);
        assert_eq!(r["cases"][0]["budget_verdict"], "PASS");
        assert_eq!(r["cases"][1]["budget_verdict"], "INCONCLUSIVE");
        assert_eq!(r["cases"][0]["outputs"]["z"]["launches"], json!([0]));
        assert_eq!(r["cases"][1]["outputs"]["z"]["launches"], json!([0, 1]));
        assert_eq!(r["sample"]["region"], n - 1);
        assert_eq!(r["sample"]["budget_verdict"], "PASS");
        let difference = r["sample"]["outputs"]["z"]["absolute_error"]
            .as_f64()
            .unwrap();
        assert_eq!(difference > 0.001, n == 2);
        if n == 2 {
            write(path.with_extension("bounded.report.json"), &r);
        }
    }
}

#[test]
fn one_model_covers_independent_ops_fusion_and_a_new_cut_after_the_reduction() {
    example("branch", |dir| {
        let model = dir.join("model.json");
        fs::copy(template().join("residual_branch.spec.json"), &model).unwrap();
        let bounded = dir.join("bounded.json");
        write(&bounded, &bounded_branch());
        let spec = fs::read(&model).unwrap();
        let a = fused(&dir, &model);
        let b = split(&dir, &model, "request.json");
        let c = split(&dir, &model, "request_inv_rms.json");
        let one = graph(&a, None);
        let two = graph(&b, None);
        let recut = apply_patch(&one, &c.op, &c.patch).unwrap().into_inner();
        let d = split_after_y(&dir, &model);
        let three = graph(&split_normalization(&dir), Some(&d));
        let shared = apply_patch(&one, &d.op, &d.patch).unwrap().into_inner();
        let mut baseline = None;
        for (name, candidate, count, launches) in [
            ("independent", &three, 3, 3),
            ("two_calls", &two, 2, 2),
            ("fused", &one, 1, 1),
            ("recut", &recut, 1, 2),
            ("shared", &shared, 1, 2),
        ] {
            assert_eq!(graph_ir(candidate).programs[0].calls.len(), count);
            let path = dir.join(format!("{name}.json"));
            write_local_graph(&path, candidate);
            let result = run_model(&model, &path, &[], 0);
            write(path.with_extension("report.json"), &result);
            let numeric = run_model(&bounded, &path, &[], 0);
            write(path.with_extension("bounded.report.json"), &numeric);
            assert_eq!(
                result["contract"]["finite_policy"],
                "conditional_on_no_overflow"
            );
            assert_eq!(numeric["contract"]["finite_policy"], "strict");
            assert_eq!(numeric["cases"][0]["budget_verdict"], "PASS");
            let bounds = &numeric["cases"][0]["error_bounds"];
            assert_eq!(
                baseline.get_or_insert_with(|| bounds.clone()),
                bounds,
                "{name}"
            );
            assert_eq!(
                result["cases"][0]["launches"].as_array().unwrap().len(),
                launches
            );
            for output in ["y", "z"] {
                let observed = &result["cases"][0]["outputs"][output];
                assert_eq!(observed["math_verdict"], "PASS");
                assert_eq!(observed["expected_inputs"], json!(["r", "w", "x"]));
                assert_eq!(observed["actual_inputs"], observed["expected_inputs"]);
                let path = &observed["launches"];
                assert_eq!(
                    *path,
                    if launches == 1 || (name == "shared" && output == "y") {
                        json!([0])
                    } else if launches == 3 && output == "z" {
                        json!([0, 1, 2])
                    } else {
                        json!([0, 1])
                    }
                );
            }
        }
        check_wrong_sum(&dir);
        let rounded = dir.join("rounded");
        fs::create_dir(&rounded).unwrap();
        let c = split(&rounded, &model, "request_bf16.json");
        let path = dir.join("bf16.json");
        write_local_graph(
            &path,
            &apply_patch(&one, &c.op, &c.patch).unwrap().into_inner(),
        );
        let result = run_model(&model, &path, &[], 0);
        write(path.with_extension("report.json"), &result);
        let numeric = run_model(&bounded, &path, &[], 2);
        write(path.with_extension("bounded.report.json"), &numeric);
        check_dispatch(&dir);
        let out = Command::new(cli_bin())
            .arg("verify")
            .arg("--spec")
            .arg(&bounded)
            .arg("--graph")
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        let facts = String::from_utf8(out.stdout).unwrap();
        assert!(facts.contains("math=PASS budget=INCONCLUSIVE"), "{facts}");
        assert!(facts.contains("certified=false"), "{facts}");
        assert!(facts.lines().last().unwrap().starts_with("INCONCLUSIVE"));
        assert_eq!(numeric["cases"][0]["math_verdict"], "PASS");
        assert_eq!(numeric["cases"][0]["budget_verdict"], "INCONCLUSIVE");
        assert_eq!(fs::read(&model).unwrap(), spec);
        let whole = Kernel::load(&dir, "whole");
        for n in [1, 3, 32] {
            let mut i = inputs(n);
            for name in ["y", "z"] {
                i.raw_buffers.insert(name.into(), vec![0; n * 32 * 4]);
            }
            let expected = whole.simulate(&i);
            for cut in ["h", "inv_rms", "y", "normalize"] {
                let mut input = i.clone();
                let d = dir.join(cut);
                input.raw_buffers.insert("h".into(), vec![0; n * 32 * 4]);
                if cut == "inv_rms" {
                    input.raw_buffers.insert("inv_rms".into(), vec![0; n * 4]);
                }
                input.raw_buffers = Kernel::load(&d, "producer").simulate(&input);
                let mut got = Kernel::load(&d, "consumer").simulate(&input);
                if cut == "normalize" {
                    input.raw_buffers = got;
                    got = Kernel::load(&dir.join("y"), "consumer").simulate(&input);
                }
                for name in ["y", "z"] {
                    assert!(
                        got.contains_key(name),
                        "cut {cut}, missing {name}, producer {:?}, consumer {:?}",
                        input.raw_buffers.keys(),
                        got.keys()
                    );
                    assert_eq!(expected[name], got[name]);
                }
            }
        }
    });
}

fn bounded_branch() -> Value {
    let mut model: Value = read(template().join("residual_branch.spec.json"));
    for p in &mut model["params"].as_array_mut().unwrap()[..3] {
        p["value_range"] = json!({"min":0.75,"max":1.25});
    }
    model["numerics"]["tolerance"] = json!({"abs_tol":0.02});
    model
}

#[test]
fn carry_producer_rounding_to_both_observables_and_check_each_budget() {
    let dir = temp_dir("graph-rounding");
    let model = dir.join("model.json");
    let mut spec = bounded_branch();
    write(&model, &spec);
    let base = graph(&fused(&dir, &model), None);
    let graph_path = dir.join("delivered.json");
    let shared = split_after_y(&dir, &model);
    let g = apply_patch(&base, &shared.op, &shared.patch)
        .unwrap()
        .into_inner();
    write(&graph_path, &g);
    let shared_report = run_model(&model, &graph_path, &[], 0);
    let independent = graph(&split_normalization(&dir), Some(&shared));
    write(&graph_path, &independent);
    let report = run_model(&model, &graph_path, &[], 0);
    assert_eq!(
        report["cases"][0]["error_bounds"],
        shared_report["cases"][0]["error_bounds"]
    );
    for (request, separate) in [("request.json", true), ("request_inv_rms.json", false)] {
        let c = split(&dir, &model, request);
        let g = if separate {
            graph(&c, None)
        } else {
            apply_patch(&base, &c.op, &c.patch).unwrap().into_inner()
        };
        write(&graph_path, &g);
        let report = run_model(&model, &graph_path, &[], 0);
        let bounds = &report["cases"][0]["error_bounds"];
        assert_eq!(*bounds, shared_report["cases"][0]["error_bounds"]);
        for name in ["y", "z"] {
            assert_eq!(bounds[name]["certified"], true);
            assert!(bounds[name]["max_abs_error"].as_f64().unwrap() < 1.0e-5);
        }
    }
    let rounded = dir.join("rounded");
    fs::create_dir(&rounded).unwrap();
    let manifest = rounded.join("h.json");
    let mut req = request("request_bf16.json");
    let kernel = rounded.join("branch.ptx");
    fs::write(
        &kernel,
        branch_kernel(Path::new(req["stages"][1]["ptx"].as_str().unwrap())),
    )
    .unwrap();
    req["stages"][1]["ptx"] = json!(kernel);
    write(&manifest, &req);
    let out = rounded.join("h");
    let strict = compile(&model, &manifest, &out, 2);
    assert!(!out.exists());
    let bounds = &strict["error_bounds"];
    assert_eq!(bounds["y"]["certified"], true);
    assert_eq!(bounds["z"]["certified"], false);
    assert_eq!(strict["failures"].as_array().unwrap().len(), 1);
    assert!(
        strict["failures"][0]["message"]
            .as_str()
            .unwrap()
            .contains("output `z`")
    );
    assert!(bounds["z"]["max_abs_error"].as_f64().unwrap() > 0.02);

    // A separate contract has a looser tolerance for the second branch.
    spec["params"][4]["tolerance"] = json!({"abs_tol":0.03});
    let relaxed = dir.join("alternate.json");
    write(&relaxed, &spec);
    let accepted = compile(&relaxed, &manifest, &out, 0);
    let c: OpCandidate = read(out.join("candidate.json"));
    write(
        &graph_path,
        &apply_patch(&base, &c.op, &c.patch).unwrap().into_inner(),
    );
    let valid = run_model(&relaxed, &graph_path, &[], 0);
    assert_eq!(valid["cases"][0]["error_bounds"], accepted["error_bounds"]);
    let unchanged = run_model(&model, &graph_path, &[], 2);
    assert_eq!(unchanged["cases"][0]["error_bounds"], *bounds);
    assert_eq!(unchanged["failures"][0]["code"], "GraphToleranceUnproved");

    // Alternate exact and halfway additions at 2.0. Simulation is a
    // consistency check on the bound, never evidence for certification.
    let mut input = inputs(1);
    for name in ["x", "r", "w"] {
        input.raw_buffers.insert(
            name.into(),
            (0..32)
                .flat_map(|i| {
                    let value = if name == "r" && i % 2 == 1 {
                        1.0078125
                    } else {
                        1.0
                    };
                    f32_to_bf16_rn(value).to_le_bytes()
                })
                .collect(),
        );
    }
    for name in ["y", "z"] {
        input.raw_buffers.insert(name.into(), vec![0; 128]);
    }
    let expected = verikernel::spec::eval_op_spec(&read(&model), &input).unwrap();
    input.raw_buffers.insert("h".into(), vec![0; 64]);
    input.raw_buffers = Kernel::load(&out, "producer").simulate(&input);
    let actual = Kernel::load(&out, "consumer").simulate(&input);
    for name in ["y", "z"] {
        let max_error = actual[name]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&expected[name])
            .map(|(chunk, reference)| (f64::from(f32::from_le_bytes(*chunk)) - reference).abs())
            .fold(0.0, f64::max);
        assert!(max_error > 0.001);
        assert!(max_error <= bounds[name]["max_abs_error"].as_f64().unwrap());
    }
    // A verified consumer cannot impose an unproved intermediate precondition,
    // even if there is no output tolerance and no certificate is supplied.
    fs::remove_file(out.join("consumer.cubin.vkcert.json")).unwrap();
    let consumer = out.join("consumer.spec.json");
    let mut altered: Value = read(&consumer);
    assert_eq!(altered["params"][0]["name"], "h");
    altered["params"][0]["value_range"] = json!({"min":1.7,"max":1.9});
    write(&consumer, &altered);
    let mut unbudgeted = bounded_branch();
    unbudgeted["numerics"]
        .as_object_mut()
        .unwrap()
        .remove("tolerance");
    write(&model, &unbudgeted);
    let narrowed = run_model(&model, &graph_path, &[], 2);
    assert!(
        narrowed["failures"][0]["message"]
            .as_str()
            .unwrap()
            .contains("input `h` requires")
    );
    fs::remove_dir_all(dir).unwrap();
}
