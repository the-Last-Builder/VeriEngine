#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::*;

fn program(candidate: &OpCandidate) -> StepGraph {
    let mut g = StepBuilder::new();
    let [x, r] = ["x", "r"].map(|name| g.input(name, DType::BF16, [32, 32]));
    let b = g.weight("b", DType::BF16, [16, 32]);
    let h = g.workspace("sum", DType::BF16, [32, 32]);
    let c = g.output("c", DType::F32, [32, 16]);
    let [add, multiply] = [0, 1].map(|i| {
        let m = &candidate.patch.modules[i];
        let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
        let (entry, grid, dt) = if i == 0 {
            ("residual_add", [32, 1, 1], DType::BF16)
        } else {
            ("tiled_gemm_bf16", [2, 2, 1], DType::F32)
        };
        g.op(entry, |op| {
            let lhs = op.buf("lhs", DType::BF16, Access::In);
            let rhs = op.buf("rhs", DType::BF16, Access::In);
            let dst = op.buf("dst", dt, Access::Out);
            op.kernel(
                module,
                entry,
                grid.map(DimExpr::Const),
                [32, 1, 1],
                vec![
                    KernelArg::param(lhs),
                    KernelArg::param(rhs),
                    KernelArg::param(dst),
                ],
            );
        })
    });
    g.step_program("forward", false, |p| {
        p.call(add, |call| {
            call.buf(x).buf(r).buf(h);
        });
        p.call(multiply, |call| {
            call.buf(h).buf(b).buf(c);
        });
    });
    g.verify().unwrap().into_inner()
}

#[test]
fn a_rounded_input_reaches_the_tensor_core_accumulator() {
    example("contraction", |dir| {
        let gemm = flagship_dir("tiled_gemm_bf16");
        let mut model: Value = read(gemm.join("spec.json"));
        model["op_name"] = json!("residual_projection");
        let params = model["params"].as_array_mut().unwrap();
        params[0]["name"] = json!("x");
        params.insert(1, params[0].clone());
        params[1]["name"] = json!("r");
        for p in &mut params[..3] {
            p["value_range"] = json!({"min":-1.0,"max":1.0});
        }
        model["math"].as_array_mut().unwrap().insert(
            0,
            json!({
                "op":"pointwise","out":"a","func":"add","inputs":["x","r"]
            }),
        );
        model["numerics"]["tolerance"] = json!({"abs_tol":0.26});
        let spec = dir.join("model.json");
        write(&spec, &model);
        let add = fs::read_to_string(template().join("residual_add_bf16.ptx"))
            .unwrap()
            .replace(", .param .u32 n_rows", "")
            .replace("ld.param.u32 %r0, [n_rows];", "mov.u32 %r0, 32;");
        fs::write(dir.join("add.ptx"), add).unwrap();
        let mut launch: Value = read(template().join("residual_add.launch.json"));
        launch["arg_map"] = json!(["x", "r", "a"]);
        launch["grid"][0] = json!("32");
        write(dir.join("add.launch.json"), &launch);
        let request = dir.join("request.json");
        write(
            &request,
            &json!({"after":"a","storage":{"a":"bf16"},"stages":[
                {"ptx":"add.ptx","launch":"add.launch.json"},
                {"ptx":gemm.join("kernel.ptx"),"launch":gemm.join("launch.json")}
            ]}),
        );
        let dest = dir.join("split");
        let built = compile(&spec, &request, &dest, 0);
        let graph = dir.join("step.json");
        write_local_graph(&graph, &program(&read(dest.join("candidate.json"))));
        // Each addition rounds 1 + 2^-8 down to 1. Accumulation over 32
        // entries gives exactly 32 instead of 32 + 1/8.
        let input = dir.join("sample.json");
        write(
            &input,
            &json!({"dims":{},"buffers":{
                "x":vec![0.5;1024],"r":vec![0.50390625;1024],"b":vec![1.;512]
            }}),
        );
        let result = run_model(&spec, &graph, &["--sample", input.to_str().unwrap()], 0);
        write(graph.with_extension("report.json"), &result);
        let bounds = &result["cases"][0]["error_bounds"];
        assert_eq!(bounds, &built["error_bounds"]);
        let c = &result["sample"]["outputs"]["c"];
        assert_eq!(c["reference"], 32.125);
        assert_eq!(c["stored"], 32.);
        assert_eq!(c["absolute_error"], 0.125);
        assert!(bounds["c"]["max_abs_error"].as_f64().unwrap() >= 0.125);
    });
}
