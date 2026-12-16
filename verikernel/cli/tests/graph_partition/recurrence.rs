#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::*;

#[test]
fn state_induction_rechecks_both_the_update_and_the_readout() {
    example("recurrence", |dir| {
        let spec = dir.join("update.spec.json");
        let model = dir.join("model.json");
        write(
            &model,
            &json!({
                "op_name":"update_rows",
                "params":[{"kind":"buffer","name":"state","dtype":"f32","shape":["64"],
                           "access":"in_out","value_range":{"min":-0.5,"max":0.5}},
                           {"kind":"buffer","name":"y","dtype":"f32","shape":["64"],"access":"out",
                            "tolerance":{"abs_tol":3e-6,"rel_tol":0.0,"scale":"exact"}}],
                "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32","require_finite":true,
                            "tolerance":{"abs_tol":1e-6,"rel_tol":0.0,"scale":"exact"}},
                "math":[{"op":"pointwise","func":"add","out":"y","inputs":["state","state"]},
                        {"op":"pointwise","func":"mul","out":"state","inputs":["state","state"]}]
            }),
        );
        let mut local: Value = read(&model);
        local["numerics"]
            .as_object_mut()
            .unwrap()
            .remove("tolerance");
        local["params"][1]
            .as_object_mut()
            .unwrap()
            .remove("tolerance");
        write(&spec, &local);
        let ptx = dir.join("update.ptx");
        let launch = dir.join("update.launch.json");
        fs::write(&ptx, include_str!("recurrence.ptx")).unwrap();
        write(
            &launch,
            &json!({"entry":"update_rows","target_sm":"sm_120a",
                              "block":[64,1,1],"grid":["1","1","1"]}),
        );
        let c = compile_kernel(&dir, "update", &ptx, &spec, &launch);
        let mut g = StepBuilder::new();
        let state = g.carry("state", DType::F32, [64]);
        let y = g.output("y", DType::F32, [64]);
        let m = &c.patch.modules[0];
        let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
        let op = g.op(&c.op, |op| {
            let s = op.buf("s", DType::F32, Access::InOut);
            let result = op.buf("result", DType::F32, Access::Out);
            op.kernel_1d(
                module,
                &c.op,
                1,
                64,
                vec![KernelArg::param(s), KernelArg::param(result)],
            );
        });
        g.step_program("forward", false, |p| {
            p.call(op, |a| {
                a.buf(state).buf(y);
            });
        });
        let path = dir.join("step.json");
        write_local_graph(&path, &g.verify().unwrap().into_inner());
        let sample = dir.join("sample.json");
        write(
            &sample,
            &json!({"dims":{},"buffers":{"state":vec![0.3;64]}}),
        );
        let args = ["--sample", sample.to_str().unwrap(), "--inductive"];
        let step = run_model(&model, &path, &args[..2], 0);
        let repeat = run_model(&model, &path, &args, 2);
        write(dir.join("step.report.json"), &step);
        write(dir.join("step.inductive.report.json"), &repeat);
        let observed = step["sample"]["outputs"]["state"]["absolute_error"]
            .as_f64()
            .unwrap();
        let range = &repeat["cases"][0]["state_ranges"]["state"];
        let bound = range["max_abs_error"].as_f64().unwrap();
        assert!(0.0 < observed && observed <= bound && bound <= 1e-6);
        assert_eq!(step["sample"]["budget_verdict"], "PASS");
        assert_eq!(
            repeat["cases"][0]["error_bounds"],
            step["cases"][0]["error_bounds"]
        );
        assert_eq!(range["next_input_range_certified"], true);
        assert_eq!(range["zero_error_certified"], false);
        assert_eq!(repeat["state_induction"]["one_step_verdict"], "PASS");
        assert_eq!(repeat["state_induction"]["relation"], "absolute_error");
        assert!(
            repeat["failures"]
                .to_string()
                .contains("needs absolute error"),
            "{repeat}"
        );
        let mut smaller: Value = read(&model);
        smaller["params"][0]["value_range"] = json!({"min":-0.4,"max":0.4});
        let tight = dir.join("smaller.json");
        write(&tight, &smaller);
        let closed = run_model(&tight, &path, &args, 0);
        write(dir.join("smaller.inductive.report.json"), &closed);
        let transition = &closed["cases"][0]["state_transition"];
        assert_eq!(closed["state_induction"]["relation"], "absolute_error");
        assert_eq!(
            transition["state_ranges"]["state"]["invariant_abs_error"],
            1e-6
        );
        assert_eq!(transition["bounds"]["state"]["certified"], true);
        assert_eq!(closed["sample"]["outputs"], step["sample"]["outputs"]);
        assert_eq!(transition["bounds"]["y"]["certified"], true);
        // Preserve the same state relation. Only the readout's tolerance changes.
        smaller["params"][1]["tolerance"]["abs_tol"] = json!(1e-6);
        let readout = dir.join("readout.json");
        write(&readout, &smaller);
        let result = run_model(&readout, &path, &args, 2);
        write(dir.join("readout.inductive.report.json"), &result);
        assert_eq!(result["state_induction"]["one_step_verdict"], "PASS");
        let case = &result["cases"][0];
        assert_eq!(case["error_bounds"]["y"]["certified"], true);
        assert_eq!(
            case["state_transition"]["bounds"]["state"]["certified"],
            true
        );
        assert_eq!(case["state_transition"]["bounds"]["y"]["certified"], false);
        assert!(result["failures"].to_string().contains("output `y`"));
    });
}
