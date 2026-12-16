#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;
#[path = "graph_partition/model.rs"]
mod model;
use common::{cli_bin, flagship_dir, temp_dir};
use makos_opt::{OpCandidate, apply_patch};
use makos_step::{
    Access, DType, DimExpr, KernelArg, LaunchAction, LocalIdx, ParamIdx, StepBuilder, StepGraph,
    graph_ir, graph_ir_mut, sha256_hex, verify_swap_graph_compatible,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use verikernel::{
    hw_numerics::f32_to_bf16_rn,
    ptx::parse_ptx,
    sim::{SimConfig, simulate_grid_with_spec},
    spec::{ConcreteInputs, LaunchBinding, OpSpec},
};

fn fixture() -> PathBuf {
    flagship_dir("residual_rmsnorm_bf16")
}

fn template() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../templates/kernel/partition")
}

fn read<T: serde::de::DeserializeOwned>(path: impl AsRef<Path>) -> T {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn write(path: impl AsRef<Path>, data: &impl serde::Serialize) {
    fs::write(path, serde_json::to_vec_pretty(data).unwrap()).unwrap();
}

fn request(name: &str) -> Value {
    let mut r: Value = read(template().join(name));
    for stage in r["stages"].as_array_mut().unwrap() {
        for key in ["ptx", "launch"] {
            stage[key] = json!(template().join(stage[key].as_str().unwrap()));
        }
    }
    r
}

fn compile(spec: &Path, request: &Path, out: &Path, code: i32) -> Value {
    let result = Command::new(cli_bin())
        .arg("compile")
        .arg("--spec")
        .arg(spec)
        .arg("--partition")
        .arg(request)
        .arg("--out-dir")
        .arg(out)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        result.status.code(),
        Some(code),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    let data: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(
        data["verdict"],
        ["PASS", "FAIL", "INCONCLUSIVE"][code as usize]
    );
    if code != 0 {
        assert!(data["candidate_path"].is_null());
        assert!(data["graph_path"].is_null());
    }
    data
}

fn compile_kernel(dir: &Path, stem: &str, ptx: &Path, spec: &Path, launch: &Path) -> OpCandidate {
    let candidate = dir.join(format!("{stem}.json"));
    let result = Command::new(cli_bin())
        .arg("compile")
        .arg("--ptx")
        .arg(ptx)
        .arg("--spec")
        .arg(spec)
        .arg("--launch")
        .arg(launch)
        .arg("--out-cubin")
        .arg(dir.join(format!("{stem}.cubin")))
        .arg("--out-candidate")
        .arg(&candidate)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    read(candidate)
}

fn compile_reference(dir: &Path) -> StepGraph {
    let source = fixture();
    baseline(&compile_kernel(
        dir,
        "baseline",
        &source.join("kernel.ptx"),
        &source.join("spec.json"),
        &source.join("launch.json"),
    ))
}

fn baseline(c: &OpCandidate) -> StepGraph {
    let mut g = StepBuilder::new();
    let rows = g.var("rows", 4096);
    let shape = [DimExpr::var(rows), DimExpr::Const(32)];
    let x = g.input("x", DType::BF16, shape.clone());
    let r = g.input("r", DType::BF16, shape.clone());
    let w = g.input("w", DType::BF16, [DimExpr::Const(32)]);
    let y = g.output("y", DType::BF16, shape);
    let m = &c.patch.modules[0];
    let module = g.module(&m.name, &m.sha256, &m.source, m.kind, &m.target_sm);
    let op = g.op(&c.op, |op| {
        let px = op.buf("x", DType::BF16, Access::In);
        let pr = op.buf("r", DType::BF16, Access::In);
        let pw = op.buf("w", DType::BF16, Access::In);
        let py = op.buf("y", DType::BF16, Access::Out);
        let pn = op.dim("n_rows");
        op.kernel_1d(
            module,
            &c.op,
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pr),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    g.step_program("forward", false, |p| {
        p.call(op, |c| {
            c.buf(x).buf(r).buf(w).buf(y).dim(rows);
        });
    });
    g.verify().unwrap().into_inner()
}

fn inputs(n: usize) -> ConcreteInputs {
    let bytes = |len, seed| {
        (0..len)
            .flat_map(|i| {
                let x = (((i * 73 + seed * 19 + i * i * 11) % 503) as f32 - 250.0) / 79.0;
                f32_to_bf16_rn(x).to_le_bytes()
            })
            .collect()
    };
    ConcreteInputs {
        dims: BTreeMap::from([("rows".into(), n)]),
        scalars_u64: BTreeMap::from([("n_rows".into(), n as u64)]),
        raw_buffers: BTreeMap::from([
            ("x".into(), bytes(32 * n, 1usize)),
            ("r".into(), bytes(32 * n, 7)),
            ("w".into(), bytes(32usize, 15)),
            ("y".into(), vec![0; n * 64]),
        ]),
        ..Default::default()
    }
}

struct Kernel {
    spec: OpSpec,
    launch: LaunchBinding,
    ptx: String,
}

impl Kernel {
    fn load(dir: &Path, role: &str) -> Self {
        let path = |file: &str| {
            dir.join(if role.is_empty() {
                file.to_string()
            } else {
                format!("{role}.{file}")
            })
        };
        Self {
            spec: read(path("spec.json")),
            launch: read(path("launch.json")),
            ptx: fs::read_to_string(path(if role.is_empty() { "kernel.ptx" } else { "ptx" }))
                .unwrap(),
        }
    }
    fn simulate(&self, i: &ConcreteInputs) -> BTreeMap<String, Vec<u8>> {
        let cfg = SimConfig {
            grid: [i.dims[&self.launch.grid[0]] as u32, 1, 1],
            block: self.launch.block,
            cluster_ctas: 1,
            buffers: i.raw_buffers.clone(),
            scalars: i.scalars_u64.clone(),
            max_steps_per_cta: 50000,
            ..Default::default()
        };
        let module = parse_ptx(&self.ptx).unwrap();
        simulate_grid_with_spec(&module, &self.spec, &self.launch, &i.dims, &cfg)
            .unwrap()
            .buffers
    }
}

fn check_bundle(dir: &Path, c: &OpCandidate, dtype: DType, has_stat: bool) {
    assert_eq!(c.patch.modules.len(), 2);
    assert_eq!(c.patch.launches.len(), 2);
    assert_eq!(c.patch.locals.len(), if has_stat { 2 } else { 1 });
    let rows = DimExpr::Param(ParamIdx(4));
    let local = &c.patch.locals[0];
    assert_eq!(local.name, "h");
    assert_eq!(local.dtype, dtype);
    assert_eq!(local.shape, [rows.clone(), DimExpr::Const(32)]);
    let h = KernelArg::local(LocalIdx(0));
    let n = KernelArg::dim_u32(rows.clone());
    let param = |idx| KernelArg::param(ParamIdx(idx));
    let mut bindings = [
        vec![param(0), param(1), h.clone(), n.clone()],
        vec![h, param(2), param(3), n],
    ];
    if has_stat {
        let stat = &c.patch.locals[1];
        assert_eq!(stat.name, "inv_rms");
        assert_eq!(stat.dtype, DType::F32);
        assert_eq!(stat.shape, [rows.clone(), DimExpr::Const(1)]);
        bindings[0].insert(3, KernelArg::local(LocalIdx(1)));
        bindings[1].insert(1, KernelArg::local(LocalIdx(1)));
    }
    for (i, role) in ["producer", "consumer"].into_iter().enumerate() {
        let m = &c.patch.modules[i];
        let cert: Value = read(dir.join(format!("{role}.cubin.vkcert.json")));
        for (key, ext) in [
            ("ptx", "ptx"),
            ("spec", "spec.json"),
            ("launch", "launch.json"),
            ("cubin", "cubin"),
        ] {
            let data = fs::read(dir.join(format!("{role}.{ext}"))).unwrap();
            assert_eq!(cert[format!("{key}_sha256")], sha256_hex(&data));
        }
        assert_eq!(m.sha256, cert["cubin_sha256"]);
        assert_eq!(Path::new(&m.source), dir.join(format!("{role}.cubin")));
        assert_eq!(m.target_sm, "sm_120a");
        assert_eq!(cert["solver"], "dual");
        let LaunchAction::Kernel {
            module,
            entry,
            grid,
            args,
            ..
        } = &c.patch.launches[i].action
        else {
            panic!("expected kernel")
        };
        assert_eq!(module.index(), i);
        assert_eq!(entry, &cert["entry"]);
        assert_eq!(grid[0], rows);
        assert_eq!(args.as_slice(), bindings[i]);
    }
}

#[test]
fn one_op_two_verified_launches_and_all_live_intermediates_round_trip() {
    let dir = temp_dir("partition-round-trip");
    let graph = compile_reference(&dir);
    let source = Kernel::load(&fixture(), "");
    write(dir.join("base.json"), &graph);
    for (filename, dtype, cut) in [
        ("request.json", DType::F32, 1),
        ("request_bf16.json", DType::BF16, 1),
        ("request_inv_rms.json", DType::F32, 3),
    ] {
        let out = dir.join(format!("{filename}-out"));
        let mut req = request(filename);
        req["graph"] = json!("base.json");
        let manifest = dir.join(filename);
        write(&manifest, &req);
        let report = compile(&fixture().join("spec.json"), &manifest, &out, 0);
        assert_eq!(report["solver"], "dual");
        for i in 0..2 {
            assert_eq!(report["cubins"][i]["spill_bytes"], 0);
            for d in ["contract", "memory", "sync", "functional", "numerics"] {
                assert_eq!(report["stages"][i]["domains"][d], "pass");
            }
        }
        let c: OpCandidate = read(out.join("candidate.json"));
        check_bundle(&out, &c, dtype, cut == 3);
        // The published request refers only to the snapshots in this directory.
        fs::remove_file(&manifest).unwrap();
        let replay = dir.join(format!("{filename}-replay"));
        compile(
            &out.join("source.spec.json"),
            &out.join("request.json"),
            &replay,
            0,
        );
        let rebuilt: OpCandidate = read(replay.join("candidate.json"));
        check_bundle(&replay, &rebuilt, dtype, cut == 3);
        assert_eq!(c.patch.locals, rebuilt.patch.locals);
        assert_eq!(c.patch.launches, rebuilt.patch.launches);
        assert!(replay.join("graph.json").is_file());
        let patched: StepGraph = read(out.join("graph.json"));
        let verified = apply_patch(&graph, &c.op, &c.patch).unwrap();
        assert_eq!(graph_ir(&patched), graph_ir(verified.graph()));
        verify_swap_graph_compatible(&graph, &patched).unwrap();
        let ir = graph_ir(&patched);
        let op = ir.op(ir.op_id(&c.op).unwrap()).unwrap();
        assert_eq!(ir.programs[0].calls.len(), 1);
        assert_eq!(op.launches.len(), 2);
        assert_eq!(op.locals, c.patch.locals);
        let a = Kernel::load(&out, "producer");
        let b = Kernel::load(&out, "consumer");
        assert_eq!(a.spec.math, source.spec.math[..cut]);
        assert_eq!(b.spec.math, source.spec.math[cut..]);
        for rows in [1, 3, 32] {
            let mut i = inputs(rows);
            let expected = source.simulate(&i).remove("y").unwrap();
            for local in &op.locals {
                let width = if local.name == "h" { 32 } else { 1 };
                let bytes = local
                    .dtype
                    .bytes_for_elements((width * rows) as u64)
                    .unwrap();
                i.raw_buffers
                    .insert(local.name.clone(), vec![0; bytes as usize]);
            }
            let mut produced = a.simulate(&i);
            for local in &op.locals {
                i.raw_buffers
                    .insert(local.name.clone(), produced.remove(&local.name).unwrap());
            }
            let got = b.simulate(&i).remove("y").unwrap();
            if dtype == DType::F32 {
                assert_eq!(got, expected, "rows={rows}");
            } else {
                // Same mathematical DAG, observable storage rounding on these inputs.
                assert_ne!(got, expected, "rows={rows}");
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reject_wrong_graph_bounds_and_layout_before_building() {
    let dir = temp_dir("partition-graph");
    let mut graph = compile_reference(&dir);
    let ir = graph_ir_mut(&mut graph);
    ir.vars[0].max = 8192;
    ir.buffers[0].shape.reverse();
    write(dir.join("base.json"), &graph);
    let mut req = request("request.json");
    req["graph"] = json!("base.json");
    let manifest = dir.join("request.json");
    write(&manifest, &req);
    let out = dir.join("out");
    let report = compile(&fixture().join("spec.json"), &manifest, &out, 1);
    assert_eq!(report["failures"][0]["code"], "PartitionGraphMismatch");
    let errors = report["failures"][0]["message"].as_str().unwrap();
    assert!(
        errors.contains("max dim 8192") && errors.contains("expected shape"),
        "{errors}"
    );
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn an_explicit_conversion_must_be_implemented_even_with_fp32_storage() {
    let dir = temp_dir("explicit-rounding");
    let mut model: Value = read(fixture().join("spec.json"));
    model["math"][0]["out"] = json!("unrounded");
    model["math"].as_array_mut().unwrap().insert(
        1,
        json!({"op":"pointwise","out":"h","func":"cast_bf16","inputs":["unrounded"]}),
    );
    let spec = dir.join("model.json");
    write(&spec, &model);
    let dest = dir.join("out");
    let r = compile(&spec, &template().join("request.json"), &dest, 2);
    assert!(r["failures"].to_string().contains("explicit rounding"));
    assert!(!dest.exists());
    let mut req = request("request.json");
    let ptx = fs::read_to_string(template().join("residual_add_f32.ptx"))
        .unwrap()
        .replace(
            "    st.global.f32",
            "    cvt.rn.bf16.f32 %h0, %f3;\n    cvt.f32.bf16 %f3, %h0;\n    st.global.f32",
        );
    fs::write(dir.join("rounded.ptx"), &ptx).unwrap();
    req["stages"][0]["ptx"] = json!("rounded.ptx");
    let manifest = dir.join("request.json");
    write(&manifest, &req);
    compile(&spec, &manifest, &dest, 0);
    compile(
        &spec,
        &template().join("request_bf16.json"),
        &dir.join("bf16"),
        0,
    );
    // A typo must not silently disable a model requirement.
    for (section, field) in [
        ("numerics", "tolerence"),
        ("params", "tolerence"),
        ("math", "rounded"),
    ] {
        let mut invalid = model.clone();
        if section == "numerics" {
            invalid[section][field] = json!({"abs_tol":0.01});
        } else {
            invalid[section][0][field] = json!(true);
        }
        write(&spec, &invalid);
        let r = compile(&spec, &manifest, &dir.join("unpublished"), 1);
        assert!(r["failures"].to_string().contains(field), "{r}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn unproved_budget_is_inconclusive_and_never_creates_a_candidate() {
    let dir = temp_dir("partition-budget");
    let mut spec: Value = read(fixture().join("spec.json"));
    spec["numerics"]["tolerance"] = json!({"abs_tol":0.01});
    let path = dir.join("spec.json");
    write(&path, &spec);
    let out = dir.join("out");
    let result = compile(&path, &template().join("request_bf16.json"), &out, 2);
    assert_eq!(result["failures"][0]["domain"], "numerics");
    assert_eq!(result["failures"][0]["code"], "PartitionToleranceUnproved");
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn invalid_consumer_never_publishes_a_valid_producer() {
    let dir = temp_dir("partition-invalid-consumer");
    let mut req = request("request.json");
    let manifest = dir.join("manifest.json");
    let out = dir.join("out");
    let mutated = fs::read_to_string(template().join("rmsnorm_f32.ptx"))
        .unwrap()
        .replace("mul.f32 %f15", "add.f32 %f15");
    fs::write(dir.join("consumer.ptx"), mutated).unwrap();
    req["stages"][1]["ptx"] = json!("consumer.ptx");
    write(&manifest, &req);
    let report = compile(&fixture().join("spec.json"), &manifest, &out, 1);
    assert_eq!(report["stages"][0]["verdict"], "PASS");
    assert_eq!(report["stages"][1]["domains"]["functional"], "fail");
    assert!(
        report["failures"][0]["message"]
            .as_str()
            .unwrap()
            .starts_with("consumer:")
    );
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn request_paths_are_relative_and_publication_preserves_existing_artifacts() {
    let dir = temp_dir("partition-output");
    let spec = fixture().join("spec.json");
    let req = template().join("request.json");
    let out = dir.join("new partition");
    let result = Command::new(cli_bin())
        .arg("compile")
        .arg("--spec")
        .arg(&spec)
        .arg("--partition")
        .arg(&req)
        .arg("--out-dir")
        .arg(&out)
        .output()
        .unwrap();
    let facts = String::from_utf8(result.stdout).unwrap();
    assert!(result.status.success(), "{facts}");
    assert!(facts.lines().last().unwrap().starts_with("PASS · "));
    assert!(!out.join("graph.json").exists());
    let before = fs::read(out.join("candidate.json")).unwrap();
    let report = compile(&spec, &template().join("request_bf16.json"), &out, 1);
    assert!(
        report["failures"][0]["message"]
            .as_str()
            .unwrap()
            .contains("already exists")
    );
    assert_eq!(fs::read(out.join("candidate.json")).unwrap(), before);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reject_ambiguous_requests_and_collect_stage_input_errors() {
    let dir = temp_dir("partition-request");
    let spec = fixture().join("spec.json");
    let manifest = dir.join("manifest.json");
    let out = dir.join("out");
    let mut req = request("request.json");
    req["stages"][0]["spec"] = json!("override.json");
    write(&manifest, &req);
    let report = compile(&spec, &manifest, &out, 1);
    assert_eq!(report["failures"][0]["code"], "InvalidPartitionInput");
    let mut req = request("request.json");
    for (i, stage) in req["stages"].as_array_mut().unwrap().iter_mut().enumerate() {
        stage["ptx"] = json!(format!("absent-{i}.ptx"));
    }
    write(&manifest, &req);
    let report = compile(&spec, &manifest, &out, 1);
    assert_eq!(report["failures"].as_array().unwrap().len(), 2);
    for (i, role) in ["producer", "consumer"].iter().enumerate() {
        assert!(
            report["failures"][i]["message"]
                .as_str()
                .unwrap()
                .starts_with(role)
        );
    }
    let result = Command::new(cli_bin())
        .arg("compile")
        .arg("--spec")
        .arg(&spec)
        .arg("--partition")
        .arg(&manifest)
        .arg("--out-dir")
        .arg(&out)
        .arg("--ptx")
        .arg(fixture().join("kernel.ptx"))
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["failures"][0]["code"], "InvalidCliArg");
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn maps_the_verified_positional_abi_including_reordered_parameters_and_padding() {
    let dir = temp_dir("partition-reordered");
    let mut req = request("request.json");
    let ptx = fs::read_to_string(template().join("residual_add_f32.ptx"))
        .unwrap()
        .replace(
            ".param .u64 x, .param .u64 r, .param .u64 h, .param .u32 n_rows",
            ".param .u64 dst, .param .u64 rhs, .param .u32 n, .param .u64 lhs, .param .u32 pad",
        )
        .replace("[x]", "[lhs]")
        .replace("[r]", "[rhs]")
        .replace("[h]", "[dst]")
        .replace("[n_rows]", "[n]");
    fs::write(dir.join("add.ptx"), ptx).unwrap();
    let mut launch: Value = read(template().join("residual_add.launch.json"));
    launch["arg_map"] = json!(["h", "r", "n_rows", "x", "zero"]);
    write(dir.join("add.json"), &launch);
    req["stages"][0] = json!({"ptx":"add.ptx","launch":"add.json"});
    let manifest = dir.join("request.json");
    write(&manifest, &req);
    let out = dir.join("out");
    compile(&fixture().join("spec.json"), &manifest, &out, 0);
    let c: OpCandidate = read(out.join("candidate.json"));
    let LaunchAction::Kernel { args, .. } = &c.patch.launches[0].action else {
        panic!("expected kernel")
    };
    assert_eq!(
        args.as_slice(),
        [
            KernelArg::local(LocalIdx(0)),
            KernelArg::param(ParamIdx(1)),
            KernelArg::dim_u32(ParamIdx(4)),
            KernelArg::param(ParamIdx(0)),
            KernelArg::dim_u32(0u64),
        ]
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_failed_patch_discards_both_compiled_modules() {
    let dir = temp_dir("partition-conflict");
    let spec = fixture().join("spec.json");
    let mut base = compile_reference(&dir);
    let first = dir.join("first");
    compile(&spec, &template().join("request.json"), &first, 0);
    let candidate: OpCandidate = read(first.join("candidate.json"));
    graph_ir_mut(&mut base).modules[0].name = candidate.patch.modules[0].name.clone();
    write(dir.join("base.json"), &base);
    let mut req = request("request.json");
    req["graph"] = json!("base.json");
    let manifest = dir.join("manifest.json");
    write(&manifest, &req);
    let out = dir.join("second");
    let count = fs::read_dir(&dir).unwrap().count();
    let report = compile(&spec, &manifest, &out, 1);
    assert!(
        report["failures"][0]["message"]
            .as_str()
            .unwrap()
            .contains("cannot apply partition"),
        "{report}"
    );
    assert_eq!(fs::read_dir(&dir).unwrap().count(), count);
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn same_width_float_reinterpretation_fails_even_when_nonfinite_values_are_allowed() {
    let dir = temp_dir("partition-format");
    // Reuse the same addition kernel twice, h = x + r followed by y = h + r.
    let mut source: Value = read(fixture().join("spec.json"));
    source["params"].as_array_mut().unwrap().remove(2);
    source["math"] =
        json!([source["math"][0],{"op":"pointwise","out":"y","func":"add","inputs":["h","r"]}]);
    source["numerics"]["require_finite"] = json!(false);
    let spec = dir.join("spec.json");
    write(&spec, &source);
    let mut launch: Value = read(template().join("residual_add.launch.json"));
    launch["arg_map"] = json!(["h", "r", "y", "n_rows"]);
    write(dir.join("consumer.json"), &launch);
    let mut req = request("request_bf16.json");
    req["stages"][0]["ptx"] = json!("producer.ptx");
    req["stages"][1] = json!({"ptx":"consumer.ptx","launch":"consumer.json"});
    let manifest = dir.join("request.json");
    write(&manifest, &req);
    let ptx = fs::read_to_string(template().join("residual_add_bf16.ptx")).unwrap();
    for (writer, reader) in [
        ("bf16", "bf16"),
        ("bf16", "f16"),
        ("f16", "bf16"),
        ("f16", "f16"),
    ] {
        fs::write(
            dir.join("producer.ptx"),
            ptx.replace("cvt.rn.bf16.f32", &format!("cvt.rn.{writer}.f32")),
        )
        .unwrap();
        fs::write(
            dir.join("consumer.ptx"),
            ptx.replace("cvt.f32.bf16 %f0", &format!("cvt.f32.{reader} %f0")),
        )
        .unwrap();
        let out = dir.join(format!("{writer}-{reader}"));
        let correct = writer == "bf16" && reader == "bf16";
        let report = compile(&spec, &manifest, &out, i32::from(!correct));
        assert_eq!(out.exists(), correct);
        for (role, dtype) in [("producer", writer), ("consumer", reader)] {
            let mismatch = report["failures"].as_array().unwrap().iter().any(|d| {
                d["code"] == "FloatFormatMismatch"
                    && d["message"].as_str().unwrap().starts_with(role)
            });
            assert_eq!(mismatch, dtype != "bf16", "{report}");
        }
    }
    // A half-precision arithmetic instruction can decode the load directly.
    fs::write(dir.join("producer.ptx"), &ptx).unwrap();
    for dtype in ["bf16", "f16"] {
        let consumer = ptx
            .replace("cvt.f32.bf16 %f0, %h0;", "")
            .replace("cvt.f32.bf16 %f1, %h1;", "")
            .replace(
                "add.f32 %f3, %f0, %f1;",
                &format!("add.rn.{dtype} %h2, %h0, %h1;\n    cvt.f32.{dtype} %f3, %h2;"),
            );
        fs::write(dir.join("consumer.ptx"), consumer).unwrap();
        let out = dir.join(format!("add-{dtype}"));
        let report = compile(&spec, &manifest, &out, i32::from(dtype == "f16"));
        if dtype == "f16" {
            assert_eq!(report["failures"][0]["code"], "FloatFormatMismatch");
            assert!(
                report["failures"][0]["message"]
                    .as_str()
                    .unwrap()
                    .contains("add.rn.f16")
            );
        }
    }
    let mut i = inputs(1);
    i.raw_buffers
        .insert("h".into(), f32_to_bf16_rn(1.).to_le_bytes().repeat(32));
    i.raw_buffers.insert("r".into(), vec![0; 64]);
    let mut second = Kernel::load(&dir.join("bf16-bf16"), "consumer");
    assert_eq!(second.simulate(&i)["y"], i.raw_buffers["h"]);
    second.ptx = second.ptx.replace("cvt.f32.bf16 %f0", "cvt.f32.f16 %f0");
    assert_eq!(
        second.simulate(&i)["y"],
        f32_to_bf16_rn(1.875).to_le_bytes().repeat(32)
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reject_target_launch_and_storage_mismatches() {
    let dir = temp_dir("partition-target");
    let spec = fixture().join("spec.json");
    let manifest = dir.join("cut.json");
    let mut req = request("request.json");
    let out = dir.join("out");
    for (key, value, code) in [
        ("target_sm", json!("sm_90a"), "PartitionTargetMismatch"),
        ("pdl", json!(true), "UnsupportedPartitionLaunch"),
    ] {
        let mut launch: Value = read(template().join("rmsnorm.launch.json"));
        launch[key] = value;
        write(dir.join("changed.json"), &launch);
        req["stages"][1]["launch"] = json!("changed.json");
        write(&manifest, &req);
        let report = compile(&spec, &manifest, &out, 1);
        assert_eq!(report["failures"][0]["code"], code);
        assert!(!out.exists());
    }
    let mut req = request("request.json");
    req["storage"] = json!({"h":"bf16"});
    write(&manifest, &req);
    let report = compile(&spec, &manifest, &out, 1);
    for i in 0..2 {
        assert_eq!(report["stages"][i]["verdict"], "FAIL");
    }
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}
