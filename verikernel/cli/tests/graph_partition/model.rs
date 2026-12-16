#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::*;

mod attention;
mod branch;
mod contraction;
mod recurrence;
mod state;

// The same assertions gate the examples and CI. Opt in to retaining complete
// bundles for manual replay, always creating a fresh directory per example.
fn example(name: &str, run: impl FnOnce(PathBuf)) {
    if let Some(base) = std::env::var_os("VERIGRAPH_EXAMPLES") {
        let root = std::path::absolute(base).unwrap();
        fs::create_dir_all(&root).unwrap();
        let dir = root.join(name);
        fs::create_dir(&dir)
            .unwrap_or_else(|e| panic!("expected a fresh directory {}: {e}", dir.display()));
        run(dir);
    } else {
        let dir = temp_dir(&format!("graph-{name}"));
        run(dir.clone());
        fs::remove_dir_all(dir).unwrap();
    }
}

// Deliverable graphs travel with their evidence. Compiler scratch paths
// must not affect the digest or be required to replay a copied bundle.
fn write_local_graph(path: &Path, graph: &impl serde::Serialize) {
    let mut data = serde_json::to_value(graph).unwrap();
    for module in data["modules"].as_array_mut().unwrap() {
        let source = Path::new(module["source"].as_str().unwrap());
        let local = source.strip_prefix(path.parent().unwrap()).unwrap();
        module["source"] = json!(local);
    }
    write(path, &data);
}

fn run_model(model: &Path, graph: &Path, extra: &[&str], code: i32) -> Value {
    let out = Command::new(cli_bin())
        .arg("verify")
        .arg("--spec")
        .arg(model)
        .arg("--graph")
        .arg(graph)
        .args(extra)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(code),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        result["verdict"],
        ["PASS", "FAIL", "INCONCLUSIVE"][code as usize]
    );
    result
}

fn compile_split(dir: &Path) -> Value {
    write(dir.join("initial.json"), &compile_reference(dir));
    let mut req = request("request_inv_rms.json");
    req["graph"] = json!("initial.json");
    write(dir.join("cut.json"), &req);
    compile(
        &fixture().join("spec.json"),
        &dir.join("cut.json"),
        &dir.join("split"),
        0,
    );
    read(dir.join("split/graph.json"))
}

fn pair(graph: &Value, reverse: bool, swap: bool) -> Value {
    let mut g = graph.clone();
    let buffers = g["buffers"].as_array_mut().unwrap();
    buffers[1]["name"] = json!("r0");
    buffers[3]["name"] = json!("y0");
    for (i, name) in [(1, "r1"), (3, "y1")] {
        let mut b = buffers[i].clone();
        b["name"] = json!(name);
        buffers.push(b);
    }
    let calls = g["programs"][0]["calls"].as_array_mut().unwrap();
    calls.push(calls[0].clone());
    calls[1]["id"] = json!(1);
    calls[1]["args"][3]["Buffer"]["buf"] = json!(5);
    calls[0]["args"][1]["Buffer"]["buf"] = json!(if swap { 4 } else { 1 });
    calls[1]["args"][1]["Buffer"]["buf"] = json!(if swap { 1 } else { 4 });
    if reverse {
        calls.reverse();
    }
    g
}

#[test]
fn model_preserves_named_dependencies_across_independent_call_reordering() {
    example("pair", |dir| {
        let model = dir.join("model.json");
        // Only the author-owned component specs and bindings enter the reference.
        let out = Command::new(cli_bin())
            .args(["fuse-spec", "--request"])
            .arg(template().join("residual_pair.json"))
            .args(["--cast-elision", "preserve", "--out-spec"])
            .arg(&model)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        let split = compile_split(&dir);
        let sample = dir.join("sample.json");
        write(
            &sample,
            &json!({"dims":{"rows":1},"buffers":{
                "x":vec![1.;32],"w":vec![1.;32],"r0":vec![-1.;32],"r1":vec![1.;32]
            }}),
        );
        let args = ["--program", "forward", "--sample", sample.to_str().unwrap()];
        let mut digests = std::collections::BTreeSet::new();
        for reverse in [false, true] {
            for swap in [false, true] {
                let label = match (reverse, swap) {
                    (false, false) => "original",
                    (true, false) => "reordered",
                    (false, true) => "swapped",
                    (true, true) => "swapped_reordered",
                };
                let graph = dir.join(format!("{label}.json"));
                let candidate = pair(&split, reverse, swap);
                write_local_graph(&graph, &candidate);
                let verified = makos_step::verify(read(&graph)).unwrap();
                let r = run_model(&model, &graph, &args, i32::from(swap));
                write(graph.with_extension("report.json"), &r);
                let observed = &r["sample"]["outputs"]["y0"];
                assert_eq!(observed["reference"], 0.);
                assert_eq!(observed["stored"], if swap { 1. } else { 0. });
                assert!(observed["allowed_error"].is_null());
                assert!(r["sample"]["budget_verdict"].is_null());
                assert_eq!(r["graph_sha256"], verified.digest_hex());
                assert_eq!(r["cases"][0]["math_verdict"], r["verdict"]);
                assert!(r["cases"][0]["budget_verdict"].is_null());
                assert!(
                    r["modules"].as_array().unwrap().iter().all(
                        |m| m["artifact_verified"] == true && m["certificate_verified"] == true
                    )
                );
                assert!(digests.insert(verified.digest_hex()));
                assert_eq!(
                    r["model_sha256"],
                    sha256_hex(&serde_json::to_vec(&read::<OpSpec>(&model)).unwrap())
                );
                assert_eq!(r["modules"].as_array().unwrap().len(), 2);
                assert_eq!(r["cases"][0]["launches"].as_array().unwrap().len(), 4);
                let origins = &r["cases"][0]["outputs"]["y0"];
                assert_eq!(origins["math_verdict"], r["verdict"]);
                assert_eq!(origins["expected_inputs"], json!(["r0", "w", "x"]));
                assert_eq!(
                    origins["actual_inputs"],
                    json!([if swap { "r1" } else { "r0" }, "w", "x"])
                );
                if swap {
                    let failures = r["failures"].as_array().unwrap();
                    assert_eq!(failures.len(), 2);
                    for (i, issue) in failures.iter().enumerate() {
                        let msg = issue["message"].as_str().unwrap();
                        assert!(
                            msg.contains(&format!("y{i}"))
                                && msg.contains("r0")
                                && msg.contains("r1"),
                            "{msg}"
                        );
                        assert_eq!(issue["code"], "ModelFunction");
                    }
                } else {
                    let outputs = &r["cases"][0]["outputs"];
                    assert_eq!(
                        outputs["y0"]["launches"],
                        if reverse {
                            json!([2, 3])
                        } else {
                            json!([0, 1])
                        }
                    );
                    assert_eq!(
                        outputs["y1"]["launches"],
                        if reverse {
                            json!([0, 1])
                        } else {
                            json!([2, 3])
                        }
                    );
                }
            }
        }
    });
}

#[test]
fn check_the_actual_launch_parameters_and_every_dispatch_cell() {
    let dir = temp_dir("graph-guards");
    let mut split = compile_split(&dir);
    let graph = dir.join("final.json");
    let model = fixture().join("spec.json");
    let original = split["ops"][0]["launches"].as_array().unwrap().clone();
    let tile = |lo, hi| {
        original
            .iter()
            .cloned()
            .map(|mut l| {
                l["when"] = json!({"param":4,"min":lo,"max":hi});
                l
            })
            .collect::<Vec<_>>()
    };
    split["ops"][0]["launches"] = json!([tile(1, 32), tile(33, 4096)].concat());
    write(&graph, &split);
    let result = run_model(&model, &graph, &[], 0);
    assert_eq!(result["cases"][0]["bounds"]["rows"], json!([1, 32]));
    assert_eq!(result["cases"][1]["bounds"]["rows"], json!([33, 4096]));
    for j in [2, 3] {
        split["ops"][0]["launches"][j]["when"]["min"] = json!(34);
    }
    write(&graph, &split);
    let r = run_model(&model, &graph, &[], 1);
    assert!(r["failures"].to_string().contains("33"), "{r}");
    let restricted = dir.join("multiples.json");
    let mut spec: Value = read(&model);
    spec["dims"]["rows"] = json!({"min":1,"max":4097,"multiple_of":8});
    write(&restricted, &spec);
    // Makos requires contiguous coverage even outside the model domain.
    // Swap one input only at an inadmissible shape, then at a legal one.
    let corrupt = |n| {
        let mut launches = tile(n, n);
        let args = &mut launches[0]["action"]["Kernel"]["args"];
        args[1] = args[0].clone();
        launches
    };
    split["ops"][0]["launches"] = json!([tile(1, 32), corrupt(33), tile(34, 4096)].concat());
    write(&graph, &split);
    let r = run_model(&restricted, &graph, &[], 0);
    assert_eq!(r["cases"][0]["bounds"]["rows"], json!([8, 32]));
    assert_eq!(r["cases"][1]["bounds"]["rows"], json!([40, 4096]));
    split["ops"][0]["launches"] = json!([tile(1, 31), corrupt(32), tile(33, 4096)].concat());
    write(&graph, &split);
    let r = run_model(&restricted, &graph, &[], 1);
    assert!(r["failures"].to_string().contains("32"), "{r}");
    split["ops"][0]["launches"] = json!([tile(1, 31), tile(32, 32), tile(33, 4096)].concat());
    write(&graph, &split);
    let r = run_model(&restricted, &graph, &[], 0);
    assert_eq!(r["cases"][1]["bounds"]["rows"], json!([32, 32]));
    split["ops"][0]["launches"] = json!([tile(1, 32), tile(33, 4096)].concat());
    let launch = &mut split["ops"][0]["launches"][2]["action"]["Kernel"];
    launch["args"][1] = launch["args"][0].clone();
    write(&graph, &split);
    let r = run_model(&model, &graph, &[], 1);
    assert_eq!(r["cases"][0]["outputs"]["y"]["launches"], json!([0, 1]));
    assert!(r["failures"].to_string().contains("33"), "{r}");
    for (key, value) in [
        ("grid", json!([{"Const":1},{"Const":1},{"Const":1}])),
        ("block", json!([64, 1, 1])),
        ("entry", json!("unrelated")),
    ] {
        split["ops"][0]["launches"] = json!(original);
        split["ops"][0]["launches"][1]["action"]["Kernel"][key] = value;
        write(&graph, &split);
        run_model(&model, &graph, &[], 1);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn report_proved_dispatch_regions_even_when_another_module_lacks_evidence() {
    let dir = temp_dir("graph-partial");
    let mut split = compile_split(&dir);
    let graph = dir.join("final.json");
    let model = fixture().join("spec.json");
    let mut alternative = split["modules"][0].clone();
    alternative["name"] = json!("other_producer");
    let isolated = dir.join("alternative.cubin");
    fs::copy(dir.join("split/producer.cubin"), &isolated).unwrap();
    alternative["source"] = json!(isolated);
    split["modules"].as_array_mut().unwrap().push(alternative);
    let launches = split["ops"][0]["launches"].as_array_mut().unwrap();
    let second = launches.clone();
    launches.extend(second);
    for (idx, launch) in launches.iter_mut().enumerate() {
        let (min, max) = if idx < 2 { (1, 32) } else { (33, 4096) };
        launch["when"] = json!({"param":4,"min":min,"max":max});
    }
    launches[2]["action"]["Kernel"]["module"] = json!(2);
    write_local_graph(&graph, &split);
    let r = run_model(&model, &graph, &[], 2);
    assert_eq!(r["failures"][0]["code"], "MissingKernelEvidence");
    assert_eq!(r["cases"][0]["math_verdict"], "PASS");
    assert!(r["cases"][1]["math_verdict"].is_null());
    assert_eq!(r["cases"][1]["bounds"]["rows"], json!([33, 4096]));
    let manifest = dir.join("evidence.json");
    write(
        &manifest,
        &json!({"other_producer": {
            "ptx":"split/producer.ptx", "spec":"split/producer.spec.json",
            "launch":"split/producer.launch.json"
        }}),
    );
    let result = run_model(
        &model,
        &graph,
        &["--evidence", manifest.to_str().unwrap()],
        0,
    );
    assert_eq!(result["cases"][1]["math_verdict"], "PASS");
    assert_eq!(result["modules"][2]["artifact_verified"], true);
    assert!(result["modules"][2]["certificate_verified"].is_null());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn deployed_module_is_checked_against_reassembled_verified_ptx() {
    let dir = temp_dir("graph-bytes");
    let mut split = compile_split(&dir);
    let graph = dir.join("final.json");
    let model = fixture().join("spec.json");
    write(&graph, &split);
    let r = run_model(&model, &graph, &[], 0);
    assert_eq!(r["budget_outputs"], json!([]));
    for args in [
        &["--solver", "z3"],
        &["--require", "memory"],
        &["--program", "absent"],
    ] {
        run_model(&model, &graph, args, 1);
    }
    let ptx = dir.join("split/producer.ptx");
    let saved = fs::read(&ptx).unwrap();
    fs::remove_file(&ptx).unwrap();
    let r = run_model(&model, &graph, &[], 2);
    assert_eq!(r["failures"][0]["code"], "MissingKernelEvidence");
    fs::write(ptx, &saved).unwrap();
    let cert = dir.join("split/producer.cubin.vkcert.json");
    let mut meta: Value = read(&cert);
    meta["ptx_sha256"] = json!("f".repeat(64));
    write(&cert, &meta);
    let r = run_model(&model, &graph, &[], 1);
    assert!(r["failures"].to_string().contains("certificate"));
    let cubin = dir.join("split/producer.cubin");
    let mut bytes = fs::read(&cubin).unwrap();
    bytes[0] ^= 1;
    fs::write(&cubin, &bytes).unwrap();
    let r = run_model(&model, &graph, &[], 1);
    assert!(r["failures"].to_string().contains("SHA-256"));
    // Even consistent forged hashes cannot replace translation validation.
    let digest = sha256_hex(&bytes);
    meta["cubin_sha256"] = json!(digest);
    meta["ptx_sha256"] = json!(sha256_hex(&saved));
    write(cert, &meta);
    for m in split["modules"].as_array_mut().unwrap() {
        if m["source"] == json!(cubin) {
            m["sha256"] = json!(digest);
        }
    }
    write(&graph, &split);
    let r = run_model(&model, &graph, &[], 1);
    assert!(r["failures"].to_string().contains("assembled PTX"), "{r}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn single_launch_can_supply_separate_evidence_without_a_partition_recipe() {
    let dir = temp_dir("graph-evidence");
    let baseline = compile_reference(&dir);
    let graph = dir.join("final.json");
    let evidence = dir.join("evidence.json");
    let model = fixture().join("spec.json");
    let name = &graph_ir(&baseline).modules[0].name;
    write(&graph, &baseline);
    write(
        &evidence,
        &json!({(name):{
            "ptx":fixture().join("kernel.ptx"), "spec":&model,"launch":fixture().join("launch.json")
        }}),
    );
    let extra = ["--evidence", evidence.to_str().unwrap()];
    let r = run_model(&model, &graph, &extra, 0);
    assert_eq!(r["cases"][0]["outputs"]["y"]["launches"], json!([0]));
    let mut wrong: Value = read(&model);
    wrong["dims"]["rows"]["max"] = json!(4097);
    write(dir.join("larger.json"), &wrong);
    let r = run_model(&dir.join("larger.json"), &graph, &extra, 1);
    assert!(r["failures"].to_string().contains("4097"));
    let mut manifest: Value = read(&evidence);
    manifest[name]["ptx"] = json!("absent.ptx");
    manifest[name]["launch"] = json!("absent.launch.json");
    write(&evidence, &manifest);
    let missing = run_model(&model, &graph, &extra, 2);
    let issues = missing["failures"].to_string();
    assert!(issues.contains("absent.ptx") && issues.contains("absent.launch.json"));
    fs::remove_dir_all(dir).unwrap();
}
