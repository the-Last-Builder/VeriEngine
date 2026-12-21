use super::file;
use super::fixtures::Case;
use serde_json::{Value, json};
use std::fs;
use std::process::Command;
use verikernel_cli::sha256_hex;
use verikernel_cli::step_graph::{Error, package_step, verify_step};

#[test]
fn published_proof_rebuilds_without_original_inputs_and_detects_changes() {
    let case = Case::new();
    let out = case.dir.join("bundle");
    let first = package_step(&case.save(), &out, "ptxas").unwrap();
    let record = file(out.join("bindings.json"));
    let source = out.join("proof/step.json");
    assert_eq!(
        record["manifest_sha256"],
        sha256_hex(&fs::read(&source).unwrap())
    );
    for (path, digest) in record["candidates"].as_object().unwrap() {
        assert_eq!(sha256_hex(&fs::read(out.join(path)).unwrap()), *digest);
    }
    // Only the published directory remains. A stale absolute frame path must fail.
    for entry in fs::read_dir(&case.dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            fs::remove_file(path).unwrap();
        }
    }
    assert_eq!(verify_step(&source).unwrap().buckets, first.buckets);
    let rebuilt = case.dir.join("rebuilt");
    package_step(&source, &rebuilt, "ptxas").unwrap();
    assert_eq!(file(rebuilt.join("bindings.json")), record);
    let spec = file(&source);
    let program = spec["stages"][0]["buckets"][0]["program"].as_str().unwrap();
    fs::write(out.join("proof").join(program), b"changed").unwrap();
    assert!(matches!(verify_step(&source), Err(Error::Check(_))));
}

#[test]
fn cli_reassembles_from_a_trusted_manifest_and_checks_every_published_artifact() {
    let case = Case::new();
    let source = case.save();
    let out = case.dir.join("bundle");
    let run = |package: bool, code| {
        let output = Command::new(env!("CARGO_BIN_EXE_verikernel"))
            .arg(if package {
                "package-step"
            } else {
                "verify-step"
            })
            .arg("--manifest")
            .arg(&source)
            .arg(if package { "--out-dir" } else { "--bundle" })
            .arg(&out)
            .arg("--json")
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(output.status.code(), Some(code), "{report}");
        assert_eq!(report["verdict"], if code == 0 { "PASS" } else { "FAIL" });
        if code != 0 {
            assert_eq!(report["category"], "KernelArtifact");
        }
    };
    run(true, 0);
    run(false, 0);
    let graph = out.join("step_graph.json");
    let cubin = out.join(file(&graph)["modules"][0]["source"].as_str().unwrap());
    let manifest = out.join("proof/step.json");
    let frame = out.join("proof").join(
        file(&manifest)["stages"][0]["buckets"][0]["program"]
            .as_str()
            .unwrap(),
    );
    let record = out.join("bindings.json");
    let candidate = out.join(
        file(&record)["candidates"]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .unwrap(),
    );
    for path in [
        cubin,
        candidate,
        frame,
        manifest,
        record.clone(),
        graph.clone(),
    ] {
        let original = fs::read(&path).unwrap();
        let changed = [&original[..], b" "].concat();
        fs::write(&path, &changed).unwrap();
        run(false, 1);
        assert_eq!(fs::read(&path).unwrap(), changed);
        fs::write(&path, original).unwrap();
    }
    let mut bindings = file(&record);
    fs::write(&graph, b"{}").unwrap();
    bindings["graph_sha256"] = json!(sha256_hex(b"{}"));
    fs::write(&record, serde_json::to_vec(&bindings).unwrap()).unwrap();
    run(false, 1);
    fs::remove_file(&graph).unwrap();
    let err = verikernel_cli::step_graph::verify_bundle(&source, &out, "ptxas").unwrap_err();
    assert!(matches!(err, Error::Artifact(_)));
}

#[test]
fn overlapping_outputs_do_not_replace_an_existing_bundle() {
    let case = Case::new();
    let out = case.dir.join("checked");
    fs::create_dir(&out).unwrap();
    fs::write(out.join("keep"), b"prior data").unwrap();
    assert!(matches!(
        package_step(&case.save(), &out, "ptxas"),
        Err(Error::Artifact(_))
    ));
    assert_eq!(fs::read(out.join("keep")).unwrap(), b"prior data");
    assert!(!out.join("step_graph.json").exists());
    assert!(fs::read_dir(&case.dir).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".step-")
    }));
}

#[test]
fn cli_reports_rejection_before_assembly_and_never_publishes_partial_files() {
    let mut case = Case::new();
    let out = case.dir.join("bundle");
    for good in [true, false] {
        if !good {
            case.input["writes"] = json!([]);
        }
        let result = Command::new(env!("CARGO_BIN_EXE_verikernel"))
            .arg(if good { "verify-step" } else { "package-step" })
            .arg("--manifest")
            .arg(case.save())
            .arg("--json")
            .args(if good {
                Vec::new()
            } else {
                vec![
                    "--out-dir",
                    out.to_str().unwrap(),
                    "--ptxas",
                    "missing-assembler",
                ]
            })
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(report["verdict"], if good { "PASS" } else { "FAIL" });
        assert_eq!(result.status.code(), Some(if good { 0 } else { 1 }));
        if !good {
            assert_eq!(report["category"], "Verify");
        }
        assert!(!out.exists());
    }
    let case = Case::new();
    let err = package_step(&case.save(), &out, "missing-assembler").unwrap_err();
    assert!(matches!(err, Error::Artifact(_)));
    assert!(!out.exists());
}

#[test]
fn assembled_step_binds_guarded_candidates_to_real_module_bytes() {
    let case = Case::new();
    let out = case.dir.join("bundle");
    let bundle = package_step(&case.save(), &out, "ptxas").unwrap();
    let graph_path = bundle.graph.unwrap();
    let graph = file(&graph_path);
    let binding = file(out.join("bindings.json"));
    assert_eq!(
        sha256_hex(&fs::read(graph_path).unwrap()),
        binding["graph_sha256"]
    );
    assert_eq!(binding["kernels"].as_array().unwrap().len(), 5);
    assert_eq!(binding["frame_bytes"], 4096);
    assert_eq!(binding["writes"], case.input["writes"]);
    assert_eq!(graph["groups"][0]["size"], 2);
    assert_eq!(
        graph["programs"][0]["calls"][3]["args"][1]["State"]["byte_offset"]["Const"],
        8192
    );
    assert_eq!(bundle.candidates.len(), 4);
    assert!(!out.join("candidate.json").exists());
    for m in graph["modules"].as_array().unwrap() {
        let data = fs::read(out.join(m["source"].as_str().unwrap())).unwrap();
        assert!(data.starts_with(b"\x7fELF"));
        assert_eq!(sha256_hex(&data), m["sha256"]);
        assert_eq!(m["target_sm"], "sm_120");
    }
    for (i, path) in bundle.candidates.iter().enumerate() {
        let c = file(path);
        let op = &graph["ops"][i];
        assert_eq!(c["op"], op["name"]);
        let mut launches = c["launches"].clone();
        for l in launches.as_array_mut().unwrap() {
            if let Some(index) = l.pointer_mut("/action/Kernel/module") {
                let m = &c["modules"][index.as_u64().unwrap() as usize];
                *index = json!(
                    graph["modules"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .position(|decl| decl == m)
                        .unwrap()
                );
            }
        }
        assert_eq!(launches, op["launches"]);
    }
    for (i, n) in [1, 2].iter().enumerate() {
        let launch = &graph["ops"][0]["launches"][i];
        assert_eq!(launch["when"], json!({"param":2,"min":n,"max":n}));
        assert_eq!(launch["action"]["Kernel"]["block"][0], *n);
    }
    let partial = &graph["ops"][2]["launches"];
    let args = &partial[0]["action"]["Kernel"]["args"];
    assert_eq!(
        args[0]["Slice"]["byte_offset"],
        json!({"Mul":[{"Rank":0},{"Const":8}]})
    );
    assert_eq!(args[1]["Slice"]["resource"], json!({"Local":0}));
    assert_eq!(partial[1]["action"]["Collective"]["op"], "AllReduce");
    assert!(partial[1]["when"].is_null());
}
