//! Persist the same frames and hints the library certified. Replaying the
//! manifest in a separate process also checks CLI decoding and call order.
//! Set VK_EXPORT_DECODE_DIR to a fresh directory to retain the packages.
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use verikernel::{Submission, TargetArch};
use verikernel_cli::{
    CallBindingJson, CallSubmissionJson, GraphManifestJson, PackageSpec, PackagedGraph,
    SlotDeclJson, sha256_hex, target_arch_str,
};
use verimath_model::graph::GraphSpec;

pub struct Output {
    dir: PathBuf,
    temporary: bool,
}

impl Drop for Output {
    fn drop(&mut self) {
        if self.temporary {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

impl Output {
    pub fn new(target: TargetArch, label: &str, key: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("VK_EXPORT_DECODE_DIR");
        let temporary = root.is_none();
        let dir = if let Some(root) = root {
            let base = PathBuf::from(root)
                .join(target_arch_str(target))
                .join(label);
            fs::create_dir_all(&base).unwrap();
            base.join(sha256_hex(key))
        } else {
            std::env::temp_dir().join(format!(
                "checked-ptx-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ))
        };
        fs::create_dir(&dir).expect("fresh package directory");
        Self { dir, temporary }
    }

    pub fn single(target: TargetArch, entry: &str, sub: &Submission) -> Self {
        let (s, p, l) = sub.frames();
        let out = Self::new(target, entry, &[s, p, l].concat());
        if !out.temporary {
            out.write_call(entry, sub);
        }
        out
    }

    pub fn spec(&self, entry: &str) -> PackageSpec {
        PackageSpec::new(
            entry,
            entry,
            self.dir.join(entry),
            "cargo test --offline --locked -p verikernel-cli --test package --release decode_sota::",
        )
    }

    fn write_call(&self, name: &str, sub: &Submission) {
        let (s, p, l) = sub.frames();
        let dir = self.dir.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("spec"), s).unwrap();
        fs::write(dir.join("program"), p).unwrap();
        fs::write(dir.join("launch"), l).unwrap();
        fs::write(dir.join("hints"), sub.hints_bytes().unwrap()).unwrap();
        fs::write(dir.join("kernel.ptx"), sub.ptx_bytes().unwrap()).unwrap();
    }

    pub fn replay(
        &self,
        frame: &[u8],
        graph: &GraphSpec,
        submissions: [&Submission; 2],
        package: &PackagedGraph,
    ) {
        assert_eq!(graph.calls.len(), 2);
        assert_eq!(package.artifacts.len(), 2);
        assert!(graph.states.is_empty());
        let mut manifest = GraphManifestJson {
            ref_spec: "reference".into(),
            slots: graph.slots.iter().map(SlotDeclJson::from_model).collect(),
            states: vec![],
            calls: vec![],
        };
        fs::write(self.dir.join(&manifest.ref_spec), frame).unwrap();
        for (i, sub) in submissions.into_iter().enumerate() {
            let name = &package.artifacts[i].entry;
            let b = &graph.calls[i].binding;
            self.write_call(name, sub);
            let dir = PathBuf::from(name);
            manifest.calls.push(CallSubmissionJson {
                spec: dir.join("spec"),
                cut_spec: None,
                program: dir.join("program"),
                launch: dir.join("launch"),
                hints: Some(dir.join("hints")),
                binding: CallBindingJson {
                    dims: b.dims.clone(),
                    scalars: b.scalars.clone(),
                    buffers: b.buffers.clone(),
                },
                op: Some(name.clone()),
                module_name: Some(name.clone()),
                dim_params: Default::default(),
            });
        }
        let path = self.dir.join("graph.json");
        fs::write(&path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
        for op in ["verify-graph", "package-graph"] {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_verikernel"));
            cmd.current_dir(&self.dir)
                .args([op, "--manifest", "graph.json", "--json"]);
            if op == "package-graph" {
                cmd.args(["--out-dir", "replay"]);
            }
            let out = cmd.output().expect("graph command");
            assert!(
                out.status.success(),
                "{op} failed\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(report["command"], op);
            assert_eq!(report["verdict"], "PASS");
            assert_eq!(report["exit_code"], 0);
            assert_eq!(report["calls"], 2);
            assert_eq!(report["slots"], package.slot_count);
            assert_eq!(
                report["verified_outputs"],
                serde_json::json!(package.verified_outputs)
            );
            if op == "package-graph" {
                let artifacts = report["artifacts"].as_array().unwrap();
                assert_eq!(artifacts.len(), 2);
                for (i, a) in package.artifacts.iter().enumerate() {
                    let b = &artifacts[i];
                    assert_eq!(b["call"], i);
                    assert_eq!(b["entry"], a.entry);
                    assert_eq!(b["target_sm"], a.target_sm);
                    assert_eq!(b["sha256"], a.sha256);
                    assert_eq!(b["registers"], a.ptxas.registers.unwrap());
                    let bytes = fs::read(self.dir.join("replay").join(&a.sha256)).unwrap();
                    assert_eq!(sha256_hex(&bytes), a.sha256);
                }
            }
        }
        self.reject_unbound(manifest);
    }

    // Keep both cuts and the complete graph unchanged. Present a valid
    // second kernel and its own hints as the implementation of the first.
    fn reject_unbound(&self, mut manifest: GraphManifestJson) {
        let [first, second] = manifest.calls.as_mut_slice() else {
            panic!("expected two calls");
        };
        first.cut_spec = Some(first.spec.clone());
        first.spec.clone_from(&second.spec);
        first.program.clone_from(&second.program);
        first.launch.clone_from(&second.launch);
        first.hints.clone_from(&second.hints);
        let bad = self.dir.join("unbound.json");
        fs::write(&bad, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_verikernel"))
            .current_dir(&self.dir)
            .args([
                "package-graph",
                "--manifest",
                "unbound.json",
                "--out-dir",
                "rejected",
                "--json",
            ])
            .output()
            .unwrap();
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["category"], "Verify");
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(report["exit_code"], 1);
        assert_eq!(report["verdict"], "FAIL");
        let mismatch = verikernel_check::GraphBindError::CutSpecMismatch { call: 0 };
        assert_eq!(report["detail"], format!("{mismatch:?}"));
        assert!(report.get("artifacts").is_none());
        assert!(!self.dir.join("rejected").exists());
        fs::remove_file(bad).unwrap();
    }
}
