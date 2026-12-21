//! Assemble, publish and replay bundles from the verified frame bytes.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use verikernel_check::CheckedKernel;
use verikernel_check::step_cert::{CheckedStep, Role, Step};

use super::{Error, Layout, Manifest, Output};
use crate::{ModuleDeclJson, PackageSpec, package_checked_kernel, sha256_hex};

fn save(path: &Path, value: &Value) -> Result<String, Error> {
    let mut contents =
        serde_json::to_vec_pretty(value).map_err(|e| Error::Artifact(e.to_string()))?;
    contents.push(b'\n');
    fs::write(path, &contents)
        .map_err(|e| Error::Artifact(format!("write {}: {e}", path.display())))?;
    Ok(sha256_hex(&contents))
}

/// Persist the exact bytes borrowed by CheckedStep. No source is reopened
/// after verification and no absolute input paths are needed for replay.
fn snapshot(manifest: &Manifest, step: &Step<'_>, dir: &Path) -> Result<String, Error> {
    let root = dir.join("proof");
    fs::create_dir_all(root.join("frames")).map_err(|e| Error::Artifact(e.to_string()))?;
    let mut copy = serde_json::to_value(manifest).map_err(|e| Error::Artifact(e.to_string()))?;
    let mut saved = BTreeSet::new();
    for (i, stage) in step.stages.iter().enumerate() {
        for (j, bucket) in stage.buckets.iter().enumerate() {
            for (key, bytes) in [
                ("spec", bucket.spec),
                ("program", bucket.program),
                ("launch", bucket.launch),
            ] {
                let file = format!("frames/{}", sha256_hex(bytes));
                if saved.insert(file.clone()) {
                    fs::write(root.join(&file), bytes)
                        .map_err(|e| Error::Artifact(format!("write {file}: {e}")))?;
                }
                copy["stages"][i]["buckets"][j][key] = json!(file);
            }
        }
    }
    save(&root.join("step.json"), &copy)
}

struct Assembly<'a> {
    dir: &'a Path,
    ptxas: &'a str,
    repro: String,
    modules: Vec<ModuleDeclJson>,
    // Equal PTX under the step's single target can share a cubin. Each
    // variant is independently verified and keeps its own launch geometry.
    compiled: BTreeMap<Vec<u8>, usize>,
}

impl Assembly<'_> {
    fn assemble(
        &mut self,
        name: &str,
        kernel: &CheckedKernel<'_>,
        params: &BTreeMap<u32, u32>,
    ) -> Result<usize, Error> {
        let idx = if let Some(&idx) = self.compiled.get(kernel.emit()) {
            idx
        } else {
            let idx = self.modules.len();
            let mut options =
                PackageSpec::new(name, format!("kernel_{idx}"), self.dir, &self.repro);
            options.ptxas_bin = self.ptxas.to_owned();
            options.dim_param_overrides.clone_from(params);
            let artifact = package_checked_kernel(kernel, &options, None)
                .map_err(|e| Error::Artifact(format!("{name}: {e}")))?;
            // Never publish an unguarded single-bucket candidate.
            fs::remove_file(artifact.candidate_path).map_err(|e| Error::Artifact(e.to_string()))?;
            let module = artifact
                .candidate
                .modules
                .into_iter()
                .next()
                .ok_or_else(|| Error::Artifact(format!("{name} missing module")))?;
            self.modules.push(module);
            self.compiled.insert(kernel.emit().to_vec(), idx);
            idx
        };
        Ok(idx)
    }
}

fn collective(guard: &Value) -> Value {
    json!({"when":guard,"action":{"Collective":{
        "op":"AllReduce","group":0,"count":{"Const":1},
        "src":{"resource":{"Local":0},"byte_offset":{"Const":0}},
        "dst":{"resource":{"Param":1},"byte_offset":{"Const":0}}
    }}})
}

fn render(
    manifest: &Manifest,
    checked: &CheckedStep<'_>,
    layout: &Layout,
    mut builder: Assembly<'_>,
) -> Result<(), Error> {
    let step = checked.step();
    let mut groups = Vec::new();
    let mut ops = Vec::new();
    let mut calls = Vec::new();
    let mut bindings = Vec::new();
    let mut candidates = BTreeMap::new();
    for (i, (st, ks)) in step.stages.iter().zip(checked.kernels()).enumerate() {
        let name = &manifest.stages[i].name;
        let (params, args) = layout.signature(manifest, st, checked.layout())?;
        let table = &layout.tables[i];
        let mut launches = Vec::new();
        let mut variants = Vec::new();
        let mut modules = Vec::new();
        let mut locals = Vec::new();
        let mut ids = BTreeMap::new();
        for ((b, kernel), action) in st.buckets.iter().zip(ks).zip(&table.launches) {
            let module = builder.assemble(name, kernel, &table.dimensions)?;
            bindings.push(json!({"stage":i,"min":b.min,"max":b.max,
                "spec":sha256_hex(b.spec),"program":sha256_hex(b.program),
                "launch":sha256_hex(b.launch),"ptx":sha256_hex(kernel.emit()),
                "cubin":builder.modules[module].sha256}));
            if manifest.stages[i].grid_from_axis && !variants.is_empty() {
                continue;
            }
            let mut launch = action.clone();
            let local = *ids.entry(module).or_insert_with(|| {
                modules.push(builder.modules[module].clone());
                modules.len() - 1
            });
            launch["action"]["Kernel"]["module"] = json!(local);
            variants.push(launch.clone());
            launch["action"]["Kernel"]["module"] = json!(module);
            // All ranks take exactly one identical AllReduce on lane zero.
            // The engine requires every action in a tiled op to share its guard.
            if st.reduction.is_some() {
                let reduce = collective(&launch["when"]);
                launches.extend([launch, reduce.clone()]);
                variants.push(reduce);
            } else {
                launches.push(launch);
            }
        }
        if let Some(r) = &st.reduction {
            if groups.is_empty() {
                groups.push(json!({"name":"ranks","size":r.world_size}));
            }
            locals.push(json!({"name":"partial_sum","dtype":"F32","shape":[{"Const":1}]}));
        }
        let candidate = json!({"op":name,"modules":modules,"locals":locals,"launches":variants,
            "provenance":{"target_sm":manifest.target_sm,"repro_cmd":builder.repro}});
        let path = format!("candidates/{name}.json");
        let digest = save(&builder.dir.join(&path), &candidate)?;
        candidates.insert(path, digest);
        ops.push(json!({"name":name,"params":params,"locals":locals,"launches":launches}));
        calls.push(json!({"id":i,"op":i,"args":args,"lane":0,"after":[]}));
    }
    let vars: Vec<_> = manifest
        .domains
        .iter()
        .map(|d| json!({"name":d.name,"min":1,"max":d.max}))
        .collect();
    let graph = json!({"vars":vars,"groups":groups,"buffers":layout.buffers,"states":layout.states,
        "modules":builder.modules,"ops":ops,"programs":[{"name":manifest.program,
            "kind":{"Step":{"graph_capture":manifest.graph_capture}},"calls":calls}]});
    let path = builder.dir.join("step_graph.json");
    let digest = save(&path, &graph)?;
    let source = snapshot(manifest, step, builder.dir)?;
    let writes: Vec<_> = step
        .writes
        .iter()
        .map(|p| json!({"slot":p.slot,"index":p.index}))
        .collect();
    let pages: Vec<_> = step
        .slots
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s.role {
            Role::Paged { capacity } => {
                Some(json!({"slot":i,"state":layout.ids[i],"capacity":capacity,
                    "plane_offset":checked.layout().plane_offsets()[i]}))
            }
            _ => None,
        })
        .collect();
    save(
        &builder.dir.join("bindings.json"),
        &json!({"graph_sha256":digest, "manifest_sha256":source, "target_sm":manifest.target_sm,
        "candidates":candidates, "kernels":bindings,"writes":writes,"pages":pages,"frame_bytes":checked.layout().frame_bytes()}),
    )?;
    Ok(())
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Only the freshly rebuilt tree controls which paths are visited.
fn compare(expected: &Path, actual: &Path) -> Result<(), Error> {
    let io = |e: std::io::Error| Error::Artifact(format!("compare {}: {e}", actual.display()));
    let files: BTreeSet<_> = fs::read_dir(expected)
        .map_err(io)?
        .map(|file| file.map(|f| f.file_name()))
        .collect::<Result<_, _>>()
        .map_err(io)?;
    for name in files {
        let src = expected.join(&name);
        let dst = actual.join(&name);
        if src.is_dir() {
            compare(&src, &dst)?;
            continue;
        }
        let wanted = fs::read(&src).map_err(io)?;
        let found =
            fs::read(&dst).map_err(|e| Error::Artifact(format!("read {}: {e}", dst.display())))?;
        if wanted != found {
            return Err(Error::Artifact(format!(
                "{} expected sha256 {}, found {}",
                dst.display(),
                sha256_hex(&wanted),
                sha256_hex(&found)
            )));
        }
    }
    Ok(())
}

pub(super) fn assemble_step(
    manifest: &Manifest,
    checked: &CheckedStep<'_>,
    layout: &Layout,
    output: &Output<'_>,
    repro: String,
) -> Result<(), Error> {
    let out = output.dir;
    let parent = if output.compare {
        std::env::temp_dir()
    } else {
        out.parent()
            .ok_or_else(|| Error::Input("expected bundle directory".into()))?
            .to_owned()
    };
    let temp = parent.join(format!(
        ".step-{}-{}",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let io =
        |e: std::io::Error| Error::Artifact(format!("assemble step for {}: {e}", out.display()));
    fs::create_dir_all(parent).map_err(io)?;
    fs::create_dir(&temp).map_err(io)?;
    let result = (|| {
        fs::create_dir(temp.join("candidates")).map_err(io)?;
        let builder = Assembly {
            dir: &temp,
            ptxas: output.ptxas,
            repro,
            modules: vec![],
            compiled: BTreeMap::new(),
        };
        render(manifest, checked, layout, builder)?;
        if output.compare {
            compare(&temp, out)
        } else {
            fs::rename(&temp, out).map_err(io)
        }
    })();
    if output.compare || result.is_err() {
        let _ = fs::remove_dir_all(&temp);
    }
    result
}
