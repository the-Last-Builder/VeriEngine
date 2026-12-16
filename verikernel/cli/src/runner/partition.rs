//! Compile both sides of a checked mathematical cut and publish one complete patch.

use super::{
    CliOutcome, Kernel, assemble, certificate, duration_ms, fmt_duration, make_temp_sibling,
    read_kernel, read_spec, sanitize_inline, serialize_json, shell_quote, verify_for_compile,
    write_failure_facts, write_verify_summary_fact,
};
use crate::makos_adapter::{
    CandidateBuildInput, build_op_candidate,
    partition::{check_graph, combine},
};
use crate::ptxas::CubinBuildInfo;
use makos_opt::OpCandidate;
use makos_step::StepGraph;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use verikernel::graph::{Partition, check_model_math, partition_after};
use verikernel::smt::SolverMode;
use verikernel::spec::{FusionStage, OpSpec, SpecDType};
use verikernel::verify::{
    Domain, FailureDiagnostic, GraphNumerics, Verdict, VerifyReport, check_graph_numerics,
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    after: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    storage: BTreeMap<String, SpecDType>,
    stages: [StageFiles; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    graph: Option<PathBuf>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StageFiles {
    ptx: PathBuf,
    launch: PathBuf,
}

fn diagnostic(code: &str, message: impl ToString) -> FailureDiagnostic {
    FailureDiagnostic {
        domain: Domain::Contract,
        code: code.to_string(),
        message: message.to_string(),
        line: 0,
        witness: BTreeMap::new(),
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, FailureDiagnostic> {
    let bytes = fs::read(path)
        .map_err(|e| diagnostic("IoReadPartitionInput", format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| diagnostic("InvalidPartitionInput", format!("{}: {e}", path.display())))
}

#[derive(Serialize)]
struct StageReport {
    entry: String,
    domains: BTreeMap<Domain, verikernel::verify::DomainStatus>,
    obligations_checked: usize,
    verdict: Verdict,
    duration_ms: u64,
}

const ROLES: [&str; 2] = ["producer", "consumer"];

fn load_kernels(
    base: &Path,
    files: &[StageFiles; 2],
) -> Result<[Kernel; 2], Vec<FailureDiagnostic>> {
    let mut errors = Vec::new();
    let pair = files
        .each_ref()
        .map(|f| read_kernel(&base.join(&f.ptx), &base.join(&f.launch)));
    for (role, kernel) in ROLES.into_iter().zip(&pair) {
        match kernel {
            Err(e) => {
                let mut d = e.clone();
                d.message = format!("{role}: {}", d.message);
                errors.push(d);
            }
            Ok(Kernel { launch, .. })
                if launch.multi_gpu.is_some()
                    || !launch.tensor_maps.is_empty()
                    || launch.pdl
                    || !launch.pdl_dependent.is_empty() =>
            {
                errors.push(diagnostic(
                    "UnsupportedPartitionLaunch",
                    format!("{role} requires a single-GPU kernel without tensor maps or PDL"),
                ));
            }
            _ => {}
        }
    }
    let [Ok(a), Ok(b)] = pair else {
        return Err(errors);
    };
    if a.launch.target_sm != b.launch.target_sm {
        errors.push(diagnostic(
            "PartitionTargetMismatch",
            format!(
                "producer targets {}, consumer targets {}",
                a.launch.target_sm, b.launch.target_sm
            ),
        ));
    }
    if errors.is_empty() {
        Ok([a, b])
    } else {
        Err(errors)
    }
}

fn verify_stage(
    index: usize,
    partition: &mut Partition<'_>,
    kernel: &Kernel,
    timeout_ms: u64,
    out: &mut String,
    failures: &mut Vec<FailureDiagnostic>,
) -> StageReport {
    let start = Instant::now();
    let role = ROLES[index];
    let report = if index == 0 {
        partition.verify_producer(&kernel.ptx, &kernel.launch, timeout_ms)
    } else {
        verify_for_compile(
            &kernel.ptx,
            &partition.stages()[index],
            &kernel.launch,
            timeout_ms,
        )
    };
    let elapsed = start.elapsed();
    write_verify_summary_fact(
        out,
        &partition.stages()[index],
        &kernel.launch,
        SolverMode::Dual,
        &report,
        elapsed,
    );
    let VerifyReport {
        verdict,
        domains,
        obligations_checked,
        failures: errors,
    } = report;
    for mut d in errors {
        d.message = format!("{role}: {}", d.message);
        failures.push(d);
    }
    StageReport {
        entry: kernel.launch.entry.clone(),
        domains,
        obligations_checked,
        verdict,
        duration_ms: duration_ms(elapsed),
    }
}

/// Verify a two-kernel partition against one source OpSpec. A fresh directory becomes
/// visible only after both assemblies and the optional StepGraph replacement succeed.
pub fn run_partition_compile(
    spec_path: &Path,
    request_path: &Path,
    out_dir: &Path,
    timeout_ms: u64,
    json: bool,
) -> CliOutcome {
    let start = Instant::now();
    let mut out = String::new();
    let mut stages = Vec::new();
    let mut failures = Vec::new();
    let mut op_name = None;
    let mut cubins = Vec::new();
    let mut graph_path = None;
    let mut numerics = GraphNumerics::default();
    let result = (|| -> Result<Verdict, FailureDiagnostic> {
        let (source_raw, source) = read_spec(spec_path)?;
        op_name = Some(source.op_name.clone());
        let request: Request = read_json(request_path)?;
        let mut partition = partition_after(&source, &request.after, &request.storage)
            .map_err(|e| diagnostic("InvalidPartition", e))?;
        let base = request_path.parent().unwrap_or_else(|| Path::new("."));
        let graph = request
            .graph
            .as_ref()
            .map(|path| {
                check_graph(read_json(&base.join(path))?, &source)
                    .map_err(|e| diagnostic("PartitionGraphMismatch", e))
            })
            .transpose()?;
        let kernels = match load_kernels(base, &request.stages) {
            Ok(pair) => pair,
            Err(errors) => {
                failures = errors;
                return Ok(Verdict::Fail);
            }
        };
        for (index, kernel) in kernels.iter().enumerate() {
            stages.push(verify_stage(
                index,
                &mut partition,
                kernel,
                timeout_ms,
                &mut out,
                &mut failures,
            ));
        }
        for verdict in [Verdict::Fail, Verdict::Inconclusive] {
            if stages.iter().any(|s| s.verdict == verdict) {
                return Ok(verdict);
            }
        }
        let composition = partition
            .stages()
            .iter()
            .map(|spec| FusionStage {
                spec: spec.clone(),
                args: spec
                    .params
                    .iter()
                    .map(|p| (p.name().to_owned(), p.name().to_owned()))
                    .collect(),
            })
            .collect();
        let checked = check_model_math(&source, composition)
            .map_err(|e| diagnostic("InvalidPartition", e))?;
        let launches = kernels.each_ref().map(|k| (k.ptx.as_str(), &k.launch));
        numerics = check_graph_numerics(&checked, &launches, timeout_ms);
        if !numerics.unproved.is_empty() {
            for issue in &numerics.unproved {
                let mut d = diagnostic("PartitionToleranceUnproved", issue);
                d.domain = Domain::Numerics;
                failures.push(d);
            }
            return Ok(Verdict::Inconclusive);
        }
        cubins = publish(
            &partition,
            &kernels,
            graph.as_ref(),
            out_dir,
            &source_raw,
            request,
            timeout_ms,
        )
        .map_err(|e| diagnostic("PartitionBuildError", e))?
        .into();
        graph_path = graph.map(|_| out_dir.join("graph.json"));
        Ok(Verdict::Pass)
    })();
    let verdict = result.unwrap_or_else(|e| {
        failures.push(e);
        Verdict::Fail
    });
    let elapsed = start.elapsed();
    let candidate_path = (verdict == Verdict::Pass).then(|| out_dir.join("candidate.json"));
    if json {
        let payload = serde_json::json!({
            "command":"compile","verdict":verdict,"op_name":op_name,"solver":"dual",
            "duration_ms":duration_ms(elapsed),
            "obligations_checked":stages.iter().map(|s|s.obligations_checked).sum::<usize>() + numerics.obligations_checked,
            "error_bounds": numerics.bounds,
            "stages":stages,"failures":failures,"cubins":cubins,
            "candidate_path":candidate_path,"graph_path":graph_path,
        });
        return CliOutcome {
            verdict,
            stdout: serialize_json(&payload),
        };
    }
    write_failure_facts(&mut out, &failures);
    let path = candidate_path.as_ref().map_or_else(
        || "none".to_owned(),
        |p| sanitize_inline(&p.to_string_lossy()),
    );
    let _ = writeln!(
        out,
        "{verdict} · candidate={path} · {}",
        fmt_duration(elapsed)
    );
    CliOutcome {
        verdict,
        stdout: out,
    }
}

fn write_file(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("cannot write `{}`: {e}", path.display()))
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let mut data =
        serde_json::to_vec_pretty(value).map_err(|e| format!("{}: {e}", path.display()))?;
    data.push(b'\n');
    write_file(path, data)
}

fn build_stage(
    role: &str,
    spec: &OpSpec,
    kernel: &Kernel,
    temp: &Path,
    dest: &Path,
    repro: &str,
) -> Result<(OpCandidate, CubinBuildInfo), String> {
    // Assemble the verified bytes, even if the caller edits the original PTX concurrently.
    let ptx = temp.join(format!("{role}.ptx"));
    write_file(&ptx, &kernel.ptx)?;
    let spec_raw = serde_json::to_string_pretty(spec).map_err(|e| e.to_string())? + "\n";
    write_file(&temp.join(format!("{role}.spec.json")), &spec_raw)?;
    write_file(
        &temp.join(format!("{role}.launch.json")),
        &kernel.launch_raw,
    )?;
    let name = format!("{role}.cubin");
    let cubin = assemble(&ptx, &temp.join(&name), &kernel.launch)?;
    let cert = certificate(
        &kernel.ptx,
        &spec_raw,
        &kernel.launch_raw,
        &kernel.launch,
        &cubin,
    )?;
    write_file(&temp.join(format!("{name}.vkcert.json")), cert)?;
    let candidate = build_op_candidate(&CandidateBuildInput {
        op_name: &spec.op_name,
        module_name: &format!(
            "{}_{}",
            spec.op_name,
            cubin.sha256.chars().take(16).collect::<String>()
        ),
        cubin_source: dest
            .join(name)
            .to_str()
            .ok_or("expected UTF-8 artifact path")?,
        cubin_sha256: &cubin.sha256,
        target_sm: &kernel.launch.target_sm,
        repro_cmd: repro,
        ptx_src: &kernel.ptx,
        spec,
        launch: &kernel.launch,
    })?;
    Ok((candidate, cubin))
}

fn publish(
    partition: &Partition<'_>,
    kernels: &[Kernel; 2],
    graph: Option<&StepGraph>,
    dir: &Path,
    source_raw: &str,
    mut request: Request,
    timeout_ms: u64,
) -> Result<[CubinBuildInfo; 2], String> {
    let dest = std::path::absolute(dir).map_err(|e| e.to_string())?;
    let parent = dest.parent().ok_or("missing output parent directory")?;
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    if dest.try_exists().map_err(|e| e.to_string())? {
        return Err(format!(
            "output directory `{}` already exists",
            dest.display()
        ));
    }
    let temp = make_temp_sibling(&dest);
    fs::create_dir(&temp).map_err(|e| format!("{}: {e}", temp.display()))?;
    let result = (|| {
        write_file(&temp.join("source.spec.json"), source_raw)?;
        request.stages = ROLES.map(|role| StageFiles {
            ptx: format!("{role}.ptx").into(),
            launch: format!("{role}.launch.json").into(),
        });
        if let Some(graph) = graph {
            write_json(&temp.join("baseline.json"), graph)?;
            request.graph = Some("baseline.json".into());
        }
        write_json(&temp.join("request.json"), &request)?;
        let quote = |name: &str| shell_quote(&dest.join(name).to_string_lossy());
        let repro = format!(
            "verikernel compile --spec {} --partition {} --out-dir {} --timeout-ms {timeout_ms}",
            quote("source.spec.json"),
            quote("request.json"),
            shell_quote(&format!("{}.replay", dest.display()))
        );
        let build = |i: usize| {
            build_stage(
                ROLES[i],
                &partition.stages()[i],
                &kernels[i],
                &temp,
                &dest,
                &repro,
            )
            .map_err(|e| format!("{}: {e}", ROLES[i]))
        };
        let (first, a) = build(0)?;
        let (second, b) = build(1)?;
        let candidate = combine(partition, [first, second])?;
        write_json(&temp.join("candidate.json"), &candidate)?;
        if let Some(graph) = graph {
            let patched = makos_opt::apply_patch(graph, &candidate.op, &candidate.patch)
                .map_err(|e| format!("cannot apply partition to `{}`: {e}", candidate.op))?;
            write_json(&temp.join("graph.json"), patched.graph())?;
        }
        fs::rename(&temp, &dest)
            .map_err(|e| format!("cannot publish `{}`: {e}", dest.display()))?;
        Ok([a, b])
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&temp);
    }
    result
}
