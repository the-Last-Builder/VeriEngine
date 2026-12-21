#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::dbg_macro
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde::Serialize;
use verikernel_check::{GraphBindError, Verdict, verify, verify_certified_graph};
use verikernel_cli::{
    GraphManifestJson, PackageSpec, package_checked_graph, package_checked_kernel, sha256_hex,
    target_arch_str,
};
use verikernel_format::{OwnedHints, read_hints, read_launch, read_spec};

#[derive(Parser)]
#[command(
    name = "verikernel",
    about = "Certify frozen VeriKernel frames and package verified .cubin + OpCandidate artifacts."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Verify frozen (spec, program, launch) frames and emit a verdict.
    Verify {
        /// Path to frozen operator specification frame (S).
        #[arg(long)]
        spec: PathBuf,
        /// Path to frozen kernel program frame (P).
        #[arg(long)]
        program: PathBuf,
        /// Path to frozen launch metadata frame (L).
        #[arg(long)]
        launch: PathBuf,
        /// Optional path to frozen canonical hints frame (H).
        #[arg(long)]
        hints: Option<PathBuf>,
        /// Emit structured JSON output instead of line-oriented facts.
        #[arg(long)]
        json: bool,
    },
    /// Verify frozen frames, assemble certified PTX via ptxas (zero spills),
    /// and emit content-addressed .cubin plus OpCandidate JSON.
    Package(PackageArgs),
    /// Verify every cut kernel in a graph manifest and certify full VeriGraph
    /// decomposition + canonical cut-to-kernel binding.
    VerifyGraph {
        /// Path to the JSON graph manifest binding reference spec and cut submissions.
        #[arg(long)]
        manifest: PathBuf,
        /// Emit structured JSON output instead of line-oriented facts.
        #[arg(long)]
        json: bool,
    },
    /// Verify a complete multi-cut graph via verify_certified_graph and package
    /// every certified kernel into zero-spill .cubin + OpCandidate JSON artifacts.
    PackageGraph(PackageGraphArgs),
    /// Verify whole-step wiring, guards, page writes and shard reductions.
    VerifyStep {
        /// JSON step manifest providing the original frozen kernel inputs.
        #[arg(long)]
        manifest: PathBuf,
        /// Rebuild and compare every referenced file in this bundle.
        #[arg(long)]
        bundle: Option<PathBuf>,
        /// Assembler for byte comparison. Defaults to ptxas.
        #[arg(long, requires = "bundle")]
        ptxas: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Verify and publish a StepGraph and its complete guarded candidates.
    PackageStep(PackageGraphArgs),
}

#[derive(Args)]
struct PackageGraphArgs {
    /// JSON manifest for the selected graph or step command.
    #[arg(long)]
    manifest: PathBuf,
    /// Output directory for content-addressed <sha256> cubin blobs and candidate JSONs.
    #[arg(long)]
    out_dir: PathBuf,
    /// Optional ptxas executable path (defaults to `ptxas`).
    #[arg(long, default_value = "ptxas")]
    ptxas: String,
    /// Emit structured JSON output instead of line-oriented facts.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct PackageArgs {
    /// Path to frozen operator specification frame (S).
    #[arg(long)]
    spec: PathBuf,
    /// Path to frozen kernel program frame (P).
    #[arg(long)]
    program: PathBuf,
    /// Path to frozen launch metadata frame (L).
    #[arg(long)]
    launch: PathBuf,
    /// Optional path to frozen canonical hints frame (H).
    #[arg(long)]
    hints: Option<PathBuf>,
    /// Target operator name inside the consuming StepGraph.
    #[arg(long)]
    op: String,
    /// Output directory for content-addressed <sha256> cubin and default candidate.json.
    #[arg(long)]
    out_dir: PathBuf,
    /// Optional logical module symbol name (defaults to `cand_<op>`).
    #[arg(long)]
    module_name: Option<String>,
    /// Optional explicit path for candidate.json (defaults to <out-dir>/candidate.json).
    #[arg(long)]
    candidate_out: Option<PathBuf>,
    /// Optional reproduction command stored in provenance.repro_cmd.
    #[arg(long)]
    repro_cmd: Option<String>,
    /// Optional ptxas executable path (defaults to `ptxas`).
    #[arg(long, default_value = "ptxas")]
    ptxas: String,
    /// Optional symbolic dim-to-param mappings (`<dim_id>=<param_idx>`).
    #[arg(long = "dim-param")]
    dim_params: Vec<String>,
    /// Emit structured JSON output instead of line-oriented facts.
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
struct CliReport {
    command: &'static str,
    verdict: &'static str,
    exit_code: u8,
    duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    category: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_sm: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ptx_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ptx_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hints_reused: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hints_issue: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cubin_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cubin_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    registers: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    calls: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    slots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_outputs: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_states: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifacts: Option<Vec<GraphArtifactReport>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    step: Option<verikernel_cli::step_graph::StepReport>,
}

#[derive(Serialize)]
struct GraphArtifactReport {
    call: usize,
    op: String,
    target_sm: String,
    entry: String,
    sha256: String,
    cubin_path: String,
    candidate_path: String,
    cubin_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    registers: Option<u32>,
}

impl CliReport {
    fn empty(
        command: &'static str,
        verdict: &'static str,
        exit_code: u8,
        duration_ms: u64,
    ) -> Self {
        Self {
            command,
            verdict,
            exit_code,
            duration_ms,
            category: None,
            target_sm: None,
            entry: None,
            ptx_bytes: None,
            ptx_sha256: None,
            hints_reused: None,
            hints_issue: None,
            sha256: None,
            cubin_path: None,
            candidate_path: None,
            cubin_bytes: None,
            registers: None,
            calls: None,
            slots: None,
            verified_outputs: None,
            verified_states: None,
            artifacts: None,
            detail: None,
            step: None,
        }
    }
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn read_frame(label: &'static str, path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path)
        .map_err(|err| format!("failed to read {label} frame `{}`: {err}", path.display()))
}

fn load_optional_hints(path: Option<&Path>) -> Result<Option<OwnedHints>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    let bytes = read_frame("hints", path)?;
    let hints = read_hints(&bytes)
        .map_err(|err| format!("failed to decode hints frame `{}`: {err:?}", path.display()))?;
    Ok(Some(hints))
}

fn parse_dim_params(entries: &[String]) -> Result<BTreeMap<u32, u32>, String> {
    let mut map = BTreeMap::new();
    for raw in entries {
        let Some((lhs, rhs)) = raw.split_once('=') else {
            return Err(format!(
                "invalid --dim-param `{raw}` (expected <dim_id>=<param_idx>)"
            ));
        };
        let dim_id = lhs
            .parse::<u32>()
            .map_err(|_| format!("invalid dim_id in --dim-param `{raw}`"))?;
        let param_idx = rhs
            .parse::<u32>()
            .map_err(|_| format!("invalid param_idx in --dim-param `{raw}`"))?;
        map.insert(dim_id, param_idx);
    }
    Ok(map)
}

fn emit_report(report: &CliReport, facts: &[String], as_json: bool) -> ExitCode {
    if as_json {
        match serde_json::to_string_pretty(report) {
            Ok(rendered) => println!("{rendered}"),
            Err(err) => {
                eprintln!("json serialization error: {err}");
                println!("FAIL · category=CallerApi · detail=json_serialize_error");
                return ExitCode::from(1);
            }
        }
    } else {
        for line in facts {
            println!("{line}");
        }
        let mut final_line = String::from(report.verdict);
        if let Some(cat) = report.category {
            final_line.push_str(&format!(" · category={cat}"));
        }
        if let Some(sm) = &report.target_sm {
            final_line.push_str(&format!(" · target={sm}"));
        }
        if let Some(sha) = &report.sha256 {
            final_line.push_str(&format!(" · sha256={sha}"));
        }
        if let Some(bytes) = report.cubin_bytes {
            final_line.push_str(&format!(" · cubin_bytes={bytes}"));
        }
        if let Some(detail) = &report.detail {
            let single_line = detail.replace('\n', " ");
            final_line.push_str(&format!(" · detail={single_line}"));
        }
        final_line.push_str(&format!(" · {}ms", report.duration_ms));
        println!("{final_line}");
    }
    ExitCode::from(report.exit_code)
}

fn verify_with_optional_hints<'a>(
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
    hints: Option<&OwnedHints>,
) -> verikernel_check::Report<'a> {
    match hints {
        Some(owned) => {
            let track_slices = owned.track_slices();
            let borrowed = owned.as_hints(&track_slices);
            verify(s, p, l, Some(&borrowed))
        }
        None => verify(s, p, l, None),
    }
}

fn fail_report(
    command: &'static str,
    category: &'static str,
    detail: String,
    start: Instant,
    as_json: bool,
) -> ExitCode {
    let mut report = CliReport::empty(command, "FAIL", 1, elapsed_ms(start));
    report.category = Some(category);
    report.detail = Some(detail);
    emit_report(&report, &[], as_json)
}

fn inconclusive_report(
    command: &'static str,
    detail: String,
    hints_reused: Option<u64>,
    hints_issue: Option<String>,
    start: Instant,
    as_json: bool,
) -> ExitCode {
    let mut report = CliReport::empty(command, "INCONCLUSIVE", 2, elapsed_ms(start));
    report.category = Some("Verify");
    report.hints_reused = hints_reused;
    report.hints_issue = hints_issue;
    report.detail = Some(detail);
    emit_report(&report, &[], as_json)
}

fn run_verify(
    spec_path: &Path,
    program_path: &Path,
    launch_path: &Path,
    hints_path: Option<&Path>,
    as_json: bool,
) -> ExitCode {
    let start = Instant::now();
    let s = match read_frame("spec", spec_path) {
        Ok(bytes) => bytes,
        Err(detail) => return fail_report("verify", "CallerApi", detail, start, as_json),
    };
    let p = match read_frame("program", program_path) {
        Ok(bytes) => bytes,
        Err(detail) => return fail_report("verify", "CallerApi", detail, start, as_json),
    };
    let l = match read_frame("launch", launch_path) {
        Ok(bytes) => bytes,
        Err(detail) => return fail_report("verify", "CallerApi", detail, start, as_json),
    };
    let owned_hints = match load_optional_hints(hints_path) {
        Ok(hints) => hints,
        Err(detail) => return fail_report("verify", "CallerApi", detail, start, as_json),
    };

    let verify_start = Instant::now();
    let check_report = verify_with_optional_hints(&s, &p, &l, owned_hints.as_ref());
    let hints_reused = owned_hints.as_ref().map(|_| check_report.work.reused);
    let hints_issue = owned_hints
        .as_ref()
        .and_then(|_| check_report.work.issue.map(|issue| format!("{issue:?}")));
    match check_report.verdict {
        Verdict::Pass(checked) => {
            let verify_ms = elapsed_ms(verify_start);
            let (target_sm, entry) = match read_launch(checked.frames().2) {
                Ok(launch) => (
                    target_arch_str(launch.target_arch).to_owned(),
                    String::from_utf8_lossy(&launch.entry_name).into_owned(),
                ),
                Err(_) => ("unknown".to_owned(), "unknown".to_owned()),
            };
            let ptx_bytes = checked.emit().len();
            let ptx_sha256 = sha256_hex(checked.emit());
            let mut verify_fact = format!(
                "verify · target={target_sm} · entry={entry} · ptx_bytes={ptx_bytes} · ptx_sha256={ptx_sha256}"
            );
            if let Some(reused) = hints_reused {
                verify_fact.push_str(&format!(" · hints_reused={reused}"));
            }
            if let Some(issue) = &hints_issue {
                verify_fact.push_str(&format!(" · hints_issue={issue}"));
            }
            verify_fact.push_str(&format!(" · {verify_ms}ms"));
            let facts = vec![verify_fact];
            let mut report = CliReport::empty("verify", "PASS", 0, elapsed_ms(start));
            report.target_sm = Some(target_sm);
            report.entry = Some(entry);
            report.ptx_bytes = Some(ptx_bytes);
            report.ptx_sha256 = Some(ptx_sha256);
            report.hints_reused = hints_reused;
            report.hints_issue = hints_issue;
            emit_report(&report, &facts, as_json)
        }
        Verdict::Fail(violation) => {
            fail_report("verify", "Verify", format!("{violation:?}"), start, as_json)
        }
        Verdict::Invalid(err) => {
            fail_report("verify", "Verify", format!("{err:?}"), start, as_json)
        }
        Verdict::Inconclusive(pending) => inconclusive_report(
            "verify",
            format!("{pending:?}"),
            hints_reused,
            hints_issue,
            start,
            as_json,
        ),
    }
}

fn run_package(args: PackageArgs) -> ExitCode {
    let start = Instant::now();
    let as_json = args.json;
    let dim_param_overrides = match parse_dim_params(&args.dim_params) {
        Ok(map) => map,
        Err(detail) => return fail_report("package", "CallerApi", detail, start, as_json),
    };
    let s = match read_frame("spec", &args.spec) {
        Ok(bytes) => bytes,
        Err(detail) => return fail_report("package", "CallerApi", detail, start, as_json),
    };
    let p = match read_frame("program", &args.program) {
        Ok(bytes) => bytes,
        Err(detail) => return fail_report("package", "CallerApi", detail, start, as_json),
    };
    let l = match read_frame("launch", &args.launch) {
        Ok(bytes) => bytes,
        Err(detail) => return fail_report("package", "CallerApi", detail, start, as_json),
    };
    let owned_hints = match load_optional_hints(args.hints.as_deref()) {
        Ok(hints) => hints,
        Err(detail) => return fail_report("package", "CallerApi", detail, start, as_json),
    };

    let verify_start = Instant::now();
    let check_report = verify_with_optional_hints(&s, &p, &l, owned_hints.as_ref());
    let hints_reused = owned_hints.as_ref().map(|_| check_report.work.reused);
    let hints_issue = owned_hints
        .as_ref()
        .and_then(|_| check_report.work.issue.map(|issue| format!("{issue:?}")));
    let checked = match check_report.verdict {
        Verdict::Pass(checked) => checked,
        Verdict::Fail(violation) => {
            return fail_report(
                "package",
                "Verify",
                format!("{violation:?}"),
                start,
                as_json,
            );
        }
        Verdict::Invalid(err) => {
            return fail_report("package", "Verify", format!("{err:?}"), start, as_json);
        }
        Verdict::Inconclusive(pending) => {
            return inconclusive_report(
                "package",
                format!("{pending:?}"),
                hints_reused,
                hints_issue,
                start,
                as_json,
            );
        }
    };
    let verify_ms = elapsed_ms(verify_start);
    let ptx_bytes = checked.emit().len();
    let ptx_sha256 = sha256_hex(checked.emit());

    let resolved_module = args
        .module_name
        .unwrap_or_else(|| format!("cand_{}", args.op));
    let resolved_repro = args.repro_cmd.unwrap_or_else(|| {
        format!(
            "verikernel package --spec {} --program {} --launch {} --op {} --out-dir {}",
            args.spec.display(),
            args.program.display(),
            args.launch.display(),
            args.op,
            args.out_dir.display(),
        )
    });
    let mut pkg_spec = PackageSpec::new(args.op, resolved_module, args.out_dir, resolved_repro);
    pkg_spec.candidate_out = args.candidate_out;
    pkg_spec.ptxas_bin = args.ptxas;
    pkg_spec.dim_param_overrides = dim_param_overrides;

    let pkg_start = Instant::now();
    match package_checked_kernel(&checked, &pkg_spec, None) {
        Ok(artifact) => {
            let pkg_ms = elapsed_ms(pkg_start);
            let reg_field = artifact
                .ptxas
                .registers
                .map_or_else(|| "unknown".to_owned(), |r| r.to_string());
            let mut verify_fact = format!(
                "verify · target={} · entry={} · ptx_bytes={} · ptx_sha256={}",
                artifact.target_sm, artifact.entry, ptx_bytes, ptx_sha256
            );
            if let Some(reused) = hints_reused {
                verify_fact.push_str(&format!(" · hints_reused={reused}"));
            }
            if let Some(issue) = &hints_issue {
                verify_fact.push_str(&format!(" · hints_issue={issue}"));
            }
            verify_fact.push_str(&format!(" · {verify_ms}ms"));
            let facts = vec![
                verify_fact,
                format!(
                    "package · sha256={} · cubin={} · candidate={} · regs={} · spills=0 · {}ms",
                    artifact.sha256,
                    artifact.cubin_path.display(),
                    artifact.candidate_path.display(),
                    reg_field,
                    pkg_ms
                ),
            ];
            let mut report = CliReport::empty("package", "PASS", 0, elapsed_ms(start));
            report.target_sm = Some(artifact.target_sm);
            report.entry = Some(artifact.entry);
            report.ptx_bytes = Some(ptx_bytes);
            report.ptx_sha256 = Some(ptx_sha256);
            report.hints_reused = hints_reused;
            report.hints_issue = hints_issue;
            report.sha256 = Some(artifact.sha256);
            report.cubin_path = Some(artifact.cubin_path.display().to_string());
            report.candidate_path = Some(artifact.candidate_path.display().to_string());
            report.cubin_bytes = Some(artifact.cubin_bytes);
            report.registers = artifact.ptxas.registers;
            emit_report(&report, &facts, as_json)
        }
        Err(err) => fail_report("package", err.category(), err.to_string(), start, as_json),
    }
}

struct LoadedCallFrames {
    s: Vec<u8>,
    cut_s: Vec<u8>,
    p: Vec<u8>,
    l: Vec<u8>,
    hints: Option<OwnedHints>,
}

struct LoadedGraphInputs {
    manifest: GraphManifestJson,
    ref_spec_bytes: Vec<u8>,
    calls: Vec<LoadedCallFrames>,
}

fn load_graph_inputs(manifest_path: &Path) -> Result<LoadedGraphInputs, String> {
    let raw = fs::read_to_string(manifest_path).map_err(|err| {
        format!(
            "failed to read graph manifest `{}`: {err}",
            manifest_path.display()
        )
    })?;
    let manifest: GraphManifestJson = serde_json::from_str(&raw).map_err(|err| {
        format!(
            "failed to parse graph manifest `{}`: {err}",
            manifest_path.display()
        )
    })?;
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let ref_path = GraphManifestJson::resolve_path(base_dir, &manifest.ref_spec);
    let ref_spec_bytes = read_frame("ref_spec", &ref_path)?;

    let mut calls = Vec::with_capacity(manifest.calls.len());
    for (idx, call) in manifest.calls.iter().enumerate() {
        let s_path = GraphManifestJson::resolve_path(base_dir, &call.spec);
        let p_path = GraphManifestJson::resolve_path(base_dir, &call.program);
        let l_path = GraphManifestJson::resolve_path(base_dir, &call.launch);
        let s = read_frame("call_spec", &s_path).map_err(|e| format!("call {idx}: {e}"))?;
        let cut_s = match &call.cut_spec {
            Some(custom) => {
                let cut_path = GraphManifestJson::resolve_path(base_dir, custom);
                read_frame("cut_spec", &cut_path).map_err(|e| format!("call {idx}: {e}"))?
            }
            None => s.clone(),
        };
        let p = read_frame("call_program", &p_path).map_err(|e| format!("call {idx}: {e}"))?;
        let l = read_frame("call_launch", &l_path).map_err(|e| format!("call {idx}: {e}"))?;
        let hints_path = call
            .hints
            .as_ref()
            .map(|hp| GraphManifestJson::resolve_path(base_dir, hp));
        let hints =
            load_optional_hints(hints_path.as_deref()).map_err(|e| format!("call {idx}: {e}"))?;
        calls.push(LoadedCallFrames {
            s,
            cut_s,
            p,
            l,
            hints,
        });
    }

    Ok(LoadedGraphInputs {
        manifest,
        ref_spec_bytes,
        calls,
    })
}

fn certify_loaded_graph<'a>(
    loaded: &'a LoadedGraphInputs,
    command: &'static str,
    start: Instant,
    as_json: bool,
) -> Result<verikernel_check::CheckedGraph<'a>, ExitCode> {
    let mut kernels = Vec::with_capacity(loaded.calls.len());
    let mut call_specs = Vec::with_capacity(loaded.calls.len());
    for (idx, call) in loaded.calls.iter().enumerate() {
        let report = verify_with_optional_hints(&call.s, &call.p, &call.l, call.hints.as_ref());
        let checked = match report.verdict {
            Verdict::Pass(k) => k,
            Verdict::Fail(v) => {
                return Err(fail_report(
                    command,
                    "Verify",
                    format!("call {idx}: {v:?}"),
                    start,
                    as_json,
                ));
            }
            Verdict::Invalid(e) => {
                return Err(fail_report(
                    command,
                    "Verify",
                    format!("call {idx}: {e:?}"),
                    start,
                    as_json,
                ));
            }
            Verdict::Inconclusive(pending) => {
                return Err(inconclusive_report(
                    command,
                    format!("call {idx}: {pending:?}"),
                    None,
                    None,
                    start,
                    as_json,
                ));
            }
        };
        let decoded_cut = read_spec(&call.cut_s).map_err(|err| {
            fail_report(
                command,
                "CallerApi",
                format!("call {idx}: failed to decode cut_spec: {err:?}"),
                start,
                as_json,
            )
        })?;
        kernels.push(checked);
        call_specs.push(decoded_cut);
    }

    let graph_spec = loaded
        .manifest
        .to_graph_spec(call_specs)
        .map_err(|detail| fail_report(command, "CallerApi", detail, start, as_json))?;

    match verify_certified_graph(&loaded.ref_spec_bytes, &graph_spec, kernels) {
        Ok(cg) => Ok(cg),
        Err(GraphBindError::DecompositionInconclusive(reason)) => Err(inconclusive_report(
            command,
            format!("{reason:?}"),
            None,
            None,
            start,
            as_json,
        )),
        Err(err) => Err(fail_report(
            command,
            "Verify",
            format!("{err:?}"),
            start,
            as_json,
        )),
    }
}

fn run_verify_graph(manifest_path: &Path, as_json: bool) -> ExitCode {
    let start = Instant::now();
    let loaded = match load_graph_inputs(manifest_path) {
        Ok(loaded) => loaded,
        Err(detail) => return fail_report("verify-graph", "CallerApi", detail, start, as_json),
    };
    let verify_start = Instant::now();
    let checked_graph = match certify_loaded_graph(&loaded, "verify-graph", start, as_json) {
        Ok(cg) => cg,
        Err(code) => return code,
    };
    let verify_ms = elapsed_ms(verify_start);
    let cert = checked_graph.certificate();
    let facts = vec![format!(
        "verify-graph · calls={} · slots={} · outputs={:?} · states={:?} · {}ms",
        cert.call_count, cert.slot_count, cert.verified_outputs, cert.verified_states, verify_ms
    )];
    let mut report = CliReport::empty("verify-graph", "PASS", 0, elapsed_ms(start));
    report.calls = Some(cert.call_count);
    report.slots = Some(cert.slot_count);
    report.verified_outputs = Some(cert.verified_outputs.clone());
    report.verified_states = Some(cert.verified_states.clone());
    emit_report(&report, &facts, as_json)
}

fn run_package_graph(args: PackageGraphArgs) -> ExitCode {
    let start = Instant::now();
    let as_json = args.json;
    let loaded = match load_graph_inputs(&args.manifest) {
        Ok(loaded) => loaded,
        Err(detail) => return fail_report("package-graph", "CallerApi", detail, start, as_json),
    };
    let verify_start = Instant::now();
    let checked_graph = match certify_loaded_graph(&loaded, "package-graph", start, as_json) {
        Ok(cg) => cg,
        Err(code) => return code,
    };
    let verify_ms = elapsed_ms(verify_start);

    let mut pkg_specs = Vec::with_capacity(loaded.manifest.calls.len());
    for (idx, call) in loaded.manifest.calls.iter().enumerate() {
        let op = call.op.clone().unwrap_or_else(|| format!("call_{idx}"));
        let module_name = call
            .module_name
            .clone()
            .unwrap_or_else(|| format!("cand_{op}"));
        let repro_cmd = format!(
            "verikernel package-graph --manifest {} --out-dir {}",
            args.manifest.display(),
            args.out_dir.display(),
        );
        let mut spec = PackageSpec::new(op.clone(), module_name, &args.out_dir, repro_cmd);
        spec.candidate_out = Some(args.out_dir.join(format!("candidate_{idx}_{op}.json")));
        spec.ptxas_bin = args.ptxas.clone();
        spec.dim_param_overrides = call.dim_params.clone();
        pkg_specs.push(spec);
    }

    let pkg_start = Instant::now();
    match package_checked_graph(&checked_graph, &pkg_specs) {
        Ok(packaged) => {
            let pkg_ms = elapsed_ms(pkg_start);
            let mut facts = vec![format!(
                "verify-graph · calls={} · slots={} · outputs={:?} · states={:?} · {}ms",
                packaged.call_count,
                packaged.slot_count,
                packaged.verified_outputs,
                packaged.verified_states,
                verify_ms
            )];
            let mut artifact_reports = Vec::with_capacity(packaged.artifacts.len());
            for (idx, art) in packaged.artifacts.iter().enumerate() {
                let reg_field = art
                    .ptxas
                    .registers
                    .map_or_else(|| "unknown".to_owned(), |r| r.to_string());
                facts.push(format!(
                    "package-call · call={} · op={} · target={} · sha256={} · cubin={} · candidate={} · regs={} · spills=0 · {}ms",
                    idx,
                    art.candidate.op,
                    art.target_sm,
                    art.sha256,
                    art.cubin_path.display(),
                    art.candidate_path.display(),
                    reg_field,
                    pkg_ms
                ));
                artifact_reports.push(GraphArtifactReport {
                    call: idx,
                    op: art.candidate.op.clone(),
                    target_sm: art.target_sm.clone(),
                    entry: art.entry.clone(),
                    sha256: art.sha256.clone(),
                    cubin_path: art.cubin_path.display().to_string(),
                    candidate_path: art.candidate_path.display().to_string(),
                    cubin_bytes: art.cubin_bytes,
                    registers: art.ptxas.registers,
                });
            }
            let mut report = CliReport::empty("package-graph", "PASS", 0, elapsed_ms(start));
            report.calls = Some(packaged.call_count);
            report.slots = Some(packaged.slot_count);
            report.verified_outputs = Some(packaged.verified_outputs);
            report.verified_states = Some(packaged.verified_states);
            report.artifacts = Some(artifact_reports);
            emit_report(&report, &facts, as_json)
        }
        Err(err) => fail_report(
            "package-graph",
            err.category(),
            err.to_string(),
            start,
            as_json,
        ),
    }
}

fn run_step(
    cmd: &'static str,
    json: bool,
    operation: impl FnOnce() -> Result<
        verikernel_cli::step_graph::StepReport,
        verikernel_cli::step_graph::Error,
    >,
) -> ExitCode {
    let start = Instant::now();
    let step = match operation() {
        Ok(step) => step,
        Err(e) if e.inconclusive() => {
            return inconclusive_report(cmd, e.to_string(), None, None, start, json);
        }
        Err(e) => return fail_report(cmd, e.category(), e.to_string(), start, json),
    };
    let mut report = CliReport::empty(cmd, "PASS", 0, elapsed_ms(start));
    let fact = format!(
        "{cmd} · calls={} slots={} buckets={} · {}ms",
        step.calls, step.slots, step.buckets, report.duration_ms
    );
    report.target_sm = Some(step.target_sm.clone());
    report.step = Some(step);
    emit_report(&report, &[fact], json)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::Verify {
            spec,
            program,
            launch,
            hints,
            json,
        } => run_verify(&spec, &program, &launch, hints.as_deref(), json),
        Command::Package(args) => run_package(args),
        Command::VerifyGraph { manifest, json } => run_verify_graph(&manifest, json),
        Command::PackageGraph(args) => run_package_graph(args),
        Command::VerifyStep {
            manifest,
            bundle,
            ptxas,
            json,
        } => run_step("verify-step", json, || {
            if let Some(dir) = bundle {
                verikernel_cli::step_graph::verify_bundle(
                    &manifest,
                    &dir,
                    ptxas.as_deref().unwrap_or("ptxas"),
                )
            } else {
                verikernel_cli::step_graph::verify_step(&manifest)
            }
        }),
        Command::PackageStep(args) => run_step("package-step", args.json, || {
            verikernel_cli::step_graph::package_step(&args.manifest, &args.out_dir, &args.ptxas)
        }),
    }
}
