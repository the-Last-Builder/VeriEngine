//! Certified `.cubin` assembler and `OpCandidate` packager.
//!
//! Only a proof-carrying [`CheckedKernel`] produced by `verikernel_check::verify`
//! can enter [`package_checked_kernel`]. Raw PTX text cannot bypass verification.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use verikernel_check::{CheckedGraph, CheckedKernel};
use verikernel_format::{WireError, read_launch, read_program, read_spec};
use verimath_check::verigraph::GraphCertificate;

use crate::candidate::{CandidateError, OpCandidateJson, build_candidate, target_arch_str};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

const ZERO_SPILL_LINE: &str = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads";

/// Packaging parameters supplied by the caller or CLI invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSpec {
    /// Target operator name inside the consuming `StepGraph`.
    pub op: String,
    /// Content-addressed module symbol name inside `candidate.json`.
    pub module_name: String,
    /// Directory receiving `<sha256>` `.cubin` artifact and default `candidate.json`.
    pub out_dir: PathBuf,
    /// Optional explicit output path for `candidate.json` (defaults to `<out_dir>/candidate.json`).
    pub candidate_out: Option<PathBuf>,
    /// Deterministic reproduction command embedded in `provenance.repro_cmd`.
    pub repro_cmd: String,
    /// Path or executable name of `ptxas` (defaults to `"ptxas"`).
    pub ptxas_bin: String,
    /// Optional overrides mapping symbolic `dim_id` to op parameter index.
    pub dim_param_overrides: BTreeMap<u32, u32>,
}

impl PackageSpec {
    /// Create a default packaging specification for `op` into `out_dir`.
    #[must_use]
    pub fn new(
        op: impl Into<String>,
        module_name: impl Into<String>,
        out_dir: impl Into<PathBuf>,
        repro_cmd: impl Into<String>,
    ) -> Self {
        Self {
            op: op.into(),
            module_name: module_name.into(),
            out_dir: out_dir.into(),
            candidate_out: None,
            repro_cmd: repro_cmd.into(),
            ptxas_bin: "ptxas".to_owned(),
            dim_param_overrides: BTreeMap::new(),
        }
    }
}

/// Verified `ptxas` diagnostics parsed from verbose assembly output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxasReport {
    /// Parsed register count from `Used <N> registers` when emitted by `ptxas`.
    pub registers: Option<u32>,
    /// Raw stderr emitted by `ptxas -v`.
    pub stderr: String,
}

/// Packaged content-addressed `.cubin` and `OpCandidate` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackagedArtifact {
    /// Target SM architecture (for example `"sm_90a"` or `"sm_120a"`).
    pub target_sm: String,
    /// Entry kernel symbol name.
    pub entry: String,
    /// Lowercase 64-hex SHA-256 content digest of the `.cubin` bytes.
    pub sha256: String,
    /// Written content-addressed `.cubin` file path (`<out_dir>/<sha256>`).
    pub cubin_path: PathBuf,
    /// Written `candidate.json` file path.
    pub candidate_path: PathBuf,
    /// Assembled `.cubin` payload length in bytes.
    pub cubin_bytes: usize,
    /// Parsed `ptxas` report confirming zero stack frame and zero register spills.
    pub ptxas: PtxasReport,
    /// Schema-exact `veriengine::opt::OpCandidate` JSON payload.
    pub candidate: OpCandidateJson,
    /// Verified graph call count when a [`GraphCertificate`] was attached.
    pub graph_calls: Option<usize>,
}

/// Structured packaging error with explicit blame classification.
#[derive(Debug)]
pub enum PackageError {
    /// Caller supplied an invalid or empty packaging field.
    CallerApi {
        subject: &'static str,
        detail: String,
    },
    /// Verified frame decoding failed unexpectedly.
    FrameDecode {
        frame: &'static str,
        error: WireError,
    },
    /// Candidate metadata lowering failed.
    Candidate(CandidateError),
    /// Attached `GraphCertificate` certified zero outputs and zero states.
    EmptyGraphCertificate,
    /// Verified PTX bytes did not declare the expected `.target <sm>` directive.
    TargetDirectiveMismatch { expected: String },
    /// Spawning or communicating with `ptxas` failed.
    PtxasIo { binary: String, detail: String },
    /// `ptxas` returned a non-zero exit status.
    PtxasFailed {
        target_sm: String,
        status: Option<i32>,
        stderr: String,
    },
    /// `ptxas` reported register spills, local stack frame usage, or omitted frame diagnostics.
    SpillOrStackDetected { target_sm: String, detail: String },
    /// Assembled `.cubin` output was empty or lacked ELF header magic.
    InvalidCubinArtifact { detail: String },
    /// Filesystem or JSON serialization failure while persisting outputs.
    OutputIo { path: PathBuf, detail: String },
}

impl PackageError {
    /// Blame category aligned with repository engineering conventions.
    #[must_use]
    pub const fn category(&self) -> &'static str {
        match self {
            Self::CallerApi { .. } | Self::EmptyGraphCertificate => "CallerApi",
            Self::FrameDecode { .. } | Self::Candidate(_) => "Verify",
            Self::TargetDirectiveMismatch { .. }
            | Self::PtxasIo { .. }
            | Self::PtxasFailed { .. }
            | Self::SpillOrStackDetected { .. }
            | Self::InvalidCubinArtifact { .. }
            | Self::OutputIo { .. } => "KernelArtifact",
        }
    }
}

impl fmt::Display for PackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CallerApi { subject, detail } => write!(f, "{subject}: {detail}"),
            Self::FrameDecode { frame, error } => {
                write!(f, "failed to decode {frame} frame: {error:?}")
            }
            Self::Candidate(err) => write!(f, "candidate metadata error: {err}"),
            Self::EmptyGraphCertificate => {
                f.write_str("graph certificate certifies neither outputs nor states")
            }
            Self::TargetDirectiveMismatch { expected } => write!(
                f,
                "verified PTX does not contain expected `.target {expected}` directive"
            ),
            Self::PtxasIo { binary, detail } => {
                write!(f, "failed to execute `{binary}`: {detail}")
            }
            Self::PtxasFailed {
                target_sm,
                status,
                stderr,
            } => write!(
                f,
                "ptxas -arch={target_sm} failed (exit={status:?}): {}",
                stderr.trim()
            ),
            Self::SpillOrStackDetected { target_sm, detail } => {
                write!(f, "ptxas -arch={target_sm} spill/stack violation: {detail}")
            }
            Self::InvalidCubinArtifact { detail } => {
                write!(f, "invalid assembled cubin artifact: {detail}")
            }
            Self::OutputIo { path, detail } => {
                write!(f, "output I/O error at `{}`: {detail}", path.display())
            }
        }
    }
}

impl std::error::Error for PackageError {}

/// Compute lowercase 64-hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn strip_ptxas_info_prefix(line: &str) -> &str {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("ptxas info")
        && let Some(after_colon) = rest.trim_start().strip_prefix(':')
    {
        return after_colon.trim();
    }
    trimmed
}

/// Parse `ptxas -v` stderr and enforce strictly zero stack frame and zero register spills.
pub fn parse_ptxas_report(target_sm: &str, stderr: &str) -> Result<PtxasReport, PackageError> {
    let frame_lines: Vec<&str> = stderr
        .lines()
        .map(strip_ptxas_info_prefix)
        .filter(|line| line.contains("bytes stack frame"))
        .collect();
    if frame_lines.is_empty() {
        return Err(PackageError::SpillOrStackDetected {
            target_sm: target_sm.to_owned(),
            detail: "missing `bytes stack frame` diagnostic in ptxas -v output".to_owned(),
        });
    }
    for line in &frame_lines {
        if *line != ZERO_SPILL_LINE {
            return Err(PackageError::SpillOrStackDetected {
                target_sm: target_sm.to_owned(),
                detail: (*line).to_owned(),
            });
        }
    }
    let registers = stderr.lines().find_map(|line| {
        let content = strip_ptxas_info_prefix(line);
        let rest = content.strip_prefix("Used ")?;
        let count_str = rest.split_whitespace().next()?;
        count_str.parse::<u32>().ok()
    });
    Ok(PtxasReport {
        registers,
        stderr: stderr.to_owned(),
    })
}

fn assemble_cubin_internal(
    ptx_bytes: &[u8],
    target_sm: &str,
    ptxas_bin: &str,
    out_dir: &Path,
) -> Result<(Vec<u8>, PtxasReport), PackageError> {
    let ptx_text =
        std::str::from_utf8(ptx_bytes).map_err(|_| PackageError::TargetDirectiveMismatch {
            expected: target_sm.to_owned(),
        })?;
    let has_target = ptx_text
        .lines()
        .any(|line| line.split_whitespace().eq([".target", target_sm]));
    if !has_target {
        return Err(PackageError::TargetDirectiveMismatch {
            expected: target_sm.to_owned(),
        });
    }

    fs::create_dir_all(out_dir).map_err(|err| PackageError::OutputIo {
        path: out_dir.to_path_buf(),
        detail: err.to_string(),
    })?;

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_cubin = out_dir.join(format!(
        ".verikernel-tmp-{}-{seq}.cubin",
        std::process::id()
    ));

    let mut child = Command::new(ptxas_bin)
        .arg(format!("-arch={target_sm}"))
        .args([
            "--warn-on-spills",
            "--warn-on-local-memory-usage",
            "--warning-as-error",
            "-v",
            "-o",
        ])
        .arg(&tmp_cubin)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| PackageError::PtxasIo {
            binary: ptxas_bin.to_owned(),
            detail: err.to_string(),
        })?;

    let write_res = if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(ptx_bytes)
    } else {
        let _ = fs::remove_file(&tmp_cubin);
        return Err(PackageError::PtxasIo {
            binary: ptxas_bin.to_owned(),
            detail: "failed to capture ptxas stdin pipe".to_owned(),
        });
    };

    let output = child.wait_with_output().map_err(|err| {
        let _ = fs::remove_file(&tmp_cubin);
        PackageError::PtxasIo {
            binary: ptxas_bin.to_owned(),
            detail: err.to_string(),
        }
    })?;

    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        let _ = fs::remove_file(&tmp_cubin);
        return Err(PackageError::PtxasFailed {
            target_sm: target_sm.to_owned(),
            status: output.status.code(),
            stderr,
        });
    }
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_cubin);
        return Err(PackageError::PtxasIo {
            binary: ptxas_bin.to_owned(),
            detail: format!("failed writing PTX stdin: {err}"),
        });
    }

    let report = match parse_ptxas_report(target_sm, &stderr) {
        Ok(report) => report,
        Err(err) => {
            let _ = fs::remove_file(&tmp_cubin);
            return Err(err);
        }
    };

    let cubin = fs::read(&tmp_cubin).map_err(|err| {
        let _ = fs::remove_file(&tmp_cubin);
        PackageError::OutputIo {
            path: tmp_cubin.clone(),
            detail: err.to_string(),
        }
    })?;
    let _ = fs::remove_file(&tmp_cubin);

    if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
        return Err(PackageError::InvalidCubinArtifact {
            detail: format!("expected ELF cubin header, got {} bytes", cubin.len()),
        });
    }
    Ok((cubin, report))
}

/// Assemble a formally certified [`CheckedKernel`] with `ptxas`, enforce zero
/// register spills and zero stack frame usage, persist content-addressed
/// `<out_dir>/<sha256>`, and emit a schema-exact `veriengine::opt::OpCandidate` JSON.
pub fn package_checked_kernel(
    checked: &CheckedKernel<'_>,
    spec: &PackageSpec,
    graph_cert: Option<&GraphCertificate>,
) -> Result<PackagedArtifact, PackageError> {
    if spec.op.trim().is_empty() {
        return Err(PackageError::CallerApi {
            subject: "PackageSpec.op",
            detail: "operator name must not be empty".to_owned(),
        });
    }
    if spec.module_name.trim().is_empty() {
        return Err(PackageError::CallerApi {
            subject: "PackageSpec.module_name",
            detail: "module name must not be empty".to_owned(),
        });
    }
    if spec.repro_cmd.trim().is_empty() {
        return Err(PackageError::CallerApi {
            subject: "PackageSpec.repro_cmd",
            detail: "reproduction command must not be empty".to_owned(),
        });
    }
    if let Some(cert) = graph_cert
        && cert.verified_outputs.is_empty()
        && cert.verified_states.is_empty()
    {
        return Err(PackageError::EmptyGraphCertificate);
    }

    let (s_bytes, p_bytes, l_bytes) = checked.frames();
    let op_spec = read_spec(s_bytes).map_err(|error| PackageError::FrameDecode {
        frame: "spec",
        error,
    })?;
    let _program = read_program(p_bytes).map_err(|error| PackageError::FrameDecode {
        frame: "program",
        error,
    })?;
    let launch = read_launch(l_bytes).map_err(|error| PackageError::FrameDecode {
        frame: "launch",
        error,
    })?;

    let target_sm = target_arch_str(launch.target_arch).to_owned();
    let (cubin, ptxas) =
        assemble_cubin_internal(checked.emit(), &target_sm, &spec.ptxas_bin, &spec.out_dir)?;

    let sha256 = sha256_hex(&cubin);
    let cubin_path = spec.out_dir.join(&sha256);
    fs::write(&cubin_path, &cubin).map_err(|err| PackageError::OutputIo {
        path: cubin_path.clone(),
        detail: err.to_string(),
    })?;

    let candidate = build_candidate(
        &op_spec,
        &launch,
        &spec.op,
        &spec.module_name,
        &sha256,
        &spec.repro_cmd,
        &spec.dim_param_overrides,
    )
    .map_err(PackageError::Candidate)?;

    let candidate_path = spec
        .candidate_out
        .clone()
        .unwrap_or_else(|| spec.out_dir.join("candidate.json"));
    if let Some(parent) = candidate_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| PackageError::OutputIo {
            path: parent.to_path_buf(),
            detail: err.to_string(),
        })?;
    }
    let mut json =
        serde_json::to_string_pretty(&candidate).map_err(|err| PackageError::OutputIo {
            path: candidate_path.clone(),
            detail: err.to_string(),
        })?;
    json.push('\n');
    fs::write(&candidate_path, json).map_err(|err| PackageError::OutputIo {
        path: candidate_path.clone(),
        detail: err.to_string(),
    })?;

    let entry = std::str::from_utf8(&launch.entry_name)
        .map_err(|_| PackageError::Candidate(CandidateError::InvalidEntryName))?
        .to_owned();

    Ok(PackagedArtifact {
        target_sm,
        entry,
        sha256,
        cubin_path,
        candidate_path,
        cubin_bytes: cubin.len(),
        ptxas,
        candidate,
        graph_calls: graph_cert.map(|c| c.call_count),
    })
}

/// Complete set of packaged `.cubin` + `OpCandidate` artifacts produced from an
/// unforgeable [`CheckedGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackagedGraph {
    /// Packaged artifacts in exact `CheckedGraph::kernels()` call order.
    pub artifacts: Vec<PackagedArtifact>,
    /// Verified graph call count from `CheckedGraph::certificate()`.
    pub call_count: usize,
    /// Verified graph slot count from `CheckedGraph::certificate()`.
    pub slot_count: usize,
    /// Verified external output buffer IDs.
    pub verified_outputs: Vec<u32>,
    /// Verified persistent `InOut` state buffer IDs.
    pub verified_states: Vec<u32>,
}

/// Assemble every certified call kernel in an unforgeable [`CheckedGraph`] via
/// `ptxas` (strictly zero spills), persisting content-addressed `<out_dir>/<sha256>`
/// `.cubin` blobs and schema-exact `OpCandidate` JSON files.
pub fn package_checked_graph(
    checked_graph: &CheckedGraph<'_>,
    specs: &[PackageSpec],
) -> Result<PackagedGraph, PackageError> {
    let cert = checked_graph.certificate();
    if cert.verified_outputs.is_empty() && cert.verified_states.is_empty() {
        return Err(PackageError::EmptyGraphCertificate);
    }
    if specs.len() != checked_graph.len() {
        return Err(PackageError::CallerApi {
            subject: "PackageSpec",
            detail: format!(
                "expected {} packaging specs for CheckedGraph, got {}",
                checked_graph.len(),
                specs.len()
            ),
        });
    }
    let mut artifacts = Vec::with_capacity(checked_graph.len());
    for (kernel, spec) in checked_graph.kernels().iter().zip(specs.iter()) {
        artifacts.push(package_checked_kernel(kernel, spec, Some(cert))?);
    }
    Ok(PackagedGraph {
        artifacts,
        call_count: cert.call_count,
        slot_count: cert.slot_count,
        verified_outputs: cert.verified_outputs.clone(),
        verified_states: cert.verified_states.clone(),
    })
}
