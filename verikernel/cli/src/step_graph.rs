//! Check a complete step before assembling any kernel. The manifest names
//! canonical S/P/L frames relative to itself. Slot, axis, and page indices
//! are explicit so no table is reordered during lowering.
//!
//! The bridge emits the public StepGraph and OpCandidate JSON wire types.
//! Each operator owns its guard table. AllReduce consumes the selected
//! partial sum on lane zero, independently of the runtime bucket.

mod bundle;
mod layout;
mod manifest;

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use verikernel_check::step_cert::{self, Issue, StepError};

use crate::StorageJson;
use bundle::assemble_step;
use layout::Layout;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    program: String,
    target_sm: String,
    domains: Vec<Domain>,
    slots: Vec<Declaration>,
    stages: Vec<Layer>,
    writes: Vec<Write>,
    #[serde(default)]
    graph_capture: bool,
    repro_cmd: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Domain {
    name: String,
    max: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Declaration {
    name: String,
    role: Kind,
    dtype: StorageJson,
    shape: Vec<Dimension>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Kind {
    Input,
    Output,
    Scratch,
    Concat { left: usize, right: usize },
    Paged { capacity: u32 },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Dimension {
    Fixed(u64),
    Rows { dim: usize, width: u64 },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    name: String,
    axis: usize,
    #[serde(default)]
    grid_from_axis: bool,
    bindings: Vec<Argument>,
    buckets: Vec<Guard>,
    reduction: Option<Split>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Write {
    slot: usize,
    index: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Argument {
    slot: usize,
    access: Direction,
    page: Option<u32>,
}

#[derive(Serialize, Deserialize)]
enum Direction {
    In,
    Out,
    InOut,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Guard {
    min: u64,
    max: u64,
    spec: PathBuf,
    program: PathBuf,
    launch: PathBuf,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Split {
    world_size: u32,
    ends: Vec<u64>,
    width: u64,
    local_error: u64,
    add_error: u64,
    total_error: u64,
    exponent: i64,
}

/// A failure retains the checker category and stage for negative witnesses.
#[derive(Debug)]
pub enum Error {
    Input(String),
    Check(StepError),
    Artifact(String),
}

impl Error {
    /// Terminal classification shared by both CLI commands.
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            Self::Input(_) => "CallerApi",
            Self::Check(_) => "Verify",
            Self::Artifact(_) => "KernelArtifact",
        }
    }

    #[must_use]
    pub fn inconclusive(&self) -> bool {
        matches!(
            self,
            Self::Check(StepError {
                issue: Issue::Inconclusive { .. },
                ..
            })
        )
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(message) | Self::Artifact(message) => f.write_str(message),
            Self::Check(e) => write!(f, "stage {}: {:?}", e.stage, e.issue),
        }
    }
}

impl std::error::Error for Error {}

/// Summary of the submitted step and any checked or published artifacts.
#[derive(Debug, Serialize)]
pub struct StepReport {
    pub target_sm: String,
    pub calls: usize,
    pub slots: usize,
    pub buckets: usize,
    pub graph: Option<PathBuf>,
    pub candidates: Vec<PathBuf>,
}

fn read(path: &Path) -> Result<Vec<u8>, Error> {
    fs::read(path).map_err(|e| Error::Input(format!("read {}: {e}", path.display())))
}

struct Output<'a> {
    dir: &'a Path,
    ptxas: &'a str,
    compare: bool,
}

fn run(path: &Path, output: Option<Output<'_>>) -> Result<StepReport, Error> {
    let manifest: Manifest = serde_json::from_slice(&read(path)?)
        .map_err(|e| Error::Input(format!("{}: {e}", path.display())))?;
    manifest.check_names()?;
    let frames = manifest.load(path.parent().unwrap_or_else(|| Path::new(".")))?;
    let step = manifest.step(&frames)?;
    let checked = step_cert::verify_step(&step).map_err(Error::Check)?;
    let layout = Layout::new(&manifest, &checked)?;
    let mut report = StepReport {
        target_sm: manifest.target_sm.clone(),
        calls: step.stages.len(),
        slots: step.slots.len(),
        buckets: checked.kernels().iter().map(Vec::len).sum(),
        graph: None,
        candidates: vec![],
    };
    if let Some(destination) = output {
        let out = destination.dir;
        let repro = manifest.repro_cmd.clone().unwrap_or_else(|| {
            "verikernel package-step --manifest proof/step.json --out-dir rebuilt".to_owned()
        });
        assemble_step(&manifest, &checked, &layout, &destination, repro)?;
        report.graph = Some(out.join("step_graph.json"));
        report.candidates = manifest
            .stages
            .iter()
            .map(|s| out.join("candidates").join(format!("{}.json", s.name)))
            .collect();
    }
    Ok(report)
}

/// Read the step specification and recheck every canonical submission.
pub fn verify_step(manifest: &Path) -> Result<StepReport, Error> {
    run(manifest, None)
}

/// Verify, assemble and atomically publish a step into a new or empty directory.
/// A rejected or inconclusive submission never reaches the assembler.
pub fn package_step(manifest: &Path, out: &Path, ptxas: &str) -> Result<StepReport, Error> {
    run(
        manifest,
        Some(Output {
            dir: out,
            ptxas,
            compare: false,
        }),
    )
}

/// Recheck the supplied manifest, reassemble its canonical PTX and compare
/// every referenced artifact byte-for-byte without modifying the bundle.
pub fn verify_bundle(manifest: &Path, dir: &Path, ptxas: &str) -> Result<StepReport, Error> {
    run(
        manifest,
        Some(Output {
            dir,
            ptxas,
            compare: true,
        }),
    )
}
