//! Optional, concrete PTX replay. The result can expose a failed sample
//! check but can never close a proof about all legal inputs.

use super::{Case, Report, diagnostic, fmt_duration};
use makos_step::sha256_hex;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;
use verikernel::graph::{Sample, SampleOutput};
use verikernel::spec::{FusionStage, LaunchBinding, OpSpec};
use verikernel::verify::{Domain, FailureDiagnostic, Verdict};

pub(super) struct Selected<'a> {
    pub region: usize,
    digest: String,
    sample: Sample<'a>,
}

pub(super) fn load<'a>(
    path: &Path,
    model: &'a OpSpec,
    regions: &[Case],
) -> Result<Selected<'a>, FailureDiagnostic> {
    let invalid = |message: String| {
        diagnostic(
            "InvalidGraphSample",
            format!("{}: {message}", path.display()),
        )
    };
    let json = std::fs::read_to_string(path).map_err(|e| invalid(e.to_string()))?;
    let sample = Sample::from_json_str(model, &json).map_err(|e| invalid(e.message))?;
    let region = regions
        .iter()
        .position(|r| {
            r.bounds.iter().all(|(name, &(lo, hi))| {
                sample
                    .dims()
                    .get(name)
                    .is_some_and(|&n| (lo..=hi).contains(&(n as u64)))
            })
        })
        .ok_or_else(|| invalid(format!("no region covers {:?}", sample.dims())))?;
    Ok(Selected {
        region,
        digest: sha256_hex(json.as_bytes()),
        sample,
    })
}

#[derive(Serialize)]
pub(super) struct ResultSummary {
    source: &'static str,
    input_sha256: String,
    region: usize,
    dimensions: BTreeMap<String, usize>,
    outputs: BTreeMap<String, SampleOutput>,
    budget_verdict: Option<Verdict>,
}

impl Selected<'_> {
    pub fn replay(
        self,
        stages: &[FusionStage],
        kernels: &[(&str, &LaunchBinding)],
        report: &mut Report,
    ) {
        let dimensions = self.sample.dims().clone();
        let outputs = match self.sample.replay(stages, kernels) {
            Ok(outputs) => outputs,
            Err(e) => {
                report.unknown("SampleReplayUnavailable", e.message);
                return;
            }
        };
        let mut budget_verdict = None;
        for (name, out) in &outputs {
            if let Some(allowed) = out.allowed_error {
                budget_verdict.get_or_insert(Verdict::Pass);
                if out.absolute_error > allowed {
                    budget_verdict = Some(Verdict::Fail);
                    let mut issue = diagnostic(
                        "SampleToleranceExceeded",
                        format!(
                            "PTX simulation of `{name}`[{}] gave {} against f64 reference {}, absolute error {} exceeds {allowed}",
                            out.flat_index, out.stored, out.reference, out.absolute_error
                        ),
                    );
                    issue.domain = Domain::Numerics;
                    report.add(Verdict::Fail, issue);
                }
            }
        }
        report.sample = Some(ResultSummary {
            source: "ptx_simulator_vs_f64",
            input_sha256: self.digest,
            region: self.region,
            dimensions,
            outputs,
            budget_verdict,
        });
    }
}

impl ResultSummary {
    pub fn write_facts(&self, out: &mut String) {
        let duration = fmt_duration(Duration::ZERO);
        for (name, value) in &self.outputs {
            let _ = writeln!(
                out,
                "sample · source={} region={} name={name:?} flat_index={} reference={} stored={} absolute_error={} allowed_error={} · {duration}",
                self.source,
                self.region,
                value.flat_index,
                value.reference,
                value.stored,
                value.absolute_error,
                value
                    .allowed_error
                    .map_or_else(|| "none".into(), |v| v.to_string())
            );
        }
    }
}
