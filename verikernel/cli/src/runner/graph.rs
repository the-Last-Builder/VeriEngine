//! Offline translation validation of a final executable Step program.

use super::{
    CliOutcome, canonical_op_spec_sha256, duration_ms, fmt_duration, read_spec, serialize_json,
    write_failure_facts,
};
use crate::makos_adapter::graph::{Case, CheckedKernel, cases, check_interface, stages};
use makos_step::{ModuleId, ProgramKind, StepGraph, graph_ir};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use verikernel::graph::{CompositionError, check_model_math};
use verikernel::spec::{
    BufferAccess, DimBound, FusionStage, NumericsPolicy, OpSpec, ParamSpec, TensorNode,
};
use verikernel::verify::{Domain, FailureDiagnostic, GraphNumerics, Verdict, check_graph_numerics};

mod evidence;
mod induction;
mod sample;

fn diagnostic(code: &str, message: impl ToString) -> FailureDiagnostic {
    FailureDiagnostic {
        domain: Domain::Contract,
        code: code.into(),
        message: message.to_string(),
        line: 0,
        witness: BTreeMap::new(),
    }
}

/// Include effective input assumptions, including implicit state-slot
/// uniqueness. The digest always refers to the original author's contract.
#[derive(Serialize)]
struct Contract {
    op_name: String,
    dimensions: BTreeMap<String, DimBound>,
    parameters: Vec<ParamSpec>,
    numerics: NumericsPolicy,
    finite_policy: &'static str,
    state_updates: Vec<TensorNode>,
    steps: u32,
}

impl From<&OpSpec> for Contract {
    fn from(model: &OpSpec) -> Self {
        let mut parameters = model.params.clone();
        let mut states = BTreeSet::new();
        for p in &mut parameters {
            if let ParamSpec::Buffer {
                name,
                access,
                elem_invariant,
                ..
            } = p
            {
                *elem_invariant = model.effective_elem_invariant(name);
                if *access == BufferAccess::InOut {
                    states.insert(name.as_str());
                }
            }
        }
        let state_updates = model
            .math
            .iter()
            .filter(|n| {
                matches!(n, TensorNode::CausalConv1d { .. })
                    || n.output_names().iter().any(|name| states.contains(name))
            })
            .cloned()
            .collect();
        Self {
            op_name: model.op_name.clone(),
            dimensions: model.dims.clone(),
            parameters,
            numerics: model.numerics.clone(),
            // The standalone verifier separates intrinsic nonfinite values
            // from overflow of wide inputs without an explicit range.
            finite_policy: if !model.numerics.require_finite {
                "not_required"
            } else if model.has_explicit_numerics_bounds() {
                "strict"
            } else {
                "conditional_on_no_overflow"
            },
            state_updates,
            steps: 1,
        }
    }
}

#[derive(Serialize)]
struct Report {
    command: &'static str,
    scope: &'static str,
    solver: &'static str,
    verdict: Verdict,
    program: Option<String>,
    model_sha256: Option<String>,
    contract: Option<Contract>,
    graph_sha256: Option<String>,
    modules: Vec<evidence::Summary>,
    cases: Vec<Case>,
    #[serde(skip_serializing_if = "Option::is_none")]
    state_induction: Option<induction::Summary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample: Option<sample::ResultSummary>,
    budget_outputs: Vec<String>,
    obligations_checked: usize,
    failures: Vec<FailureDiagnostic>,
    duration_ms: u64,
}

impl Report {
    fn add(&mut self, verdict: Verdict, failure: FailureDiagnostic) {
        if self.verdict != Verdict::Fail {
            self.verdict = verdict;
        }
        self.failures.push(failure);
    }
    fn unknown(&mut self, code: &str, reason: impl ToString) {
        self.add(Verdict::Inconclusive, diagnostic(code, reason));
    }
    fn kernel_issues(
        &mut self,
        verdict: Verdict,
        diagnostics: Vec<FailureDiagnostic>,
        context: &str,
    ) -> Verdict {
        if diagnostics.is_empty() {
            self.unknown(
                "KernelVerificationUnproved",
                format!("{context} was not verified"),
            );
            return Verdict::Inconclusive;
        }
        // Kernel verification rejects an insufficient error bound. It does
        // not provide a numerical counterexample to the model contract.
        let conservative = diagnostics.iter().all(|d| {
            d.domain == Domain::Numerics
                && matches!(
                    d.code.as_str(),
                    "ErrorToleranceExceeded"
                        | "NonFiniteOutputStore"
                        | "NumericsAnalysisUnconverged"
                )
        });
        let status = if conservative {
            Verdict::Inconclusive
        } else {
            verdict
        };
        for mut d in diagnostics {
            d.message = if conservative {
                format!("{context}, insufficient numerical bound: {}", d.message)
            } else {
                format!("{context}: {}", d.message)
            };
            self.add(status, d);
        }
        status
    }

    fn composition(&mut self, err: CompositionError, code: &str, context: &str) {
        let verdict = err.verdict();
        for problem in err.issues() {
            let mut d = diagnostic(code, format!("{context}: {problem}"));
            if code == "ModelFunction" {
                d.domain = Domain::Functional;
            }
            self.add(verdict, d);
        }
    }
}

fn read<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T, FailureDiagnostic> {
    let data =
        fs::read(p).map_err(|e| diagnostic("IoReadGraph", format!("{}: {e}", p.display())))?;
    serde_json::from_slice(&data)
        .map_err(|e| diagnostic("InvalidGraphInput", format!("{}: {e}", p.display())))
}

fn verify(args: &GraphVerifyArgs, report: &mut Report) -> Result<(), FailureDiagnostic> {
    let (_, model) = read_spec(&args.spec)?;
    report.model_sha256 =
        Some(canonical_op_spec_sha256(&model).map_err(|e| diagnostic("InvalidModel", e))?);
    report.contract = Some(Contract::from(&model));
    report.budget_outputs = model
        .params
        .iter()
        .filter(|p| model.effective_tolerance(p.name()).is_some())
        .map(|p| p.name().to_owned())
        .collect();
    let verified = makos_step::verify(read::<StepGraph>(&args.graph)?)
        .map_err(|e| diagnostic("InvalidStepGraph", e))?;
    report.graph_sha256 = Some(verified.digest_hex());
    let ir = graph_ir(verified.graph());
    let programs: Vec<_> = ir
        .programs
        .iter()
        .filter(|p| {
            matches!(p.kind, ProgramKind::Step { .. })
                && args.program.as_deref().is_none_or(|n| n == p.name)
        })
        .collect();
    let [prog] = programs.as_slice() else {
        return Err(diagnostic(
            "ModelProgram",
            format!(
                "expected one matching Step program, got {}. Select a program with --program",
                programs.len()
            ),
        ));
    };
    report.program = Some(prog.name.clone());
    if let Err(e) = check_interface(ir, prog, &model) {
        report.composition(e, "ModelInterface", &prog.name);
        return Ok(());
    }
    let mut regions = match cases(ir, prog, &model) {
        Ok(cases) => cases,
        Err(e) => {
            report.composition(e, "ModelDispatch", &prog.name);
            return Ok(());
        }
    };
    let mut selected = args
        .sample
        .as_deref()
        .map(|path| sample::load(path, &model, &regions))
        .transpose()?;
    let modules = evidence::modules(
        ir,
        prog,
        &regions,
        &args.graph,
        args.evidence.as_deref(),
        args.timeout_ms,
        report,
    )?;
    for (index, region) in regions.iter_mut().enumerate() {
        let restricted = region.restrict(&model);
        let stages = match stages(ir, prog, &restricted, region, &modules) {
            Ok(stages) => stages,
            Err(e) => {
                report.composition(e, "GraphLaunch", &format!("{:?}", region.bounds));
                continue;
            }
        };
        let sample = selected.take_if(|s| s.region == index);
        verify_case(&restricted, region, stages, &modules, sample, args, report);
    }
    report.cases = regions;
    if args.inductive {
        induction::check(report, &model);
    }
    Ok(())
}

fn verify_case(
    model: &OpSpec,
    region: &mut Case,
    stages: Vec<FusionStage>,
    modules: &BTreeMap<ModuleId, CheckedKernel>,
    sample: Option<sample::Selected<'_>>,
    args: &GraphVerifyArgs,
    report: &mut Report,
) {
    let timeout = args.timeout_ms;
    let mut kernels = Vec::new();
    for inv in &region.launches {
        let Some(k) = modules.get(&inv.module_id) else {
            report.unknown(
                "MissingKernelEvidence",
                format!("missing module `{}`", inv.module),
            );
            return;
        };
        kernels.push((k.ptx.as_str(), &k.launch));
    }
    if let Some(sample) = sample {
        sample.replay(&stages, &kernels, report);
    }
    let mut proof = check_model_math(model, stages);
    if proof
        .as_ref()
        .is_err_and(|e| e.verdict() == Verdict::Inconclusive)
        && let [inv] = region.launches.as_slice()
        && let Some(kernel) = modules.get(&inv.module_id)
        && let Some(spec) = evidence::direct_spec(model, &inv.arguments, kernel)
    {
        region.direct_ptx_check = true;
        let direct = super::verify_for_compile(&kernel.ptx, &spec, &kernel.launch, timeout);
        report.obligations_checked += direct.obligations_checked;
        if direct.verdict != Verdict::Pass {
            region.math_verdict = Some(report.kernel_issues(
                direct.verdict,
                direct.failures,
                &format!("model on {:?}, module `{}`", region.bounds, inv.module),
            ));
            return;
        }
        proof = check_model_math(
            model,
            vec![FusionStage {
                spec,
                args: inv.arguments.clone(),
            }],
        );
    }
    match proof {
        Ok(checked) => {
            region.math_verdict = Some(Verdict::Pass);
            region.cast_elision = Some(checked.cast_elision());
            region.outputs = checked.outputs().clone();
            let numerics = check_graph_numerics(&checked, &kernels, timeout);
            record_numerics(region, numerics, report);
            if args.inductive
                && region.state_ranges.keys().any(|key| {
                    model
                        .effective_tolerance(key)
                        .is_some_and(|t| t.abs_tol > 0.0)
                })
            {
                let transition =
                    verikernel::verify::check_state_transition(&checked, &kernels, timeout);
                report.obligations_checked += transition.obligations_checked;
                region.state_transition = Some(transition);
            }
        }
        Err(e) => {
            region.math_verdict = Some(e.verdict());
            if let CompositionError::Outputs(outputs) = &e {
                region.outputs = outputs.clone();
            }
            report.composition(e, "ModelFunction", &format!("{:?}", region.bounds));
        }
    }
}

fn record_numerics(region: &mut Case, numerics: GraphNumerics, report: &mut Report) {
    if !report.budget_outputs.is_empty() {
        region.budget_verdict = Some(if numerics.unproved.is_empty() {
            Verdict::Pass
        } else {
            Verdict::Inconclusive
        });
    }
    region.error_bounds = numerics.bounds;
    region.state_ranges = numerics.state_ranges;
    report.obligations_checked += numerics.obligations_checked;
    for problem in numerics.unproved {
        let mut d = diagnostic(
            if report.budget_outputs.is_empty() {
                "GraphInputRangeUnproved"
            } else {
                "GraphToleranceUnproved"
            },
            format!("{:?}: {problem}", region.bounds),
        );
        d.domain = Domain::Numerics;
        report.add(Verdict::Inconclusive, d);
    }
}

fn write_cases(out: &mut String, report: &Report) {
    let duration = fmt_duration(Duration::ZERO);
    for (index, case) in report.cases.iter().enumerate() {
        let math = case
            .math_verdict
            .map_or_else(|| "unchecked".to_owned(), |v| v.to_string());
        let budget = if report.budget_outputs.is_empty() {
            "none".to_owned()
        } else {
            case.budget_verdict
                .map_or_else(|| "unchecked".to_owned(), |v| v.to_string())
        };
        let _ = writeln!(
            out,
            "region · index={index} bounds={:?} launches={} math={math} budget={budget} · {duration}",
            case.bounds,
            case.launches.len()
        );
        for (name, output) in &case.outputs {
            let status = match case.error_bounds.get(name) {
                Some(b) => format!(
                    "certified={} max_abs_error={:.8e}",
                    b.certified, b.max_abs_error
                ),
                None if report.budget_outputs.contains(name) => "budget=unproved".to_owned(),
                None => "budget=none".to_owned(),
            };
            let _ = writeln!(
                out,
                "output · region={index} name={name:?} math={} launches={:?} expected_inputs={:?} actual_inputs={:?} {status} · {duration}",
                output.math_verdict, output.launches, output.expected_inputs, output.actual_inputs
            );
        }
        for (name, state) in &case.state_ranges {
            let _ = writeln!(
                out,
                "state · region={index} name={name:?} next_input_range_certified={} zero_error_certified={} · {duration}",
                state.next_input_range_certified, state.zero_error_certified
            );
        }
        if let Some(proof) = &case.state_transition {
            for (name, bound) in &proof.bounds {
                let _ = writeln!(
                    out,
                    "state_transition · region={index} name={name:?} certified={} max_abs_error={:.8e} · {duration}",
                    bound.certified, bound.max_abs_error
                );
            }
        }
    }
}

/// Inputs for checking a delivered Step program independently of its optimizer.
pub struct GraphVerifyArgs {
    pub spec: PathBuf,
    pub graph: PathBuf,
    pub program: Option<String>,
    pub evidence: Option<PathBuf>,
    pub sample: Option<PathBuf>,
    pub inductive: bool,
    pub timeout_ms: u64,
    pub json: bool,
}

/// Verify every reachable kernel, dispatch region and observable for one Step program.
pub fn run_graph_verify(args: &GraphVerifyArgs) -> CliOutcome {
    let start = Instant::now();
    let mut report = Report {
        command: "verify",
        scope: "graph",
        solver: "dual",
        verdict: Verdict::Pass,
        program: None,
        model_sha256: None,
        contract: None,
        graph_sha256: None,
        modules: Vec::new(),
        cases: Vec::new(),
        state_induction: None,
        sample: None,
        budget_outputs: Vec::new(),
        obligations_checked: 0,
        failures: Vec::new(),
        duration_ms: 0,
    };
    if let Err(d) = verify(args, &mut report) {
        report.add(Verdict::Fail, d);
    }
    let elapsed = start.elapsed();
    report.duration_ms = duration_ms(elapsed);
    let verdict = report.verdict;
    let stdout = if args.json {
        serialize_json(&report)
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "graph · model={} graph={} modules={} regions={} budgets={} finite_policy={} · {}",
            report.model_sha256.as_deref().unwrap_or("none"),
            report.graph_sha256.as_deref().unwrap_or("none"),
            report.modules.len(),
            report.cases.len(),
            report.budget_outputs.len(),
            report
                .contract
                .as_ref()
                .map_or("unchecked", |c| c.finite_policy),
            fmt_duration(elapsed)
        );
        write_cases(&mut out, &report);
        if let Some(summary) = &report.state_induction {
            summary.write_facts(&mut out);
        }
        if let Some(sample) = &report.sample {
            sample.write_facts(&mut out);
        }
        write_failure_facts(&mut out, &report.failures);
        let _ = writeln!(
            out,
            "{verdict} · obligations={} failures={} · {}",
            report.obligations_checked,
            report.failures.len(),
            fmt_duration(elapsed)
        );
        out
    };
    CliOutcome { verdict, stdout }
}
