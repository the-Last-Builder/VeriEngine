//! A single relation must hold across all reachable dispatch regions, so
//! successive calls may choose different kernels. Prefer exact state when a
//! one-step proof establishes it. Otherwise use the model's absolute budgets.

use super::{Report, diagnostic, fmt_duration};
use serde::Serialize;
use std::fmt::Write as _;
use std::time::Duration;
use verikernel::spec::{BufferAccess, NumericsMode, OpSpec, ParamSpec};
use verikernel::verify::{Domain, Verdict};

#[derive(Serialize)]
pub(super) struct Summary {
    one_step_verdict: Verdict,
    verdict: Verdict,
    relation: Option<&'static str>,
    states: Vec<String>,
    assumptions: [&'static str; 3],
}

impl Summary {
    pub(super) fn write_facts(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "state_induction · one_step={} verdict={} relation={} states={:?} assumptions={:?} · {}",
            self.one_step_verdict,
            self.verdict,
            self.relation.unwrap_or("unchecked"),
            self.states,
            self.assumptions,
            fmt_duration(Duration::ZERO)
        );
    }
}

pub(super) fn check(report: &mut Report, model: &OpSpec) {
    let states = model
        .params
        .iter()
        .filter_map(|p| match p {
            ParamSpec::Buffer {
                name,
                access: BufferAccess::InOut,
                ..
            } => Some(name.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let one_step_verdict = report.verdict;
    let mut issues = Vec::new();
    let mut relation = None;
    if one_step_verdict == Verdict::Pass {
        if report.cases.is_empty() {
            issues.push("missing one-step proof".to_owned());
        }
        if !states.is_empty()
            && (!model.numerics.require_finite
                || !model.has_explicit_numerics_bounds()
                || model.numerics.mode != NumericsMode::ExactAlgebraic)
        {
            issues.push(
                "state induction requires algebraic semantics with strict finite bounds".to_owned(),
            );
        }
        let exact = report.cases.iter().all(|case| {
            states.iter().all(|s| {
                case.state_ranges
                    .get(s)
                    .is_some_and(|r| r.zero_error_certified)
            })
        });
        let bounded = !exact
            && report
                .cases
                .iter()
                .any(|case| case.state_transition.is_some());
        relation = Some(if bounded { "absolute_error" } else { "exact" });
        for case in &mut report.cases {
            if !bounded {
                case.state_transition = None;
            }
            for state in &states {
                let Some(range) = case.state_ranges.get(state) else {
                    issues.push(format!(
                        "{:?} lacks a postcondition for `{state}`",
                        case.bounds
                    ));
                    continue;
                };
                if !range.next_input_range_certified {
                    issues.push(format!(
                        "{:?} state `{state}` requires {:?} on re-entry, established {:?}",
                        case.bounds, range.required, range.post_step
                    ));
                }
                if !bounded && !range.zero_error_certified {
                    issues.push(format!(
                        "{:?} state `{state}` needs zero error against the ideal next state, absolute bound {:?}",
                        case.bounds, range.max_abs_error
                    ));
                }
            }
            if bounded {
                let Some(proof) = &case.state_transition else {
                    issues.push(format!("{:?} lacks a state transition proof", case.bounds));
                    continue;
                };
                issues.extend(
                    proof
                        .unproved
                        .iter()
                        .map(|why| format!("{:?} {why}", case.bounds)),
                );
                if proof.unproved.is_empty()
                    && states.iter().any(|s| {
                        proof
                            .state_ranges
                            .get(s)
                            .is_none_or(|r| r.invariant_abs_error.is_none())
                    })
                {
                    issues.push(format!("{:?} incomplete state relation", case.bounds));
                }
            }
        }
    }
    for reason in issues {
        let mut d = diagnostic("StateInductionUnproved", reason);
        d.domain = Domain::Numerics;
        report.add(Verdict::Inconclusive, d);
    }
    report.state_induction = Some(Summary {
        one_step_verdict,
        verdict: report.verdict,
        relation,
        states,
        assumptions: [
            "Initial logical state equals the model state and satisfies its input bounds.",
            "Each next call receives its preceding state unchanged, with the same state shapes.",
            "Every call satisfies the model's other input, dimension and index constraints.",
        ],
    });
}
