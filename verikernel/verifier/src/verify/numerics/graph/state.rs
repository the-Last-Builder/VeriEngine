//! State relations for a checked Step. All reachable dispatch regions must
//! preserve the same relation before the caller can use it inductively.

use super::{
    BufferAccess, CheckedModel, Envelopes, GraphNumerics, Intervals, LaunchBinding, NumericsMode,
    OpSpec, ParamSpec, ValueRange, finite_range, initial_values, replay,
};
use crate::hw_numerics::Dy;
use serde::Serialize;
use std::collections::BTreeMap;

pub(super) type Invariant = BTreeMap<String, Dy>;

/// Per-element bounds on the observable next state, including untouched slots.
#[derive(Debug, Serialize)]
pub struct StateRange {
    pub required: Option<ValueRange>,
    pub post_step: Option<ValueRange>,
    pub ideal_post_step: Option<ValueRange>,
    pub next_input_range_certified: bool,
    pub max_abs_error: Option<f64>,
    /// Computed on the exact dyadic bound, independently of any tolerance.
    pub zero_error_certified: bool,
    /// Permitted absolute error at both ends of an inductive transition.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invariant_abs_error: Option<f64>,
}

pub(super) fn record(
    result: &mut GraphNumerics,
    model: &OpSpec,
    values: &Intervals,
    outputs: &Envelopes,
    invariant: Option<&Invariant>,
) {
    for p in &model.params {
        let ParamSpec::Buffer {
            name,
            access: BufferAccess::InOut,
            value_range,
            ..
        } = p
        else {
            continue;
        };
        let required = *value_range;
        let post_step = values.get(name).and_then(finite_range);
        let envelope = outputs.get(name).and_then(|(env, _)| *env);
        let error = envelope.map(|e| e.max_abs_err);
        let ideal_post_step = envelope.and_then(|e| {
            let min = e.ideal_lo.to_f64_down();
            let max = e.ideal_hi.to_f64_up();
            (min.is_finite() && max.is_finite()).then_some(ValueRange { min, max })
        });
        let inside = |x: ValueRange| required.is_none_or(|r| r.min <= x.min && x.max <= r.max);
        let next_input_range_certified = post_step.is_some_and(inside);
        let limit = invariant.and_then(|r| r.get(name)).copied();
        if let Some(limit) = limit {
            if !next_input_range_certified || !ideal_post_step.is_some_and(inside) {
                result.unproved.push(format!(
                    "state `{name}` needs both updates within {required:?}, hardware {post_step:?}, ideal {ideal_post_step:?}"
                ));
            }
            if !error.is_some_and(|e| e <= limit) {
                result.unproved.push(format!(
                    "state `{name}` needs absolute error <= {}, established {:?}",
                    limit.to_f64_up(),
                    error.map(|e| e.to_f64_up())
                ));
            }
        }
        result.state_ranges.insert(
            name.clone(),
            StateRange {
                required,
                post_step,
                ideal_post_step,
                next_input_range_certified,
                max_abs_error: error.map(|e| e.to_f64_up()).filter(|v| v.is_finite()),
                zero_error_certified: error.is_some_and(|e| e.is_zero()),
                invariant_abs_error: limit.map(|e| e.to_f64_up()),
            },
        );
    }
}

/// Check a transition from the model's state relation. Ideal and hardware
/// inputs both lie in the declared range. Their distance may reach the
/// absolute component of the state budget. All output budgets still apply.
pub fn check_state_transition(
    checked: &CheckedModel<'_>,
    kernels: &[(&str, &LaunchBinding)],
    timeout_ms: u64,
) -> GraphNumerics {
    let model = checked.model;
    let mut values = initial_values(model);
    let mut invariant = Invariant::new();
    let mut result = GraphNumerics::default();
    // A bitwise proof relates executions on identical input bits. It
    // cannot justify substitution of an approximate real-valued state.
    if model.numerics.mode != NumericsMode::ExactAlgebraic
        || !model.numerics.require_finite
        || checked
            .stages
            .iter()
            .any(|s| s.spec.numerics.mode != NumericsMode::ExactAlgebraic)
    {
        result.unproved.push(
            "state error propagation requires finite algebraic semantics in every stage".into(),
        );
    }
    for p in &model.params {
        let ParamSpec::Buffer {
            name,
            access: BufferAccess::InOut,
            value_range,
            ..
        } = p
        else {
            continue;
        };
        let budget = model.effective_tolerance(name).map_or(0.0, |t| t.abs_tol);
        let (Some(_), Some(input), Some(radius)) = (
            value_range,
            values.get_mut(name),
            Dy::from_f64_exact(budget),
        ) else {
            result.unproved.push(format!(
                "state `{name}` requires a finite input range and error radius"
            ));
            continue;
        };
        // Both inputs have the same range. Only their distance changes.
        // Fresh external inputs keep their zero-error envelopes.
        input.err = input.err.map(|env| env.add_abs_perturbation(radius));
        invariant.insert(name.clone(), radius);
    }
    if !result.unproved.is_empty() {
        return result;
    }
    replay(checked, kernels, timeout_ms, values, Some(&invariant))
}
