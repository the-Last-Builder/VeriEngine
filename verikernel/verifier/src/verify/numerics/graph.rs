//! End-to-end error propagation along a checked launch sequence. Each store
//! supplies both the hardware interval and its error relative to the ideal
//! value. Downstream loads inherit both, including on a fan-out.

use super::error::ErrorEnvelope;
use super::{
    BufferAccess, ErrorTolerance, FloatInterval, LaunchBinding, NumericsMode, ParamSpec, SpecDType,
    ToleranceScale, VerifiedOutputEquiv, certify_error_tolerance, output_envelope,
    spec_float_param_est,
};
use crate::graph::CheckedModel;
use crate::spec::{
    CastElisionPolicy, FusionStage, OpSpec, ValueRange, fuse::trailing_storage_cast_op,
};
use crate::verify::{Verdict, VerifyConfig, VerifyReport, verify_ptx_impl};
use serde::Serialize;
use std::collections::BTreeMap;

mod state;
pub use state::{StateRange, check_state_transition};

/// Outward-rounded display bounds. Certification uses the original dyadic values.
#[derive(Debug, Serialize)]
pub struct OutputBound {
    pub tolerance: ErrorTolerance,
    pub certified: bool,
    pub max_abs_error: f64,
    pub exact_abs: f64,
    pub exact_rel: f64,
    pub magnitude_abs: Option<f64>,
    pub magnitude_rel: Option<f64>,
}

/// Each declared tolerance needs a certified bound. A missing or insufficient
/// bound leaves the claim open, even when every individual kernel passed.
#[derive(Debug, Default, Serialize)]
pub struct GraphNumerics {
    pub bounds: BTreeMap<String, OutputBound>,
    pub state_ranges: BTreeMap<String, StateRange>,
    pub unproved: Vec<String>,
    pub obligations_checked: usize,
}

#[derive(Default)]
pub(in crate::verify) struct StageBounds {
    pub(super) inputs: Option<BTreeMap<String, FloatInterval>>,
    pub(super) stores: Stores,
}

#[derive(Default)]
pub(super) struct Stores {
    values: BTreeMap<String, FloatInterval>,
    proofs: BTreeMap<String, VerifiedOutputEquiv>,
    pub(super) unsupported: bool,
}

impl Stores {
    pub(super) fn record(
        &mut self,
        name: &str,
        value: &FloatInterval,
        proof: Option<&VerifiedOutputEquiv>,
    ) {
        self.values
            .entry(name.to_owned())
            .and_modify(|v| *v = FloatInterval::join(v, value))
            .or_insert_with(|| value.clone());
        if let Some(proof) = proof {
            self.proofs.insert(name.to_owned(), proof.clone());
        }
    }
}

fn finite_range(value: &FloatInterval) -> Option<ValueRange> {
    let (lo, hi) = value.is_strictly_finite().then_some(value.finite_range)??;
    let (min, max) = (lo.to_f64_down(), hi.to_f64_up());
    (min.is_finite() && max.is_finite()).then_some(ValueRange { min, max })
}

/// Only dense, functionally verified stores establish consumer preconditions.
pub(crate) fn verify_output_ranges(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    timeout_ms: u64,
) -> (VerifyReport, BTreeMap<String, ValueRange>) {
    let mut flow = StageBounds::default();
    let cfg = VerifyConfig {
        timeout_ms,
        ..VerifyConfig::default()
    };
    let report = verify_ptx_impl(ptx, spec, launch, &cfg, Some(&mut flow));
    let mut ranges = BTreeMap::new();
    if report.verdict == Verdict::Pass && !flow.stores.unsupported {
        for (name, value) in flow.stores.values {
            if flow
                .stores
                .proofs
                .get(&name)
                .is_some_and(|p| p.value_proved)
                && let Some(range) = finite_range(&value)
            {
                ranges.insert(name, range);
            }
        }
    }
    (report, ranges)
}

// Numeric replay follows the physical buffer bindings. Ranges track stored
// values. Error envelopes remain relative to the author's mathematical DAG.
type Intervals = BTreeMap<String, FloatInterval>;

fn initial_values(model: &OpSpec) -> Intervals {
    model
        .params
        .iter()
        .filter_map(|p| {
            let ParamSpec::Buffer {
                name,
                dtype,
                access: BufferAccess::In | BufferAccess::InOut,
                value_range,
                ..
            } = p
            else {
                return None;
            };
            Some((
                name.clone(),
                spec_float_param_est(
                    name,
                    *dtype,
                    *value_range,
                    false,
                    model.numerics.require_finite,
                ),
            ))
        })
        .collect()
}

fn needs_replay(checked: &CheckedModel<'_>) -> bool {
    checked.model.has_explicit_numerics_bounds()
        || checked.stages.iter().any(|stage| {
            stage.spec.numerics.require_finite && !checked.model.numerics.require_finite
                || stage.spec.params.iter().any(|p| {
                    matches!(
                        p,
                        ParamSpec::Buffer {
                            access: BufferAccess::InOut,
                            ..
                        } | ParamSpec::Buffer {
                            value_range: Some(_),
                            ..
                        }
                    )
                })
        })
}

fn stage_inputs(
    stage: &FusionStage,
    model: &OpSpec,
    values: &Intervals,
) -> Result<StageBounds, String> {
    let mut inputs = Intervals::new();
    for p in &stage.spec.params {
        let ParamSpec::Buffer {
            name,
            dtype,
            access,
            value_range,
            ..
        } = p
        else {
            continue;
        };
        // Unchanged integer inputs (e.g. slot indices) are exact. Their range
        // and uniqueness preconditions were checked by the interface proof.
        if *access == BufferAccess::In && !dtype.is_float_or_quant() {
            if !stage
                .args
                .get(name)
                .is_some_and(|key| values.contains_key(key))
            {
                return Err(format!("lacks a verified integer input for `{name}`"));
            }
            continue;
        }
        if !matches!(dtype, SpecDType::F32 | SpecDType::F16 | SpecDType::Bf16) {
            return Err(format!(
                "cannot propagate an error bound through `{name}` ({access:?}, {dtype:?})"
            ));
        }
        if *access == BufferAccess::Out {
            continue;
        }
        let input = stage
            .args
            .get(name)
            .and_then(|key| values.get(key))
            .ok_or_else(|| format!("missing input interval for `{name}`"))?;
        if let Some(required) = value_range {
            let actual = finite_range(input);
            if !actual.is_some_and(|r| required.min <= r.min && r.max <= required.max) {
                return Err(format!(
                    "input `{name}` requires {required:?}, producer established {actual:?}"
                ));
            }
        }
        if stage.spec.numerics.require_finite
            && !model.numerics.require_finite
            && !input.is_strictly_finite()
        {
            return Err(format!("input `{name}` requires a finite producer range"));
        }
        inputs.insert(name.clone(), input.clone());
    }
    Ok(StageBounds {
        inputs: Some(inputs),
        ..StageBounds::default()
    })
}

type Envelopes = BTreeMap<String, (Option<ErrorEnvelope>, bool)>;

fn store_outputs(
    checked: &CheckedModel<'_>,
    stage: &FusionStage,
    mut stores: Stores,
    values: &mut Intervals,
    outputs: &mut Envelopes,
) -> Result<(), String> {
    if stores.unsupported {
        return Err("requires an atomic or TMA output bound".into());
    }
    let model = checked.model;
    let mode = stage.spec.numerics.mode;
    for p in &stage.spec.params {
        let ParamSpec::Buffer {
            name,
            dtype,
            access: access @ (BufferAccess::Out | BufferAccess::InOut),
            ..
        } = p
        else {
            continue;
        };
        let (Some(key), Some(mut value), Some(proof)) = (
            stage.args.get(name),
            stores.values.remove(name),
            stores.proofs.get(name),
        ) else {
            return Err(format!("missing verified store for `{name}`"));
        };
        if !proof.value_proved || mode == NumericsMode::ExactAlgebraic && proof.discontinuous_spec {
            return Err(format!(
                "`{name}` lacks a continuous verified output expression"
            ));
        }
        if *access == BufferAccess::InOut {
            // An inactive slot keeps its previous contents. A union is also
            // safe for a dense write, which has no untouched slots.
            let prior = values
                .get(key)
                .ok_or_else(|| format!("missing prior state for `{name}`"))?;
            value = FloatInterval::join(prior, &value);
        }
        if model.numerics.require_finite
            && model.has_explicit_numerics_bounds()
            && !value.is_strictly_finite()
        {
            return Err(format!(
                "missing finite range for `{name}` under model input bounds"
            ));
        }
        // An external cast stays observable even when the consumer uses
        // the pre-cast mathematical value.
        let rounded = output_envelope(&value, mode, proof.root_cast_dtype);
        if checked.outputs().contains_key(key) {
            let magnitude = mode == NumericsMode::ExactBitwise || proof.magnitude_non_inflated;
            outputs.insert(key.clone(), (rounded, magnitude));
        }
        let elided = checked.cast_elision == CastElisionPolicy::Mathematical
            && mode == NumericsMode::ExactAlgebraic
            && stage
                .spec
                .math
                .iter()
                .any(|node| trailing_storage_cast_op(node, name, *dtype).is_some());
        if !elided {
            value.err = rounded;
        }
        values.insert(key.clone(), value);
    }
    Ok(())
}

fn certify_outputs(result: &mut GraphNumerics, checked: &CheckedModel<'_>, outputs: &Envelopes) {
    for (name, output) in checked.outputs() {
        let Some(tol) = checked.model.effective_tolerance(name) else {
            continue;
        };
        let Some(&(Some(env), magnitude)) = outputs.get(name) else {
            result.unproved.push(format!(
                "output `{name}` lacks a finite end-to-end error envelope"
            ));
            continue;
        };
        // A per-kernel magnitude comparison assumes exact leaves. Across
        // launches use the stronger exact-scale bound until substitution
        // of a producer's cancellation magnitude has also been justified.
        let use_mag =
            magnitude && output.launches.len() == 1 && tol.scale == ToleranceScale::Magnitude;
        let certified = certify_error_tolerance(env, tol, use_mag);
        let bound = OutputBound {
            tolerance: tol,
            certified,
            max_abs_error: env.max_abs_err.to_f64_up(),
            exact_abs: env.exact_abs.to_f64_up(),
            exact_rel: env.exact_rel.to_f64_up(),
            magnitude_abs: use_mag.then(|| env.mag_abs.to_f64_up()),
            magnitude_rel: use_mag.then(|| env.mag_rel.to_f64_up()),
        };
        if !certified {
            result.unproved.push(format!(
                "output `{name}` maximum absolute error bound {:.6e} and affine bounds do not \
                 establish {:?} tolerance (abs_tol={:.6e}, rel_tol={:.6e})",
                bound.max_abs_error, tol.scale, tol.abs_tol, tol.rel_tol
            ));
        }
        result.bounds.insert(name.clone(), bound);
    }
}

/// Replay the checked model's PTX in launch order with the model's input ranges.
/// The caller binds the PTX and launch arguments to the actual artifacts. An
/// empty result for an unbudgeted model makes no quantitative claim.
pub fn check_graph_numerics(
    checked: &CheckedModel<'_>,
    kernels: &[(&str, &LaunchBinding)],
    timeout_ms: u64,
) -> GraphNumerics {
    replay(
        checked,
        kernels,
        timeout_ms,
        initial_values(checked.model),
        None,
    )
}

fn replay(
    checked: &CheckedModel<'_>,
    kernels: &[(&str, &LaunchBinding)],
    timeout_ms: u64,
    mut values: Intervals,
    invariant: Option<&state::Invariant>,
) -> GraphNumerics {
    let mut result = GraphNumerics::default();
    if kernels.len() != checked.stages.len() {
        result.unproved.push(format!(
            "expected {} PTX launches, got {}",
            checked.stages.len(),
            kernels.len()
        ));
        return result;
    }
    if !needs_replay(checked) {
        return result;
    }
    let cfg = VerifyConfig {
        timeout_ms,
        ..VerifyConfig::default()
    };
    let mut outputs = Envelopes::new();
    for (i, (stage, &(ptx, launch))) in checked.stages.iter().zip(kernels).enumerate() {
        let mut flow = match stage_inputs(stage, checked.model, &values) {
            Ok(flow) => flow,
            Err(reason) => {
                result.unproved.push(format!("stage[{i}] {reason}"));
                return result;
            }
        };
        // The verifier checked local tolerances with fresh inputs. Reuse its
        // actual transfer functions with errors from the original model inputs.
        let report = verify_ptx_impl(ptx, &stage.spec, launch, &cfg, Some(&mut flow));
        result.obligations_checked += report.obligations_checked;
        if report.verdict != Verdict::Pass {
            result.unproved.push(format!(
                "stage[{i}] replay with propagated inputs returned {}",
                report.verdict
            ));
            result.unproved.extend(
                report
                    .failures
                    .into_iter()
                    .map(|d| format!("stage[{i}] {}: {}", d.code, d.message)),
            );
            return result;
        }
        if let Err(reason) = store_outputs(checked, stage, flow.stores, &mut values, &mut outputs) {
            result.unproved.push(format!("stage[{i}] {reason}"));
            return result;
        }
    }
    state::record(&mut result, checked.model, &values, &outputs, invariant);
    certify_outputs(&mut result, checked, &outputs);
    result
}
