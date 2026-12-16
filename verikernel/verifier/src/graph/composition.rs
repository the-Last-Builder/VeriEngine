//! Compare the mathematical function of the actual launch sequence with an
//! independent model specification. The caller is responsible for validating
//! the physical ABI and the implementation of each stage.

use super::compare_coordinates;
use crate::spec::fuse::{compose_stages, rewrite_node};
use crate::spec::{
    BufferAccess, CastElisionPolicy, DimBound, FusionStage, NumericsMode, OpSpec, OutputPort,
    ParamSpec, ShapeDimExpr, SpecDType, SpecFusionRequest, SpecFusionResult, StageDimRef,
    TensorNode, dim_exprs_equivalent,
};
use crate::verify::Verdict;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

mod compare;

/// Mathematical comparison for one observable. The inputs are the
/// transitive leaves of each expression, including prior state.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct OutputComparison {
    /// The verdict for this output alone, before checking numerical budgets.
    pub math_verdict: Verdict,
    /// Indices of contributing launches within the selected program region.
    pub launches: BTreeSet<usize>,
    /// Names in the independent model definition.
    pub expected_inputs: BTreeSet<String>,
    /// Names recovered from the candidate's actual arguments.
    pub actual_inputs: BTreeSet<String>,
}

/// A broken contract or an equivalence outside the supported proof rules.
#[derive(Debug, PartialEq, Eq)]
pub enum CompositionError {
    Invalid(Vec<String>),
    Unproved(Vec<String>),
    /// At least one expression failed or remains unproved. Include the
    /// other outputs so that an independent branch keeps its own result.
    Outputs(BTreeMap<String, OutputComparison>),
}

impl CompositionError {
    /// A definite contract violation takes precedence over an open proof.
    pub fn verdict(&self) -> Verdict {
        match self {
            Self::Invalid(_) => Verdict::Fail,
            Self::Unproved(_) => Verdict::Inconclusive,
            Self::Outputs(outputs) if outputs.values().any(|o| o.math_verdict == Verdict::Fail) => {
                Verdict::Fail
            }
            Self::Outputs(_) => Verdict::Inconclusive,
        }
    }

    /// Diagnostics for all failed or unproved obligations.
    pub fn issues(&self) -> Vec<String> {
        match self {
            Self::Invalid(issues) | Self::Unproved(issues) => issues.clone(),
            Self::Outputs(outputs) => outputs.iter().filter_map(|(name, o)| {
                let expected = &o.expected_inputs;
                let actual = &o.actual_inputs;
                let stages = &o.launches;
                match o.math_verdict {
                    Verdict::Pass => None,
                    Verdict::Fail => {
                        let missing = expected.difference(actual).collect::<Vec<_>>();
                        let extra = actual.difference(expected).collect::<Vec<_>>();
                        Some(format!("output `{name}` in stages {stages:?} expected dependencies {expected:?}, got {actual:?} (missing {missing:?}, unexpected {extra:?})"))
                    }
                    Verdict::Inconclusive => Some(format!("output `{name}` in stages {stages:?} has a different expression on inputs {actual:?}")),
                }
            }).collect()
        }
    }
}

impl fmt::Display for CompositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.issues().join("; "))
    }
}

impl std::error::Error for CompositionError {}

/// The model and launch arguments whose mathematical composition was checked.
/// Graph error propagation must use the same launch order, arguments and casts.
#[derive(Debug)]
pub struct CheckedModel<'a> {
    pub(crate) model: &'a OpSpec,
    pub(crate) stages: Vec<FusionStage>,
    pub(crate) cast_elision: CastElisionPolicy,
    outputs: BTreeMap<String, OutputComparison>,
}

impl CheckedModel<'_> {
    /// How the checked composition treated matching storage epilogues.
    pub fn cast_elision(&self) -> CastElisionPolicy {
        self.cast_elision
    }

    /// Dependencies of each checked observable in the model and implementation.
    pub fn outputs(&self) -> &BTreeMap<String, OutputComparison> {
        &self.outputs
    }
}

/// Check ideal math, including externally visible effects, against the supplied
/// model. Returns the contributing launch indices for each observable. Does not
/// prove PTX correctness, storage safety, or a quantitative error bound.
///
/// Each `FusionStage.args` must describe the actual arguments to that launch.
/// Inputs and outputs use model names. Private storage needs only a unique name
/// for its lifetime. The order must respect dependencies, including overwrites.
pub fn check_model_math(
    model: &OpSpec,
    stages: Vec<FusionStage>,
) -> Result<CheckedModel<'_>, CompositionError> {
    model
        .validate()
        .map_err(|e| CompositionError::Invalid(vec![e.message]))?;
    check_preconditions(model, &stages)?;
    let mut live = Vec::new();
    let mut symbols = BTreeMap::new();
    for p in &model.params {
        match p {
            ParamSpec::Buffer {
                name,
                access: BufferAccess::Out | BufferAccess::InOut,
                ..
            } => {
                live.push(name.clone());
            }
            ParamSpec::Scalar {
                name,
                binds_dim: Some(d),
                ..
            } => {
                symbols.insert(name, d);
            }
            _ => {}
        }
    }
    let mut aliases: BTreeMap<String, Vec<StageDimRef>> = BTreeMap::new();
    for (i, stage) in stages.iter().enumerate() {
        for p in &stage.spec.params {
            if let ParamSpec::Scalar {
                name,
                binds_dim: Some(dim),
                ..
            } = p
                && let Some(target) = stage.args.get(name).and_then(|n| symbols.get(n))
            {
                aliases
                    .entry((*target).clone())
                    .or_default()
                    .push(StageDimRef {
                        stage: i,
                        dim: dim.clone(),
                    });
            }
        }
    }
    if model.numerics.mode == NumericsMode::ExactBitwise && stages.len() != 1 {
        return Err(CompositionError::Unproved(vec![
            "bitwise equivalence across additional stores is unproved".into(),
        ]));
    }
    let mut request = SpecFusionRequest {
        fused_op_name: model.op_name.clone(),
        stages,
        live_outputs: live,
        dim_aliases: aliases,
        output_tolerances: BTreeMap::new(),
        cast_elision: CastElisionPolicy::Preserve,
    };
    let mut result = compare(model, &request);
    // Preserve all explicit casts in the reference. An implementation may
    // introduce a storage epilogue on an internal edge under algebraic semantics.
    if result.is_err()
        && model.numerics.mode == NumericsMode::ExactAlgebraic
        && request.stages.len() > 1
    {
        request.cast_elision = CastElisionPolicy::Mathematical;
        if let Ok(matched) = compare(model, &request) {
            result = Ok(matched);
        }
    }
    Ok(CheckedModel {
        model,
        stages: request.stages,
        cast_elision: request.cast_elision,
        outputs: result?,
    })
}

fn check_preconditions(model: &OpSpec, stages: &[FusionStage]) -> Result<(), CompositionError> {
    let mut errors = Vec::new();
    let mut written = BTreeSet::new();
    for (i, stage) in stages.iter().enumerate() {
        let policy = &stage.spec.numerics;
        if model.numerics.min_acc_dtype == SpecDType::F32 && policy.min_acc_dtype != SpecDType::F32
        {
            errors.push(format!(
                "stage[{i}] weakens the required FP32 accumulator precision"
            ));
        }
        if model.numerics.require_finite && !policy.require_finite {
            errors.push(format!(
                "stage[{i}] does not establish the required finite values"
            ));
        }
        if model.numerics.mode == NumericsMode::ExactBitwise
            && policy.mode != NumericsMode::ExactBitwise
        {
            errors.push(format!("stage[{i}] weakens exact_bitwise semantics"));
        }
        for p in &stage.spec.params {
            if let ParamSpec::Buffer {
                name,
                access,
                dtype,
                ..
            } = p
                && let Some(target) = stage.args.get(name)
            {
                if matches!(access, BufferAccess::In | BufferAccess::InOut)
                    && dtype.is_float_or_quant()
                    && policy.require_finite
                    && !model.numerics.require_finite
                    && !written.contains(target)
                    && model.params.iter().any(|m| {
                        matches!(m, ParamSpec::Buffer {name, value_range: None, ..} if name == target)
                    })
                {
                    errors.push(format!(
                        "stage[{i}].{name} requires finite values for `{target}`, which the model does not guarantee"
                    ));
                }
                if *access == BufferAccess::InOut
                    && !stage.spec.math.iter().any(|op| {
                        op.output_names().contains(&name.as_str())
                            || matches!(op, TensorNode::CausalConv1d { state_inout, .. } if state_inout == name)
                    })
                {
                    errors.push(format!("stage[{i}] lacks a definition of next state `{name}`"));
                }
                if *access != BufferAccess::In {
                    written.insert(target);
                }
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(CompositionError::Invalid(errors))
    }
}

fn compare(
    model: &OpSpec,
    request: &SpecFusionRequest,
) -> Result<BTreeMap<String, OutputComparison>, CompositionError> {
    let mut origins = Vec::new();
    let fused = compose_stages(request, 1, |stage, index| origins.push((stage, index)))
        .map_err(|e| CompositionError::Invalid(e.errors))?;
    let mut errors = Vec::new();
    check_interface(model, &fused.spec, &mut errors);
    check_stage_shapes(&request.stages, &fused, &origins, &mut errors);
    if !errors.is_empty() {
        return Err(CompositionError::Invalid(errors));
    }
    compare::outputs(model, &fused.spec, &origins, &request.live_outputs)
}

fn supports(actual: &DimBound, required: &DimBound) -> bool {
    let (Some((min, max)), Some((lo, hi))) =
        (required.admissible_bounds(), actual.admissible_bounds())
    else {
        return false;
    };
    let mult = actual.multiple_of.unwrap_or(1);
    min >= lo
        && max <= hi
        && (required.multiple_of.unwrap_or(1).is_multiple_of(mult)
            || min == max && min.is_multiple_of(mult))
}

fn check_interface(model: &OpSpec, actual: &OpSpec, errors: &mut Vec<String>) {
    for (name, d) in &actual.dims {
        match model.dims.get(name) {
            Some(expected) if supports(d, expected) => {}
            None if d.eq.is_some() => {}
            expected => errors.push(format!(
                "dimension `{name}` requires {expected:?}, candidate accepts {d:?}"
            )),
        }
    }
    let by_name: BTreeMap<_, _> = model.params.iter().map(|p| (p.name(), p)).collect();
    for p in &actual.params {
        let Some(expected) = by_name.get(p.name()) else {
            errors.push(format!("unexpected external argument `{}`", p.name()));
            continue;
        };
        let ok = match (expected, p) {
            (
                ParamSpec::Buffer {
                    dtype,
                    shape,
                    access,
                    null_slot_protected,
                    value_range,
                    ..
                },
                ParamSpec::Buffer {
                    dtype: dt,
                    shape: sh,
                    access: ac,
                    null_slot_protected: np,
                    value_range: range,
                    ..
                },
            ) => {
                let proposed = actual.effective_elem_invariant(p.name());
                dtype == dt
                    && access == ac
                    && (!*null_slot_protected || *np)
                    && (proposed.is_none() || proposed == model.effective_elem_invariant(p.name()))
                    && range.is_none_or(|r| {
                        value_range.is_some_and(|m| m.min >= r.min && m.max <= r.max)
                    })
                    && shape.len() == sh.len()
                    && shape.iter().zip(sh).all(|(a, b)| {
                        match (ShapeDimExpr::parse(a), ShapeDimExpr::parse(b)) {
                            (Ok(a), Ok(b)) => {
                                dim_exprs_equivalent(&a, &b.simplify(&actual.dims), &model.dims)
                            }
                            _ => false,
                        }
                    })
            }
            (
                ParamSpec::Scalar {
                    dtype,
                    binds_dim,
                    positive,
                    value_range,
                    ..
                },
                ParamSpec::Scalar {
                    dtype: dt,
                    binds_dim: bd,
                    positive: pos,
                    value_range: range,
                    ..
                },
            ) => {
                dtype == dt
                    && binds_dim == bd
                    && (!*pos
                        || *positive
                        || binds_dim
                            .as_ref()
                            .and_then(|d| model.dims.get(d))
                            .and_then(DimBound::admissible_bounds)
                            .is_some_and(|(min, _)| min > 0))
                    && range.is_none_or(|r| {
                        value_range.is_some_and(|m| m.min >= r.min && m.max <= r.max)
                    })
            }
            _ => false,
        };
        if !ok {
            errors.push(format!(
                "parameter `{}` expected {expected:?}, got {p:?}",
                p.name()
            ));
        }
    }
}

// Composition can silently turn an ordinary vector into a row statistic.
// Validate operand coordinates in the original stage before accepting the
// composed DAG. Rechecking the composed output shape alone misses square cases.
fn check_stage_shapes(
    stages: &[FusionStage],
    fused: &SpecFusionResult,
    origins: &[(usize, usize)],
    errors: &mut Vec<String>,
) {
    let Ok(common) = fused.spec.infer_shapes() else {
        errors.push("invalid composed shapes".into());
        return;
    };
    let mut renames = vec![BTreeMap::new(); stages.len()];
    for d in &fused.dim_map {
        renames[d.stage].insert(d.stage_dim.clone(), d.fused_dim.clone());
    }
    let mut active = None;
    let mut shapes = BTreeMap::new();
    for (node, &(stage, idx)) in fused.spec.math.iter().zip(origins) {
        let original = &stages[stage].spec;
        if active != Some(stage) {
            let Ok(mut stage_shapes) = original.infer_shapes() else {
                errors.push(format!("stage[{stage}] has invalid shapes"));
                return;
            };
            for shape in stage_shapes.values_mut() {
                for d in &mut shape.dims {
                    *d = d.remap_syms(&renames[stage]);
                }
            }
            shapes = stage_shapes;
            active = Some(stage);
        }
        compare_coordinates(
            (node, &common),
            (&original.math[idx], &shapes),
            &fused.spec.dims,
            &format!("stage[{stage}]"),
            errors,
        );
    }
}
