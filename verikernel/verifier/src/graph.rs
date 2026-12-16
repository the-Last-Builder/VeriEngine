//! VeriGraph checks bound kernel sequences against a model, replays concrete
//! samples, and derives stage contracts for named cuts of tensor DAGs.
//!
//! A cut only changes where values are stored. Each node still appears exactly once,
//! in its original order, with the same operands and attributes. The storage dtype
//! belongs to the wire ABI. No casts are inserted into or removed from the math.

use crate::spec::{
    BufferAccess, DimBound, InferredShape, NumericsMode, OpSpec, ParamSpec, ShapeDimExpr,
    SpecDType, SpecError, TensorNode, dim_exprs_equivalent,
};
use std::collections::{BTreeMap, BTreeSet};

mod composition;
mod replay;
pub use composition::{CheckedModel, CompositionError, OutputComparison, check_model_math};
pub use replay::{Sample, SampleOutput};

#[cfg(test)]
mod tests;

/// Checked two-kernel decomposition of an immutable source specification.
/// A serialized stage alone carries no guarantee about the other stage.
#[derive(Debug)]
pub struct Partition<'a> {
    source: &'a OpSpec,
    stages: [OpSpec; 2],
}

impl Partition<'_> {
    /// The unchanged external parameter order and mathematical contract.
    pub fn source(&self) -> &OpSpec {
        self.source
    }

    /// Producer and consumer specifications in launch order.
    pub fn stages(&self) -> &[OpSpec; 2] {
        &self.stages
    }

    /// Verify the producer and attach its certified hardware ranges to the consumer.
    /// Replaying the delivered graph must independently discharge those assumptions.
    pub fn verify_producer(
        &mut self,
        ptx: &str,
        launch: &crate::spec::LaunchBinding,
        timeout_ms: u64,
    ) -> crate::verify::VerifyReport {
        let [producer, consumer] = &mut self.stages;
        // Adding a value_range to an unbounded specification would opt
        // the consumer into the verifier's strict overflow policy.
        if !self.source.has_explicit_numerics_bounds() {
            return crate::verify::verify_ptx(
                ptx,
                producer,
                launch,
                &crate::verify::VerifyConfig {
                    timeout_ms,
                    ..Default::default()
                },
            );
        }
        let (report, ranges) =
            crate::verify::numerics::verify_output_ranges(ptx, producer, launch, timeout_ms);
        let produced: BTreeSet<_> = producer
            .math
            .iter()
            .flat_map(TensorNode::output_names)
            .collect();
        for p in &mut consumer.params {
            if let ParamSpec::Buffer {
                name,
                access: BufferAccess::In,
                value_range,
                ..
            } = p
                && produced.contains(name.as_str())
            {
                *value_range = ranges.get(name).copied();
            }
        }
        report
    }

    /// Private storage in definition order. An observable used by both stages
    /// keeps its external binding and needs no extra local allocation.
    pub fn intermediates(&self) -> impl Iterator<Item = &ParamSpec> {
        self.stages[0].params.iter().filter(|p| {
            matches!(
                p,
                ParamSpec::Buffer {
                    access: BufferAccess::Out,
                    ..
                }
            ) && !self.source.params.iter().any(|s| s.name() == p.name())
        })
    }
}

fn reject(errors: Vec<String>) -> Result<(), SpecError> {
    if errors.is_empty() {
        Ok(())
    } else {
        Err(SpecError {
            message: errors.join("; "),
        })
    }
}

/// Split a pure floating-point DAG immediately after the node producing `after`.
/// The two stages share every prefix value used in the suffix. If such a
/// value is also an external result, its author-declared ABI takes precedence.
/// `storage` overrides the default FP32 materialization by intermediate name.
///
/// The result checks mathematical wiring. Each kernel still requires PTX verification.
/// End-to-end budgets stay on the source for numerical replay across both stages.
pub fn partition_after<'a>(
    source: &'a OpSpec,
    after: &str,
    storage: &BTreeMap<String, SpecDType>,
) -> Result<Partition<'a>, SpecError> {
    let shapes = source.infer_shapes()?;
    let mut errors = Vec::new();
    if source.numerics.mode != NumericsMode::ExactAlgebraic {
        errors.push("a new storage boundary requires exact_algebraic semantics".to_string());
    }
    let mut cut = None;
    for (idx, node) in source.math.iter().enumerate() {
        if !matches!(
            node,
            TensorNode::Pointwise { .. }
                | TensorNode::Reduce { .. }
                | TensorNode::Contract {
                    lhs_index: None,
                    rhs_index: None,
                    ..
                }
                | TensorNode::Attention {
                    varlen_cu_seqlens: None,
                    page_table: None,
                    kv_lens: None,
                    ..
                }
        ) {
            errors.push(format!(
                "math[{idx}] requires a pure pointwise operation, reduction, dense contraction or dense attention"
            ));
        }
        if node.output_names().contains(&after) {
            cut = Some(idx + 1);
        }
    }
    let Some(cut) = cut else {
        errors.push(format!("unknown cut value `{after}`"));
        return Err(SpecError {
            message: errors.join("; "),
        });
    };
    let (left, right) = source.math.split_at(cut);
    let reads: BTreeSet<_> = right.iter().flat_map(TensorNode::input_names).collect();
    let results: BTreeSet<_> = right.iter().flat_map(TensorNode::output_names).collect();
    let mut dim_bindings = BTreeMap::new();
    let mut outputs = BTreeSet::new();
    for p in &source.params {
        if let ParamSpec::Scalar {
            name,
            binds_dim: Some(dim),
            ..
        } = p
            && let Some(previous) = dim_bindings.insert(dim, name)
        {
            errors.push(format!(
                "dimension `{dim}` is bound by both `{previous}` and `{name}`"
            ));
        }
        if let ParamSpec::Buffer {
            name,
            dtype,
            access,
            ..
        } = p
        {
            if !supported_storage(*dtype) {
                errors.push(format!(
                    "buffer `{name}` dtype {dtype:?} is outside the floating-point subset"
                ));
            }
            match access {
                BufferAccess::InOut => {
                    errors.push(format!("mutable buffer `{name}` cannot cross a pure cut"))
                }
                BufferAccess::Out => {
                    outputs.insert(name.as_str());
                }
                BufferAccess::In => {}
            }
        }
    }
    if outputs.is_disjoint(&results) {
        errors.push("consumer requires an external output".into());
    }
    let mut wires = Vec::new();
    let mut shared_output = false;
    for name in left
        .iter()
        .flat_map(TensorNode::output_names)
        .filter(|n| reads.contains(n))
    {
        if outputs.contains(name) {
            shared_output = true;
            continue;
        }
        let Some(shape) = shapes.get(name) else {
            errors.push(format!("missing inferred shape for `{name}`"));
            continue;
        };
        let dtype = storage.get(name).copied().unwrap_or(SpecDType::F32);
        if !supported_storage(dtype) {
            errors.push(format!(
                "wire `{name}` must use f32, f16 or bf16, got {dtype:?}"
            ));
        }
        let mut dims: Vec<_> = shape.dims.iter().map(ToString::to_string).collect();
        if shape.axis0_broadcast_1d {
            // An ordinary rank-one buffer aligns on the right. Preserve a row statistic's
            // coordinate explicitly across the ABI, even when rows and columns coincide.
            dims.push("1".to_string());
        }
        wires.push(ParamSpec::Buffer {
            name: name.to_string(),
            dtype,
            shape: dims,
            access: BufferAccess::Out,
            null_slot_protected: false,
            elem_invariant: None,
            value_range: None,
            tolerance: None,
        });
    }
    if wires.is_empty() && !shared_output {
        errors.push(format!(
            "cut after `{after}` has no producer-to-consumer value"
        ));
    }
    for name in storage.keys() {
        if outputs.contains(name.as_str()) {
            errors.push(format!(
                "external output `{name}` must retain its declared storage"
            ));
        } else if !wires.iter().any(|w| w.name() == name) {
            errors.push(format!(
                "storage override `{name}` does not name a crossing value"
            ));
        }
    }
    reject(errors)?;

    let producer = stage(source, left, &wires, BufferAccess::Out)?;
    let consumer = stage(source, right, &wires, BufferAccess::In)?;
    let mut errors = Vec::new();
    if let Err(e) = producer.validate() {
        errors.push(format!("producer: {e}"));
    }
    match consumer.infer_shapes() {
        Ok(projected) => check_coordinates(&consumer, &shapes, &projected, &mut errors),
        Err(e) => errors.push(format!("consumer: {e}")),
    }
    reject(errors)?;
    Ok(Partition {
        source,
        stages: [producer, consumer],
    })
}

fn supported_storage(dtype: SpecDType) -> bool {
    matches!(dtype, SpecDType::F16 | SpecDType::Bf16 | SpecDType::F32)
}

fn stage(
    source: &OpSpec,
    nodes: &[TensorNode],
    wires: &[ParamSpec],
    access: BufferAccess,
) -> Result<OpSpec, SpecError> {
    let producer = access == BufferAccess::Out;
    let reads: BTreeSet<_> = nodes.iter().flat_map(TensorNode::input_names).collect();
    let mut params = Vec::new();
    if !producer {
        params.extend(wires.iter().cloned().map(|mut p| {
            if let ParamSpec::Buffer { access, .. } = &mut p {
                *access = BufferAccess::In;
            }
            p
        }));
    }
    let writes: BTreeSet<_> = nodes.iter().flat_map(TensorNode::output_names).collect();
    for p in &source.params {
        let ParamSpec::Buffer { name, access, .. } = p else {
            continue;
        };
        if *access == BufferAccess::Out && writes.contains(name.as_str()) {
            params.push(p.clone());
        } else if reads.contains(name.as_str()) {
            // An observable from the prefix can be a read-only input to a
            // subsequent launch while remaining visible after the whole op.
            let mut input = p.clone();
            if let ParamSpec::Buffer { access, .. } = &mut input {
                *access = BufferAccess::In;
            }
            params.push(input);
        }
    }
    if producer {
        params.extend_from_slice(wires);
    }
    // Read the declared dimensions before simplification. A fixed dimension
    // can still have an explicit scalar parameter in a stage's launch ABI.
    let mut symbols = BTreeSet::new();
    for p in &params {
        if let ParamSpec::Buffer { shape, .. } = p {
            for dim in shape {
                ShapeDimExpr::parse(dim)
                    .map_err(|message| SpecError { message })?
                    .referenced_syms(&mut symbols);
            }
        }
    }
    for p in &source.params {
        if let ParamSpec::Scalar {
            name, binds_dim, ..
        } = p
            && (reads.contains(name.as_str())
                || binds_dim.as_ref().is_some_and(|d| symbols.contains(d)))
        {
            symbols.extend(binds_dim.iter().cloned());
            params.push(p.clone());
        }
    }
    let mut numerics = source.numerics.clone();
    numerics.tolerance = None;
    for p in &mut params {
        if let ParamSpec::Buffer { tolerance, .. } = p {
            *tolerance = None;
        }
    }
    let role = if producer { "producer" } else { "consumer" };
    Ok(OpSpec {
        op_name: format!("{}_{role}", source.op_name),
        dims: source
            .dims
            .iter()
            .filter(|(d, _)| symbols.contains(*d))
            .map(|(name, bound)| (name.clone(), bound.clone()))
            .collect(),
        params,
        numerics,
        math: nodes.to_vec(),
    })
}

// Input indices are projections of output indices or constant zero. Comparing these
// symbolic projections covers all extents, including square tensors where a swapped
// row/column index passes both shape checks. A trailing unit coordinate on a row
// statistic is the only rank change the boundary can introduce.
fn read_axes(
    input: &InferredShape,
    output: &InferredShape,
    dims: &BTreeMap<String, DimBound>,
) -> Option<Vec<Option<usize>>> {
    let coords: Vec<_> = (0..output.dims.len()).map(Some).collect();
    let mut axes = input.broadcast_coords(&coords, None, dims)?;
    if input.axis0_broadcast_1d {
        axes.push(None);
    }
    Some(axes)
}

fn check_coordinates(
    consumer: &OpSpec,
    source: &BTreeMap<String, InferredShape>,
    projected: &BTreeMap<String, InferredShape>,
    errors: &mut Vec<String>,
) {
    for node in &consumer.math {
        compare_coordinates(
            (node, source),
            (node, projected),
            &consumer.dims,
            "consumer",
            errors,
        );
    }
}

// The operands in each pair are the same operation before and after SSA
// renaming. Compare the actual index projections, even on square domains.
fn compare_coordinates(
    expected: (&TensorNode, &BTreeMap<String, InferredShape>),
    physical: (&TensorNode, &BTreeMap<String, InferredShape>),
    dims: &BTreeMap<String, DimBound>,
    context: &str,
    errors: &mut Vec<String>,
) {
    let same_dims = |a: &InferredShape, b: &InferredShape| {
        a.dims.len() == b.dims.len()
            && a.dims
                .iter()
                .zip(&b.dims)
                .all(|(x, y)| dim_exprs_equivalent(x, y, dims))
    };
    let (reference, model) = expected;
    let (node, stage) = physical;
    for (src, dst) in node
        .output_names()
        .into_iter()
        .zip(reference.output_names())
    {
        let (Some(before), Some(now)) = (model.get(dst), stage.get(src)) else {
            errors.push(format!("{context} missing shape for `{src}`"));
            continue;
        };
        let lifted_row = before.axis0_broadcast_1d
            && before.dims.len() == 1
            && now.dims.len() == 2
            && dim_exprs_equivalent(&before.dims[0], &now.dims[0], dims)
            && dim_exprs_equivalent(&now.dims[1], &ShapeDimExpr::Const(1), dims);
        if !same_dims(before, now) && !lifted_row {
            errors.push(format!(
                "{context} result `{src}` changed shape from {:?} to {:?}",
                before.dims, now.dims
            ));
        }
        for (x, y) in node.input_names().into_iter().zip(reference.input_names()) {
            let (Some(a), Some(b)) = (model.get(y), stage.get(x)) else {
                errors.push(format!("{context} missing operand `{x}` at `{src}`"));
                continue;
            };
            if matches!(node, TensorNode::Pointwise { .. }) {
                let expected = read_axes(a, before, dims);
                let actual = read_axes(b, now, dims);
                if expected.is_none() || expected != actual {
                    errors.push(format!("{context} operand `{x}` at `{src}` expected axes {expected:?}, got {actual:?}"));
                }
            } else if !same_dims(a, b) {
                errors.push(format!(
                    "{context} changed operand domain of `{x}` at `{src}`"
                ));
            }
        }
    }
}
