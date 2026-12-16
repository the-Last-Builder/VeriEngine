//! Congruence of observable values, independent of local names, call order
//! and common subexpression sharing. Intern only immediate operands, so a
//! residual reused in every layer never expands into an expression tree.

use super::{
    CompositionError, NumericsMode, OpSpec, OutputComparison, OutputPort, TensorNode, Verdict,
    rewrite_node,
};
use crate::spec::{InferredShape, PointwiseOp};
use crate::verify::functional::{RatPoly, expr::TensorExpr};
use std::collections::{BTreeMap, BTreeSet};

struct Definition<'a> {
    key: usize,
    name: &'a str,
    operands: Vec<usize>,
    node: Option<usize>,
    polynomial: Option<RatPoly>,
}

struct Values<'a> {
    definitions: Vec<Definition<'a>>,
    current: BTreeMap<&'a str, usize>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    Node(String),
    Polynomial(RatPoly),
}

// Reuse the verifier's bounded exact polynomial arithmetic. Opaque operands
// are interned tensor values. Stay within one coordinate domain so reordering
// cannot move a broadcast or a reduction across an arithmetic operation.
fn polynomial(
    op: &TensorNode,
    operands: &[usize],
    defs: &[Definition<'_>],
    shapes: &BTreeMap<String, InferredShape>,
) -> Option<RatPoly> {
    let TensorNode::Pointwise {
        func: func @ (PointwiseOp::Add | PointwiseOp::Mul),
        inputs,
        out,
        const_f64: None,
    } = op
    else {
        return None;
    };
    let [a, b] = operands else { return None };
    let domain = shapes.get(out)?;
    if inputs.iter().any(|x| shapes.get(x) != Some(domain)) {
        return None;
    }
    let value = |i: usize| {
        defs[i]
            .polynomial
            .clone()
            .unwrap_or_else(|| RatPoly::atom(TensorExpr::ScalarParam(defs[i].key.to_string())))
    };
    match func {
        PointwiseOp::Add => value(*a).add(&value(*b)),
        PointwiseOp::Mul => value(*a).mul(&value(*b)),
        _ => None,
    }
}

#[derive(Default)]
struct Terms {
    inputs: BTreeMap<String, usize>,
    expressions: BTreeMap<(Term, Option<OutputPort>), usize>,
}

impl Terms {
    fn number<'a>(
        &mut self,
        spec: &'a OpSpec,
        algebraic: bool,
    ) -> Result<Values<'a>, CompositionError> {
        let shapes = spec
            .infer_shapes()
            .map_err(|e| CompositionError::Invalid(vec![e.message]))?;
        let mut defs = Vec::new();
        let mut current = BTreeMap::new();
        for p in &spec.params {
            let name = p.name();
            let next = self.inputs.len() + self.expressions.len();
            let key = *self.inputs.entry(name.into()).or_insert(next);
            current.insert(name, defs.len());
            defs.push(Definition {
                key,
                name,
                operands: Vec::new(),
                node: None,
                polynomial: None,
            });
        }
        let mut errors = Vec::new();
        for (idx, op) in spec.math.iter().enumerate() {
            let operands = op
                .input_names()
                .into_iter()
                .map(|name| {
                    current.get(name).copied().ok_or_else(|| {
                        CompositionError::Invalid(vec![format!(
                            "math[{idx}] has unresolved operand `{name}`"
                        )])
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let missing = std::cell::Cell::new(None);
            let resolve = |name: &str| match current.get(name).and_then(|&i| defs.get(i)) {
                Some(def) => def.key.to_string(),
                None => {
                    missing.set(Some(name.to_owned()));
                    String::new()
                }
            };
            let mut term = rewrite_node(
                op,
                &resolve,
                &mut |_| String::new(),
                &resolve,
                &BTreeMap::new(),
                "expression",
                &mut errors,
            );
            if let Some(name) = missing.take() {
                return Err(CompositionError::Invalid(vec![format!(
                    "math[{idx}] cannot resolve `{name}` during substitution"
                )]));
            }
            if algebraic
                && let TensorNode::Pointwise {
                    func: PointwiseOp::Add | PointwiseOp::Mul,
                    inputs,
                    ..
                } = &mut term
            {
                inputs.sort();
            }
            // The full structural key participates in equality. A digest alone
            // cannot establish that the two operations have the same attributes.
            let polynomial = if algebraic {
                polynomial(op, &operands, &defs, &shapes)
            } else {
                None
            };
            let expression = match &polynomial {
                Some(poly) => Term::Polynomial(poly.clone()),
                None => Term::Node(
                    serde_json::to_string(&term)
                        .map_err(|e| CompositionError::Invalid(vec![e.to_string()]))?,
                ),
            };
            let mut define = |name: &'a str, port| {
                let next = self.inputs.len() + self.expressions.len();
                let key = *self
                    .expressions
                    .entry((expression.clone(), port))
                    .or_insert(next);
                current.insert(name, defs.len());
                defs.push(Definition {
                    key,
                    name,
                    operands: operands.clone(),
                    node: Some(idx),
                    polynomial: polynomial.clone(),
                });
            };
            for (name, port) in op.output_ports() {
                define(name, Some(port));
            }
            if let TensorNode::CausalConv1d { state_inout, .. } = op {
                define(state_inout, None);
            }
        }
        if errors.is_empty() {
            Ok(Values {
                definitions: defs,
                current,
            })
        } else {
            Err(CompositionError::Invalid(errors))
        }
    }
}

impl Values<'_> {
    fn dependencies(
        &self,
        root: usize,
        origins: &[(usize, usize)],
    ) -> (BTreeSet<usize>, BTreeSet<&str>) {
        let mut seen = BTreeSet::new();
        let mut stages = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let value = &self.definitions[id];
            if let Some(idx) = value.node {
                if let Some(&(stage, _)) = origins.get(idx) {
                    stages.insert(stage);
                }
                pending.extend(&value.operands);
            } else {
                inputs.insert(value.name);
            }
        }
        (stages, inputs)
    }
}

pub(super) fn outputs(
    model: &OpSpec,
    actual: &OpSpec,
    origins: &[(usize, usize)],
    outputs: &[String],
) -> Result<BTreeMap<String, OutputComparison>, CompositionError> {
    let mut terms = Terms::default();
    let algebraic = model.numerics.mode == NumericsMode::ExactAlgebraic;
    let expected = terms.number(model, algebraic)?;
    let got = terms.number(actual, algebraic)?;
    let mut coverage = BTreeMap::new();
    let mut failures = Vec::new();
    for name in outputs {
        let (Some(&a), Some(&b)) = (
            expected.current.get(name.as_str()),
            got.current.get(name.as_str()),
        ) else {
            failures.push(format!("missing observable `{name}`"));
            continue;
        };
        let lhs = &expected.definitions[a];
        let rhs = &got.definitions[b];
        if lhs.node.is_none() || rhs.node.is_none() {
            failures.push(format!("observable `{name}` has no producing definition"));
            continue;
        }
        let (launches, actual_inputs) = got.dependencies(b, origins);
        let (_, expected_inputs) = expected.dependencies(a, &[]);
        let math_verdict = if lhs.key == rhs.key {
            Verdict::Pass
        } else if actual_inputs != expected_inputs {
            Verdict::Fail
        } else {
            // Structural inequality alone does not refute algebraic equivalence.
            Verdict::Inconclusive
        };
        coverage.insert(
            name.clone(),
            OutputComparison {
                math_verdict,
                launches,
                expected_inputs: expected_inputs.into_iter().map(str::to_owned).collect(),
                actual_inputs: actual_inputs.into_iter().map(str::to_owned).collect(),
            },
        );
    }
    if !failures.is_empty() {
        Err(CompositionError::Invalid(failures))
    } else if coverage.values().any(|o| o.math_verdict != Verdict::Pass) {
        Err(CompositionError::Outputs(coverage))
    } else {
        Ok(coverage)
    }
}
