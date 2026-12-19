//! Verified De Bruijn lifting for local variable bindings.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::extent::*;
use super::types::*;
use crate::model_proofs::number as number_proofs;
use crate::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn shifted_equiv(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    e: ValueId,
    out: ValueId,
    cutoff: u32,
    shift: u32,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, inner: Seq<Value>, mid: Seq<Value>, outer: Seq<Value>|

        inner.len() == cutoff as int && mid.len() == shift as int ==> eval_node(
            ref_spec,
            cur,
            &inp,
            coords,
            inner + mid + outer,
            &out,
        ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e)
}

fn shift_locals_local(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    depth: u32,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Local { depth }),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
{
    let ghost orig = nodes@;
    if depth < cutoff {
        proof {
            assert forall|
                inp: InputState,
                coords: Seq<int>,
                inner: Seq<Value>,
                mid: Seq<Value>,
                outer: Seq<Value>,
            |
                inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                inner + mid + outer,
                &e,
            ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
                assert((inner + mid + outer)[depth as int] == (inner + outer)[depth as int]);
            };
        }
        return Ok(e);
    }
    if depth as u64 + shift as u64 > u32::MAX as u64 {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let out = push_node(nodes, Expr::Local { depth: depth + shift })?;
    proof {
        assert forall|
            inp: InputState,
            coords: Seq<int>,
            inner: Seq<Value>,
            mid: Seq<Value>,
            outer: Seq<Value>,
        |
            inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            inner + mid + outer,
            &out,
        ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
            let d = depth as int;
            let sh = shift as int;
            assert((inner + mid + outer).len() == inner.len() + sh + outer.len());
            assert((inner + outer).len() == inner.len() + outer.len());
            if d < (inner + outer).len() {
                assert((inner + mid + outer)[d + sh] == outer[d - inner.len()]);
                assert((inner + outer)[d] == outer[d - inner.len()]);
            }
        };
    }
    Ok(out)
}

fn shift_locals_unary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == op,
        operands_before(op, e.node as int),
        matches!(op, Expr::Read { .. } | Expr::Unary { .. }),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    match op {
        Expr::Read { buf, index } => {
            let ni = shift_locals(ref_spec, nodes, index, cutoff, shift)?;
            let ghost pre = nodes@;
            let out = push_node(nodes, Expr::Read { buf, index: ni })?;
            proof {
                assert forall|
                    inp: InputState,
                    coords: Seq<int>,
                    inner: Seq<Value>,
                    mid: Seq<Value>,
                    outer: Seq<Value>,
                |
                    inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    inner + mid + outer,
                    &out,
                ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
                    lemma_eval_node_prefix(
                        ref_spec,
                        pre,
                        nodes@,
                        &inp,
                        coords,
                        inner + mid + outer,
                        ni,
                    );
                };
            }
            Ok(out)
        },
        Expr::Unary { unary_op, arg } => {
            let na = shift_locals(ref_spec, nodes, arg, cutoff, shift)?;
            let ghost pre = nodes@;
            let out = push_node(nodes, Expr::Unary { unary_op, arg: na })?;
            proof {
                assert forall|
                    inp: InputState,
                    coords: Seq<int>,
                    inner: Seq<Value>,
                    mid: Seq<Value>,
                    outer: Seq<Value>,
                |
                    inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    inner + mid + outer,
                    &out,
                ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
                    lemma_eval_node_prefix(
                        ref_spec,
                        pre,
                        nodes@,
                        &inp,
                        coords,
                        inner + mid + outer,
                        na,
                    );
                };
            }
            Ok(out)
        },
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

fn shift_locals_binary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Binary { binary_op, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nl = shift_locals(ref_spec, nodes, lhs, cutoff, shift)?;
    let ghost mid_n = nodes@;
    let nr = shift_locals(ref_spec, nodes, rhs, cutoff, shift)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Binary { binary_op, lhs: nl, rhs: nr })?;
    proof {
        assert forall|
            inp: InputState,
            coords: Seq<int>,
            inner: Seq<Value>,
            mid: Seq<Value>,
            outer: Seq<Value>,
        |
            inner.len() == cutoff as int && mid.len() == shift as int implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            inner + mid + outer,
            &out,
        ) == eval_node(ref_spec, orig, &inp, coords, inner + outer, &e) by {
            lemma_eval_node_prefix(ref_spec, mid_n, nodes@, &inp, coords, inner + mid + outer, nl);
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, inner + mid + outer, nr);
            lemma_eval_node_prefix(ref_spec, orig, mid_n, &inp, coords, inner + outer, rhs);
        };
    }
    Ok(out)
}

/// Shift free `Local { depth }` variables (`depth >= cutoff`) by `+shift`.
pub(super) fn shift_locals(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    cutoff: u32,
    shift: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& shifted_equiv(ref_spec, old(nodes)@, final(nodes)@, e, res->Ok_0, cutoff, shift)
        },
    decreases e.node, 1nat,
{
    if shift == 0 {
        proof {
            assert forall|
                inp: InputState,
                coords: Seq<int>,
                inner: Seq<Value>,
                mid: Seq<Value>,
                outer: Seq<Value>,
            |
                inner.len() == cutoff as int && mid.len() == 0 implies eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                inner + mid + outer,
                &e,
            ) == eval_node(ref_spec, nodes@, &inp, coords, inner + outer, &e) by {
                assert(inner + mid + outer =~= inner + outer);
            };
        }
        return Ok(e);
    }
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Length { .. } => Ok(e),
        Expr::Local { depth } => shift_locals_local(ref_spec, nodes, e, depth, cutoff, shift),
        Expr::Read { .. } | Expr::Unary { .. } => shift_locals_unary(
            ref_spec,
            nodes,
            e,
            op,
            cutoff,
            shift,
        ),
        Expr::Binary { binary_op, lhs, rhs } => shift_locals_binary(
            ref_spec,
            nodes,
            e,
            binary_op,
            lhs,
            rhs,
            cutoff,
            shift,
        ),
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

} // verus!
