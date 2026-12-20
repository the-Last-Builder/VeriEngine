//! Verified coordinate substitution across expression DAG nodes.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::extent::*;
use super::shift::*;
use super::subst_lemmas::*;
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

fn subst_coords_coord(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    axis: u32,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Coord { axis }),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
{
    let ghost orig = nodes@;
    let a = axis as usize;
    if a >= coord_repls.len() {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let repl = coord_repls[a];
    let out = shift_locals(ref_spec, nodes, repl, 0, extra_binders)?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            let empty = Seq::<Value>::empty();
            assert(empty + extra + locals_base =~= extra + locals_base);
            assert(empty + locals_base =~= locals_base);
            assert(eval_node(
                ref_spec,
                orig,
                &inp,
                outer_coords,
                locals_base,
                &coord_repls@[a as int],
            ) == Value::Int(p[a as int]));
        };
    }
    Ok(out)
}

fn subst_coords_unary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == op,
        operands_before(op, e.node as int),
        matches!(
            op,
            Expr::Read { .. }
                | Expr::Unary { .. }
                | Expr::Cast { .. }
                | Expr::Quantize { .. }
                | Expr::Decode { .. }
        ),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let child = match op {
        Expr::Read { index, .. } => index,
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => arg,
        Expr::Decode { bits, .. } => bits,
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let nc = subst_coords(ref_spec, nodes, child, coord_repls, extra_binders)?;
    let ghost pre = nodes@;
    let new_op = match op {
        Expr::Read { buf, .. } => Expr::Read { buf, index: nc },
        Expr::Unary { unary_op, .. } => Expr::Unary { unary_op, arg: nc },
        Expr::Cast { to, .. } => Expr::Cast { to, arg: nc },
        Expr::Quantize { to, .. } => Expr::Quantize { to, arg: nc },
        Expr::Decode { from, .. } => Expr::Decode { from, bits: nc },
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let out = push_node(nodes, new_op)?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            lemma_eval_node_prefix(
                ref_spec,
                pre,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nc,
            );
        };
    }
    Ok(out)
}

fn subst_coords_binary(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Binary { binary_op, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nl = subst_coords(ref_spec, nodes, lhs, coord_repls, extra_binders)?;
    let ghost mid = nodes@;
    let nr = subst_coords(ref_spec, nodes, rhs, coord_repls, extra_binders)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Binary { binary_op, lhs: nl, rhs: nr })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                mid,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    mid,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            lemma_eval_node_prefix(
                ref_spec,
                mid,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nl,
            );
            lemma_eval_node_prefix(
                ref_spec,
                pre,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nr,
            );
            lemma_eval_node_prefix(ref_spec, orig, mid, &inp, p, extra, rhs);
        };
    }
    Ok(out)
}

fn subst_coords_if(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    cond: ValueId,
    then_expr: ValueId,
    else_expr: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::If { cond, then_expr, else_expr }),
        before(cond, e.node as int),
        before(then_expr, e.node as int),
        before(else_expr, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nc = subst_coords(ref_spec, nodes, cond, coord_repls, extra_binders)?;
    let ghost n1 = nodes@;
    let nt = subst_coords(ref_spec, nodes, then_expr, coord_repls, extra_binders)?;
    let ghost n2 = nodes@;
    let ne = subst_coords(ref_spec, nodes, else_expr, coord_repls, extra_binders)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::If { cond: nc, then_expr: nt, else_expr: ne })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                n1,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) && eval_node(
                ref_spec,
                n2,
                &inp,
                outer_coords,
                locals_base,
                &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n1,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n2,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            lemma_eval_node_prefix(
                ref_spec,
                n1,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nc,
            );
            lemma_eval_node_prefix(
                ref_spec,
                n2,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nt,
            );
            lemma_eval_node_prefix(
                ref_spec,
                pre,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                ne,
            );
            lemma_eval_node_prefix(ref_spec, orig, n1, &inp, p, extra, then_expr);
            lemma_eval_node_prefix(ref_spec, orig, n2, &inp, p, extra, else_expr);
        };
    }
    Ok(out)
}

fn subst_coords_reduce(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    if extra_binders == u32::MAX {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let ghost orig = nodes@;
    let nlo = subst_coords(ref_spec, nodes, lo, coord_repls, extra_binders)?;
    let ghost n1 = nodes@;
    let nhi = subst_coords(ref_spec, nodes, hi, coord_repls, extra_binders)?;
    let ghost n2 = nodes@;
    let nbody = subst_coords(ref_spec, nodes, body, coord_repls, extra_binders + 1)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                n1,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) && eval_node(
                ref_spec,
                n2,
                &inp,
                outer_coords,
                locals_base,
                &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n1,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n2,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            assert(eval_node(ref_spec, n1, &inp, outer_coords, extra + locals_base, &nlo)
                == eval_node(ref_spec, orig, &inp, p, extra, &lo));
            assert(eval_node(ref_spec, n2, &inp, outer_coords, extra + locals_base, &nhi)
                == eval_node(ref_spec, n1, &inp, p, extra, &hi));
            assert forall|ex2: Seq<Value>| ex2.len() == extra.len() + 1 implies eval_node(
                ref_spec,
                pre,
                &inp,
                outer_coords,
                #[trigger] (ex2 + locals_base),
                &nbody,
            ) == eval_node(ref_spec, n2, &inp, p, ex2, &body) by {};
            lemma_subst_coords_reduce_pointwise(
                ref_spec,
                orig,
                n1,
                n2,
                pre,
                nodes@,
                coord_repls@,
                extra_binders,
                &inp,
                outer_coords,
                p,
                locals_base,
                extra,
                e,
                kind,
                lo,
                hi,
                body,
                nlo,
                nhi,
                nbody,
                out,
            );
        };
    }
    Ok(out)
}

fn subst_coords_let(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    value: ValueId,
    body: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        old(nodes)@[e.node as int] == (Expr::Let { value, body }),
        before(value, e.node as int),
        before(body, e.node as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 0nat,
{
    if extra_binders == u32::MAX {
        return Err(UnsupportedReason::ArithmeticOverflow);
    }
    let ghost orig = nodes@;
    let nv = subst_coords(ref_spec, nodes, value, coord_repls, extra_binders)?;
    let ghost n1 = nodes@;
    let nb = subst_coords(ref_spec, nodes, body, coord_repls, extra_binders + 1)?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Let { value: nv, body: nb })?;
    proof {
        assert forall|
            inp: InputState,
            outer_coords: Seq<int>,
            p: Seq<int>,
            locals_base: Seq<Value>,
            extra: Seq<Value>,
        |
            p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|k: int|
                0 <= k < p.len() ==> eval_node(
                    ref_spec,
                    orig,
                    &inp,
                    outer_coords,
                    locals_base,
                    #[trigger] &coord_repls@[k],
                ) == Value::Int(p[k])) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e) by {
            assert forall|k: int| 0 <= k < p.len() implies eval_node(
                ref_spec,
                n1,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls@[k],
            ) == Value::Int(p[k]) by {
                lemma_eval_node_prefix(
                    ref_spec,
                    orig,
                    n1,
                    &inp,
                    outer_coords,
                    locals_base,
                    coord_repls@[k],
                );
            };
            lemma_eval_node_prefix(
                ref_spec,
                n1,
                nodes@,
                &inp,
                outer_coords,
                extra + locals_base,
                nv,
            );
            let v = eval_node(ref_spec, orig, &inp, p, extra, &value);
            if value_valid(v) {
                let ex2 = seq![v] + extra;
                assert(ex2 + locals_base =~= seq![v] + (extra + locals_base));
                lemma_eval_node_prefix(
                    ref_spec,
                    pre,
                    nodes@,
                    &inp,
                    outer_coords,
                    ex2 + locals_base,
                    nb,
                );
                lemma_eval_node_prefix(ref_spec, orig, n1, &inp, p, ex2, body);
            }
        };
    }
    Ok(out)
}

/// Clone a closed reference-level expression `e` inside `nodes`, substituting every
/// `Coord { axis }` with `coord_repls[axis]` (shifted under `extra_binders` local binders).
pub(super) fn subst_coords(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    coord_repls: &Vec<ValueId>,
    extra_binders: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_ordered(old(nodes)@),
        before(e, old(nodes)@.len() as int),
        forall|a: int|
            0 <= a < coord_repls@.len() ==> before(
                #[trigger] coord_repls@[a],
                old(nodes)@.len() as int,
            ),
    ensures
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& subst_equiv(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                e,
                res->Ok_0,
                coord_repls@,
                extra_binders,
            )
        },
    decreases e.node, 1nat,
{
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Length { .. } => Ok(e),
        Expr::Coord { axis } => subst_coords_coord(
            ref_spec,
            nodes,
            e,
            axis,
            coord_repls,
            extra_binders,
        ),
        Expr::Local { depth } => {
            if depth >= extra_binders {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            proof {
                assert forall|
                    inp: InputState,
                    outer_coords: Seq<int>,
                    p: Seq<int>,
                    locals_base: Seq<Value>,
                    extra: Seq<Value>,
                |
                    #![trigger eval_node(ref_spec, nodes@, &inp, outer_coords, extra + locals_base, &e), eval_node(ref_spec, nodes@, &inp, p, extra, &e)]
                    p.len() == coord_repls@.len() && extra.len() == extra_binders as int && (forall|
                        k: int,
                    |
                        0 <= k < p.len() ==> eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            outer_coords,
                            locals_base,
                            #[trigger] &coord_repls@[k],
                        ) == Value::Int(p[k])) implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    outer_coords,
                    extra + locals_base,
                    &e,
                ) == eval_node(ref_spec, nodes@, &inp, p, extra, &e) by {
                    assert((extra + locals_base)[depth as int] == extra[depth as int]);
                };
            }
            Ok(e)
        },
        Expr::Read { .. }
        | Expr::Unary { .. }
        | Expr::Cast { .. }
        | Expr::Quantize { .. }
        | Expr::Decode { .. } => subst_coords_unary(
            ref_spec,
            nodes,
            e,
            op,
            coord_repls,
            extra_binders,
        ),
        Expr::Binary { binary_op, lhs, rhs } => subst_coords_binary(
            ref_spec,
            nodes,
            e,
            binary_op,
            lhs,
            rhs,
            coord_repls,
            extra_binders,
        ),
        Expr::If { cond, then_expr, else_expr } => subst_coords_if(
            ref_spec,
            nodes,
            e,
            cond,
            then_expr,
            else_expr,
            coord_repls,
            extra_binders,
        ),
        Expr::Reduce { kind, lo, hi, body } => subst_coords_reduce(
            ref_spec,
            nodes,
            e,
            kind,
            lo,
            hi,
            body,
            coord_repls,
            extra_binders,
        ),
        Expr::Let { value, body } => subst_coords_let(
            ref_spec,
            nodes,
            e,
            value,
            body,
            coord_repls,
            extra_binders,
        ),
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

} // verus!
