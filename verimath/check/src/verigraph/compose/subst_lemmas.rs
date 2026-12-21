//! Pointwise equivalence lemmas for coordinate substitution.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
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

pub(super) open spec fn subst_equiv(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    e: ValueId,
    out: ValueId,
    coord_repls: Seq<ValueId>,
    extra_binders: u32,
) -> bool {
    forall|
        inp: InputState,
        outer_coords: Seq<int>,
        p: Seq<int>,
        locals_base: Seq<Value>,
        extra: Seq<Value>,
    |
        p.len() == coord_repls.len() && extra.len() == extra_binders as int && (forall|a: int|
            0 <= a < p.len() ==> eval_node(
                ref_spec,
                orig,
                &inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls[a],
            ) == Value::Int(p[a])) ==> eval_node(
            ref_spec,
            cur,
            &inp,
            outer_coords,
            extra + locals_base,
            &out,
        ) == eval_node(ref_spec, orig, &inp, p, extra, &e)
}

proof fn lemma_subst_steps(
    ref_spec: &OpSpec,
    orig_nodes: Seq<Expr>,
    cur_nodes: Seq<Expr>,
    inp: &InputState,
    outer_coords: Seq<int>,
    p: Seq<int>,
    locals_base: Seq<Value>,
    extra: Seq<Value>,
    reduction: Option<ReduceKind>,
    orig_step: ValueId,
    new_step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        forall|ex2: Seq<Value>|
            ex2.len() == extra.len() + (match reduction {
                Some(_) => 1int,
                None => 2int,
            }) ==> eval_node(
                ref_spec,
                cur_nodes,
                inp,
                outer_coords,
                #[trigger] (ex2 + locals_base),
                &new_step,
            ) == eval_node(ref_spec, orig_nodes, inp, p, ex2, &orig_step),
    ensures
        eval_steps(
            ref_spec,
            cur_nodes,
            inp,
            outer_coords,
            extra + locals_base,
            reduction,
            new_step,
            i,
            hi,
            acc,
        ) == eval_steps(ref_spec, orig_nodes, inp, p, extra, reduction, orig_step, i, hi, acc),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let ex2 = match reduction {
            Some(_) => seq![Value::Int(i)] + extra,
            None => seq![Value::Int(i), acc] + extra,
        };
        assert(ex2 + locals_base =~= match reduction {
            Some(_) => seq![Value::Int(i)] + (extra + locals_base),
            None => seq![Value::Int(i), acc] + (extra + locals_base),
        });
        let term = eval_node(ref_spec, orig_nodes, inp, p, ex2, &orig_step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_subst_steps(
                    ref_spec,
                    orig_nodes,
                    cur_nodes,
                    inp,
                    outer_coords,
                    p,
                    locals_base,
                    extra,
                    reduction,
                    orig_step,
                    new_step,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

pub(super) proof fn lemma_subst_coords_reduce_pointwise(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    n1: Seq<Expr>,
    n2: Seq<Expr>,
    pre: Seq<Expr>,
    cur: Seq<Expr>,
    coord_repls: Seq<ValueId>,
    extra_binders: u32,
    inp: &InputState,
    outer_coords: Seq<int>,
    p: Seq<int>,
    locals_base: Seq<Value>,
    extra: Seq<Value>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
    nlo: ValueId,
    nhi: ValueId,
    nbody: ValueId,
    out: ValueId,
)
    requires
        graph_ordered(orig),
        graph_ordered(n1),
        graph_ordered(n2),
        graph_ordered(pre),
        graph_ordered(cur),
        orig.len() <= n1.len() <= n2.len() <= pre.len() <= cur.len(),
        forall|i: int| 0 <= i < orig.len() ==> #[trigger] n1[i] == orig[i],
        forall|i: int| 0 <= i < orig.len() ==> #[trigger] n2[i] == orig[i],
        forall|i: int| 0 <= i < n1.len() ==> #[trigger] cur[i] == n1[i],
        forall|i: int| 0 <= i < n2.len() ==> #[trigger] cur[i] == n2[i],
        forall|i: int| 0 <= i < pre.len() ==> #[trigger] cur[i] == pre[i],
        before(e, orig.len() as int),
        orig[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        before(nlo, n1.len() as int),
        before(nhi, n2.len() as int),
        before(nbody, pre.len() as int),
        before(out, cur.len() as int),
        cur[out.node as int] == (Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody }),
        p.len() == coord_repls.len(),
        extra.len() == extra_binders as int,
        forall|k: int|
            0 <= k < coord_repls.len() ==> before(#[trigger] coord_repls[k], orig.len() as int),
        forall|k: int|
            0 <= k < p.len() ==> eval_node(
                ref_spec,
                orig,
                inp,
                outer_coords,
                locals_base,
                #[trigger] &coord_repls[k],
            ) == Value::Int(p[k]),
        eval_node(ref_spec, n1, inp, outer_coords, extra + locals_base, &nlo) == eval_node(
            ref_spec,
            orig,
            inp,
            p,
            extra,
            &lo,
        ),
        eval_node(ref_spec, n2, inp, outer_coords, extra + locals_base, &nhi) == eval_node(
            ref_spec,
            n1,
            inp,
            p,
            extra,
            &hi,
        ),
        forall|ex2: Seq<Value>|
            ex2.len() == extra.len() + 1 ==> eval_node(
                ref_spec,
                pre,
                inp,
                outer_coords,
                #[trigger] (ex2 + locals_base),
                &nbody,
            ) == eval_node(ref_spec, n2, inp, p, ex2, &body),
    ensures
        eval_node(ref_spec, cur, inp, outer_coords, extra + locals_base, &out) == eval_node(
            ref_spec,
            orig,
            inp,
            p,
            extra,
            &e,
        ),
{
    lemma_eval_node_prefix(ref_spec, n1, cur, inp, outer_coords, extra + locals_base, nlo);
    lemma_eval_node_prefix(ref_spec, n2, cur, inp, outer_coords, extra + locals_base, nhi);
    lemma_eval_node_prefix(ref_spec, orig, n1, inp, p, extra, hi);
    assert forall|ex2: Seq<Value>| ex2.len() == extra.len() + 1 implies eval_node(
        ref_spec,
        cur,
        inp,
        outer_coords,
        #[trigger] (ex2 + locals_base),
        &nbody,
    ) == eval_node(ref_spec, orig, inp, p, ex2, &body) by {
        lemma_eval_node_prefix(ref_spec, pre, cur, inp, outer_coords, ex2 + locals_base, nbody);
        lemma_eval_node_prefix(ref_spec, orig, n2, inp, p, ex2, body);
    };
    match (
        eval_node(ref_spec, orig, inp, p, extra, &lo),
        eval_node(ref_spec, orig, inp, p, extra, &hi),
    ) {
        (Value::Int(l), Value::Int(h)) if l < h => {
            let ex_first = seq![Value::Int(l)] + extra;
            assert(ex_first + locals_base =~= seq![Value::Int(l)] + (extra + locals_base));
            let first = eval_node(ref_spec, orig, inp, p, ex_first, &body);
            if value_valid(first) && l + 1 < h {
                lemma_subst_steps(
                    ref_spec,
                    orig,
                    cur,
                    inp,
                    outer_coords,
                    p,
                    locals_base,
                    extra,
                    Some(kind),
                    body,
                    nbody,
                    l + 1,
                    h,
                    first,
                );
            }
        },
        _ => {},
    }
}

} // verus!
