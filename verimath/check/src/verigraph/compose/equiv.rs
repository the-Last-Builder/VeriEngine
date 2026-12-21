//! Verified symbolic equivalence checking and exact dependency-diff extraction.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::decode_domain::*;
use super::equiv_lemmas::*;
use super::extent::*;
use super::index_equiv::*;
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

fn check_read_index_flat_equiv(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    b: u32,
    i1: ValueId,
    i2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        before(i1, e1.node as int),
        before(i2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, i1, i2),
    decreases e1.node, e2.node, 0nat,
{
    if (b as usize) >= ref_spec.domain.buffers.len() || ref_spec.domain.dims.len()
        > u32::MAX as usize {
        return false;
    }
    let nu = non_unit_extents(&ref_spec.domain.buffers[b as usize].shape);
    if nu.len() < 2 || !check_shape_positive_dims(&ref_spec.domain.dims, &nu) {
        return false;
    }
    proof {
        assert(slice_extents_positive(ref_spec.domain.dims@, nu@, 0, nu@.len() as int)) by {
            assert forall|dim_env: spec_fn(u32) -> int, k: int|
                dim_env_valid(ref_spec.domain.dims@, dim_env) && 0 <= k
                    < nu@.len() implies #[trigger] extent(nu@[k], dim_env) > 0 by {
                assert(positive(shape(nu@, dim_env)));
                assert(shape(nu@, dim_env)[k] == extent(nu@[k], dim_env));
            };
        };
    }
    let Some(c1) = decode_flat_index_slice(ref_spec, n1, i1, &nu, 0, nu.len()) else {
        return false;
    };
    let Some(c2) = decode_flat_index_slice(ref_spec, n2, i2, &nu, 0, nu.len()) else {
        return false;
    };
    let mut k = 0;
    while k < nu.len()
        invariant
            well_formed(ref_spec),
            graph_ordered(n1@),
            graph_ordered(n2@),
            before(e1, n1@.len() as int),
            before(e2, n2@.len() as int),
            before(i1, e1.node as int),
            before(i2, e2.node as int),
            k <= nu@.len(),
            c1@.len() == nu@.len(),
            c2@.len() == nu@.len(),
            flat_index_decoded(ref_spec, n1@, i1, nu@, 0, nu@.len() as int, c1@),
            flat_index_decoded(ref_spec, n2@, i2, nu@, 0, nu@.len() as int, c2@),
            forall|j: int|
                0 <= j < k ==> exprs_sem_equiv(ref_spec, n1@, n2@, #[trigger] c1@[j], c2@[j]),
        decreases nu@.len() - k,
    {
        assert(before(c1@[k as int], e1.node as int));
        assert(before(c2@[k as int], e2.node as int));
        if !check_expr_equiv(ref_spec, n1, n2, c1[k], c2[k]) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(exprs_sem_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) implies eval_node(ref_spec, n1@, &inp, coords, locals, &i1)
            == eval_node(ref_spec, n2@, &inp, coords, locals, &i2) by {
            let v1 = eval_coords_vals(ref_spec, n1@, &inp, coords, locals, c1@);
            let v2 = eval_coords_vals(ref_spec, n2@, &inp, coords, locals, c2@);
            assert(v1 =~= v2) by {
                assert forall|j: int| 0 <= j < v1.len() implies v1[j] == v2[j] by {
                    assert(exprs_sem_equiv(ref_spec, n1@, n2@, c1@[j], c2@[j]));
                };
            };
        };
    }
    true
}

fn check_expr_equiv_unary(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    op1: Expr,
    op2: Expr,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == op1,
        n2@[e2.node as int] == op2,
        operands_before(op1, e1.node as int),
        operands_before(op2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 1nat,
{
    let eq = match (op1, op2) {
        (Expr::Read { buf: b1, index: i1 }, Expr::Read { buf: b2, index: i2 }) => {
            b1 == b2 && (check_expr_equiv(ref_spec, n1, n2, i1, i2) || check_read_index_flat_equiv(
                ref_spec,
                n1,
                n2,
                e1,
                e2,
                b1,
                i1,
                i2,
            ))
        },
        (Expr::Unary { unary_op: u1, arg: a1 }, Expr::Unary { unary_op: u2, arg: a2 }) => {
            unary_op_eq(u1, u2) && check_expr_equiv(ref_spec, n1, n2, a1, a2)
        },
        (Expr::Cast { to: t1, arg: a1 }, Expr::Cast { to: t2, arg: a2 }) => {
            storage_eq(t1, t2) && check_expr_equiv(ref_spec, n1, n2, a1, a2)
        },
        (Expr::Quantize { to: t1, arg: a1 }, Expr::Quantize { to: t2, arg: a2 }) => {
            storage_eq(t1, t2) && check_expr_equiv(ref_spec, n1, n2, a1, a2)
        },
        (Expr::Decode { from: f1, bits: b1 }, Expr::Decode { from: f2, bits: b2 }) => {
            storage_eq(f1, f2) && check_expr_equiv(ref_spec, n1, n2, b1, b2)
        },
        _ => false,
    };
    proof {
        if eq {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (op1, op2) {
                    (Expr::Read { index: i1, .. }, Expr::Read { index: i2, .. }) => {
                        assert(eval_node(ref_spec, n1@, &inp, coords, locals, &i1) == eval_node(
                            ref_spec,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            &i2,
                        ));
                    },
                    (Expr::Unary { arg: a1, .. }, Expr::Unary { arg: a2, .. })
                    | (Expr::Cast { arg: a1, .. }, Expr::Cast { arg: a2, .. })
                    | (Expr::Quantize { arg: a1, .. }, Expr::Quantize { arg: a2, .. }) => {
                        assert(eval_node(ref_spec, n1@, &inp, coords, locals, &a1) == eval_node(
                            ref_spec,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            &a2,
                        ));
                    },
                    (Expr::Decode { bits: b1, .. }, Expr::Decode { bits: b2, .. }) => {
                        assert(eval_node(ref_spec, n1@, &inp, coords, locals, &b1) == eval_node(
                            ref_spec,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            &b2,
                        ));
                    },
                    _ => {},
                }
            };
        }
    }
    eq
}

fn check_expr_equiv_if(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    c1: ValueId,
    t1: ValueId,
    f1: ValueId,
    c2: ValueId,
    t2: ValueId,
    f2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::If { cond: c1, then_expr: t1, else_expr: f1 }),
        n2@[e2.node as int] == (Expr::If { cond: c2, then_expr: t2, else_expr: f2 }),
        before(c1, e1.node as int),
        before(t1, e1.node as int),
        before(f1, e1.node as int),
        before(c2, e2.node as int),
        before(t2, e2.node as int),
        before(f2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if check_expr_equiv(ref_spec, n1, n2, c1, c2) && check_expr_equiv(ref_spec, n1, n2, t1, t2)
        && check_expr_equiv(ref_spec, n1, n2, f1, f2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &c1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &c2,
                ));
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &t1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &t2,
                ));
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &f1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &f2,
                ));
            };
        }
        true
    } else {
        false
    }
}

fn check_expr_equiv_binary(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    o1: BinaryOp,
    l1: ValueId,
    r1: ValueId,
    o2: BinaryOp,
    l2: ValueId,
    r2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::Binary { binary_op: o1, lhs: l1, rhs: r1 }),
        n2@[e2.node as int] == (Expr::Binary { binary_op: o2, lhs: l2, rhs: r2 }),
        before(l1, e1.node as int),
        before(r1, e1.node as int),
        before(l2, e2.node as int),
        before(r2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if !binary_op_eq(o1, o2) {
        return false;
    }
    if check_expr_equiv(ref_spec, n1, n2, l1, l2) && check_expr_equiv(ref_spec, n1, n2, r1, r2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &l1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &l2,
                ));
                assert(eval_node(ref_spec, n1@, &inp, coords, locals, &r1) == eval_node(
                    ref_spec,
                    n2@,
                    &inp,
                    coords,
                    locals,
                    &r2,
                ));
            };
        }
        return true;
    }
    if matches!(o1, BinaryOp::Add | BinaryOp::Mul) && check_expr_equiv(ref_spec, n1, n2, l1, r2)
        && check_expr_equiv(ref_spec, n1, n2, r1, l2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                let vl = eval_node(ref_spec, n1@, &inp, coords, locals, &l1);
                let vr = eval_node(ref_spec, n1@, &inp, coords, locals, &r1);
                assert(vl == eval_node(ref_spec, n2@, &inp, coords, locals, &r2));
                assert(vr == eval_node(ref_spec, n2@, &inp, coords, locals, &l2));
                lemma_eval_binary_comm(o1, vl, vr);
            };
        }
        return true;
    }
    false
}

fn check_expr_equiv_reduce(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    k1: ReduceKind,
    lo1: ValueId,
    hi1: ValueId,
    b1: ValueId,
    k2: ReduceKind,
    lo2: ValueId,
    hi2: ValueId,
    b2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::Reduce { kind: k1, lo: lo1, hi: hi1, body: b1 }),
        n2@[e2.node as int] == (Expr::Reduce { kind: k2, lo: lo2, hi: hi2, body: b2 }),
        before(lo1, e1.node as int),
        before(hi1, e1.node as int),
        before(b1, e1.node as int),
        before(lo2, e2.node as int),
        before(hi2, e2.node as int),
        before(b2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if reduce_kind_eq(k1, k2) && check_expr_equiv(ref_spec, n1, n2, lo1, lo2) && check_expr_equiv(
        ref_spec,
        n1,
        n2,
        hi1,
        hi2,
    ) && check_expr_equiv(ref_spec, n1, n2, b1, b2) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (
                    eval_node(ref_spec, n1@, &inp, coords, locals, &lo1),
                    eval_node(ref_spec, n1@, &inp, coords, locals, &hi1),
                ) {
                    (Value::Int(l), Value::Int(h)) if l < h => {
                        let first = eval_node(
                            ref_spec,
                            n1@,
                            &inp,
                            coords,
                            seq![Value::Int(l)] + locals,
                            &b1,
                        );
                        if value_valid(first) && l + 1 < h {
                            lemma_equiv_steps(
                                ref_spec,
                                n1@,
                                n2@,
                                &inp,
                                coords,
                                locals,
                                Some(k1),
                                b1,
                                b2,
                                l + 1,
                                h,
                                first,
                            );
                        }
                    },
                    _ => {},
                }
            };
        }
        true
    } else {
        false
    }
}

fn check_expr_equiv_fold(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    i1: ValueId,
    lo1: ValueId,
    hi1: ValueId,
    s1: ValueId,
    i2: ValueId,
    lo2: ValueId,
    hi2: ValueId,
    s2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == (Expr::Fold { init: i1, lo: lo1, hi: hi1, step: s1 }),
        n2@[e2.node as int] == (Expr::Fold { init: i2, lo: lo2, hi: hi2, step: s2 }),
        before(i1, e1.node as int),
        before(lo1, e1.node as int),
        before(hi1, e1.node as int),
        before(s1, e1.node as int),
        before(i2, e2.node as int),
        before(lo2, e2.node as int),
        before(hi2, e2.node as int),
        before(s2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    if check_expr_equiv(ref_spec, n1, n2, i1, i2) && check_expr_equiv(ref_spec, n1, n2, lo1, lo2)
        && check_expr_equiv(ref_spec, n1, n2, hi1, hi2) && check_expr_equiv(
        ref_spec,
        n1,
        n2,
        s1,
        s2,
    ) {
        proof {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (
                    eval_node(ref_spec, n1@, &inp, coords, locals, &i1),
                    eval_node(ref_spec, n1@, &inp, coords, locals, &lo1),
                    eval_node(ref_spec, n1@, &inp, coords, locals, &hi1),
                ) {
                    (v, Value::Int(l), Value::Int(h)) if value_valid(v) && l < h => {
                        lemma_equiv_steps(
                            ref_spec,
                            n1@,
                            n2@,
                            &inp,
                            coords,
                            locals,
                            None,
                            s1,
                            s2,
                            l,
                            h,
                            v,
                        );
                    },
                    _ => {},
                }
            };
        }
        true
    } else {
        false
    }
}

fn check_expr_equiv_let_at(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    op1: Expr,
    op2: Expr,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == op1,
        n2@[e2.node as int] == op2,
        operands_before(op1, e1.node as int),
        operands_before(op2, e2.node as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 0nat,
{
    let eq = match (op1, op2) {
        (Expr::Let { value: v1, body: b1 }, Expr::Let { value: v2, body: b2 }) => {
            check_expr_equiv(ref_spec, n1, n2, v1, v2) && check_expr_equiv(ref_spec, n1, n2, b1, b2)
        },
        (
            Expr::At { value: v1, extent: x1, index: i1 },
            Expr::At { value: v2, extent: x2, index: i2 },
        ) => {
            x1 == x2 && check_expr_equiv(ref_spec, n1, n2, v1, v2) && check_expr_equiv(
                ref_spec,
                n1,
                n2,
                i1,
                i2,
            )
        },
        _ => false,
    };
    proof {
        if eq {
            reveal(exprs_sem_equiv);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) implies eval_node(
                ref_spec,
                n1@,
                &inp,
                coords,
                locals,
                &e1,
            ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                match (op1, op2) {
                    (Expr::Let { value: v1, body: b1 }, Expr::Let { value: v2, body: b2 }) => {
                        let v = eval_node(ref_spec, n1@, &inp, coords, locals, &v1);
                        assert(v == eval_node(ref_spec, n2@, &inp, coords, locals, &v2));
                        if value_valid(v) {
                            let fr = seq![v] + locals;
                            assert(eval_node(ref_spec, n1@, &inp, coords, fr, &b1) == eval_node(
                                ref_spec,
                                n2@,
                                &inp,
                                coords,
                                fr,
                                &b2,
                            ));
                        }
                    },
                    (
                        Expr::At { value: v1, extent: x1, index: i1 },
                        Expr::At { value: v2, extent: _x2, index: i2 },
                    ) => {
                        let idx = eval_node(ref_spec, n1@, &inp, coords, locals, &i1);
                        assert(idx == eval_node(ref_spec, n2@, &inp, coords, locals, &i2));
                        if let Value::Int(i) = idx {
                            if 0 <= i < x1 {
                                assert(eval_node(ref_spec, n1@, &inp, seq![i], locals, &v1)
                                    == eval_node(ref_spec, n2@, &inp, seq![i], locals, &v2));
                            }
                        }
                    },
                    _ => {},
                }
            };
        }
    }
    eq
}

/// Verified exact semantic equivalence checker between two reference-domain expressions.
pub(crate) fn check_expr_equiv(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
    decreases e1.node, e2.node, 2nat,
{
    let op1 = n1[e1.node as usize];
    let op2 = n2[e2.node as usize];
    assert(operands_before(op1, e1.node as int));
    assert(operands_before(op2, e2.node as int));
    match (op1, op2) {
        (Expr::Read { .. }, Expr::Read { .. })
        | (Expr::Unary { .. }, Expr::Unary { .. })
        | (Expr::Cast { .. }, Expr::Cast { .. })
        | (Expr::Quantize { .. }, Expr::Quantize { .. })
        | (Expr::Decode { .. }, Expr::Decode { .. }) => check_expr_equiv_unary(
            ref_spec,
            n1,
            n2,
            e1,
            e2,
            op1,
            op2,
        ),
        (
            Expr::Binary { binary_op: o1, lhs: l1, rhs: r1 },
            Expr::Binary { binary_op: o2, lhs: l2, rhs: r2 },
        ) => check_expr_equiv_binary(ref_spec, n1, n2, e1, e2, o1, l1, r1, o2, l2, r2),
        (
            Expr::If { cond: c1, then_expr: t1, else_expr: f1 },
            Expr::If { cond: c2, then_expr: t2, else_expr: f2 },
        ) => check_expr_equiv_if(ref_spec, n1, n2, e1, e2, c1, t1, f1, c2, t2, f2),
        (
            Expr::Reduce { kind: k1, lo: lo1, hi: hi1, body: b1 },
            Expr::Reduce { kind: k2, lo: lo2, hi: hi2, body: b2 },
        ) => check_expr_equiv_reduce(ref_spec, n1, n2, e1, e2, k1, lo1, hi1, b1, k2, lo2, hi2, b2),
        (
            Expr::Fold { init: i1, lo: lo1, hi: hi1, step: s1 },
            Expr::Fold { init: i2, lo: lo2, hi: hi2, step: s2 },
        ) => check_expr_equiv_fold(ref_spec, n1, n2, e1, e2, i1, lo1, hi1, s1, i2, lo2, hi2, s2),
        (Expr::Let { .. }, Expr::Let { .. }) | (Expr::At { .. }, Expr::At { .. }) => {
            check_expr_equiv_let_at(ref_spec, n1, n2, e1, e2, op1, op2)
        },
        _ => {
            if check_expr_equiv_leaf(ref_spec, n1, n2, e1, e2, op1, op2) {
                return true;
            }
            if ref_spec.domain.dims.len() <= u32::MAX as usize {
                if let Expr::Length { buf, axis } = op1 {
                    let b = buf as usize;
                    let a = axis as usize;
                    if b < ref_spec.domain.buffers.len() && a
                        < ref_spec.domain.buffers[b].shape.len() && expr_matches_extent(
                        ref_spec,
                        n2,
                        e2,
                        &ref_spec.domain.buffers[b].shape[a],
                    ) {
                        proof {
                            reveal(exprs_sem_equiv);
                        }
                        return true;
                    }
                }
                if let Expr::Length { buf, axis } = op2 {
                    let b = buf as usize;
                    let a = axis as usize;
                    if b < ref_spec.domain.buffers.len() && a
                        < ref_spec.domain.buffers[b].shape.len() && expr_matches_extent(
                        ref_spec,
                        n1,
                        e1,
                        &ref_spec.domain.buffers[b].shape[a],
                    ) {
                        proof {
                            reveal(exprs_sem_equiv);
                        }
                        return true;
                    }
                }
            }
            false
        },
    }
}

/// Extract the first structural dependency mismatch between reference expression `e1`
/// and candidate inlined expression `e2`.
pub(crate) fn find_dependency_diff(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
) -> (diff: DependencyDiff)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
    decreases e1.node, e2.node,
{
    let op1 = n1[e1.node as usize];
    let op2 = n2[e2.node as usize];
    assert(operands_before(op1, e1.node as int));
    assert(operands_before(op2, e2.node as int));
    match (op1, op2) {
        (Expr::Read { buf: b1, index: i1 }, Expr::Read { buf: b2, index: i2 }) => {
            if b1 != b2 {
                DependencyDiff::WrongBufferRead { expected_buf: b1, actual_buf: b2 }
            } else {
                find_dependency_diff(ref_spec, n1, n2, i1, i2)
            }
        },
        (Expr::Scalar { id: s1 }, Expr::Scalar { id: s2 }) => {
            if s1 != s2 {
                DependencyDiff::WrongScalarRead { expected_scalar: s1, actual_scalar: s2 }
            } else {
                DependencyDiff::ExprMismatch
            }
        },
        (Expr::Coord { axis: a1 }, Expr::Coord { axis: a2 }) => {
            if a1 != a2 {
                DependencyDiff::WrongCoordAxis { expected_axis: a1, actual_axis: a2 }
            } else {
                DependencyDiff::ExprMismatch
            }
        },
        (
            Expr::Unary { unary_op: u1, arg: a1 },
            Expr::Unary { unary_op: u2, arg: a2 },
        ) if unary_op_eq(u1, u2) => find_dependency_diff(ref_spec, n1, n2, a1, a2),
        (
            Expr::Binary { binary_op: o1, lhs: l1, rhs: r1 },
            Expr::Binary { binary_op: o2, lhs: l2, rhs: r2 },
        ) if binary_op_eq(o1, o2) => {
            if check_expr_equiv(ref_spec, n1, n2, l1, l2) {
                find_dependency_diff(ref_spec, n1, n2, r1, r2)
            } else if check_expr_equiv(ref_spec, n1, n2, r1, r2) {
                find_dependency_diff(ref_spec, n1, n2, l1, l2)
            } else if matches!(o1, BinaryOp::Add | BinaryOp::Mul) && check_expr_equiv(
                ref_spec,
                n1,
                n2,
                l1,
                r2,
            ) {
                find_dependency_diff(ref_spec, n1, n2, r1, l2)
            } else if matches!(o1, BinaryOp::Add | BinaryOp::Mul) && check_expr_equiv(
                ref_spec,
                n1,
                n2,
                r1,
                l2,
            ) {
                find_dependency_diff(ref_spec, n1, n2, l1, r2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, l1, l2)
            }
        },
        (
            Expr::Reduce { kind: k1, lo: lo1, hi: hi1, body: b1 },
            Expr::Reduce { kind: k2, lo: lo2, hi: hi2, body: b2 },
        ) if reduce_kind_eq(k1, k2) => {
            if !check_expr_equiv(ref_spec, n1, n2, lo1, lo2) {
                find_dependency_diff(ref_spec, n1, n2, lo1, lo2)
            } else if !check_expr_equiv(ref_spec, n1, n2, hi1, hi2) {
                find_dependency_diff(ref_spec, n1, n2, hi1, hi2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, b1, b2)
            }
        },
        (Expr::Let { value: v1, body: b1 }, Expr::Let { value: v2, body: b2 }) => {
            if !check_expr_equiv(ref_spec, n1, n2, v1, v2) {
                find_dependency_diff(ref_spec, n1, n2, v1, v2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, b1, b2)
            }
        },
        (
            Expr::If { cond: c1, then_expr: t1, else_expr: f1 },
            Expr::If { cond: c2, then_expr: t2, else_expr: f2 },
        ) => {
            if !check_expr_equiv(ref_spec, n1, n2, c1, c2) {
                find_dependency_diff(ref_spec, n1, n2, c1, c2)
            } else if !check_expr_equiv(ref_spec, n1, n2, t1, t2) {
                find_dependency_diff(ref_spec, n1, n2, t1, t2)
            } else {
                find_dependency_diff(ref_spec, n1, n2, f1, f2)
            }
        },
        _ => DependencyDiff::ExprMismatch,
    }
}

} // verus!
