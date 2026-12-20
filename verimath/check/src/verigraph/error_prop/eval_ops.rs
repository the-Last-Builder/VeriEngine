//! Abstract evaluators for unary and binary expressions.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::eval_leaf::*;
use super::eval_node::*;
use super::lemmas::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) fn eval_abs_unary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
    unary_op: UnaryOp,
    arg: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Unary { unary_op, arg }),
        before(arg, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        final(local_doms)@ == old(local_doms)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && inside(shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)), coords)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_sound(
                    res->Some_0,
                    eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &e),
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cinp.dims,
                        cinp.scalar_bits,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
        res is Some ==> forall|
            inp: InputState,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            li: Seq<Value>,
        |
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) && inside(
                shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)),
                coords,
            ) && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cdims = call_ideal_dims(graph, &inp, ci as int);
                let csc = call_ideal_scalars(graph, &inp, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_ideal_sound(
                    res->Some_0,
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
    decreases e.node, 0nat,
{
    let av = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        arg,
    )?;
    match (unary_op, av) {
        (UnaryOp::Neg, AbsVal::Real(r)) => {
            let out = abs_real_neg(r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(UnaryOp::Neg, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(UnaryOp::Neg, vc),
                        eval_unary(UnaryOp::Neg, vi),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (UnaryOp::Abs, AbsVal::Real(r)) => {
            let out = abs_real_abs(r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(UnaryOp::Abs, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(UnaryOp::Abs, vc),
                        eval_unary(UnaryOp::Abs, vi),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (UnaryOp::Rsqrt, AbsVal::Real(r)) => {
            let out = abs_real_rsqrt(r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(UnaryOp::Rsqrt, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(UnaryOp::Rsqrt, vc),
                        eval_unary(UnaryOp::Rsqrt, vi),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (UnaryOp::ToReal, AbsVal::Int(ai)) => eval_abs_to_real(ai),
        _ => None,
    }
}

pub(super) fn eval_abs_binary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Binary {
            binary_op,
            lhs,
            rhs,
        }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        final(local_doms)@ == old(local_doms)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && inside(shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)), coords)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_sound(
                    res->Some_0,
                    eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &e),
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cinp.dims,
                        cinp.scalar_bits,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
        res is Some ==> forall|
            inp: InputState,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            li: Seq<Value>,
        |
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) && inside(
                shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)),
                coords,
            ) && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cdims = call_ideal_dims(graph, &inp, ci as int);
                let csc = call_ideal_scalars(graph, &inp, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_ideal_sound(
                    res->Some_0,
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
    decreases e.node, 0nat,
{
    let lv = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        lhs,
    )?;
    let rv = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        rhs,
    )?;
    match (binary_op, lv, rv) {
        (BinaryOp::Add, AbsVal::Int(a), AbsVal::Int(b)) => {
            let lo = a.lo.checked_add(b.lo)?;
            let hi = a.hi.checked_add(b.hi)?;
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::Sub, AbsVal::Int(a), AbsVal::Int(b)) => {
            let lo = a.lo.checked_sub(b.hi)?;
            let hi = a.hi.checked_sub(b.lo)?;
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::Mul, AbsVal::Int(a), AbsVal::Int(b)) if a.lo >= 0 && b.lo >= 0 => {
            let lo = a.lo.checked_mul(b.lo)?;
            let hi = a.hi.checked_mul(b.hi)?;
            proof {
                assert forall|vx: Value, vy: Value|
                    abs_val_ideal_sound(AbsVal::Int(a), vx) && abs_val_ideal_sound(
                        AbsVal::Int(b),
                        vy,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Int(AbsInt { lo, hi }),
                    eval_binary(BinaryOp::Mul, vx, vy),
                ) by {
                    if let (Value::Int(x), Value::Int(y)) = (vx, vy) {
                        assert((a.lo as int) * (b.lo as int) <= x * y && x * y <= (a.hi as int) * (
                        b.hi as int)) by (nonlinear_arith)
                            requires
                                0 <= a.lo as int <= x <= a.hi as int,
                                0 <= b.lo as int <= y <= b.hi as int,
                        ;
                    }
                };
            }
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::FloorDiv, AbsVal::Int(a), AbsVal::Int(b)) if a.lo >= 0 && b.lo > 0 && b.lo
            <= b.hi => {
            let lo = a.lo / b.hi;
            let hi = a.hi / b.lo;
            proof {
                assert forall|vx: Value, vy: Value|
                    abs_val_ideal_sound(AbsVal::Int(a), vx) && abs_val_ideal_sound(
                        AbsVal::Int(b),
                        vy,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Int(AbsInt { lo, hi }),
                    eval_binary(BinaryOp::FloorDiv, vx, vy),
                ) by {
                    if let (Value::Int(x), Value::Int(y)) = (vx, vy) {
                        lemma_int_floor_div(x, y);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(a.lo as int, x, y);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(
                            a.lo as int,
                            y,
                            b.hi as int,
                        );
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(x, a.hi as int, y);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(
                            a.hi as int,
                            b.lo as int,
                            y,
                        );
                    }
                };
            }
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::Add, AbsVal::Real(a), AbsVal::Real(b)) => {
            let out = abs_real_add(a, b)?;
            proof {
                assert forall|vi1: Value, vi2: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        vi2,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(BinaryOp::Add, vi1, vi2),
                ) by {
                    let vc1 = lemma_extract_abs_real_witness(a, vi1);
                    let vc2 = lemma_extract_abs_real_witness(b, vi2);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(BinaryOp::Add, vc1, vc2),
                        eval_binary(BinaryOp::Add, vi1, vi2),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (BinaryOp::Sub, AbsVal::Real(a), AbsVal::Real(b)) => {
            let out = abs_real_sub(a, b)?;
            proof {
                assert forall|vi1: Value, vi2: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        vi2,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(BinaryOp::Sub, vi1, vi2),
                ) by {
                    let vc1 = lemma_extract_abs_real_witness(a, vi1);
                    let vc2 = lemma_extract_abs_real_witness(b, vi2);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(BinaryOp::Sub, vc1, vc2),
                        eval_binary(BinaryOp::Sub, vi1, vi2),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (BinaryOp::Mul, AbsVal::Real(a), AbsVal::Real(b)) => {
            if lhs.node == rhs.node && lhs.output == rhs.output {
                let out = abs_real_square(a)?;
                proof {
                    assert forall|vi: Value|
                        abs_val_ideal_sound(AbsVal::Real(a), vi) implies abs_val_ideal_sound(
                        AbsVal::Real(out),
                        eval_binary(BinaryOp::Mul, vi, vi),
                    ) by {
                        let vc = lemma_extract_abs_real_witness(a, vi);
                        lemma_witness_abs_real_ideal(
                            out,
                            eval_binary(BinaryOp::Mul, vc, vc),
                            eval_binary(BinaryOp::Mul, vi, vi),
                        );
                    };
                }
                Some(AbsVal::Real(out))
            } else {
                let out = abs_real_mul(a, b)?;
                proof {
                    assert forall|vi1: Value, vi2: Value|
                        abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                            AbsVal::Real(b),
                            vi2,
                        ) implies abs_val_ideal_sound(
                        AbsVal::Real(out),
                        eval_binary(BinaryOp::Mul, vi1, vi2),
                    ) by {
                        let vc1 = lemma_extract_abs_real_witness(a, vi1);
                        let vc2 = lemma_extract_abs_real_witness(b, vi2);
                        lemma_witness_abs_real_ideal(
                            out,
                            eval_binary(BinaryOp::Mul, vc1, vc2),
                            eval_binary(BinaryOp::Mul, vi1, vi2),
                        );
                    };
                }
                Some(AbsVal::Real(out))
            }
        },
        (BinaryOp::Div, AbsVal::Real(a), AbsVal::Real(b)) => {
            let out = abs_real_div_pos(a, b)?;
            proof {
                assert forall|vi1: Value, vi2: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        vi2,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(BinaryOp::Div, vi1, vi2),
                ) by {
                    let vc1 = lemma_extract_abs_real_witness(a, vi1);
                    let vc2 = lemma_extract_abs_real_witness(b, vi2);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(BinaryOp::Div, vc1, vc2),
                        eval_binary(BinaryOp::Div, vi1, vi2),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        _ => None,
    }
}

} // verus!
