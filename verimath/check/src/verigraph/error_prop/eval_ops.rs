//! Abstract evaluators for unary and binary expressions.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::discrete::*;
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
        (UnaryOp::Not, AbsVal::Bool(b)) => Some(AbsVal::Bool(negate(b))),
        (UnaryOp::ToReal, AbsVal::Int(ai)) => eval_abs_to_real(ai),
        (_, AbsVal::Real(r)) => {
            let out = real_unary(unary_op, r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(unary_op, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(unary_op, vc),
                        eval_unary(unary_op, vi),
                    );
                }
            }
            Some(AbsVal::Real(out))
        },
        _ => None,
    }
}

fn real_unary(op: UnaryOp, a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(op, vc),
                eval_unary(op, vi),
            ),
{
    match op {
        UnaryOp::Neg => abs_real_neg(a),
        UnaryOp::Abs => abs_real_abs(a),
        UnaryOp::Rsqrt => abs_real_rsqrt(a),
        UnaryOp::Exp => abs_real_exp(a),
        UnaryOp::Sin | UnaryOp::Cos => abs_real_trig(op, a),
        UnaryOp::Silu => abs_real_silu(a),
        UnaryOp::Tanh => abs_real_tanh(a),
        UnaryOp::Sigmoid => abs_real_sigmoid(a),
        UnaryOp::Sqrt => abs_real_sqrt(a),
        UnaryOp::Log => abs_real_log(a),
        _ => None,
    }
}

fn real_binary(op: BinaryOp, a: AbsReal, b: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> !(op is And || op is Or),
        out is Some ==> forall|xc: Value, xi: Value, yc: Value, yi: Value|
            abs_real_sound(a, xc, xi) && abs_real_sound(b, yc, yi) ==> abs_real_sound(
                out->Some_0,
                eval_binary(op, xc, yc),
                eval_binary(op, xi, yi),
            ),
{
    match op {
        BinaryOp::Add => abs_real_add(a, b),
        BinaryOp::Sub => abs_real_sub(a, b),
        BinaryOp::Mul => abs_real_mul(a, b),
        BinaryOp::Div => abs_real_div(a, b),
        BinaryOp::Min | BinaryOp::Max => Some(abs_real_minmax(op, a, b)),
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
    if matches!((binary_op, lv),
        (BinaryOp::And, AbsVal::Bool(AbsBool::ExactFalse))
        | (BinaryOp::Or, AbsVal::Bool(AbsBool::ExactTrue))) {
        return Some(lv);
    }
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
    match (lv, rv) {
        (AbsVal::Real(a), AbsVal::Real(b)) => {
            if matches!(binary_op, BinaryOp::Mul) && lhs.node == rhs.node && lhs.output
                == rhs.output {
                let out = abs_real_square(a)?;
                proof {
                    assert forall|vi: Value|
                        abs_val_ideal_sound(AbsVal::Real(a), vi) implies abs_val_ideal_sound(
                        AbsVal::Real(out),
                        eval_binary(binary_op, vi, vi),
                    ) by {
                        let vc = lemma_extract_abs_real_witness(a, vi);
                        lemma_witness_abs_real_ideal(
                            out,
                            eval_binary(binary_op, vc, vc),
                            eval_binary(binary_op, vi, vi),
                        );
                    }
                }
                return Some(AbsVal::Real(out));
            }
            let out = real_binary(binary_op, a, b)?;
            proof {
                assert forall|xi: Value, yi: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), xi) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        yi,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(binary_op, xi, yi),
                ) by {
                    let xc = lemma_extract_abs_real_witness(a, xi);
                    let yc = lemma_extract_abs_real_witness(b, yi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(binary_op, xc, yc),
                        eval_binary(binary_op, xi, yi),
                    );
                }
            }
            Some(AbsVal::Real(out))
        },
        (AbsVal::Bool(_), AbsVal::Bool(_)) | (AbsVal::Int(_), AbsVal::Int(_)) => discrete_pair(
            binary_op,
            lv,
            rv,
        ),
        _ => None,
    }
}

} // verus!
