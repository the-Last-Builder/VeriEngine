//! Recursive abstract evaluator dispatch over expression DAG nodes.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::bounds::*;
use super::eval_leaf::*;
use super::eval_ops::*;
use super::eval_read::*;
use super::eval_reduce::*;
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

pub(super) fn eval_abs_node(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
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
    decreases e.node, 1nat,
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    let op = call.spec.math.nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { bool_val } => Some(AbsVal::Bool(super::discrete::boolean(bool_val))),
        Expr::IntLit { int_val } => {
            let v = int_val as i128;
            Some(AbsVal::Int(AbsInt { lo: v, hi: v }))
        },
        Expr::RealLit { real_val } => {
            let ar = abs_real_point(real_val)?;
            proof {
                let v = Value::Real(exact(real_dy(real_val)));
                lemma_witness_abs_real_ideal(ar, v, v);
            }
            Some(AbsVal::Real(ar))
        },
        Expr::Dim { id } => {
            let d = id as usize;
            if d < call.spec.domain.dims.len() {
                let b = call.spec.domain.dims[d];
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                        let v = call_ideal_dims(graph, &inp, ci as int)(id);
                        b.min as int <= v && v <= b.max as int
                    } by {
                        lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
                        let di = id as int;
                        assert(di as u32 == id);
                    };
                }
                Some(AbsVal::Int(AbsInt { lo: b.min as i128, hi: b.max as i128 }))
            } else {
                None
            }
        },
        Expr::Coord { axis } => {
            let a = axis as usize;
            if a < coord_bounds.len() {
                Some(AbsVal::Int(coord_bounds[a]))
            } else {
                None
            }
        },
        Expr::Local { depth } => {
            let d = depth as usize;
            if d < abs_locals.len() {
                let av = abs_locals[abs_locals.len() - 1 - d];
                proof {
                    assert forall|lc: Seq<Value>, li: Seq<Value>|
                        abs_locals_sound(abs_locals@, lc, li) implies abs_val_sound(
                        av,
                        lc[d as int],
                        li[d as int],
                    ) by {
                        assert(abs_locals@[abs_locals@.len() - 1 - (d as int)] == av);
                    };
                    assert forall|li: Seq<Value>|
                        abs_locals_ideal_sound(abs_locals@, li) implies abs_val_ideal_sound(
                        av,
                        li[d as int],
                    ) by {
                        assert(abs_locals@[abs_locals@.len() - 1 - (d as int)] == av);
                    };
                }
                Some(av)
            } else {
                None
            }
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < call.spec.domain.buffers.len() && a < call.spec.domain.buffers[b].shape.len() {
                let (lo, hi) = eval_extent_bounds(
                    &call.spec.domain.dims,
                    &call.spec.domain.buffers[b].shape[a],
                )?;
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                        let cdims = call_ideal_dims(graph, &inp, ci as int);
                        let sh = shape(call.spec.domain.buffers@[b as int].shape@, cdims);
                        lo as int <= sh[a as int] && sh[a as int] <= hi as int
                    } by {
                        lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
                    };
                }
                Some(AbsVal::Int(AbsInt { lo: lo as i128, hi: hi as i128 }))
            } else {
                None
            }
        },
        Expr::Scalar { id } => eval_abs_scalar(ref_spec, graph, ci, id),
        Expr::Read { buf, index } => eval_abs_read(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            e,
            buf,
            index,
        ),
        Expr::Cast { to, arg } => {
            let v = eval_abs_node(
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
            eval_abs_cast(to, v)
        },
        Expr::If { cond, then_expr, else_expr } => super::branch::eval_if(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            e,
            cond,
            then_expr,
            else_expr,
        ),
        Expr::Unary { unary_op, arg } => eval_abs_unary(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            e,
            unary_op,
            arg,
        ),
        Expr::Binary { binary_op, lhs, rhs } => eval_abs_binary(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            e,
            binary_op,
            lhs,
            rhs,
        ),
        Expr::Reduce { kind, lo, hi, body } => eval_abs_reduce(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            e,
            kind,
            lo,
            hi,
            body,
        ),
        Expr::Let { value, body } => eval_abs_let(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            e,
            value,
            body,
        ),
        _ => None,
    }
}

} // verus!
