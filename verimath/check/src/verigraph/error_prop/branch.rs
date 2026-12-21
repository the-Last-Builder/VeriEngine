//! An exact guard selects the same branch in the ideal and concrete evaluations.
use super::super::compose::*;
use super::super::cut_env::*;
use super::discrete::hull;
use super::eval_node::eval_abs_node;
use super::guard::guard_bounds;
use super::lemmas::*;
use super::spec::*;
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

fn join(a: AbsVal, b: AbsVal) -> (r: Option<AbsVal>)
    ensures
        r is Some ==> forall|vc: Value, vi: Value|
            abs_val_sound(a, vc, vi) || abs_val_sound(b, vc, vi) ==> abs_val_sound(
                r->Some_0,
                vc,
                vi,
            ),
        r is Some ==> forall|vi: Value|
            abs_val_ideal_sound(a, vi) || abs_val_ideal_sound(b, vi) ==> abs_val_ideal_sound(
                r->Some_0,
                vi,
            ),
{
    match (a, b) {
        (AbsVal::Bool(x), AbsVal::Bool(y)) => Some(
            AbsVal::Bool(
                match (x, y) {
                    (AbsBool::ExactTrue, AbsBool::ExactTrue) => AbsBool::ExactTrue,
                    (AbsBool::ExactFalse, AbsBool::ExactFalse) => AbsBool::ExactFalse,
                    _ => AbsBool::ExactEither,
                },
            ),
        ),
        (AbsVal::Int(x), AbsVal::Int(y)) => Some(AbsVal::Int(hull(x, y))),
        (AbsVal::Real(x), AbsVal::Real(y)) => {
            let out = join_real(x, y);
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(a, vi) || abs_val_ideal_sound(
                        b,
                        vi,
                    ) implies abs_val_ideal_sound(AbsVal::Real(out), vi) by {
                    let vc = if abs_val_ideal_sound(a, vi) {
                        lemma_extract_abs_real_witness(x, vi)
                    } else {
                        lemma_extract_abs_real_witness(y, vi)
                    };
                    lemma_witness_abs_real_ideal(out, vc, vi);
                }
            }
            Some(AbsVal::Real(out))
        },
        _ => None,
    }
}

pub(super) fn eval_if(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
    cond: ValueId,
    then_expr: ValueId,
    else_expr: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::If {
            cond,
            then_expr,
            else_expr,
        }),
        before(cond, e.node as int),
        before(then_expr, e.node as int),
        before(else_expr, e.node as int),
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
    let Some(AbsVal::Bool(guard)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        cond,
    ) else {
        return None;
    };
    if !matches!(guard, AbsBool::ExactEither) {
        let selected = if matches!(guard, AbsBool::ExactTrue) {
            then_expr
        } else {
            else_expr
        };
        return eval_abs_node(
            ref_spec,
            graph,
            ci,
            tracks,
            out_shape,
            coord_bounds,
            abs_locals,
            local_doms,
            selected,
        );
    }
    let yes_bounds = guard_bounds(&graph.calls[ci].spec, cond, true, coord_bounds);
    let yes_coords = match &yes_bounds {
        Some(v) => v,
        None => coord_bounds,
    };
    let yes = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        yes_coords,
        abs_locals,
        local_doms,
        then_expr,
    )?;
    let no_bounds = guard_bounds(&graph.calls[ci].spec, cond, false, coord_bounds);
    let no_coords = match &no_bounds {
        Some(v) => v,
        None => coord_bounds,
    };
    let no = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        no_coords,
        abs_locals,
        local_doms,
        else_expr,
    )?;
    join(yes, no)
}

} // verus!
