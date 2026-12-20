//! Recursive call-expression translation into the reference-level DAG.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::decode_coords::*;
use super::decode_domain::*;
use super::extent::*;
use super::subst::*;
use super::translate_lemmas::*;
use super::translate_spec::*;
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

fn translate_call_read(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    buf: u32,
    index: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
    }
    let call = &graph.calls[ci];
    let bnd = &call.binding;
    let bi = buf as usize;
    if bi >= bnd.buffers.len()
        || !matches!(call.spec.effects.access[bi], Access::In | Access::InOut) {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let ghost orig = nodes@;
    let sid = bnd.buffers[bi] as usize;
    let idx_t = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        index,
    )?;
    let ghost n_after_idx = nodes@;
    match slot_state[sid] {
        Some(SlotExpr::External { ref_buf, .. }) => {
            let out = push_node(nodes, Expr::Read { buf: ref_buf, index: idx_t })?;
            proof {
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        old(local_doms)@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &out)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                        ci as int,
                    ),
                    coords,
                    locals,
                    &e,
                ) by {
                    lemma_translate_read_ext_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        slot_state@,
                        orig,
                        n_after_idx,
                        nodes@,
                        &inp,
                        coords,
                        locals,
                        e,
                        index,
                        idx_t,
                        out,
                        buf,
                        sid as int,
                        ref_buf,
                    );
                };
            }
            Ok(out)
        },
        Some(SlotExpr::Computed { body, .. }) => {
            proof {
                reveal(translate_pre);
                assert(before(body, orig.len() as int));
            }
            let Some(repls) = decode_read_coords(
                ref_spec,
                nodes,
                out_shape,
                local_doms,
                &graph.slots[sid].shape,
                idx_t,
            ) else {
                return Err(UnsupportedReason::UnsupportedExpr);
            };
            let ghost n_before_subst = nodes@;
            let out = subst_coords(ref_spec, nodes, body, &repls, 0)?;
            proof {
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        old(local_doms)@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &out)
                    == eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(
                        graph,
                        &eval_graph_ideal(ref_spec, graph, &inp, ci as int),
                        ci as int,
                    ),
                    coords,
                    locals,
                    &e,
                ) by {
                    lemma_translate_read_comp_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        slot_state@,
                        orig,
                        n_after_idx,
                        n_before_subst,
                        nodes@,
                        out_shape@,
                        old(local_doms)@,
                        &inp,
                        coords,
                        locals,
                        e,
                        index,
                        idx_t,
                        body,
                        repls@,
                        out,
                        buf,
                        sid as int,
                    );
                };
            }
            Ok(out)
        },
        None => Err(UnsupportedReason::UnsupportedExpr),
    }
}

fn translate_call_unary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == op,
        operands_before(op, e.node as int),
        matches!(
            op,
            Expr::Unary { .. } | Expr::Cast { .. } | Expr::Quantize { .. } | Expr::Decode { .. }
        ),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let child = match op {
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => arg,
        Expr::Decode { bits, .. } => bits,
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let nc = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        child,
    )?;
    let ghost pre = nodes@;
    let new_op = match op {
        Expr::Unary { unary_op, .. } => Expr::Unary { unary_op, arg: nc },
        Expr::Cast { to, .. } => Expr::Cast { to, arg: nc },
        Expr::Quantize { to, .. } => Expr::Quantize { to, arg: nc },
        Expr::Decode { from, .. } => Expr::Decode { from, bits: nc },
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    let out = push_node(nodes, new_op)?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, old(local_doms)@, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, locals, nc);
        };
    }
    Ok(out)
}

fn translate_call_binary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Binary {
            binary_op,
            lhs,
            rhs,
        }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nl = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        lhs,
    )?;
    let ghost mid = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, mid);
    }
    let nr = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        rhs,
    )?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Binary { binary_op, lhs: nl, rhs: nr })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, old(local_doms)@, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, mid, nodes@, &inp, coords, locals, nl);
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, locals, nr);
        };
    }
    Ok(out)
}

fn translate_call_if(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    cond: ValueId,
    then_expr: ValueId,
    else_expr: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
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
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nc = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        cond,
    )?;
    let ghost n1 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n1);
    }
    let nt = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        then_expr,
    )?;
    let ghost n2 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n2);
    }
    let ne = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        else_expr,
    )?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::If { cond: nc, then_expr: nt, else_expr: ne })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, old(local_doms)@, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, n1, nodes@, &inp, coords, locals, nc);
            lemma_eval_node_prefix(ref_spec, n2, nodes@, &inp, coords, locals, nt);
            lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, locals, ne);
        };
    }
    Ok(out)
}

fn translate_call_reduce(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Reduce {
            kind,
            lo,
            hi,
            body,
        }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, orig);
    }
    let nlo = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        lo,
    )?;
    let ghost n1 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n1);
    }
    let nhi = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        hi,
    )?;
    let ghost n2 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n2);
    }
    let rdom = infer_reduce_bound(ref_spec, nodes, nlo, nhi);
    let ghost dom_g = rdom;
    let ghost orig_doms = local_doms@;
    local_doms.push(rdom);
    let res_body = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        body,
    );
    let _ = local_doms.pop();
    assert(local_doms@ =~= orig_doms);
    let nbody = res_body?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, orig_doms, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            let mem = eval_graph_ideal(ref_spec, graph, &inp, ci as int);
            lemma_eval_node_prefix(ref_spec, n1, nodes@, &inp, coords, locals, nlo);
            lemma_eval_node_prefix(ref_spec, n1, n2, &inp, coords, locals, nlo);
            lemma_eval_node_prefix(ref_spec, n2, nodes@, &inp, coords, locals, nhi);
            assert(eval_node(ref_spec, nodes@, &inp, coords, locals, &nlo) == eval_node_ideal(
                &graph.calls@[ci as int].spec,
                graph.calls@[ci as int].spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci as int),
                call_ideal_scalars(graph, &inp, ci as int),
                call_ideal_bufs(graph, &mem, ci as int),
                coords,
                locals,
                &lo,
            ));
            assert(eval_node(ref_spec, nodes@, &inp, coords, locals, &nhi) == eval_node_ideal(
                &graph.calls@[ci as int].spec,
                graph.calls@[ci as int].spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci as int),
                call_ideal_scalars(graph, &inp, ci as int),
                call_ideal_bufs(graph, &mem, ci as int),
                coords,
                locals,
                &hi,
            ));
            assert(match (
                eval_node(ref_spec, nodes@, &inp, coords, locals, &nlo),
                eval_node(ref_spec, nodes@, &inp, coords, locals, &nhi),
            ) {
                (Value::Int(l), Value::Int(h)) if l < h => forall|k: int|
                    l <= k < h ==> #[trigger] int_domain_holds(
                        ref_spec,
                        &inp,
                        dom_g,
                        Value::Int(k),
                    ),
                _ => true,
            }) by {
                match (
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &nlo),
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &nhi),
                ) {
                    (Value::Int(l), Value::Int(h)) if l < h => {
                        lemma_reduce_bound_at(
                            ref_spec,
                            n2,
                            &inp,
                            coords,
                            locals,
                            nlo,
                            nhi,
                            dom_g,
                            l,
                            h,
                        );
                    },
                    _ => {},
                }
            };
            assert forall|fr: Seq<Value>|
                local_domains_hold(ref_spec, &inp, orig_doms.push(dom_g), fr) implies eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                fr,
                &nbody,
            ) == eval_node_ideal(
                &graph.calls@[ci as int].spec,
                graph.calls@[ci as int].spec.math.nodes@,
                call_ideal_dims(graph, &inp, ci as int),
                call_ideal_scalars(graph, &inp, ci as int),
                call_ideal_bufs(graph, &mem, ci as int),
                coords,
                fr,
                &body,
            ) by {
                lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, fr, nbody);
            };
            lemma_translate_reduce_pointwise(
                ref_spec,
                graph,
                ci as int,
                nodes@,
                orig_doms,
                dom_g,
                &inp,
                &mem,
                coords,
                locals,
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

fn translate_call_let(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    value: ValueId,
    body: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Let { value, body }),
        before(value, e.node as int),
        before(body, e.node as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 0nat,
{
    let ghost orig = nodes@;
    let nv = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        value,
    )?;
    let ghost n1 = nodes@;
    proof {
        lemma_translate_pre_prefix(ref_spec, graph, ci as int, slot_state@, orig, n1);
    }
    let ghost orig_doms = local_doms@;
    local_doms.push(IntDomain::Unknown);
    let res_b = translate_call_expr(
        ref_spec,
        graph,
        ci,
        slot_state,
        out_shape,
        local_doms,
        nodes,
        body,
    );
    let _ = local_doms.pop();
    assert(local_doms@ =~= orig_doms);
    let nb = res_b?;
    let ghost pre = nodes@;
    let out = push_node(nodes, Expr::Let { value: nv, body: nb })?;
    proof {
        reveal(call_translated_equiv);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, orig_doms, locals) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci as int].spec,
            graph.calls@[ci as int].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci as int),
            call_ideal_scalars(graph, &inp, ci as int),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci as int), ci as int),
            coords,
            locals,
            &e,
        ) by {
            lemma_eval_node_prefix(ref_spec, n1, nodes@, &inp, coords, locals, nv);
            let v = eval_node(ref_spec, nodes@, &inp, coords, locals, &nv);
            if value_valid(v) {
                let ext_doms = orig_doms.push(IntDomain::Unknown);
                let fr = seq![v] + locals;
                assert(local_domains_hold(ref_spec, &inp, ext_doms, fr)) by {
                    assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds(
                        ref_spec,
                        &inp,
                        #[trigger] ext_doms[ext_doms.len() - 1 - d],
                        fr[d],
                    ) by {
                        if d == 0 {
                            assert(ext_doms[ext_doms.len() - 1] == IntDomain::Unknown);
                        } else {
                            assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len() - 1
                                - (d - 1)]);
                            assert(fr[d] == locals[d - 1]);
                        }
                    };
                };
                lemma_eval_node_prefix(ref_spec, pre, nodes@, &inp, coords, fr, nb);
            }
        };
    }
    Ok(out)
}

pub(super) fn translate_call_expr(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &mut Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
    ensures
        final(local_doms)@ == old(local_doms)@,
        res is Ok ==> {
            &&& graph_ordered(final(nodes)@)
            &&& final(nodes)@.len() >= old(nodes)@.len()
            &&& forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i]
            &&& before(res->Ok_0, final(nodes)@.len() as int)
            &&& call_translated_equiv(
                ref_spec,
                graph,
                ci as int,
                final(nodes)@,
                out_shape@,
                old(local_doms)@,
                e,
                res->Ok_0,
            )
        },
    decreases e.node, 1nat,
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
    }
    let op = graph.calls[ci].spec.math.nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. } => {
            proof {
                reveal(translate_pre);
            }
            translate_call_leaf(ref_spec, graph, ci, out_shape, local_doms, nodes, e, op)
        },
        Expr::Length { buf, axis } => translate_call_length(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            buf,
            axis,
        ),
        Expr::Read { buf, index } => translate_call_read(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            buf,
            index,
        ),
        Expr::Unary { .. } | Expr::Cast { .. } | Expr::Quantize { .. } | Expr::Decode { .. } => {
            translate_call_unary(
                ref_spec,
                graph,
                ci,
                slot_state,
                out_shape,
                local_doms,
                nodes,
                e,
                op,
            )
        },
        Expr::Binary { binary_op, lhs, rhs } => translate_call_binary(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            binary_op,
            lhs,
            rhs,
        ),
        Expr::If { cond, then_expr, else_expr } => translate_call_if(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            cond,
            then_expr,
            else_expr,
        ),
        Expr::Reduce { kind, lo, hi, body } => translate_call_reduce(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            kind,
            lo,
            hi,
            body,
        ),
        Expr::Let { value, body } => translate_call_let(
            ref_spec,
            graph,
            ci,
            slot_state,
            out_shape,
            local_doms,
            nodes,
            e,
            value,
            body,
        ),
        _ => Err(UnsupportedReason::UnsupportedExpr),
    }
}

} // verus!
