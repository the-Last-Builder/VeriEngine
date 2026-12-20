//! Pointwise correctness lemmas for read and reduction translation.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::decode_coords::*;
use super::decode_domain::*;
use super::subst_lemmas::*;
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

pub(super) proof fn lemma_translate_read_ext_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    orig: Seq<Expr>,
    n_after_idx: Seq<Expr>,
    cur: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    index: ValueId,
    idx_t: ValueId,
    out: ValueId,
    buf: u32,
    sid: int,
    ref_buf: u32,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, orig),
        graph_ordered(n_after_idx),
        graph_ordered(cur),
        orig.len() <= n_after_idx.len() <= cur.len(),
        forall|i: int| 0 <= i < n_after_idx.len() ==> #[trigger] cur[i] == n_after_idx[i],
        input_valid(ref_spec, inp),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        readable_buffer(&graph.calls@[ci].spec, buf as int),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        slot_state[sid] is Some && slot_state[sid]->Some_0 is External
            && slot_state[sid]->Some_0->External_ref_buf == ref_buf,
        before(idx_t, n_after_idx.len() as int),
        before(out, cur.len() as int),
        cur[out.node as int] == (Expr::Read { buf: ref_buf, index: idx_t }),
        eval_node(ref_spec, n_after_idx, inp, coords, locals, &idx_t) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &index,
        ),
    ensures
        eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &e,
        ),
{
    reveal(translate_pre);
    reveal(slots_match_ideal_mem);
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, sid));
    let mem = eval_graph_ideal(ref_spec, graph, inp, ci);
    assert(slot_expr_matches_ideal(
        ref_spec,
        orig,
        inp,
        slot_state[sid],
        (mem.tensors)(sid as u32),
        (mem.init)(sid as u32),
        slot_shape(ref_spec, graph, inp, sid),
    ));
    lemma_eval_node_prefix(ref_spec, n_after_idx, cur, inp, coords, locals, idx_t);
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        graph.slots@[sid].shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
    assert(buffer_input_ok(ref_spec, inp, ref_buf as int));
    assert((inp.tensors)(ref_buf).dims == shape(
        ref_spec.domain.buffers@[ref_buf as int].shape@,
        inp.dims,
    ));
}

pub(super) proof fn lemma_translate_read_comp_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    orig: Seq<Expr>,
    n_after_idx: Seq<Expr>,
    n_before_subst: Seq<Expr>,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    index: ValueId,
    idx_t: ValueId,
    body: ValueId,
    repls: Seq<ValueId>,
    out: ValueId,
    buf: u32,
    sid: int,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, orig),
        graph_ordered(n_after_idx),
        graph_ordered(n_before_subst),
        graph_ordered(cur),
        orig.len() <= n_after_idx.len() <= n_before_subst.len() <= cur.len(),
        forall|i: int| 0 <= i < orig.len() ==> #[trigger] n_before_subst[i] == orig[i],
        input_valid(ref_spec, inp),
        inside(shape(out_shape, inp.dims), coords),
        local_domains_hold(ref_spec, inp, local_doms, locals),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        readable_buffer(&graph.calls@[ci].spec, buf as int),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        slot_state[sid] is Some && slot_state[sid]->Some_0 is Computed
            && slot_state[sid]->Some_0->Computed_body == body,
        before(idx_t, n_after_idx.len() as int),
        repls.len() == graph.slots@[sid].shape@.len(),
        decoded_coords_sound(
            ref_spec,
            n_after_idx,
            n_before_subst,
            out_shape,
            local_doms,
            graph.slots@[sid].shape@,
            idx_t,
            repls,
        ),
        subst_equiv(ref_spec, n_before_subst, cur, body, out, repls, 0),
        eval_node(ref_spec, n_after_idx, inp, coords, locals, &idx_t) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &index,
        ),
    ensures
        eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, inp, ci), ci),
            coords,
            locals,
            &e,
        ),
{
    reveal(translate_pre);
    reveal(slots_match_ideal_mem);
    reveal(decoded_coords_sound);
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    assert(call_well_formed(ref_spec, graph, ci));
    let mem = eval_graph_ideal(ref_spec, graph, inp, ci);
    assert(slot_expr_matches_ideal(
        ref_spec,
        orig,
        inp,
        slot_state[sid],
        (mem.tensors)(sid as u32),
        (mem.init)(sid as u32),
        slot_shape(ref_spec, graph, inp, sid),
    ));
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        graph.slots@[sid].shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
    let sh = shape(graph.slots@[sid].shape@, inp.dims);
    if let Value::Int(idx) = eval_node(ref_spec, n_after_idx, inp, coords, locals, &idx_t) {
        let p = coord(sh, idx);
        let empty = Seq::<Value>::empty();
        assert(empty + locals =~= locals);
        assert(eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node(
            ref_spec,
            n_before_subst,
            inp,
            p,
            empty,
            &body,
        ));
        lemma_eval_node_prefix(ref_spec, orig, n_before_subst, inp, p, empty, body);
    }
}

pub(super) proof fn lemma_reduce_bound_at(
    ref_spec: &OpSpec,
    n2: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    nlo: ValueId,
    nhi: ValueId,
    dom_g: IntDomain,
    l: int,
    h: int,
)
    requires
        input_valid(ref_spec, inp),
        before(nlo, n2.len() as int),
        eval_node(ref_spec, n2, inp, coords, locals, &nlo) == Value::Int(l),
        eval_node(ref_spec, n2, inp, coords, locals, &nhi) == Value::Int(h),
        reduce_bound_sound(ref_spec, n2, nlo, nhi, dom_g),
        n2[nlo.node as int] != (Expr::IntLit { int_val: 0 }) ==> dom_g is Unknown,
    ensures
        forall|k: int| l <= k < h ==> int_domain_holds(ref_spec, inp, dom_g, Value::Int(k)),
{
    reveal(reduce_bound_sound);
    assert forall|k: int| l <= k < h implies int_domain_holds(
        ref_spec,
        inp,
        dom_g,
        Value::Int(k),
    ) by {
        if l != 0 {
            assert(dom_g is Unknown) by {
                match n2[nlo.node as int] {
                    Expr::IntLit { int_val } if int_val == 0 => {
                        assert(l == 0);
                    },
                    _ => {},
                }
            };
        }
    };
}

pub(super) proof fn lemma_translate_reduce_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    cur: Seq<Expr>,
    orig_doms: Seq<IntDomain>,
    dom_g: IntDomain,
    inp: &InputState,
    mem: &IdealMem,
    coords: Seq<int>,
    locals: Seq<Value>,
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
        0 <= ci < graph.calls@.len(),
        local_domains_hold(ref_spec, inp, orig_doms, locals),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        before(out, cur.len() as int),
        cur[out.node as int] == (Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody }),
        before(nlo, out.node as int),
        before(nhi, out.node as int),
        before(nbody, out.node as int),
        eval_node(ref_spec, cur, inp, coords, locals, &nlo) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            &lo,
        ),
        eval_node(ref_spec, cur, inp, coords, locals, &nhi) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            &hi,
        ),
        match (
            eval_node(ref_spec, cur, inp, coords, locals, &nlo),
            eval_node(ref_spec, cur, inp, coords, locals, &nhi),
        ) {
            (Value::Int(l), Value::Int(h)) if l < h => forall|k: int|
                l <= k < h ==> #[trigger] int_domain_holds(ref_spec, inp, dom_g, Value::Int(k)),
            _ => true,
        },
        forall|fr: Seq<Value>|
            local_domains_hold(ref_spec, inp, orig_doms.push(dom_g), fr) ==> eval_node(
                ref_spec,
                cur,
                inp,
                coords,
                fr,
                &nbody,
            ) == eval_node_ideal(
                &graph.calls@[ci].spec,
                graph.calls@[ci].spec.math.nodes@,
                call_ideal_dims(graph, inp, ci),
                call_ideal_scalars(graph, inp, ci),
                call_ideal_bufs(graph, mem, ci),
                coords,
                fr,
                &body,
            ),
    ensures
        eval_node(ref_spec, cur, inp, coords, locals, &out) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            &e,
        ),
{
    assert(node_at(cur, out) == Some(Expr::Reduce { kind, lo: nlo, hi: nhi, body: nbody }));
    assert(node_at(graph.calls@[ci].spec.math.nodes@, e) == Some(
        Expr::Reduce { kind, lo, hi, body },
    ));
    match (
        eval_node(ref_spec, cur, inp, coords, locals, &nlo),
        eval_node(ref_spec, cur, inp, coords, locals, &nhi),
    ) {
        (Value::Int(l), Value::Int(h)) if l < h => {
            let ext_doms = orig_doms.push(dom_g);
            let frame0 = seq![Value::Int(l)] + locals;
            assert(local_domains_hold(ref_spec, inp, ext_doms, frame0)) by {
                assert(int_domain_holds(ref_spec, inp, dom_g, Value::Int(l)));
                assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds(
                    ref_spec,
                    inp,
                    #[trigger] ext_doms[ext_doms.len() - 1 - d],
                    frame0[d],
                ) by {
                    if d == 0 {
                        assert(ext_doms[ext_doms.len() - 1] == dom_g);
                    } else {
                        assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len() - 1 - (
                        d - 1)]);
                        assert(frame0[d] == locals[d - 1]);
                    }
                };
            };
            let first = eval_node(ref_spec, cur, inp, coords, frame0, &nbody);
            assert(first == eval_node_ideal(
                &graph.calls@[ci].spec,
                graph.calls@[ci].spec.math.nodes@,
                call_ideal_dims(graph, inp, ci),
                call_ideal_scalars(graph, inp, ci),
                call_ideal_bufs(graph, mem, ci),
                coords,
                frame0,
                &body,
            ));
            if value_valid(first) && l + 1 < h {
                lemma_inline_steps(
                    ref_spec,
                    graph,
                    ci,
                    cur,
                    inp,
                    mem,
                    orig_doms,
                    coords,
                    locals,
                    Some(kind),
                    body,
                    nbody,
                    dom_g,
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
