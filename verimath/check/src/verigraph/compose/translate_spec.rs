//! Translation invariants, reduction-bound inference, and leaf/length translation.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::decode_domain::*;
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

#[verifier::opaque]
pub(super) open spec fn call_translated_equiv(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    e: ValueId,
    out: ValueId,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) && inside(shape(out_shape, inp.dims), coords)
            && local_domains_hold(ref_spec, &inp, local_doms, locals) ==> eval_node(
            ref_spec,
            cur,
            &inp,
            coords,
            locals,
            &out,
        ) == eval_node_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, &inp, ci),
            call_ideal_scalars(graph, &inp, ci),
            call_ideal_bufs(graph, &eval_graph_ideal(ref_spec, graph, &inp, ci), ci),
            coords,
            locals,
            &e,
        )
}

#[verifier::opaque]
pub(super) open spec fn translate_pre(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    nodes: Seq<Expr>,
) -> bool {
    &&& graph_well_formed(ref_spec, graph)
    &&& ref_spec.domain.dims@.len() <= u32::MAX
    &&& 0 <= ci < graph.calls@.len()
    &&& slot_state.len() == graph.slots@.len()
    &&& graph_ordered(nodes)
    &&& forall|sid: int, inp: InputState|
        0 <= sid < graph.slots@.len() && input_valid(ref_spec, &inp) ==> positive(
            #[trigger] shape(graph.slots@[sid].shape@, inp.dims),
        )
    &&& forall|bi: int|
        0 <= bi < graph.calls@[ci].binding.buffers@.len() && readable_buffer(
            &graph.calls@[ci].spec,
            bi,
        ) ==> (#[trigger] slot_state[graph.calls@[ci].binding.buffers@[bi] as int]) is Some
    &&& forall|s: int|
        0 <= s < slot_state.len() ==> match #[trigger] slot_state[s] {
            Some(SlotExpr::Computed { body, .. }) => before(body, nodes.len() as int),
            _ => true,
        }
    &&& forall|inp: InputState|
        input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
            ref_spec,
            graph,
            nodes,
            &inp,
            slot_state,
            &eval_graph_ideal(ref_spec, graph, &inp, ci),
        )
}

pub(super) proof fn lemma_translate_pre_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    nodes1: Seq<Expr>,
    nodes2: Seq<Expr>,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, nodes1),
        graph_ordered(nodes2),
        nodes1.len() <= nodes2.len(),
        forall|i: int| 0 <= i < nodes1.len() ==> #[trigger] nodes2[i] == nodes1[i],
    ensures
        translate_pre(ref_spec, graph, ci, slot_state, nodes2),
{
    reveal(translate_pre);
    lemma_slots_match_prefix(ref_spec, graph, nodes1, nodes2, slot_state, ci);
}

pub(super) proof fn lemma_translate_pre_basics(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    slot_state: Seq<Option<SlotExpr>>,
    nodes: Seq<Expr>,
)
    requires
        translate_pre(ref_spec, graph, ci, slot_state, nodes),
    ensures
        graph_well_formed(ref_spec, graph),
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        0 <= ci < graph.calls@.len(),
        slot_state.len() == graph.slots@.len(),
        graph_ordered(nodes),
        call_well_formed(ref_spec, graph, ci),
{
    reveal(translate_pre);
}

#[verifier::opaque]
pub(super) open spec fn reduce_bound_sound(
    ref_spec: &OpSpec,
    nodes: Seq<Expr>,
    lo: ValueId,
    hi: ValueId,
    dom: IntDomain,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>, i: int|
        input_valid(ref_spec, &inp) && eval_node(ref_spec, nodes, &inp, coords, locals, &lo)
            == Value::Int(0) && match eval_node(ref_spec, nodes, &inp, coords, locals, &hi) {
            Value::Int(h) => 0 <= i < h,
            _ => false,
        } ==> int_domain_holds(ref_spec, &inp, dom, Value::Int(i))
}

pub(super) fn infer_reduce_bound(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    lo: ValueId,
    hi: ValueId,
) -> (dom: IntDomain)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(lo, nodes@.len() as int),
        before(hi, nodes@.len() as int),
    ensures
        reduce_bound_sound(ref_spec, nodes@, lo, hi, dom),
        nodes@[lo.node as int] != (Expr::IntLit { int_val: 0 }) ==> dom is Unknown,
{
    if !matches!(nodes[lo.node as usize], Expr::IntLit { int_val: 0 }) {
        proof {
            reveal(reduce_bound_sound);
        }
        return IntDomain::Unknown;
    }
    let dom = match nodes[hi.node as usize] {
        Expr::IntLit { int_val } if int_val > 0 => IntDomain::BelowExtent(
            Extent::Const { val: int_val as u64 },
        ),
        Expr::Dim { id } if (id as usize) < ref_spec.domain.dims.len() => IntDomain::BelowExtent(
            Extent::Dim { dim_id: id },
        ),
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
                let ext = clone_extent(&ref_spec.domain.buffers[b].shape[a]);
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies extent(
                        ext,
                        inp.dims,
                    ) == extent(ref_spec.domain.buffers@[b as int].shape@[a as int], inp.dims) by {
                        lemma_extent_eq(
                            ext,
                            ref_spec.domain.buffers@[b as int].shape@[a as int],
                            inp.dims,
                        );
                    };
                }
                IntDomain::BelowExtent(ext)
            } else {
                IntDomain::Unknown
            }
        },
        _ => IntDomain::Unknown,
    };
    proof {
        reveal(reduce_bound_sound);
        assert(node_at(nodes@, hi) == Some(nodes@[hi.node as int]));
    }
    dom
}

pub(super) proof fn lemma_inline_steps(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    cur_nodes: Seq<Expr>,
    inp: &InputState,
    mem: &IdealMem,
    local_doms: Seq<IntDomain>,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    call_step: ValueId,
    new_step: ValueId,
    step_dom: IntDomain,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        0 <= ci < graph.calls@.len(),
        local_domains_hold(ref_spec, inp, local_doms, locals),
        forall|k: int| i <= k < hi ==> int_domain_holds(ref_spec, inp, step_dom, Value::Int(k)),
        forall|fr: Seq<Value>|
            local_domains_hold(
                ref_spec,
                inp,
                match reduction {
                    Some(_) => local_doms.push(step_dom),
                    None => local_doms.push(IntDomain::Unknown).push(step_dom),
                },
                fr,
            ) ==> eval_node(ref_spec, cur_nodes, inp, coords, fr, &new_step) == eval_node_ideal(
                &graph.calls@[ci].spec,
                graph.calls@[ci].spec.math.nodes@,
                call_ideal_dims(graph, inp, ci),
                call_ideal_scalars(graph, inp, ci),
                call_ideal_bufs(graph, mem, ci),
                coords,
                fr,
                &call_step,
            ),
    ensures
        eval_steps(ref_spec, cur_nodes, inp, coords, locals, reduction, new_step, i, hi, acc)
            == eval_steps_ideal(
            &graph.calls@[ci].spec,
            graph.calls@[ci].spec.math.nodes@,
            call_ideal_dims(graph, inp, ci),
            call_ideal_scalars(graph, inp, ci),
            call_ideal_bufs(graph, mem, ci),
            coords,
            locals,
            reduction,
            call_step,
            i,
            hi,
            acc,
        ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        let ext_doms = match reduction {
            Some(_) => local_doms.push(step_dom),
            None => local_doms.push(IntDomain::Unknown).push(step_dom),
        };
        assert(local_domains_hold(ref_spec, inp, ext_doms, frame)) by {
            assert(int_domain_holds(ref_spec, inp, step_dom, Value::Int(i)));
            assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds(
                ref_spec,
                inp,
                #[trigger] ext_doms[ext_doms.len() - 1 - d],
                frame[d],
            ) by {
                match reduction {
                    Some(_) => {
                        if d > 0 {
                            assert(ext_doms[ext_doms.len() - 1 - d] == local_doms[local_doms.len()
                                - 1 - (d - 1)]);
                            assert(frame[d] == locals[d - 1]);
                        }
                    },
                    None => {
                        if d >= 2 {
                            assert(ext_doms[ext_doms.len() - 1 - d] == local_doms[local_doms.len()
                                - 1 - (d - 2)]);
                            assert(frame[d] == locals[d - 2]);
                        }
                    },
                }
            };
        };
        let term = eval_node(ref_spec, cur_nodes, inp, coords, frame, &new_step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_inline_steps(
                    ref_spec,
                    graph,
                    ci,
                    cur_nodes,
                    inp,
                    mem,
                    local_doms,
                    coords,
                    locals,
                    reduction,
                    call_step,
                    new_step,
                    step_dom,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

proof fn lemma_slots_match_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    nodes1: Seq<Expr>,
    nodes2: Seq<Expr>,
    slot_state: Seq<Option<SlotExpr>>,
    step: int,
)
    requires
        graph_ordered(nodes1),
        nodes1.len() <= nodes2.len(),
        forall|i: int| 0 <= i < nodes1.len() ==> #[trigger] nodes2[i] == nodes1[i],
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
                ref_spec,
                graph,
                nodes1,
                &inp,
                slot_state,
                &eval_graph_ideal(ref_spec, graph, &inp, step),
            ),
    ensures
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> slots_match_ideal_mem(
                ref_spec,
                graph,
                nodes2,
                &inp,
                slot_state,
                &eval_graph_ideal(ref_spec, graph, &inp, step),
            ),
{
    reveal(slots_match_ideal_mem);
    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies slots_match_ideal_mem(
        ref_spec,
        graph,
        nodes2,
        &inp,
        slot_state,
        &eval_graph_ideal(ref_spec, graph, &inp, step),
    ) by {
        let mem = eval_graph_ideal(ref_spec, graph, &inp, step);
        assert forall|sid: int| 0 <= sid < graph.slots@.len() implies slot_expr_matches_ideal(
            ref_spec,
            nodes2,
            &inp,
            #[trigger] slot_state[sid],
            (mem.tensors)(sid as u32),
            (mem.init)(sid as u32),
            slot_shape(ref_spec, graph, &inp, sid),
        ) by {
            assert(slot_expr_matches_ideal(
                ref_spec,
                nodes1,
                &inp,
                slot_state[sid],
                (mem.tensors)(sid as u32),
                (mem.init)(sid as u32),
                slot_shape(ref_spec, graph, &inp, sid),
            ));
            if let Some(SlotExpr::Computed { body, .. }) = slot_state[sid] {
                let sh = slot_shape(ref_spec, graph, &inp, sid);
                assert forall|p: Shape| inside(sh, p) implies ((mem.tensors)(sid as u32).at)(p)
                    == eval_node(ref_spec, nodes2, &inp, p, Seq::empty(), &body) by {
                    lemma_eval_node_prefix(ref_spec, nodes1, nodes2, &inp, p, Seq::empty(), body);
                };
            }
        };
    };
}

pub(super) fn translate_call_leaf(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    op: Expr,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        graph_ordered(old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == op,
        matches!(
            op,
            Expr::BoolLit { .. }
                | Expr::IntLit { .. }
                | Expr::RealLit { .. }
                | Expr::Coord { .. }
                | Expr::Local { .. }
                | Expr::Dim { .. }
                | Expr::Scalar { .. }
        ),
    ensures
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
                local_doms@,
                e,
                res->Ok_0,
            )
        },
{
    let bnd = &graph.calls[ci].binding;
    assert(call_well_formed(ref_spec, graph, ci as int));
    let out = match op {
        Expr::BoolLit { bool_val } => push_node(nodes, Expr::BoolLit { bool_val })?,
        Expr::IntLit { int_val } => push_node(nodes, Expr::IntLit { int_val })?,
        Expr::RealLit { real_val } => push_node(nodes, Expr::RealLit { real_val })?,
        Expr::Coord { axis } => push_node(nodes, Expr::Coord { axis })?,
        Expr::Local { depth } => push_node(nodes, Expr::Local { depth })?,
        Expr::Dim { id } => {
            if (id as usize) >= bnd.dims.len() {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            push_node(nodes, Expr::Dim { id: bnd.dims[id as usize] })?
        },
        Expr::Scalar { id } => {
            if (id as usize) >= bnd.scalars.len() {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            push_node(nodes, Expr::Scalar { id: bnd.scalars[id as usize] })?
        },
        _ => return Err(UnsupportedReason::UnsupportedExpr),
    };
    proof {
        reveal(call_translated_equiv);
    }
    Ok(out)
}

proof fn lemma_translate_length_ext_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    id: ValueId,
    buf: u32,
    axis: u32,
    sid: int,
    ref_buf: u32,
)
    requires
        graph_well_formed(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Length { buf, axis }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        (axis as int) < graph.calls@[ci].spec.domain.buffers@[buf as int].shape@.len(),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        slot_ref_buf(graph.slots@[sid].kind) == Some(ref_buf),
        before(id, nodes.len() as int),
        nodes[id.node as int] == (Expr::Length { buf: ref_buf, axis }),
    ensures
        eval_node(ref_spec, nodes, inp, coords, locals, &id) == eval_node_ideal(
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
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    let sl = &graph.slots@[sid];
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, sid));
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        sl.shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
    lemma_shape_eq(sl.shape@, ref_spec.domain.buffers@[ref_buf as int].shape@, inp.dims);
}

proof fn lemma_translate_length_any_pointwise(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
    id: ValueId,
    buf: u32,
    axis: u32,
    sid: int,
)
    requires
        graph_well_formed(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
        before(e, graph.calls@[ci].spec.math.nodes@.len() as int),
        graph.calls@[ci].spec.math.nodes@[e.node as int] == (Expr::Length { buf, axis }),
        (buf as int) < graph.calls@[ci].binding.buffers@.len(),
        (axis as int) < graph.calls@[ci].spec.domain.buffers@[buf as int].shape@.len(),
        sid == graph.calls@[ci].binding.buffers@[buf as int] as int,
        eval_node(ref_spec, nodes, inp, coords, locals, &id) == Value::Int(
            extent(graph.slots@[sid].shape@[axis as int], inp.dims),
        ),
    ensures
        eval_node(ref_spec, nodes, inp, coords, locals, &id) == eval_node_ideal(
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
    let call = &graph.calls@[ci];
    let bnd = &call.binding;
    let sl = &graph.slots@[sid];
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, sid));
    lemma_shape_equiv_under(
        call.spec.domain.buffers@[buf as int].shape@,
        bnd.dims@,
        sl.shape@,
        inp.dims,
        call_ideal_dims(graph, inp, ci),
    );
}

pub(super) fn translate_call_length(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    slot_state: &Vec<Option<SlotExpr>>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    nodes: &mut Vec<Expr>,
    e: ValueId,
    buf: u32,
    axis: u32,
) -> (res: Result<ValueId, UnsupportedReason>)
    requires
        translate_pre(ref_spec, graph, ci as int, slot_state@, old(nodes)@),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Length { buf, axis }),
    ensures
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
                local_doms@,
                e,
                res->Ok_0,
            )
        },
{
    proof {
        lemma_translate_pre_basics(ref_spec, graph, ci as int, slot_state@, nodes@);
    }
    let call = &graph.calls[ci];
    let bnd = &call.binding;
    let bi = buf as usize;
    let ax = axis as usize;
    if bi >= bnd.buffers.len() || ax >= call.spec.domain.buffers[bi].shape.len() {
        return Err(UnsupportedReason::UnsupportedExpr);
    }
    let sid = bnd.buffers[bi] as usize;
    let sl = &graph.slots[sid];
    let out = match slot_state[sid] {
        Some(SlotExpr::External { ref_buf, .. }) => {
            // Check `sl.kind` directly at runtime so no `slots_match_ideal_mem` unfolding is needed.
            let kind_ok = match sl.kind {
                SlotKind::ExternalIn { ref_buf: rb }
                | SlotKind::ExternalOut { ref_buf: rb }
                | SlotKind::State { ref_buf: rb } => rb == ref_buf,
                SlotKind::Intermediate => false,
            };
            if !kind_ok {
                return Err(UnsupportedReason::UnsupportedExpr);
            }
            let id = push_node(nodes, Expr::Length { buf: ref_buf, axis })?;
            proof {
                reveal(translate_pre);
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        local_doms@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &id)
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
                    lemma_translate_length_ext_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        nodes@,
                        &inp,
                        coords,
                        locals,
                        e,
                        id,
                        buf,
                        axis,
                        sid as int,
                        ref_buf,
                    );
                };
            }
            id
        },
        _ => {
            proof {
                reveal(translate_pre);
                assert(slot_well_formed(ref_spec, graph, sid as int));
            }
            let id = emit_extent_expr(ref_spec, nodes, &sl.shape[ax])?;
            proof {
                reveal(translate_pre);
                reveal(call_translated_equiv);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(
                        ref_spec,
                        &inp,
                        local_doms@,
                        locals,
                    ) implies eval_node(ref_spec, nodes@, &inp, coords, locals, &id)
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
                    lemma_translate_length_any_pointwise(
                        ref_spec,
                        graph,
                        ci as int,
                        nodes@,
                        &inp,
                        coords,
                        locals,
                        e,
                        id,
                        buf,
                        axis,
                        sid as int,
                    );
                };
            }
            id
        },
    };
    Ok(out)
}

} // verus!
