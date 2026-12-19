//! Verified proof lemmas for `satisfaction::grid` CTA and joint memory framing.
pub mod cta {
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::cta::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::grouped;
    use verikernel_model::satisfaction::grouped::barrier;
    use verikernel_model::satisfaction::grouped::barrier::service;
    use verikernel_model::satisfaction::grouped::barrier::Cta;
    use verikernel_model::satisfaction::grouped::realization;
    use verikernel_model::satisfaction::grouped::realization::dispatch::timeline;
    use verikernel_model::satisfaction::grouped::realization::Live;
    use verikernel_model::satisfaction::grouped::realization::Requests;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_environment(l: &CoreLaunch) -> (e: Environment)
    requires
        placement::static_shared(l),
    ensures
        configured(l, e),
{
    let p = crate::model_proofs::launch_placement::placement::lemma_placement(l, 0);
    Environment {
        placements: |_: int| p,
        requests: |_: int|
            |_: verikernel_model::satisfaction::grouped::publication::Issue| Seq::empty(),
    }
}

pub proof fn lemma_extent(l: &CoreLaunch, c: int, contexts: Seq<ThreadContext>)
    requires
        grid_geometry(l),
        0 <= c < grid_ctas(l),
        contexts.len() == grid_threads(l),
    ensures
        0 <= c * l.block[0],
        c * l.block[0] + l.block[0] <= grid_threads(l),
        members(l, contexts, c).len() == l.block[0],
{
    crate::model_proofs::geometry::core::lemma_grid_index(l, c as nat, (l.block[0] - 1) as nat);
    vstd::arithmetic::mul::lemma_mul_inequality(0, c, l.block[0] as int);
}

pub proof fn lemma_launch(
    l: &CoreLaunch,
    p: &KernelProgram,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    mem: Map<int, int>,
    c: int,
)
    requires
        grid_geometry(l),
        l.block[0] % 32 == 0,
        0 <= c < grid_ctas(l),
    ensures
        ({
            let contexts = members(l, grid_contexts(l, base, choices), c);
            let b = launch(l, p, contexts, mem);
            &&& 1 <= warps(l) <= 32 && 32 * warps(l) == l.block[0]
            &&& barrier::fixed(b) && b.contexts[0].target_arch == l.target_arch
            &&& forall|t: int|
                0 <= t < l.block[0] ==> #[trigger] contexts[t] == grid_context(
                    l,
                    base,
                    (c * l.block[0] + t) as nat,
                    choices,
                )
        }),
{
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    lemma_extent(l, c, grid_contexts(l, base, choices));
    let contexts = members(l, grid_contexts(l, base, choices), c);
    let b = launch(l, p, contexts, mem);
    let a = crate::model_proofs::satisfaction_grouped::barrier::lemma_launch(
        l,
        p,
        base,
        choices,
        mem,
        c as nat,
        b.work,
    );
    assert(a.contexts =~= contexts) by {
        assert forall|t: int| 0 <= t < l.block[0] implies #[trigger] contexts[t]
            == a.contexts[t] by {
            crate::model_proofs::geometry::core::lemma_grid_index(l, c as nat, t as nat);
        }
    }
    assert(a == b);
    assert(a.contexts[0] == grid_context(l, base, (c * l.block[0]) as nat, choices));
}

/// Project a global warp back to the *one* block run that supplied all
/// its peers, rather than choosing a new execution for each inspected byte.
pub proof fn lemma_member(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    g: int,
)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        0 <= g < ends.len(),
    ensures
        ({
            let w = warps(l);
            let c = g / w;
            let h = g % w;
            let lanes = members(l, contexts, c);
            let b = launch(l, p, lanes, mem);
            let r = blocks[c];
            &&& contexts.len() == 32 * ends.len()
            &&& 0 <= c < blocks.len() && 0 <= h < w
            &&& g == c * w + h && b.warps == w
            &&& returned(l, p, lanes, mem, (e.placements)(c), (e.requests)(c), r)
            &&& ends[g] == r.end.xs[h].group.warp && ns[g] == r.end.xs[h].group.round
            &&& joint::members(contexts, g) == joint::members(lanes, h)
        }),
{
    // Projection uses the family witness, not another execution or monitor check.
    hide(returned);
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    let w = warps(l);
    let c = g / w;
    let h = g % w;
    let width = l.block[0] as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(g, w);
    vstd::arithmetic::mul::lemma_mul_is_associative(blocks.len() as int, w, 32);
    vstd::arithmetic::mul::lemma_mul_is_associative(c, w, 32);
    assert(0 <= c < blocks.len()) by {
        if c >= blocks.len() {
            vstd::arithmetic::mul::lemma_mul_inequality(blocks.len() as int, c, w);
        }
    }
    lemma_extent(l, c, contexts);
    assert(returned(
        l,
        p,
        members(l, contexts, c),
        mem,
        (e.placements)(c),
        (e.requests)(c),
        blocks[c],
    ));
    let lanes = members(l, contexts, c);
    assert(c * width + h * 32 == g * 32);
    assert(lanes.len() == width);
    assert(joint::members(contexts, g) =~= joint::members(lanes, h));
}

} // verus!
}

pub mod cta_memory {
    use crate::model_proofs::satisfaction_grid::cta::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::placement;
    use verikernel_model::launch::placement::Placement;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::cta::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::grouped;
    use verikernel_model::satisfaction::grouped::barrier;
    use verikernel_model::satisfaction::grouped::barrier::service;
    use verikernel_model::satisfaction::grouped::barrier::Cta;
    use verikernel_model::satisfaction::grouped::realization;
    use verikernel_model::satisfaction::grouped::realization::dispatch::timeline;
    use verikernel_model::satisfaction::grouped::realization::outcome;
    use verikernel_model::satisfaction::grouped::realization::Live;
    use verikernel_model::satisfaction::grouped::realization::Requests;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_lane_frame(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    t: int,
    a: int,
) -> (last: Option<int>)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        spec_state_well_formed(spec_initial_state_for_program(p, mem)),
        0 <= t < 32 * ends.len(),
    ensures
        ({
            let g = t / 32;
            let lane = t % 32;
            let ts = joint::traces(ends);
            &&& rounds::full(ends[g])
            &&& spec_state_well_formed(ends[g].threads[lane])
            &&& trace_byte_effect(mem, ends[g].threads[lane].mem, ts[t], a)
            &&& rounds::memory::lane_events(ts[t], ns[g])
            &&& joint::lane_ideal(ends, t).words.dom().contains(a) ==> thread_writes_byte(ts, t, a)
            &&& cell::last_start(ts[t], a, last)
            &&& match last {
                None => !joint::lane_ideal(ends, t).words.dom().contains(a),
                Some(i) => {
                    let c = g / warps(l);
                    let b = launch(l, p, members(l, contexts, c), mem);
                    let r = realization::trace(
                        l,
                        (e.placements)(c),
                        b,
                        (e.requests)(c),
                        blocks[c].done,
                    );
                    &&& r is Some
                    &&& outcome::logged_source(
                        b,
                        r->Some_0,
                        g % warps(l),
                        lane,
                        i,
                        ts[t][i],
                        joint::lane_ideal(ends, t).words.get(a),
                    )
                },
            }
        }),
{
    hide(realization::trace);
    hide(outcome::logged_source);
    hide(trace_byte_effect);
    let g = t / 32;
    let lane = t % 32;
    lemma_fundamental_div_mod(t, 32);
    lemma_member(l, p, contexts, mem, e, blocks, ns, ends, g);
    let c = g / warps(l);
    let b = launch(l, p, members(l, contexts, c), mem);
    let r = blocks[c];
    let last = crate::model_proofs::satisfaction_realization::outcome::lemma_lane_memory(
        l,
        (e.placements)(c),
        b,
        (e.requests)(c),
        r.done,
        r.end,
        g % warps(l),
        lane,
        a,
    );
    let ts = joint::traces(ends);
    assert(ts[t] == ends[g].traces[lane]);
    if let Some(i) = last {
        assert(writes_byte(ts[t][i], a));
        assert(thread_writes_byte(ts, t, a));
    }
    last
}

/// The same frame used by the joint image merge, including for warps that
/// synchronized or communicated through shared memory during their run.
pub proof fn lemma_framed(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        spec_state_well_formed(spec_initial_state_for_program(p, mem)),
    ensures
        joint::memory::framed(spec_initial_state_for_program(p, mem), ns, ends),
{
    hide(realization::execute);
    hide(trace_byte_effect);
    vstd::arithmetic::mul::lemma_mul_inequality(1, blocks.len() as int, warps(l));
    let ts = joint::traces(ends);
    assert forall|g: int| 0 <= g < ends.len() implies rounds::full(#[trigger] ends[g]) by {
        lemma_fundamental_div_mod_converse(32 * g, 32, g, 0);
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, 32 * g, 0);
    }
    assert forall|g: int, lane: int|
        0 <= g < ends.len() && 0 <= lane < 32 implies spec_state_well_formed(
        #[trigger] ends[g].threads[lane],
    ) by {
        lemma_fundamental_div_mod_converse(32 * g + lane, 32, g, lane);
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, 32 * g + lane, 0);
    }
    assert forall|t: int, a: int| 0 <= t < ts.len() implies #[trigger] trace_byte_effect(
        mem,
        ends[t / 32].threads[t % 32].mem,
        ts[t],
        a,
    ) by {
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, t, a);
    }
    assert forall|t: int| 0 <= t < ts.len() implies rounds::memory::lane_events(
        #[trigger] ts[t],
        ns[t / 32],
    ) by {
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, t, 0);
    }
    assert forall|t: int, a: int|
        0 <= t < ts.len() && #[trigger] joint::lane_ideal(ends, t).words.dom().contains(
            a,
        ) implies thread_writes_byte(ts, t, a) by {
        lemma_lane_frame(l, p, contexts, mem, e, blocks, ns, ends, t, a);
    }
}

} // verus!
}

pub mod joint {
    use crate::model_proofs::geometry::core::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::joint::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

/// A family covers exactly the flattened x grid. No lane can be borrowed
/// from the next CTA to complete a partial warp.
pub proof fn lemma_members(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    g: int,
)
    requires
        grid_geometry(l),
        l.block[0] % 32 == 0,
        0 <= g,
        32 * g < grid_threads(l),
    ensures
        32 * g + 32 <= grid_threads(l),
        rounds::participants(members(grid_contexts(l, base, choices), g)),
{
    let b = l.block[0] as int;
    let t = g * 32;
    let cta = t / b;
    let tid = t % b;
    lemma_thread_coords(l, t as nat);
    lemma_fundamental_div_mod(b, 32);
    lemma_fundamental_div_mod(t, b);
    lemma_mul_is_associative(cta, b / 32, 32);
    assert(tid == 32 * (g - cta * (b / 32)));
    lemma_fundamental_div_mod_converse(tid, 32, g - cta * (b / 32), 0);
    assert(tid + 32 <= b);
    crate::model_proofs::geometry::core::lemma_grid_index(l, cta as nat, (tid + 31) as nat);
    let contexts = members(grid_contexts(l, base, choices), g);
    assert forall|i: int| 0 <= i < 32 implies {
        let c = #[trigger] contexts[i];
        let f = contexts[0];
        &&& c.target_arch == f.target_arch
        &&& c.params_u32 == f.params_u32 && c.params_u64 == f.params_u64
        &&& c.coords.lane_id == i && c.coords.tid_x % 32 == i
        &&& c.coords.tid_x / 32 == f.coords.tid_x / 32
        &&& c.coords.tid_y == 0 && c.coords.tid_z == 0
        &&& c.coords.cta_x == f.coords.cta_x && c.coords.cta_y == f.coords.cta_y
        &&& c.coords.cta_z == f.coords.cta_z
        &&& c.coords.ncta_x == f.coords.ncta_x && c.coords.ncta_y == f.coords.ncta_y
        &&& c.coords.ncta_z == f.coords.ncta_z
    } by {
        crate::model_proofs::geometry::core::lemma_grid_index(l, cta as nat, (tid + i) as nat);
        lemma_thread_coords(l, (t + i) as nat);
        lemma_fundamental_div_mod_converse(tid + i, 32, tid / 32, i);
        assert(contexts[i] == grid_context(l, base, (t + i) as nat, choices));
    }
}

} // verus!
}

pub mod joint_memory {
    use crate::model_proofs::global_effects::core::*;
    use crate::model_proofs::interference::*;
    use crate::model_proofs::warp_rounds::memory::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::grid::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grid::joint::memory::*;
    use verikernel_model::satisfaction::grid::joint::*;
    use verikernel_model::satisfaction::grid::*;
    use verikernel_model::satisfaction::*;
    use verikernel_model::visibility::*;
    use verikernel_model::warp::rounds;
    use verikernel_model::warp::rounds::memory::*;
    use verikernel_model::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::div_mod::*;
    use vstd::arithmetic::mul::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

/// Project a flat thread back to its actual lane. Event indices remain local;
/// the round bound belongs to the group, not to the flattened thread.
pub proof fn lemma_lane_frame(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    t: int,
    a: int,
) -> (last: Option<int>)
    requires
        family(lines, contexts, init, ns, ends),
        spec_state_well_formed(init),
        0 <= t < 32 * ends.len(),
    ensures
        ({
            let g = t / 32;
            let l = t % 32;
            let events = traces(ends)[t];
            &&& 0 <= g < ends.len() && 0 <= l < 32
            &&& rounds::full(ends[g])
            &&& members(contexts, g)[l] == contexts[t]
            &&& spec_state_well_formed(ends[g].threads[l])
            &&& forall|b: int| #[trigger]
                trace_byte_effect(init.mem, ends[g].threads[l].mem, events, b)
            &&& lane_events(events, ns[g])
            &&& lane_ideal(ends, t).words.dom().contains(a) ==> thread_writes_byte(
                traces(ends),
                t,
                a,
            )
            &&& cell::last_start(events, a, last)
            &&& match last {
                None => !lane_ideal(ends, t).words.dom().contains(a),
                Some(i) => store_source(
                    lines,
                    members(contexts, g),
                    init,
                    l,
                    events[i],
                    lane_ideal(ends, t).words.get(a),
                ),
            }
        }),
{
    hide(trace_byte_effect);
    hide(store_source);
    let g = t / 32;
    let l = t % 32;
    lemma_fundamental_div_mod(t, 32);
    assert(0 <= g < ends.len());
    assert(rounds::returned(lines, members(contexts, g), init, ns[g], ends[g]));
    lemma_prefix_memory(lines, members(contexts, g), init, ns[g], ends[g]);
    let last = lemma_lane_memory(lines, members(contexts, g), init, ns[g], ends[g], l, a);
    assert(traces(ends)[t] == ends[g].traces[l]);
    if lane_ideal(ends, t).words.dom().contains(a) {
        assert(thread_writes_byte(ends[g].traces, l, a));
    }
    last
}

pub proof fn lemma_framed(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
)
    requires
        family(lines, contexts, init, ns, ends),
        spec_state_well_formed(init),
    ensures
        framed(init, ns, ends),
{
    hide(trace_byte_effect);
    hide(store_source);
    let ts = traces(ends);
    assert forall|g: int, l: int| 0 <= g < ends.len() && 0 <= l < 32 implies spec_state_well_formed(
        #[trigger] ends[g].threads[l],
    ) by {
        lemma_fundamental_div_mod_converse(32 * g + l, 32, g, l);
        lemma_lane_frame(lines, contexts, init, ns, ends, 32 * g + l, 0);
    }
    assert forall|t: int, a: int| 0 <= t < ts.len() implies #[trigger] trace_byte_effect(
        init.mem,
        ends[t / 32].threads[t % 32].mem,
        ts[t],
        a,
    ) by {
        lemma_lane_frame(lines, contexts, init, ns, ends, t, a);
    }
    assert forall|t: int| 0 <= t < ts.len() implies lane_events(#[trigger] ts[t], ns[t / 32]) by {
        lemma_lane_frame(lines, contexts, init, ns, ends, t, 0);
    }
    assert forall|t: int, a: int|
        0 <= t < ts.len() && #[trigger] lane_ideal(ends, t).words.dom().contains(
            a,
        ) implies thread_writes_byte(ts, t, a) by {
        lemma_lane_frame(lines, contexts, init, ns, ends, t, a);
    }
}

pub(crate) proof fn lemma_supplier(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    a: int,
    x: Cut,
) -> (t: int)
    requires
        framed(init, ns, ends),
        supplied(ends, a, x),
    ensures
        0 <= t < 32 * ends.len(),
        thread_writes_byte(traces(ends), t, a),
        lane_ideal(ends, t).words.contains_pair(a, x),
{
    let t = choose|t: int|
        0 <= t < ends.len() * 32 && (#[trigger] lane_ideal(ends, t)).words.contains_pair(a, x);
    assert(lane_ideal(ends, t).words.dom().contains(a));
    t
}

/// The physical domain bounds the union: every supplied ideal entry has a
/// real store. Conflict freedom forces any two suppliers to be the same lane.
pub proof fn lemma_completion(init: ThreadState, ns: Seq<nat>, ends: Seq<WarpState>) -> (pair: (
    Map<int, int>,
    Map<int, Cut>,
))
    requires
        framed(init, ns, ends),
        conflict_free(traces(ends)),
    ensures
        grid_completion(init.mem, pair.0, traces(ends)),
        merged_words(ends, pair.1),
{
    hide(trace_byte_effect);
    let ts = traces(ends);
    lemma_grid_completion_exists(init.mem, ts);
    let after = choose|after: Map<int, int>| grid_completion(init.mem, after, ts);
    let words = Map::new(
        after.dom().filter(|a: int| exists|x: Cut| supplied(ends, a, x)),
        |a: int| choose|x: Cut| supplied(ends, a, x),
    );
    assert forall|a: int, x: Cut| #[trigger]
        words.contains_pair(a, x) <==> supplied(ends, a, x) by {
        if supplied(ends, a, x) {
            let t = lemma_supplier(init, ns, ends, a, x);
            assert(grid_byte_effect(init.mem, after, ts, a));
            assert(words.dom().contains(a));
            let y = choose|y: Cut| supplied(ends, a, y);
            let u = lemma_supplier(init, ns, ends, a, y);
            lemma_unique_writing_thread(ts, t, u, a);
            assert(x == y);
        } else if words.contains_pair(a, x) {
            let y = choose|y: Cut| supplied(ends, a, y);
            assert(x == y);
        }
    }
    (after, words)
}

/// A supplier must write this byte. Conflict freedom therefore selects the
/// same lane for the optional entry, even for a write starting elsewhere.
pub proof fn lemma_framed_value(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    t: int,
    a: int,
)
    requires
        framed(init, ns, ends),
        grid_completion(init.mem, after, traces(ends)),
        merged_words(ends, words),
        thread_writes_byte(traces(ends), t, a),
    ensures
        words.get(a) == lane_ideal(ends, t).words.get(a),
{
    hide(framed);
    let v = lane_ideal(ends, t);
    assert(0 <= t < traces(ends).len());
    if words.dom().contains(a) {
        assert(words.contains_pair(a, words[a]));
        let u = lemma_supplier(init, ns, ends, a, words[a]);
        lemma_unique_writing_thread(traces(ends), t, u, a);
    } else if v.words.dom().contains(a) {
        assert(supplied(ends, a, v.words[a]));
        assert(words.contains_pair(a, v.words[a]));
    }
}

} // verus!
}
