//! Realization and static-disjointness bridge lemmas connecting
//! `satisfaction::general` to `satisfaction::kernel_satisfies_spec`.
use super::*;
use crate::launch::placement;
use verimath_model::analysis::*;

verus! {

/// A static pointer-only binding cannot coexist with a generalized non-static launch
/// (under `!needs_cta` or any static CTA environment).
pub proof fn lemma_general_disjoint_from_static_binding(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
)
    requires
        !static_abi_launch(s, l),
        general::abi_valid(s, p, l),
        cells::binding(s, inp, l.params@, base, mem),
        !needs_cta(kernel_lines(p)) || l.dynamic_smem_bytes == 0,
    ensures
        false,
{
    reveal(general::abi_valid);
    reveal(general::parameters_valid);
    assert(s.domain.dims@.len() == 0 && s.domain.scalars@.len() == 0);
    if l.tensor_maps@.len() > 0 {
        assert(general::tensor_map_valid(s, l, 0));
        let j = choose|j: int|
            0 <= j < l.params@.len() && (#[trigger] l.params@[j]).kind == (
            CoreParamKind::TensorMap { map_id: l.tensor_maps@[0].map_id });
        assert(l.params@[j].kind == (CoreParamKind::Ptr { buf_id: j as u32 }));
    }
    assert(l.tensor_maps@.len() == 0);
    assert(l.dynamic_smem_bytes == 0);
}

/// Introduce `kernel_satisfies_spec` directly from `general::kernel_satisfies_spec`
/// for any non-static launch (symbolic dims/scalars, tensor maps, or dynamic smem).
pub proof fn lemma_general_kernel_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        !static_abi_launch(s, l),
        general::kernel_satisfies_spec(s, p, l),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(static_kernel_prelude);
    if needs_cta(kernel_lines(p)) {
        assert forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
            e: grid::cta::Environment,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) && #[trigger] grid::cta::configured(
                l,
                e,
            ) implies grid::cta::execution(
            s,
            p,
            l,
            &inp,
            #[trigger] grid_contexts(l, base, choices),
            mem,
            e,
        ) by {
            assert(input_valid(s, &inp));
            assert(general::grid_geometry(s, l, &inp));
            reveal(general::grid_geometry);
            assert(s.domain.dims@.len() == 0);
            assert(grid_ctas(l) >= 1);
            assert(placement::admissible(l, (e.placements)(0)));
            lemma_general_disjoint_from_static_binding(s, p, l, &inp, base, mem);
        }
    } else {
        assert forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) implies grid::grid_execution(
            s,
            p,
            &inp,
            #[trigger] grid_contexts(l, base, choices),
            mem,
        ) by {
            lemma_general_disjoint_from_static_binding(s, p, l, &inp, base, mem);
        }
    }
}

pub proof fn lemma_static_general_contexts_eq(
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        grid_geometry(l),
    ensures
        general::grid_contexts(l, inp, base, choices) == grid_contexts(l, base, choices),
{
    lemma_grid_threads(l);
    let gx = grid_ctas(l);
    let bx = l.block[0] as nat;
    assert(general::grid_extent_at(l, inp, 0) == gx);
    assert(general::grid_extent_at(l, inp, 1) == 1);
    assert(general::grid_extent_at(l, inp, 2) == 1);
    assert(general::block_threads(l) == bx);
    assert(general::grid_threads(l, inp) == grid_threads(l));
    assert forall|t: int| 0 <= t < grid_threads(l) implies general::grid_contexts(
        l,
        inp,
        base,
        choices,
    )[t] == #[trigger] grid_contexts(l, base, choices)[t] by {
        let cta = (t as nat) / bx;
        let tid = (t as nat) % bx;
        assert(cta < gx) by (nonlinear_arith)
            requires
                0 <= t < gx * bx,
                bx >= 1,
                cta == (t as nat) / bx,
        ;
        vstd::arithmetic::div_mod::lemma_small_mod(tid, bx);
        vstd::arithmetic::div_mod::lemma_basic_div(tid as int, bx as int);
        vstd::arithmetic::div_mod::lemma_small_mod(cta, gx);
        vstd::arithmetic::div_mod::lemma_basic_div(cta as int, gx as int);
        assert(general::thread_coords(l, inp, t as nat) == thread_coords(l, t as nat));
    }
    assert(general::grid_contexts(l, inp, base, choices) =~= grid_contexts(l, base, choices));
}

proof fn lemma_general_events_allowed(
    s: &OpSpec,
    inp: &InputState,
    base: ThreadContext,
    contexts: Seq<ThreadContext>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        traces.len() == contexts.len(),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64 == base.params_u64,
        forall|t: int|
            0 <= t < traces.len() ==> general::accesses_allowed(
                s,
                inp,
                contexts[t],
                #[trigger] traces[t],
            ),
    ensures
        general::accesses_allowed(s, inp, base, grid_events(traces)),
{
    let events = grid_events(traces);
    assert forall|k: int| 0 <= k < events.len() implies exists|b: u32, p: Shape|
        general::permitted_at(s, inp, base, #[trigger] events[k], b, p) by {
        lemma_grid_origin(traces, k);
        let (t, i) = grid_origin(traces, k);
        assert(general::accesses_allowed(s, inp, contexts[t], traces[t]));
        let (b, p) = choose|b: u32, p: Shape|
            general::permitted_at(s, inp, contexts[t], traces[t][i], b, p);
        assert(general::permitted_at(s, inp, base, events[k], b, p));
    }
}

proof fn lemma_observed_same_params(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx_a: ThreadContext,
    ctx_b: ThreadContext,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        ctx_a.params_u64 == ctx_b.params_u64,
        grid_completion(mem, after, traces),
        general::accesses_allowed(s, inp, ctx_a, grid_events(traces)),
        general::store_coverage(s, inp, ctx_a, grid_events(traces)),
        run_obligations(s, inp, &general::observation(s, inp, ctx_a, after, traces, Storage::F32)),
        p.body@.len() == 0 ==> traces.len() == ns.len() && forall|t: int|
            0 <= t < traces.len() ==> (#[trigger] traces[t]).len() == 0,
    ensures
        general::observed(s, p, l, inp, ctx_a, mem, ns, after),
        general::observed(s, p, l, inp, ctx_b, mem, ns, after),
{
    hide(grid_completion);
    hide(run_obligations);
    reveal(general::observed);
    let obs_a = general::observation(s, inp, ctx_a, after, traces, Storage::F32);
    let obs_b = general::observation(s, inp, ctx_b, after, traces, Storage::F32);
    assert(obs_b.bits =~= obs_a.bits) by {
        assert forall|b: u32, pos: Shape| #[trigger]
            (obs_b.bits)(b, pos) == (obs_a.bits)(b, pos) by {};
    }
    assert(obs_b.writes =~= obs_a.writes) by {
        let flat = grid_events(traces);
        assert forall|b: u32, pos: Shape| #[trigger]
            (obs_b.writes)(b, pos) == (obs_a.writes)(b, pos) by {
            assert(general::write_indices(s, inp, ctx_b, flat, b, pos) =~= general::write_indices(
                s,
                inp,
                ctx_a,
                flat,
                b,
                pos,
            ));
        }
    }
    let flat = grid_events(traces);
    assert(obs_b == obs_a);
    assert(general::accesses_allowed(s, inp, ctx_b, flat)) by {
        assert forall|i: int| 0 <= i < flat.len() implies exists|b: u32, pos: Shape|
            general::permitted_at(s, inp, ctx_b, #[trigger] flat[i], b, pos) by {
            let (b, pos) = choose|b: u32, pos: Shape|
                general::permitted_at(s, inp, ctx_a, flat[i], b, pos);
            assert(general::permitted_at(s, inp, ctx_b, flat[i], b, pos));
        }
    }
    assert(general::store_coverage(s, inp, ctx_b, flat)) by {
        assert forall|b: u32, pos: Shape| #[trigger]
            general::cell(s, inp, b, pos) && !protected_location(s, b as int, pos) implies exists|
            i: int,
        |
            0 <= i < flat.len() && #[trigger] flat[i].is_write && general::event_at(
                s,
                inp,
                ctx_b,
                flat[i],
                b,
                pos,
            ) by {
            let i = choose|i: int|
                0 <= i < flat.len() && #[trigger] flat[i].is_write && general::event_at(
                    s,
                    inp,
                    ctx_a,
                    flat[i],
                    b,
                    pos,
                );
            assert(general::event_at(s, inp, ctx_b, flat[i], b, pos));
        }
    }
}

pub proof fn lemma_general_realization(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    choices: spec_fn(nat, nat) -> int,
) -> (witness: (ThreadContext, Map<int, int>, Seq<nat>, Map<int, int>))
    requires
        !static_abi_launch(s, l),
        general::kernel_satisfies_spec(s, p, l),
        input_valid(s, inp),
    ensures
        ({
            let (base, mem, ns, after) = witness;
            &&& general::binding(s, l, inp, base, mem)
            &&& grid::executed(
                s,
                p,
                l,
                inp,
                general::grid_contexts(l, inp, base, choices),
                mem,
                ns,
                after,
            )
            &&& s.domain.dims@.len() == 0 ==> grid::executed(
                s,
                p,
                l,
                inp,
                grid_contexts(l, base, choices),
                mem,
                ns,
                after,
            )
        }),
{
    hide(input_valid);
    hide(general::grid_return);
    hide(general::warp_completed);
    hide(general::accesses_allowed);
    hide(general::store_coverage);
    hide(run_obligations);
    hide(grid_completion);
    assert(general::grid_geometry(s, l, inp));
    reveal(general::grid_geometry);
    let gx = general::grid_extent_at(l, inp, 0);
    let gy = general::grid_extent_at(l, inp, 1);
    let gz = general::grid_extent_at(l, inp, 2);
    let b = general::block_threads(l);
    assert(general::grid_ctas(l, inp) >= 1 && general::grid_threads(l, inp) >= 1)
        by (nonlinear_arith)
        requires
            gx >= 1 && gy >= 1 && gz >= 1 && b >= 1,
            general::grid_ctas(l, inp) == gx * gy * gz,
            general::grid_threads(l, inp) == general::grid_ctas(l, inp) * b,
    ;
    if s.domain.dims@.len() == 0 {
        assert(grid_ctas(l) >= 1 && l.block[0] >= 1);
        assert(grid_threads(l) >= 1) by (nonlinear_arith)
            requires
                grid_ctas(l) >= 1 && l.block[0] >= 1,
                grid_threads(l) == grid_ctas(l) * (l.block[0] as nat),
        ;
    }
    let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
        general::binding(s, l, inp, base, mem);
    let gctx = general::grid_contexts(l, inp, base, choices);
    assert(general::execution(s, p, l, inp, gctx, mem));
    reveal(general::execution);
    let lines = kernel_lines(p);
    let (ns, after, traces) = if general::has_tma_or_mbar_site(lines) || needs_cta(lines) || (
    has_joint_site(lines) && (l.block[1] > 1 || l.block[2] > 1)) {
        reveal(general::abi_valid);
        reveal(general::parameters_valid);
        if !(general::has_tma_or_mbar_site(lines) || needs_cta(lines)) {
            assert(placement::general_shared(l)) by {
                reveal(placement::general_shared);
            }
        }
        let place = placement::lemma_general_placement(l);
        let svc = general::AsyncService {
            placements: |_: int| place,
            mma_choices: |_: int, _: int, _: nat, _: int, _: int| 0u32,
            wgmma_choices: |_: int, _: int, _: nat, _: int, _: int| 0u32,
        };
        assert(general::async_service_configured(l, inp, svc));
        assert(general::cta_service_execution(s, p, l, inp, gctx, mem, svc));
        reveal(general::cta_service_execution);
        let ctas = general::grid_ctas(l, inp);
        let cta_runs = Seq::new(
            ctas,
            |c: int|
                choose|run: Seq<general::CtaState>| #[trigger]
                    general::cta_prefix(
                        s,
                        p,
                        l,
                        inp,
                        svc,
                        c,
                        general::cta_members(l, gctx, c),
                        mem,
                        run,
                    ) && general::cta_terminal(lines, run.last()),
        );
        assert forall|c: int| 0 <= c < ctas implies {
            let run = #[trigger] cta_runs[c];
            &&& general::cta_prefix(
                s,
                p,
                l,
                inp,
                svc,
                c,
                general::cta_members(l, gctx, c),
                mem,
                run,
            )
            &&& general::cta_terminal(lines, run.last())
        } by {
            let members = general::cta_members(l, gctx, c);
            assert(0 <= c * (b as int) && c * (b as int) + (b as int) <= gctx.len())
                by (nonlinear_arith)
                requires
                    0 <= c < ctas,
                    b >= 1,
                    gctx.len() == ctas * b,
            ;
            let init_run = seq![general::cta_initial(p, mem, members.len())];
            assert(general::cta_prefix(s, p, l, inp, svc, c, members, mem, init_run)) by {
                reveal(general::cta_prefix);
            }
            let ext = choose|ext: Seq<general::CtaState>| #[trigger]
                general::cta_extension(
                    s,
                    l,
                    inp,
                    svc,
                    c,
                    (svc.placements)(c),
                    lines,
                    members,
                    init_run.last(),
                    ext,
                );
            assert(general::cta_prefix(s, p, l, inp, svc, c, members, mem, ext)) by {
                reveal(general::cta_prefix);
            }
        }
        assert(general::cta_terminal_family(s, p, l, inp, gctx, mem, svc, cta_runs)) by {
            reveal(general::cta_terminal_family);
        }
        let traces = general::cta_family_traces(l, inp, cta_runs);
        crate::global_effects::lemma_grid_completion_exists(mem, traces);
        let after = choose|after: Map<int, int>| grid_completion(mem, after, traces);
        assert(run_obligations(
            s,
            inp,
            &general::observation(s, inp, gctx[0], after, traces, Storage::F32),
        ));
        let ns = Seq::new(ctas, |c: int| (cta_runs[c].len() - 1) as nat);
        lemma_general_events_allowed(s, inp, gctx[0], gctx, traces);
        assert(p.body@.len() > 0) by {
            if p.body@.len() == 0 {
                assert(lines =~= seq![FlatPtxLine::Ret]);
            }
        }
        (ns, after, traces)
    } else if gctx.len() > 1 && has_joint_site(lines) {
        let (ns, after, ends, words) = choose|
            ns: Seq<nat>,
            after: Map<int, int>,
            ends: Seq<crate::warp::rounds::WarpState>,
            words: Map<int, Cut>,
        | #[trigger]
            general::warp_completed(s, p, inp, gctx, mem, ns, after, ends, words);
        reveal(general::warp_completed);
        let traces = grid::joint::traces(ends);
        lemma_general_events_allowed(s, inp, gctx[0], gctx, traces);
        assert(p.body@.len() > 0) by {
            if p.body@.len() == 0 {
                assert(lines =~= seq![FlatPtxLine::Ret]);
            }
        }
        (ns, after, traces)
    } else {
        let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
            general::grid_return(s, p, inp, gctx, mem, ns, after);
        reveal(general::grid_return);
        let init = spec_initial_state_for_program(p, mem);
        let traces = isolated_traces(lines, gctx, init, ns);
        lemma_general_events_allowed(s, inp, gctx[0], gctx, traces);
        if p.body@.len() == 0 {
            assert(lines =~= seq![FlatPtxLine::Ret]);
            assert forall|t: int| 0 <= t < traces.len() implies (#[trigger] traces[t]).len()
                == 0 by {
                let ctx = gctx[t];
                assert(spec_trace_ends(lines, ctx, init, 0, StepOutcome::Terminated(init)));
                lemma_trace_ends_events_adequate_unique(
                    lines,
                    ctx,
                    init,
                    0,
                    StepOutcome::Terminated(init),
                );
                let n = ns[t];
                let end = StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n));
                lemma_trace_ends_events_adequate_unique(lines, ctx, init, n, end);
                lemma_trace_events_unique(
                    lines,
                    ctx,
                    init,
                    0,
                    n,
                    spec_collect_trace_events(lines, ctx, init, 0),
                    traces[t],
                );
            }
        }
        (ns, after, traces)
    };
    let sctx_head = if s.domain.dims@.len() == 0 {
        grid_contexts(l, base, choices)[0]
    } else {
        gctx[0]
    };
    lemma_observed_same_params(s, p, l, inp, gctx[0], sctx_head, mem, ns, after, traces);
    (base, mem, ns, after)
}

pub proof fn lemma_general_empty_body_misses_store(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    b: u32,
    pos: Shape,
)
    requires
        !static_abi_launch(s, l),
        p.body@.len() == 0,
        input_valid(s, inp),
        f32_cell(s, inp, b, pos),
        !protected_location(s, b as int, pos),
        general::kernel_satisfies_spec(s, p, l),
    ensures
        false,
{
    hide(run_obligations);
    hide(input_valid);
    hide(protected_location);
    hide(grid_completion);
    hide(general::accesses_allowed);
    let choices = |_: nat, _: nat| 0int;
    let (base, mem, ns, after) = lemma_general_realization(s, p, l, inp, choices);
    let gctx = general::grid_contexts(l, inp, base, choices);
    reveal(general::observed);
    let traces = choose|events: Seq<Seq<MemoryEvent>>|
        {
            &&& #[trigger] grid_completion(mem, after, events)
            &&& general::accesses_allowed(s, inp, gctx[0], grid_events(events))
            &&& general::store_coverage(s, inp, gctx[0], grid_events(events))
            &&& run_obligations(
                s,
                inp,
                &general::observation(s, inp, gctx[0], after, events, Storage::F32),
            )
            &&& (p.body@.len() == 0 ==> events.len() == ns.len() && forall|t: int|
                0 <= t < events.len() ==> (#[trigger] events[t]).len() == 0)
        };
    assert(general::cell(s, inp, b, pos));
    let events = grid_events(traces);
    let k = choose|k: int|
        0 <= k < events.len() && #[trigger] events[k].is_write && general::event_at(
            s,
            inp,
            gctx[0],
            events[k],
            b,
            pos,
        );
    lemma_grid_origin(traces, k);
    let (t, i) = grid_origin(traces, k);
    assert(traces[t].len() == 0);
}

} // verus!
