//! Checked plan extraction and general-ABI satisfaction for prefetched contractions.
use super::prefetch_extract::*;
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_progress::*;
use super::prefetch_terminal::*;
use super::prefetch_terminal_grid::*;
use crate::tiled::ctx::*;
use crate::tiled::prelude::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::{self, grid as static_grid, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// The per-CTA induction obligation for arbitrary bindings and joint scalar choices.
pub open spec fn pf_plan_cta_progress_ok(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: &PrefetchPlan,
) -> bool {
    forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
        svc: AsyncService,
        c: int,
        run: Seq<CtaState>,
    |
        binding(s, l, &inp, base, mem) && grid_geometry(s, l, &inp) && async_service_configured(
            l,
            &inp,
            svc,
        ) && 0 <= c < grid_ctas(l, &inp) && #[trigger] cta_prefix(
            s,
            p,
            l,
            &inp,
            svc,
            c,
            cta_members(l, grid_contexts(l, &inp, base, choices), c),
            mem,
            run,
        ) ==> {
            let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp, base, mem, choices, svc };
            let lines = kernel_lines(p);
            let contexts = grid_contexts(l, &inp, base, choices);
            let place = (svc.placements)(c);
            let members = cta_members(l, contexts, c);
            &&& cta_state_safe(s, l, &inp, svc, c, place, lines, members, run.last())
            &&& (exists|ext: Seq<CtaState>| #[trigger]
                cta_extension(s, l, &inp, svc, c, place, lines, members, run.last(), ext))
            &&& (exists|g: PrefetchGhost| #[trigger]
                pf_cta_inv(pf_cta_env(vc, plan, c), plan, g, run.last()))
        }
}

proof fn lemma_pf_cta_service(vc: TiledVerifyCtx, plan: &PrefetchPlan)
    requires
        vc.wf(),
        pf_plan_valid(plan, &vc.s, &vc.p, &vc.l, vc.lines()),
        pf_plan_cta_progress_ok(&vc.s, &vc.p, &vc.l, plan),
    ensures
        cta_service_execution(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let mem = vc.mem;
    let svc = vc.svc;
    let contexts = vc.contexts();
    let lines = vc.lines();
    lemma_pf_terminal_grid(vc, plan);
    assert(block_threads(l) % 32 == 0);
    assert forall|c: int, run: Seq<CtaState>|
        0 <= c < vc.ctas() && #[trigger] cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, contexts, c),
            mem,
            run,
        ) implies {
        let place = (svc.placements)(c);
        let members = cta_members(l, contexts, c);
        &&& cta_state_safe(s, l, inp, svc, c, place, lines, members, run.last())
        &&& (exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(s, l, inp, svc, c, place, lines, members, run.last(), ext))
        &&& (exists|g: PrefetchGhost| #[trigger]
            pf_cta_inv(pf_cta_env(vc, plan, c), plan, g, run.last()))
    } by {
        reveal(TiledVerifyCtx::wf);
        assert(cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, grid_contexts(l, inp, vc.base, vc.choices), c),
            mem,
            run,
        ));
    }
    assert forall|runs: Seq<Seq<CtaState>>| #[trigger]
        cta_terminal_family(s, p, l, inp, contexts, mem, svc, runs) implies {
        let traces = cta_family_traces(l, inp, runs);
        let words = merged_cta_global_ideal(runs);
        let init = spec_initial_state_for_program(p, mem);
        &&& conflict_free(traces)
        &&& grid_event_data(traces)
        &&& cta_global_ideal_unique(runs)
        &&& (forall|t: int|
            0 <= t < traces.len() ==> accesses_allowed(s, inp, contexts[t], #[trigger] traces[t]))
        &&& store_coverage(s, inp, contexts[0], grid_events(traces))
        &&& (forall|after: Map<int, int>| #[trigger]
            grid_completion(mem, after, traces) ==> {
                &&& ideal_image_matches(
                    s,
                    inp,
                    contexts[0],
                    ThreadState { mem: after, ..init },
                    IdealValues { words, ..verikernel_model::ideal::empty_ideal() },
                )
                &&& run_obligations(
                    s,
                    inp,
                    &observation(s, inp, contexts[0], after, traces, Storage::F32),
                )
            })
    } by {
        assert(runs.len() == vc.ctas()) by {
            reveal(cta_terminal_family);
        }
        let ghosts = Seq::new(
            vc.ctas(),
            |c: int|
                choose|g: PrefetchGhost| #[trigger]
                    pf_cta_inv(pf_cta_env(vc, plan, c), plan, g, runs[c].last()),
        );
        assert forall|c: int| 0 <= c < vc.ctas() implies pf_cta_inv(
            pf_cta_env(vc, plan, c),
            plan,
            ghosts[c],
            (#[trigger] runs[c]).last(),
        ) by {
            let run = runs[c];
            assert(cta_prefix(s, p, l, inp, svc, c, cta_members(l, contexts, c), mem, run)) by {
                reveal(cta_terminal_family);
            }
            assert(run.len() > 0) by {
                reveal(cta_prefix);
            }
            let g = choose|g: PrefetchGhost| #[trigger]
                pf_cta_inv(pf_cta_env(vc, plan, c), plan, g, run.last());
            assert(g == ghosts[c]);
        }
        lemma_pf_terminal_family(vc, plan, runs, ghosts);
    }
    reveal(cta_service_execution);
}

/// General execution follows from prefix progress and the checked plan.
/// Tensor map parameters exclude the pointer-only static ABI.
pub proof fn lemma_pf_kernel_satisfies_spec_from_cta(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: &PrefetchPlan,
)
    requires
        pf_plan_valid(plan, s, p, l, kernel_lines(p)),
        abi_valid(s, p, l),
        program_valid(p, l),
        block_register_budget(p, l),
        forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> grid_geometry(s, l, &inp),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                binding(s, l, &inp, base, mem),
        pf_plan_cta_progress_ok(s, p, l, plan),
    ensures
        satisfaction::kernel_satisfies_spec(s, p, l),
{
    let lines = kernel_lines(p);
    let a = plan.lay.a_param_id as int;
    assert(plan.lay.valid(s, l, &plan.cs)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(spec_valid(s) && l.tensor_maps@.len() > 0 && a < l.params@.len()
        && l.params@[a].kind is TensorMap) by {
        reveal(PrefetchLayout::valid);
    }
    assert(needs_cta(lines)) by {
        lemma_pf_plan_pc_order(plan, s, p, l, lines);
        reveal(pf_init_valid);
        let k = plan.barsync_pc as int;
        assert(0 <= k < lines.len() && lines[k] == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }));
    }
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        binding(s, l, &inp, base, mem) implies execution(
        s,
        p,
        l,
        &inp,
        #[trigger] grid_contexts(l, &inp, base, choices),
        mem,
    ) by {
        assert(input_valid(s, &inp)) by {
            reveal(binding);
        }
        assert(grid_geometry(s, l, &inp));
        assert forall|svc: AsyncService| #[trigger]
            async_service_configured(l, &inp, svc) implies cta_service_execution(
            s,
            p,
            l,
            &inp,
            grid_contexts(l, &inp, base, choices),
            mem,
            svc,
        ) by {
            let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp, base, mem, choices, svc };
            assert(vc.wf()) by {
                reveal(TiledVerifyCtx::wf);
            }
            lemma_pf_cta_service(vc, plan);
        }
        reveal(execution);
    }
    assert(general::kernel_satisfies_spec(s, p, l));
    assert(!static_abi_launch(s, l));
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
        e: static_grid::cta::Environment,
    | #[trigger]
        cells::binding(s, &inp, l.params@, base, mem) && #[trigger] static_grid::cta::configured(
            l,
            e,
        ) implies static_grid::cta::execution(
        s,
        p,
        l,
        &inp,
        #[trigger] verikernel_model::geometry::grid_contexts(l, base, choices),
        mem,
        e,
    ) by {
        assert(cells::pointers(s, l.params@));
        assert(l.params@[a].kind is Ptr);
    }
}

/// Check the launch, register budget, realizability, and exact instruction plan.
pub(super) fn check_prefetched_contraction_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    module: &VerifiedPtxModule,
) -> (out: Option<PrefetchPlan>)
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *module),
        module.lines@ == kernel_lines(p),
    ensures
        out is Some ==> {
            let plan = &out->Some_0;
            &&& pf_plan_valid(plan, s, p, l, kernel_lines(p))
            &&& abi_valid(s, p, l)
            &&& program_valid(p, l)
            &&& block_register_budget(p, l)
            &&& (forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> grid_geometry(s, l, &inp))
            &&& (forall|inp: InputState| #[trigger]
                input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                    binding(s, l, &inp, base, mem))
        },
{
    if !check_abi_valid(s, p, l, &module.lines) || !check_program_valid(p, l, module)
        || !check_grid_geometry(s, l) || !check_binding_realizable(s, l) {
        return None;
    }
    assert(module.lines.len() == module.lines@.len());
    extract_prefetch_plan(s, p, l, &module.lines)
}

/// Discharge `pf_plan_cta_progress_ok` for any valid `PrefetchPlan` via `lemma_pf_cta_prefix_ok`.
pub proof fn lemma_pf_plan_cta_progress(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: &PrefetchPlan,
)
    requires
        pf_plan_valid(plan, s, p, l, kernel_lines(p)),
        program_valid(p, l),
    ensures
        pf_plan_cta_progress_ok(s, p, l, plan),
{
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
        svc: AsyncService,
        c: int,
        run: Seq<CtaState>,
    |
        binding(s, l, &inp, base, mem) && grid_geometry(s, l, &inp) && async_service_configured(
            l,
            &inp,
            svc,
        ) && 0 <= c < grid_ctas(l, &inp) && #[trigger] cta_prefix(
            s,
            p,
            l,
            &inp,
            svc,
            c,
            cta_members(l, grid_contexts(l, &inp, base, choices), c),
            mem,
            run,
        ) implies {
        let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp, base, mem, choices, svc };
        let lines = kernel_lines(p);
        let contexts = grid_contexts(l, &inp, base, choices);
        let place = (svc.placements)(c);
        let members = cta_members(l, contexts, c);
        &&& cta_state_safe(s, l, &inp, svc, c, place, lines, members, run.last())
        &&& (exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(s, l, &inp, svc, c, place, lines, members, run.last(), ext))
        &&& (exists|g: PrefetchGhost| #[trigger]
            pf_cta_inv(pf_cta_env(vc, plan, c), plan, g, run.last()))
    } by {
        let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp, base, mem, choices, svc };
        assert(vc.wf()) by {
            reveal(TiledVerifyCtx::wf);
        }
        lemma_pf_cta_env_ok(vc, plan, c);
        let se = pf_cta_env(vc, plan, c);
        let g = lemma_pf_cta_prefix_ok(se, p, plan, run);
        assert(pf_cta_inv(se, plan, g, run.last()));
    }
}

/// Certify single-warpgroup or single-warp `stages - 1` prologue-prefetched contractions
/// against an already-lowered `VerifiedPtxModule`.
pub(crate) fn verify_prefetched_contraction(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    module: &VerifiedPtxModule,
) -> (ok: bool)
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *module),
        module.lines@ == kernel_lines(p),
    ensures
        ok ==> satisfaction::kernel_satisfies_spec(s, p, l),
{
    let Some(plan) = check_prefetched_contraction_plan(s, p, l, module) else {
        return false;
    };
    proof {
        lemma_pf_plan_cta_progress(s, p, l, &plan);
        lemma_pf_kernel_satisfies_spec_from_cta(s, p, l, &plan);
    }
    true
}

/// Precondition-free public entry point lowering `p` and certifying `kernel_satisfies_spec`.
pub fn check_prefetched_contraction(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> satisfaction::kernel_satisfies_spec(s, p, l),
{
    let Ok(module) = verikernel_format::emit::lower_ptx(l, p) else {
        return false;
    };
    verify_prefetched_contraction(s, p, l, &module)
}

} // verus!
