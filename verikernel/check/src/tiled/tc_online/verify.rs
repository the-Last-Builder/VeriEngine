//! Lift local CTA preservation and progress to the grid execution contract.
use super::cta_ctx::*;
use super::cta_drain::*;
use super::cta_drain_epi::*;
use super::cta_inv::*;
use super::cta_terminal::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_types::*;
use super::spec_nd::*;
use super::spec_nd_types::*;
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
use verikernel_model::theorems::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

proof fn lemma_tc_grid(ctx: TcCtaCtx)
    requires
        tc_plan_valid(&ctx.s, &ctx.p, &ctx.l, ctx.lines(), &ctx.plan, &ctx.pm),
        program_valid(&ctx.p, &ctx.l),
        binding(&ctx.s, &ctx.l, &ctx.inp, ctx.base, ctx.mem),
        grid_geometry(&ctx.s, &ctx.l, &ctx.inp),
        async_service_configured(&ctx.l, &ctx.inp, ctx.svc),
    ensures
        grid_ctas(&ctx.l, &ctx.inp) > 0,
        ctx.grid_ctxs().len() == grid_threads(&ctx.l, &ctx.inp) > 0,
        block_threads(&ctx.l) % 32 == 0,
        forall|c: int|
            0 <= c < grid_ctas(&ctx.l, &ctx.inp) ==> #[trigger] (TcCtaCtx { c, ..ctx }).wf(),
{
    let l = &ctx.l;
    let inp = &ctx.inp;
    let ctas = grid_ctas(l, inp);
    let bt = block_threads(l);
    assert(bt == ctx.n_threads() && (bt == 128 || bt == 256)) by {
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        let n = ctx.geo().num_threads;
        assert(ctx.l.block[0] == n && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
        assert(((n as nat) * 1nat) * 1nat == n as nat) by (nonlinear_arith);
        assert(bt == ctx.n_threads());
        if ctx.geo().backend == TcBackend::Wgmma {
            assert(n == 128 * ctx.geo().n_wgs);
        }
    }
    assert(ctas > 0 && grid_threads(l, inp) > 0) by {
        reveal(grid_geometry);
        let gx = grid_extent_at(l, inp, 0);
        let gy = grid_extent_at(l, inp, 1);
        let gz = grid_extent_at(l, inp, 2);
        assert(gx * gy * gz >= 1 && (gx * gy * gz) * bt >= 1) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1 && gz >= 1 && bt >= 32,
        ;
    }
    assert forall|c: int| 0 <= c < ctas implies #[trigger] (TcCtaCtx { c, ..ctx }).wf() by {
        let cc = TcCtaCtx { c, ..ctx };
        assert(0 <= c * bt && c * bt + bt <= ctas * bt) by (nonlinear_arith)
            requires
                0 <= c < ctas,
                bt >= 1,
        ;
        assert(cc.members().len() == bt);
        reveal(TcCtaCtx::wf);
    }
}

pub proof fn lemma_tc_service_execution(ctx: TcCtaCtx)
    requires
        ctx.c == 0,
        tc_plan_valid(&ctx.s, &ctx.p, &ctx.l, ctx.lines(), &ctx.plan, &ctx.pm),
        program_valid(&ctx.p, &ctx.l),
        binding(&ctx.s, &ctx.l, &ctx.inp, ctx.base, ctx.mem),
        grid_geometry(&ctx.s, &ctx.l, &ctx.inp),
        async_service_configured(&ctx.l, &ctx.inp, ctx.svc),
    ensures
        cta_service_execution(&ctx.s, &ctx.p, &ctx.l, &ctx.inp, ctx.grid_ctxs(), ctx.mem, ctx.svc),
{
    lemma_tc_grid(ctx);
    let s = &ctx.s;
    let p = &ctx.p;
    let l = &ctx.l;
    let inp = &ctx.inp;
    let svc = ctx.svc;
    let mem = ctx.mem;
    let lines = ctx.lines();
    let contexts = ctx.grid_ctxs();
    let ctas = grid_ctas(l, inp);
    assert((TcCtaCtx { c: 0, ..ctx }).wf());
    assert forall|c: int, run: Seq<CtaState>|
        0 <= c < ctas && #[trigger] cta_prefix(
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
        &&& exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(s, l, inp, svc, c, place, lines, members, run.last(), ext)
    } by {
        let cc = TcCtaCtx { c, ..ctx };
        assert(cc.wf());
        let _ = lemma_tc_prefix_safe(cc, run);
        let ext = choose|ext: Seq<CtaState>| #[trigger] tc_extension(cc, run.last(), ext);
        assert(cta_extension(s, l, inp, svc, c, cc.place(), lines, cc.members(), run.last(), ext));
    }
    assert forall|cta_runs: Seq<Seq<CtaState>>| #[trigger]
        cta_terminal_family(s, p, l, inp, contexts, mem, svc, cta_runs) implies {
        let traces = cta_family_traces(l, inp, cta_runs);
        let words = merged_cta_global_ideal(cta_runs);
        let init = spec_initial_state_for_program(p, mem);
        &&& conflict_free(traces)
        &&& grid_event_data(traces)
        &&& cta_global_ideal_unique(cta_runs)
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
        reveal(cta_terminal_family);
        assert forall|c: int| 0 <= c < ctas implies exists|g: TcCtaGhost| #[trigger]
            tc_final(TcCtaCtx { c, ..ctx }, #[trigger] cta_runs[c], g) by {
            let cc = TcCtaCtx { c, ..ctx };
            assert(cc.wf());
            let g = lemma_tc_prefix_inv(cc, cta_runs[c]);
            assert(tc_final(cc, cta_runs[c], g));
        }
        let ghosts = Seq::new(
            ctas,
            |c: int|
                choose|g: TcCtaGhost| #[trigger] tc_final(TcCtaCtx { c, ..ctx }, cta_runs[c], g),
        );
        assert forall|c: int| 0 <= c < ctas implies tc_final(
            TcCtaCtx { c, ..ctx },
            #[trigger] cta_runs[c],
            ghosts[c],
        ) by {}
        lemma_tc_terminal_family(ctx, cta_runs, ghosts);
    }
    reveal(cta_service_execution);
}

/// Derive kernel satisfaction from the matched plan and common executable checks.
pub proof fn lemma_tc_kernel_satisfies_spec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: &TcOnlinePlan,
    pm: &TcPrologueMeta,
)
    requires
        tc_plan_valid(s, p, l, kernel_lines(p), plan, pm),
        abi_valid(s, p, l),
        program_valid(p, l),
        block_register_budget(p, l),
        forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> grid_geometry(s, l, &inp),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                binding(s, l, &inp, base, mem),
    ensures
        satisfaction::kernel_satisfies_spec(s, p, l),
{
    let lines = kernel_lines(p);
    assert(spec_valid(s) && l.tensor_maps@.len() > 0 && plan.geo.q_param_id < l.params@.len()
        && l.params@[plan.geo.q_param_id as int].kind is TensorMap) by {
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(TcOnlineSpec::valid);
    }
    assert(needs_cta(lines)) by {
        reveal(tc_plan_valid);
        reveal(tc_prologue_valid);
        let k = pm.bar0_pc as int;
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
        reveal(binding);
        reveal(execution);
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
            lemma_tc_service_execution(
                TcCtaCtx {
                    s: *s,
                    p: *p,
                    l: *l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    c: 0,
                    plan: *plan,
                    pm: *pm,
                },
            );
        }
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
        let _ = l.params@[plan.geo.q_param_id as int];
        assert(false);
    }
}

/// Certify a two-stage rescaling program using the already lowered PTX.
pub(crate) fn verify_tc_online(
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
    if !check_abi_valid(s, p, l, &module.lines) || !check_program_valid(p, l, module)
        || !check_grid_geometry(s, l) || !check_binding_realizable(s, l) {
        return false;
    }
    let Some(sp) = extract_tc_online_spec(s) else {
        return false;
    };
    let Some((plan, pm)) = extract_tc_online_plan(s, p, l, &module.lines, &sp) else {
        return false;
    };
    proof {
        lemma_tc_kernel_satisfies_spec(s, p, l, &plan, &pm);
    }
    true
}

} // verus!
