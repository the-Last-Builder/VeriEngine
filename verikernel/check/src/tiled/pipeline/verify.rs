//! Top-level multi-stage contraction pipeline verifier assembling
//! `prelude` + `contraction` + `plan_extract` + per-CTA prefix/progress proofs
//! (`cta_wgmma`, `cta_mma`) + `cta_terminal::lemma_pipe_terminal_family` into
//! `verikernel_model::satisfaction::kernel_satisfies_spec`.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma::*;
use super::cta_terminal::*;
use super::cta_wgmma::*;
use super::plan::*;
use super::plan_extract::*;
use super::plan_lemmas::*;
use super::ring_layout::*;
use crate::tiled::contraction::*;
use crate::tiled::ctx::*;
use crate::tiled::prelude::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::encoding::*;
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

/// Assemble `general::cta_service_execution` for one binding and configured
/// `AsyncService` from per-CTA prefix/safety/progress and terminal-family proofs.
proof fn lemma_pipeline_cta_service_exec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
    ensures
        cta_service_execution(s, p, l, inp, grid_contexts(l, inp, base, choices), mem, svc),
{
    let lines = kernel_lines(p);
    let contexts = grid_contexts(l, inp, base, choices);
    let ctas = grid_ctas(l, inp);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(ctas > 0 && block_threads(l) == plan.rl.num_threads as nat && block_threads(l) % 32 == 0
        && contexts.len() == grid_threads(l, inp) > 0) by {
        reveal(grid_geometry);
        reveal(PipelinePlan::geo_valid);
        reveal(RingLayout::valid);
        let gx = grid_extent_at(l, inp, 0);
        let gy = grid_extent_at(l, inp, 1);
        let gz = grid_extent_at(l, inp, 2);
        let bt = block_threads(l);
        assert(bt == plan.rl.num_threads as nat && (bt == 128 || bt == 32));
        assert(ctas == gx * gy * gz && grid_threads(l, inp) == ctas * bt);
        assert(gx * gy * gz >= 1 && (gx * gy * gz) * bt >= 1) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1 && gz >= 1 && bt >= 32,
        ;
    }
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
        let pc = lemma_pipeline_ctx_intro(s, p, l, inp, base, mem, choices, svc, plan, c);
        let _ = match plan.kind {
            PipelineKind::WgmmaSs { .. } => lemma_wgmma_cta_prefix_ok(pc, run),
            PipelineKind::MmaSync { .. } => lemma_mma_cta_prefix_ok(pc, run),
        };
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
        assert forall|c: int| 0 <= c < ctas implies exists|g: PipeGhost|
            #![trigger pipe_events_ok(s, l, inp, base, cta_members(l, contexts, c)[0], plan, cta_runs[c].last(), g)]
            {
                let run = #[trigger] cta_runs[c];
                let members = cta_members(l, contexts, c);
                &&& run.len() >= 1
                &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
                &&& (forall|t: int|
                    0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                        == plan.ret_pc as nat)
                &&& pipe_events_ok(s, l, inp, base, members[0], plan, run.last(), g)
            } by {
            let run = cta_runs[c];
            let pc = lemma_pipeline_ctx_intro(s, p, l, inp, base, mem, choices, svc, plan, c);
            let g = match plan.kind {
                PipelineKind::WgmmaSs { .. } => lemma_wgmma_cta_prefix_ok(pc, run),
                PipelineKind::MmaSync { .. } => lemma_mma_cta_prefix_ok(pc, run),
            };
            assert(pipe_events_ok(
                s,
                l,
                inp,
                base,
                cta_members(l, contexts, c)[0],
                plan,
                run.last(),
                g,
            ));
        }
        let ghosts = Seq::new(
            ctas as nat,
            |c: int|
                choose|g: PipeGhost|
                    #![trigger pipe_events_ok(s, l, inp, base, cta_members(l, contexts, c)[0], plan, cta_runs[c].last(), g)]
                    {
                        let run = cta_runs[c];
                        let members = cta_members(l, contexts, c);
                        &&& run.len() >= 1
                        &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
                        &&& (forall|t: int|
                            0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                                == plan.ret_pc as nat)
                        &&& pipe_events_ok(s, l, inp, base, members[0], plan, run.last(), g)
                    },
        );
        let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp: *inp, base, mem, choices, svc };
        assert(vc.wf() && vc.contexts() == contexts) by {
            reveal(TiledVerifyCtx::wf);
        }
        lemma_pipe_terminal_family(vc, plan, cta_runs, ghosts);
        let traces = cta_family_traces(l, inp, cta_runs);
        assert(traces == cta_family_traces(&vc.l, &vc.inp, cta_runs));
        assert forall|t: int| 0 <= t < traces.len() implies accesses_allowed(
            s,
            inp,
            contexts[t],
            #[trigger] traces[t],
        ) by {
            assert(traces[t] == cta_family_traces(&vc.l, &vc.inp, cta_runs)[t]);
        }
        assert forall|after: Map<int, int>| #[trigger] grid_completion(mem, after, traces) implies {
            let init = spec_initial_state_for_program(p, mem);
            let words = merged_cta_global_ideal(cta_runs);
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
        } by {
            assert(grid_completion(vc.mem, after, cta_family_traces(&vc.l, &vc.inp, cta_runs)));
            assert(spec_initial_state_for_program(&vc.p, vc.mem) == spec_initial_state_for_program(
                p,
                mem,
            ));
        }
    }
    reveal(cta_service_execution);
}

/// Bridge a verified `PipelinePlan` and general prelude checks to top-level
/// `verikernel_model::satisfaction::kernel_satisfies_spec(s, p, l)`.
proof fn lemma_pipeline_kernel_satisfies_spec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: &PipelinePlan,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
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
    assert(spec_valid(s) && l.tensor_maps@.len() >= 2 && (plan.rl.a_param_id as int)
        < l.params@.len() && (l.params@[plan.rl.a_param_id as int].kind is TensorMap)) by {
        reveal(PipelinePlan::geo_valid);
        let _ = l.tensor_maps@[plan.rl.a_map_id as int];
        let _ = l.tensor_maps@[plan.rl.b_map_id as int];
    }
    assert(needs_cta(lines)) by {
        reveal(PipelinePlan::sites_valid);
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
            lemma_pipeline_cta_service_exec(s, p, l, &inp, base, mem, choices, svc, plan);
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
        let _ = l.params@[plan.rl.a_param_id as int];
        assert(false);
    }
}

/// Executable multi-stage contraction pipeline verifier.
pub(crate) fn verify_contraction_pipeline(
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
    let Some(cs) = match_contraction_spec(s) else {
        return false;
    };
    let Some(plan) = extract_pipeline_plan(s, p, l, &module.lines, cs) else {
        return false;
    };
    proof {
        lemma_pipeline_kernel_satisfies_spec(s, p, l, &plan);
    }
    true
}

} // verus!
