//! Universal prefix induction, canonical finite drain schedule (`exists|ext| cta_extension`),
//! and terminal family satisfaction (`kernel_satisfies_spec`).
pub mod collective;
pub mod control;
pub mod convergence;
pub mod credit;
pub mod family;
pub mod grid;
pub mod prefix;
pub mod progress;
pub mod rank;
pub mod safety;
pub mod selection;
pub mod service;
pub mod single;
pub mod terminal;
pub mod tile_owner;
pub mod wait;

use super::plan_valid::*;
use super::slot_ownership::*;
use super::{WgCtx, WgPlan};
use crate::tiled::ctx::TiledVerifyCtx;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::{self, grid as static_grid, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Universal invariant & safety over every reachable CTA execution prefix.
pub proof fn lemma_wg_prefix_inv(ctx: WgCtx, plan: WgPlan, run: Seq<CtaState>) -> (g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        cta_prefix(&ctx.s, &ctx.p, &ctx.l, &ctx.inp, ctx.svc, ctx.c, ctx.members, ctx.mem, run),
    ensures
        wg_cta_inv(ctx, plan, run.last(), g),
        cta_state_safe(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            run.last(),
        ),
{
    let g = prefix::lemma_prefix(ctx, plan, run);
    safety::lemma_safe(ctx, plan, run.last(), g);
    g
}

/// Canonical finite drain schedule from any invariant CTA state to `cta_terminal`.
pub proof fn lemma_wg_canonical_drain(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
    ensures
        exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st,
                ext,
            ),
    decreases
            rank::rank(ctx, plan, st, g).0,
            rank::rank(ctx, plan, st, g).1,
            rank::rank(ctx, plan, st, g).2,
            rank::rank(ctx, plan, st, g).3,
            rank::rank(ctx, plan, st, g).4,
{
    if cta_terminal(ctx.lines(), st) {
        let ext = seq![st];
        assert(cta_extension(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            st,
            ext,
        ));
    } else {
        let (post, g2) = progress::lemma_progress(ctx, plan, st, g);
        lemma_wg_canonical_drain(ctx, plan, post, g2);
        let tail = choose|ext: Seq<CtaState>| #[trigger]
            cta_extension(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                post,
                ext,
            );
        let ext = seq![st] + tail;
        assert(ext.last() == tail.last());
        assert forall|i: int| 0 <= i && i + 1 < ext.len() implies cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            #[trigger] ext[i],
            ext[i + 1],
        ) by {
            assert(ext[i + 1] == tail[i]);
            if i > 0 {
                assert(ext[i] == tail[i - 1]);
            }
        }
        assert(cta_extension(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            st,
            ext,
        ));
    }
}

/// Top-level satisfaction theorem connecting a valid `WgPlan` to `kernel_satisfies_spec`.
pub proof fn lemma_wg_plan_satisfies_spec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
)
    requires
        wg_plan_valid(s, p, l, plan),
    ensures
        verikernel_model::satisfaction::kernel_satisfies_spec(s, p, l),
{
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    let lines = kernel_lines(p);
    assert(spec_valid(s) && l.tensor_maps@.len() >= 2 && (plan.layout.a_param_id as int)
        < l.params@.len() && (l.params@[plan.layout.a_param_id as int].kind is TensorMap)) by {
        reveal(wg_layout_valid);
        let _ = l.tensor_maps@[plan.layout.a_map_id as int];
        let _ = l.tensor_maps@[plan.layout.b_map_id as int];
    }
    assert(needs_cta(lines)) by {
        reveal(wg_pcs_valid);
        let k = plan.pcs.bar_sync_pc as int;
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
            let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp, base, mem, choices, svc };
            reveal(TiledVerifyCtx::wf);
            family::lemma_service(vc, plan);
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
        let _ = l.params@[plan.layout.a_param_id as int];
        assert(false);
    }
}

} // verus!
