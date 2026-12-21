//! Generic to async publication and the epilogue barrier arrival.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_local::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_ring::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_sync::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring::*;
use super::prefetch_sym_file::*;
use super::tma_epi_fence::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

spec fn pf_fence_post(a: CtaState, t: int) -> CtaState {
    let th = a.threads[t];
    let clk = a.vclock[t][t] + 1;
    CtaState {
        threads: a.threads.update(t, spec_with_pc(th, th.pc + 1)),
        smem_last_write: spec_fence_next_last_write(a, t, clk),
        smem_unpublished_generic: spec_fence_next_unpub(a, t),
        barrier_released: next_barrier_released(a, t),
        barrier_release_clock: next_barrier_release_clock(a, t, clk),
        vclock: a.vclock.update(t, vclock_tick(a.vclock[t], t)),
        ..a
    }
}

proof fn lemma_pf_fence_raw(se: PfStepEnv, a: CtaState, t: int) -> (b: CtaState)
    requires
        se.contexts.len() == 128,
        cta_state_shapes(a, 128),
        0 <= t < 128,
        a.threads[t].pc < se.lines.len(),
        se.lines[a.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
    ensures
        pf_single_step(se, a, b, t),
        b == pf_fence_post(a, t),
        cta_state_shapes(b, 128),
        forall|x: int, w: int, f: Set<int>| #[trigger]
            tma_epi_byte_causal_ok(a, 0, 128, f, w, x) ==> tma_epi_byte_causal_ok(
                b,
                0,
                128,
                f.insert(t),
                w,
                x,
            ),
{
    let b = lemma_cta_step_fence_proxy_async_exists(pf_epi_ctx(se), a, t);
    assert(pf_single_step(se, a, b, t) && b == pf_fence_post(a, t)) by {
        reveal(cta_step_single_thread);
        assert(!(spec_step(se.lines, se.contexts[t], a.threads[t]) is Next));
    }
    lemma_cta_step_fence_proxy_async(pf_epi_ctx(se), a, b, t, 0, 128);
    b
}

proof fn lemma_pf_fence_ring(rc: PfRingCtx, rs: PfRingState, sp: PfStepPair, t: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        rc.lay.num_threads == 128,
        pf_ring_inv(rc, rs, sp.pre),
        cta_state_shapes(sp.pre, 128),
        0 <= t < 128,
        sp.post == pf_fence_post(sp.pre, t),
    ensures
        pf_ring_inv(rc, rs, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    assert forall|i: nat, x: int| #[trigger] pf_slot_byte(rc, i, x) implies pf_kept(sp, x)
        && b.smem_last_reads.get(x) == a.smem_last_reads.get(x) by {
        reveal(pf_ring_slot_tracking);
        assert(!a.smem_last_write.dom().contains(x) && !a.smem_unpublished_generic.dom().contains(
            x,
        ));
        reveal(spec_fence_next_last_write);
        reveal(spec_fence_next_unpub);
    }
    assert forall|u: int, x: int|
        0 <= u < 128 && barrier_visible_to(a, u, x) implies #[trigger] barrier_visible_to(
        b,
        u,
        x,
    ) by {
        let j = a.barrier_init_owner[x] as int;
        assert(b.vclock[u][j] >= a.vclock[u][j]);
    }
    lemma_pf_ring_change(rc, rs, sp);
}

pub(super) proof fn lemma_pf_fence_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_fence_pc,
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    let pc = a.threads[t].pc as int;
    assert(se.lines[pc] == (FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta })
        && pf_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[pc + 1])) by {
        reveal(pf_epi_valid);
    }
    let b = lemma_pf_fence_raw(se, a, t);
    let h = PrefetchGhost { epi_fenced: g.epi_fenced.update(t, true), ..g };
    let gp = PfGhostPair { g, g2: h };
    let sp = PfStepPair { pre: a, post: b };
    lemma_pf_fence_ring(se.rc, g.ring, sp, t);
    lemma_pf_sym_pc(se, plan, gp, sp, t);
    lemma_pf_fenced_set_update(g.epi_fenced, t);
    assert forall|w: int, x: int| #[trigger] pf_published(plan, gp, sp, w, x) by {
        reveal(spec_fence_next_last_write);
        reveal(spec_fence_next_unpub);
        if a.smem_unpublished_generic.dom().contains(x) && spec_smem_write_observed(a, t, x) {
            assert(b.smem_last_write[x].0 == t);
        }
    }
    assert(pf_publish_clocks(se.rc, plan, gp, sp));
    lemma_pf_sync_finish(se, p, plan, gp, sp, t);
    assert(exists|other: PrefetchGhost| pf_cta_inv(se, plan, other, b));
    (b, h)
}

proof fn lemma_pf_arrival_frame(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
    target: MbarTarget,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        0 <= t < 128,
        se.contexts.len() == 128,
        cta_state_shapes(sp.pre, 128),
        sp.pre.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
        sp.pre.threads[t].pc < se.lines.len(),
        se.lines[sp.pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target },
        }),
        resolve_mbar_target(&se.rc.l, se.rc.place, sp.pre.threads[t], target) == Some(
            pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
        ),
        pf_single_step(se, sp.pre, sp.post, t),
        gp.g2 == (PrefetchGhost {
            ring: PfRingState { epi_arrived: gp.g.ring.epi_arrived + 1, ..gp.g.ring },
            ..gp.g
        }),
    ensures
        pf_sync_changes(se, plan, gp, sp, t),
        cta_state_shapes(sp.post, 128),
        sp.post.threads == sp.pre.threads.update(
            t,
            spec_with_pc(sp.pre.threads[t], sp.pre.threads[t].pc + 1),
        ),
        forall|u: int, j: int|
            0 <= u < 128 && 0 <= j < 128 ==> (#[trigger] sp.post.vclock[u][j])
                >= sp.pre.vclock[u][j],
        forall|x: int| #[trigger] pf_kept(sp, x),
{
    lemma_pf_stage_order(se, plan);
    reveal(cta_step_single_thread);
    assert(!(spec_step(se.lines, se.contexts[t], sp.pre.threads[t]) is Next));
}

pub(super) proof fn lemma_pf_arrive_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    let pc = a.threads[t].pc as int;
    let target = plan.flavor->WgmmaTmaEpi_epi_arrive_target;
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_arrived_count(se, plan, g, a, t);
    assert(se.lines[pc] == (FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } })
        && pf_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[pc + 1]) && pf_mbar_matches(
        plan.sym_at@[pc],
        target,
        plan.lay.epi_bar_region->Some_0,
        0,
        0,
        0,
    )) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_epi_target(se, plan, g, a, t, target);
    let (b, rs) = lemma_pf_step_arrive_epi(se, g.ring, a, t, target);
    let h = PrefetchGhost { ring: rs, ..g };
    let gp = PfGhostPair { g, g2: h };
    let sp = PfStepPair { pre: a, post: b };
    lemma_pf_arrival_frame(se, plan, gp, sp, t, target);
    lemma_pf_sym_pc(se, plan, gp, sp, t);
    lemma_pf_kept_causal(plan, gp, sp);
    assert(pf_publish_clocks(se.rc, plan, gp, sp));
    lemma_pf_sync_finish(se, p, plan, gp, sp, t);
    assert(exists|other: PrefetchGhost| pf_cta_inv(se, plan, other, b));
    (b, h)
}

} // verus!
