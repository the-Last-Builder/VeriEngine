//! Queue decreases when a pending load completes or the oldest committed store advances.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_progress_async::*;
use super::prefetch_progress_history::*;
use super::prefetch_progress_rank::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_service_ex::*;
use super::prefetch_step_epi_retire::*;
use super::prefetch_step_epi_snapshot::*;
use super::prefetch_step_frame::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_store_work(a: CtaState) -> nat {
    let q = a.pending_stores;
    2 * q.len() + if q.len() > 0 && !q[0].smem_read_done {
        1nat
    } else {
        0nat
    }
}

/// Only load service can shorten the input queue.
proof fn lemma_load_frame(se: PfStepEnv, sp: PfStepPair)
    requires
        pf_step(se, sp.pre, sp.post),
        sp.post.pending_loads.len() < sp.pre.pending_loads.len(),
    ensures
        sp.pre.threads == sp.post.threads,
        sp.pre.warp_branch_history == sp.post.warp_branch_history,
        sp.pre.wg_branch_history == sp.post.wg_branch_history,
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let n = a.pending_loads.len();
    assert forall|t: int| #[trigger]
        cta_step_single_thread(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            se.lines,
            se.contexts,
            a,
            b,
            t,
        ) implies b.pending_loads.len() >= n by {
        reveal(cta_step_single_thread);
    }
    assert forall|w: int, pc: nat| #[trigger]
        cta_step_warp(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            se.contexts,
            a,
            b,
            w,
            pc,
        ) implies b.pending_loads.len() == n by {
        reveal(cta_step_warp);
    }
    assert forall|w: int, pc: nat| #[trigger]
        cta_step_warpgroup(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            a,
            b,
            w,
            pc,
        ) implies b.pending_loads.len() == n by {
        reveal(cta_step_warpgroup);
    }
    assert forall|i: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&rc.s, &rc.l, a, b, i, sb, si) implies b.pending_loads.len()
        == n by {
        reveal(cta_step_tma_store_read);
    }
    assert forall|i: int, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            &rc.s,
            &rc.l,
            &rc.inp,
            se.contexts,
            a,
            b,
            i,
            ev,
        ) implies b.pending_loads.len() == n by {
        reveal(cta_step_tma_retire);
    }
    assert forall|i: int, ch: u32, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(&rc.s, &rc.l, &rc.inp, se.contexts, a, b, i, ch, ev) implies b.threads
        == a.threads && b.warp_branch_history == a.warp_branch_history && b.wg_branch_history
        == a.wg_branch_history by {
        reveal(cta_step_tma_service);
    }
    reveal(cta_step);
}

pub(super) proof fn lemma_finish_load(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        a.pending_loads.len() > 0,
    ensures
        pf_step(se, a, b),
        pf_sum(plan, b, se.contexts.len()) == pf_sum(plan, a, se.contexts.len()),
        b.pending_loads.len() < a.pending_loads.len(),
{
    lemma_pc_bounds(se, p, plan, g, a);
    assert(a.global_ideal == Map::<int, Cut>::empty() && a.threads[0].mem == se.rc.mem) by {
        reveal(pf_events_inv);
    }
    let (b, rs) = lemma_pf_tma_service_exists(se, g.ring, a);
    let sp = PfStepPair { pre: a, post: b };
    lemma_load_frame(se, sp);
    lemma_static_sum(plan, sp, se.contexts.len());
    b
}

proof fn lemma_snap_drop(se: PfStepEnv, plan: &PrefetchPlan, sp: PfStepPair)
    requires
        pf_snapshot(se, sp, 0),
        sp.pre.pending_stores.len() > 0,
    ensures
        pf_store_work(sp.post) < pf_store_work(sp.pre),
        sp.post.pending_loads == sp.pre.pending_loads,
        pf_sum(plan, sp.post, se.contexts.len()) == pf_sum(plan, sp.pre, se.contexts.len()),
{
    reveal(cta_step_tma_store_read);
    assert(sp.post.pending_stores[0].smem_read_done);
    lemma_static_sum(plan, sp, se.contexts.len());
}

proof fn lemma_retire_drop(se: PfStepEnv, plan: &PrefetchPlan, sp: PfStepPair)
    requires
        pf_retire(se, sp, 0),
        sp.pre.pending_stores.len() > 0,
        sp.pre.pending_stores[0].issuer == 0,
        sp.pre.threads.len() == se.contexts.len(),
        se.contexts.len() > 0,
    ensures
        pf_store_work(sp.post) < pf_store_work(sp.pre),
        sp.post.pending_loads == sp.pre.pending_loads,
        pf_sum(plan, sp.post, se.contexts.len()) == pf_sum(plan, sp.pre, se.contexts.len()),
{
    reveal(cta_step_tma_retire);
    let a = sp.pre;
    let b = sp.post;
    assert(b.pending_stores.len() + 1 == a.pending_stores.len());
    assert forall|t: int| 0 <= t < se.contexts.len() implies (#[trigger] b.threads[t]).pc
        == a.threads[t].pc && b.threads[t].p == a.threads[t].p by {
        if t != 0 {
            assert(b.threads[t] == a.threads[t]);
        }
    }
    lemma_static_sum(plan, sp, se.contexts.len());
}

pub(super) proof fn lemma_finish_store(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        a.pending_stores.len() > 0,
        pf_at_bulk(plan, a.threads[0].pc),
    ensures
        pf_step(se, a, b),
        pf_sum(plan, b, se.contexts.len()) == pf_sum(plan, a, se.contexts.len()),
        b.pending_loads == a.pending_loads,
        pf_store_work(b) < pf_store_work(a),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pending_store(se, p, plan, g, a, 0);
    if !a.pending_stores[0].smem_read_done {
        let (b, sb, si) = lemma_pf_tma_store_read_step(se, p, plan, g, a, 0);
        lemma_snapshot_witness(se, PfStepPair { pre: a, post: b }, 0, sb, si);
        lemma_snap_drop(se, plan, PfStepPair { pre: a, post: b });
        b
    } else {
        let (b, h, ev) = lemma_pf_tma_retire_step(se, p, plan, g, a, 0);
        lemma_retire_witness(se, PfStepPair { pre: a, post: b }, 0, ev);
        lemma_retire_drop(se, plan, PfStepPair { pre: a, post: b });
        b
    }
}

} // verus!
