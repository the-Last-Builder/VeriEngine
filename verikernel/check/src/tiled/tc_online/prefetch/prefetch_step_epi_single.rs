//! Control, publication and store frames for single-thread epilogue steps.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_pure_aux::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_arrived(a: CtaState, ap: usize) -> Seq<bool> {
    Seq::new(128, |u: int| a.threads[u].pc > ap)
}

pub(super) proof fn lemma_pf_arrived_count(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        pf_epi_tma_smem_inv(se, plan, g, a),
        g.phase == 1,
        0 <= t < 128,
    ensures
        ({
            let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
            &&& g.ring.epi_arrived + count_unarrived(pf_arrived(a, ap), 128) == 128
            &&& (a.threads[t].pc <= ap ==> g.ring.epi_arrived < 128)
        }),
{
    reveal(pf_epi_tma_smem_inv);
    lemma_count_unarrived_bound(pf_arrived(a, plan.flavor->WgmmaTmaEpi_epi_arrive_pc), 128, t);
}

pub(super) proof fn lemma_pf_all_fenced(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        pf_epi_tma_smem_inv(se, plan, g, a),
        g.phase == 1,
        g.epi_fenced.len() == 128,
        g.ring.epi_arrived == 128,
        pf_epi_valid(plan, &se.rc.l, se.lines),
    ensures
        forall|j: int|
            0 <= j < 128 ==> (#[trigger] a.threads[j]).pc > plan.flavor->WgmmaTmaEpi_epi_arrive_pc
                && pf_fenced_set(g.epi_fenced).contains(j),
{
    lemma_pf_stage_order(se, plan);
    assert forall|j: int| 0 <= j < 128 implies (#[trigger] a.threads[j]).pc
        > plan.flavor->WgmmaTmaEpi_epi_arrive_pc && pf_fenced_set(g.epi_fenced).contains(j) by {
        lemma_pf_arrived_count(se, plan, g, a, j);
        reveal(pf_epi_tma_smem_inv);
        lemma_pf_fenced_set_contains(g.epi_fenced, j);
    }
}

pub(super) open spec fn pf_one_stage(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
) -> bool {
    let f = plan.flavor;
    let a = sp.pre;
    let b = sp.post;
    let g = gp.g;
    let h = gp.g2;
    let pc = a.threads[t].pc;
    let fp = f->WgmmaTmaEpi_epi_fence_pc;
    let ap = f->WgmmaTmaEpi_epi_arrive_pc;
    let wp = f->WgmmaTmaEpi_epi_wait_pc;
    let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
    &&& pf_epi_shapes_inv(se.rc, h)
    &&& h.acc_words == g.acc_words && h.acc_ideals == g.acc_ideals
    &&& h.epi_st_done == g.epi_st_done
    &&& h.epi_fenced == if pc == fp {
        g.epi_fenced.update(t, true)
    } else {
        g.epi_fenced
    }
    &&& h.ring.epi_arrived == g.ring.epi_arrived + if pc == ap {
        1nat
    } else {
        0nat
    }
    &&& pc != f->WgmmaTmaEpi_epi_br_pc && pc != wp + 1
    &&& b.threads[t].pc == pc + 1
    &&& (forall|sc: int|
        0 <= sc < pf_st_sites(plan).len() ==> (#[trigger] pf_st_sites(plan)[sc]).pc != pc)
    &&& (forall|u: int|
        0 <= u < 128 && u != t ==> (#[trigger] b.threads[u]) == a.threads[u] && b.packed_regs[u]
            == a.packed_regs[u] && b.consumer_cursor[u] == a.consumer_cursor[u] && h.th_ew_passed[u]
            == g.th_ew_passed[u])
    &&& (if pc == wp {
        &&& spec_current_p(b.threads[t], f->WgmmaTmaEpi_epi_wait_pred) == Ok(h.th_ew_passed[t])
        &&& (if b.consumer_cursor[t].dom().contains(eb) {
            b.consumer_cursor[t][eb]
        } else {
            0nat
        }) == if h.th_ew_passed[t] {
            1nat
        } else {
            0nat
        }
    } else {
        b.consumer_cursor[t] == a.consumer_cursor[t]
    })
    &&& pf_unwritten_regs(se, sp, t)
    &&& (forall|i: int|
        0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc == pc
            ==> pf_packed_pair(se, h, b, t, pf_cv_sites(plan)[i], i))
    &&& pf_publish_clocks(se.rc, plan, gp, sp)
    &&& (forall|w: int, x: int| #[trigger] pf_published(plan, gp, sp, w, x))
}

proof fn lemma_pf_one_stage(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        gp.g.phase == 1,
        se.rc.lay.num_threads == 128,
        0 <= t < 128,
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        pf_one_stage(se, plan, gp, sp, t),
    ensures
        pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let g = gp.g;
    let h = gp.g2;
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
    lemma_pf_stage_order(se, plan);
    lemma_pf_arrived_count(se, plan, g, a, t);
    let arr = pf_arrived(a, ap);
    if a.threads[t].pc == ap {
        assert(pf_arrived(b, ap) =~= arr.update(t, true));
        lemma_count_unarrived_set_true(arr, 128, t);
    } else {
        assert(pf_arrived(b, ap) =~= arr);
    }
    assert forall|w: int, sc: int|
        0 <= w < 4 && 0 <= sc < h.epi_st_done[w] implies #[trigger] pf_epi_st_chunk_ok(
        se.rc,
        h,
        b,
        ap,
        wp,
        w,
        sc,
    ) by {
        assert(pf_epi_st_chunk_ok(se.rc, g, a, ap, wp, w, sc)) by {
            reveal(pf_epi_tma_smem_inv);
        }
        lemma_pf_keep_chunk(se.rc, plan, gp, sp, w, sc);
    }
    assert(pf_stage_move(se, plan, gp, sp)) by {
        reveal(pf_epi_tma_smem_inv);
        assert forall|w: int, l: int, sc: int|
            0 <= w < 4 && 0 <= l < 32 && 0 <= sc < 4 * plan.lay.n_blks implies ((
        #[trigger] b.threads[32 * w + l]).pc > (#[trigger] pf_st_sites(plan)[sc]).pc <==> sc
            < h.epi_st_done[w]) by {
            assert(a.threads[32 * w + l].pc > pf_st_sites(plan)[sc].pc <==> sc < g.epi_st_done[w]);
        }
    }
    lemma_pf_stage_finish(se, plan, gp, sp);
}

pub(super) open spec fn pf_no_write(gp: PfGhostPair, sp: PfStepPair) -> bool {
    &&& sp.post.events == sp.pre.events && sp.post.global_ideal == sp.pre.global_ideal
    &&& gp.g2.epi_store_retired == gp.g.epi_store_retired && gp.g2.epi_store_ev_base
        == gp.g.epi_store_ev_base
    &&& gp.g2.scalar_stored == gp.g.scalar_stored && gp.g2.scalar_ev_idx == gp.g.scalar_ev_idx
    &&& sp.post.pending_loads.len() == 0
    &&& forall|u: int| 0 <= u < 128 ==> (#[trigger] sp.post.threads[u]).mem == sp.pre.threads[u].mem
}

pub(super) proof fn lemma_pf_no_issue(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_epi_tma_stores_inv(se, plan, gp.g, sp.pre),
        gp.g.epi_stores_issued == gp.g2.epi_stores_issued,
        gp.g.epi_committed == gp.g2.epi_committed,
        gp.g.epi_waited == gp.g2.epi_waited,
        pf_no_write(gp, sp),
        sp.post.pending_stores == sp.pre.pending_stores,
        sp.post.next_bulk_group == sp.pre.next_bulk_group,
        sp.pre.threads[0].pc == sp.post.threads[0].pc || sp.pre.threads[0].pc + 1
            == sp.post.threads[0].pc <= plan.flavor->WgmmaTmaEpi_epi_br_pc,
    ensures
        pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_stage_order(se, plan);
    if sp.pre.threads[0].pc != sp.post.threads[0].pc {
        lemma_pf_tma_stores_step(plan.flavor->WgmmaTmaEpi_epi_store_sites@, sp.pre.threads[0].pc);
    }
    lemma_pf_stores(se, plan, gp.g, sp.pre);
    lemma_pf_stores(se, plan, gp.g2, sp.post);
    let q = sp.pre.pending_stores;
    assert forall|i: int| 0 <= i < q.len() implies {
        let ps = #[trigger] q[i];
        exists|k: int| #[trigger] pf_pending_block(se.rc, gp.g2, ps, k)
    } by {
        let k = choose|k: int| #[trigger] pf_pending_block(se.rc, gp.g, q[i], k);
        assert(pf_pending_block(se.rc, gp.g2, q[i], k));
    }
    assert(pf_queue(se.rc, gp.g2, q));
    assert(pf_retired(se.rc, gp.g2, sp.post));
}

pub(super) proof fn lemma_pf_tma_finish(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, t),
        plan.flavor is WgmmaTmaEpi,
        se.contexts.len() == 128,
        pf_epi_progress(se, plan, gp, sp),
        pf_no_write(gp, sp),
        pf_sym_inv(se, plan, gp.g2, sp.post),
        pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post),
        pf_one_stage(se, plan, gp, sp, t),
    ensures
        pf_cta_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_one_stage(se, plan, gp, sp, t);
    lemma_pf_epi_frame(se, p, plan, gp, sp, t);
    lemma_pf_events_frame(se, plan, gp, sp);
    reveal(pf_epi_scalar_inv);
}

} // verus!
