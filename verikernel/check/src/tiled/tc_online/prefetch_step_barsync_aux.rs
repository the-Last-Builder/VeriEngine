//! Accumulator and epilogue preservation at the initial CTA synchronization.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use crate::tiled::pipeline::cta_common::*;
use vstd::prelude::*;

verus! {

/// Helper: `count_unarrived(s, n) == n` when `s[0..n]` is all `false`.
pub proof fn lemma_count_unarrived_all_false(s: Seq<bool>, n: nat)
    requires
        n <= s.len(),
        forall|u: int| 0 <= u < n ==> !s[u],
    ensures
        count_unarrived(s, n) == n,
    decreases n,
{
    if n > 0 {
        lemma_count_unarrived_all_false(s, (n - 1) as nat);
    }
}

/// Isolated `pf_acc_inv` + `pf_epi_inv` after `BarSync` (`phase 0 -> 1`).
pub(super) proof fn lemma_pf_barsync_acc_epi_ok(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_comp_bounds(plan).0 >= plan.wait_full_pc + 2,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_acc_inv(se, plan, gp.g, sp.pre),
        pf_epi_inv(se, plan, gp.g, sp.pre),
        se.rc.lay == plan.lay && gp.g.phase == 0 && gp.g.ring.cons_k == 0 && gp.g2.phase == 1,
        gp.g2 == (PrefetchGhost { phase: 1nat, ring: pf_ring_init_state(se.rc.lay), ..gp.g }),
        plan.barsync_pc + 1 < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.wait_full_pc + 2
            && plan.wait_full_pc + 2 < plan.loop_exit_pc,
        se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 128 && 1 <= se.rc.lay.n_blks <= 4,
        !se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 32,
        (plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi(),
        sp.pre.threads.len() == se.rc.lay.num_threads as nat,
        sp.post.threads.len() == se.rc.lay.num_threads as nat,
        sp.post.consumer_cursor.len() == se.rc.lay.num_threads as nat,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> (#[trigger] sp.pre.threads[u]).pc == plan.barsync_pc,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> (#[trigger] sp.post.threads[u]).pc == plan.barsync_pc
                + 1,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> (#[trigger] sp.post.consumer_cursor[u]) == Map::<
                int,
                nat,
            >::empty(),
        sp.post.pending_stores == sp.pre.pending_stores && sp.post.pending_wgmmas
            == sp.pre.pending_wgmmas && sp.post.next_bulk_group == sp.pre.next_bulk_group
            && sp.post.events == sp.pre.events && sp.post.global_ideal == sp.pre.global_ideal,
    ensures
        pf_acc_inv(se, plan, gp.g2, sp.post),
        pf_epi_inv(se, plan, gp.g2, sp.post),
{
    assert(pf_acc_regs_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_regs_inv);
        let n = se.rc.lay.num_threads as nat;
        assert forall|t: int| 0 <= t < n implies sp.post.threads[t].pc < plan.loop_hdr_pc by {
            assert(sp.post.threads[t].pc == plan.barsync_pc + 1);
        }
    }
    assert(pf_acc_wgmma_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_wgmma_inv);
        assert(gp.g2.ring.cons_k == 0 && sp.post.threads[0].pc == plan.barsync_pc + 1);
    }
    assert(pf_acc_mma_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_mma_inv);
        assert(gp.g2.ring.cons_k == 0 && sp.post.threads[0].pc == plan.barsync_pc + 1);
    }
    let rc = se.rc;
    assert(pf_epi_scalar_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_epi_scalar_inv);
        if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
            assert(forall|k: int|
                0 <= k < store_sites@.len() ==> (#[trigger] store_sites@[k]).pc > plan.barsync_pc
                    + 1) by {
                reveal(pf_epi_valid);
            }
            assert forall|u: int| 0 <= u < 32 implies #[trigger] gp.g2.scalar_stored[u] == 0nat
                && pf_scalar_before(store_sites@, sp.pre.threads[u].pc) == 0nat && pf_scalar_before(
                store_sites@,
                sp.post.threads[u].pc,
            ) == 0nat by {
                lemma_pf_scalar_before_zero_le(
                    store_sites@,
                    sp.pre.threads[u].pc,
                    (plan.barsync_pc + 1) as nat,
                );
                lemma_pf_scalar_before_zero_le(
                    store_sites@,
                    sp.post.threads[u].pc,
                    (plan.barsync_pc + 1) as nat,
                );
                assert(gp.g.scalar_stored[u] == pf_scalar_before(
                    store_sites@,
                    sp.pre.threads[u].pc,
                ));
            }
        }
    }
    assert(pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_epi_tma_smem_inv);
        if let PrefetchFlavor::WgmmaTmaEpi {
            epi_cvt_sites,
            epi_st_sites,
            epi_fence_pc,
            epi_arrive_pc,
            epi_wait_pc,
            epi_br_pc,
            ..
        } = plan.flavor {
            assert(epi_fence_pc > plan.barsync_pc + 1 && epi_arrive_pc > plan.barsync_pc + 1
                && epi_wait_pc > plan.barsync_pc + 1 && epi_br_pc > plan.barsync_pc + 1
                && epi_st_sites@.len() == 4 * (rc.lay.n_blks as int) && (forall|sc: int|
                0 <= sc < epi_st_sites@.len() ==> (#[trigger] epi_st_sites@[sc]).pc
                    > plan.barsync_pc + 1)) by {
                reveal(pf_epi_valid);
            }
            assert forall|t: int| 0 <= t < 128 implies !gp.g.epi_fenced[t] by {
                assert(sp.pre.threads[t].pc == plan.barsync_pc);
            }
            assert forall|g_w: int| 0 <= g_w < 4 implies gp.g.epi_st_done[g_w] == 0nat by {
                if gp.g.epi_st_done[g_w] > 0 {
                    assert(sp.pre.threads[32 * g_w + 0].pc > epi_st_sites@[0].pc);
                }
            }
            assert forall|g_w: int, lane: int, sc: int|
                0 <= g_w < 4 && 0 <= lane < 32 && 0 <= sc < 4 * (rc.lay.n_blks as int) implies ((
            #[trigger] sp.post.threads[32 * g_w + lane]).pc > (#[trigger] epi_st_sites@[sc]).pc
                <==> sc < gp.g2.epi_st_done[g_w]) by {
                assert(sp.post.threads[32 * g_w + lane].pc == plan.barsync_pc + 1);
            }
            assert forall|sc: int, ri: int|
                0 <= sc < 4 * (rc.lay.n_blks as int) && 0 <= ri < 4 implies (
            #[trigger] epi_cvt_sites@[4 * sc + ri]).pc > plan.barsync_pc + 1 by {
                reveal(pf_epi_valid);
                assert(epi_st_sites@[sc].pc > plan.barsync_pc + 1);
            }
            let arr = Seq::new(128, |u: int| sp.post.threads[u].pc > epi_arrive_pc);
            assert forall|u: int| 0 <= u < 128 implies !arr[u] by {
                assert(sp.post.threads[u].pc == plan.barsync_pc + 1);
            }
            lemma_count_unarrived_all_false(arr, 128);
        }
    }
    lemma_pf_tma_stores_before_exit(se, plan, gp, sp);
}

} // verus!
