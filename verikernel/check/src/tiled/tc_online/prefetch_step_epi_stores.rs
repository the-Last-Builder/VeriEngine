//! Block ownership and event spans for the asynchronous store queue.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_counts::*;
use super::prefetch_step_frame::*;
use super::tma_epi_types::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_box(rc: PfRingCtx, blk: int) -> TmaEpiBox {
    pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, blk as nat)
}

pub(super) open spec fn pf_pending_block(
    rc: PfRingCtx,
    g: PrefetchGhost,
    ps: PendingTmaStore,
    blk: int,
) -> bool {
    let b = pf_box(rc, blk);
    let m_base = (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int);
    let n_base = (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + 64 * blk;
    &&& 0 <= blk < g.epi_stores_issued && !g.epi_store_retired[blk]
    &&& ps.issuer == 0 && ps.map_id == rc.lay.c_map_id
    &&& ps.smem_addr == b.smem_base && ps.total_bytes == 8192
    &&& ps.coords == seq![n_base, m_base]
    &&& ps.group_id == if g.epi_committed {
        Some(0nat)
    } else {
        None
    }
    &&& (ps.smem_read_done ==> ps.snapshot_bytes.len() == 4096 && ps.snapshot_ideals.len() == 4096
        && forall|k: int|
        0 <= k < 4096 ==> pf_out_cell_ok(
            rc,
            b.global_pos(k / 64, k % 64),
            #[trigger] ps.snapshot_bytes[k],
            ps.snapshot_ideals[k],
        ))
}

pub(super) open spec fn pf_queue(rc: PfRingCtx, g: PrefetchGhost, q: Seq<PendingTmaStore>) -> bool {
    &&& (forall|i: int|
        0 <= i < q.len() ==> {
            let ps = #[trigger] q[i];
            exists|blk: int| #[trigger] pf_pending_block(rc, g, ps, blk)
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < q.len() ==> (#[trigger] q[i]).smem_addr != (#[trigger] q[j]).smem_addr)
    &&& (forall|blk: int|
        0 <= blk < g.epi_stores_issued && !(#[trigger] g.epi_store_retired[blk]) ==> exists|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).smem_addr == pf_epi_blk(
                &rc.l,
                rc.place,
                rc.lay,
                blk as nat,
            ))
}

pub(super) open spec fn pf_retired_cell(
    rc: PfRingCtx,
    st: CtaState,
    blk: int,
    k: int,
    base: nat,
) -> bool {
    let r = (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + k / 64;
    let c = (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + 64 * blk + k % 64;
    let ga = pf_out_cell_addr(rc, r, c);
    let e = st.events[0][base as int + k];
    &&& e.is_write && e.addr == ga && e.width == 2
    &&& st.global_ideal.dom().contains(ga)
    &&& pf_out_cell_ok(rc, seq![r, c], e.bytes, st.global_ideal[ga])
}

pub(super) open spec fn pf_retired(rc: PfRingCtx, g: PrefetchGhost, st: CtaState) -> bool {
    let nb = rc.lay.n_blks;
    forall|blk: int|
        0 <= blk < nb && (#[trigger] g.epi_store_retired[blk]) ==> {
            let base = g.epi_store_ev_base[blk];
            &&& blk < g.epi_stores_issued
            &&& base + 4096 <= st.events[0].len()
            &&& (forall|b2: int|
                0 <= b2 < nb && b2 != blk && g.epi_store_retired[b2] ==> base + 4096
                    <= g.epi_store_ev_base[b2] || g.epi_store_ev_base[b2] + 4096 <= base)
            &&& (forall|k: int|
                #![trigger st.events[0][base as int+k]]
                0 <= k < 4096 ==> pf_retired_cell(rc, st, blk, k, base))
        }
}

pub(super) open spec fn pf_bulk_state(plan: &PrefetchPlan, g: PrefetchGhost, st: CtaState) -> bool {
    let f = plan.flavor;
    let pc = st.threads[0].pc;
    &&& g.epi_stores_issued == pf_tma_stores_before(f->WgmmaTmaEpi_epi_store_sites@, pc)
    &&& g.epi_committed == (pc > f->WgmmaTmaEpi_epi_commit_pc)
    &&& g.epi_waited == (pc > f->WgmmaTmaEpi_epi_bulk_wait_pc)
    &&& spec_thread_bulk_group(st.next_bulk_group, 0nat) == if g.epi_committed {
        1nat
    } else {
        0nat
    }
    &&& (g.epi_waited ==> st.pending_stores.len() == 0 && (forall|blk: int|
        0 <= blk < plan.lay.n_blks ==> #[trigger] g.epi_store_retired[blk]))
}

pub(super) proof fn lemma_pf_stores(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
    ensures
        pf_epi_tma_stores_inv(se, plan, g, st) <==> pf_bulk_state(plan, g, st) && pf_queue(
            se.rc,
            g,
            st.pending_stores,
        ) && pf_retired(se.rc, g, st),
{
    let rc = se.rc;
    reveal(pf_epi_tma_stores_inv);
    let q = st.pending_stores;
    if pf_epi_tma_stores_inv(se, plan, g, st) {
        assert forall|i: int| 0 <= i < q.len() implies {
            let ps = #[trigger] q[i];
            exists|blk: int| #[trigger] pf_pending_block(rc, g, ps, blk)
        } by {
            let ps = q[i];
            let blk = choose|blk: int|
                0 <= blk < g.epi_stores_issued && !g.epi_store_retired[blk] && {
                    let b = pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, blk as nat);
                    let m_base = (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int);
                    let n_base = (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + 64 * blk;
                    &&& ps.issuer == 0 && ps.map_id == rc.lay.c_map_id
                    &&& ps.smem_addr == b.smem_base && ps.total_bytes == 8192
                    &&& ps.coords == seq![n_base, m_base]
                    &&& ps.group_id == if g.epi_committed {
                        Some(0nat)
                    } else {
                        None
                    }
                    &&& (ps.smem_read_done ==> ps.snapshot_bytes.len() == 4096
                        && ps.snapshot_ideals.len() == 4096 && forall|k: int|
                        0 <= k < 4096 ==> pf_out_cell_ok(
                            rc,
                            b.global_pos(k / 64, k % 64),
                            #[trigger] ps.snapshot_bytes[k],
                            ps.snapshot_ideals[k],
                        ))
                };
            assert(pf_pending_block(rc, g, ps, blk));
        }
        assert(pf_queue(rc, g, q));
        assert(pf_retired(rc, g, st));
    } else if pf_queue(rc, g, q) && pf_retired(rc, g, st) && pf_bulk_state(plan, g, st) {
        assert forall|i: int| 0 <= i < q.len() implies {
            let ps = #[trigger] q[i];
            exists|blk: int|
                0 <= blk < g.epi_stores_issued && !g.epi_store_retired[blk] && {
                    let b = pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, blk as nat);
                    let m_base = (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int);
                    let n_base = (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + 64 * blk;
                    &&& ps.issuer == 0 && ps.map_id == rc.lay.c_map_id
                    &&& ps.smem_addr == b.smem_base && ps.total_bytes == 8192
                    &&& ps.coords == seq![n_base, m_base]
                    &&& ps.group_id == if g.epi_committed {
                        Some(0nat)
                    } else {
                        None
                    }
                    &&& (ps.smem_read_done ==> ps.snapshot_bytes.len() == 4096
                        && ps.snapshot_ideals.len() == 4096 && forall|k: int|
                        0 <= k < 4096 ==> pf_out_cell_ok(
                            rc,
                            b.global_pos(k / 64, k % 64),
                            #[trigger] ps.snapshot_bytes[k],
                            ps.snapshot_ideals[k],
                        ))
                }
        } by {
            let ps = q[i];
            let blk = choose|blk: int| #[trigger] pf_pending_block(rc, g, ps, blk);
            assert(0 <= blk < g.epi_stores_issued && !g.epi_store_retired[blk]);
        }
        assert(pf_epi_tma_stores_inv(se, plan, g, st));
    }
}

pub(super) proof fn lemma_pf_queue_entry(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    idx: int,
) -> (blk: int)
    requires
        pf_epi_inv(se, plan, g, st),
        plan.lay == se.rc.lay,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        0 <= idx < st.pending_stores.len(),
    ensures
        plan.flavor is WgmmaTmaEpi,
        plan.loop_exit_pc < st.threads[0].pc,
        pf_pending_block(se.rc, g, st.pending_stores[idx], blk),
        g.epi_stores_issued <= se.rc.lay.n_blks,
        !g.epi_waited,
{
    assert(plan.flavor is WgmmaTmaEpi) by {
        reveal(pf_epi_scalar_inv);
    }
    lemma_pf_stores(se, plan, g, st);
    let q = st.pending_stores;
    let sites = plan.flavor->WgmmaTmaEpi_epi_store_sites@;
    let blk = choose|blk: int| #[trigger] pf_pending_block(se.rc, g, q[idx], blk);
    assert(sites.len() == plan.lay.n_blks && forall|i: int|
        0 <= i < sites.len() ==> (#[trigger] sites[i]).pc > plan.loop_exit_pc) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_tma_le(sites, st.threads[0].pc);
    if st.threads[0].pc <= plan.loop_exit_pc {
        lemma_pf_tma_before_zero_le(sites, st.threads[0].pc, plan.loop_exit_pc as nat);
    }
    blk
}

/// Snapshot and commit both leave each pending block at its original index.
pub(super) proof fn lemma_pf_queue_update(rc: PfRingCtx, gp: PfGhostPair, sp: PfStepPair)
    requires
        pf_queue(rc, gp.g, sp.pre.pending_stores),
        gp.g.epi_stores_issued == gp.g2.epi_stores_issued,
        gp.g.epi_store_retired == gp.g2.epi_store_retired,
        sp.pre.pending_stores.len() == sp.post.pending_stores.len(),
        forall|i: int|
            0 <= i < sp.pre.pending_stores.len() ==> (
            #[trigger] sp.post.pending_stores[i]).smem_addr == sp.pre.pending_stores[i].smem_addr,
        forall|i: int, blk: int|
            0 <= i < sp.pre.pending_stores.len() && #[trigger] pf_pending_block(
                rc,
                gp.g,
                sp.pre.pending_stores[i],
                blk,
            ) ==> pf_pending_block(rc, gp.g2, sp.post.pending_stores[i], blk),
    ensures
        pf_queue(rc, gp.g2, sp.post.pending_stores),
{
    let q = sp.pre.pending_stores;
    let r = sp.post.pending_stores;
    assert forall|i: int| 0 <= i < r.len() implies {
        let ps = #[trigger] r[i];
        exists|blk: int| #[trigger] pf_pending_block(rc, gp.g2, ps, blk)
    } by {
        let blk = choose|blk: int| #[trigger] pf_pending_block(rc, gp.g, q[i], blk);
        assert(pf_pending_block(rc, gp.g2, r[i], blk));
    }
    assert forall|blk: int|
        0 <= blk < gp.g2.epi_stores_issued && !(
        #[trigger] gp.g2.epi_store_retired[blk]) implies exists|i: int|
        0 <= i < r.len() && (#[trigger] r[i]).smem_addr == pf_epi_blk(
            &rc.l,
            rc.place,
            rc.lay,
            blk as nat,
        ) by {
        let i = choose|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).smem_addr == pf_epi_blk(
                &rc.l,
                rc.place,
                rc.lay,
                blk as nat,
            );
        assert(r[i].smem_addr == q[i].smem_addr);
    }
}

} // verus!
