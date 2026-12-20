//! Shared-memory snapshot and preservation for every asynchronous store read.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_epi_write::*;
use super::prefetch_step_frame::*;
use super::tma_epi_fence::*;
use super::tma_epi_retire::*;
use super::tma_epi_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

/// An asynchronous update changes neither the thread PCs nor any publication clock.
pub(super) proof fn lemma_pf_async_smem(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_write_frame(sp),
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        gp.g2 == (PrefetchGhost {
            epi_store_retired: gp.g2.epi_store_retired,
            epi_store_ev_base: gp.g2.epi_store_ev_base,
            ..gp.g
        }),
        plan.flavor is WgmmaTmaEpi,
        sp.pre.threads.len() == 128,
        forall|t: int|
            0 <= t < 128 ==> {
                let th = #[trigger] sp.post.threads[t];
                th == (ThreadState { mem: th.mem, ..sp.pre.threads[t] })
            },
    ensures
        pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
    let g = gp.g;
    let h = gp.g2;
    let rc = se.rc;
    assert(Seq::new(128, |u: int| b.threads[u].pc > ap) =~= Seq::new(
        128,
        |u: int| a.threads[u].pc > ap,
    ));
    assert forall|w: int, sc: int|
        pf_epi_st_chunk_ok(rc, g, a, ap, wp, w, sc) implies #[trigger] pf_epi_st_chunk_ok(
        rc,
        h,
        b,
        ap,
        wp,
        w,
        sc,
    ) by {
        assert forall|x: int|
            tma_epi_byte_causal_ok(
                a,
                0,
                128,
                pf_fenced_set(g.epi_fenced),
                w,
                x,
            ) implies #[trigger] tma_epi_byte_causal_ok(
            b,
            0,
            128,
            pf_fenced_set(h.epi_fenced),
            w,
            x,
        ) by {
            reveal(tma_epi_byte_causal_ok);
        }
        assert forall|x: int|
            smem_byte_readable(
                a.vclock[0],
                a.tma_acquired[0],
                a,
                x,
                true,
            ) implies #[trigger] smem_byte_readable(
            b.vclock[0],
            b.tma_acquired[0],
            b,
            x,
            true,
        ) by {}
        reveal(pf_epi_st_chunk_ok);
        reveal(tma_epi_byte_causal_ok);
    }
    reveal(pf_epi_tma_smem_inv);
}

spec fn pf_snap(se: PfStepEnv, a: CtaState, b: CtaState, i: int) -> bool {
    exists|sb: Seq<Seq<int>>, si: Seq<Cut>|
        cta_step_tma_store_read(&se.rc.s, &se.rc.l, a, b, i, sb, si)
}

#[verifier::rlimit(30)]
proof fn lemma_pf_snapshot_preserve(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    idx: int,
)
    requires
        pf_epi_entry(se, p, plan, g, sp.pre, 0),
        plan.flavor is WgmmaTmaEpi,
        0 <= idx < sp.pre.pending_stores.len(),
        forall|blk: int| #[trigger]
            pf_pending_block(se.rc, g, sp.pre.pending_stores[idx], blk) ==> pf_box_staged(g, blk),
        pf_snap(se, sp.pre, sp.post, idx),
    ensures
        pf_cta_inv(se, plan, g, sp.post),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let gp = PfGhostPair { g, g2: g };
    lemma_pf_epi_entry(se, p, plan, g, a, 0);
    let blk = lemma_pf_queue_entry(se, plan, g, a, idx);
    let ps = a.pending_stores[idx];
    lemma_pf_box_layout(rc, blk);
    lemma_pf_box_contents(se, plan, g, a, blk);
    let d = pf_box_data(rc, a, blk);
    lemma_tma_epi_store_read_extract(pf_epi_ctx(se), a, b, idx, d);
    assert(b == (CtaState {
        pending_stores: a.pending_stores.update(
            idx,
            PendingTmaStore {
                smem_read_done: true,
                snapshot_bytes: b.pending_stores[idx].snapshot_bytes,
                snapshot_ideals: b.pending_stores[idx].snapshot_ideals,
                ..ps
            },
        ),
        ..a
    })) by {
        reveal(cta_step_tma_store_read);
    }
    lemma_pf_stores(se, plan, g, a);
    lemma_pf_stores(se, plan, g, b);
    let next = b.pending_stores[idx];
    assert(pf_pending_block(rc, g, next, blk)) by {
        assert forall|k: int| 0 <= k < 4096 implies pf_out_cell_ok(
            rc,
            d.box_b.global_pos(k / 64, k % 64),
            #[trigger] next.snapshot_bytes[k],
            next.snapshot_ideals[k],
        ) by {
            assert(pf_out_cell_ok(
                rc,
                d.box_b.global_pos(k / 64, k % 64),
                pf_box_bytes(d, k / 64, k % 64),
                (d.ideals)(k / 64, k % 64),
            ));
        }
    }
    assert(rc.lay.epi_blk_bytes == 8192);
    assert forall|i: int, j: int|
        0 <= i < a.pending_stores.len() && #[trigger] pf_pending_block(
            rc,
            g,
            a.pending_stores[i],
            j,
        ) implies pf_pending_block(rc, g, b.pending_stores[i], j) by {
        if i == idx {
            assert(j == blk);
        }
    }
    lemma_pf_queue_update(rc, gp, sp);
    assert(pf_retired(rc, g, b));
    assert(pf_epi_tma_stores_inv(se, plan, g, b));
    lemma_pf_async_smem(se, plan, gp, sp);
    assert(pf_epi_scalar_inv(se, plan, g, b)) by {
        reveal(pf_epi_scalar_inv);
    }
    lemma_pf_write_finish(se, p, plan, gp, sp, 0);
    lemma_pf_events_frame(se, plan, gp, sp);
}

/// Witness a read of an unread store. All legal snapshots have the same values.
pub proof fn lemma_pf_tma_store_read_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    idx: int,
) -> (res: (CtaState, Seq<Seq<int>>, Seq<Cut>))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        plan.lay == se.rc.lay && plan.cs == se.rc.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1,
        0 <= idx < pre.pending_stores.len(),
        !pre.pending_stores[idx].smem_read_done,
        forall|blk: nat|
            blk < plan.lay.n_blks && pre.pending_stores[idx].smem_addr == #[trigger] pf_epi_blk(
                &se.rc.l,
                se.rc.place,
                se.rc.lay,
                blk,
            ) ==> forall|w: int| 0 <= w < 4 ==> (#[trigger] g.epi_st_done[w]) >= 4 * blk + 4,
    ensures
        ({
            let rc = se.rc;
            &&& cta_step_tma_store_read(&rc.s, &rc.l, pre, res.0, idx, res.1, res.2)
            &&& cta_step(
                &rc.s,
                &rc.l,
                &rc.inp,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                pre,
                res.0,
            )
            &&& pf_cta_inv(se, plan, g, res.0)
            &&& forall|b: CtaState, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
                cta_step_tma_store_read(&rc.s, &rc.l, pre, b, idx, sb, si) ==> pf_cta_inv(
                    se,
                    plan,
                    g,
                    b,
                )
        }),
{
    let rc = se.rc;
    let blk = lemma_pf_queue_entry(se, plan, g, pre, idx);
    assert(se.contexts.len() > 0) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_epi_entry(se, p, plan, g, pre, 0);
    lemma_pf_box_layout(rc, blk);
    lemma_pf_box_contents(se, plan, g, pre, blk);
    let res = lemma_tma_epi_store_read_exists(pf_epi_ctx(se), pre, idx, pf_box_data(rc, pre, blk));
    assert forall|b: CtaState, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&rc.s, &rc.l, pre, b, idx, sb, si) implies pf_cta_inv(
        se,
        plan,
        g,
        b,
    ) by {
        lemma_pf_snapshot_preserve(se, p, plan, g, PfStepPair { pre, post: b }, idx);
    }
    res
}

} // verus!
