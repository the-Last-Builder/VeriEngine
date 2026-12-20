//! Appending one ordered staging block to the unordered retirement queue.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_bulk::*;
use super::prefetch_step_epi_counts::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_local::*;
use super::prefetch_step_epi_operands::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring::*;
use super::prefetch_sym_file::*;
use super::tma_epi_store::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_pf_enqueue_coverage(
    rc: PfRingCtx,
    gp: PfGhostPair,
    q: Seq<PendingTmaStore>,
    ps: PendingTmaStore,
)
    requires
        rc.lay.epi_blk_bytes == 8192,
        pf_queue(rc, gp.g, q),
        gp.g2 == (PrefetchGhost { epi_stores_issued: gp.g.epi_stores_issued + 1, ..gp.g }),
        pf_pending_block(rc, gp.g2, ps, gp.g.epi_stores_issued as int),
    ensures
        ({
            let r = q.push(ps);
            forall|k: int|
                0 <= k < gp.g2.epi_stores_issued && !(#[trigger] gp.g2.epi_store_retired[k])
                    ==> exists|i: int|
                    0 <= i < r.len() && (#[trigger] r[i]).smem_addr == pf_epi_blk(
                        &rc.l,
                        rc.place,
                        rc.lay,
                        k as nat,
                    )
        }),
{
    let r = q.push(ps);
    let n = gp.g.epi_stores_issued as int;
    assert forall|k: int|
        0 <= k < gp.g2.epi_stores_issued && !(#[trigger] gp.g2.epi_store_retired[k]) implies exists|
        i: int,
    |
        0 <= i < r.len() && (#[trigger] r[i]).smem_addr == pf_epi_blk(
            &rc.l,
            rc.place,
            rc.lay,
            k as nat,
        ) by {
        if k < n {
            let i = choose|i: int|
                0 <= i < q.len() && (#[trigger] q[i]).smem_addr == pf_epi_blk(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    k as nat,
                );
            assert(r[i] == q[i]);
        } else {
            assert(r[q.len() as int] == ps);
        }
    }
}

proof fn lemma_pf_enqueue(
    rc: PfRingCtx,
    gp: PfGhostPair,
    q: Seq<PendingTmaStore>,
    ps: PendingTmaStore,
)
    requires
        rc.lay.epi_blk_bytes == 8192,
        pf_queue(rc, gp.g, q),
        gp.g2 == (PrefetchGhost { epi_stores_issued: gp.g.epi_stores_issued + 1, ..gp.g }),
        pf_pending_block(rc, gp.g2, ps, gp.g.epi_stores_issued as int),
    ensures
        pf_queue(rc, gp.g2, q.push(ps)),
{
    let r = q.push(ps);
    let n = gp.g.epi_stores_issued as int;
    assert forall|i: int| 0 <= i < r.len() implies {
        let item = #[trigger] r[i];
        &&& exists|k: int| #[trigger] pf_pending_block(rc, gp.g2, item, k)
        &&& (i < q.len() ==> item.smem_addr != ps.smem_addr)
    } by {
        if i < q.len() {
            let k = choose|k: int| #[trigger] pf_pending_block(rc, gp.g, q[i], k);
            assert(pf_pending_block(rc, gp.g2, r[i], k));
        } else {
            assert(pf_pending_block(rc, gp.g2, r[i], n));
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < r.len() implies (#[trigger] r[i]).smem_addr != (
    #[trigger] r[j]).smem_addr by {
        if j < q.len() {
            assert(q[i].smem_addr != q[j].smem_addr);
        } else {
            assert(r[i].smem_addr != ps.smem_addr);
        }
    }
    lemma_pf_enqueue_coverage(rc, gp, q, ps);
}

proof fn lemma_pf_issue_raw(se: PfStepEnv, sp: PfStepPair, args: TmaStoreArgs)
    requires
        cta_state_shapes(sp.pre, 128),
        cta_threads_well_formed(sp.pre),
        se.contexts.len() == 128,
        sp.pre.threads[0].pc < se.lines.len(),
        pf_store_line(se.lines[sp.pre.threads[0].pc as int], args),
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
            0,
        ),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
        ),
    ensures
        cta_state_shapes(sp.post, 128),
        pf_single_step(se, sp.pre, sp.post, 0),
        pf_local_post(sp, 0),
        sp.post.threads == sp.pre.threads.update(
            0,
            spec_with_pc(sp.pre.threads[0], sp.pre.threads[0].pc + 1),
        ),
        sp.post.packed_regs == sp.pre.packed_regs,
{
    reveal(cta_step_single_thread);
    assert(!(spec_step(se.lines, se.contexts[0], sp.pre.threads[0]) is Next));
    assert(spec_state_well_formed(sp.pre.threads[0]));
    assert(sp.post.packed_regs == sp.pre.packed_regs.update(0, sp.post.packed_regs[0]));
}

pub(super) proof fn lemma_pf_store_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    k: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_epi_entry(se, p, plan, g, a, 0),
        plan.flavor is WgmmaTmaEpi,
        0 <= k < plan.lay.n_blks,
        a.threads[0].pc == pf_store_site(plan, k).pc,
        pf_store_regs_ok(p, se.lines[a.threads[0].pc as int]),
        pf_box_staged(g, k),
    ensures
        pf_ring_successor(se, plan, a, 0, res.0, res.1),
{
    let rc = se.rc;
    lemma_pf_epi_entry(se, p, plan, g, a, 0);
    lemma_pf_stage_order(se, plan);
    lemma_pf_store_operands(se, p, plan, g, a, k);
    lemma_pf_store_shape(rc, k);
    lemma_pf_box_layout(rc, k);
    lemma_pf_box_contents(se, plan, g, a, k);
    lemma_pf_box_readable(se, plan, g, a, k);
    let args = pf_store_args(rc, pf_store_site(plan, k), k);
    let b = lemma_cta_step_tma_store_s2g_exists(pf_epi_ctx(se), a, args, pf_box_data(rc, a, k));
    let sp = PfStepPair { pre: a, post: b };
    lemma_pf_issue_raw(se, sp, args);
    lemma_cta_step_tma_store_s2g(pf_epi_ctx(se), a, b, args);
    lemma_pf_stores(se, plan, g, a);
    lemma_pf_tma_count(plan.flavor->WgmmaTmaEpi_epi_store_sites@, k);
    let h = PrefetchGhost { epi_stores_issued: g.epi_stores_issued + 1, ..g };
    let gp = PfGhostPair { g, g2: h };
    let ps = b.pending_stores.last();
    assert(!g.epi_store_retired[k]);
    assert(b.pending_stores == a.pending_stores.push(ps));
    lemma_pf_enqueue(rc, gp, a.pending_stores, ps);
    lemma_pf_bulk_finish(se, p, plan, gp, sp);
    (b, h)
}

} // verus!
