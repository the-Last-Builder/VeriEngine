//! Only input rows can acquire a warpgroup retirement timestamp.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_progress_footprint::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_warp::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_ring::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_retired_row(q: Seq<PendingWgmma>, cut: nat, r: int) -> (i: int)
    requires
        retired_wgmma_rows(q, 0, cut).contains(r),
    ensures
        0 <= i < q.len(),
        q[i].smem_rows.contains(r),
    decreases q.len(),
{
    if q.len() > 0 && q.last().smem_rows.contains(r) {
        q.len() - 1
    } else {
        let j = lemma_retired_row(q.drop_last(), cut, r);
        assert(q[j] == q.drop_last()[j]);
        j
    }
}

proof fn lemma_retired_byte(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    cut: nat,
    x: int,
)
    requires
        pf_acc_wgmma_inv(se, plan, g, a),
        plan.flavor is WgmmaTmaEpi,
        se.rc.lay.stages >= 2,
        byte_in_rows16(retired_wgmma_rows(a.pending_wgmmas, 0, cut), x),
    ensures
        pf_slot_byte(se.rc, g.ring.cons_k % (se.rc.lay.stages as nat), x),
{
    let q = a.pending_wgmmas;
    let r = choose|r: int| #[trigger] retired_wgmma_rows(q, 0, cut).contains(r) && r <= x < r + 16;
    let i = lemma_retired_row(q, cut, r);
    lemma_mod_bound(g.ring.cons_k as int, se.rc.lay.stages as int);
    reveal(pf_acc_wgmma_inv);
    assert(q[i].smem_rows.contains(r));
}

pub(super) proof fn lemma_group_move(se: PfStepEnv, sp: PfStepPair, pc: nat)
    requires
        pf_group(se, sp.pre, sp.post, 0, pc),
        sp.pre.threads.len() == 128,
        cta_state_shapes(sp.pre, 128),
    ensures
        pf_moves(sp, 0, 128),
        sp.post.barriers == sp.pre.barriers,
        sp.post.consumer_cursor == sp.pre.consumer_cursor,
        sp.post.smem_last_write == sp.pre.smem_last_write,
        sp.post.smem_tma_sync == sp.pre.smem_tma_sync,
        sp.post.smem_unpublished_generic == sp.pre.smem_unpublished_generic,
        forall|x: int| #[trigger]
            sp.post.smem_last_reads.dom().contains(x) && !sp.pre.smem_last_reads.dom().contains(x)
                ==> exists|cut: nat|
                byte_in_rows16(retired_wgmma_rows(sp.pre.pending_wgmmas, 0, cut), x),
{
    reveal(cta_step_warpgroup);
    let a = sp.pre;
    let b = sp.post;
    assert(a.threads.subrange(0, 128) =~= a.threads);
    assert forall|t: int| 0 <= t < 128 implies (#[trigger] b.threads[t]).pc == a.threads[t].pc
        + 1 by {
        assert(a.threads.subrange(0, 128)[t].pc == pc);
        assert(b.threads[t].pc == pc + 1);
    }
    if let FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } =
        se.lines[pc as int] {
        let cut = if a.next_wgmma_group[0] > max_pending {
            (a.next_wgmma_group[0] - max_pending) as nat
        } else {
            0nat
        };
        assert forall|x: int| #[trigger]
            b.smem_last_reads.dom().contains(x) && !a.smem_last_reads.dom().contains(
                x,
            ) implies exists|j: nat|
            byte_in_rows16(retired_wgmma_rows(a.pending_wgmmas, 0, j), x) by {
            assert(byte_in_rows16(retired_wgmma_rows(a.pending_wgmmas, 0, cut), x));
        }
    }
}

pub(super) proof fn lemma_group_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    run: Seq<CtaState>,
    b: CtaState,
)
    requires
        pf_reached(se, p, plan, g, run.last()),
        pf_prefix(se, p, run),
        run.len() > 0,
        exists|w: int, pc: nat| #[trigger] pf_group(se, run.last(), b, w, pc),
    ensures
        pf_side(se, p, plan, b),
        exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, b),
{
    let a = run.last();
    let (w, pc) = choose|w: int, pc: nat| #[trigger] pf_group(se, a, b, w, pc);
    assert(cta_step_warpgroup(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, a, b, w, pc));
    lemma_pf_no_other_warpgroup_step(se, p, plan, g, a, b);
    lemma_pc_bounds(se, p, plan, g, a);
    let (c, h) = lemma_pf_phase1_wgmma_step(se, p, plan, g, a);
    assert(run[run.len() - 1] == a);
    assert(pf_wgmma_successor(se, plan, a, pc, c, h));
    lemma_group_move(se, PfStepPair { pre: a, post: b }, pc);
    assert forall|u: int, sc: int, x: int| #[trigger]
        pf_future(se.rc, plan, b, u, sc, x) implies pf_fresh(b, x) by {
        assert(b.threads[32 * u].pc == a.threads[32 * u].pc + 1);
        assert(pf_future(se.rc, plan, a, u, sc, x));
        if b.smem_last_reads.dom().contains(x) {
            lemma_in_box(se.rc, plan, b, u, sc, x);
            let cut = choose|cut: nat|
                byte_in_rows16(retired_wgmma_rows(a.pending_wgmmas, 0, cut), x);
            lemma_retired_byte(se, plan, g, a, cut, x);
        }
    }
}

} // verus!
