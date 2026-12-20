//! The active slot goes from empty to filling on the A issue. B preserves
//! completed bytes of A. Funding either leaves debt or releases the tile.
use super::super::slot_ownership::tma_g2s_slot_self::*;
use super::super::slot_ownership::tma_helpers::*;
use super::fund::*;
use super::hazards::*;
use super::pcs_facts::*;
use super::ring::*;
use super::step::*;
use super::transfer::*;
use super::*;
use crate::tiled::pipeline::ring_layout::*;

verus! {

proof fn lemma_issued_bytes(s: Step)
    requires
        s.loading(),
    ensures
        ({
            let post = s.load_post();
            let lay = s.plan.layout;
            let fb = post.barriers[s.full()];
            let a_done = s.next_phase()->Filling_a_done;
            &&& fb.observed && fb.pending == 1
            &&& (s.is_a() || a_done ==> fb.debt == if a_done {
                -(lay.a_bytes as int)
            } else {
                0
            })
            &&& (forall|i: int|
                0 <= i < post.pending_loads.len() && (#[trigger] post.pending_loads[i]).smem_addr
                    == s.a_addr() && !a_done ==> fb.debt == post.pending_loads[i].remaining_bytes
                    - lay.a_bytes)
            &&& (forall|i: int|
                0 <= i < post.pending_loads.len() && (#[trigger] post.pending_loads[i]).smem_addr
                    == s.b_addr() ==> post.pending_loads[i].remaining_bytes == lay.b_bytes)
        }),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let lay = plan.layout;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_ring(s);
    lemma_owner(s);
    lemma_slot_clause_filling_bridge(ctx, plan, pre, g, s.stage());
    reveal(wg_slot_clause);
    let post = s.load_post();
    let fb = post.barriers[s.full()];
    if !s.is_a() && !s.current()->Filling_a_done {
        let i = choose|i: int|
            0 <= i < pre.pending_loads.len() && (#[trigger] pre.pending_loads[i]).smem_addr
                == s.a_addr();
        assert(fb.observed && fb.pending == 1);
    }
    assert forall|i: int| 0 <= i < post.pending_loads.len() implies {
        let ld = #[trigger] post.pending_loads[i];
        &&& (ld.smem_addr == s.a_addr() && !s.next_phase()->Filling_a_done ==> fb.debt
            == ld.remaining_bytes - lay.a_bytes)
        &&& (ld.smem_addr == s.b_addr() ==> ld.remaining_bytes == lay.b_bytes)
    } by {
        if i < pre.pending_loads.len() {
            lemma_prior_load(s, i);
            assert(pre.pending_loads[i] == post.pending_loads[i]);
        }
    };
}

proof fn lemma_issue_slot(s: Step)
    requires
        s.loading(),
    ensures
        wg_slot_clause(s.ctx, s.plan, s.after(), s.next(), s.stage()),
{
    hide(slot_laps_done);
    hide(wg_cons_done_k);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let (post, g2, i) = (s.after(), s.next(), s.stage());
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_ring(s);
    lemma_owner(s);
    lemma_transfer_frame(s);
    lemma_ring_progress(s, post, g2);
    lemma_release(s, post, g2, i);
    lemma_empty_reads(ctx, plan, pre, g, i);
    lemma_slot_clause_filling_bridge(ctx, plan, pre, g, i);
    lemma_issued_bytes(s);
    reveal(wg_slot_clause);
    assert(wg_prod_issued_k(plan.pcs, g2, post, 0) == s.iter());
    assert(post.pending_loads[pre.pending_loads.len() as int] == s.load());
    if s.is_a() {
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    } else {
        if !s.current()->Filling_a_done {
            let j = choose|j: int|
                0 <= j < pre.pending_loads.len() && (#[trigger] pre.pending_loads[j]).smem_addr
                    == s.a_addr();
            assert(post.pending_loads[j].smem_addr == s.a_addr());
        }
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    }
}

proof fn lemma_fund_slot(s: Step)
    requires
        s.transfer(),
        s.funding(),
    ensures
        wg_slot_clause(s.ctx, s.plan, s.after(), s.next(), s.stage()),
{
    hide(slot_laps_done);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let (post, g2, i) = (s.after(), s.next(), s.stage());
    let lay = plan.layout;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    lemma_ring(s);
    lemma_owner(s);
    lemma_fund(s);
    lemma_transfer_frame(s);
    lemma_ring_progress(s, post, g2);
    lemma_release(s, post, g2, i);
    lemma_slot_clause_filling_bridge(ctx, plan, pre, g, i);
    lemma_slot_laps_step(s.iter(), lay.stages as nat, i);
    assert(wg_prod_issued_k(plan.pcs, g2, post, 0) == s.iter() + 1);
    reveal(wg_slot_clause);
    if s.complete() {
        lemma_wg_count_false_all_false(lay.cons_threads());
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    } else {
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    }
}

pub proof fn lemma_transfer(s: Step) -> (res: (CtaState, WgGhost))
    requires
        s.transfer(),
    ensures
        s.runs(res.0),
        wg_cta_inv(s.ctx, s.plan, res.0, res.1),
        !(s.line() is Inst && s.line()->Inst_inst is MbarrierWaitParity),
{
    lemma_owner(s);
    lemma_transfer_frame(s);
    lemma_transfer_prod(s);
    lemma_transfer_queue(s);
    if s.funding() {
        lemma_fund_slot(s);
    } else {
        lemma_issue_slot(s);
    }
    lemma_ring_finish(s, s.after(), s.next());
    (s.after(), s.next())
}

} // verus!
