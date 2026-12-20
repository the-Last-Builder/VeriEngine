//! Advance the producer through arithmetic, labels, and branches.
use super::super::slot_ownership::frame_helpers::*;
use super::super::slot_ownership::tma_helpers::*;
use super::frame::*;
use super::pcs_facts::*;
use super::step::*;
use super::*;
use crate::tiled::pipeline::ring_layout::*;

verus! {

spec fn advanced(s: Step) -> WgGhost {
    if s.pc() == s.plan.pcs.prod_back_bra_pc {
        WgGhost { prod_iter: s.g.prod_iter.update(0, s.iter() + 1), ..s.g }
    } else {
        s.g
    }
}

proof fn lemma_regular_slots(s: Step, post: CtaState, g2: WgGhost)
    requires
        s.valid(),
        s.local(),
        s.regular(),
        s.g.bar_done,
        s.ordinary_post(post),
        s.runs(post),
        g2 == advanced(s),
    ensures
        wg_slots_inv(s.ctx, s.plan, post, g2),
{
    let (ctx, plan, pre, g, t) = (s.ctx, s.plan, s.pre, s.g, s.t);
    let p = plan.pcs;
    let lay = plan.layout;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    lemma_thread(s);
    lemma_thread_shape(s, post);
    reveal(wg_cta_inv);
    assert(g.prod_iter.len() == 128 && g.prod_iter[0] <= lay.trips()) by {
        reveal(wg_prod_inv);
    };
    assert(wg_prod_issued_k(p, g2, post, 0) == wg_prod_issued_k(p, g, pre, 0));
    assert forall|ct: int| 0 <= ct < lay.cons_threads() implies #[trigger] wg_cons_done_k(
        p,
        g2,
        post,
        ct,
    ) == wg_cons_done_k(p, g, pre, ct) by {
        assert(post.threads[128 + ct] == pre.threads[128 + ct]);
    };
    assert forall|i: int| 0 <= i < lay.stages as int implies match #[trigger] g.slots[i] {
        SlotPhase::Filling { tx_funded: false, .. } => post.threads[0].pc == pre.threads[0].pc
            && g2.prod_iter[0] == g.prod_iter[0],
        _ => true,
    } by {
        reveal(wg_slots_inv);
        let fm = lay.full_bar_addr(&ctx.l, ctx.place(), i as nat);
        assert(pre.barriers[fm].expected == 1);
    };
    lemma_wg_slots_frame_unchanged(ctx, plan, pre, post, g, g2);
}

proof fn lemma_regular_prod(s: Step, post: CtaState, g2: WgGhost)
    requires
        s.valid(),
        s.local(),
        s.regular(),
        s.g.bar_done,
        s.ordinary_post(post),
        s.runs(post),
        g2 == advanced(s),
    ensures
        wg_prod_inv(s.ctx, s.plan, post, g2),
{
    hide(slot_laps_done);
    let (ctx, plan, pre, g, t) = (s.ctx, s.plan, s.pre, s.g, s.t);
    let p = plan.pcs;
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    lemma_thread(s);
    lemma_thread_shape(s, post);
    reveal(wg_cta_inv);
    reveal(wg_prod_inv);
    let pc = s.pc();
    let k = g.prod_iter[0];
    assert(pre.threads[0].pc <= p.prod_done_bra_pc || pre.threads[0].pc == p.done_label_pc
        || pre.threads[0].pc == p.ret_pc);
    assert forall|u: int| 0 <= u < 128 implies {
        let th = #[trigger] post.threads[u];
        &&& (!g2.wg_reg_done[0] <==> th.pc <= p.prod_dec_pc)
        &&& post.warp_branch_history[u] == wg_branch_hist_for(
            ctx.lines(),
            plan,
            u,
            th.pc,
            g2.prod_iter[u],
            CollectiveScope::Warp,
        )
        &&& post.wg_branch_history[u] == wg_branch_hist_for(
            ctx.lines(),
            plan,
            u,
            th.pc,
            g2.prod_iter[u],
            CollectiveScope::Warpgroup,
        )
        &&& (u != t ==> th == pre.threads[u] && g2.prod_iter[u] == g.prod_iter[u])
    } by {
        assert(!g.wg_reg_done[0] <==> pre.threads[u].pc <= p.prod_dec_pc);
        if pc == p.split_bra_pc {
            assert(pre.warp_branch_history[t] == Seq::<(nat, bool)>::empty());
            assert(pre.wg_branch_history[t] == Seq::<(nat, bool)>::empty());
        }
    };
    if t == 0 {
        let waited = wg_passed_wait(
            ctx.lines(),
            p.prod_wait_pc,
            p.prod_wait_bra_pc,
            p.prod_back_bra_pc,
            pre.threads[0],
        );
        let waited2 = wg_passed_wait(
            ctx.lines(),
            p.prod_wait_pc,
            p.prod_wait_bra_pc,
            p.prod_back_bra_pc,
            post.threads[0],
        );
        assert(g2.prod_iter[0] == s.next_iter());
        if pc == p.prod_back_bra_pc {
            assert(waited && !waited2);
            assert forall|si: nat| si < stgs implies {
                let em = #[trigger] lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let laps = slot_laps_done(k + 1, stgs, si);
                wg_cursor_val(post.consumer_cursor[0], em) == if laps == 0 {
                    0nat
                } else {
                    (laps - 1) as nat
                }
            } by {
                lemma_slot_laps_step(k, stgs, si);
            };
        } else {
            if pc == p.prod_wait_bra_pc {
                let wp = wg_wait_pred(ctx.lines(), p.prod_wait_pc);
                assert(pre.threads[0].p[wp.id as int] is Some);
                if pre.threads[0].p[wp.id as int] == Some(false) {
                    assert(!waited && !waited2);
                } else {
                    assert(wp.id < pre.threads[0].p.len());
                    assert(pre.threads[0].p[wp.id as int] == Some(true));
                    assert(waited);
                    assert(post.threads[0].pc == pc + 1);
                    assert(waited2);
                }
            } else {
                assert(post.threads[0].pc != p.prod_wait_bra_pc);
                assert(waited == waited2);
            }
            if waited && post.threads[0].pc <= p.prod_tma_a_pc {
                assert(pre.threads[0].pc <= p.prod_tma_a_pc);
            }
        }
    }
}

pub proof fn lemma_advance(s: Step, post: CtaState) -> (g2: WgGhost)
    requires
        s.valid(),
        s.local(),
        s.regular(),
        s.g.bar_done,
        s.ordinary_post(post),
        s.runs(post),
    ensures
        wg_cta_inv(s.ctx, s.plan, post, g2),
{
    let (ctx, plan, pre, g, t) = (s.ctx, s.plan, s.pre, s.g, s.t);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_thread(s);
    lemma_thread_shape(s, post);
    let g2 = advanced(s);
    lemma_regular_slots(s, post, g2);
    lemma_regular_prod(s, post, g2);
    assert(wg_prologue_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        lemma_visibility(s, post, g2);
    };
    assert(s.framed(post, g2));
    lemma_finish(s, post, g2);
    g2
}

} // verus!
