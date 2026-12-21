//! Frame lemmas shared by control, matrix and reduction steps.
use super::cta_ctx::*;
use super::cta_drain_effect::*;
use super::cta_drain_inv::*;
use super::cta_drain_outer::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_prefetch::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_frame::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_issue_entry(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        pre.threads[0].pc < ctx.pm.loop_hdr_pc,
        post.threads[0].pc <= ctx.pm.loop_hdr_pc,
        post.threads[0].pc == ctx.pm.loop_hdr_pc ==> pre.threads[0].pc + 1 == ctx.pm.loop_hdr_pc
            && h.slots == g.slots,
    ensures
        tc_open_issue(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_layout(ctx);
    reveal(tc_open_issue);
    reveal(tc_inv_threads);
    reveal(tc_prologue_scratch_inv);
    if post.threads[0].pc == ctx.pm.loop_hdr_pc {
        assert(g.th[0].iter == 0);
        assert forall|s: nat|
            s < ctx.geo().stages && (
            #[trigger] h.slots[s as int]) is Filling implies h.slots[s as int]->Filling_expect_done by {
            let _ = ctx.pm.kv_pref_pcs@[s as int];
        }
    }
}

pub proof fn lemma_scratch_others(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        tc_cta_inv(ctx, post, h),
        tc_ring_local_inv(ctx, post, h),
        h.q_phase == g.q_phase,
        pre.threads[0].pc > ctx.plan.pcs.bar0_pc,
        pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc ==> post.threads[0] == pre.threads[0]
            && !h.vt.ready,
        pre.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc ==> post.threads[0].pc
            >= ctx.plan.pcs.loop_hdr_pc,
        pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc ==> forall|s: nat|
            s < ctx.geo().stages ==> {
                let a = #[trigger] g.slots[s as int];
                let b = h.slots[s as int];
                a == b || (a is Readable && ((b is Readable && a->Readable_ep == b->Readable_ep
                    && a->Readable_iter == b->Readable_iter) || (b is Empty && b->Empty_ep > 0)))
            },
    ensures
        tc_prologue_scratch_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_threads);
    reveal(tc_prologue_scratch_inv);
    reveal(tc_ring_local_inv);
    if pre.threads[0].pc < ctx.pm.loop_hdr_pc {
        assert(g.th[0].iter == 0);
        assert forall|s: int| 0 <= s < ctx.geo().stages implies {
            let a = #[trigger] g.slots[s];
            let b = h.slots[s];
            a == b || (a is Readable && b is Readable && a->Readable_ep == b->Readable_ep
                && a->Readable_iter == b->Readable_iter)
        } by {
            assert(tc_consumer_slot(ctx, post, h, 0, s as nat));
            assert(g.slots[s] == g.slots[(s as nat) as int]);
        }
        assert(h.th[0].iter == 0);
        assert(h.slots[ctx.geo().stages - 1] == g.slots[ctx.geo().stages - 1]);
        if pre.threads[0].pc <= ctx.pm.q_load_end_pc {
            assert forall|s: nat| s < ctx.geo().stages implies (#[trigger] h.slots[s as int]) == (
            TcSlotPhase::Empty { ep: 0 }) by {
                assert(g.slots[s as int] == (TcSlotPhase::Empty { ep: 0 }));
            }
        } else {
            assert forall|s: int| 0 <= s < ctx.geo().stages - 1 implies {
                let spc = (#[trigger] ctx.pm.kv_pref_pcs@[s]) as int;
                let a = g.slots[s];
                let b = h.slots[s];
                a == b || (a is Readable && b is Readable && a->Readable_ep == b->Readable_ep
                    && a->Readable_iter == b->Readable_iter)
            } by {}
        }
    }
}

pub proof fn lemma_early_leader(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        st.threads[t].pc >= ctx.plan.pcs.loop_hdr_pc,
    ensures
        st.threads[0].pc > ctx.plan.pcs.bar0_pc,
        st.threads[0].pc < ctx.plan.pcs.loop_hdr_pc ==> !g.vt.ready,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_prologue_scratch_inv);
    assert(st.bar_epoch[t] > 0);
    assert(st.bar_epoch[0] > 0);
}

pub open spec fn tc_control_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
) -> bool {
    let p = ctx.plan.pcs;
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    &&& tc_outer_lane(ctx, pre, post, g, h, t)
    &&& (rescaling_in_range(p, a) ==> tc_unchanged(pre, post, g, h, t))
    &&& (g.th[t].o_acc == h.th[t].o_acc || (b == p.loop_hdr_pc && h.th[t].iter == 0
        && tc_initial_max(ctx, h.th[t])))
}

pub proof fn lemma_control_rescaling(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        tc_cta_inv(ctx, post, h),
        g.row_scores == h.row_scores,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> #[trigger] tc_control_lane(ctx, pre, post, g, h, t),
    ensures
        tc_rescaling_local_inv(ctx, post, h),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> #[trigger] tc_outer_lane(ctx, pre, post, g, h, t),
{
    lemma_ring_layout(ctx);
    lemma_rescaling_plan(ctx);
    reveal(rescaling_history);
    reveal(tc_rescaling_local_inv);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let x = g.th[t];
        let y = h.th[t];
        let a = (#[trigger] pre.threads[t]).pc;
        &&& tc_control_lane(ctx, pre, post, g, h, t)
        &&& forall|i: int|
            0 <= i < ctx.geo().o_reg_count() ==> (#[trigger] y.o_acc[i]).m_word == x.o_acc[i].m_word
                && y.o_acc[i].m_ideal == x.o_acc[i].m_ideal
    } by {
        assert(tc_control_lane(ctx, pre, post, g, h, t));
        if g.th[t].o_acc != h.th[t].o_acc {
            assert(completed_tiles(ctx.plan.pcs, pre.threads[t].pc, g.th[t].iter) == 0);
            assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies (
            #[trigger] h.th[t].o_acc[i]).m_word == g.th[t].o_acc[i].m_word
                && h.th[t].o_acc[i].m_ideal == g.th[t].o_acc[i].m_ideal by {
                assert(mass_witness(ctx, pre, g, t, i));
            }
        }
    }
    assert(history_frame(ctx, pre, post, g, h));
    assert(rescaling_frame_ok(ctx, pre, post, g, h));
    lemma_rescaling_local_frame(ctx, pre, post, g, h);
}

} // verus!
