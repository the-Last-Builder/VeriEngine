//! Arbitrary control steps and a progressing choice at the minimum lane.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_drain_poll::*;
use super::cta_drain_rank::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_ring_adv::*;
use super::cta_ring_cons::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_pref::*;
use super::cta_ring_pref_tma::*;
use super::cta_ring_safe::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_issue_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        tc_pref_issue_effect(ctx, pre, post, g, h),
        ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[0].pc < ctx.plan.lp.pref_inner_end,
    ensures
        tc_open_issue(ctx, post, h),
        forall|s: nat|
            s < ctx.geo().stages && (#[trigger] g.slots[s as int]) is Readable ==> h.slots[s as int]
                == g.slots[s as int],
{
    lemma_ring_layout(ctx);
    reveal(tc_open_issue);
    reveal(tc_inv_barriers);
    let n = ctx.geo().stages as nat;
    let k = (g.th[0].iter + n - 1) as nat;
    assert forall|s: nat|
        s < n && (#[trigger] h.slots[s as int]) is Filling
            && !h.slots[s as int]->Filling_expect_done implies {
        &&& ctx.plan.pcs.loop_body_pc + 12 < post.threads[0].pc < ctx.plan.lp.pref_inner_end
        &&& h.slots[s as int]->Filling_iter == k
    } by {
        if s != tc_c_slot(n, k) {
            assert(tc_bar_slot_ok(ctx, pre, g, s));
        }
    }
}

#[verifier::rlimit(40)]
pub proof fn lemma_tc_ring_next(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    want: Option<CtaState>,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_full_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        tc_ring_pc(ctx.plan.pcs, pre.threads[t].pc),
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, t),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, t),
        tc_step(ctx, pre, out.0),
        want is Some ==> out.0 == want->Some_0,
        want is None && tc_wait_ready(ctx, pre, g, t) ==> tc_forward_step(
            ctx,
            pre,
            out.0,
            g,
            out.1,
        ),
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
        tc_open_issue(ctx, out.0, out.1),
        out.1.q_phase == g.q_phase && out.1.vt == g.vt && out.1.epi == g.epi && out.1.row_scores
            == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> out.1.th[u] == #[trigger] g.th[u],
        out.1.th[t].o_acc == g.th[t].o_acc,
        t != 0 ==> out.1.slots == g.slots,
        forall|s: nat|
            s < ctx.geo().stages && (#[trigger] g.slots[s as int]) is Readable
                ==> out.1.slots[s as int] == g.slots[s as int],
        ({
            let p = ctx.plan.pcs;
            let a = pre.threads[t].pc;
            let b = out.0.threads[t].pc;
            if a < p.stage1_pc {
                g.th[t].iter == out.1.th[t].iter && (p.loop_hdr_pc <= b <= p.stage1_pc || (a
                    == p.loop_hdr_pc + 2 && b == p.loop_exit_pc && g.th[t].iter == ctx.num_iters()))
            } else if a == p.loop_latch_pc + 1 {
                out.1.th[t].iter == g.th[t].iter + 1 && b == p.loop_hdr_pc
            } else {
                b == a + 1 && out.1.th[t].iter == g.th[t].iter
            }
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_lane(ctx, pre, g, t);
    let p = ctx.plan.pcs;
    let pc = pre.threads[t].pc;
    let (post, h) = if pc < p.loop_body_pc {
        (lemma_header_canonical(ctx, pre, g, t), g)
    } else if pc < p.wait_full_pc {
        lemma_pref_canonical(ctx, pre, g, t, want)
    } else if pc < p.stage1_pc {
        lemma_cons_canonical(ctx, pre, g, t, want)
    } else {
        lemma_adv_canonical(ctx, pre, g, t)
    };
    assert(tc_step_env(ctx).step_single(pre, post, t));
    assert(tc_step(ctx, pre, post)) by {
        reveal(tc_inv_shapes);
        reveal(cta_step);
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() && u != t implies (#[trigger] post.threads[u])
        == pre.threads[u] && h.th[u] == g.th[u] by {
        reveal(cta_step_single_thread);
    }
    if t == 0 && p.loop_body_pc + 12 <= pc < ctx.plan.lp.pref_inner_end {
        lemma_issue_frame(ctx, pre, post, g, h);
    } else {
        assert(tc_open_issue(ctx, post, h)) by {
            reveal(tc_open_issue);
        }
    }
    if want is None && tc_wait_ready(ctx, pre, g, t) {
        assert(g.th[t].iter < h.th[t].iter || tc_lane_progress(
            ctx,
            pre.threads[t],
            post.threads[t],
        ));
        assert(tc_some_advance(pre, post, g, h, ctx.n_threads()));
        assert(tc_forward_step(ctx, pre, post, g, h));
    }
    (post, h)
}

} // verus!
