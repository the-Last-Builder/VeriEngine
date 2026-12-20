//! Publish the completed lane weights together at the first sum shuffle.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_frame_smem::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_gather::*;
use super::cta_rescaling_history::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn gathered_ghost(ctx: TcCtaCtx, g: TcCtaGhost, w: int) -> TcCtaGhost {
    let th = Seq::new(
        ctx.n_threads(),
        |t: int|
            if t / 32 == w {
                let tiles = Seq::new(
                    ctx.geo().o_reg_count(),
                    |i: int| gather_weights(ctx, g, t, i),
                );
                TcThreadGhost { o_tile: tiles, ..g.th[t] }
            } else {
                g.th[t]
            },
    );
    TcCtaGhost { th, ..g }
}

pub open spec fn shuffle_ghost(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, w: int) -> TcCtaGhost {
    if pre.threads[32 * w].pc == ctx.plan.pcs.sum_shfl0_pc {
        gathered_ghost(ctx, g, w)
    } else {
        g
    }
}

proof fn lemma_gather_threads(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, w: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        0 <= w < ctx.n_threads() / 32,
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == ctx.plan.pcs.sum_shfl0_pc + 1,
    ensures
        tc_inv_threads(ctx, st, gathered_ghost(ctx, g, w)),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let g2 = gathered_ghost(ctx, g, w);
    let p = ctx.plan.pcs;
    reveal(tc_inv_threads);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pc = (#[trigger] st.threads[t]).pc;
        if pc < p.loop_hdr_pc {
            tc_th_prologue_ok(ctx, st, g2, t)
        } else if pc < p.loop_exit_pc {
            tc_th_persist_ok(ctx, st, g2, t) && tc_th_loop_ok(ctx, st, g2, t)
        } else {
            tc_th_persist_ok(ctx, st, g2, t) && tc_th_epi_ok(ctx, st, g2, t)
        }
    } by {
        if t / 32 == w {
            touch(st.threads[32 * w + t % 32]);
            assert(st.threads[t].pc == p.sum_shfl0_pc + 1);
        } else {
            assert(g2.th[t] == g.th[t]);
        }
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_gather_cta(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, w: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        0 <= w < ctx.n_threads() / 32,
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == ctx.plan.pcs.sum_shfl0_pc + 1,
    ensures
        tc_cta_inv(ctx, st, gathered_ghost(ctx, g, w)),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let g2 = gathered_ghost(ctx, g, w);
    let p = ctx.plan.pcs;
    reveal(tc_inv_shapes);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] st.threads[t]).pc
        < ctx.lines().len() && g2.th[t].iter == g.th[t].iter && g2.th[t].o_tile.len()
        == ctx.geo().o_reg_count() && g2.th[t] == (TcThreadGhost {
        o_tile: g2.th[t].o_tile,
        ..g.th[t]
    }) by {
        touch(g2.th[t]);
    }
    assert(tc_inv_shapes(ctx, st, g2));
    lemma_tc_pending_cong(ctx, st, st, g, g2);
    lemma_tc_events_cong(ctx, st, st, g, g2);
    lemma_tc_barriers_cong(ctx, st, st, g, g2);
    lemma_tc_smem_cong(ctx, st, st, g, g2);
    lemma_gather_threads(ctx, st, g, w);
}

proof fn lemma_gather_packed(ctx: TcCtaCtx, g: TcCtaGhost, w: int, t: int, u: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        0 <= u < ctx.n_threads(),
        t / 32 == w,
        u / 32 == w,
        t / 4 == u / 4,
    ensures
        ({
            let a = gathered_ghost(ctx, g, w).th[t];
            let b = gathered_ghost(ctx, g, w).th[u];
            &&& lane_weights_match(ctx, b, u)
            &&& a.o_tile[0].mass_w == b.o_tile[0].mass_w && a.o_tile[2].mass_w == b.o_tile[2].mass_w
            &&& a.o_tile[0].p_bf16 == b.o_tile[0].p_bf16 && a.o_tile[2].p_bf16 == b.o_tile[2].p_bf16
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_gather_equal(ctx, g, t, u, 0, 0);
    lemma_gather_equal(ctx, g, t, u, 2, 2);
    let b = gathered_ghost(ctx, g, w).th[u];
    assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] b.p_bf16[i]
        == b.o_tile[2 * tc_s_row_bit(i)].p_bf16[tc_s_col(ctx, u, i)] by {
        lemma_gather_own_weights(ctx, g, u, i, 2 * tc_s_row_bit(i));
    }
}

pub open spec fn gather_facts(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
) -> bool {
    let g2 = gathered_ghost(ctx, g, w);
    let p = ctx.plan.pcs;
    &&& g2.row_scores == g.row_scores
    &&& (forall|t: int|
        0 <= t < ctx.n_threads() ==> {
            let a = (#[trigger] pre.threads[t]).pc;
            let b = post.threads[t].pc;
            &&& g2.th[t].iter == g.th[t].iter
            &&& g2.th[t].o_acc == g.th[t].o_acc
            &&& if t / 32 == w {
                &&& a == p.sum_shfl0_pc && b == a + 1
                &&& g2.th[t].o_tile[0].m_new == g.th[t].o_tile[0].m_new
                &&& g2.th[t].o_tile[0].m_new_ideal == g.th[t].o_tile[0].m_new_ideal
                &&& g2.th[t].o_tile[2].m_new == g.th[t].o_tile[2].m_new
                &&& g2.th[t].o_tile[2].m_new_ideal == g.th[t].o_tile[2].m_new_ideal
            } else {
                b == a && g2.th[t] == g.th[t]
            }
        })
}

proof fn lemma_gather_facts(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, w: int)
    requires
        rescaling_context(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        pre.threads[32 * w].pc == ctx.plan.pcs.sum_shfl0_pc,
        warp_phases_agree(ctx, post, g),
    ensures
        gather_facts(ctx, pre, post, g, w),
        warp_phases_agree(ctx, post, gathered_ghost(ctx, g, w)),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let g2 = gathered_ghost(ctx, g, w);
    let p = ctx.plan.pcs;
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let a = (#[trigger] pre.threads[t]).pc;
        let b = post.threads[t].pc;
        &&& g2.th[t].iter == g.th[t].iter
        &&& g2.th[t].o_acc == g.th[t].o_acc
        &&& if t / 32 == w {
            &&& a == p.sum_shfl0_pc && b == a + 1
            &&& g2.th[t].o_tile[0].m_new == g.th[t].o_tile[0].m_new
            &&& g2.th[t].o_tile[0].m_new_ideal == g.th[t].o_tile[0].m_new_ideal
            &&& g2.th[t].o_tile[2].m_new == g.th[t].o_tile[2].m_new
            &&& g2.th[t].o_tile[2].m_new_ideal == g.th[t].o_tile[2].m_new_ideal
        } else {
            b == a && g2.th[t] == g.th[t]
        }
    } by {
        touch((post.threads[t], g2.th[t]));
        if t / 32 == w {
            touch((pre.threads[32 * w + t % 32], post.threads[32 * w + t % 32]));
        }
    }
    assert forall|v: int, l: int|
        0 <= v < ctx.n_threads() / 32 && 0 <= l < 32 implies tc_warp_phase(
        p,
        g2.th[32 * v + l].iter,
        (#[trigger] post.threads[32 * v + l]).pc,
    ) == tc_warp_phase(p, g2.th[32 * v].iter, post.threads[32 * v].pc) by {
        touch((pre.threads[32 * v + l], pre.threads[32 * v]));
    }
}

proof fn lemma_gather_maxima(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, w: int)
    requires
        rescaling_context(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        pre.threads[32 * w].pc == ctx.plan.pcs.sum_shfl0_pc,
        gather_facts(ctx, pre, post, g, w),
    ensures
        forall|t: int, u: int, r: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && t / 4 == u / 4 && (r == 0 || r
                == 2) ==> #[trigger] row_max_matches(ctx, post, gathered_ghost(ctx, g, w), t, u, r),
{
    hide(gathered_ghost);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_rescaling_local_inv);
    reveal(rescaling_history);
    let g2 = gathered_ghost(ctx, g, w);
    let p = ctx.plan.pcs;
    assert forall|t: int, u: int, r: int|
        0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && t / 4 == u / 4 && (r == 0 || r
            == 2) implies #[trigger] row_max_matches(ctx, post, g2, t, u, r) by {
        touch((pre.threads[t], pre.threads[u]));
        assert(row_max_matches(ctx, pre, g, t, u, r));
        assert forall|k: nat|
            #![trigger row_max_at(p,post.threads[t].pc,g2.th[t],r,k)]
            #![trigger row_max_at(p,post.threads[u].pc,g2.th[u],r,k)]
            true implies row_max_at(p, post.threads[t].pc, g2.th[t], r, k) == row_max_at(
            p,
            pre.threads[t].pc,
            g.th[t],
            r,
            k,
        ) && row_max_at(p, post.threads[u].pc, g2.th[u], r, k) == row_max_at(
            p,
            pre.threads[u].pc,
            g.th[u],
            r,
            k,
        ) by {}
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_gather_history(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
)
    requires
        rescaling_context(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        pre.threads[32 * w].pc == ctx.plan.pcs.sum_shfl0_pc,
        warp_phases_agree(ctx, post, g),
    ensures
        rescaling_history(ctx, post, gathered_ghost(ctx, g, w)),
        warp_phases_agree(ctx, post, gathered_ghost(ctx, g, w)),
{
    hide(gathered_ghost);
    lemma_gather_facts(ctx, pre, post, g, w);
    lemma_gather_maxima(ctx, pre, post, g, w);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_rescaling_local_inv);
    reveal(rescaling_history);
    let g2 = gathered_ghost(ctx, g, w);
    let p = ctx.plan.pcs;
    assert forall|t: int, u: int|
        0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && t / 4 == u
            / 4 implies #[trigger] packed_peers(ctx, post, g2, t, u) by {
        touch((pre.threads[t], pre.threads[u]));
        if t / 32 == w {
            lemma_gather_packed(ctx, g, w, t, u);
        } else {
            assert(packed_peers(ctx, pre, g, t, u));
        }
    }
    assert forall|t: int, oi: int|
        0 <= t < ctx.n_threads() && 0 <= oi
            < ctx.geo().o_reg_count() implies #[trigger] mass_witness(ctx, post, g2, t, oi) by {
        touch(pre.threads[t]);
        assert(mass_witness(ctx, pre, g, t, oi));
        reveal(tile_score_hit);
    }
}

} // verus!
