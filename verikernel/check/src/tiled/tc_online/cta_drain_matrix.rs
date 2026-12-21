//! Ring, rescaling and output frames for a matrix step and the two warp reductions.
use super::cta_ctx::*;
use super::cta_drain_clocks::*;
use super::cta_drain_epoch::*;
use super::cta_drain_frames::*;
use super::cta_drain_inv::*;
use super::cta_drain_matrix_effect::*;
use super::cta_drain_outer::*;
use super::cta_drain_peers::*;
use super::cta_drain_scope::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_frame::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_ring_arrive::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_wgmma::*;
use super::error_p_tile_aux::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_compute_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    r: (int, int),
) -> bool {
    let p = ctx.plan.pcs;
    let pc = pre.threads[r.0].pc;
    &&& tc_full_cta_inv(ctx, pre, g) && tc_cta_inv(ctx, post, h)
    &&& 0 <= r.0 && 0 < r.1 && r.0 + r.1 <= ctx.n_threads()
    &&& p.stage1_pc <= pc < p.advance_pc
    &&& (forall|l: int|
        0 <= l < r.1 ==> (#[trigger] pre.threads[r.0 + l]).pc == pc && post.threads[r.0 + l].pc
            == pc + 1)
    &&& (if r.1 == 1 {
        tc_step_env(ctx).step_single(pre, post, r.0)
    } else {
        tc_peer_frame(ctx, pre, post, r)
    })
    &&& (if line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) {
        r.1 == 32 && r.0 % 32 == 0
    } else {
        true
    })
    &&& h.row_scores == g.row_scores && h.q_phase == g.q_phase && h.epi == g.epi
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() ==> {
            let y = #[trigger] h.th[u];
            let x = g.th[u];
            &&& y.iter == x.iter && y.slot_laps == x.slot_laps && y.empty_laps == x.empty_laps
            &&& (!(r.0 <= u < r.0 + r.1) ==> y == x)
        })
    &&& (h.vt.iter != g.vt.iter ==> h.vt.iter == g.th[0].iter && r.0 == 0)
    &&& (h.vt.ready && !g.vt.ready ==> r.0 == 0)
    &&& (if pc == p.arrive_ce_pc {
        r.1 == 1 && tc_arrival(ctx, g, h, r.0) && h.vt == g.vt
    } else {
        h.slots == g.slots
    })
}

#[verifier::rlimit(30)]
pub proof fn lemma_compute_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    r: (int, int),
)
    requires
        tc_compute_frame(ctx, pre, post, g, h, r),
        !(g.q_phase is ReusedForO),
    ensures
        tc_ring_local_inv(ctx, post, h),
        tc_open_issue(ctx, post, h),
        tc_prologue_scratch_inv(ctx, post, h),
        tc_warp_epoch_ok(ctx, post, h),
        tc_epi_local_inv(ctx, post, h),
        forall|u: int|
            0 <= u < ctx.n_threads() ==> {
                let a = (#[trigger] pre.threads[u]).pc;
                if r.0 <= u < r.0 + r.1 {
                    a == pre.threads[r.0].pc && post.threads[u].pc == a + 1
                } else {
                    tc_unchanged(pre, post, g, h, u)
                }
            },
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.n_threads();
    let p = ctx.plan.pcs;
    let pc = pre.threads[r.0].pc;
    let warp = if line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) {
        r.0 / 32
    } else {
        -1int
    };
    if r.1 == 1 {
        lemma_scalar_effect(tc_step_env(ctx), pre, post, r.0);
    }
    assert forall|u: int| 0 <= u < n implies {
        let a = (#[trigger] pre.threads[u]).pc;
        if r.0 <= u < r.0 + r.1 {
            a == pc && post.threads[u].pc == a + 1
        } else {
            tc_unchanged(pre, post, g, h, u)
        }
    } by {
        if r.0 <= u < r.0 + r.1 {
            assert(pre.threads[r.0 + (u - r.0)].pc == pc);
            assert(post.threads[r.0 + (u - r.0)].pc == pc + 1);
        } else {
            assert(post.threads[u] == pre.threads[u]);
            assert(h.th[u] == g.th[u]);
        }
    }
    assert forall|u: int| 0 <= u < n implies tc_epoch_move(
        ctx,
        g.th[u].iter,
        pre.threads[u].pc,
        h.th[u].iter,
        (#[trigger] post.threads[u]).pc,
        u / 32 == warp,
    ) by {
        if warp >= 0 {
            assert((u / 32 == warp) == (r.0 <= u < r.0 + r.1));
        }
    }
    lemma_epoch_step(ctx, pre, post, g, h, warp);
    lemma_epi_local_frame(ctx, pre, post, g, h);
    if pc == p.arrive_ce_pc {
        let q = lemma_ring_arrive_ce_canonical(ctx, pre, g, r.0);
        assert(q == post);
        lemma_ring_arrive_ce_local(ctx, pre, post, g, h, r.0);
    } else {
        if h.vt.iter != g.vt.iter {
            reveal(tc_inv_threads);
            assert(tc_th_loop_ok(ctx, pre, g, 0));
        }
        if p.loop_body_pc < pre.threads[0].pc < ctx.plan.lp.pref_if_end {
            assert(r.0 > 0);
            if r.1 == 1 {
                lemma_empty_peers(ctx, pre, post, g, h, r.0);
            }
        }
        assert forall|u: int| 0 <= u < n implies {
            &&& #[trigger] tc_ring_thread_frame(ctx, pre, post, u)
            &&& h.th[u].iter == g.th[u].iter && h.th[u].slot_laps == g.th[u].slot_laps
        } by {
            let _ = pre.threads[u];
        }
        lemma_ring_local_frame(ctx, pre, post, g, h);
    }
    lemma_early_leader(ctx, pre, g, r.0);
    assert forall|s: nat|
        s < ctx.geo().stages && (#[trigger] h.slots[s as int]) != g.slots[s as int] implies {
        let a = g.slots[s as int];
        let b = h.slots[s as int];
        a is Readable && ((b is Readable && a->Readable_ep == b->Readable_ep && a->Readable_iter
            == b->Readable_iter) || (b is Empty && b->Empty_ep > 0))
    } by {}
    lemma_scratch_others(ctx, pre, post, g, h);
    reveal(tc_open_issue);
}

proof fn lemma_retire_hit(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
    i: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_retired(ctx, g, h, t),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().o_reg_count(),
        ctx.plan.pcs.stage2_pc <= pre.threads[t].pc < ctx.plan.pcs.advance_pc,
    ensures
        h.th[t].o_acc[i].mass_ge_one == tile_score_hit(ctx, g, t, i),
{
    if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_ctx_facts(ctx);
        lemma_rescaling_plan(ctx);
        reveal(tc_inv_threads);
        reveal(tc_bf16_tile_valid);
        reveal(tile_score_hit);
        assert(tc_th_loop_s2_ok(ctx, pre, g, t));
        let row = tc_o_row(ctx, t, i);
        let scores = g.row_scores[row - ctx.q_cta_row0()];
        let rv = ctx.row_vecs(row, tc_o_col(ctx, t, i), scores);
        let v = g.th[t].o_tile[i];
        assert(0 <= v.lo && v.hi <= ctx.kv_limit());
        assert forall|j: int|
            #![trigger rv.base.active[j]]
            #![trigger scores[j]]
            v.lo <= j < v.hi implies rv.base.active[j] == (j <= row) by {}
    }
}

pub proof fn lemma_matrix_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    r: (int, int),
)
    requires
        tc_compute_frame(ctx, pre, post, g, h, r),
        !(g.q_phase is ReusedForO),
        tc_matrix_pc(ctx, pre.threads[r.0].pc),
        tc_matrix_effect(ctx, g, h, r, pre.threads[r.0].pc),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, post, h),
        ctx.geo().backend == TcBackend::MmaSync ==> tc_mma_local_inv(ctx, post, h),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_compute_frame(ctx, pre, post, g, h, r);
    lemma_rescaling_plan(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    let pc = pre.threads[r.0].pc;
    let p = ctx.plan.pcs;
    lemma_tc_collective_scope(ctx, pc);
    if pc + 1 == p.advance_pc {
        assert forall|u: int, i: int|
            #![trigger h.th[u].o_acc[i]]
            r.0 <= u < r.0 + r.1 && 0 <= i
                < ctx.geo().o_reg_count() implies h.th[u].o_acc[i].mass_ge_one == tile_score_hit(
            ctx,
            g,
            u,
            i,
        ) by {
            lemma_retire_hit(ctx, pre, g, h, u, i);
        }
    }
    assert(history_frame(ctx, pre, post, g, h));
    assert(rescaling_frame_ok(ctx, pre, post, g, h));
    lemma_rescaling_local_frame(ctx, pre, post, g, h);
}

} // verus!
