//! Running maxima are identified by their iteration, including a pending update
//! between the second maximum and the retirement of the output tile.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_init::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_lane::*;
use super::cta_rescaling_plan::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn completed_tiles(p: TcPcs, pc: nat, it: nat) -> nat {
    if p.advance_pc <= pc < p.loop_exit_pc {
        it + 1
    } else {
        it
    }
}

pub open spec fn row_max_at(p: TcPcs, pc: nat, gt: TcThreadGhost, r: int, k: nat) -> Option<
    (real, Cut),
> {
    if completed_tiles(p, pc, gt.iter) == k {
        let a = gt.o_acc[r];
        Some((Storage::F32.decode(a.m_word), a.m_ideal))
    } else if p.rescale_pc + 1 < pc < p.advance_pc && k == gt.iter + 1 {
        let tile = gt.o_tile[r];
        Some((Storage::F32.decode(tile.m_new), tile.m_new_ideal))
    } else {
        None
    }
}

pub open spec fn row_max_matches(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    u: int,
    r: int,
) -> bool {
    let p = ctx.plan.pcs;
    forall|k: nat|
        #![trigger row_max_at(p,st.threads[t].pc,g.th[t],r,k)]
        #![trigger row_max_at(p,st.threads[u].pc,g.th[u],r,k)]
        {
            let a = row_max_at(p, st.threads[t].pc, g.th[t], r, k);
            let b = row_max_at(p, st.threads[u].pc, g.th[u], r, k);
            a is Some && b is Some ==> a == b
        }
}

pub open spec fn mass_witness(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, oi: int) -> bool {
    let gt = g.th[t];
    let pc = st.threads[t].pc;
    let p = ctx.plan.pcs;
    let acc = gt.o_acc[oi];
    &&& (if completed_tiles(p, pc, gt.iter) == 0 {
        acc.m_word == 0xc180_0000 && acc.m_ideal == Cut::point(-16real)
    } else {
        acc.mass_ge_one
    })
    &&& (p.stage2_pc <= pc < p.advance_pc ==> {
        let root = gt.o_tile[2 * tc_s_row_bit(oi)];
        &&& tile_score_hit(ctx, g, t, oi)
        &&& gt.o_tile[oi].p_bf16 == root.p_bf16
        &&& gt.o_tile[oi].m_new_ideal == root.m_new_ideal
    })
}

pub open spec fn packed_peers(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, u: int) -> bool {
    let p = ctx.plan.pcs;
    let x = g.th[t];
    let y = g.th[u];
    p.sum_shfl0_pc < st.threads[t].pc < p.advance_pc && p.sum_shfl0_pc < st.threads[u].pc
        < p.advance_pc && x.iter == y.iter ==> {
        &&& lane_weights_match(ctx, y, u)
        &&& x.o_tile[0].mass_w == y.o_tile[0].mass_w
        &&& x.o_tile[2].mass_w == y.o_tile[2].mass_w
        &&& x.o_tile[0].p_bf16 == y.o_tile[0].p_bf16
        &&& x.o_tile[2].p_bf16 == y.o_tile[2].p_bf16
    }
}

#[verifier::opaque]
pub open spec fn rescaling_history(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    &&& (forall|t: int, u: int|
        0 <= t < n && 0 <= u < n && t / 4 == u / 4 ==> #[trigger] packed_peers(ctx, st, g, t, u))
    &&& (forall|t: int, oi: int|
        0 <= t < n && 0 <= oi < ctx.geo().o_reg_count() ==> #[trigger] mass_witness(
            ctx,
            st,
            g,
            t,
            oi,
        ))
    &&& (forall|t: int, u: int, r: int|
        0 <= t < n && 0 <= u < n && t / 4 == u / 4 && (r == 0 || r == 2)
            ==> #[trigger] row_max_matches(ctx, st, g, t, u, r))
}

pub open spec fn retained_weights(x: TcThreadGhost, y: TcThreadGhost) -> bool {
    &&& x.p_bf16 == y.p_bf16
    &&& x.o_tile[0].m_new == y.o_tile[0].m_new
    &&& x.o_tile[0].m_new_ideal == y.o_tile[0].m_new_ideal
    &&& x.o_tile[2].m_new == y.o_tile[2].m_new
    &&& x.o_tile[2].m_new_ideal == y.o_tile[2].m_new_ideal
    &&& x.o_tile[0].mass_w == y.o_tile[0].mass_w
    &&& x.o_tile[2].mass_w == y.o_tile[2].mass_w
    &&& x.o_tile[0].p_bf16 == y.o_tile[0].p_bf16
    &&& x.o_tile[2].p_bf16 == y.o_tile[2].p_bf16
}

/// Matrix products preserve the packed weights, row maxima and tile bounds.
pub open spec fn tc_tile_frame(ctx: TcCtaCtx, x: TcThreadGhost, y: TcThreadGhost) -> bool {
    &&& retained_weights(x, y)
    &&& forall|i: int|
        0 <= i < ctx.geo().o_reg_count() ==> {
            let a = x.o_tile[i];
            let b = #[trigger] y.o_tile[i];
            &&& a.lo == b.lo && a.hi == b.hi
            &&& a.m_new == b.m_new && a.m_new_ideal == b.m_new_ideal
            &&& a.p_bf16 == b.p_bf16
        }
}

/// Initialization preserves the starting maxima. After the first tile, only
/// retirement of a Stage-2 tile changes a committed accumulator.
pub open spec fn history_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
) -> bool {
    let p = ctx.plan.pcs;
    forall|t: int|
        0 <= t < ctx.n_threads() ==> {
            let a = (#[trigger] pre.threads[t]).pc;
            let b = post.threads[t].pc;
            let x = g.th[t];
            let y = g2.th[t];
            &&& (p.rescale_pc + 1 < b < p.advance_pc ==> p.rescale_pc + 1 < a < p.advance_pc && (
            p.stage2_pc <= b ==> p.stage2_pc <= a) && (p.sum_shfl0_pc < b ==> p.sum_shfl0_pc < a
                && x.p_bf16 == y.p_bf16) && y.iter == x.iter && (y.o_tile == x.o_tile || (
            p.sum_shfl0_pc < b <= p.pack_pc && retained_weights(x, y)) || (p.stage2_pc <= b
                && tc_tile_frame(ctx, x, y))))
            &&& if completed_tiles(p, a, x.iter) == completed_tiles(p, b, y.iter) {
                x.o_acc == y.o_acc || (b < p.stage2_pc && completed_tiles(p, a, x.iter) == 0
                    && forall|i: int|
                    0 <= i < ctx.geo().o_reg_count() ==> (#[trigger] y.o_acc[i]).m_word
                        == x.o_acc[i].m_word && y.o_acc[i].m_ideal == x.o_acc[i].m_ideal)
            } else {
                &&& p.stage2_pc <= a < p.advance_pc && b == p.advance_pc && y.iter == x.iter
                &&& forall|oi: int|
                    0 <= oi < ctx.geo().o_reg_count() ==> {
                        let out = #[trigger] y.o_acc[oi];
                        &&& out.m_word == x.o_tile[oi].m_new
                        &&& out.m_ideal == x.o_tile[oi].m_new_ideal
                        &&& out.mass_ge_one == tile_score_hit(ctx, g, t, oi)
                    }
            }
        }
}

pub proof fn lemma_history_init(ctx: TcCtaCtx, g: TcCtaGhost)
    requires
        ctx.wf(),
        g == tc_initial_ghost(ctx, g.row_scores),
    ensures
        rescaling_history(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(rescaling_history);
    let st = cta_initial(&ctx.p, ctx.mem, ctx.n_threads());
    assert forall|t: int, u: int, r: int|
        0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && t / 4 == u / 4 && (r == 0 || r
            == 2) implies #[trigger] row_max_matches(ctx, st, g, t, u, r) by {
        assert(g.th[t] == g.th[u] && st.threads[t] == st.threads[u]);
    }
}

proof fn lemma_max_retained(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    cell: (int, int),
)
    requires
        ctx.wf(),
        history_frame(ctx, pre, post, g, g2),
        0 <= cell.0 < ctx.n_threads(),
        0 <= cell.1 < ctx.geo().o_reg_count(),
        cell.1 == 0 || cell.1 == 2,
    ensures
        ({
            let p = ctx.plan.pcs;
            let (t, r) = cell;
            forall|k: nat|
                #![trigger row_max_at(p,post.threads[t].pc,g2.th[t],r,k)]
                row_max_at(p, post.threads[t].pc, g2.th[t], r, k) is Some ==> row_max_at(
                    p,
                    post.threads[t].pc,
                    g2.th[t],
                    r,
                    k,
                ) == row_max_at(p, pre.threads[t].pc, g.th[t], r, k)
        }),
{
    lemma_rescaling_plan(ctx);
    let (t, r) = cell;
    let p = ctx.plan.pcs;
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    if completed_tiles(p, a, g.th[t].iter) != completed_tiles(p, b, g2.th[t].iter) {
        assert(g2.th[t].o_acc[r].m_word == g.th[t].o_tile[r].m_new);
    }
}

pub proof fn lemma_history_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        rescaling_history(ctx, pre, g),
        history_frame(ctx, pre, post, g, g2),
        g2.row_scores == g.row_scores,
    ensures
        rescaling_history(ctx, post, g2),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(rescaling_history);
    let p = ctx.plan.pcs;
    assert forall|t: int, u: int|
        0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && t / 4 == u
            / 4 implies #[trigger] packed_peers(ctx, post, g2, t, u) by {
        assert(packed_peers(ctx, pre, g, t, u));
        let a = pre.threads[t].pc;
        let b = pre.threads[u].pc;
        if p.sum_shfl0_pc < post.threads[t].pc < p.advance_pc && p.sum_shfl0_pc < post.threads[u].pc
            < p.advance_pc && g2.th[t].iter == g2.th[u].iter {
            assert(lane_weights_match(ctx, g.th[u], u));
            assert forall|i: int|
                0 <= i < ctx.geo().s_reg_count() implies #[trigger] g2.th[u].p_bf16[i]
                == g2.th[u].o_tile[2 * tc_s_row_bit(i)].p_bf16[tc_s_col(ctx, u, i)] by {
                touch(g.th[u].p_bf16[i]);
            }
        }
    }
    assert forall|t: int, oi: int|
        0 <= t < ctx.n_threads() && 0 <= oi
            < ctx.geo().o_reg_count() implies #[trigger] mass_witness(ctx, post, g2, t, oi) by {
        assert(mass_witness(ctx, pre, g, t, oi));
        let a = pre.threads[t].pc;
        let b = post.threads[t].pc;
        if completed_tiles(p, a, g.th[t].iter) != completed_tiles(p, b, g2.th[t].iter) {
            assert(g2.th[t].o_acc[oi].mass_ge_one == tile_score_hit(ctx, g, t, oi));
        } else {
            assert(g2.th[t].o_acc[oi].m_word == g.th[t].o_acc[oi].m_word);
            reveal(tile_score_hit);
        }
    }
    assert forall|t: int, u: int, r: int|
        0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && t / 4 == u / 4 && (r == 0 || r
            == 2) implies #[trigger] row_max_matches(ctx, post, g2, t, u, r) by {
        assert(row_max_matches(ctx, pre, g, t, u, r));
        lemma_max_retained(ctx, pre, post, g, g2, (t, r));
        lemma_max_retained(ctx, pre, post, g, g2, (u, r));
    }
}

pub proof fn lemma_new_max_agreement(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, u: int)
    requires
        rescaling_history(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= u < ctx.n_threads(),
        t / 4 == u / 4,
        g.th[t].iter == g.th[u].iter,
        ctx.plan.pcs.rescale_pc + 1 < st.threads[t].pc < ctx.plan.pcs.advance_pc,
        ctx.plan.pcs.rescale_pc + 1 < st.threads[u].pc < ctx.plan.pcs.advance_pc,
    ensures
        g.th[t].o_tile[0].m_new_ideal == g.th[u].o_tile[0].m_new_ideal,
        g.th[t].o_tile[2].m_new_ideal == g.th[u].o_tile[2].m_new_ideal,
{
    reveal(rescaling_history);
    let p = ctx.plan.pcs;
    let k = g.th[t].iter + 1;
    assert(row_max_matches(ctx, st, g, t, u, 0) && row_max_matches(ctx, st, g, t, u, 2));
    assert(row_max_at(p, st.threads[t].pc, g.th[t], 0, k) is Some);
    assert(row_max_at(p, st.threads[t].pc, g.th[t], 2, k) is Some);
}

} // verus!
