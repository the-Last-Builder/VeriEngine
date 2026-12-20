//! Connect a four-lane maximum to the saved maximum of the preceding tile.
use super::cta_ctx::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_max::*;
use super::cta_rescaling_peers::*;
use super::shfl_aux::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn joined_value(
    ctx: TcCtaCtx,
    x: RescalingLane,
    t: int,
    rb: int,
    m: Maximum,
) -> bool {
    let a = x.gt.o_acc[2 * rb];
    let v = x.gt.o_tile[2 * rb];
    let f = Storage::F32;
    &&& tc_tile_max_ok(ctx, x, t, rb, m.word, m.ideal)
    &&& v.m_new_ideal == cut_max(a.m_ideal, m.ideal)
    &&& f.decode(v.m_new) == max(f.decode(a.m_word), f.decode(m.word))
}

#[verifier::opaque]
pub open spec fn joined_max(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> bool {
    exists|m: Maximum| #[trigger] joined_value(ctx, x, t, rb, m)
}

pub proof fn lemma_joined_frame(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int)
    requires
        joined_max(ctx, x, t, rb),
        x.gt.iter == y.gt.iter,
        x.row_scores == y.row_scores,
        x.gt.o_acc == y.gt.o_acc,
        x.gt.o_tile[2 * rb].m_new == y.gt.o_tile[2 * rb].m_new,
        x.gt.o_tile[2 * rb].m_new_ideal == y.gt.o_tile[2 * rb].m_new_ideal,
    ensures
        joined_max(ctx, y, t, rb),
{
    hide(maximum_over);
    reveal(joined_max);
    let m = choose|m: Maximum| #[trigger] joined_value(ctx, x, t, rb, m);
    lemma_maximum_frame(
        ctx,
        x,
        y,
        max_domain(4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int),
        m,
    );
    assert(joined_value(ctx, y, t, rb, m));
}

pub proof fn lemma_joined_agree(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    u: int,
    rb: int,
)
    requires
        joined_max(ctx, x, t, rb),
        joined_max(ctx, y, u, rb),
        t / 4 == u / 4,
        x.gt.iter == y.gt.iter,
        x.row_scores == y.row_scores,
        x.gt.o_acc[2 * rb].m_ideal == y.gt.o_acc[2 * rb].m_ideal,
        Storage::F32.decode(x.gt.o_acc[2 * rb].m_word) == Storage::F32.decode(
            y.gt.o_acc[2 * rb].m_word,
        ),
    ensures
        x.gt.o_tile[2 * rb].m_new_ideal == y.gt.o_tile[2 * rb].m_new_ideal,
        Storage::F32.decode(x.gt.o_tile[2 * rb].m_new) == Storage::F32.decode(
            y.gt.o_tile[2 * rb].m_new,
        ),
{
    hide(maximum_over);
    reveal(joined_max);
    let a = choose|m: Maximum| #[trigger] joined_value(ctx, x, t, rb, m);
    let b = choose|m: Maximum| #[trigger] joined_value(ctx, y, u, rb, m);
    let s = max_domain(4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int);
    lemma_maximum_frame(ctx, y, x, s, b);
    lemma_max_agreement(ctx, x, s, a, b);
}

pub proof fn lemma_joined_covers(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int)
    requires
        0 <= i < ctx.geo().s_reg_count(),
        ctx.geo().s_reg_count() >= 4,
        joined_max(ctx, x, t, tc_s_row_bit(i)),
    ensures
        Storage::F32.decode(tc_masked_score_word(ctx, x, t, i)) <= Storage::F32.decode(
            x.gt.o_tile[2 * tc_s_row_bit(i)].m_new,
        ),
{
    reveal(joined_max);
    let rb = tc_s_row_bit(i);
    let m = choose|m: Maximum| #[trigger] joined_value(ctx, x, t, rb, m);
    let s = max_domain(4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int);
    assert(s.contains((t, i)));
    assert(m.covers(score_at(ctx, x, (t, i))));
}

} // verus!
