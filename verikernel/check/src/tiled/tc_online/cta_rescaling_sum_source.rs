//! Moving from lane stripes to the two row reductions at their common rendezvous.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_gather::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_local_sums::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_publish::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_frame::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::packed::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn sum_terms(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> Seq<Mass> {
    let tile = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, 2 * rb);
    row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w)
}

pub open spec fn sum_source(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> bool {
    let n = (ctx.geo().bc / 4) as nat;
    &&& butterfly_sums(ctx, x, t, rb)
    &&& (x.th.pc == ctx.plan.pcs.sum_shfl0_pc ==> mass_reg(
        x,
        ctx.plan.lp.f_sc[rb],
        stripe_mass(sum_terms(ctx, x, t, rb), t % 4, n),
        n,
        n,
    ))
}

pub open spec fn reductions_ready(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    &&& running_rows(ctx, x, t)
    &&& rescaled_registers(ctx, x, t)
    &&& rescaling_weight_registers(ctx, x, t)
    &&& sum_source(ctx, x, t, 0) && sum_source(ctx, x, t, 1)
}

proof fn lemma_gather_source(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, rb: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        rb == 0 || rb == 1,
        g.th[t].iter < ctx.num_iters(),
        pre.threads[t].pc == ctx.plan.pcs.sum_shfl0_pc,
        lane_sums(ctx, rescaling_lane(pre, g, t), t, rb),
    ensures
        sum_source(ctx, rescaling_lane(pre, gathered_ghost(ctx, g, t / 32), t), t, rb),
{
    hide(Mass::accum);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_gather_stripe(ctx, pre, g, t, rb);
    let n = ctx.geo().bc as int / 4;
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(pre, gathered_ghost(ctx, g, t / 32), t);
    let i = local_element(rb, n - 1);
    assert(0 <= i < ctx.geo().s_reg_count());
    lemma_weight_slot(ctx, pre.threads[t].pc as int, i);
    let a = stripe_mass(local_terms(ctx, x, t, rb), t % 4, n as nat);
    assert(mass_reg(x, ctx.plan.lp.f_sc[rb], a, n as nat, n as nat));
    assert(y.gt.o_tile[2 * rb] == gather_weights(ctx, g, t, 2 * rb));
    assert(stripe_mass(sum_terms(ctx, y, t, rb), t % 4, n as nat) == a);
}

proof fn lemma_gather_running(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, oi: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count(),
        g.th[t].iter < ctx.num_iters(),
        pre.threads[t].pc == ctx.plan.pcs.sum_shfl0_pc,
        rescaling_rendezvous(ctx, pre, t / 32),
        before_gather(ctx, rescaling_lane(pre, g, t), t, oi),
    ensures
        running_cell(ctx, rescaling_lane(pre, gathered_ghost(ctx, g, t / 32), t), t, oi),
{
    hide(tile_weights_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_gather_valid(ctx, pre, g, t, oi);
    let r = 2 * tc_s_row_bit(oi);
    lemma_gather_equal(ctx, g, t, t, oi, r);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(pre, gathered_ghost(ctx, g, t / 32), t);
    let n = ctx.geo().bc as nat;
    let it = x.gt.iter;
    assert((it + 1) * n == it * n + n) by (nonlinear_arith);
    assert(y.gt.o_tile[oi] == gather_weights(ctx, g, t, oi));
    assert(y.gt.o_tile[r] == gather_weights(ctx, g, t, r));
    assert(x.gt.o_tile[oi].lo == y.gt.o_tile[oi].lo && x.gt.o_tile[oi].hi == y.gt.o_tile[oi].hi);
}

pub proof fn lemma_reductions_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        rescaling_context(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        rescaling_rendezvous(ctx, pre, t / 32),
        ctx.plan.pcs.sum_shfl0_pc <= pre.threads[t].pc,
    ensures
        reductions_ready(ctx, rescaling_lane(pre, shuffle_ghost(ctx, pre, g, t / 32), t), t),
{
    hide(Mass::accum);
    hide(before_gather);
    hide(running_cell);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let w = t / 32;
    let p = ctx.plan.pcs;
    let x = rescaling_lane(pre, g, t);
    assert(pre.threads[32 * w + t % 32].pc == pre.threads[32 * w].pc);
    assert(lane_ex2_ok(ctx, x, t)) by {
        reveal(tc_rescaling_local_inv);
        assert(tc_rescaling_s1_ok(ctx, pre, g, t));
    }
    reveal(lane_ex2_ok);
    if pre.threads[t].pc == p.sum_shfl0_pc {
        assert(g.th[t].iter < ctx.num_iters()) by {
            reveal(tc_inv_threads);
            assert(tc_th_loop_ok(ctx, pre, g, t));
        }
        let y = rescaling_lane(pre, gathered_ghost(ctx, g, w), t);
        lemma_gather_source(ctx, pre, g, t, 0);
        lemma_gather_source(ctx, pre, g, t, 1);
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] running_cell(
            ctx,
            y,
            t,
            i,
        ) by {
            lemma_gather_running(ctx, pre, g, t, i);
        }
        assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] y.gt.p_bf16[i]
            == y.gt.o_tile[2 * tc_s_row_bit(i)].p_bf16[tc_s_col(ctx, t, i)] by {
            lemma_gather_own_weights(ctx, g, t, i, 2 * tc_s_row_bit(i));
        }
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies {
            let v = #[trigger] y.gt.o_tile[i];
            &&& v.lo == x.gt.o_tile[i].lo
            &&& v.num_rescaled == x.gt.o_tile[i].num_rescaled
            &&& v.m_new == x.gt.o_tile[i].m_new && v.m_new_ideal == x.gt.o_tile[i].m_new_ideal
        } by {
            assert(before_gather(ctx, x, t, i));
            reveal(before_gather);
        }
        touch((y.gt.o_tile[0], y.gt.o_tile[2]));
        assert(rescaled_registers(ctx, y, t));
        assert(rescaling_weight_registers(ctx, y, t));
    }
}

proof fn lemma_equal_rows(a: Samples, b: Samples, lo: int, m: Cut, ws: Seq<int>)
    requires
        a.scores == b.scores,
        a.active == b.active,
    ensures
        row_mass(a, lo, m, ws) == row_mass(b, lo, m, ws),
{
    assert(row_mass(a, lo, m, ws) =~= row_mass(b, lo, m, ws));
}

pub proof fn lemma_group_row(ctx: TcCtaCtx, t: int, u: int, i: int)
    requires
        t / 4 == u / 4,
    ensures
        tc_o_row(ctx, t, i) == tc_o_row(ctx, u, i),
{
    assert(t / 4 == 8 * (t / 32) + t % 32 / 4);
    assert(u / 4 == 8 * (u / 32) + u % 32 / 4);
    assert(t / 32 == u / 32);
    assert(t / 32 == 4 * (t / 128) + t % 128 / 32);
    assert(u / 32 == 4 * (u / 128) + u % 128 / 32);

    assert(t / 128 == u / 128 && t % 128 / 32 == u % 128 / 32 && t % 32 / 4 == u % 32 / 4);
}

proof fn lemma_running_lo(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int)
    requires
        0 <= i < ctx.geo().o_reg_count(),
        running_rows(ctx, x, t),
    ensures
        x.gt.o_tile[i].lo == (x.gt.iter * (ctx.geo().bc as nat)) as int,
{
    assert(running_cell(ctx, x, t, i));
}

pub proof fn lemma_sum_terms_equal(
    ctx: TcCtaCtx,
    x: RescalingLane,
    z: RescalingLane,
    t: int,
    u: int,
    rb: int,
)
    requires
        t / 4 == u / 4,
        rb == 0 || rb == 1,
        x.gt.iter == z.gt.iter,
        running_rows(ctx, x, t),
        running_rows(ctx, z, u),
        2 * rb < ctx.geo().o_reg_count(),
        x.gt.o_tile[2 * rb].m_new_ideal == z.gt.o_tile[2 * rb].m_new_ideal,
        x.gt.o_tile[2 * rb].mass_w == z.gt.o_tile[2 * rb].mass_w,
    ensures
        sum_terms(ctx, x, t, rb) == sum_terms(ctx, z, u, rb),
{
    hide(running_cell);
    hide(row_mass);
    let i = 2 * rb;
    lemma_running_lo(ctx, x, t, i);
    lemma_running_lo(ctx, z, u, i);
    lemma_group_row(ctx, t, u, i);
    let a = output_row(ctx, x, t, i).samples();
    let b = output_row(ctx, z, u, i).samples();
    assert(a.scores == b.scores && a.active == b.active);
    let v = x.gt.o_tile[i];
    assert(v.lo == z.gt.o_tile[i].lo);
    lemma_equal_rows(a, b, v.lo, v.m_new_ideal, v.mass_w);
}

} // verus!
