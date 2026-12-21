//! Each shuffle replaces the scratch value with the opposite stripe or pair.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_peers::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_publish::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_sum_source::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_warp_frame::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::packed::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_sum_shuffle_registers(
    ctx: TcCtaCtx,
    t: int,
    x: RescalingLane,
    y: RescalingLane,
    z: RescalingLane,
)
    requires
        ctx.wf(),
        reductions_ready(ctx, x, t),
        rescaling_pc_is_warp(ctx.plan.pcs, x.th.pc),
        ctx.plan.pcs.sum_shfl0_pc <= x.th.pc,
        shuffle_values(ctx, x, y, z),
        y.gt == x.gt,
        y.row_scores == x.row_scores,
    ensures
        running_rows(ctx, y, t),
        rescaled_registers(ctx, y, t),
        rescaling_weight_registers(ctx, y, t),
{
    hide(rescaled_cell);
    hide(tile_weights_ok);
    hide(tile_mass_ok);
    hide(sum_source);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    let regs = &ctx.plan.regs;
    let lp = &ctx.plan.lp;
    assert(same_float(x, y, regs.m0) && same_float(x, y, regs.m1));
    assert(same_float(x, y, regs.l0) && same_float(x, y, regs.l1));
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] running_cell(
        ctx,
        y,
        t,
        i,
    ) by {
        assert(running_cell(ctx, x, t, i));
        let r = tc_s_row_bit(i);
        assert((x.th.pc > mass_start(ctx, r) + 4) == (y.th.pc > mass_start(ctx, r) + 4));
        if r == 0 {
        } else {
        }
    }
    assert forall|i: int|
        #![trigger x.gt.o_tile[i]]
        0 <= i < ctx.geo().o_reg_count() implies same_float(x, y, regs.o_regs@[i]) by {}
    assert forall|i: int|
        #![trigger lp.s_regs@[i]]
        0 <= i < ctx.geo().s_reg_count() implies same_float(x, y, lp.s_regs@[i]) by {}
}

#[verifier::rlimit(20)]
proof fn lemma_butterfly_receive(
    ctx: TcCtaCtx,
    t: int,
    x: RescalingLane,
    y: RescalingLane,
    z: RescalingLane,
    rb: int,
)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        rescaling_pc_is_warp(ctx.plan.pcs, x.th.pc),
        ctx.plan.pcs.sum_shfl0_pc <= x.th.pc,
        shuffle_values(ctx, x, y, z),
        y.gt == x.gt,
        y.row_scores == x.row_scores,
        sum_source(ctx, x, t, rb),
        sum_source(ctx, z, butterfly_peer(ctx.plan.pcs, t, x.th.pc), rb),
        sum_terms(ctx, x, t, rb) == sum_terms(ctx, z, butterfly_peer(ctx.plan.pcs, t, x.th.pc), rb),
    ensures
        butterfly_sums(ctx, y, t, rb),
{
    hide(Mass::accum);
    hide(Mass::plus);
    hide(stripe_mass);
    hide(row_mass);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    let pc = x.th.pc;
    let start = mass_start(ctx, rb);
    let f = ctx.plan.lp.f_sc;
    let u = butterfly_peer(ctx.plan.pcs, t, pc);
    assert(same_float(x, y, f[rb])) by {
        if rb == 0 {
        } else {
        }
    }
    if pc == start || pc == start + 2 {
        assert(spec_current_f(y.th, f[2]) == spec_current_f(z.th, f[rb]));
        assert(ideal_reg(y.th, y.iv, f[2]) == ideal_reg(z.th, z.iv, f[rb]));
        let pair = 2 * ((t % 4) / 2);
        if pc == start {
            assert(u % 4 == pair + 1 - t % 2);
        } else {
            assert(2 * ((u % 4) / 2) == 2 - pair);
        }
    }
}

pub proof fn lemma_sum_shuffle_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        32 * w <= t < 32 * w + 32,
        shuffle_write(ctx, pre, post, t),
        ctx.plan.pcs.sum_shfl0_pc <= pre.threads[32 * w].pc,
        rescaling_history(ctx, post, shuffle_ghost(ctx, pre, g, w)),
    ensures
        tc_rescaling_ex2_ok(ctx, post, shuffle_ghost(ctx, pre, g, w), t),
{
    hide(running_cell);
    hide(rescaled_registers);
    hide(rescaling_weight_registers);
    hide(butterfly_sums);
    hide(mass_reg);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_shuffle_values(ctx, pre, post, g, w, t);
    let g2 = shuffle_ghost(ctx, pre, g, w);
    let p = ctx.plan.pcs;
    let pc = pre.threads[t].pc;
    let u = butterfly_peer(p, t, pc);
    touch((pre.threads[32 * w + (u - 32 * w)], post.threads[32 * w + (u - 32 * w)]));
    assert(t / 32 == w && u / 32 == w);
    lemma_reductions_ready(ctx, pre, g, t);
    lemma_reductions_ready(ctx, pre, g, u);
    let x = rescaling_lane(pre, g2, t);
    let z = rescaling_lane(pre, g2, u);
    let y = rescaling_lane(post, g2, t);
    assert(g2.th[t].iter == g.th[t].iter && g2.th[u].iter == g.th[u].iter);
    assert(shuffle_values(ctx, x, y, z));
    lemma_sum_shuffle_registers(ctx, t, x, y, z);
    lemma_new_max_agreement(ctx, post, g2, t, u);
    assert(packed_peers(ctx, post, g2, t, u)) by {
        reveal(rescaling_history);
    }
    lemma_sum_terms_equal(ctx, x, z, t, u, 0);
    lemma_sum_terms_equal(ctx, x, z, t, u, 1);
    lemma_butterfly_receive(ctx, t, x, y, z, 0);
    lemma_butterfly_receive(ctx, t, x, y, z, 1);
    reveal(lane_ex2_ok);
}

proof fn lemma_warp_inactive(ctx: TcCtaCtx, x: RescalingLane, t: int)
    requires
        ctx.wf(),
        ctx.plan.pcs.max_shfl0_pc <= x.th.pc,
    ensures
        lane_s1_ok(ctx, x, t),
        x.th.pc < ctx.plan.pcs.ex2_pc ==> lane_ex2_ok(ctx, x, t),
        ctx.plan.pcs.ex2_pc <= x.th.pc ==> lane_max_ok(ctx, x, t),
{
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    reveal(lane_ex2_ok);
    reveal(lane_max_ok);
}

pub proof fn lemma_shuffle_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
)
    requires
        rescaling_context(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        rescaling_history(ctx, post, shuffle_ghost(ctx, pre, g, w)),
        warp_phases_agree(ctx, post, shuffle_ghost(ctx, pre, g, w)),
        forall|l: int| 0 <= l < 32 ==> #[trigger] shuffle_write(ctx, pre, post, 32 * w + l),
    ensures
        tc_rescaling_local_inv(ctx, post, shuffle_ghost(ctx, pre, g, w)),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let p = ctx.plan.pcs;
    let g2 = shuffle_ghost(ctx, pre, g, w);
    let b = 32 * w;
    let pc = pre.threads[b].pc;
    reveal(tc_rescaling_local_inv);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] tc_rescaling_s1_ok(
        ctx,
        post,
        g2,
        t,
    ) && tc_rescaling_max_ok(ctx, post, g2, t) && tc_rescaling_ex2_ok(ctx, post, g2, t) by {
        assert(tc_rescaling_s1_ok(ctx, pre, g, t));
        let x = rescaling_lane(pre, g, t);
        let y = rescaling_lane(post, g2, t);
        if b <= t < b + 32 {
            assert(shuffle_write(ctx, pre, post, b + (t - b)));
            assert(pre.threads[b + (t - b)].pc == pc);
            lemma_warp_inactive(ctx, y, t);
            if pc < p.rescale_pc {
                lemma_shuffle_values(ctx, pre, post, g, w, t);
                let u = butterfly_peer(p, t, pc);
                assert(tc_rescaling_s1_ok(ctx, pre, g, u));
                lemma_max_shuffle_lane(ctx, t, x, y, rescaling_lane(pre, g, u));
            } else {
                lemma_sum_shuffle_lane(ctx, pre, post, g, w, t);
            }
        } else {
            reveal(tc_inv_shapes);
            touch((post.threads[t], post.ideal_regs[t], g2.th[t]));
            assert(x == y);
        }
    }
}

} // verus!
