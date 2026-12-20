//! Four-lane shuffle sources and preservation of the per-lane maxima.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_publish::*;
use super::cta_rescaling_warp::*;
use super::cta_rescaling_warp_frame::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::shfl_aux::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::shuffle::*;
use vstd::prelude::*;

verus! {

pub open spec fn butterfly_peer(p: TcPcs, t: int, pc: nat) -> int {
    if pc == rescaling_shuffle_start(p, pc) {
        t - (t % 2) + (1 - t % 2)
    } else {
        4 * (t / 4) + ((t % 4) + 2) % 4
    }
}

pub open spec fn shuffle_values(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    z: RescalingLane,
) -> bool {
    let p = ctx.plan.pcs;
    let f = ctx.plan.lp.f_sc;
    let r = rescaling_shuffle_inst(ctx, x.th.pc)->ShflSyncBflyF32_src_f;
    &&& y.th.pc == x.th.pc + 1 && y.th.r == x.th.r && y.th.p == x.th.p
    &&& x.th.pc == z.th.pc && x.gt.iter == z.gt.iter
    &&& spec_current_f(y.th, f[2]) == spec_current_f(z.th, r)
    &&& ideal_reg(y.th, y.iv, f[2]) == ideal_reg(z.th, z.iv, r)
    &&& (forall|a: RegF32| a.id != f[2].id ==> #[trigger] same_float(x, y, a))
}

pub proof fn lemma_shuffle_values(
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
    ensures
        ({
            let pc = pre.threads[t].pc;
            let u = butterfly_peer(ctx.plan.pcs, t, pc);
            let g2 = shuffle_ghost(ctx, pre, g, w);
            &&& pc == pre.threads[32 * w].pc
            &&& t / 4 == u / 4 && 32 * w <= u < 32 * w + 32
            &&& shuffle_values(
                ctx,
                rescaling_lane(pre, g, t),
                rescaling_lane(post, g2, t),
                rescaling_lane(pre, g, u),
            )
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_shuffle_ready(ctx, pre, g, w);
    let b = 32 * w;
    let l = t - b;
    let pc = pre.threads[b].pc;
    let inst = rescaling_shuffle_inst(ctx, pc);
    let u = butterfly_peer(ctx.plan.pcs, t, pc);
    let f = ctx.plan.lp.f_sc;
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, shuffle_ghost(ctx, pre, g, w), t);
    lemma_rescaling_line_scope(ctx, pc);
    reveal(tc_inv_shapes);
    lemma_shuffle_execute(shuffle_context(ctx, w), pre, pc);
    lemma_shfl_bfly_step_warp(shuffle_context(ctx, w), pre, post, pc, inst);
    lemma_shfl4_peers(l / 4, l % 4);
    let offset = inst->ShflSyncBflyF32_offset;
    assert(b + shuffle_peer(l, offset) == u);
    touch(
        (
            post.threads[b + l],
            pre.threads[b + l],
            pre.threads[b + (u - b)],
            g.th[b + l],
            g.th[b + (u - b)],
        ),
    );
    assert(spec_current_f(post.threads[b + l], f[2]) == spec_current_f(
        pre.threads[u],
        inst->ShflSyncBflyF32_src_f,
    ));
    assert forall|r: RegF32| r.id != f[2].id implies #[trigger] same_float(x, y, r) by {
        touch((post.threads[t].f[r.id as int], post.ideal_regs[t].get(r.id)));
    }
}

pub proof fn lemma_maximum_frame(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    s: ISet<(int, int)>,
    m: Maximum,
)
    requires
        x.gt.iter == y.gt.iter,
        x.row_scores == y.row_scores,
        maximum_over(ctx, x, s, m),
    ensures
        maximum_over(ctx, y, s, m),
{
    assert forall|k: (int, int)| #[trigger] s.contains(k) implies score_at(ctx, x, k) == score_at(
        ctx,
        y,
        k,
    ) by {}
}

pub proof fn lemma_max_shuffle_lane(
    ctx: TcCtaCtx,
    t: int,
    x: RescalingLane,
    y: RescalingLane,
    z: RescalingLane,
)
    requires
        ctx.wf(),
        rescaling_pc_is_warp(ctx.plan.pcs, x.th.pc),
        x.th.pc < ctx.plan.pcs.rescale_pc,
        shuffle_values(ctx, x, y, z),
        lane_max_ok(ctx, x, t),
        lane_max_ok(ctx, z, butterfly_peer(ctx.plan.pcs, t, x.th.pc)),
        y.gt == x.gt,
        x.row_scores == y.row_scores,
        y.row_scores == z.row_scores,
    ensures
        lane_max_ok(ctx, y, t),
{
    hide(maximum_over);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    reveal(lane_max_ok);
    let p = ctx.plan.pcs;
    let f = ctx.plan.lp.f_sc;
    let n = ctx.geo().s_reg_count() as int;
    let pc = x.th.pc;
    let u = butterfly_peer(p, t, pc);
    let rb = if pc < p.max_shfl1_pc {
        0int
    } else {
        1int
    };
    let m = Maximum {
        word: spec_current_f(y.th, f[2])->Ok_0,
        ideal: ideal_reg(y.th, y.iv, f[2])->Some_0,
    };
    assert(same_float(x, y, f[0]) && same_float(x, y, f[1]));
    if pc == p.max_shfl0_pc || pc == p.max_shfl1_pc {
        if rb == 0 {
        } else {
        }
        lemma_maximum_frame(ctx, z, y, max_domain(u, 1, rb, n), m);
    } else {
        if rb == 0 {
        } else {
        }
        lemma_maximum_frame(ctx, z, y, max_domain(2 * (u / 2), 2, rb, n), m);
    }
    assert forall|i: int| 0 <= i < n implies #[trigger] same_float(
        x,
        y,
        ctx.plan.lp.s_regs@[i],
    ) by {}
    assert forall|i: int| #![trigger ctx.plan.lp.s_regs@[i]] 0 <= i < n implies ideal_reg(
        y.th,
        y.iv,
        ctx.plan.lp.s_regs@[i],
    ) == Some(tc_masked_score_ideal(ctx, y, t, i)) by {
        assert(same_float(x, y, ctx.plan.lp.s_regs@[i]));
    }
    reveal(maximum_over);
}

} // verus!
