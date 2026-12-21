//! Advance the butterfly and the two maxima shared by the output columns.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_float_frame::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_max::*;
use super::cta_rescaling_max_exec::*;
use super::cta_rescaling_peers::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_record::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::shfl_aux::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn combine_bit(ctx: TcCtaCtx, pc: int) -> int {
    let p = ctx.plan.pcs;
    if pc < p.max_shfl1_pc {
        0
    } else if pc < p.rescale_pc {
        1
    } else {
        pc - p.rescale_pc
    }
}

pub open spec fn maximum_change(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int) -> bool {
    let r = max_step_regs(ctx, x.th.pc as int);
    let a = maximum_reg(x, r.1);
    let b = maximum_reg(x, r.2);
    let v = maximum_reg(y, r.0);
    let f = Storage::F32;
    &&& y.th.pc == x.th.pc + 1
    &&& y.gt == (TcThreadGhost { o_tile: y.gt.o_tile, ..x.gt })
    &&& y.row_scores == x.row_scores
    &&& float_only(x, y, r.0)
    &&& (forall|i: int|
        0 <= i < ctx.geo().o_reg_count() ==> #[trigger] y.gt.o_tile[i] == recorded_tile(
            ctx,
            x,
            y,
            i,
        ))
    &&& maximum_live(y, r.0)
    &&& v.covers(a) && v.covers(b)
    &&& max_f32(ctx.l.target_arch, a.word, b.word) == ScalarResult::Finite(set![v.word])
    &&& v.ideal == cut_max(a.ideal, b.ideal)
    &&& f.decode(v.word) == max(f.decode(a.word), f.decode(b.word))
}

proof fn lemma_butterfly_result(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        lane_max_ok(ctx, x, t),
        maximum_change(ctx, x, y, t),
        ctx.plan.pcs.max_shfl0_pc <= x.th.pc < ctx.plan.pcs.rescale_pc,
        !rescaling_pc_is_warp(ctx.plan.pcs, x.th.pc),
    ensures
        ({
            let rb = combine_bit(ctx, x.th.pc as int);
            let m = maximum_reg(y, ctx.plan.lp.f_sc[rb]);
            let d = x.th.pc as int - ctx.plan.pcs.max_shfl0_pc - 4 * rb;
            if d == 1 {
                tc_pair_max_ok(ctx, y, t, rb, m.word, m.ideal)
            } else {
                tc_tile_max_ok(ctx, y, t, rb, m.word, m.ideal)
            }
        }),
{
    hide(maximum_over);
    hide(max_f32);
    lemma_rescaling_plan(ctx);
    reveal(lane_max_ok);
    let pc = x.th.pc as int;
    let rb = combine_bit(ctx, pc);
    let d = pc - ctx.plan.pcs.max_shfl0_pc - 4 * rb;
    let r = max_step_regs(ctx, pc);
    let a = maximum_reg(x, r.1);
    let b = maximum_reg(x, r.2);
    let v = maximum_reg(y, r.0);
    let w = if d == 1 {
        1int
    } else {
        2int
    };
    if rb == 0 {
        if d == 1 {
        } else {
        }
    } else if d == 1 {
    } else {
    }
    let z = lemma_butterfly_max(ctx, x, ctx.l.target_arch, t, (rb, w), (a, b));
    assert(set![v.word] == set![z.word]);
    assert(set![z.word].contains(v.word));
    assert(v == z);
    let base = if d == 1 {
        2 * (t / 2)
    } else {
        4 * (t / 4)
    };
    lemma_maximum_frame(ctx, x, y, max_domain(base, 2 * w, rb, ctx.geo().s_reg_count() as int), z);
}

proof fn lemma_record_max(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gg: (TcCtaGhost, TcCtaGhost),
    t: int,
)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        tc_inv_threads(ctx, pre, gg.0),
        tc_rescaling_max_ok(ctx, pre, gg.0, t),
        maximum_change(ctx, rescaling_lane(pre, gg.0, t), rescaling_lane(post, gg.1, t), t),
        ctx.plan.pcs.rescale_pc <= pre.threads[t].pc <= ctx.plan.pcs.rescale_pc + 1,
    ensures
        ({
            let y = rescaling_lane(post, gg.1, t);
            let rb = pre.threads[t].pc as int - ctx.plan.pcs.rescale_pc;
            &&& joined_max(ctx, y, t, rb)
            &&& alpha_input(y, rb).valid()
            &&& (rb == 1 ==> alpha_live(ctx, y, 0))
        }),
{
    hide(maximum_over);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_threads);
    reveal(tc_regs_disjoint);
    let x = rescaling_lane(pre, gg.0, t);
    let y = rescaling_lane(post, gg.1, t);
    let rb = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let r = max_step_regs(ctx, x.th.pc as int);
    let m = maximum_reg(x, r.2);
    let a = x.gt.o_acc[2 * rb];
    assert(tc_th_persist_ok(ctx, pre, gg.0, t));
    touch((a, y.gt.o_tile[2 * rb], y.gt.o_tile[0], x.gt.o_acc[0]));
    reveal(lane_max_ok);
    reveal(tc_online_acc_inv);
    if rb == 0 {
    } else {
        assert(same_float(x, y, ctx.plan.regs.m0));
        assert(same_float(x, y, ctx.plan.lp.f_sc[0]));
    }
    lemma_maximum_frame(
        ctx,
        x,
        y,
        max_domain(4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int),
        m,
    );
    assert(joined_value(ctx, y, t, rb, m));
    reveal(joined_max);
}

#[verifier::rlimit(20)]
proof fn lemma_maximum_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gg: (TcCtaGhost, TcCtaGhost),
    t: int,
)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        tc_inv_threads(ctx, pre, gg.0),
        tc_rescaling_max_ok(ctx, pre, gg.0, t),
        maximum_change(ctx, rescaling_lane(pre, gg.0, t), rescaling_lane(post, gg.1, t), t),
        ctx.plan.pcs.max_shfl0_pc <= pre.threads[t].pc <= ctx.plan.pcs.rescale_pc + 1,
        !rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[t].pc),
    ensures
        tc_rescaling_max_ok(ctx, post, gg.1, t),
{
    hide(max_f32);
    hide(maximum_over);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    reveal(lane_max_ok);
    let x = rescaling_lane(pre, gg.0, t);
    let y = rescaling_lane(post, gg.1, t);
    let rb = combine_bit(ctx, x.th.pc as int);
    let lp = &ctx.plan.lp;
    let p = ctx.plan.pcs;
    touch((y.gt.o_tile[0], y.gt.o_tile[2]));
    if rb == 0 {
        assert(same_float(x, y, lp.f_sc[1]));
    } else {
        assert(same_float(x, y, lp.f_sc[0]));
    }
    if x.th.pc < p.rescale_pc {
        lemma_butterfly_result(ctx, x, y, t);
    } else {
        lemma_record_max(ctx, pre, post, gg, t);
        if rb == 1 {
            lemma_joined_frame(ctx, x, y, t, 0);
        }
    }
    assert forall|i: int|
        #![trigger lp.s_regs@[i]]
        0 <= i < ctx.geo().s_reg_count() implies ideal_reg(y.th, y.iv, lp.s_regs@[i]) == Some(
        tc_masked_score_ideal(ctx, y, t, i),
    ) by {
        assert(same_float(x, y, lp.s_regs@[i]));
    }
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] product_cell(
        ctx,
        y,
        t,
        i,
    ) by {
        touch((x.gt.o_tile[i], y.gt.o_tile[i], y.gt.o_tile[2 * tc_s_row_bit(i)]));
        assert(product_cell(ctx, x, t, i));
        if tc_s_row_bit(i) == 0 {
        } else {
        }
    }
    reveal(maximum_over);
}

pub proof fn lemma_maximum_advance(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        scalar_ready(ctx, pre, g, t),
        tc_inv_threads(ctx, pre, g),
        tc_rescaling_max_ok(ctx, pre, g, t),
        ctx.plan.pcs.max_shfl0_pc <= pre.threads[t].pc <= ctx.plan.pcs.rescale_pc + 1,
        !rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[t].pc),
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_rescaling_max_ok(ctx, post, record_rescaling(ctx, pre, post, g, t), t),
{
    hide(max_f32);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let (post, v) = lemma_max_combine_step(ctx, pre, g, t);
    lemma_record_rescaling(ctx, pre, post, g, t);
    let g2 = record_rescaling(ctx, pre, post, g, t);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g2, t);
    let r = max_step_regs(ctx, x.th.pc as int);
    assert(r.0.id < pre.threads[t].f.len()) by {
        if combine_bit(ctx, x.th.pc as int) == 0 {
        } else {
        }
    }
    assert forall|a: RegF32| a.id != r.0.id implies #[trigger] same_float(x, y, a) by {}
    assert(maximum_change(ctx, x, y, t));
    lemma_maximum_lane(ctx, pre, post, (g, g2), t);
    post
}

} // verus!
