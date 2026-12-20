//! Coordinate, comparison, and selection effects in the causal score masks.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mask::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_score_cursor::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(20)]
proof fn lemma_score_select(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int) -> (post:
    CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == score_select(ctx, i),
    ensures
        post.threads[t].p == pre.threads[t].p && post.threads[t].r == pre.threads[t].r,
        forall|r: RegF32|
            r.id != ctx.plan.lp.s_regs@[i].id ==> #[trigger] same_float(
                rescaling_lane(pre, g, t),
                rescaling_lane(post, g, t),
                r,
            ),
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        pre.threads[t].pc == score_select(ctx, i) ==> {
            let y = rescaling_lane(post, g, t);
            let f = ctx.plan.lp.s_regs@[i];
            &&& spec_current_f(y.th, f) == Ok(tc_masked_score_word(ctx, y, t, i))
            &&& ideal_reg(y.th, y.iv, f) == Some(tc_masked_score_ideal(ctx, y, t, i))
        },
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_score_mask_lines(ctx, i);

    reveal(tc_regs_disjoint);
    reveal(tc_inv_shapes);
    lemma_score_mask_inputs(ctx, pre, g, t, i);
    let x = rescaling_lane(pre, g, t);
    let pc = pre.threads[t].pc;
    let env = tc_step_env(ctx);
    let j = weight_position(ctx, g, t, i);
    let row = tc_o_row(ctx, t, i);
    let r = compare_regs(ctx, i);
    let q = score_select(ctx, i);
    let lp = &ctx.plan.lp;
    let sr = lp.s_regs@[i];
    assert(spec_current_p(x.th, r.0) == Ok(j > row));

    let post = lemma_mask_select(env, pre, t, (sr, r.0), TC_NEG_16, j > row);
    if j > row {
    } else {
    }
    post
}

#[verifier::rlimit(50)]
proof fn lemma_score_column(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int) -> (post:
    CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == score_select(ctx, i) - 2,
        pre.threads[t].pc == score_select(ctx, i) - 2 ==> i != 0 && i != 2,
    ensures
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], compare_regs(ctx, i).1.id, weight_position(ctx, g, t, i)),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_s1_live(ctx, pre, g, t);
    lemma_score_mask_lines(ctx, i);
    lemma_score_bounds(ctx, t, i, g.th[t].iter);
    lemma_rescaling_registers(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_shapes);
    lemma_score_mask_inputs(ctx, pre, g, t, i);
    let x = rescaling_lane(pre, g, t);
    let pc = pre.threads[t].pc;
    let env = tc_step_env(ctx);
    let j = weight_position(ctx, g, t, i);
    let row = tc_o_row(ctx, t, i);
    let r = compare_regs(ctx, i);
    let q = score_select(ctx, i);
    let lp = &ctx.plan.lp;
    let sr = lp.s_regs@[i];
    let c = (8 * (i / 4) + i % 2) as u32;
    assert(0 <= 8 * (i / 4) + i % 2 < 64 && (c == 0) == (i == 0 || i == 2));
    touch((lp.s_regs@[i], x.th, lp.lsc@[0], lp.lsc@[1], lp.lsc@[2]));
    assert(x.th.pc == pc);
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
    assert(spec_current_r(x.th, lp.lsc@[0]) == Ok(j - c));
    assert(0 <= j < 4294967296);
    assert(spec_eval_add_u32(x.th, lp.lsc@[0], U32Operand::Imm { val: c }) == Ok(j));
    lemma_exec_u32_alu(env, pre, t, r.1, j)
}

#[verifier::rlimit(20)]
proof fn lemma_score_compare(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int) -> (post:
    CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == score_select(ctx, i) - 1,
        pre.threads[t].pc == score_select(ctx, i) - 2 ==> i != 0 && i != 2,
    ensures
        post.threads[t] == spec_with_pc(
            spec_set_p(
                pre.threads[t],
                ctx.plan.lp.loop_p.id,
                weight_position(ctx, g, t, i) > tc_o_row(ctx, t, i),
            ),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_score_mask_lines(ctx, i);
    lemma_rescaling_registers(ctx);
    reveal(tc_inv_shapes);
    lemma_score_mask_inputs(ctx, pre, g, t, i);
    let x = rescaling_lane(pre, g, t);
    let pc = pre.threads[t].pc;
    let env = tc_step_env(ctx);
    let j = weight_position(ctx, g, t, i);
    let row = tc_o_row(ctx, t, i);
    let r = compare_regs(ctx, i);
    let q = score_select(ctx, i);
    let lp = &ctx.plan.lp;
    let sr = lp.s_regs@[i];
    assert(spec_current_r(x.th, r.1) == Ok(j));
    assert(spec_current_r(x.th, r.2) == Ok(row));
    lemma_mask_compare(env, pre, t, r, j, row)
}

#[verifier::rlimit(20)]
pub proof fn lemma_score_mask_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (post: CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        score_select(ctx, i) - 2 <= pre.threads[t].pc <= score_select(ctx, i),
        pre.threads[t].pc == score_select(ctx, i) - 2 ==> i != 0 && i != 2,
    ensures
        score_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(post, g, t), t),
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        pre.threads[t].pc == score_select(ctx, i) ==> {
            let y = rescaling_lane(post, g, t);
            let f = ctx.plan.lp.s_regs@[i];
            &&& spec_current_f(y.th, f) == Ok(tc_masked_score_word(ctx, y, t, i))
            &&& ideal_reg(y.th, y.iv, f) == Some(tc_masked_score_ideal(ctx, y, t, i))
        },
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_score_slot(ctx, pre.threads[t].pc as int, i);
    lemma_rescaling_registers(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc;
    let q = score_select(ctx, i);
    let lp = &ctx.plan.lp;
    let x = rescaling_lane(pre, g, t);
    assert(score_header(ctx, x, t) && score_element(ctx, x, t, i)) by {
        reveal(lane_s1_ok);
        touch(lp.s_regs@[i]);
    }
    touch((lp.lsc@[0], lp.lsc@[1], lp.lsc@[2]));
    assert(score_slot(ctx, pc as int) == i);
    let post = if pc == q - 2 {
        lemma_score_column(ctx, pre, g, t, i)
    } else if pc == q - 1 {
        lemma_score_compare(ctx, pre, g, t, i)
    } else {
        lemma_score_select(ctx, pre, g, t, i)
    };
    let y = rescaling_lane(post, g, t);
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
    assert(score_header(ctx, y, t));
    if pc == q - 2 {
        let r = compare_regs(ctx, i).1;
        assert(r.id < x.th.r.len());
        assert(spec_current_r(y.th, r) == Ok(weight_position(ctx, g, t, i)));
    } else if pc == q - 1 {
        assert(lp.loop_p.id < x.th.p.len());
        assert(spec_current_p(y.th, lp.loop_p) == Ok(
            weight_position(ctx, g, t, i) > tc_o_row(ctx, t, i),
        ));
    }
    assert(score_element(ctx, y, t, i));
    assert forall|r: RegF32| r.id != lp.s_regs@[i].id implies #[trigger] same_float(x, y, r) by {}
    assert(score_changes(ctx, x, y, t));
    post
}

} // verus!
