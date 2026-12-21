//! The second Hopper mask and the inline MmaSync predicate/selection sequence.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mask::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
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

pub open spec fn scalar_next(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    &&& tc_step_env(ctx).step_single(pre, post, t)
    &&& (forall|s: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, s, t) ==> s == post)
    &&& cta_nonbranch_frame(pre, post, t)
}

pub open spec fn weight_position(ctx: TcCtaCtx, g: TcCtaGhost, t: int, i: int) -> int {
    (g.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i)
}

pub open spec fn compare_regs(ctx: TcCtaCtx, i: int) -> (Pred, Reg32, Reg32) {
    let lp = &ctx.plan.lp;
    let regs = &ctx.plan.regs;
    let h = ctx.geo().backend == TcBackend::Wgmma;
    let c = if i == 0 || i == 2 {
        0int
    } else if h {
        2int
    } else {
        1int
    };
    let r = if tc_s_row_bit(i) == 0 {
        regs.row0_glob
    } else if h {
        lp.lsc@[1]
    } else {
        regs.row1_glob->Some_0
    };
    (lp.loop_p, lp.lsc@[c], r)
}

proof fn lemma_weight_mask_lines(ctx: TcCtaCtx, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        ({
            let q = weight_select(ctx, i);
            let (p, c, r) = compare_regs(ctx, i);
            let lp = &ctx.plan.lp;
            let f = lp.s_regs@[i];
            let ep = ctx.plan.pcs.ex2_pc as int;
            &&& (ctx.geo().backend == TcBackend::Wgmma ==> ep + 100 <= q <= ep + 192)
            &&& weight_start(ctx, i) + 3 < q < ctx.plan.pcs.sum_shfl0_pc
            &&& (i != 0 && i != 2 ==> ctx.lines()[q - 2] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: c,
                    lhs_r: lp.lsc@[0],
                    rhs_u32: U32Operand::Imm { val: (8 * (i / 4) + i % 2) as u32 },
                },
            }))
            &&& ctx.lines()[q - 1] == (FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: p,
                    op: CmpOp::Gt,
                    lhs_r: c,
                    rhs_u32: U32Operand::Reg { reg: r },
                },
            })
            &&& ctx.lines()[q] == (FlatPtxLine::Inst {
                inst: KernelInst::SelpF32 {
                    dst_f: f,
                    a_f32: F32Operand::Bits { bits: 0 },
                    b_f: f,
                    pred: p,
                },
            })
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_ex2_plan(ctx);
    let c = (8 * (i / 4) + i % 2) as u32;
    assert(0 <= 8 * (i / 4) + i % 2 < 64);
    assert((c == 0) == (i == 0 || i == 2));
    if ctx.geo().backend == TcBackend::Wgmma {
        touch(wgmma_mask_elem_off(i));
    } else {
        touch(mma_ex2_off(i));
    }
}

#[verifier::rlimit(20)]
proof fn lemma_mask_registers(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        lane_ex2_ok(ctx, x, t),
        weight_select(ctx, i) - 2 <= x.th.pc < weight_select(ctx, i),
        x.th.pc == weight_select(ctx, i) - 2 ==> i != 0 && i != 2,
    ensures
        weight_element(ctx, x, t, i),
        ({
            let lp = &ctx.plan.lp;
            let r = compare_regs(ctx, i);
            let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            &&& spec_current_r(x.th, lp.lsc@[0]) == Ok(j - (8 * (i / 4) + i % 2))
            &&& (x.th.pc == weight_select(ctx, i) - 1 ==> spec_current_r(x.th, r.1) == Ok(j))
            &&& (ctx.geo().backend == TcBackend::Wgmma && tc_s_row_bit(i) == 1 ==> spec_current_r(
                x.th,
                r.2,
            ) == Ok(tc_o_row(ctx, t, i)))
        }),
{
    hide(ExpInput::accepts);
    hide(ExpInput::valid);
    hide(lane_sums);
    hide(butterfly_sums);
    hide(TcCtaCtx::q_cta_row0);
    lemma_weight_mask_lines(ctx, i);
    lemma_rescaling_plan(ctx);
    reveal(lane_ex2_ok);
    assert(weight_band(ctx, x, t));
    assert(weight_element(ctx, x, t, i));
    assert(ctx.t_lane(t) % 4 == t % 4);
    if ctx.geo().backend == TcBackend::Wgmma {
        assert(x.th.pc >= ctx.plan.pcs.ex2_pc + 99);
    }
    let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    assert(spec_current_r(x.th, ctx.plan.lp.lsc@[0]) == Ok(j - (8 * (i / 4) + i % 2)));
    if i == 0 || i == 2 {
        assert(8 * (i / 4) + i % 2 == 0);
    }
}

proof fn lemma_mask_register_update(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    i: int,
)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        weight_element(ctx, x, t, i),
        weight_select(ctx, i) - 2 <= x.th.pc < weight_select(ctx, i),
        x.th.pc == weight_select(ctx, i) - 2 ==> i != 0 && i != 2,
        y.th.pc == x.th.pc + 1,
        y.th.f == x.th.f,
        y.iv == x.iv,
        y.gt == x.gt,
        y.row_scores == x.row_scores,
        ({
            let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            let r = compare_regs(ctx, i);
            if y.th.pc == weight_select(ctx, i) {
                spec_current_p(y.th, r.0) == Ok(j > tc_o_row(ctx, t, i))
            } else {
                spec_current_r(y.th, r.1) == Ok(j)
            }
        }),
    ensures
        weight_element(ctx, y, t, i),
{
    hide(ExpInput::accepts);

    lemma_weight_mask_lines(ctx, i);
    assert(weight_exp_input(ctx, x, t, i) == weight_exp_input(ctx, y, t, i));
    assert(weight_start(ctx, i) + 3 <= x.th.pc) by {
        lemma_rescaling_plan(ctx);
        if ctx.geo().backend == TcBackend::Wgmma {
        } else {
        }
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_weight_compare_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (post: CtaState)
    requires
        scalar_ready(ctx, pre, g, t),
        tc_inv_threads(ctx, pre, g),
        tc_rescaling_ex2_ok(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == weight_select(ctx, i) - 1,
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_p(
                pre.threads[t],
                ctx.plan.lp.loop_p.id,
                weight_position(ctx, g, t, i) > tc_o_row(ctx, t, i),
            ),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        weight_element(ctx, rescaling_lane(post, g, t), t, i),
{
    hide(weight_element);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_registers(ctx);
    lemma_weight_mask_lines(ctx, i);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);

    let x = rescaling_lane(pre, g, t);
    let r = compare_regs(ctx, i);
    let j = weight_position(ctx, g, t, i);
    let row = tc_o_row(ctx, t, i);
    assert(tc_th_persist_ok(ctx, pre, g, t));
    lemma_mask_registers(ctx, x, t, i);
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
    if i == 0 || i == 2 {
    } else {
    }
    assert(spec_current_r(x.th, r.1) == Ok(j));
    assert(spec_current_r(x.th, r.2) == Ok(row));
    let post = lemma_mask_compare(tc_step_env(ctx), pre, t, r, j, row);
    lemma_mask_register_update(ctx, x, rescaling_lane(post, g, t), t, i);
    post
}

#[verifier::rlimit(20)]
pub proof fn lemma_weight_select_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (post: CtaState)
    requires
        scalar_ready(ctx, pre, g, t),
        tc_rescaling_ex2_ok(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == weight_select(ctx, i),
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t] == spec_with_pc(
            spec_set_f(pre.threads[t], ctx.plan.lp.s_regs@[i].id, g.th[t].p_f32[i]),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == (if weight_position(ctx, g, t, i) > tc_o_row(ctx, t, i) {
            pre.ideal_regs[t].remove(ctx.plan.lp.s_regs@[i].id)
        } else {
            pre.ideal_regs[t]
        }),
        post.packed_regs[t] == pre.packed_regs[t],
        weight_element(ctx, rescaling_lane(post, g, t), t, i),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_weight_mask_lines(ctx, i);
    reveal(tc_inv_shapes);
    reveal(lane_ex2_ok);
    let x = rescaling_lane(pre, g, t);
    let masked = weight_position(ctx, g, t, i) > tc_o_row(ctx, t, i);
    let f = ctx.plan.lp.s_regs@[i];
    assert(weight_band(ctx, x, t));
    assert(weight_element(ctx, x, t, i));
    assert(spec_current_f(x.th, f) is Ok);
    let post = lemma_mask_select(tc_step_env(ctx), pre, t, (f, ctx.plan.lp.loop_p), 0, masked);
    let y = rescaling_lane(post, g, t);
    let e = weight_exp_input(ctx, x, t, i);
    if !masked {
        assert(e.ideal(3) == tc_weight_ideal(
            ctx,
            tc_o_row(ctx, t, i),
            weight_position(ctx, g, t, i),
            e.ib,
        ));
    }
    assert(ideal_reg(y.th, y.iv, f) == Some(
        tc_weight_ideal(ctx, tc_o_row(ctx, t, i), weight_position(ctx, g, t, i), e.ib),
    ));
    post
}

#[verifier::rlimit(20)]
pub proof fn lemma_weight_column_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (post: CtaState)
    requires
        scalar_ready(ctx, pre, g, t),
        tc_rescaling_ex2_ok(ctx, pre, g, t),
        g.th[t].iter < ctx.num_iters(),
        0 <= i < ctx.geo().s_reg_count(),
        i != 0,
        i != 2,
        pre.threads[t].pc == weight_select(ctx, i) - 2,
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], compare_regs(ctx, i).1.id, weight_position(ctx, g, t, i)),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        weight_element(ctx, rescaling_lane(post, g, t), t, i),
{
    hide(weight_element);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_weight_mask_lines(ctx, i);
    lemma_score_bounds(ctx, t, i, g.th[t].iter);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);

    let x = rescaling_lane(pre, g, t);
    let lp = &ctx.plan.lp;
    let j = weight_position(ctx, g, t, i);
    let r = compare_regs(ctx, i).1;
    lemma_mask_registers(ctx, x, t, i);
    let c = (8 * (i / 4) + i % 2) as u32;
    assert(0 <= 8 * (i / 4) + i % 2 < 64);
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
    assert(0 <= j < 4294967296);
    assert(spec_current_r(x.th, lp.lsc@[0]) == Ok(j - c));
    assert(spec_eval_add_u32(x.th, lp.lsc@[0], U32Operand::Imm { val: c }) == Ok(j));
    assert(r.id < x.th.r.len());
    let post = lemma_exec_u32_alu(tc_step_env(ctx), pre, t, r, j);
    lemma_mask_register_update(ctx, x, rescaling_lane(post, g, t), t, i);
    post
}

} // verus!
