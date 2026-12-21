//! Initial scale, diagonal branch, and masked score selection.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_base::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mask::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_s1_frame::*;
use super::cta_rescaling_s1_plan::*;
use super::cta_rescaling_score_cursor::*;
use super::cta_rescaling_score_mask::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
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

pub open spec fn local_max_start(ctx: TcCtaCtx) -> int {
    ctx.plan.pcs.max_shfl0_pc as int - ctx.geo().s_reg_count()
}

pub open spec fn s1_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> bool {
    &&& scalar_ready(ctx, pre, g, t) && tc_inv_threads(ctx, pre, g)
    &&& ctx.plan.pcs.scale_pc <= pre.threads[t].pc < ctx.plan.pcs.max_shfl0_pc
    &&& tc_rescaling_s1_ok(ctx, pre, g, t)
}

pub open spec fn score_select(ctx: TcCtaCtx, i: int) -> int {
    let base = if ctx.geo().backend == TcBackend::Wgmma {
        ctx.plan.pcs.scale_pc as int + 37 + wgmma_mask_elem_off(i)
    } else {
        scale_instruction(ctx, i) + 2
    };
    base + if i == 0 || i == 2 {
        0int
    } else {
        1int
    }
}

pub proof fn lemma_s1_live(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        s1_ready(ctx, pre, g, t),
    ensures
        g.th[t].iter < ctx.num_iters(),
        tc_th_persist_ok(ctx, pre, g, t),
{
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_threads);
    assert(tc_th_loop_ok(ctx, pre, g, t));
}

#[verifier::rlimit(50)]
proof fn lemma_score_header(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        ({
            let d = pre.threads[t].pc as int - ctx.plan.pcs.scale_pc;
            if ctx.geo().backend == TcBackend::Wgmma {
                32 <= d <= 35 || d == 130
            } else {
                d == 0
            }
        }),
    ensures
        scalar_next(ctx, pre, post, t),
        score_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(post, g, t), t),
        pre.threads[t].pc < post.threads[t].pc <= local_max_start(ctx),
        post.threads[t].f == pre.threads[t].f && post.ideal_regs[t] == pre.ideal_regs[t],
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_s1_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_s1_live(ctx, pre, g, t);
    reveal(tc_inv_shapes);
    let d = pre.threads[t].pc as int - ctx.plan.pcs.scale_pc;
    let lp = &ctx.plan.lp;
    let env = tc_step_env(ctx);
    assert(score_header(ctx, rescaling_lane(pre, g, t), t)) by {
        reveal(lane_s1_ok);
    }
    touch((lp.lsc@[0], lp.lsc@[1]));
    let it = g.th[t].iter;
    let diag = it * 64 >= ctx.q_cta_row0() + 64 * ctx.t_wg(t);
    if d == 0 || d == 34 {
        lemma_mask_base(ctx, pre, g, t, 0)
    } else if d == 32 {
        lemma_exec_setp_u32(env, pre, t, lp.is_diag_p->Some_0, diag)
    } else if d == 33 {
        reveal(lane_s1_ok);
        lemma_mask_branch(ctx, pre, t, TC_NEG_16, diag)
    } else if d == 35 {
        lemma_mask_base(ctx, pre, g, t, 1)
    } else {
        lemma_exec_label(env, pre, t)
    }
}

pub proof fn lemma_score_mask_lines(ctx: TcCtaCtx, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        ({
            let q = score_select(ctx, i);
            let (p, c, r) = compare_regs(ctx, i);
            let lp = &ctx.plan.lp;
            let f = lp.s_regs@[i];
            let ep = ctx.plan.pcs.scale_pc as int;
            &&& (ctx.geo().backend == TcBackend::Wgmma ==> ep + 37 <= q <= ep + 129)
            &&& scale_instruction(ctx, i) + 1 < q < local_max_start(ctx)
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
                    a_f32: F32Operand::Bits { bits: TC_NEG_16 },
                    b_f: f,
                    pred: p,
                },
            })
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_s1_plan(ctx);
    let c = (8 * (i / 4) + i % 2) as u32;
    assert(0 <= 8 * (i / 4) + i % 2 < 64);
    assert((c == 0) == (i == 0 || i == 2));
    if ctx.geo().backend == TcBackend::Wgmma {
        touch(wgmma_mask_elem_off(i));
    } else {
        touch(mma_mask1_off(i));
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_score_mask_inputs(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int)
    requires
        s1_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        score_select(ctx, i) - 2 <= pre.threads[t].pc <= score_select(ctx, i),
        pre.threads[t].pc == score_select(ctx, i) - 2 ==> i != 0 && i != 2,
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let lp = &ctx.plan.lp;
            let r = compare_regs(ctx, i);
            let j = weight_position(ctx, g, t, i);
            let row = tc_o_row(ctx, t, i);
            let q = score_select(ctx, i);
            let sr = lp.s_regs@[i];
            &&& spec_current_r(x.th, lp.lsc@[0]) == Ok(j - (8 * (i / 4) + i % 2))
            &&& (x.th.pc == q - 1 ==> spec_current_r(x.th, r.1) == Ok(j) && spec_current_r(
                x.th,
                r.2,
            ) == Ok(row))
            &&& (x.th.pc == q ==> spec_current_p(x.th, r.0) == Ok(j > row) && spec_current_f(
                x.th,
                sr,
            ) == Ok(g.row_scores[row - ctx.q_cta_row0()][j]) && ideal_reg(x.th, x.iv, sr) == Some(
                scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row, j)),
            ))
        }),
{
    hide(TcCtaCtx::row_dot);
    hide(scaled_score_ideal);
    hide(TcCtaCtx::q_cta_row0);
    lemma_rescaling_plan(ctx);
    lemma_s1_live(ctx, pre, g, t);
    lemma_score_mask_lines(ctx, i);
    let x = rescaling_lane(pre, g, t);
    let lp = &ctx.plan.lp;
    reveal(lane_s1_ok);
    assert(score_element(ctx, x, t, i));
    assert(ctx.t_lane(t) % 4 == t % 4);
    assert(0 <= 8 * (i / 4) + i % 2 < 64);
    assert((8 * (i / 4) + i % 2 == 0) == (i == 0 || i == 2));
    if ctx.geo().backend == TcBackend::Wgmma {
        assert(x.th.pc >= ctx.plan.pcs.scale_pc + 36);
    }
    assert(spec_current_r(x.th, lp.lsc@[0]) == Ok(
        weight_position(ctx, g, t, i) - (8 * (i / 4) + i % 2),
    ));
    if i == 0 || i == 2 {
        assert(compare_regs(ctx, i).1 == lp.lsc@[0]);
    }
}

pub proof fn lemma_score_dispatch(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        s1_ready(ctx, pre, g, t),
        pre.threads[t].pc < local_max_start(ctx),
    ensures
        scalar_next(ctx, pre, out.0, t),
        score_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(out.0, out.1, t), t),
        out.1.th[t].o_tile == g.th[t].o_tile,
        pre.threads[t].pc < out.0.threads[t].pc <= local_max_start(ctx),
        out.1 == g || (exists|i: int| #[trigger] score_update(ctx, g, out.1, t, i)),
        scalar_ghost_frame(ctx, g, out.1, t),
        out.1.th[t].iter == g.th[t].iter && out.1.th[t].o_acc == g.th[t].o_acc,
        out.1.slots == g.slots && out.1.q_phase == g.q_phase && out.1.epi == g.epi && out.1.vt
            == g.vt,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] out.1.th[u] == g.th[u],
{
    hide(score_update);
    hide(score_changes);
    reveal(tc_inv_shapes);
    lemma_rescaling_plan(ctx);
    let pc = pre.threads[t].pc as int;
    let d = pc - ctx.plan.pcs.scale_pc;
    let h = ctx.geo().backend == TcBackend::Wgmma;
    if (h && (32 <= d <= 35 || d == 130)) || (!h && d == 0) {
        (lemma_score_header(ctx, pre, g, t), g)
    } else {
        let i = if h {
            if d < 32 {
                d
            } else {
                mask_index(d - 36)
            }
        } else {
            scale_index(d - 1)
        };
        if h {
            if d < 32 {
            } else {
            }
        } else {
            if i < 3 {
            } else {
            }
        }
        assert(0 <= i < ctx.geo().s_reg_count());
        if pc == scale_instruction(ctx, i) {
            let out = lemma_rescaling_scale_step(ctx, pre, g, t, i);
            assert(score_update(ctx, g, out.1, t, i));
            lemma_score_scaled(ctx, pre, g, t, i, out);
            out
        } else {
            (lemma_score_mask_step(ctx, pre, g, t, i), g)
        }
    }
}

} // verus!
