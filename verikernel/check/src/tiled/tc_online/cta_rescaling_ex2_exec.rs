//! Single-lane progress from the first exponent through the final running addition.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_base::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mask::*;
use super::cta_rescaling_pair::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_sum_frame::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_rescaling_weight_step::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::types::*;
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

pub open spec fn exponent_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    &&& scalar_ready(ctx, st, g, t)
    &&& tc_inv_threads(ctx, st, g)
    &&& tc_rescaling_ex2_ok(ctx, st, g, t)
    &&& ctx.plan.pcs.ex2_pc <= st.threads[t].pc < ctx.plan.pcs.pack_pc
}

proof fn lemma_exponent_live(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        exponent_ready(ctx, st, g, t),
    ensures
        g.th[t].iter < ctx.num_iters(),
        st.threads[t].pc <= ctx.plan.pcs.sum_shfl0_pc ==> weight_band(
            ctx,
            rescaling_lane(st, g, t),
            t,
        ),
        butterfly_sums(ctx, rescaling_lane(st, g, t), t, 0),
        butterfly_sums(ctx, rescaling_lane(st, g, t), t, 1),
        ctx.plan.pcs.sum_shfl0_pc < st.threads[t].pc ==> running_rows(
            ctx,
            rescaling_lane(st, g, t),
            t,
        ),
        tc_th_persist_ok(ctx, st, g, t),
{
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_threads);
    reveal(lane_ex2_ok);
    assert(tc_th_loop_ok(ctx, st, g, t));
}

#[verifier::rlimit(20)]
proof fn lemma_mask_header_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        exponent_ready(ctx, pre, g, t),
        ctx.geo().backend == TcBackend::Wgmma,
        ctx.plan.pcs.ex2_pc + 96 <= pre.threads[t].pc <= ctx.plan.pcs.ex2_pc + 98
            || pre.threads[t].pc == ctx.plan.pcs.ex2_pc + 193,
    ensures
        scalar_next(ctx, pre, post, t),
        weight_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(post, g, t), t),
        pre.threads[t].pc < post.threads[t].pc <= ctx.plan.pcs.ex2_pc + 194,
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].f == pre.threads[t].f,
        post.threads[t].pc == ctx.plan.pcs.ex2_pc + 98 ==> spec_current_r(
            post.threads[t],
            ctx.plan.lp.lsc@[0],
        ) == Ok(g.th[t].iter * 64 + 2 * (t % 4)),
        post.threads[t].pc == ctx.plan.pcs.ex2_pc + 99 ==> spec_current_r(
            post.threads[t],
            ctx.plan.lp.lsc@[1],
        ) == Ok(ctx.t_row1(t)),
{
    hide(weight_band);
    hide(weight_element);
    hide(mass_reg);
    hide(running_rows);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_ex2_plan(ctx);
    lemma_exponent_live(ctx, pre, g, t);
    let p = ctx.plan.pcs.ex2_pc as int + 96;
    let th = pre.threads[t];
    let lp = &ctx.plan.lp;
    let it = g.th[t].iter;
    let env = tc_step_env(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    if th.pc == p {
        reveal(lane_ex2_ok);
        lemma_mask_branch(ctx, pre, t, 0, it * 64 >= ctx.q_cta_row0() + 64 * ctx.t_wg(t))
    } else if th.pc == p + 97 {
        lemma_exec_label(env, pre, t)
    } else if th.pc == p + 1 {
        lemma_mask_base(ctx, pre, g, t, 0)
    } else {
        lemma_mask_base(ctx, pre, g, t, 1)
    }
}

#[verifier::rlimit(20)]
proof fn lemma_weight_element_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        exponent_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        ({
            let pc = pre.threads[t].pc;
            let sel = weight_select(ctx, i);
            ||| weight_start(ctx, i) <= pc < weight_start(ctx, i) + 3
            ||| (i != 0 && i != 2 && pc == sel - 2)
            ||| sel - 1 <= pc <= sel
            ||| pc == weight_sum(ctx, i)
        }),
    ensures
        scalar_next(ctx, pre, out.0, t),
        weight_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(out.0, out.1, t), t),
        out.0.threads[t].pc == pre.threads[t].pc + 1,
        ({
            let pc = pre.threads[t].pc;
            let w = spec_current_f(out.0.threads[t], ctx.plan.lp.s_regs@[i])->Ok_0;
            &&& out.1 == (if pc == weight_start(ctx, i) + 2 {
                stored_weight(ctx, g, t, i, w)
            } else {
                g
            })
            &&& (pc != weight_sum(ctx, i) ==> weight_element(
                ctx,
                rescaling_lane(out.0, out.1, t),
                t,
                i,
            ))
        }),
{
    hide(weight_element);
    hide(mass_reg);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_weight_slot(ctx, pre.threads[t].pc as int, i);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_shapes);
    lemma_exponent_live(ctx, pre, g, t);
    let pc = pre.threads[t].pc;
    let a = weight_start(ctx, i);
    let q = weight_select(ctx, i);
    assert(weight_slot(ctx, pc as int) == i);
    let lp = &ctx.plan.lp;
    touch((lp.lsc@[0], lp.lsc@[1], lp.lsc@[2]));
    if a <= pc < a + 3 {
        let out = lemma_rescaling_weight_step(ctx, pre, g, t, i, pc - a);
        let y = rescaling_lane(out.0, out.1, t);
        assert forall|j: int|
            0 <= j < ctx.geo().s_reg_count() && pc != weight_start(ctx, j)
                + 2 implies #[trigger] y.gt.p_f32[j] == g.th[t].p_f32[j] && y.gt.p_bf16[j]
            == g.th[t].p_bf16[j] by {}
        out
    } else if pc == q - 1 {
        (lemma_weight_compare_step(ctx, pre, g, t, i), g)
    } else if pc == q {
        (lemma_weight_select_step(ctx, pre, g, t, i), g)
    } else if pc == q - 2 {
        (lemma_weight_column_step(ctx, pre, g, t, i), g)
    } else {
        let (post, w) = lemma_sum_local_step(ctx, pre, g, t, i);
        (post, g)
    }
}

pub proof fn lemma_weight_dispatch(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        exponent_ready(ctx, pre, g, t),
        pre.threads[t].pc < ctx.plan.pcs.sum_shfl0_pc,
    ensures
        scalar_next(ctx, pre, out.0, t),
        weight_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(out.0, out.1, t), t),
        pre.threads[t].pc < out.0.threads[t].pc <= ctx.plan.pcs.sum_shfl0_pc,
        out.1 == g || (exists|i: int|
            0 <= i < ctx.geo().s_reg_count() && pre.threads[t].pc == weight_start(ctx, i) + 2
                && out.1 == #[trigger] stored_weight(
                ctx,
                g,
                t,
                i,
                spec_current_f(out.0.threads[t], ctx.plan.lp.s_regs@[i])->Ok_0,
            )),
{
    hide(stored_weight);
    hide(weight_element);
    hide(mass_reg);
    lemma_rescaling_plan(ctx);
    let pc = pre.threads[t].pc as int;
    let d = pc - ctx.plan.pcs.ex2_pc;
    if d == sum_zero(ctx, 0) - ctx.plan.pcs.ex2_pc || d == sum_zero(ctx, 1) - ctx.plan.pcs.ex2_pc {
        let rb = pc - sum_zero(ctx, 0);
        let post = lemma_sum_zero_step(ctx, pre, g, t, rb);
        if rb == 0 {
        } else {
        }
        (post, g)
    } else if ctx.geo().backend == TcBackend::Wgmma && (96 <= d <= 98 || d == 193) {
        (lemma_mask_header_step(ctx, pre, g, t), g)
    } else {
        let i = if ctx.geo().backend == TcBackend::MmaSync {
            ex2_index(d - 2)
        } else if d < 96 {
            d / 3
        } else if d < 193 {
            mask_index(d - 99)
        } else {
            d - 196
        };
        if ctx.geo().backend == TcBackend::MmaSync {
            if d < 8 {
            } else if d < 15 {
            } else if d < 21 {
            } else {
            }
        } else if d < 96 {
        } else if d < 193 {
        } else {
        }
        assert(0 <= i < ctx.geo().s_reg_count());
        let out = lemma_weight_element_step(ctx, pre, g, t, i);
        if out.1 != g {
            assert(out.1 == stored_weight(
                ctx,
                g,
                t,
                i,
                spec_current_f(out.0.threads[t], ctx.plan.lp.s_regs@[i])->Ok_0,
            ));
        }
        out
    }
}

pub proof fn lemma_sum_dispatch(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        exponent_ready(ctx, pre, g, t),
        ctx.plan.pcs.sum_shfl0_pc <= pre.threads[t].pc,
        !rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[t].pc),
    ensures
        scalar_next(ctx, pre, out.0, t),
        out.0.threads[t].pc < ctx.plan.pcs.pack_pc ==> tc_rescaling_ex2_ok(ctx, out.0, out.1, t),
        out.0.threads[t].pc == pre.threads[t].pc + 1,
        ({
            let rb = if pre.threads[t].pc < ctx.plan.pcs.sum_shfl1_pc {
                0int
            } else {
                1int
            };
            let y = rescaling_lane(out.0, out.1, t);
            if pre.threads[t].pc == mass_start(ctx, rb) + 4 {
                &&& out.1 == set_row_mass(ctx, g, t, rb, y.gt.o_tile[2 * rb].mass_next)
                &&& running_rows(ctx, y, t)
            } else {
                &&& out.1 == g
                &&& butterfly_sums(ctx, y, t, rb)
            }
        }),
{
    hide(butterfly_sums);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_exponent_live(ctx, pre, g, t);
    let pc = pre.threads[t].pc;
    let x = rescaling_lane(pre, g, t);
    let rb = if pc < ctx.plan.pcs.sum_shfl1_pc {
        0int
    } else {
        1int
    };
    if rb == 0 {
    } else {
    }
    assert(butterfly_sums(ctx, x, t, rb));
    let out = if pc == mass_start(ctx, rb) + 4 {
        let r = lemma_running_step(ctx, pre, g, t, rb);
        let y = rescaling_lane(r.0, r.1, t);
        let v = y.gt.o_tile[2 * rb];
        let z = output_row(ctx, y, t, 2 * rb).samples().fold(0, v.hi, v.m_new_ideal).mass;
        assert(f32_write(pre, r.0, t, sum_dst(ctx, pc, rb), v.mass_next, z));
        assert(sum_effect(ctx, pre, g, t, r, rb));
        r
    } else {
        assert(running_cell(ctx, x, t, 2 * rb));
        let n = ctx.geo().bc as nat;
        let it = g.th[t].iter;
        assert((it + 1) * n == it * n + n) by (nonlinear_arith);
        let (post, w) = lemma_sum_pair_step(ctx, pre, g, t, rb);
        let z = choose|z: Cut| #[trigger] f32_write(pre, post, t, ctx.plan.lp.f_sc[rb], w, z);
        assert(sum_effect(ctx, pre, g, t, (post, g), rb));
        (post, g)
    };
    if pc + 1 < ctx.plan.pcs.pack_pc {
        lemma_sum_lane(ctx, pre, g, t, out, rb);
    }
    out
}

} // verus!
