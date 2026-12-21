//! Scaling one completed Stage-1 dot updates the owning score coordinate.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_s1_plan::*;
use super::cta_rescaling_scores::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_dot::*;
use super::cta_wgmma_seq::*;
use super::error_s1::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn scale_instruction(ctx: TcCtaCtx, i: int) -> int {
    let sc = ctx.plan.pcs.scale_pc as int;
    if ctx.geo().backend == TcBackend::Wgmma {
        sc + i
    } else {
        sc + 1 + mma_mask1_off(i)
    }
}

pub proof fn lemma_score_bounds(ctx: TcCtaCtx, t: int, i: int, it: nat)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().s_reg_count(),
        it < ctx.num_iters(),
    ensures
        ({
            let bc = ctx.geo().bc as nat;
            let j = (it * bc) as int + tc_s_col(ctx, t, i);
            &&& ctx.q_cta_row0() <= tc_o_row(ctx, t, i) < ctx.kv_limit()
            &&& it * bc <= j < (it + 1) * bc <= ctx.kv_limit() <= ctx.geo().seq_len
            &&& ctx.geo().seq_len <= 4096
            &&& 0 <= ctx.q_cta_row0()
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    let bc = ctx.geo().bc as int;
    lemma_fundamental_div_mod(ctx.kv_limit(), bc);
    assert(ctx.kv_limit() == (ctx.num_iters() as int) * bc) by (nonlinear_arith)
        requires
            bc * (ctx.num_iters() as int) == ctx.kv_limit(),
    ;
    assert(0 <= tc_s_col(ctx, t, i) < bc);
    assert(ctx.q_cta_row0() <= tc_o_row(ctx, t, i) < ctx.kv_limit());
    assert((it + 1) * bc == it * bc + bc && (it + 1) * bc <= ctx.kv_limit()) by (nonlinear_arith)
        requires
            it < ctx.num_iters(),
            0 < bc,
            ctx.kv_limit() == (ctx.num_iters() as int) * bc,
    ;
}

proof fn lemma_chain_score(ctx: TcCtaCtx, ch: TcStage1DotChain, row: int, j: int) -> (w: int)
    requires
        ctx.wf(),
        0 <= row < ctx.geo().seq_len,
        0 <= j < ctx.geo().seq_len,
        s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch, (ctx.geo().feat_dim / 16) as nat),
        forall|d: int|
            #![trigger ch.q[d]]
            #![trigger ch.k[d]]
            0 <= d < ctx.geo().feat_dim ==> ch.q[d] == ctx.q_half(row, d) && ch.k[d] == ctx.k_half(
                j,
                d,
            ),
    ensures
        tc_scaled_score(ctx.geo().feat_dim, ctx.row_dot(row, j), w),
        mul_rn_f32(
            ctx.l.target_arch,
            ch.words[(ctx.geo().feat_dim / 16) as int] as int,
            inv_sqrt_f32_word(ctx.geo().feat_dim),
        ) == ScalarResult::Finite(set![w]),
{
    let d = ctx.geo().feat_dim;
    let (w, dot) = lemma_s1_dot_and_scale(ctx.l.target_arch, d, ch);
    reveal(s1_chain_valid);
    lemma_hopper_sum_cuts_eq_row_dot(ctx, row, j, ch.q, ch.k, d as nat);
    assert(ctx.geo().feat_dim == ctx.sp().feat_dim) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    assert(Cut::point(dot) == Cut::point(ctx.row_dot(row, j)));
    assert(dot == ctx.row_dot(row, j)) by {
        assert(!Cut::point(dot).above(dot));
        assert(!Cut::point(ctx.row_dot(row, j)).above(ctx.row_dot(row, j)));
    }
    w
}

pub open spec fn scaled_ghost(ctx: TcCtaCtx, g: TcCtaGhost, t: int, i: int, w: int) -> TcCtaGhost {
    let gt = g.th[t];
    let r = tc_o_row(ctx, t, i) - ctx.q_cta_row0();
    let j = (gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    TcCtaGhost {
        row_scores: g.row_scores.update(r, g.row_scores[r].update(j, w)),
        th: g.th.update(t, TcThreadGhost { s_scaled: gt.s_scaled.update(i, w), ..gt }),
        ..g
    }
}

proof fn lemma_scale_operands(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_rescaling_s1_ok(ctx, pre, g, t),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == scale_instruction(ctx, i),
    ensures
        ctx.plan.pcs.scale_pc <= pre.threads[t].pc < ctx.plan.pcs.max_shfl0_pc,
        ctx.plan.lp.s_regs@[i].id < pre.threads[t].f.len(),
        ({
            let sr = ctx.plan.lp.s_regs@[i];
            let th = pre.threads[t];
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            let row = tc_o_row(ctx, t, i);
            let j = (g.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            &&& ctx.lines()[th.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: sr,
                    lhs_f: sr,
                    rhs_f32: tc_inv_sqrt_op(ctx.geo().feat_dim),
                },
            })
            &&& spec_current_f(th, sr) == Ok(
                g.th[t].s1_dots[i].words[(ctx.geo().feat_dim / 16) as int] as int,
            )
            &&& ideal_reg(th, iv, sr) == Some(Cut::point(ctx.row_dot(row, j)))
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_s1_plan(ctx);
    reveal(tc_inv_shapes);
    reveal(lane_s1_ok);
    touch((pre.threads[t], ctx.plan.lp.s_regs@[i]));
    let sc = ctx.plan.pcs.scale_pc as int;
    if ctx.geo().backend == TcBackend::Wgmma {
        touch(ctx.lines()[sc + i]);
    } else {
        touch(mma_mask1_off(i));
    }
}

pub proof fn lemma_rescaling_scale_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_rescaling_s1_ok(ctx, pre, g, t),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == scale_instruction(ctx, i),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
    ensures
        tc_step_env(ctx).step_single(pre, res.0, t),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, t) ==> p == res.0,
        score_update(ctx, g, res.1, t, i),
        ({
            let w = res.1.th[t].s_scaled[i];
            let row = tc_o_row(ctx, t, i);
            let j = (g.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            &&& res.1 == scaled_ghost(ctx, g, t, i, w)
            &&& f32_write(
                pre,
                res.0,
                t,
                ctx.plan.lp.s_regs@[i],
                w,
                scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row, j)),
            )
        }),
{
    hide(mul_rn_f32);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_member(ctx, t);
    lemma_scale_operands(ctx, pre, g, t, i);
    let it = g.th[t].iter;
    let geo = ctx.geo();
    let ch = g.th[t].s1_dots[i];
    assert(it < ctx.num_iters() && tc_th_loop_s1_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    lemma_score_bounds(ctx, t, i, it);
    let row = tc_o_row(ctx, t, i);
    let j = (it * (geo.bc as nat)) as int + tc_s_col(ctx, t, i);
    let r = row - ctx.q_cta_row0();
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()
        && g.th[t].s_scaled.len() == geo.s_reg_count() && pre.threads[t].pc < ctx.lines().len() && 0
        <= r < g.row_scores.len() && 0 <= j < g.row_scores[r].len()) by {
        reveal(tc_inv_shapes);
        touch((g.row_scores[r], pre.threads[t]));
    }
    let w = lemma_chain_score(ctx, ch, row, j);
    let sr = ctx.plan.lp.s_regs@[i];
    let ideal = scaled_score_ideal(geo.feat_dim, ctx.row_dot(row, j));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3e00_0000) && Storage::F32.finite(0x3db5_04f3)) by (compute);
    if geo.feat_dim == 64 {
    } else {
    }
    let (post, out) = lemma_exec_f32_bin(tc_step_env(ctx), pre, t, sr, w, ideal);
    assert(out == w);
    (post, scaled_ghost(ctx, g, t, i, w))
}

} // verus!
