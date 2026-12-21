//! Blackwell (`TcBackend::MmaSync`) Stage-1 pure single-thread steps:
//! `ZeroS` (`16` `MovF32(0)`), `AddQh`/`AddKh`, `AddCol`, `AddKRow`, and unified dispatcher.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
pub use super::cta_mma_s1_pure_zero::*;
use super::cta_mma_s1_swz::*;
use super::cta_sym_aux::*;
use super::error_s1::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated `mma_th_s1_inv(ctx, post, g, t)` update after one Stage-1 `AddU32` step.
proof fn lemma_s1_add_local_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
    dst_val: (Reg32, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        0 <= t < 128 && pre.threads.len() == 128 && pre.ideal_regs.len() == 128
            && pre.packed_regs.len() == 128 && g.th.len() == 128 && ctx.plan.lp.lsc@.len() == 16,
        mma_in_s1(ctx.plan.pcs, pre.threads[t].pc),
        mma_th_s1_inv(ctx, pre, g, t),
        post.threads.len() == 128 && post.ideal_regs.len() == 128 && post.packed_regs.len() == 128,
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], dst_val.0.id, dst_val.1),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t] && post.global_ideal == pre.global_ideal,
        post.packed_regs[t] == clear_packed_reg(pre.packed_regs[t], dst_val.0.id),
        match mma_classify_s1(
            ctx.plan.pcs.stage1_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[t].pc as int,
        ) {
            MmaS1Kind::AddQh => dst_val.0 == ctx.plan.lp.lsc@[8] && dst_val.1 == ctx.q_tile_addr(
                0,
                1,
            ),
            MmaS1Kind::AddKh => dst_val.0 == ctx.plan.lp.lsc@[9] && dst_val.1 == ctx.k_slot_addr(
                tc_c_slot(ctx.geo().stages as nat, g.th[t].iter),
                1,
            ),
            MmaS1Kind::AddCol { ks, .. } => dst_val.0 == ctx.plan.lp.lsc@[11] && dst_val.1 == (
            ctx.t_lane(t) / 16) * 16 + 32 * ks,
            MmaS1Kind::AddKRow { .. } => dst_val.0 == ctx.plan.lp.lsc@[10] && dst_val.1 == (
            ctx.t_lane(t) % 16) + 16,
            _ => false,
        },
    ensures
        mma_th_s1_inv(ctx, post, g, t),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    reveal(tc_inv_shapes);
    reveal(mma_th_s1_inv);
    assert(pre.threads[t].pc < ctx.lines().len());
    let pc = pre.threads[t].pc as int;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let lsc = ctx.plan.lp.lsc@;
    assert forall|i: int| 0 <= i < 12 && lsc[i] != dst_val.0 implies spec_current_r(
        post.threads[t],
        #[trigger] lsc[i],
    ) == spec_current_r(pre.threads[t], lsc[i]) by {}
    assert forall|si: int| 0 <= si < 16 implies {
        let sri = #[trigger] ctx.plan.lp.s_regs@[si];
        &&& mma_s1_si_done(s1_pc, dh_n, pc + 1, si) == mma_s1_si_done(s1_pc, dh_n, pc, si)
        &&& spec_current_f(post.threads[t], sri) == spec_current_f(pre.threads[t], sri)
        &&& ideal_reg(
            post.threads[t],
            IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
            sri,
        ) == ideal_reg(
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
            sri,
        )
    } by {
        lemma_mma_s1_done_step(s1_pc, dh_n, pc, si);
    }
    assert(spec_current_r(post.threads[t], dst_val.0) == Ok(dst_val.1));
    if mma_classify_s1(s1_pc, dh_n, pc) is AddKRow {
        let dh = if pc < s1_pc + 123 {
            0
        } else {
            1
        };
        let ks = mma_s1_ks_of(mma_s1_ks_base(s1_pc, dh), pc);
        assert(mma_s1_afrag_ok(ctx, post, t, dh, ks)) by {
            reveal(mma_s1_afrag_ok);
            assert forall|ia: int, ha: int|
                0 <= ia < 4 && 0 <= ha < 2 implies #[trigger] mma_s1_afrag_cell(
                ctx,
                post,
                t,
                dh,
                ks,
                ia,
                ha,
            ) by {
                assert(mma_s1_afrag_cell(ctx, pre, t, dh, ks, ia, ha));
                assert(lsc[ia].id != lsc[10].id);
            }
        }
    }
}

/// Step one `AddU32` address-offset instruction in Stage 1 (`AddQh`, `AddKh`, `AddCol`, `AddKRow`).
proof fn lemma_mma_s1_add_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    dst: Reg32,
    val: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        mma_in_s1(ctx.plan.pcs, pre.threads[t].pc),
        match mma_classify_s1(
            ctx.plan.pcs.stage1_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[t].pc as int,
        ) {
            MmaS1Kind::AddQh => dst == ctx.plan.lp.lsc@[8] && val == ctx.q_tile_addr(0, 1),
            MmaS1Kind::AddKh => dst == ctx.plan.lp.lsc@[9] && val == ctx.k_slot_addr(
                tc_c_slot(ctx.geo().stages as nat, g.th[t].iter),
                1,
            ),
            MmaS1Kind::AddCol { ks, .. } => dst == ctx.plan.lp.lsc@[11] && val == (ctx.t_lane(t)
                / 16) * 16 + 32 * ks,
            MmaS1Kind::AddKRow { .. } => dst == ctx.plan.lp.lsc@[10] && val == (ctx.t_lane(t) % 16)
                + 16,
            _ => false,
        },
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc,
        tc_cta_inv(ctx, post, g),
        tc_mma_local_inv(ctx, post, g),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128
        && spec_state_well_formed(pre.threads[t]) && pre.threads[t].r.len()
        == ctx.p.reg_r_count as nat && pre.threads[t].f.len() == ctx.p.reg_f_count as nat) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    let pc = pre.threads[t].pc as int;
    lemma_mma_s1_inst(ctx, pc);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    assert(spec_eval_add_u32(
        pre.threads[t],
        ctx.lines()[pc]->Inst_inst->AddU32_lhs_r,
        ctx.lines()[pc]->Inst_inst->AddU32_rhs_u32,
    ) == Ok(val)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.lines().len());
        lemma_small_mod(val as nat, 4294967296nat);
    }
    assert(!persist_r_ids(&ctx.plan.regs).contains(dst.id) && !loop_state_r_ids(
        &ctx.plan.regs,
    ).contains(dst.id)) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    lemma_mma_local_at(ctx, pre, g, t);
    let post = lemma_exec_u32_alu(tc_step_env(ctx), pre, t, dst, val);
    assert(spec_state_well_formed(post.threads[t])) by {
        assert(spec_opt_seq_bounded(post.threads[t].r, 4294967296));
    }
    lemma_mma_pure_preserves_cta_inv(ctx, pre, post, g, t);
    lemma_s1_add_local_ok(ctx, pre, post, g, t, (dst, val));
    lemma_mma_pure_close_local(ctx, pre, post, g, g, t);
    post
}

/// Unified dispatcher for every pure single-thread Stage-1 instruction.
pub proof fn lemma_mma_s1_pure_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        mma_in_s1(ctx.plan.pcs, pre.threads[t].pc),
        !mma_s1_is_warp(
            mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[t].pc as int,
            ),
        ),
    ensures
        tc_product(ctx, g, res.1, (t, 1), false),
        res.1.vt == g.vt && res.1.slots == g.slots,
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc)
            &&& tc_cta_inv(ctx, post, g2)
            &&& tc_mma_local_inv(ctx, post, g2)
        }),
{
    lemma_mma_ctx_facts(ctx);
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let lsc = ctx.plan.lp.lsc@;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    match mma_classify_s1(s1_pc, dh_n, pre.threads[t].pc as int) {
        MmaS1Kind::ZeroS { idx } => lemma_mma_s1_zero_step(ctx, pre, g, t, idx),
        MmaS1Kind::AddQh => (
            lemma_mma_s1_add_step(ctx, pre, g, t, lsc[8], ctx.q_tile_addr(0, 1)),
            g,
        ),
        MmaS1Kind::AddKh => (
            lemma_mma_s1_add_step(ctx, pre, g, t, lsc[9], ctx.k_slot_addr(cs, 1)),
            g,
        ),
        MmaS1Kind::AddCol { ks, .. } => (
            lemma_mma_s1_add_step(ctx, pre, g, t, lsc[11], (ctx.t_lane(t) / 16) * 16 + 32 * ks),
            g,
        ),
        MmaS1Kind::AddKRow { .. } => (
            lemma_mma_s1_add_step(ctx, pre, g, t, lsc[10], (ctx.t_lane(t) % 16) + 16),
            g,
        ),
        MmaS1Kind::SwzQ { dh, ks, .. } => (lemma_mma_s1_swzq_step(ctx, pre, g, t, dh, ks), g),
        MmaS1Kind::SwzK { dh, ks, half_k, .. } => (
            lemma_mma_s1_swzk_step(ctx, pre, g, t, (dh, ks, half_k)),
            g,
        ),
        _ => (pre, g),
    }
}

} // verus!
