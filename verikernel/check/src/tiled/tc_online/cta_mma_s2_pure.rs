//! Blackwell (`TcBackend::MmaSync`) Stage-2 pure single-thread steps:
//! `AddVh` (`dh=1`), `AddVRow` (`k_blk=1`), `AddVCol` (`dp>0`), and `SwzV`.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_pat_sound::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: preserve `mma_s2_entry_ok` on thread `t` when only scratch regs `>= 8` change.
proof fn lemma_s2_pure_entry_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        cta_nonbranch_frame(pre, post, t),
        mma_in_s2(ctx.plan.pcs, pre.threads[t].pc),
        pre.threads[t].pc + 1 < ctx.plan.pcs.arrive_ce_pc as nat,
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].f == pre.threads[t].f && post.ideal_regs[t] == pre.ideal_regs[t],
        ({
            let k = mma_classify_s2(
                ctx.plan.pcs.stage2_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[t].pc as int,
            );
            k is AddVh || k is AddVRow || k is AddVCol || k is SwzV
        }),
    ensures
        mma_s2_entry_ok(ctx, post, g, t),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    assert(pre.threads[t].pc < ctx.lines().len());
    assert(mma_th_s2_inv(ctx, pre, g, t));
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies {
        let r0: int = if (oi % 4) < 2 {
            0
        } else {
            2
        };
        let nd = mma_s2_oi_done(ctx.plan.pcs.stage2_pc as int, post.threads[t].pc as int, oi);
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
        let tile = #[trigger] g.th[t].o_tile[oi];
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        &&& tile.m_new == g.th[t].o_tile[r0].m_new && tile.m_new_ideal
            == g.th[t].o_tile[r0].m_new_ideal
        &&& tile.mass_next == g.th[t].o_tile[r0].mass_next && tile.p_bf16
            == g.th[t].o_tile[r0].p_bf16
        &&& spec_current_f(post.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(
            tile.num_words[nd as int] as int,
        )
        &&& ideal_reg(post.threads[t], iv, ctx.plan.regs.o_regs@[oi]) == Some(
            rv.samples().fold(0, tile.lo + 16 * (nd as int), tile.m_new_ideal).numerator,
        )
        &&& (row < ((g.th[t].iter + 1) * 32) as int ==> (g.th[t].o_acc[oi].mass_ge_one
            && Storage::F32.decode(g.th[t].o_acc[oi].m_word) == Storage::F32.decode(tile.m_new))
            || exists|j: int|
            tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
                rv.base.scores[j],
            ) == Storage::F32.decode(tile.m_new))
    } by {
        lemma_mma_s2_done_step(
            ctx.plan.pcs.stage2_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[t].pc as int,
            oi,
        );
        assert(g.th[t].o_tile[oi].m_new == g.th[t].o_tile[if oi % 4 < 2 {
            0
        } else {
            2
        }].m_new);
    }
    assert forall|k: int| 0 <= k < 4 implies {
        (ctx.plan.pcs.stage2_pc as nat <= (#[trigger] post.threads[4 * (t / 4) + k]).pc
            && post.threads[4 * (t / 4) + k].pc <= ctx.plan.pcs.arrive_ce_pc as nat && g.th[4 * (t
            / 4) + k].iter == g.th[t].iter) ==> g.th[4 * (t / 4) + k].o_tile[0].p_bf16
            == g.th[t].o_tile[0].p_bf16 && g.th[4 * (t / 4) + k].o_tile[2].p_bf16
            == g.th[t].o_tile[2].p_bf16 && g.th[4 * (t / 4) + k].o_tile[0].m_new_ideal
            == g.th[t].o_tile[0].m_new_ideal && g.th[4 * (t / 4) + k].o_tile[2].m_new_ideal
            == g.th[t].o_tile[2].m_new_ideal
    } by {
        let peer = 4 * (t / 4) + k;
        assert(0 <= peer < 128);
        if peer != t {
            assert(post.threads[peer] == pre.threads[peer]);
        }
    }
}

/// Step one `AddU32` address-offset instruction in Stage 2 (`AddVh`, `AddVRow`, `AddVCol`).
proof fn lemma_mma_s2_add_step(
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
        mma_in_s2(ctx.plan.pcs, pre.threads[t].pc),
        match mma_classify_s2(
            ctx.plan.pcs.stage2_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[t].pc as int,
        ) {
            MmaS2Kind::AddVh => dst == ctx.plan.lp.lsc@[12] && val == ctx.v_slot_addr(
                tc_c_slot(ctx.geo().stages as nat, g.th[t].iter),
                1,
            ),
            MmaS2Kind::AddVRow { .. } => dst == ctx.plan.lp.lsc@[13] && val == (ctx.t_lane(t) % 16)
                + 16,
            MmaS2Kind::AddVCol { dp, .. } => dst == ctx.plan.lp.lsc@[11] && val == (ctx.t_lane(t)
                / 16) * 16 + 32 * dp,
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
    lemma_mma_s2_inst(ctx, pc);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.lines().len());
    }
    assert(!persist_r_ids(&ctx.plan.regs).contains(dst.id) && !loop_state_r_ids(
        &ctx.plan.regs,
    ).contains(dst.id)) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    lemma_mma_local_at(ctx, pre, g, t);
    lemma_small_mod(val as nat, 4294967296nat);
    let post = lemma_exec_u32_alu(tc_step_env(ctx), pre, t, dst, val);
    assert(spec_state_well_formed(post.threads[t])) by {
        assert(spec_opt_seq_bounded(post.threads[t].r, 4294967296));
    }
    lemma_mma_pure_preserves_cta_inv(ctx, pre, post, g, t);
    lemma_s2_pure_entry_ok(ctx, pre, post, g, t);
    assert(mma_th_s2_inv(ctx, post, g, t)) by {
        reveal(mma_th_s2_inv);
        let lsc = ctx.plan.lp.lsc@;
        assert(spec_current_r(post.threads[t], dst) == Ok(val));
        assert(lsc[11] != lsc[12] && lsc[11] != lsc[13] && lsc[12] != lsc[13]);
    }
    lemma_mma_pure_close_local(ctx, pre, post, g, g, t);
    post
}

/// Isolated `mma_th_s2_inv(ctx, post, g, t)` update after one `SwzV` step.
proof fn lemma_s2_swz_local_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
    info: (int, int, int),  // (dh, k_blk, dp)
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        0 <= t < 128 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4,
        mma_s2_swz_pc(ctx.plan.pcs.stage2_pc as int, info.0, info.1, info.2) <= (
        pre.threads[t].pc as int) && (pre.threads[t].pc as int) < mma_s2_swz_pc(
            ctx.plan.pcs.stage2_pc as int,
            info.0,
            info.1,
            info.2,
        ) + 6,
        mma_th_s2_inv(ctx, pre, g, t),
        mma_s2_entry_ok(ctx, post, g, t),
        post.threads.len() == 128 && post.threads[t].pc == pre.threads[t].pc + 1,
        spec_same_register_shape(pre.threads[t], post.threads[t]),
        ({
            let (dh, k_blk, dp) = info;
            let lsc = ctx.plan.lp.lsc@;
            let s2_pc = ctx.plan.pcs.stage2_pc as int;
            let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            let lane = ctx.t_lane(t);
            &&& swz_step_ok(
                post.threads[t],
                lsc[8],
                lsc[9],
                lsc[10],
                ctx.v_slot_addr(cs, dh),
                16 * k_blk + (lane % 16),
                32 * dp + (lane / 16) * 16,
                post.threads[t].pc as int - swz_pc,
            )
            &&& (forall|id: int|
                0 <= id < pre.threads[t].r.len() && id != lsc[8].id && id != lsc[9].id && id
                    != lsc[10].id ==> post.threads[t].r[id] == pre.threads[t].r[id])
        }),
    ensures
        mma_th_s2_inv(ctx, post, g, t),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    reveal(tc_inv_shapes);
    reveal(mma_th_s2_inv);
    assert(pre.threads[t].pc < ctx.lines().len());
    let lsc = ctx.plan.lp.lsc@;
    assert(lsc[11].id != lsc[8].id && lsc[11].id != lsc[9].id && lsc[11].id != lsc[10].id
        && lsc[12].id != lsc[8].id && lsc[12].id != lsc[9].id && lsc[12].id != lsc[10].id
        && lsc[13].id != lsc[8].id && lsc[13].id != lsc[9].id && lsc[13].id != lsc[10].id);
}

/// Step one `swizzled_xor128b_at` instruction in Stage 2 (`SwzV`).
proof fn lemma_mma_s2_swz_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    info: (int, int, int),
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4,
        mma_s2_swz_pc(ctx.plan.pcs.stage2_pc as int, info.0, info.1, info.2) <= (
        pre.threads[t].pc as int) && (pre.threads[t].pc as int) < mma_s2_swz_pc(
            ctx.plan.pcs.stage2_pc as int,
            info.0,
            info.1,
            info.2,
        ) + 6,
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc,
        tc_cta_inv(ctx, post, g),
        tc_mma_local_inv(ctx, post, g),
{
    let (dh, k_blk, dp) = info;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128
        && spec_state_well_formed(pre.threads[t]) && pre.threads[t].r.len()
        == ctx.p.reg_r_count as nat && pre.threads[t].f.len() == ctx.p.reg_f_count as nat) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let pc = pre.threads[t].pc as int;
    lemma_mma_s2_inst(ctx, pc);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    let regs = &ctx.plan.regs;
    let lsc = ctx.plan.lp.lsc@;
    let lane = ctx.t_lane(t);
    let v_h = if dh == 0 {
        lsc[14]
    } else {
        lsc[12]
    };
    let r_v = if k_blk == 0 {
        regs.lane_lo16
    } else {
        lsc[13]
    };
    let col_v = if dp == 0 {
        regs.col_lane
    } else {
        lsc[11]
    };
    let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
    let vals = (ctx.v_slot_addr(cs, dh), 16 * k_blk + (lane % 16), 32 * dp + (lane / 16) * 16, 32);
    assert(spec_current_r(pre.threads[t], v_h) == Ok(vals.0) && spec_current_r(pre.threads[t], r_v)
        == Ok(vals.1) && spec_current_r(pre.threads[t], col_v) == Ok(vals.2)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.lines().len());
        lemma_mma_local_at(ctx, pre, g, t);
        reveal(mma_th_s2_inv);
    }
    lemma_mma_local_at(ctx, pre, g, t);
    assert(swz_step_ok(
        pre.threads[t],
        lsc[8],
        lsc[9],
        lsc[10],
        vals.0,
        vals.1,
        vals.2,
        pc - swz_pc,
    )) by {
        reveal(mma_th_s2_inv);
    }
    assert(!persist_r_ids(regs).contains(lsc[8].id) && !persist_r_ids(regs).contains(lsc[9].id)
        && !persist_r_ids(regs).contains(lsc[10].id) && !loop_state_r_ids(regs).contains(lsc[8].id)
        && !loop_state_r_ids(regs).contains(lsc[9].id) && !loop_state_r_ids(regs).contains(
        lsc[10].id,
    ) && lsc[8].id != v_h.id && lsc[9].id != v_h.id && lsc[10].id != v_h.id && lsc[8].id != r_v.id
        && lsc[9].id != r_v.id && lsc[10].id != r_v.id && lsc[8].id != col_v.id && lsc[9].id
        != col_v.id && lsc[10].id != col_v.id) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    let post = lemma_mma_swz_step(
        tc_step_env(ctx),
        pre,
        t,
        swz_pc,
        [lsc[8], lsc[9], lsc[10], v_h, r_v, col_v],
        vals,
    );
    lemma_mma_pure_preserves_cta_inv(ctx, pre, post, g, t);
    lemma_s2_pure_entry_ok(ctx, pre, post, g, t);
    lemma_s2_swz_local_ok(ctx, pre, post, g, t, info);
    lemma_mma_pure_close_local(ctx, pre, post, g, g, t);
    post
}

/// Unified dispatcher for every pure single-thread Stage-2 instruction (excluding `ArriveCe`).
pub proof fn lemma_mma_s2_pure_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        mma_in_s2(ctx.plan.pcs, pre.threads[t].pc),
        ({
            let k = mma_classify_s2(
                ctx.plan.pcs.stage2_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[t].pc as int,
            );
            k is AddVh || k is AddVRow || k is AddVCol || k is SwzV
        }),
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
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let lsc = ctx.plan.lp.lsc@;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    match mma_classify_s2(s2_pc, dh_n, pre.threads[t].pc as int) {
        MmaS2Kind::AddVh => lemma_mma_s2_add_step(ctx, pre, g, t, lsc[12], ctx.v_slot_addr(cs, 1)),
        MmaS2Kind::AddVRow { .. } => lemma_mma_s2_add_step(
            ctx,
            pre,
            g,
            t,
            lsc[13],
            (ctx.t_lane(t) % 16) + 16,
        ),
        MmaS2Kind::AddVCol { dp, .. } => lemma_mma_s2_add_step(
            ctx,
            pre,
            g,
            t,
            lsc[11],
            (ctx.t_lane(t) / 16) * 16 + 32 * dp,
        ),
        MmaS2Kind::SwzV { dh, k_blk, dp, .. } => lemma_mma_s2_swz_step(
            ctx,
            pre,
            g,
            t,
            (dh, k_blk, dp),
        ),
        _ => pre,
    }
}

} // verus!
