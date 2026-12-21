//! Normalization steps and the optional warp row calculation after the reuse barrier.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_epi_math::*;
use super::cta_epi_persist::*;
use super::cta_epi_plan::*;
use super::cta_epi_scalar::*;
use super::cta_epi_st_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::value::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Preserve the scratch registers and numerical facts of another thread.
proof fn lemma_epi_unchanged(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        tc_epi_st_ok(ctx, pre, g, u),
        tc_epi_norm_ok(ctx, pre, g, u),
        g.epi == g2.epi,
        g.th[u] == g2.th[u],
        g.row_scores == g2.row_scores,
        pre.threads[u] == post.threads[u],
        pre.packed_regs[u] == post.packed_regs[u],
        pre.ideal_regs[u] == post.ideal_regs[u],
        pre.global_ideal == post.global_ideal,
    ensures
        tc_epi_st_ok(ctx, post, g2, u),
        tc_epi_norm_ok(ctx, post, g2, u),
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(cvt_rn_bf16_f32);
    hide(rcp_approx_ftz_f32);
    hide(hw_packed::castable);
    hide(tma_swizzle_addr);
    let ord = epi_st_ord(ctx, post.threads[u].pc);
    assert forall|k: int| #[trigger]
        epi_pack(ctx, post, g2, u, ord, k) == epi_pack(ctx, pre, g, u, ord, k) by {}
    assert forall|oi: int| #[trigger]
        epi_norm_cell(ctx, post, g2, u, oi) == epi_norm_cell(ctx, pre, g, u, oi) by {}
}

proof fn lemma_epi_same_bytes(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        cta_pure_frame(pre, post, t),
        g2.epi == g.epi,
        g2.slots == g.slots,
        g2.vt == g.vt,
        g2.q_phase == g.q_phase,
        epi_bytes(ctx, pre, g),
        !g.epi.bar1_done,
    ensures
        epi_bytes(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    hide(smem_byte_readable);
    if g.q_phase is ReusedForO {
        assert(epi_drained(ctx, post, g2));
        assert forall|a: int| ctx.arena_base() <= a < ctx.arena_base() + ctx.geo().q_bytes implies {
            &&& #[trigger] post.smem.dom().contains(a)
            &&& post.smem_last_write.dom().contains(a) == epi_written(ctx, g2.epi, a)
            &&& (post.smem_last_write.dom().contains(a) ==> {
                let (w, clk) = post.smem_last_write[a];
                &&& !post.smem_tma_sync.dom().contains(a)
                &&& w < ctx.n_threads() && post.vclock[w as int][w as int] >= clk
                &&& 0 <= post.smem[a] < 256
            })
        } by {
            assert(pre.smem.dom().contains(a));
        }
    }
}

spec fn epi_scratch(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, u: int) -> bool {
    tc_epi_norm_ok(ctx, st, g, u) && tc_epi_st_ok(ctx, st, g, u)
}

proof fn lemma_epi_join(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_epi_store_ok(ctx, st, g),
        epi_queue(ctx, st, g),
        epi_bytes(ctx, st, g),
        forall|u: int| 0 <= u < ctx.n_threads() ==> #[trigger] epi_scratch(ctx, st, g, u),
    ensures
        tc_epi_local_inv(ctx, st, g),
{
    hide(tc_epi_norm_ok);
    hide(tc_epi_st_ok);
    reveal(tc_epi_local_inv);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_epi_norm_ok(
        ctx,
        st,
        g,
        u,
    ) by {
        assert(epi_scratch(ctx, st, g, u));
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_epi_st_ok(
        ctx,
        st,
        g,
        u,
    ) by {
        assert(epi_scratch(ctx, st, g, u));
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_epi_norm_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        cta_nonbranch_frame(pre, post, t),
        spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
            post.threads[t],
            &ctx.p,
        ),
        post.threads[t].mem == pre.threads[t].mem,
        (ctx.plan.pcs.loop_exit_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_bar0_pc as nat
            && post.threads[t].pc == pre.threads[t].pc + 1) || (ctx.geo().backend
            == TcBackend::Wgmma && pre.threads[t].pc == (ctx.plan.pcs.epi_bar0_pc + 1) as nat
            && post.threads[t].pc == ctx.plan.pcs.epi_st_pc as nat) || (
        ctx.plan.pcs.epi_st_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_fence_pc as nat
            && post.threads[t].pc == pre.threads[t].pc + 1),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
            && g2.row_scores == g.row_scores,
        g2.th[t].q_waited == g.th[t].q_waited,
        g2.th.len() == ctx.n_threads() && g2.th[t].iter == g.th[t].iter && g2.th[t].slot_laps
            == g.th[t].slot_laps && g2.th[t].empty_laps == g.th[t].empty_laps && g2.th[t].s1_dots
            == g.th[t].s1_dots && g2.th[t].s_scaled == g.th[t].s_scaled && g2.th[t].p_f32
            == g.th[t].p_f32 && g2.th[t].p_bf16 == g.th[t].p_bf16 && g2.th[t].o_acc == g.th[t].o_acc
            && g2.th[t].o_tile == g.th[t].o_tile && g2.th[t].o_norm_f32.len()
            == ctx.geo().o_reg_count() && g2.th[t].o_out_bf16.len() == ctx.geo().o_reg_count(),
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u],
        tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t),
        tc_epi_norm_ok(ctx, post, g2, t) && tc_epi_st_ok(ctx, post, g2, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_th_prologue_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    hide(tc_th_persist_ok);
    hide(tc_epi_norm_ok);
    hide(tc_epi_st_ok);
    hide(tma_swizzle_addr);
    hide(epi_pack);
    hide(cvt_rn_bf16_f32);
    hide(rcp_approx_ftz_f32);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(hw_packed::castable);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_shapes);
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        assert(tc_bar_epoch_of(ctx, g2.th[t].iter, post.threads[t].pc) == tc_bar_epoch_of(
            ctx,
            g.th[t].iter,
            pre.threads[t].pc,
        ));
        assert(tc_hist_of(ctx, g2.th[t].iter, post.threads[t].pc, CollectiveScope::Block)
            == tc_hist_of(ctx, g.th[t].iter, pre.threads[t].pc, CollectiveScope::Block));
        assert(tc_hist_of(ctx, g2.th[t].iter, post.threads[t].pc, CollectiveScope::Warp)
            == tc_hist_of(ctx, g.th[t].iter, pre.threads[t].pc, CollectiveScope::Warp));
        assert(tc_hist_of(ctx, g2.th[t].iter, post.threads[t].pc, CollectiveScope::Warpgroup)
            == tc_hist_of(ctx, g.th[t].iter, pre.threads[t].pc, CollectiveScope::Warpgroup));
    }
    if t != 0 {
        assert(post.threads[0] == pre.threads[0]);
    }
    lemma_tc_barriers_cong(ctx, pre, post, g, g2);
    lemma_tc_smem_cong(ctx, pre, post, g, g2);
    lemma_tc_pending_cong(ctx, pre, post, g, g2);
    lemma_tc_events_cong(ctx, pre, post, g, g2);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(!g.epi.bar1_done);
    lemma_epi_same_bytes(ctx, pre, post, g, g2, t);
    assert(epi_queue(ctx, post, g2));
    assert(pre.threads[0].pc <= ctx.plan.pcs.epi_bar1_pc as nat);
    assert(tc_epi_store_ok(ctx, post, g2));
    assert(pre.threads.len() == ctx.n_threads());
    assert(cta_pure_frame(pre, post, t));
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] epi_scratch(
        ctx,
        post,
        g2,
        u,
    ) by {
        if u != t {
            assert(0 <= u < pre.threads.len());
            assert(post.threads[u] == pre.threads[u]);
            assert(post.packed_regs[u] == pre.packed_regs[u]);
            assert(tc_epi_st_ok(ctx, pre, g, u));
            assert(g.th[u] == g2.th[u]);
            lemma_epi_unchanged(ctx, pre, post, g, g2, u);
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() && u != t implies {
        let upc = (#[trigger] post.threads[u]).pc;
        &&& (if upc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        })
    } by {
        lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
    }
    assert(tc_inv_threads(ctx, post, g2));
    assert(tc_cta_inv(ctx, post, g2));
    assert(epi_bytes(ctx, post, g2));
    lemma_epi_join(ctx, post, g2);
}

/// Top-level single-thread preservation for `[loop_exit_pc .. epi_bar0_pc)` and Hopper `epi_bar0_pc + 1`.
pub proof fn lemma_epi_norm_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        (ctx.plan.pcs.loop_exit_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_bar0_pc as nat)
            || (ctx.geo().backend == TcBackend::Wgmma && pre.threads[t].pc == (
        ctx.plan.pcs.epi_bar0_pc + 1) as nat),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
        tc_epi_live(ctx),
    ensures
        res.1.th[t].iter == g.th[t].iter && res.1.th[t].o_acc == g.th[t].o_acc
            && res.1.th[t].slot_laps == g.th[t].slot_laps && res.1.th[t].empty_laps
            == g.th[t].empty_laps,
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
            &&& cta_nonbranch_frame(pre, post, t)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2)
            &&& g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
                && g2.row_scores == g.row_scores
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u])
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(epi_pack);
    hide(cvt_rn_bf16_f32);
    hide(rcp_approx_ftz_f32);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(hw_packed::castable);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_epi_norm_plan(ctx);
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let epi = ctx.plan.epi;
    let rcp = pcs.epi_rcp_pc as int;
    let pc = pre.threads[t].pc as int;
    let env = tc_step_env(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()
        && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(
        pre.threads[t],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    assert(tc_epi_norm_ok(ctx, pre, g, t) && tc_epi_st_ok(ctx, pre, g, t) && tc_epi_store_ok(
        ctx,
        pre,
        g,
    )) by {
        reveal(tc_epi_local_inv);
    }
    reveal(tc_inv_shapes);
    if rcp + 3 <= pc < pcs.epi_bar0_pc as int {
        assert(ctx.lines()[rcp + 3 + (pc - rcp - 3)] is Inst);
    }
    assert(pc == pcs.loop_exit_pc as int || ctx.lines()[pc] is Inst);
    assert(pc != pcs.loop_exit_pc as int ==> wgmma_reg_hazard_free(
        pre.pending_wgmmas,
        t,
        ctx.lines()[pc]->Inst_inst,
    ));
    let (post, g2) = if pc == pcs.loop_exit_pc as int {
        let p_det = lemma_exec_label(env, pre, t);
        (p_det, g)
    } else if pc == rcp {
        let v = ctx.members()[t].params_u64[geo.o_param_id] as int;
        let p_det = lemma_exec_u64(env, pre, t, epi.desc_o_r, v);
        (p_det, g)
    } else if pc == rcp + 1 || pc == rcp + 2 {
        lemma_epi_recip(ctx, pre, g, t)
    } else if pc < pcs.epi_bar0_pc as int {
        lemma_epi_mul(ctx, pre, g, t)
    } else {
        let v = ctx.t_warp(t) * 16 + (ctx.t_lane(t) % 16);
        lemma_small_mod(v as nat, 4294967296nat);
        let p_det = lemma_exec_u32_alu(env, pre, t, epi.warp_row_r, v);
        (p_det, g)
    };
    if rcp < pc < pcs.epi_bar0_pc as int {
        lemma_epi_norm_shape(ctx, pre, post, t);
    }
    assert(spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    ));
    if pc <= rcp {
        assert forall|oi: int|
            0 <= oi < geo.o_reg_count() && post.threads[t].pc
                <= pcs.epi_bar0_pc as nat implies #[trigger] epi_norm_cell(
            ctx,
            post,
            g2,
            t,
            oi,
        ) by {
            assert(epi_norm_cell(ctx, pre, g, t, oi));
        }
    }
    assert(tc_epi_norm_ok(ctx, post, g2, t));
    if pc < pcs.epi_bar0_pc as int {
        lemma_epi_normalized(ctx, pre, post, g, g2, t);
    } else {
        assert(tc_th_epi_ok(ctx, post, g2, t));
    }
    lemma_epi_persist(ctx, pre, post, g, g2, t);
    lemma_epi_norm_frame(ctx, pre, post, g, g2, t);
    (post, g2)
}

pub proof fn lemma_epi_norm_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        (ctx.plan.pcs.loop_exit_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.epi_bar0_pc as nat)
            || (ctx.geo().backend == TcBackend::Wgmma && pre.threads[t].pc == (
        ctx.plan.pcs.epi_bar0_pc + 1) as nat),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
        tc_epi_live(ctx),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
            && g2.row_scores == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u],
{
    let (next, g2) = lemma_epi_norm_next(ctx, pre, g, t);
    assert(next == post);
    g2
}

} // verus!
