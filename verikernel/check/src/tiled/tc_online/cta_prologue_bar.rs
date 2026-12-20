//! Per-thread register preservation and control flow during barrier initialization.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
pub use super::cta_prologue_bar_ring::*;
use super::cta_prologue_inv::*;
use super::cta_sym_aux::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// Extract per-thread `is_leader` / `full_base` / `empty_base` / `iter == 0` facts.
pub(super) proof fn lemma_init_thread_read(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        ctx.pm.init_if_pc as nat <= pre.threads[t].pc < ctx.pm.bar0_pc as nat,
    ensures
        g.th.len() == ctx.n_threads() && g.th[t].iter == 0,
        pre.threads[t].pc == ctx.pm.init_if_pc as nat ==> spec_current_p(
            pre.threads[t],
            ctx.plan.regs.is_leader,
        ) == Ok(t == 0),
        pre.threads[t].pc > ctx.pm.init_if_pc as nat && pre.threads[t].pc < (ctx.pm.bar0_pc
            - 1) as nat ==> t == 0,
        t == 0 && pre.threads[0].pc > ctx.pm.init_if_pc as nat ==> spec_current_r(
            pre.threads[0],
            ctx.plan.regs.full_base,
        ) == Ok(ctx.full_bar_addr(0)) && spec_current_r(pre.threads[0], ctx.plan.regs.empty_base)
            == Ok(ctx.empty_bar_addr(0)),
        t == 0 && pre.threads[0].pc == (ctx.pm.bar0_pc - 1) as nat ==> !(g.q_phase is Uninit),
{
    hide(tc_c_slot);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_init_block_plan(ctx);
    lemma_prologue_sf_at_init(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p)) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    let th = pre.threads[t];
    let ir = pre.ideal_regs[t];
    let regs = &ctx.plan.regs;
    let sf = tc_prologue_sf_at(ctx, th.pc)->Some_0;
    if pre.threads[t].pc == ctx.pm.init_if_pc as nat {
        lemma_cta_ctx_coords(ctx);
        lemma_sym_get_leader(ctx, t, sf, th, ir, regs.is_leader);
    } else if t == 0 {
        let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
        assert(sf.r.len() == pre.threads[0].r.len()) by {
            reveal(tc_sym_agrees);
        }
        assert(sf1.r.len() == sf.r.len() && sf.r[ctx.plan.regs.full_base.id as int]
            == sf1.r[ctx.plan.regs.full_base.id as int] && sf.r[ctx.plan.regs.empty_base.id as int]
            == sf1.r[ctx.plan.regs.empty_base.id as int]) by {
            reveal(tc_sym_retain_persist);
        }
        let _ = lemma_sym_get_r(ctx, t, sf, th, ir, regs.full_base);
        let _ = lemma_sym_get_r(ctx, t, sf, th, ir, regs.empty_base);
    }
}

/// Single-reveal `tc_inv_threads` preservation across `init_if_pc .. bar0_pc`.
pub(super) proof fn lemma_init_threads_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th == g.th,
        (ctx.pm.init_if_pc as nat) <= pre.threads[t].pc && pre.threads[t].pc < (
        ctx.pm.bar0_pc as nat),
        (ctx.pm.init_if_pc as nat) < post.threads[t].pc && post.threads[t].pc <= (
        ctx.pm.bar0_pc as nat),
        t > 0 ==> post.threads[t].pc >= (ctx.pm.bar0_pc - 1) as nat,
        (t == 0 && post.threads[0].pc == (ctx.pm.init_if_pc + 1) as nat ==> g2.q_phase is Uninit),
        (t == 0 && post.threads[0].pc > (ctx.pm.init_if_pc + 1) as nat ==> !(g2.q_phase is Uninit)),
        (t > 0 ==> g2.q_phase == g.q_phase),
        (!(g.q_phase is Uninit) ==> !(g2.q_phase is Uninit)),
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u],
        post.global_ideal == pre.global_ideal && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        g.q_phase is ReusedForO ==> g2.q_phase is ReusedForO,
        forall|si: nat|
            si < ctx.geo().stages && (#[trigger] g.slots[si as int]) is Readable
                ==> g2.slots[si as int] == g.slots[si as int],
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].rd == pre.threads[t].rd && post.threads[t].p == pre.threads[t].p
            && post.threads[t].f == pre.threads[t].f,
        post.threads[t].r.len() == pre.threads[t].r.len() && pre.threads[t].r.len()
            == ctx.p.reg_r_count as nat,
        forall|id: u32|
            persist_r_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].r.len()
                ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
    ensures
        tc_inv_threads(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tc_c_par);
    hide(tc_p_slot);
    hide(tc_p_par);
    hide(tc_k_prod);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_sf_at_init(ctx);
    reveal(tc_inv_threads);
    assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat && tc_th_prologue_ok(
        ctx,
        pre,
        g,
        t,
    ));
    assert(tc_th_prologue_ok(ctx, post, g2, t)) by {
        assert(tc_prologue_sf_at(ctx, pre.threads[t].pc) is Some && tc_prologue_sf_at(
            ctx,
            ctx.pm.init_if_pc as nat,
        ) is Some);
        let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
        let sf_post = tc_prologue_sf_at(ctx, post.threads[t].pc)->Some_0;
        if pre.threads[t].pc == ctx.pm.init_if_pc as nat {
            lemma_sym_retain_sound(ctx, t, sf1, pre.threads[t], pre.ideal_regs[t]);
        }
        reveal(tc_sym_agrees);
        reveal(tc_sym_retain_persist);
        assert(sf_post.r.len() == post.threads[t].r.len() && sf_post.rd.len()
            == post.threads[t].rd.len());
        assert forall|i: int| 0 <= i < sf_post.r.len() implies match eval_tc_u32(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            #[trigger] sf_post.r[i],
        ) {
            Some(v) => post.threads[t].r[i] == Some(v) && 0 <= v <= u32::MAX as int,
            None => true,
        } by {
            if persist_r_ids(&ctx.plan.regs).contains(i as u32) {
                assert(post.threads[t].r[i] == pre.threads[t].r[i]);
            }
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        if u != t {
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
        }
    }
}

/// The branch and its join label change only the program counter.
pub(super) proof fn lemma_init_control_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        pre.threads[t].pc == ctx.pm.init_if_pc || pre.threads[t].pc == ctx.pm.bar0_pc - 1,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        post.threads[t].pc <= ctx.pm.bar0_pc,
        tc_cta_inv(ctx, post, g) && tc_prologue_scratch_inv(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_thread_read(ctx, pre, g, t);
    let i_pc = ctx.pm.init_if_pc as int;
    let b_pc = ctx.pm.bar0_pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.slots.len() == ctx.geo().stages as nat
        && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(
        pre.threads[t],
        &ctx.p,
    ) && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len()
        == ctx.geo().s_reg_count() && g.th[t].p_f32.len() == ctx.geo().s_reg_count()
        && g.th[t].p_bf16.len() == ctx.geo().s_reg_count() && g.th[t].o_acc.len()
        == ctx.geo().o_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len()
        == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }

    let next = if pre.threads[t].pc == i_pc {
        lemma_init_block_non_collective(ctx);
        assert(t == 0 ==> g.q_phase is Uninit) by {
            reveal(tc_prologue_scratch_inv);
        }
        lemma_branch_non_controlling(ctx, i_pc, b_pc - 1, CollectiveScope::Block);
        lemma_branch_non_controlling(ctx, i_pc, b_pc - 1, CollectiveScope::Warp);
        lemma_branch_non_controlling(ctx, i_pc, b_pc - 1, CollectiveScope::Warpgroup);
        lemma_exec_branch_if(tc_step_env(ctx), pre, t, (b_pc - 1) as nat, t == 0)
    } else {
        lemma_exec_label(tc_step_env(ctx), pre, t)
    };
    assert(post == next);
    lemma_prologue_single_frame(ctx, pre, post, g, g, t);
    lemma_init_threads_preserve(ctx, pre, post, g, g, t);
    assert(tc_prologue_scratch_inv(ctx, post, g)) by {
        reveal(tc_prologue_scratch_inv);
    }
}

} // verus!
