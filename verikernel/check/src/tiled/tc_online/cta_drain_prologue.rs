//! Single-thread steps before the loop, including the first barrier poll.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_init::*;
use super::cta_drain_inv::*;
use super::cta_drain_load::*;
use super::cta_drain_prefetch::*;
use super::cta_drain_safe::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_load::*;
use super::cta_prologue_wait::*;
use super::cta_sym_aux::*;
use super::cta_sym_sound::*;
use super::cta_tma_exec::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Only thread zero enters the two guarded initialization and load sequences.
pub open spec fn tc_leader_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    let pm = ctx.pm;
    pm.init_if_pc < pc < pm.bar0_pc - 1 || pm.load_if_pc < pc < pm.q_wait_pc - 1
}

pub proof fn lemma_tc_leader_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_leader_pc(ctx, st.threads[0].pc),
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        st.threads[0].pc < post.threads[0].pc <= ctx.pm.q_wait_pc,
{
    lemma_prologue_pc_order(ctx);
    let pc = st.threads[0].pc;
    if pc < ctx.pm.bar0_pc {
        lemma_tc_init_next(ctx, st, g)
    } else if pc <= ctx.pm.q_load_end_pc {
        lemma_tc_load_next(ctx, st, g)
    } else {
        lemma_tc_prefetch_next(ctx, st, g)
    }
}

pub(super) proof fn lemma_setup_register(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (next: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        ({
            let pc = st.threads[t].pc;
            let pm = ctx.pm;
            pc < pm.init_if_pc || pm.bar0_pc < pc < pm.load_if_pc || pm.q_wait_pc + 3 <= pc
                < pm.loop_hdr_pc
        }),
    ensures
        tc_step_env(ctx).step_single(st, next, t),
        next.threads[t].pc == st.threads[t].pc + 1,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert(tc_th_prologue_ok(ctx, st, g, t));
    let pc = st.threads[t].pc as int;
    let (lo, hi, sf) = lemma_prologue_sf_at_seg(ctx, pc);
    assert(tc_sym_run_spec(ctx.geo(), ctx.lines(), lo, hi, sf) is Some) by {
        reveal(tc_prologue_valid);
        reveal(tc_prologue_sf_at);
    }
    lemma_tc_idle_group(ctx, st, g, t);
    let (here, next) = lemma_tc_sym_run_step(ctx.geo(), ctx.lines(), lo, pc, hi, sf);
    lemma_tc_sym_step_sound(ctx, st, t, here, next)
}

pub(super) proof fn lemma_setup_control(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (next: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        ({
            let pc = st.threads[t].pc;
            let pm = ctx.pm;
            pc == pm.init_if_pc || pc == pm.bar0_pc - 1 || pc == pm.load_if_pc || pc == pm.q_wait_pc
                - 1
        }),
    ensures
        tc_step_env(ctx).step_single(st, next, t),
        st.threads[t].pc < next.threads[t].pc <= ctx.pm.q_wait_pc,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_load_block_plan(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let pc = st.threads[t].pc;
    let pm = ctx.pm;
    assert(tc_th_prologue_ok(ctx, st, g, t));
    if pc == pm.init_if_pc || pc == pm.load_if_pc {
        lemma_cta_ctx_coords(ctx);
        let sf = tc_prologue_sf_at(ctx, pc)->Some_0;
        lemma_sym_get_leader(ctx, t, sf, st.threads[t], st.ideal_regs[t], ctx.plan.regs.is_leader);
        let to = if pc == pm.init_if_pc {
            pm.bar0_pc - 1
        } else {
            pm.q_wait_pc - 1
        };
        lemma_exec_branch_if(tc_step_env(ctx), st, t, to as nat, t == 0)
    } else {
        lemma_exec_label(tc_step_env(ctx), st, t)
    }
}

pub proof fn lemma_tc_initial_wait(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (next:
    CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        ctx.pm.q_wait_pc <= st.threads[t].pc <= ctx.pm.q_wait_pc + 2,
    ensures
        tc_step_env(ctx).step_single(st, next, t),
        next.threads[t].pc == (if st.threads[t].pc == ctx.pm.q_wait_pc + 2 && !g.th[t].q_waited {
            ctx.pm.q_wait_pc as nat
        } else {
            st.threads[t].pc + 1
        }),
        st.threads[t].pc == ctx.pm.q_wait_pc + 1 && st.barriers[ctx.q_bar_addr()].generation == 1
            ==> verikernel_model::operational::spec_current_p(next.threads[t], ctx.pm.top_p) == Ok(
            true,
        ),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_load_block_plan(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let pc = st.threads[t].pc;
    let q = ctx.pm.q_wait_pc as nat;
    let env = tc_step_env(ctx);
    assert(tc_th_prologue_ok(ctx, st, g, t));
    if pc == q {
        lemma_exec_label(env, st, t)
    } else if pc == q + 1 {
        lemma_q_bar_span(ctx);
        lemma_tc_idle_group(ctx, st, g, t);
        reveal(tc_inv_barriers);
        assert(tc_bar_thread_ok(ctx, st, g, t));
        let a = ctx.q_bar_addr();
        assert(barrier_visible_to(st, t, a));
        assert(!st.consumer_cursor[t].dom().contains(a));
        assert(st.barriers[a].generation <= 1);
        let (failed, passed) = lemma_exec_mbar_wait(env, st, t, a, 0);
        if phase::parity_passes(st.barriers[a], 0) {
            passed
        } else {
            failed
        }
    } else {
        lemma_exec_branch_if(env, st, t, q, g.th[t].q_waited)
    }
}

pub proof fn lemma_tc_prologue_enabled(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, st, g),
    ensures
        tc_prologue_enabled(ctx, st),
{
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_threads);
    let pm = ctx.pm;
    assert forall|t: int|
        0 <= t < ctx.n_threads() && (#[trigger] st.threads[t]).pc < ctx.plan.pcs.loop_hdr_pc
            && st.threads[t].pc != pm.bar0_pc implies exists|next: CtaState| #[trigger]
        tc_step_env(ctx).step_single(st, next, t) by {
        let pc = st.threads[t].pc;
        if tc_leader_pc(ctx, pc) {
            assert(tc_th_prologue_ok(ctx, st, g, t));
            assert(t == 0);
            let next = lemma_tc_leader_next(ctx, st, g);
            assert(tc_step_env(ctx).step_single(st, next, t));
        } else {
            let next = if pc == pm.init_if_pc || pc == pm.bar0_pc - 1 || pc == pm.load_if_pc || pc
                == pm.q_wait_pc - 1 {
                lemma_setup_control(ctx, st, g, t)
            } else if pm.q_wait_pc <= pc <= pm.q_wait_pc + 2 {
                lemma_tc_initial_wait(ctx, st, g, t)
            } else {
                lemma_setup_register(ctx, st, g, t)
            };
            assert(tc_step_env(ctx).step_single(st, next, t));
        }
    }
}

} // verus!
