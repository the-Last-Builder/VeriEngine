//! Consumer and producer wrap, parity and slot register updates.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_adv::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(30)]
pub(super) proof fn lemma_adv_cons(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.advance_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
        ctx.plan.pcs.advance_pc + 0 <= pre.threads[t].pc < ctx.plan.pcs.advance_pc + 5,
    ensures
        tc_ring_unique(ctx, pre, post, t),
        cta_nonbranch_frame(pre, post, t),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].mem == pre.threads[t].mem,
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
        ({
            let latch = pre.threads[t].pc == (ctx.plan.pcs.loop_latch_pc + 1) as nat;
            let g2 = if latch {
                TcCtaGhost {
                    th: g.th.update(t, TcThreadGhost { iter: g.th[t].iter + 1, ..g.th[t] }),
                    ..g
                }
            } else {
                g
            };
            &&& post.threads[t].pc == (if latch {
                ctx.plan.pcs.loop_hdr_pc as nat
            } else {
                pre.threads[t].pc + 1
            })
            &&& tc_ring_registers(ctx, post, g2, t) && tc_ring_kept(ctx, pre, post, t)
                && tc_ring_scratch_ok(ctx, post, g2, t)
        }),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_ring_adv_plan(ctx);
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let pc = pre.threads[t].pc as int;
    let apc = pcs.advance_pc as int;
    let it = g.th[t].iter;
    let cs0 = tc_c_slot(stages, it);
    let cp0 = tc_c_par(stages, it);
    lemma_slot_par_step(stages, it);
    let env = tc_step_env(ctx);
    if pc == apc {
        let p_det = lemma_exec_u32_alu(env, pre, t, lp.lsc@[0], ((cs0 + 1) as int) % 4294967296);
        lemma_small_mod((cs0 + 1) as nat, 4294967296nat);
        return p_det;
    } else if pc == apc + 1 {
        let p_det = lemma_exec_setp_u32(env, pre, t, lp.loop_p, cs0 + 1 == stages);
        return p_det;
    } else if pc == apc + 2 {
        let fl: int = if cp0 == 0 {
            1
        } else {
            0
        };
        assert(spec_xor_b32(0, 1) == 1 && spec_xor_b32(1, 1) == 0) by (compute_only);
        let p_det = lemma_exec_u32_alu(env, pre, t, lp.lsc@[1], fl);
        return p_det;
    } else if pc == apc + 3 {
        let p_det = lemma_exec_u32_alu(env, pre, t, regs.c_par, tc_c_par(stages, it + 1) as int);
        return p_det;
    } else {
        let p_det = lemma_exec_u32_alu(env, pre, t, regs.c_slot, tc_c_slot(stages, it + 1) as int);
        return p_det;
    }
}

proof fn lemma_prod_step(n: nat, it: nat)
    requires
        n >= 2,
    ensures
        tc_p_slot(n, it) < n,
        tc_p_par(n, it) <= 1,
        tc_p_slot(n, it + 1) == (if tc_p_slot(n, it) + 1 == n {
            0nat
        } else {
            tc_p_slot(n, it) + 1
        }),
        tc_p_par(n, it + 1) == (if tc_p_slot(n, it) + 1 == n {
            if tc_p_par(n, it) == 0 {
                1nat
            } else {
                0nat
            }
        } else {
            tc_p_par(n, it)
        }),
{
    lemma_slot_par_step(n, (it + n - 1) as nat);
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_adv_prod(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.advance_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
        ctx.plan.pcs.advance_pc + 5 <= pre.threads[t].pc < ctx.plan.pcs.advance_pc + 10,
    ensures
        tc_ring_unique(ctx, pre, post, t),
        cta_nonbranch_frame(pre, post, t),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].mem == pre.threads[t].mem,
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
        ({
            let latch = pre.threads[t].pc == (ctx.plan.pcs.loop_latch_pc + 1) as nat;
            let g2 = if latch {
                TcCtaGhost {
                    th: g.th.update(t, TcThreadGhost { iter: g.th[t].iter + 1, ..g.th[t] }),
                    ..g
                }
            } else {
                g
            };
            &&& post.threads[t].pc == (if latch {
                ctx.plan.pcs.loop_hdr_pc as nat
            } else {
                pre.threads[t].pc + 1
            })
            &&& tc_ring_registers(ctx, post, g2, t) && tc_ring_kept(ctx, pre, post, t)
                && tc_ring_scratch_ok(ctx, post, g2, t)
        }),
{
    hide(tc_p_slot);
    hide(tc_p_par);
    hide(tc_c_slot);
    hide(tc_c_par);
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_ring_adv_plan(ctx);
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let pc = pre.threads[t].pc as int;
    let apc = pcs.advance_pc as int;
    let it = g.th[t].iter;
    let ps0 = tc_p_slot(stages, it);
    let pp0 = tc_p_par(stages, it);
    lemma_prod_step(stages, it);
    let env = tc_step_env(ctx);
    if pc == apc + 5 {
        let p_det = lemma_exec_u32_alu(env, pre, t, lp.lsc@[0], ((ps0 + 1) as int) % 4294967296);
        lemma_small_mod((ps0 + 1) as nat, 4294967296nat);
        return p_det;
    } else if pc == apc + 6 {
        let p_det = lemma_exec_setp_u32(env, pre, t, lp.loop_p, ps0 + 1 == stages);
        return p_det;
    } else if pc == apc + 7 {
        let fl: int = if pp0 == 0 {
            1
        } else {
            0
        };
        assert(spec_xor_b32(0, 1) == 1 && spec_xor_b32(1, 1) == 0) by (compute_only);
        let p_det = lemma_exec_u32_alu(env, pre, t, lp.lsc@[1], fl);
        return p_det;
    } else if pc == apc + 8 {
        let p_det = lemma_exec_u32_alu(env, pre, t, regs.p_par, tc_p_par(stages, it + 1) as int);
        return p_det;
    } else {
        let p_det = lemma_exec_u32_alu(env, pre, t, regs.p_slot, tc_p_slot(stages, it + 1) as int);
        return p_det;
    }
}

} // verus!
