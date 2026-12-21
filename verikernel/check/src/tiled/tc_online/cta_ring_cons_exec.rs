//! Pure register and branch steps in the consumer wait band.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_arrive::*;
use super::cta_ring_cons::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(20)]
pub(super) proof fn lemma_cons_bar_addresses(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let wpc = ctx.plan.pcs.wait_full_pc as int;
            wpc <= pc < wpc + 3
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_s1_ok);
    hide(tc_th_loop_scaled_ok);
    hide(tc_th_loop_s2_ok);
    hide(persist_r_ids);
    hide(tc_ring_kept);
    hide(spec_state_reg_counts_match);
    hide(spec_state_well_formed);
    hide(tc_ring_unique);

    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);

    lemma_ring_cons_plan(ctx);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let wpc = ctx.plan.pcs.wait_full_pc as int;
    let pc = pre.threads[t].pc as int;
    let it = g.th[t].iter;
    let cs = tc_c_slot(stages, it);
    lemma_ring_addresses(ctx, cs);
    if pc == wpc {
        assert(spec_current_r(pre.threads[t], ctx.plan.regs.c_slot) == Ok(cs as int));
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[0], (cs as int) * 8);
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else if pc == wpc + 1 {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[15], ctx.empty_bar_addr(cs));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[0], ctx.full_bar_addr(cs));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;

    }
}

#[verifier::rlimit(15)]
pub(super) proof fn lemma_cons_retry(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let wpc = ctx.plan.pcs.wait_full_pc as int;
            pc == wpc + 3 || pc == wpc + 5
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        post.threads[t].pc == pre.threads[t].pc + 1 || (pre.threads[t].pc
            == ctx.plan.pcs.wait_full_pc + 5 && post.threads[t].pc == ctx.plan.pcs.wait_full_pc + 3
            && spec_current_p(pre.threads[t], ctx.plan.lp.loop_p) == Ok(false)),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_ring_cons_plan(ctx);
    let geo = ctx.geo();
    let stages = geo.stages as nat;
    let wpc = ctx.plan.pcs.wait_full_pc as int;
    let pc = pre.threads[t].pc as int;
    let it = g.th[t].iter;
    let cs = tc_c_slot(stages, it);
    let ce = it / stages;
    let env = tc_step_env(ctx);
    lemma_laps_next(stages, it, cs);
    assert(tc_consumer_slot(ctx, pre, g, t, cs)) by {
        reveal(tc_ring_local_inv);
    }
    if pc == wpc + 3 {
        return lemma_exec_label(env, pre, t);
    }
    {
        let waited = g.th[t].slot_laps[cs as int] == ce + 1;
        lemma_branch_non_controlling(ctx, wpc + 5, wpc + 3, CollectiveScope::Block);
        lemma_branch_non_controlling(ctx, wpc + 5, wpc + 3, CollectiveScope::Warp);
        lemma_branch_non_controlling(ctx, wpc + 5, wpc + 3, CollectiveScope::Warpgroup);
        let p_det = lemma_exec_branch_if(env, pre, t, (wpc + 3) as nat, waited);
        return p_det;
    }
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_cons_tile_addresses(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let wpc = ctx.plan.pcs.wait_full_pc as int;
            wpc + 6 <= pc < wpc + 9
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_s1_ok);
    hide(tc_th_loop_scaled_ok);
    hide(tc_th_loop_s2_ok);
    hide(persist_r_ids);
    hide(tc_ring_kept);
    hide(spec_state_well_formed);
    hide(spec_state_reg_counts_match);
    hide(tc_ring_unique);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);

    lemma_ring_cons_plan(ctx);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let wpc = ctx.plan.pcs.wait_full_pc as int;
    let pc = pre.threads[t].pc as int;
    let ck_r = match geo.backend {
        TcBackend::Wgmma => lp.lsc@[2],
        TcBackend::MmaSync => lp.lsc@[13],
    };
    let it = g.th[t].iter;
    let cs = tc_c_slot(stages, it);
    lemma_ring_addresses(ctx, cs);
    lemma_laps_next(stages, it, cs);
    assert(tc_consumer_slot(ctx, pre, g, t, cs)) by {
        reveal(tc_ring_local_inv);
    }
    if pc >= wpc + 6 {
        assert(tc_bar_slot_ok(ctx, pre, g, cs)) by {
            reveal(tc_inv_barriers);
        }
        let sit = g.slots[cs as int]->Readable_iter;
        lemma_fundamental_div_mod(it as int, stages as int);
        lemma_fundamental_div_mod(sit as int, stages as int);
        assert(sit == it);
    }
    if pc == wpc + 6 {
        let r_base = ctx.arena_base() + (geo.kv_ring_off as int);
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[1], r_base);
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else if pc == wpc + 7 {
        let p_det = lemma_address_write(ctx, pre, g, t, ck_r, ctx.k_slot_addr(cs, 0));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[14], ctx.v_slot_addr(cs, 0));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    }
}

} // verus!
