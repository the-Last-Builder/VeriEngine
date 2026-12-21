//! Pure register and branch steps in the producer prefetch band.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_pref::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_kv::*;
use super::cta_tma_q::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(15)]
pub(super) proof fn lemma_pref_guard(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let bpc = ctx.plan.pcs.loop_body_pc as int;
            bpc <= pc < bpc + 3
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        ({
            let b = ctx.plan.pcs.loop_body_pc as nat;
            let pc = pre.threads[t].pc;
            let k = (g.th[t].iter + ctx.geo().stages - 1) as nat;
            post.threads[t].pc == if pc == b + 1 && t != 0 {
                ctx.plan.lp.pref_if_end as nat
            } else if pc == b + 2 && k >= ctx.num_iters() {
                ctx.plan.lp.pref_inner_end as nat
            } else {
                pc + 1
            }
        }),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_ring_pref_plan(ctx);
    lemma_ring_pref_non_collective(ctx);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let bpc = ctx.plan.pcs.loop_body_pc as int;
    let pc = pre.threads[t].pc as int;
    let it = g.th[t].iter;
    let p_iter = (it + stages - 1) as nat;
    let env = tc_step_env(ctx);
    if pc == bpc {
        lemma_prefetch_bound(ctx, p_iter as int);
        let p_det = lemma_exec_setp_u32(env, pre, t, lp.loop_p, p_iter < ctx.num_iters());
        return p_det;
    } else if pc == bpc + 1 {
        lemma_branch_non_controlling(ctx, bpc + 1, lp.pref_if_end as int, CollectiveScope::Block);
        lemma_branch_non_controlling(ctx, bpc + 1, lp.pref_if_end as int, CollectiveScope::Warp);
        lemma_branch_non_controlling(
            ctx,
            bpc + 1,
            lp.pref_if_end as int,
            CollectiveScope::Warpgroup,
        );
        let p_det = lemma_exec_branch_if(env, pre, t, lp.pref_if_end as nat, t == 0);
        return p_det;
    } else {
        lemma_branch_non_controlling(
            ctx,
            bpc + 2,
            lp.pref_inner_end as int,
            CollectiveScope::Block,
        );
        lemma_branch_non_controlling(ctx, bpc + 2, lp.pref_inner_end as int, CollectiveScope::Warp);
        lemma_branch_non_controlling(
            ctx,
            bpc + 2,
            lp.pref_inner_end as int,
            CollectiveScope::Warpgroup,
        );
        let p_det = lemma_exec_branch_if(
            env,
            pre,
            t,
            lp.pref_inner_end as nat,
            p_iter < ctx.num_iters(),
        );
        return p_det;
    }
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_pref_bar_addresses(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let bpc = ctx.plan.pcs.loop_body_pc as int;
            bpc + 3 <= pc < bpc + 6
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_s1_ok);
    hide(tc_th_loop_scaled_ok);
    hide(tc_th_loop_s2_ok);
    hide(tc_ring_kept);
    hide(spec_state_well_formed);
    hide(spec_state_reg_counts_match);
    hide(tc_ring_unique);
    hide(tc_address_dst);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);

    lemma_pref_addr_plan(ctx);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let bpc = ctx.plan.pcs.loop_body_pc as int;
    let pc = pre.threads[t].pc as int;
    let it = g.th[t].iter;
    let p_iter = (it + stages - 1) as nat;
    let ps = tc_c_slot(stages, p_iter);
    assert(t == 0);
    lemma_ring_addresses(ctx, ps);
    if pc == bpc + 3 {
        assert(spec_current_r(pre.threads[t], ctx.plan.regs.p_slot) == Ok(ps as int));
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[0], (ps as int) * 8);
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else if pc == bpc + 4 {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[1], ctx.empty_bar_addr(ps));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[0], ctx.full_bar_addr(ps));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    }
}

proof fn lemma_pref_retry_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let b = ctx.plan.pcs.loop_body_pc as int;
            let lp = &ctx.plan.lp;
            let lines = ctx.lines();
            &&& lines[lp.pref_if_end as int] is Label
            &&& lines[lp.pref_inner_end as int] is Label
            &&& lines[b + 6] is Label
            &&& lines[b + 8] == (FlatPtxLine::BranchIf {
                pred: lp.loop_p,
                negated: true,
                target_label: lines[b + 6]->Label_id,
            })
        }),
{
    hide(persist_r_ids);
    lemma_ring_pref_plan(ctx);
}

#[verifier::rlimit(25)]
pub(super) proof fn lemma_pref_retry(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let bpc = ctx.plan.pcs.loop_body_pc as int;
            pc == bpc + 6 || pc == ctx.plan.lp.pref_inner_end as int || pc
                == ctx.plan.lp.pref_if_end as int || pc == bpc + 8
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        ({
            let b = ctx.plan.pcs.loop_body_pc as nat;
            let pc = pre.threads[t].pc;
            post.threads[t].pc == if pc == b + 8 && spec_current_p(
                pre.threads[t],
                ctx.plan.lp.loop_p,
            ) == Ok(false) {
                b + 6
            } else {
                pc + 1
            }
        }),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_pref_retry_plan(ctx);
    let lp = &ctx.plan.lp;
    let bpc = ctx.plan.pcs.loop_body_pc as int;
    let pc = pre.threads[t].pc as int;
    let env = tc_step_env(ctx);
    if pc == bpc + 6 || pc == lp.pref_inner_end as int || pc == lp.pref_if_end as int {
        let p_det = lemma_exec_label(env, pre, t);
        return p_det;
    } else {
        assert(t == 0 && pc == bpc + 8);
        let bit = spec_current_p(pre.threads[0], lp.loop_p)->Ok_0;
        lemma_branch_non_controlling(ctx, bpc + 8, bpc + 6, CollectiveScope::Block);
        lemma_branch_non_controlling(ctx, bpc + 8, bpc + 6, CollectiveScope::Warp);
        lemma_branch_non_controlling(ctx, bpc + 8, bpc + 6, CollectiveScope::Warpgroup);
        let p_det = lemma_exec_branch_if(env, pre, 0, (bpc + 6) as nat, bit);
        return p_det;
    }
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_pref_tile_addresses(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ({
            let pc = pre.threads[t].pc as int;
            let bpc = ctx.plan.pcs.loop_body_pc as int;
            bpc + 9 <= pc < bpc + 12
        }),
    ensures
        tc_ring_reg_step(ctx, pre, post, g, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_s1_ok);
    hide(tc_th_loop_scaled_ok);
    hide(tc_th_loop_s2_ok);
    hide(tc_ring_kept);
    hide(spec_state_well_formed);
    hide(spec_state_reg_counts_match);
    hide(tc_ring_unique);
    hide(tc_address_dst);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);

    lemma_pref_addr_plan(ctx);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let bpc = ctx.plan.pcs.loop_body_pc as int;
    let pc = pre.threads[t].pc as int;
    let it = g.th[t].iter;
    let p_iter = (it + stages - 1) as nat;
    let ps = tc_c_slot(stages, p_iter);
    assert(t == 0);
    lemma_ring_addresses(ctx, ps);
    if pc == bpc + 9 {
        let r_base = ctx.arena_base() + (geo.kv_ring_off as int);
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[2], r_base);
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else if pc == bpc + 10 {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[3], ctx.k_slot_addr(ps, 0));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    } else {
        let p_det = lemma_address_write(ctx, pre, g, t, lp.lsc@[4], ctx.v_slot_addr(ps, 0));
        assert(tc_ring_scratch_ok(ctx, p_det, g, t));
        assert(tc_th_loop_ok(ctx, p_det, g, t));
        return p_det;
    }
}

} // verus!
