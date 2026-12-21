//! Prologue Q-wait spin loop (`q_wait_pc .. q_wait_pc + 3`) and top-level
//! prologue step dispatcher (`0 <= pc < loop_hdr_pc`).
use super::cta_ctx::*;
use super::cta_drain_effect::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_bar::*;
use super::cta_prologue_bar0::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_kv::*;
use super::cta_prologue_prefetch::*;
use super::cta_prologue_q::*;
use super::cta_prologue_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_exec::*;
use super::cta_tma_wait::*;
use super::plan_extract::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use crate::model_proofs::operational_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{placement, CmpOp};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// Extract the hazard check shared by ordinary and asynchronous instructions.
pub(super) proof fn lemma_step_local(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int)
    requires
        tc_step_env(ctx).step_single(pre, post, t),
        0 <= t < pre.threads.len(),
    ensures
        ({
            let line = ctx.lines()[pre.threads[t].pc as int];
            line is Inst ==> wgmma_reg_hazard_free(pre.pending_wgmmas, t, line->Inst_inst)
        }),
{
    reveal(cta_step_single_thread);
}

/// Outside the initialization and issue intervals, leader scratch depends only on progress.
pub(super) proof fn lemma_scratch_control(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_prologue_scratch_inv(ctx, pre, g),
        g2.th[0].iter == g.th[0].iter,
        g2.q_phase == g.q_phase,
        g2.slots == g.slots,
        g2.vt == g.vt,
        ({
            let pc = pre.threads[0].pc as int;
            let next = post.threads[0].pc as int;
            let pm = &ctx.pm;
            if post.threads[0] == pre.threads[0] {
                forall|a: int|
                    barrier_visible_to(pre, 0, a) ==> #[trigger] barrier_visible_to(post, 0, a)
            } else {
                (pc < pm.init_if_pc as int && next == pc + 1) || ((pm.bar0_pc as int) < pc
                    <= pm.load_if_pc as int && next == pc + 1) || (pm.q_wait_pc as int - 1 <= pc
                    < pm.loop_hdr_pc as int && pm.q_wait_pc as int <= next <= pm.loop_hdr_pc as int)
            }
        }),
    ensures
        tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    super::cta_prologue_prefetch::lemma_prefetch_layout(ctx);
    reveal(tc_prologue_scratch_inv);
}

/// Preservation of Q-barrier wait spin loop (`q_wait_pc`, `q_wait_pc + 1`, `q_wait_pc + 2`).
pub proof fn lemma_prologue_q_wait_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        forall|u: int, si: nat|
            0 <= u < ctx.n_threads() && si < ctx.geo().stages && g.slots[si as int] is Filling ==> (
            #[trigger] g.th[u].slot_laps[si as int]) <= g.slots[si as int]->Filling_ep,
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        ctx.pm.q_wait_pc as nat <= pre.threads[t].pc < (ctx.pm.q_wait_pc + 3) as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, t),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_q_bar_span(ctx);
    lemma_wait_before_loop(ctx);
    lemma_load_block_plan(ctx);
    let qw = ctx.pm.q_wait_pc as int;
    let pc = pre.threads[t].pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p) && g.th[t].s1_dots.len()
        == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
        && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len()
        == ctx.geo().s_reg_count() && g.th[t].o_acc.len() == ctx.geo().o_reg_count()
        && g.th[t].o_tile.len() == ctx.geo().o_reg_count() && g.th[t].o_norm_f32.len()
        == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    assert(barrier_visible_to(pre, t, ctx.q_bar_addr()) && !(g.q_phase is Uninit) && (
    !g.th[t].q_waited ==> !pre.consumer_cursor[t].dom().contains(ctx.q_bar_addr()))) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_thread_ok(ctx, pre, g, t));
    }
    lemma_step_local(ctx, pre, post, t);
    assert(pre.barriers[ctx.q_bar_addr()].generation <= 1) by {
        reveal(tc_inv_barriers);
    }
    let env = tc_step_env(ctx);
    if pc == qw {
        let p_det = lemma_exec_label(env, pre, t);
        assert(post == p_det);
        lemma_prologue_single_frame(ctx, pre, post, g, g, t);
        lemma_load_threads_preserve(ctx, pre, post, g, g, t);
        lemma_scratch_control(ctx, pre, post, g, g);
        g
    } else if pc == qw + 1 {
        let (p0, p1) = lemma_exec_mbar_wait(env, pre, t, ctx.q_bar_addr(), 0);
        let ready = post == p1 && phase::parity_passes(pre.barriers[ctx.q_bar_addr()], 0);
        let g2 = lemma_q_wait_preserves(ctx, pre, post, g, t, ready);
        lemma_load_threads_preserve(ctx, pre, post, g, g2, t);
        assert(post.barriers.dom() =~= pre.barriers.dom());
        lemma_scratch_control(ctx, pre, post, g, g2);
        g2
    } else {
        let cond = g.th[t].q_waited;
        lemma_branch_non_controlling(ctx, qw + 2, qw, CollectiveScope::Block);
        lemma_branch_non_controlling(ctx, qw + 2, qw, CollectiveScope::Warp);
        lemma_branch_non_controlling(ctx, qw + 2, qw, CollectiveScope::Warpgroup);
        let p_det = lemma_exec_branch_if(env, pre, t, qw as nat, cond);
        assert(post == p_det);
        assert forall|u: int| 0 <= u < ctx.n_threads() && u != t implies (
        #[trigger] post.threads[u]) == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] by {
            assert(p_det.threads[u] == pre.threads[u]);
        }
        lemma_prologue_single_frame(ctx, pre, post, g, g, t);
        lemma_load_threads_preserve(ctx, pre, post, g, g, t);
        lemma_scratch_control(ctx, pre, post, g, g);
        g
    }
}

/// A successful symbolic instruction has already passed the register hazard check.
#[verifier::rlimit(50)]
proof fn lemma_prologue_register_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_prologue_scratch_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        ({
            let pc = pre.threads[t].pc as int;
            let pm = &ctx.pm;
            (0 <= pc < pm.init_if_pc as int) || (pm.bar0_pc as int + 1 <= pc < pm.load_if_pc as int)
                || (pm.q_wait_pc as int + 3 <= pc < pm.loop_hdr_pc as int)
        }),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, t),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    let pm = &ctx.pm;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p) && g.th[t].slot_laps.len()
        == ctx.geo().stages as nat && g.th[t].empty_laps.len() == ctx.geo().stages as nat
        && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len()
        == ctx.geo().s_reg_count() && g.th[t].p_f32.len() == ctx.geo().s_reg_count()
        && g.th[t].p_bf16.len() == ctx.geo().s_reg_count() && g.th[t].o_acc.len()
        == ctx.geo().o_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len()
        == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    let pc = pre.threads[t].pc as int;
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    let (seg_lo, seg_hi, sf_base) = lemma_prologue_sf_at_seg(ctx, pc);
    assert(tc_sym_run_spec(ctx.geo(), ctx.lines(), seg_lo, seg_hi, sf_base) is Some) by {
        reveal(tc_prologue_valid);
        reveal(tc_prologue_sf_at);
    }
    lemma_step_local(ctx, pre, post, t);
    let (sf_pc, sf_nx) = lemma_tc_sym_run_step(ctx.geo(), ctx.lines(), seg_lo, pc, seg_hi, sf_base);
    let p_det = lemma_tc_sym_step_sound(ctx, pre, t, sf_pc, sf_nx);
    assert(post == p_det);
    assert(spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    ) && post.threads[t].mem == pre.threads[t].mem) by {
        reveal(cta_step_single_thread);
        lemma_step_result_well_formed(ctx.lines(), ctx.members()[t], pre.threads[t]);
    }
    let g2 = if pc + 1 == pm.loop_hdr_pc as int {
        assert(tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf_nx)) by {
            reveal(tc_prologue_valid);
            reveal(tc_prologue_sf_at);
        }
        lemma_prologue_single_frame(ctx, pre, post, g, g, t);
        let gt_loop = lemma_prologue_to_loop(ctx, post, g, t, sf_nx);
        TcCtaGhost { th: g.th.update(t, gt_loop), ..g }
    } else {
        g
    };
    lemma_prologue_single_frame(ctx, pre, post, g, g2, t);
    lemma_scratch_control(ctx, pre, post, g, g2);
    lemma_prologue_loop_pcs(ctx);
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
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
    g2
}

/// Top-level single-thread prologue dispatcher (`0 <= pre.threads[t].pc < loop_hdr_pc`).
pub proof fn lemma_prologue_step_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        forall|u: int, si: nat|
            0 <= u < ctx.n_threads() && si < ctx.geo().stages && g.slots[si as int] is Filling ==> (
            #[trigger] g.th[u].slot_laps[si as int]) <= g.slots[si as int]->Filling_ep,
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        pre.threads[t].pc < ctx.pm.loop_hdr_pc as nat,
        pre.threads[t].pc != ctx.pm.bar0_pc as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, t),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    let pm = &ctx.pm;
    let pc = pre.threads[t].pc as int;
    if pc < pm.init_if_pc as int || (pm.bar0_pc as int + 1 <= pc < pm.load_if_pc as int)
        || pm.q_wait_pc as int + 3 <= pc {
        lemma_prologue_register_step(ctx, pre, post, g, t)
    } else if pc < pm.bar0_pc as int {
        lemma_prologue_init_step(ctx, pre, post, g, t)
    } else if pc == pm.load_if_pc as int || pc == pm.q_wait_pc as int - 1 {
        lemma_prologue_load_if_or_end(ctx, pre, post, g, t);
        g
    } else if pc <= pm.q_load_end_pc as int {
        assert(t == 0) by {
            reveal(tc_inv_threads);
            assert(tc_th_prologue_ok(ctx, pre, g, t));
        }
        lemma_prologue_q_step(ctx, pre, post, g)
    } else if pc < pm.q_wait_pc as int - 1 {
        assert(t == 0) by {
            reveal(tc_inv_threads);
            assert(tc_th_prologue_ok(ctx, pre, g, t));
        }
        lemma_prologue_kv_step(ctx, pre, post, g)
    } else {
        lemma_prologue_q_wait_step(ctx, pre, post, g, t)
    }
}

pub(super) proof fn lemma_q_bar_span(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region)->Some_0.bytes >= 8,
{
    lemma_qbar_binding(ctx);
    let id = ctx.geo().q_bar_region;
    let ds = ctx.l.shared_regions@;
    assert(region_ok(&ctx.l, id, 8, 8)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    let i = choose|i: int| #[trigger]
        placement::names(ds, id, i) && placement::region_bytes(&ctx.l, ds[i]) >= 8
            && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    reveal(TcCtaCtx::wf);
    reveal(async_service_configured);
    reveal(placement::general_shared);
    lemma_unique_region_idx(&ctx.l, id, i);
}

/// The induction register must be initialized after the wait.
pub(super) proof fn lemma_wait_before_loop(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.pm.q_wait_pc + 3 < ctx.pm.loop_hdr_pc,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    if ctx.pm.q_wait_pc + 3 == ctx.pm.loop_hdr_pc {
        let regs = &ctx.plan.regs;
        let sf = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
        let kept = tc_sym_retain_persist(ctx.geo(), regs, sf);
        assert(tc_loop_entry_regs_ok(ctx.geo(), regs, kept)) by {
            reveal(tc_prologue_valid);
            reveal(tc_prologue_sf_at);
            assert(tc_sym_run_spec(
                ctx.geo(),
                ctx.lines(),
                ctx.pm.loop_hdr_pc as int,
                ctx.pm.loop_hdr_pc as int,
                kept,
            ) == Some(kept));
        }
        reveal(tc_regs_disjoint);
        reveal(tc_loop_entry_regs_ok);
        reveal(tc_sym_retain_persist);
        assert(loop_state_r_ids(regs).contains(regs.kv_j.id));
        assert(!persist_r_ids(regs).contains(regs.kv_j.id));
    }
}

/// The guard skips exactly the prefetch slots beyond the iteration limit.
#[verifier::rlimit(25)]
pub(super) proof fn lemma_prefetch_control(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    s: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        0 <= s < ctx.geo().stages - 1,
        ({
            let pc = pre.threads[0].pc as int;
            let spc = ctx.pm.kv_pref_pcs@[s] as int;
            pc == spc + 1 || pc == spc + 2 || pc == ctx.pm.kv_pref_ends@[s]
        }),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        post.threads[0].pc <= ctx.pm.q_wait_pc,
        tc_cta_inv(ctx, post, g) && tc_prologue_scratch_inv(ctx, post, g),
{
    hide(persist_r_ids);
    hide(tma_load_4d_at);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prefetch_inst(ctx, s);
    lemma_prefetch_scope(ctx, s);
    lemma_prefetch_layout(ctx);
    lemma_kv_pref_regs_plan(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    super::cta_prologue_slot::lemma_issue_thread(ctx, pre, g);
    super::cta_prologue_slot::lemma_prefetch_input(ctx, pre, g, s);
    lemma_cta_ctx_coords(ctx);
    let geo = ctx.geo();
    let pm = &ctx.pm;
    let spc = pm.kv_pref_pcs@[s] as int;
    let epc = pm.kv_pref_ends@[s] as int;
    let pc = pre.threads[0].pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == geo.stages as nat && spec_state_well_formed(pre.threads[0])
        && spec_state_reg_counts_match(pre.threads[0], &ctx.p) && g.th[0].s1_dots.len()
        == geo.s_reg_count() && g.th[0].s_scaled.len() == geo.s_reg_count() && g.th[0].p_f32.len()
        == geo.s_reg_count() && g.th[0].p_bf16.len() == geo.s_reg_count() && g.th[0].o_acc.len()
        == geo.o_reg_count() && g.th[0].o_tile.len() == geo.o_reg_count()
        && g.th[0].o_norm_f32.len() == geo.o_reg_count() && g.th[0].o_out_bf16.len()
        == geo.o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    assert(ctx.lines()[spc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: pm.top_p,
            op: CmpOp::Lt,
            lhs_r: pm.pref_j_r,
            rhs_u32: U32Operand::Reg { reg: ctx.plan.regs.kv_limit },
        },
    }) && if_block_bounds(ctx.lines(), spc + 2, epc, pm.top_p)) by {
        assert(kv_pref_slot_valid(ctx.lines(), geo, &ctx.plan.regs, pm, s as u32, spc, epc));
        reveal(kv_pref_slot_valid);
    }

    lemma_step_local(ctx, pre, post, 0);
    let env = tc_step_env(ctx);
    if pc == epc {
        let p_det = lemma_exec_label(env, pre, 0);
        assert(post == p_det);
    } else if pc == spc + 2 {
        let cond = s * (geo.bc as int) < ctx.kv_limit();
        super::cta_tma_tiles::lemma_prefetch_bound(ctx, s);
        lemma_branch_non_controlling(ctx, spc + 2, epc, CollectiveScope::Block);
        lemma_branch_non_controlling(ctx, spc + 2, epc, CollectiveScope::Warp);
        lemma_branch_non_controlling(ctx, spc + 2, epc, CollectiveScope::Warpgroup);
        let p_det = lemma_exec_branch_if(env, pre, 0, epc as nat, cond);
        assert(post == p_det);
    } else {
        let p_det = lemma_exec_setp_u32(
            env,
            pre,
            0,
            pm.top_p,
            s * (geo.bc as int) < ctx.kv_limit(),
        );
        assert(post == p_det);
    }
    lemma_prologue_single_frame(ctx, pre, post, g, g, 0);
    lemma_load_threads_preserve(ctx, pre, post, g, g, 0);
    super::cta_prologue_slot::lemma_prefetch_scratch(ctx, pre, post, g, g, s);
}

} // verus!
