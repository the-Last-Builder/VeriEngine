//! Retry, leader election and join in the store epilogue.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_geom::WgCvtCtx;
use super::matrix_inputs::*;
use super::mbar_model::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(40)]
proof fn lemma_epi_control_info(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g {
            wait_label_pc,
            wait_bra_pc,
            leader_bra_pc,
            skip_label_pc,
            ..
        } && (pre.threads[t].pc == wait_label_pc as nat || pre.threads[t].pc == wait_bra_pc as nat
            || pre.threads[t].pc == leader_bra_pc as nat || pre.threads[t].pc
            == skip_label_pc as nat),
    ensures
        ({
            let pc = pre.threads[t].pc as int;
            let wait_label_pc = plan.epilogue->TmaStoreS2g_wait_label_pc;
            let wait_pc = plan.epilogue->TmaStoreS2g_wait_pc;
            let wait_bra_pc = plan.epilogue->TmaStoreS2g_wait_bra_pc;
            let leader_bra_pc = plan.epilogue->TmaStoreS2g_leader_bra_pc;
            let skip_label_pc = plan.epilogue->TmaStoreS2g_skip_label_pc;
            let s2g_pc = plan.epilogue->TmaStoreS2g_s2g_pc;
            match ctx.lines()[pc] {
                FlatPtxLine::Label { .. } => (pc == wait_label_pc as int && plan.sym_at@[pc + 1]
                    == plan.sym_at@[pc]) || (pc == skip_label_pc as int && pc + 1
                    == plan.pcs.done_label_pc as int),
                FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
                    < pre.threads[t].p.len() && pre.threads[t].p[pred.id as int] is Some && ((pc
                    == wait_bra_pc as int && pred == wg_wait_pred(ctx.lines(), wait_pc)
                    && spec_find_label(ctx.lines(), target_label) == Some(wait_label_pc as nat)
                    && wg_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[wait_label_pc as int])
                    && plan.sym_at@[pc + 1] == plan.sym_at@[pc] && !branch_controls_scope(
                    ctx.lines(),
                    pc,
                    CollectiveScope::Block,
                ) && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warp)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warpgroup)) || (pc
                    == leader_bra_pc as int && plan.sym_at@[pc].p[pred.id as int]
                    == WgSymPred::IsConsLeader && pre.threads[t].p[pred.id as int] == Some(t == 128)
                    && spec_find_label(ctx.lines(), target_label) == Some(skip_label_pc as nat)
                    && plan.sym_at@[s2g_pc as int] == plan.sym_at@[pc]
                    && plan.sym_at@[skip_label_pc as int] == plan.sym_at@[pc]
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Block)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warp)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warpgroup))),
                _ => false,
            }
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let pc = pre.threads[t].pc as int;
    let (
        epi_bar_region,
        epi_off,
        epi_bytes,
        wait_label_pc,
        wait_pc,
        wait_bra_pc,
        leader_bra_pc,
        s2g_pc,
        skip_label_pc,
    ) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            wait_label_pc,
            wait_pc,
            wait_bra_pc,
            leader_bra_pc,
            s2g_pc,
            skip_label_pc,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            wait_label_pc,
            wait_pc,
            wait_bra_pc,
            leader_bra_pc,
            s2g_pc,
            skip_label_pc,
        ),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize),
    };
    lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
    lemma_wg_c_param_in_dom(ctx, plan, t);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t]))
        by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_cons_inv);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
    }
    assert(match ctx.lines()[pc] {
        FlatPtxLine::Label { .. } => (pc == wait_label_pc as int && plan.sym_at@[pc + 1]
            == plan.sym_at@[pc]) || (pc == skip_label_pc as int && pc + 1
            == plan.pcs.done_label_pc as int),
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < pre.threads[t].p.len() && pre.threads[t].p[pred.id as int] is Some && ((pc
            == wait_bra_pc as int && pred == wg_wait_pred(ctx.lines(), wait_pc) && spec_find_label(
            ctx.lines(),
            target_label,
        ) == Some(wait_label_pc as nat) && wg_sym_subsumes(
            plan.sym_at@[pc],
            plan.sym_at@[wait_label_pc as int],
        ) && plan.sym_at@[pc + 1] == plan.sym_at@[pc] && !branch_controls_scope(
            ctx.lines(),
            pc,
            CollectiveScope::Block,
        ) && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warp)
            && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warpgroup)) || (pc
            == leader_bra_pc as int && plan.sym_at@[pc].p[pred.id as int] == WgSymPred::IsConsLeader
            && pre.threads[t].p[pred.id as int] == Some(t == 128) && spec_find_label(
            ctx.lines(),
            target_label,
        ) == Some(skip_label_pc as nat) && plan.sym_at@[s2g_pc as int] == plan.sym_at@[pc]
            && plan.sym_at@[skip_label_pc as int] == plan.sym_at@[pc] && !branch_controls_scope(
            ctx.lines(),
            pc,
            CollectiveScope::Block,
        ) && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warp)
            && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warpgroup))),
        _ => false,
    }) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
        if let FlatPtxLine::BranchIf { pred, .. } = ctx.lines()[pc] {
            let env = wg_eval_env(ctx, plan, t, lay.trips());
            if pc == leader_bra_pc {
                assert(plan.sym_at@[pc].p[pred.id as int].eval(env) == Some(t == 128));
                assert(pre.threads[t].p[pred.id as int] == Some(t == 128));
            } else {
                assert(pc == wait_bra_pc);
                assert(pre.threads[t].p[pred.id as int] is Some);
            }
        }
        if pc == wait_bra_pc as int {
            assert(verikernel_model::satisfaction::guards::join(ctx.lines(), pc) == pc);
        }
    }
}

/// Existence, determinism, and `wg_cta_inv` preservation for `TmaStoreS2g` control-flow PCs:
/// `wait_label_pc`, `wait_bra_pc`, `leader_bra_pc`, and `skip_label_pc`.
#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_tma_ctrl_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g {
            wait_label_pc,
            wait_bra_pc,
            leader_bra_pc,
            skip_label_pc,
            ..
        } && (pre.threads[t].pc == wait_label_pc as nat || pre.threads[t].pc == wait_bra_pc as nat
            || pre.threads[t].pc == leader_bra_pc as nat || pre.threads[t].pc
            == skip_label_pc as nat),
    ensures
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                p2,
                t,
            ) ==> p2 == post,
        wg_cta_inv(ctx, plan, post, g),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let pc = pre.threads[t].pc as int;
    let (
        epi_bar_region,
        epi_off,
        epi_bytes,
        wait_label_pc,
        wait_pc,
        wait_bra_pc,
        leader_bra_pc,
        s2g_pc,
        skip_label_pc,
    ) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            wait_label_pc,
            wait_pc,
            wait_bra_pc,
            leader_bra_pc,
            s2g_pc,
            skip_label_pc,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            wait_label_pc,
            wait_pc,
            wait_bra_pc,
            leader_bra_pc,
            s2g_pc,
            skip_label_pc,
        ),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize),
    };
    lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
    lemma_wg_c_param_in_dom(ctx, plan, t);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t]))
        by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_cons_inv);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
    }
    lemma_epi_control_info(ctx, plan, pre, g, t);
    let sc = WgSymStepCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members,
        env: wg_eval_env(ctx, plan, t, lay.trips()),
        c_param_id: wg_plan_c_param_id(plan),
        t,
    };
    let post = lemma_wg_ctrl_step_model(sc, pre, plan.sym_at@[pc]);
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
        if post.threads[t].pc < plan.pcs.done_label_pc {
            if pc == wait_bra_pc as int && post.threads[t].pc == wait_label_pc as nat {
                lemma_matches_subsumes(
                    plan.sym_at@[pc],
                    plan.sym_at@[wait_label_pc as int],
                    sc.env,
                    pre.threads[t],
                );
            }
            reveal(WgSymFile::matches_thread);
        }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
    assert(wg_epi_inv(ctx, plan, post, g)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g, ct) by {
            let _ = pre.threads[128 + ct];
            if ct == ct0 {
                assert(wg_passed_wait(
                    ctx.lines(),
                    wait_pc,
                    wait_bra_pc,
                    plan.pcs.ret_pc,
                    pre.threads[t],
                ) == wg_passed_wait(
                    ctx.lines(),
                    wait_pc,
                    wait_bra_pc,
                    plan.pcs.ret_pc,
                    post.threads[t],
                ));
            }
            if ct == ct0 && post.threads[t].pc < plan.pcs.done_label_pc {
                assert forall|rid: int|
                    0 <= rid
                        < plan.sym_at@[post.threads[t].pc as int].r.len() implies match #[trigger] plan.sym_at@[post.threads[t].pc as int].r[rid] {
                    WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                        let (lr, lc) = wg_cell_coord(ctx, plan, ct0, lo_acc as int);
                        let (hr, hc) = wg_cell_coord(ctx, plan, ct0, hi_acc as int);
                        &&& post.threads[t].r[rid] is Some
                        &&& wg_out_bytes_ok(
                            ctx,
                            plan,
                            lr,
                            lc,
                            seq![
                                post.threads[t].r[rid]->Some_0 % 256,
                                (post.threads[t].r[rid]->Some_0 / 256) % 256,
                            ],
                        )
                        &&& wg_out_bytes_ok(
                            ctx,
                            plan,
                            hr,
                            hc,
                            seq![
                                (post.threads[t].r[rid]->Some_0 / 65536) % 256,
                                (post.threads[t].r[rid]->Some_0 / 16777216) % 256,
                            ],
                        )
                        &&& post.packed_regs[t].get((rid as u32, 0)) == Some(
                            contraction_exact_cut(
                                &ctx.inp,
                                lay.lhs_buf as int,
                                lay.rhs_buf as int,
                                Seq::empty(),
                                lr,
                                lc,
                                lay.k_val as nat,
                            ),
                        )
                        &&& post.packed_regs[t].get((rid as u32, 1)) == Some(
                            contraction_exact_cut(
                                &ctx.inp,
                                lay.lhs_buf as int,
                                lay.rhs_buf as int,
                                Seq::empty(),
                                hr,
                                hc,
                                lay.k_val as nat,
                            ),
                        )
                    },
                    _ => true,
                } by {
                    if plan.sym_at@[post.threads[t].pc as int].r[rid] is PackedBf16 {
                        assert(plan.sym_at@[pc].r[rid]
                            == plan.sym_at@[post.threads[t].pc as int].r[rid]);
                        let _ = plan.sym_at@[pre.threads[128 + ct0].pc as int].r[rid];
                    }
                }
            }
        }
        lemma_epi_memory_frame(ctx, plan, pre, post, g, g);
        lemma_epi_matrix_frame(ctx, plan, pre, post, g, t);
        lemma_wg_epi_tma_intro(ctx, plan, post, g);
    }
    reveal(wg_cta_inv);
    post
}

} // verus!
