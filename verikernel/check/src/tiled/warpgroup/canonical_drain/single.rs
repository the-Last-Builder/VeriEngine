//! Local safety for consumer instructions.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::consumer_frame::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

use super::super::consumer_frame::cons_inv_intro::*;
use super::super::consumer_frame::cons_loop_ctrl::*;
use super::super::consumer_frame::cons_loop_pure::*;
use super::super::consumer_frame::epi_geom::WgCvtCtx;
use super::super::consumer_frame::pure_step_uniq::*;
use super::super::plan_geo::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use crate::tiled::pipeline::cta_wf::*;

verus! {

pub proof fn lemma_control_exists(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        ({
            let pcs = plan.pcs;
            let pc = pre.threads[t].pc;
            &&& (pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc
                == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc || pc
                == pcs.cons_wait_bra_pc || pc == pcs.cons_back_bra_pc || pc
                == pcs.cons_exit_label_pc || pc == pcs.done_label_pc)
        }),
    ensures
        exists|post: CtaState| #[trigger]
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
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let lines = ctx.lines();
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let pc = pre.threads[t].pc as int;
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_ctrl_pc_info(ctx, plan, pc);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_prologue_inv);
    }
    assert(k <= lay.trips() && g.cons_iter.len() == lay.cons_threads() && (pc
        < pcs.done_label_pc as int ==> plan.sym_at@[pc].matches_thread(
        wg_eval_env(ctx, plan, t, k),
        pre.threads[t],
    ))) by {
        reveal(wg_cons_inv);
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t);
        assert(pre.threads[128 + ct].pc == pc as nat);
    }
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_c_param_in_dom(ctx, plan, t);
    let env = wg_eval_env(ctx, plan, t, k);
    let sc = WgSymStepCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines,
        contexts: ctx.members,
        env,
        c_param_id: wg_plan_c_param_id(plan),
        t,
    };
    let sym_here = if pc == pcs.done_label_pc as int {
        WgSymFile {
            r: Seq::new(pre.threads[t].r.len(), |_: int| WgSymU32::Unknown),
            rd: Seq::new(pre.threads[t].rd.len(), |_: int| WgSymU64::Unknown),
            p: Seq::new(pre.threads[t].p.len(), |_: int| WgSymPred::Unknown),
        }
    } else {
        plan.sym_at@[pc]
    };
    if pc == pcs.done_label_pc as int || pc == pcs.split_bra_pc as int || pc
        == pcs.cons_cond_bra_pc as int {
        reveal(WgSymFile::matches_thread);
        if pc == pcs.split_bra_pc as int || pc == pcs.cons_cond_bra_pc as int {
            match lines[pc] {
                FlatPtxLine::BranchIf { pred, .. } => {
                    assert(sym_here.p[pred.id as int].eval(env) is Some);
                    assert(pre.threads[t].p[pred.id as int] is Some);
                },
                _ => {},
            }
        }
    }
    if pc == pcs.cons_wait_bra_pc as int {
        assert(match lines[pc] {
            FlatPtxLine::BranchIf { pred, .. } => (pred.id as int) < pre.threads[t].p.len()
                && pre.threads[t].p[pred.id as int] is Some,
            _ => false,
        }) by {
            reveal(WgSymFile::matches_thread);
            reveal(wg_cons_inv);
            assert(pre.threads[128 + ct] == pre.threads[t]);
        }
    }
    let post = lemma_wg_ctrl_step_model(sc, pre, sym_here);
}

pub proof fn lemma_pure_exists(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        ({
            let pcs = plan.pcs;
            let pc = pre.threads[t].pc;
            &&& ((pcs.bar_sync_pc < pc < pcs.split_bra_pc) || (pcs.cons_inc_pc < pc
                < pcs.cons_hdr_pc) || (pcs.cons_hdr_pc < pc < pcs.cons_cond_bra_pc) || (
            pcs.cons_cond_bra_pc < pc < pcs.cons_wait_label_pc) || (pcs.cons_wait_bra_pc < pc
                < pcs.cons_wgmma_fence_pc) || (pcs.cons_wgmma_fence_pc < pc < pcs.cons_commit_pc
                && (forall|ks: int|
                0 <= ks < pcs.cons_wgmma_pcs@.len() ==> pcs.cons_wgmma_pcs@[ks] as nat != pc)) || (
            pcs.cons_arr_empty_pc < pc < pcs.cons_back_bra_pc))
        }),
    ensures
        exists|post: CtaState| #[trigger]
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
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let lines = ctx.lines();
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let k = g.cons_iter[ct];
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_pure_pc_info(ctx, plan, pc);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && pre.threads[t].f.len() == ctx.p.reg_f_count as nat) by {
        reveal(wg_prologue_inv);
        let _ = pre.threads[t];
    }
    assert(k <= lay.trips() && g.acc_words.len() == lay.cons_threads()
        && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, k), pre.threads[t])) by {
        reveal(wg_cons_inv);
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t);
        let _ = pre.threads[128 + ct];
    }
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_c_param_in_dom(ctx, plan, t);
    let env = wg_eval_env(ctx, plan, t, k);
    let sc = WgSymStepCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines,
        contexts: ctx.members,
        env,
        c_param_id: wg_plan_c_param_id(plan),
        t,
    };
    let inst = lines[pc]->Inst_inst;
    let next = choose|next: WgSymFile| #[trigger]
        wg_step_sym_inst(
            lay,
            wg_plan_epi_off(plan),
            wg_plan_c_param_id(plan),
            plan.sym_at@[pc],
            inst,
            next,
        ) && if pc + 1 == pcs.cons_hdr_pc as int {
            wg_loop_entry_ok(next, plan.sym_at@[pc + 1], false)
        } else {
            next == plan.sym_at@[pc + 1]
        };
    lemma_wg_pure_sym_props(
        lay,
        wg_plan_epi_off(plan),
        wg_plan_c_param_id(plan),
        plan.sym_at@[pc],
        inst,
        next,
    );
    operands::lemma_scalar_bounds(ctx, pc);
    let wg = t / 128;
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst)) by {
        lemma_wg_cons_wg_elim(ctx, plan, pre, g, wg - 1);
        let mine = pre.pending_wgmmas.filter(wg_is_wg(wg as nat));
        assert forall|i: int|
            0 <= i < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[i]).warpgroup
                == wg as nat implies pre.pending_wgmmas[i].a_reg_ids == Set::<u32>::empty() && !(
        inst is MovF32) by {
            lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg as nat), i);
            let j = choose|j: int|
                0 <= j < mine.len() && (#[trigger] mine[j]) == pre.pending_wgmmas[i];
            assert(pre.threads[128 * (1 + (wg - 1)) + (t % 128)] == pre.threads[t]);
            if g.wgmma_k[wg - 1] > 0 {
                let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int - 1];
            }
        }
    }
    let post = lemma_wg_pure_step_cta(sc, pre, plan.sym_at@[pc], next);
}

#[verifier::rlimit(40)]
pub proof fn lemma_single_safe(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
    ensures
        ({
            let pc = pre.threads[t].pc;
            let line = ctx.lines()[pc as int];
            &&& pc < ctx.lines().len()
            &&& match line {
                FlatPtxLine::Ret => true,
                line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                    line,
                    CollectiveScope::Warp,
                ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                FlatPtxLine::Inst {
                    inst: KernelInst::BulkWaitGroup { max_pending, .. },
                } => max_pending <= 7,
                _ => exists|post: CtaState| #[trigger]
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
            }
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_consumer_pc(ctx, plan, pre, g, t);
    let pcs = plan.pcs;
    let pc = pre.threads[t].pc;
    let line = ctx.lines()[pc as int];
    if line is Ret || (line matches FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { .. } })
        || line_in_scope(line, CollectiveScope::Warp) || line_in_scope(
        line,
        CollectiveScope::Warpgroup,
    ) {
        return;
    }
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    if pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc
        == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc || pc == pcs.cons_wait_bra_pc || pc
        == pcs.cons_back_bra_pc || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc {
        lemma_control_exists(ctx, plan, pre, g, t);
    } else if pc == pcs.cons_wait_pc {
        let a = cons_loop_wait::lemma_cons_wait_full_args(ctx, plan, pre, g, t);
        let _ = mbar_model::lemma_wg_mbar_wait_model(cc, pre, a);
    } else if pc == pcs.cons_arr_empty_pc {
        let a = cons_loop_mbar::lemma_cons_arrive_empty_args(ctx, plan, pre, g, t);
        let _ = mbar_model::lemma_wg_mbar_arrive_model(cc, pre, a);
    } else if pc < pcs.cons_exit_label_pc {
        lemma_pure_exists(ctx, plan, pre, g, t);
    } else {
        lemma_epi_pcs_after_exit(ctx, plan);
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => cons_epi_global::lemma_cons_epi_global_exists(
                ctx,
                plan,
                pre,
                g,
                t,
            ),
            WgEpiloguePlan::TmaStoreS2g {
                fence_pc,
                arr_pc,
                wait_pc,
                wait_label_pc,
                wait_bra_pc,
                leader_bra_pc,
                s2g_pc,
                commit_pc,
                bulk_wait_pc,
                skip_label_pc,
                ..
            } => {
                if pc == fence_pc {
                    let _ = cons_epi_tma_sync::lemma_cons_epi_fence_step(ctx, plan, pre, g, t);
                } else if pc == arr_pc {
                    let _ = cons_epi_tma_sync::lemma_cons_epi_arr_step(ctx, plan, pre, g, t);
                } else if pc == wait_pc {
                    let _ = cons_epi_tma_sync::lemma_cons_epi_wait_step(ctx, plan, pre, g, t);
                } else if pc == wait_label_pc || pc == wait_bra_pc || pc == leader_bra_pc || pc
                    == skip_label_pc {
                    let _ = cons_epi_tma_sync::lemma_cons_epi_tma_ctrl_step(ctx, plan, pre, g, t);
                } else if s2g_pc <= pc <= bulk_wait_pc {
                    assert(t == 128) by {
                        reveal(wg_cta_inv);
                        reveal(wg_epi_inv);
                        assert(pre.threads[128 + (t - 128)] == pre.threads[t]);
                    }
                    if pc == s2g_pc {
                        let _ = cons_epi_tma_s2g::lemma_cons_epi_s2g_step(ctx, plan, pre, g);
                    } else if pc == commit_pc {
                        let _ = cons_epi_tma_s2g::lemma_cons_epi_commit_or_wait_step(
                            ctx,
                            plan,
                            pre,
                            g,
                            true,
                        );
                    } else {
                        reveal(wg_plan_valid);
                        reveal(wg_cons_epi_valid);
                    }
                } else {
                    let _ = cons_epi_tma_cvt::lemma_cons_epi_tma_pure_or_cvt(ctx, plan, pre, g, t);
                }
            },
        }
    }

}

} // verus!
