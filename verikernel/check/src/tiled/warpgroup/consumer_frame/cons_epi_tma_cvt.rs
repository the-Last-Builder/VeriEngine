//! Consumer register preparation for the shared-memory epilogue.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgLayout, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_args::*;
use super::epi_cvt_fence::*;
use super::epi_geom::WgCvtCtx;
use super::epi_output_ok::*;
pub use super::epi_packed::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Existence & preservation of `TmaStoreS2g` pure ALU and `CvtRnBf16x2F32` steps.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_tma_pure_or_cvt(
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
            stmatrix_sites,
            fence_pc,
            wait_bra_pc,
            leader_bra_pc,
            ..
        } && ((plan.pcs.cons_exit_label_pc < pre.threads[t].pc < fence_pc && forall|ch: int|
            0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as nat != pre.threads[t].pc)
            || (wait_bra_pc < pre.threads[t].pc < leader_bra_pc)),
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
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    lemma_epi_pcs_after_exit(ctx, plan);
    assert(pc < ctx.lines().len());
    assert(cta_state_shapes(pre, ctx.n_threads())) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    match ctx.lines()[pc] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { .. } } => {
            assert(plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { fence_pc, .. } && pc
                < fence_pc) by {
                reveal(wg_plan_valid);
                reveal(wg_cons_epi_valid);
                if let WgEpiloguePlan::TmaStoreS2g { wait_bra_pc, leader_bra_pc, .. } =
                    plan.epilogue {
                    if wait_bra_pc < pc < leader_bra_pc {
                        super::pure_step_uniq::lemma_wg_pure_sym_props(
                            lay,
                            wg_plan_epi_off(plan),
                            wg_plan_c_param_id(plan),
                            plan.sym_at@[pc],
                            ctx.lines()[pc]->Inst_inst,
                            plan.sym_at@[pc + 1],
                        );
                    }
                }
            }
            let (post, word, dst_r, k) = lemma_cons_epi_cvt_prep(ctx, plan, pre, g, t);
            assert(post.ideal_regs =~= pre.ideal_regs);
            assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
                reveal(wg_cons_inv);
                reveal(WgSymFile::matches_thread);
                assert(128 + ct == t);
                let _ = pre.threads[128 + ct];
                assert forall|cwg: int|
                    0 <= cwg < lay.cons_wgs as int && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1
                        + cwg)].pc
                        <= pcs.cons_wgmma_wait_pc implies #[trigger] post.wgmma_unfenced_f[1 + cwg]
                    == pre.wgmma_unfenced_f[1 + cwg] by {
                    if 1 + cwg == t / 128 {
                        super::cons_inv_intro::lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
                        if g.wgmma_k[cwg] < lay.k_steps as nat {
                            let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int];
                        }
                        assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc
                            <= pcs.cons_wgmma_wait_pc);
                    }
                }
            }
            lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
            assert(wg_epi_tma_thread_ok(ctx, plan, post, g, ct)) by {
                reveal(wg_epi_inv);
                assert(pre.threads[128 + ct] == pre.threads[t]);
                assert(wg_epi_tma_thread_ok(ctx, plan, pre, g, ct));
                assert(plan.sym_at@[pc].r.len() == ctx.p.reg_r_count && pre.threads[t].r.len()
                    == ctx.p.reg_r_count) by {
                    reveal(wg_plan_valid);
                    reveal(wg_pcs_valid);
                    reveal(wg_prologue_inv);
                }
                assert forall|rid: int|
                    0 <= rid < plan.sym_at@[pc + 1].r.len() implies match #[trigger] plan.sym_at@[pc
                    + 1].r[rid] {
                    WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                        let (lr, lc) = wg_cell_coord(ctx, plan, ct, lo_acc as int);
                        let (hr, hc) = wg_cell_coord(ctx, plan, ct, hi_acc as int);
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
                    if rid != dst_r.id as int {
                        assert(plan.sym_at@[pc + 1].r[rid] == plan.sym_at@[pc].r[rid]);
                        assert(plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid]
                            == plan.sym_at@[pc + 1].r[rid]);
                        assert((rid as u32) as int == rid);
                    }
                }
            }
            lemma_cons_epi_tma_reg_epi_inv(ctx, plan, pre, post, g, t);
            reveal(wg_cta_inv);
            post
        },
        _ => {
            let epi_off = wg_plan_epi_off(plan);
            let c_pid = wg_plan_c_param_id(plan);
            let cwg = ct / 128;
            let wg = (1 + cwg) as nat;
            lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
            lemma_wg_c_param_in_dom(ctx, plan, t);
            assert(wg_sym_file_wf(lay, epi_off, plan.sym_at@[pc]) && ctx.lines()[pc] is Inst && !(
            ctx.lines()[pc]->Inst_inst is MovF32) && wg_step_sym_inst(
                lay,
                epi_off,
                c_pid,
                plan.sym_at@[pc],
                ctx.lines()[pc]->Inst_inst,
                plan.sym_at@[pc + 1],
            )) by {
                reveal(wg_plan_valid);
                reveal(wg_pcs_valid);
                reveal(wg_cons_epi_valid);
            }
            assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
                && plan.sym_at@[pc].matches_thread(
                wg_eval_env(ctx, plan, t, lay.trips()),
                pre.threads[t],
            ) && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
                reveal(wg_prologue_inv);
                reveal(wg_cons_inv);
                assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
                let _ = pre.threads[128 + ct];
                let _ = g.wgmma_k[cwg];
                if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1
                    + cwg)].pc <= pcs.cons_wgmma_wait_pc {
                    assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
            lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
            let sc = WgSymStepCtx {
                s: ctx.s,
                l: ctx.l,
                inp: ctx.inp,
                place: ctx.place(),
                lines: ctx.lines(),
                contexts: ctx.members,
                env: wg_eval_env(ctx, plan, t, lay.trips()),
                c_param_id: c_pid,
                t,
            };
            let post = lemma_wg_pure_step_cta(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1]);
            lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1], post);
            assert forall|p2: CtaState| #[trigger]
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
                ) implies p2 == post by {
                lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1], p2);
                lemma_wg_pure_sym_props(
                    lay,
                    epi_off,
                    c_pid,
                    plan.sym_at@[pc],
                    ctx.lines()[pc]->Inst_inst,
                    plan.sym_at@[pc + 1],
                );
                lemma_wg_pure_cta_only(sc, pre, p2, post);
            }
            lemma_wg_pure_preserves_packed(
                lay,
                epi_off,
                c_pid,
                plan.sym_at@[pc],
                ctx.lines()[pc]->Inst_inst,
                plan.sym_at@[pc + 1],
            );
            assert(post.ideal_regs =~= pre.ideal_regs);
            assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
                reveal(wg_cons_inv);
                assert(128 + ct == t && post.threads[t].f == pre.threads[t].f);
            }
            lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
            assert(wg_epi_tma_thread_ok(ctx, plan, post, g, ct)) by {
                reveal(wg_epi_inv);
                assert(pre.threads[128 + ct] == pre.threads[t]);
                assert(wg_epi_tma_thread_ok(ctx, plan, pre, g, ct));
                assert(plan.sym_at@[pc].r.len() == ctx.p.reg_r_count && pre.threads[t].r.len()
                    == ctx.p.reg_r_count) by {
                    reveal(wg_plan_valid);
                    reveal(wg_pcs_valid);
                    reveal(wg_prologue_inv);
                }
                assert forall|rid: int|
                    0 <= rid < plan.sym_at@[pc + 1].r.len() implies match #[trigger] plan.sym_at@[pc
                    + 1].r[rid] {
                    WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                        let (lr, lc) = wg_cell_coord(ctx, plan, ct, lo_acc as int);
                        let (hr, hc) = wg_cell_coord(ctx, plan, ct, hi_acc as int);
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
                    if plan.sym_at@[pc + 1].r[rid] is PackedBf16 {
                        assert(plan.sym_at@[pc].r[rid] == plan.sym_at@[pc + 1].r[rid]
                            && post.threads[t].r[rid] == pre.threads[t].r[rid]);
                        assert(plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid]
                            == plan.sym_at@[pc + 1].r[rid]);
                        assert((rid as u32) as int == rid);
                    }
                }
            }
            lemma_cons_epi_tma_reg_epi_inv(ctx, plan, pre, post, g, t);
            reveal(wg_cta_inv);
            post
        },
    }
}

} // verus!
