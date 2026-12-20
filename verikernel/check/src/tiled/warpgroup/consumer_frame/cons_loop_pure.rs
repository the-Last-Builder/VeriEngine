//! Consumer scalar instructions in the loop.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_inv::*;
use super::cons_registers::*;
use super::pure_step_uniq::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Helper: F32 zero bits `0` is finite, decodes to `0real`, and satisfies `wg_acc_word_ok` at `steps == 0`.
proof fn lemma_cons_zero_acc_ok(
    ctx: WgCtx,
    plan: WgPlan,
    ct: int,
    a: int,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= ct < plan.layout.cons_threads() && 0 <= a < plan.layout.num_acc(),
        ({
            let reg = plan.pcs.cons_acc_regs@[a];
            &&& (reg.id as int) < th.f.len()
            &&& th.f[reg.id as int] == Some(0)
            &&& !iv.regs.dom().contains(reg.id)
        }),
    ensures
        ({
            let reg = plan.pcs.cons_acc_regs@[a];
            &&& ideal_reg(th, iv, reg) == Some(Cut::point(0real))
            &&& wg_acc_word_ok(ctx, plan, ct, a, 0, Cut::point(0real), 0)
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    verimath_check::model_proofs::rounding::lemma_zero(false);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real);
    let reg = plan.pcs.cons_acc_regs@[a];
    assert(ideal_reg(th, iv, reg) == Some(Cut::point(0real)));
    assert((0nat as real) * verimath_model::opspec::value::real_dy(plan.err.eps_step) == 0real)
        by (nonlinear_arith);
    assert((0nat as real) * verimath_model::opspec::value::real_dy(plan.err.block_mag) == 0real)
        by (nonlinear_arith);
}

/// Extract the isolated pure-step metadata at a consumer loop PC (zero `wg_cta_inv` reveal).
#[verifier::rlimit(40)]
pub proof fn lemma_cons_pure_pc_info(ctx: WgCtx, plan: WgPlan, pc: int)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        ({
            let pcs = plan.pcs;
            (pcs.bar_sync_pc < pc < pcs.split_bra_pc) || (pcs.cons_inc_pc < pc < pcs.cons_hdr_pc)
                || (pcs.cons_hdr_pc < pc < pcs.cons_cond_bra_pc) || (pcs.cons_cond_bra_pc < pc
                < pcs.cons_wait_label_pc) || (pcs.cons_wait_bra_pc < pc < pcs.cons_wgmma_fence_pc)
                || (pcs.cons_wgmma_fence_pc < pc < pcs.cons_commit_pc && (forall|ks: int|
                0 <= ks < pcs.cons_wgmma_pcs@.len() ==> pcs.cons_wgmma_pcs@[ks] as int != pc)) || (
            pcs.cons_arr_empty_pc < pc < pcs.cons_back_bra_pc)
        }),
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let lines = ctx.lines();
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
                < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
                < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
                < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc < lines.len()
            &&& pc < lines.len() && lines[pc] is Inst
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int|
                0 <= ks < lay.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
                #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& wg_sym_file_wf(lay, wg_plan_epi_off(plan), plan.sym_at@[pc])
            &&& exists|next: WgSymFile| #[trigger]
                wg_step_sym_inst(
                    lay,
                    wg_plan_epi_off(plan),
                    wg_plan_c_param_id(plan),
                    plan.sym_at@[pc],
                    lines[pc]->Inst_inst,
                    next,
                ) && if pc + 1 == pcs.cons_hdr_pc as int {
                    wg_loop_entry_ok(next, plan.sym_at@[pc + 1], false)
                } else {
                    next == plan.sym_at@[pc + 1]
                }
            &&& (pc >= pcs.cons_hdr_pc as int ==> !(lines[pc]->Inst_inst is MovF32))
            &&& (pc + 1 == pcs.cons_hdr_pc as int ==> {
                &&& pcs.cons_acc_regs@.len() == lay.num_acc()
                &&& (forall|a: int|
                    0 <= a < lay.num_acc() ==> {
                        let reg = #[trigger] pcs.cons_acc_regs@[a];
                        &&& (reg.id as int) < ctx.p.reg_f_count as int
                        &&& exists|zpc: int|
                            (pcs.cons_inc_pc as int) < zpc < (pcs.cons_hdr_pc as int)
                                && #[trigger] lines[zpc] == (FlatPtxLine::Inst {
                                inst: KernelInst::MovF32 {
                                    dst_f: reg,
                                    src_f32: F32Operand::Bits { bits: 0 },
                                },
                            })
                    })
            })
        }),
{
    let pcs = plan.pcs;
    let lines = ctx.lines();
    assert(0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
        < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
        < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
        < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
        < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc < lines.len() && pc < lines.len()
        && pcs.cons_wgmma_pcs@.len() == plan.layout.k_steps as nat && (forall|ks: int|
        0 <= ks < plan.layout.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
        #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc) && wg_sym_file_wf(
        plan.layout,
        wg_plan_epi_off(plan),
        plan.sym_at@[pc],
    ) && ((pcs.bar_sync_pc < pc < pcs.split_bra_pc) ==> (lines[pc] is Inst && wg_step_sym_inst(
        plan.layout,
        wg_plan_epi_off(plan),
        wg_plan_c_param_id(plan),
        plan.sym_at@[pc],
        lines[pc]->Inst_inst,
        plan.sym_at@[pc + 1],
    )))) by {
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
        reveal(wg_cons_epi_valid);
    }
    reveal(wg_plan_valid);
    reveal(wg_cons_epi_valid);
    if pc + 1 != pcs.cons_hdr_pc as int {
        assert(wg_step_sym_inst(
            plan.layout,
            wg_plan_epi_off(plan),
            wg_plan_c_param_id(plan),
            plan.sym_at@[pc],
            lines[pc]->Inst_inst,
            plan.sym_at@[pc + 1],
        ));
    }
}

/// Pure consumer loop instruction (`wg_step_sym_inst`, including `MovF32(0)` zero-init
/// and `cons_hdr_pc - 1` loop entry) preserves `wg_cta_inv`.
pub proof fn lemma_cons_loop_pure_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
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
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                t,
            )
        }),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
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
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst)) by {
        reveal(cta_step_single_thread);
    }
    if inst is MovF32 {
        match inst {
            KernelInst::MovF32 { dst_f, .. } => {
                assert((dst_f.id as int) < pre.threads[t].f.len()) by {
                    reveal(cta_step_single_thread);
                }
            },
            _ => {},
        }
    }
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
    lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], next, post);
    if pc + 1 == pcs.cons_hdr_pc as int {
        assert(k == 0) by {
            reveal(wg_cons_inv);
            assert(pre.threads[128 + ct] == pre.threads[t]);
        }
        lemma_wg_loop_entry_matches(next, plan.sym_at@[pc + 1], env, post.threads[t]);
    }
    let g2 = if pc + 1 == pcs.cons_hdr_pc as int {
        WgGhost { acc_words: g.acc_words.update(ct, Seq::new(lay.num_acc(), |_: int| 0int)), ..g }
    } else {
        g
    };
    assert(g.wg_reg_done.len() > 0 && g.slots.len() == lay.stages as nat) by {
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    if pc + 1 == pcs.cons_hdr_pc as int {
        assert forall|a: int| 0 <= a < lay.num_acc() implies {
            let reg = #[trigger] pcs.cons_acc_regs@[a];
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            &&& post.threads[t].f[reg.id as int] == Some(0)
            &&& !post.ideal_regs[t].dom().contains(reg.id)
            &&& ideal_reg(post.threads[t], iv, reg) is Some
            &&& wg_acc_word_ok(ctx, plan, ct, a, 0, ideal_reg(post.threads[t], iv, reg)->Some_0, 0)
        } by {
            let reg = pcs.cons_acc_regs@[a];
            let zpc = choose|zpc: int|
                (pcs.cons_inc_pc as int) < zpc < (pcs.cons_hdr_pc as int) && #[trigger] lines[zpc]
                    == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 { dst_f: reg, src_f32: F32Operand::Bits { bits: 0 } },
                });
            if zpc < pc {
                assert(pre.threads[t].f[reg.id as int] == Some(0)
                    && !pre.ideal_regs[t].dom().contains(reg.id)) by {
                    reveal(wg_cons_inv);
                    let _ = pre.threads[t];
                }
            }
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            lemma_cons_zero_acc_ok(ctx, plan, ct, a, post.threads[t], iv);
        }
    }
    if pc + 1 < pcs.cons_hdr_pc as int {
        assert forall|a: int| 0 <= a < lay.num_acc() implies {
            let reg = #[trigger] pcs.cons_acc_regs@[a];
            forall|zpc: int|
                (pcs.cons_inc_pc as int) < zpc < pc + 1 && #[trigger] lines[zpc] == (
                FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 { dst_f: reg, src_f32: F32Operand::Bits { bits: 0 } },
                }) ==> post.threads[t].f[reg.id as int] == Some(0)
                    && !post.ideal_regs[t].dom().contains(reg.id)
        } by {
            let reg = pcs.cons_acc_regs@[a];
            assert forall|zpc: int|
                (pcs.cons_inc_pc as int) < zpc < pc + 1 && #[trigger] lines[zpc] == (
                FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 { dst_f: reg, src_f32: F32Operand::Bits { bits: 0 } },
                }) implies post.threads[t].f[reg.id as int] == Some(0)
                && !post.ideal_regs[t].dom().contains(reg.id) by {
                if zpc < pc {
                    assert(pre.threads[t].f[reg.id as int] == Some(0)
                        && !pre.ideal_regs[t].dom().contains(reg.id)) by {
                        reveal(wg_cons_inv);
                        assert(pre.threads[128 + ct] == pre.threads[t]);
                    }
                }
            }
        }
    }
    assert(t / 128 == 1 + ct / 128 && ctx.n_threads() / 128 == lay.n_wgs());
    if pc >= pcs.cons_hdr_pc as int {
        assert(post.ideal_regs =~= pre.ideal_regs);
    }
    assert forall|wg2: int|
        1 <= wg2 < lay.n_wgs() && wg2 != (1 + ct
            / 128) implies #[trigger] post.wgmma_unfenced_f[wg2] == pre.wgmma_unfenced_f[wg2] by {}
    assert forall|ct2: int|
        0 <= ct2 < lay.cons_threads() && ct2 != ct implies #[trigger] post.ideal_regs[128 + ct2]
        == pre.ideal_regs[128 + ct2] && g2.acc_words[ct2] == g.acc_words[ct2] by {
        assert(0 <= 128 + ct2 < ctx.n_threads() && 128 + ct2 != t);
    }
    lemma_cons_pure_cons_inv(ctx, plan, pre, post, g, g2, t);
    assert(wg_cta_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv);
    }
    g2
}

} // verus!
