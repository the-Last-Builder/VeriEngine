//! Project the completed accumulator independently of the output instruction.
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgPlan};
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_output_ok::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub proof fn lemma_output_plan(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        ({
            let lay = plan.layout;
            &&& plan.cs.valid(&ctx.s) && input_valid(&ctx.s, &ctx.inp)
            &&& plan.cs.batch_dims@.len() == 0 && plan.cs.epilogue is Identity
            &&& plan.cs.out_dtype == lay.out_dtype && (lay.out_dtype is F32
                || lay.out_dtype is Bf16)
            &&& plan.cs.lhs_buf == lay.lhs_buf && plan.cs.rhs_buf == lay.rhs_buf && plan.cs.out_buf
                == lay.out_buf
            &&& plan.cs.m_dim == DimSource::Const(lay.m_val) && plan.cs.n_dim == DimSource::Const(
                lay.n_val,
            )
            &&& plan.cs.k_dim == DimSource::Const(lay.k_val)
            &&& lay.trips() * lay.k_steps as nat <= plan.err.steps_max
            &&& 16 * (lay.trips() * lay.k_steps as nat) == lay.k_val as nat
            &&& plan.err.sound(
                ctx.l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                lay.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                false,
                verimath_model::CoreDy { m: 1, e: 0 },
            )
        }),
{
    lemma_complete_steps(ctx, plan);
    reveal(WgCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(crate::tiled::dot_error::DotLoopErrorPlan::sound);
}

#[verifier::rlimit(40)]
pub proof fn lemma_final_acc(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int, k: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        0 <= k < plan.layout.num_acc(),
        pre.threads[t].pc > plan.pcs.cons_exit_label_pc,
    ensures
        ({
            let lay = plan.layout;
            let ct = t - 128;
            let reg = plan.pcs.cons_acc_regs@[k];
            let bits = g.acc_words[ct][k];
            let steps = lay.trips() * lay.k_steps as nat;
            let (row, col) = wg_cell_coord(ctx, plan, ct, k);
            let exact = contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            &&& spec_current_f(pre.threads[t], reg) == Ok(bits) && 0 <= bits < 4294967296
            &&& pre.ideal_regs[t].get(reg.id) == Some(exact)
            &&& ideal_reg(
                pre.threads[t],
                IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                reg,
            ) == Some(exact)
            &&& wg_acc_word_ok(ctx, plan, ct, k, bits, exact, steps)
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_complete_steps(ctx, plan);
    let lay = plan.layout;
    let ct = t - 128;
    let reg = plan.pcs.cons_acc_regs@[k];
    let wg = 1 + ct / 128;
    super::cons_epi_tma_sync::lemma_epi_no_pending_wgmma(
        ctx,
        plan,
        pre,
        g,
        t,
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
    );
    super::wgmma_queue::lemma_wg_latest_pending(pre.pending_wgmmas, wg, reg.id);
    reveal(super::wgmma_queue::wg_pending_of);
    assert(wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) is None);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_cons_inv);
    assert(0 <= ct < lay.cons_threads() && pre.threads[128 + ct] == pre.threads[t]);
    assert(wg_cons_steps(plan, pre, g, ct) == lay.trips() * lay.k_steps as nat);
    assert(lay.trips() * lay.k_steps as nat > 0) by (nonlinear_arith)
        requires
            lay.trips() > 0,
            lay.k_steps > 0,
    ;
    assert(pre.ideal_regs[t].dom().contains(reg.id));
    assert(spec_state_well_formed(pre.threads[t]) && pre.threads[t].f[reg.id as int] == Some(
        g.acc_words[ct][k],
    ));
    assert(reg.id < pre.threads[t].f.len()) by {
        reveal(wg_plan_valid);
        reveal(super::super::plan_cons_valid::wg_cons_epi_valid);
    }
}

pub proof fn lemma_output_bits(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int, k: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        0 <= k < plan.layout.num_acc(),
        pre.threads[t].pc > plan.pcs.cons_exit_label_pc,
        0 <= wg_cell_coord(ctx, plan, t - 128, k).0 < plan.layout.m_val,
        0 <= wg_cell_coord(ctx, plan, t - 128, k).1 < plan.layout.n_val,
    ensures
        ({
            let lay = plan.layout;
            let (row, col) = wg_cell_coord(ctx, plan, t - 128, k);
            let exact = contraction_exact_real(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            let bits = g.acc_words[t - 128][k];
            &&& Storage::F32.finite(bits)
            &&& if lay.out_dtype is Bf16 {
                &&& Storage::Bf16.castable(Storage::F32.decode(bits))
                &&& (exists|b: int| #[trigger] cvt_rn_bf16_f32(ctx.l.target_arch, bits).allows(b))
                &&& (forall|b: int| #[trigger]
                    cvt_rn_bf16_f32(ctx.l.target_arch, bits).allows(b) ==> Storage::Bf16.finite(b)
                        && abs(Storage::Bf16.decode(b) - exact) <= real_dy(plan.err.total_err))
            } else {
                abs(Storage::F32.decode(bits) - exact) <= real_dy(plan.err.total_err)
            }
        }),
{
    lemma_output_plan(ctx, plan);
    lemma_final_acc(ctx, plan, pre, g, t, k);
    let lay = plan.layout;
    let (row, col) = wg_cell_coord(ctx, plan, t - 128, k);
    lemma_wg_dot_output_ok(
        &ctx.s,
        &ctx.inp,
        WgOutAccArgs {
            arch: ctx.l.target_arch,
            cs: plan.cs,
            err: plan.err,
            row,
            col,
            k_full: lay.k_val as nat,
            steps: lay.trips() * lay.k_steps as nat,
            f32_bits: g.acc_words[t - 128][k],
        },
    );
}

} // verus!
