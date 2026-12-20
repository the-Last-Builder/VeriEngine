//! Operands for BF16 conversion at a validated epilogue site.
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
use super::epi_cvt_fence::*;
use super::epi_geom::WgCvtCtx;
use super::epi_output_ok::*;
use super::epi_packed::*;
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

/// Prepare & verify `CvtRnBf16x2F32` step witness and BF16 output-bound facts at `pc`.
#[verifier::rlimit(40)]
pub(super) proof fn lemma_cons_epi_cvt_prep(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (res: (CtaState, int, Reg32, int))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, fence_pc, .. }
            && plan.pcs.cons_exit_label_pc < pre.threads[t].pc < fence_pc && (forall|ch: int|
            0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as nat != pre.threads[t].pc),
        ctx.lines()[pre.threads[t].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { .. },
        },
    ensures
        ({
            let (post, word, dst_r, k) = res;
            let lay = plan.layout;
            let ct = t - 128;
            let pc = pre.threads[t].pc as int;
            let (lr, lc) = wg_cell_coord(ctx, plan, ct, 2 * k);
            let (hr, hc) = wg_cell_coord(ctx, plan, ct, 2 * k + 1);
            &&& 0 <= 2 * k + 1 < lay.num_acc() && (dst_r.id as int) < plan.sym_at@[pc].r.len()
            &&& plan.sym_at@[pc + 1] == WgSymFile {
                r: plan.sym_at@[pc].r.update(
                    dst_r.id as int,
                    WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 },
                ),
                ..plan.sym_at@[pc]
            }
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
            &&& (forall|p2: CtaState| #[trigger]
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
                ) ==> p2 == post)
            &&& cta_state_shapes(post, ctx.n_threads()) && cta_threads_well_formed(post)
            &&& post.threads[t] == (ThreadState {
                scalar_ordinal: pre.threads[t].scalar_ordinal + 1,
                ..spec_with_pc(spec_set_r(pre.threads[t], dst_r.id, word), pre.threads[t].pc + 1)
            })
            &&& 0 <= word < 4294967296
            &&& wg_out_bytes_ok(ctx, plan, lr, lc, seq![word % 256, (word / 256) % 256])
            &&& wg_out_bytes_ok(
                ctx,
                plan,
                hr,
                hc,
                seq![(word / 65536) % 256, (word / 16777216) % 256],
            )
            &&& post.packed_regs[t] == pre.packed_regs[t].insert(
                (dst_r.id, 0int),
                contraction_exact_cut(
                    &ctx.inp,
                    lay.lhs_buf as int,
                    lay.rhs_buf as int,
                    Seq::empty(),
                    lr,
                    lc,
                    lay.k_val as nat,
                ),
            ).insert(
                (dst_r.id, 1int),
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
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
                    && post.packed_regs[u] == pre.packed_regs[u])
            &&& post.ideal_regs == pre.ideal_regs && post.smem == pre.smem && post.smem_ideal
                == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads
                == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas
            &&& post.wg_reg_cap == pre.wg_reg_cap && post.next_bulk_group == pre.next_bulk_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history
                == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& (forall|wg: int|
                0 <= wg < pre.wgmma_unfenced_f.len() && wg != t / 128 ==> post.wgmma_unfenced_f[wg]
                    == pre.wgmma_unfenced_f[wg])
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    lemma_epi_pcs_after_exit(ctx, plan);
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    assert(0 <= pc < ctx.lines().len());
    let (dst_r, hi_f, lo_f) = match ctx.lines()[pc] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => (
            dst_r,
            hi_f,
            lo_f,
        ),
        _ => (Reg32 { id: 0 }, RegF32 { id: 0 }, RegF32 { id: 0 }),
    };
    assert((dst_r.id as int) < plan.sym_at@[pc].r.len() && exists|k: int|
        #![trigger pcs.cons_acc_regs@[2 * k]]
        0 <= 2 * k + 1 < pcs.cons_acc_regs@.len() && pcs.cons_acc_regs@[2 * k] == lo_f
            && pcs.cons_acc_regs@[2 * k + 1] == hi_f && plan.sym_at@[pc + 1] == WgSymFile {
            r: plan.sym_at@[pc].r.update(
                dst_r.id as int,
                WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 },
            ),
            ..plan.sym_at@[pc]
        }) by {
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
        reveal(wg_cons_epi_valid);
    }
    let k = choose|k: int|
        #![trigger pcs.cons_acc_regs@[2 * k]]
        0 <= 2 * k + 1 < pcs.cons_acc_regs@.len() && pcs.cons_acc_regs@[2 * k] == lo_f
            && pcs.cons_acc_regs@[2 * k + 1] == hi_f && plan.sym_at@[pc + 1] == WgSymFile {
            r: plan.sym_at@[pc].r.update(
                dst_r.id as int,
                WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 },
            ),
            ..plan.sym_at@[pc]
        };
    lemma_member_target(ctx, t);
    lemma_complete_steps(ctx, plan);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && pre.threads[t].r.len() == ctx.p.reg_r_count as nat && pre.threads[t].f.len()
        == ctx.p.reg_f_count as nat && ctx.members[t].target_arch == ctx.l.target_arch) by {
        reveal(WgCtx::wf);
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        let _ = pre.threads[t];
    }
    assert(plan.epilogue->TmaStoreS2g_fence_pc < plan.pcs.done_label_pc);
    assert(0 <= k && 2 * k + 1 < lay.num_acc() && plan.sym_at@[pc].r.len() == ctx.p.reg_r_count)
        by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        reveal(wg_pcs_valid);
    }
    assert(lay.out_dtype is Bf16) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    }
    super::cons_epi_tma_sync::lemma_epi_no_pending_wgmma(
        ctx,
        plan,
        pre,
        g,
        t,
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
    );
    super::global_address::lemma_wg_out_addr_eq(ctx, plan, ct, 2 * k);
    super::global_address::lemma_wg_out_addr_eq(ctx, plan, ct, 2 * k + 1);
    super::result::lemma_final_acc(ctx, plan, pre, g, t, 2 * k);
    super::result::lemma_final_acc(ctx, plan, pre, g, t, 2 * k + 1);
    super::result::lemma_output_bits(ctx, plan, pre, g, t, 2 * k);
    super::result::lemma_output_bits(ctx, plan, pre, g, t, 2 * k + 1);
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let (post, word) = lemma_epi_cvt_bf16x2_step(cc, pre, t, dst_r, hi_f, lo_f);
    lemma_u32_bf16_halves_bytes(word);
    assert(cta_threads_well_formed(post)) by {
        assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] spec_state_well_formed(
            post.threads[u],
        ) by {
            assert(spec_state_well_formed(pre.threads[u]));
        }
    }
    (post, word, dst_r, k)
}

} // verus!
