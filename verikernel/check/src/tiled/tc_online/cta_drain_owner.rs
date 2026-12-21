//! The only warp writes before output reuse come from the transpose.
use super::cta_ctx::*;
use super::cta_drain_scope::*;
use super::cta_drain_step::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_plan_s2::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scope::*;
use super::cta_wgmma::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::{matrix as warp_mat, rounds};
use vstd::prelude::*;

verus! {

pub open spec fn tc_vt_writer_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    ctx.geo().backend == TcBackend::Wgmma && ctx.plan.lp.vt_start_pc <= pc
        <= ctx.plan.lp.vt_fence_pc
}

pub proof fn lemma_tc_writer_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        tc_vt_writer_pc(ctx, pc),
    ensures
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) ==> hopper_vt_alu_pc(ctx, pc)
            || pc == ctx.plan.lp.vt_fence_pc,
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    if !hopper_vt_alu_pc(ctx, pc) && pc != ctx.plan.lp.vt_fence_pc {
        let (s, j) = choose|s: int, j: int|
            #![trigger vt_ld_pc(ctx, s, j)]
            #![trigger vt_st_pc(ctx, s, j)]
            0 <= s < tc_vt_spw(ctx.geo()) && 0 <= j < 4 && (pc == vt_ld_pc(ctx, s, j) || pc
                == vt_st_pc(ctx, s, j));
        let _ = lemma_vt_matrix_lines(ctx, s, j);
    }
}

proof fn lemma_mma_no_store(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        mma_in_range(ctx.plan.pcs, pc),
    ensures
        !(ctx.lines()[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { .. },
        }),
{
    if mma_in_s1(ctx.plan.pcs, pc) {
        lemma_mma_s1_inst(ctx, pc as int);
    } else {
        lemma_mma_s2_inst(ctx, pc as int);
    }
}

pub proof fn lemma_tc_warp_access(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        pc < ctx.lines().len(),
        pc <= ctx.plan.pcs.epi_bar0_pc,
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp),
    ensures
        ({
            let line = ctx.lines()[pc as int];
            &&& (line is Inst && line->Inst_inst is StMatrixX4B16 ==> tc_vt_writer_pc(ctx, pc)
                && line->Inst_inst->StMatrixX4B16_trans)
            &&& (tc_vt_writer_pc(ctx, pc) ==> pc < ctx.plan.lp.vt_fence_pc && line is Inst && (
            line->Inst_inst is StMatrixX4B16 || line->Inst_inst is LdMatrixX4B16))
        }),
{
    lemma_epi_layout(ctx);
    lemma_tc_collective_scope(ctx, pc);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_hopper_pcs_order(ctx);
    }
    if rescaling_in_range(ctx.plan.pcs, pc) {
        lemma_rescaling_line_scope(ctx, pc);
    } else if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_no_store(ctx, pc);
    } else {
        lemma_hopper_pc_classify(ctx, pc);
        let (s, j) = choose|s: int, j: int|
            #![trigger vt_ld_pc(ctx, s, j)]
            #![trigger vt_st_pc(ctx, s, j)]
            0 <= s < tc_vt_spw(ctx.geo()) && 0 <= j < 4 && (pc == vt_ld_pc(ctx, s, j) || pc
                == vt_st_pc(ctx, s, j));
        let _ = lemma_vt_matrix_lines(ctx, s, j);
    }
}

proof fn lemma_matrix_owners(rows: Seq<int>, post: CtaState, base: int)
    requires
        0 <= base,
        forall|p: int| 0 <= p < 32 ==> (#[trigger] rows[p]) % 16 == 0,
        forall|l: int, i: int, h: int|
            0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                let a = #[trigger] warp_mat::matrix_addr(rows, true, l, i, h);
                post.smem_unpublished_generic.get(a) == Some((base + l) as nat)
                    && post.smem_unpublished_generic.get(a + 1) == Some((base + l) as nat)
            },
    ensures
        forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(a) && (warp_mat::footprint(rows).contains(
                a,
            ) || warp_mat::footprint(rows).contains(a - 1)) ==> base
                <= post.smem_unpublished_generic[a] < base + 32,
{
    let fp = warp_mat::footprint(rows);
    assert forall|a: int| #[trigger]
        post.smem_unpublished_generic.dom().contains(a) && (fp.contains(a) || fp.contains(
            a - 1,
        )) implies base <= post.smem_unpublished_generic[a] < base + 32 by {
        let b = if fp.contains(a) {
            a
        } else {
            a - 1
        };
        let p = choose|p: int| warp_mat::in_row(rows, p, b);
        let col = (b - rows[p]) / 2;
        assert(rows[p] % 16 == 0);
        crate::model_proofs::warp_matrix::matrix::lemma_matrix_slot(true, p, col);
        let (l, i, h) = warp_mat::matrix_slot(true, p, col);
        assert(warp_mat::matrix_addr(rows, true, l, i, h) == b);
        assert(post.smem_unpublished_generic.get(a) == Some((base + l) as nat));
    }
}

pub proof fn lemma_tc_warp_owners(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, pc: nat)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.members().len()),
        cta_state_shapes(post, ctx.members().len()),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
        pc <= ctx.plan.pcs.epi_bar0_pc,
    ensures
        forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(a) ==> post.smem_unpublished_generic.get(a)
                == pre.smem_unpublished_generic.get(a) || (tc_vt_writer_pc(ctx, pc) && 32 * w
                <= post.smem_unpublished_generic[a] < 32 * w + 32),
        forall|t: int|
            0 <= t < ctx.members().len() && !(32 * w <= t < 32 * w + 32)
                ==> #[trigger] post.threads[t] == pre.threads[t],
        tc_vt_writer_pc(ctx, pc) ==> forall|t: int|
            32 * w <= t < 32 * w + 32 ==> (#[trigger] post.threads[t]).pc == pc + 1,
{
    lemma_tc_warp_scope(ctx, pre, post, w, pc);
    lemma_tc_warp_access(ctx, pc);
    let b = 32 * w;
    let lanes = pre.threads.subrange(b, b + 32);
    let next = post.threads.subrange(b, b + 32);
    reveal(cta_step_warp);
    if tc_vt_writer_pc(ctx, pc) {
        assert forall|t: int| b <= t < b + 32 implies (#[trigger] post.threads[t]).pc == pc + 1 by {
            assert(lanes[t - b] == pre.threads[t]);
            assert(next[t - b] == post.threads[t]);
        }
    }
    if let FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, .. } } =
        ctx.lines()[pc as int] {
        let ws = rounds::WarpState {
            threads: lanes,
            ideals: Seq::new(
                32,
                |l: int| IdealValues { regs: pre.ideal_regs[b + l], words: pre.global_ideal },
            ),
            traces: pre.events.subrange(b, b + 32),
        };
        let rows = warp_mat::rows(ws, addr_r);
        let rid = choose|rid: u32|
            match #[trigger] placement::general_binding(&ctx.l, ctx.place(), rid) {
                Some(range) => warp_mat::valid_rows(range, ws, addr_r),
                None => false,
            };
        assert(warp_mat::valid_rows(
            placement::general_binding(&ctx.l, ctx.place(), rid)->Some_0,
            ws,
            addr_r,
        ));
        lemma_matrix_owners(rows, post, b);
        assert forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(
                a,
            ) implies post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
            || b <= post.smem_unpublished_generic[a] < b + 32 by {
            let fp = warp_mat::footprint(rows);
            if !fp.contains(a) && !fp.contains(a - 1) {
                assert(post.smem_ideal.get(a) == pre.smem_ideal.get(a));
            }
        }
    }
}

} // verus!
