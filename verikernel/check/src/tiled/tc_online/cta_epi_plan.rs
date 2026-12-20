//! Epilogue live ranges and facts about the lowered program.
use super::cta_ctx::*;
use super::cta_prologue_aux::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::spec_nd_types::*;
use verikernel_model::effects::element;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// The shared thread invariant keeps the persistent descriptors and
/// the warp row live through the final store.
pub open spec fn tc_epi_live(ctx: TcCtaCtx) -> bool {
    let e = ctx.plan.epi;
    &&& !persist_rd_ids(&ctx.plan.regs).contains(e.desc_o_r.id)
    &&& (ctx.geo().n_wgs == 2 ==> e.row_tmp_r.id != e.warp_row_r.id)
    &&& (ctx.geo().n_wgs == 2 || ctx.geo().d_halves == 2 ==> e.src_tmp_r.id != e.warp_row_r.id)
}

/// Every well-formed plan establishes `tc_epi_live` via `tc_regs_disjoint`.
pub proof fn lemma_epi_live(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        tc_epi_live(ctx),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_regs_disjoint);
}

/// A 64-element inner dimension with a 128-byte swizzle must use two-byte elements.
pub proof fn lemma_epi_dtype(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.sp().out_dtype is Bf16,
{
    assert(tma_axis_count(64, 1) == 64) by (compute);
    assert(element::width(Storage::F32) == 4) by (compute);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    let id = ctx.geo().o_map_id as int;
    let m = ctx.l.tensor_maps@[id];
    let dt = ctx.sp().out_dtype;
    assert(tensor_map_valid(&ctx.s, &ctx.l, id)) by {
        reveal(binding);
        reveal(parameters_valid);
    }
    assert(m.swizzle == SwizzleKind::Xor128B);
    assert(m.box_dims@ == seq![64u32, 64u32, 1u32, 1u32]);
    assert(m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]);
    assert(m.box_dims@[0] == 64 && m.elem_strides@[0] == 1);
    assert(tma_axis_count(m.box_dims@[0], m.elem_strides@[0]) == 64);
    assert(ctx.s.domain.buffers@[m.buf_id as int].dtype == dt);
    assert(64 * element::width(dt) == 128);
    if dt is F32 {
        assert(element::width(dt) == 4);
    }
}

/// Keep instruction proofs independent of unrelated launch and prologue constraints.
pub proof fn lemma_epi_geometry(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.members().len() == ctx.n_threads(),
        ctx.n_threads() == 128 * (ctx.geo().n_wgs as nat),
        2 <= ctx.geo().stages <= 8,
        ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2,
        ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2,
        ctx.geo().br == 64 * ctx.geo().n_wgs && ctx.geo().feat_dim == 64 * ctx.geo().d_halves,
        ctx.geo().o_reg_count() == 32 * ctx.geo().d_halves,
        ctx.plan.regs.o_regs@.len() == ctx.geo().o_reg_count(),
        ctx.geo().q_bytes <= ctx.geo().arena_bytes,
        ctx.arena_base() + ctx.geo().arena_bytes <= 4294967296,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region) is Some,
        0 <= ctx.q_cta_row0() && ctx.q_cta_row0() + ctx.geo().br == ctx.kv_limit()
            <= ctx.geo().seq_len <= 4096,
        0 <= ctx.cta_head() < ctx.geo().heads,
        0 <= ctx.cta_batch() < ctx.geo().batch,
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_cta_ctx_coords(ctx);
}

proof fn lemma_epi_body(body: Seq<KernelStmt>, start: nat, p: &KernelProgram, hw: HwNumericProfile)
    requires
        spec_body_regs_and_arch_ok(body, p, hw),
    ensures
        forall|i: int|
            0 <= i < spec_lower_body(body, start).len() ==> match #[trigger] spec_lower_body(
                body,
                start,
            )[i] {
                FlatPtxLine::Inst { inst } => spec_inst_regs_and_arch_ok(inst, p, hw),
                FlatPtxLine::Ret => false,
                _ => true,
            },
    decreases body,
{
    if body.len() > 0 {
        let rest = body.skip(1);
        match body[0] {
            KernelStmt::Inst { inst, .. } => {
                let need = match inst {
                    KernelInst::MbarrierWaitParity { .. } => 1nat,
                    _ => 0nat,
                };
                lemma_epi_body(rest, start + need, p, hw);
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let t_need = spec_label_need(then_body@);
                if else_body@.len() == 0 {
                    lemma_epi_body(then_body@, start + 1, p, hw);
                    lemma_epi_body(rest, start + 1 + t_need, p, hw);
                } else {
                    let e_need = spec_label_need(else_body@);
                    lemma_epi_body(then_body@, start + 2, p, hw);
                    lemma_epi_body(else_body@, start + 2 + t_need, p, hw);
                    lemma_epi_body(rest, start + 2 + t_need + e_need, p, hw);
                }
            },
            KernelStmt::WhileLtU32 { body: loop_body, .. } => {
                let b_need = spec_label_need(loop_body@);
                lemma_epi_body(loop_body@, start + 2, p, hw);
                lemma_epi_body(rest, start + 2 + b_need, p, hw);
            },
        }
    }
}

pub proof fn lemma_epi_lines(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        forall|i: int|
            0 <= i < ctx.lines().len() - 1 ==> match #[trigger] ctx.lines()[i] {
                FlatPtxLine::Ret => false,
                FlatPtxLine::Inst { inst } => spec_inst_regs_and_arch_ok(
                    inst,
                    &ctx.p,
                    spec_hw_profile(ctx.l.target_arch),
                ),
                _ => true,
            },
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_body(ctx.p.body@, 1, &ctx.p, spec_hw_profile(ctx.l.target_arch));
    let body = spec_lower_body(ctx.p.body@, 1);
    assert(ctx.lines() == body.push(FlatPtxLine::Ret));
    assert forall|i: int| 0 <= i < ctx.lines().len() - 1 implies #[trigger] ctx.lines()[i]
        == body[i] by {}
}

pub proof fn lemma_epi_layout(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        tc_epilogue_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.epi),
        ({
            let p = ctx.plan.pcs;
            &&& p.bar0_pc < p.loop_hdr_pc < p.stage2_pc < p.advance_pc < p.loop_exit_pc
            &&& p.rescale_pc + 8 <= p.loop_exit_pc
            &&& p.loop_exit_pc + 1 == p.epi_rcp_pc
            &&& p.epi_rcp_pc + 3 + ctx.geo().o_reg_count() == p.epi_bar0_pc
            &&& p.epi_st_pc as int == p.epi_bar0_pc + (if ctx.geo().backend == TcBackend::Wgmma {
                2int
            } else {
                1int
            })
            &&& p.epi_fence_pc as int == p.epi_st_pc + 48 * ctx.geo().d_halves - 1
            &&& p.epi_bar1_pc == p.epi_fence_pc + 1
            &&& p.epi_store_if_pc == p.epi_bar1_pc + 1
            &&& p.epi_store_if_pc + 4 <= ctx.plan.epi.store_end_pc
            &&& ctx.plan.epi.store_end_pc + 1 == p.ret_pc && p.ret_pc + 1 == ctx.lines().len()
            &&& ctx.lines()[p.loop_exit_pc as int] is Label
            &&& (ctx.geo().backend == TcBackend::Wgmma ==> ctx.plan.lp.vt_fence_pc
                <= ctx.plan.lp.vt_bar_post_pc < p.loop_exit_pc)
        }),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_epilogue_valid);
    reveal(tc_loop_bounds_valid);
    if ctx.geo().backend == TcBackend::Wgmma {
        reveal(tc_wgmma_loop_valid);
        reveal(wgmma_vt_block_valid);
    } else {
        reveal(tc_mma_loop_valid);
    }
}

} // verus!
