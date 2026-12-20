//! End-to-end shared-memory tile transpose theorems over `cta_step_warp`,
//! `tma_swizzle_addr`, and `general_wgmma_half_addr`:
//! (a) Hopper `sm_90a`: `LdMatrixX4B16 { trans: false }` -> `StMatrixX4B16 { trans: true }`
//!     on `Xor128B`-swizzled `V` -> `V_T` matches `general_wgmma_half_addr(..., Xor128B, ...)`;
//! (b) Blackwell `sm_120a`: `LdMatrixX4B16 { trans: true }` on `Xor128B`/`Xor64B`-swizzled
//!     `V` loads exact BF16 halves and `packed_regs` ideals directly into `b_slot(k, col)`.
use super::types::*;
use super::v_transpose_addr::*;
use super::v_transpose_hopper::*;
use super::v_transpose_step::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp_matrix::matrix as wm_proofs;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Bundled 1-step Blackwell `sm_120a` on-the-fly transposed load (`ldmatrix.x4.trans`).
pub ghost struct BlackwellLoadStep {
    pub pre: CtaState,
    pub post: CtaState,
    pub pc_ld: nat,
    pub addr_ld: Reg32,
    pub dst_r4: [Reg32; 4],
    pub panel2: bool,
}

/// Per-`(dj, dd)` Hopper `WgmmaMmaAsyncRsBf16` (`!trans_b`) operand-B correspondence.
pub open spec fn hopper_wgmma_vt_cell_ok(
    ctx: TransposeWarpCtx,
    spec: TransposeTileSpec,
    tr: HopperTransposeStep,
    desc_b: int,
    dj: int,
    dd: int,
) -> bool {
    let wa = general_wgmma_half_addr(&ctx.l, ctx.place, desc_b, spec.vt_rows, spec.d0 + dd, dj);
    let va = spec.v_addr(dj, dd);
    &&& wa == spec.vt_addr(dd, dj)
    &&& smem_halves(tr.post.smem).dom().contains(wa)
    &&& smem_halves(tr.post.smem)[wa] == smem_halves(tr.pre.smem)[va]
    &&& smem_ideal_typed(Storage::Bf16, tr.post.smem_ideal, wa) == smem_ideal_typed(
        Storage::Bf16,
        tr.pre.smem_ideal,
        va,
    )
}

/// Per-`(k, col)` Blackwell `MmaSyncBf16M16N8K16` B-fragment `b_slot(k, col)` correspondence.
pub open spec fn blackwell_bfrag_cell_ok(
    spec: TransposeTileSpec,
    tr: BlackwellLoadStep,
    g: int,
    k: int,
    col: int,
) -> bool {
    let (lane, bi, h) = b_slot(k, col);
    let tid = 32 * g + lane;
    let va0 = spec.v_addr(k, col);
    &&& smem_halves(tr.pre.smem).dom().contains(va0)
    &&& spec_current_r(tr.post.threads[tid], tr.dst_r4[bi]) matches Ok(w0) && 0 <= w0 <= u32::MAX
        && bf16_half(w0 as u32, h) == smem_halves(tr.pre.smem)[va0]
    &&& tr.post.packed_regs[tid].get((tr.dst_r4[bi].id, h)) == smem_ideal_typed(
        Storage::Bf16,
        tr.pre.smem_ideal,
        va0,
    )
    &&& (tr.panel2 ==> {
        let va1 = spec.v_addr(k, 8 + col);
        &&& smem_halves(tr.pre.smem).dom().contains(va1)
        &&& spec_current_r(tr.post.threads[tid], tr.dst_r4[2 + bi]) matches Ok(w1) && 0 <= w1
            <= u32::MAX && bf16_half(w1 as u32, h) == smem_halves(tr.pre.smem)[va1]
        &&& tr.post.packed_regs[tid].get((tr.dst_r4[2 + bi].id, h)) == smem_ideal_typed(
            Storage::Bf16,
            tr.pre.smem_ideal,
            va1,
        )
    })
}

/// End-to-end Hopper `sm_90a` theorem: `LdMatrixX4B16 { trans: false }` on `Xor128B`-swizzled `V`
/// followed by `StMatrixX4B16 { trans: true }` into `Xor128B`-swizzled `V_T` populates
/// `general_wgmma_half_addr(&ctx.l, ctx.place, desc_b, spec.vt_rows, spec.d0 + dd, dj)` with
/// exact bit-identical BF16 halves and `smem_ideal` Cuts of `V[j0 + dj, d0 + dd]`.
pub proof fn lemma_hopper_v_transpose_wgmma(
    ctx: TransposeWarpCtx,
    spec: TransposeTileSpec,
    tr: HopperTransposeStep,
    desc_b: int,
)
    requires
        spec.hopper_valid(),
        0 <= ctx.g && 32 * ctx.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(tr.pre, ctx.contexts.len()),
        cta_state_shapes(tr.mid, ctx.contexts.len()),
        cta_state_shapes(tr.post, ctx.contexts.len()),
        placement::general_binding(&ctx.l, ctx.place, ctx.rid_vt) == Some(ctx.range_vt),
        ctx.range_vt.base % 128 == 0,
        ctx.range_vt.base <= spec.vt_base,
        spec.vt_base + spec.vt_rows * (2 * spec.vt_stride) <= ctx.range_vt.base
            + ctx.range_vt.bytes,
        desc_b == encode_general_wgmma_desc(
            spec.vt_base + 2 * spec.j0,
            16,
            8 * (2 * spec.vt_stride),
            spec.sw_vt,
        ),
        tr.pc_ld < ctx.lines.len() && tr.pc_st < ctx.lines.len(),
        ctx.lines[tr.pc_ld as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 {
                dst_r4: tr.regs_r4,
                addr_r: tr.addr_ld,
                trans: false,
            },
        }),
        ctx.lines[tr.pc_st as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 {
                addr_r: tr.addr_st,
                vals_r4: tr.regs_r4,
                trans: true,
            },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] tr.pre.threads[32 * ctx.g + p], tr.addr_ld)
                == Ok(spec.hopper_ld_row(p)),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] tr.mid.threads[32 * ctx.g + p], tr.addr_st)
                == Ok(spec.hopper_st_row(p)),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            tr.pre,
            tr.mid,
            ctx.g,
            tr.pc_ld,
        ),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            tr.mid,
            tr.post,
            ctx.g,
            tr.pc_st,
        ),
    ensures
        forall|dj: int, dd: int|
            0 <= dj < 16 && 0 <= dd < 16 ==> #[trigger] hopper_wgmma_vt_cell_ok(
                ctx,
                spec,
                tr,
                desc_b,
                dj,
                dd,
            ),
{
    reveal(TransposeTileSpec::hopper_valid);
    lemma_hopper_ld_v_tile(ctx, spec, tr);
    lemma_hopper_st_vt_tile(ctx, spec, tr);
    assert forall|dj: int, dd: int|
        0 <= dj < 16 && 0 <= dd < 16 implies #[trigger] hopper_wgmma_vt_cell_ok(
        ctx,
        spec,
        tr,
        desc_b,
        dj,
        dd,
    ) by {
        assert(hopper_ld_cell_ok(spec, tr, ctx.g, dj, dd));
        assert(hopper_st_cell_ok(spec, tr, ctx.g, dj, dd));
        lemma_general_wgmma_row_swizzled(
            &ctx.l,
            ctx.place,
            ctx.rid_vt,
            ctx.range_vt,
            spec.vt_base,
            2 * spec.j0,
            spec.sw_vt,
            spec.vt_rows,
            spec.d0 + dd,
            dj,
        );
        assert(general_wgmma_half_addr(&ctx.l, ctx.place, desc_b, spec.vt_rows, spec.d0 + dd, dj)
            == spec.vt_addr(dd, dj)) by {
            reveal(TransposeTileSpec::vt_addr);
            let sw_period = 2 * spec.vt_stride;
            let lin_row = spec.vt_base + (spec.d0 + dd) * sw_period + 2 * spec.j0 + 16 * (dj / 8);
            assert(lin_row + 2 * (dj % 8) == spec.vt_base + ((spec.d0 + dd) * spec.vt_stride + (
            spec.j0 + dj)) * 2) by (nonlinear_arith)
                requires
                    sw_period == 2 * spec.vt_stride,
                    lin_row == spec.vt_base + (spec.d0 + dd) * sw_period + 2 * spec.j0 + 16 * (dj
                        / 8),
                    dj == 8 * (dj / 8) + (dj % 8),
            ;
        }
    }
}

/// Blackwell `sm_120a` theorem: `LdMatrixX4B16 { trans: true }` on `Xor128B`/`Xor64B`-swizzled `V`
/// loads exact `V[j0 + k, d0 + col]` BF16 halves and `packed_regs` ideals directly into
/// `MmaSyncBf16M16N8K16` B-fragment `b_slot(k, col)` (and second panel `d0 + 8 + col` if `panel2`).
pub proof fn lemma_blackwell_ld_v_trans_bfrag(
    ctx: TransposeWarpCtx,
    spec: TransposeTileSpec,
    tr: BlackwellLoadStep,
)
    requires
        spec.blackwell_valid(tr.panel2),
        0 <= ctx.g && 32 * ctx.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(tr.pre, ctx.contexts.len()),
        cta_state_shapes(tr.post, ctx.contexts.len()),
        tr.pc_ld < ctx.lines.len(),
        ctx.lines[tr.pc_ld as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { dst_r4: tr.dst_r4, addr_r: tr.addr_ld, trans: true },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] tr.pre.threads[32 * ctx.g + p], tr.addr_ld)
                == Ok(spec.blackwell_ld_row(p, tr.panel2)),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            tr.pre,
            tr.post,
            ctx.g,
            tr.pc_ld,
        ),
    ensures
        forall|k: int, col: int|
            0 <= k < 16 && 0 <= col < 8 ==> #[trigger] blackwell_bfrag_cell_ok(
                spec,
                tr,
                ctx.g,
                k,
                col,
            ),
{
    reveal(TransposeTileSpec::blackwell_valid);
    let r = Seq::new(32, |p: int| spec.blackwell_ld_row(p, tr.panel2));
    lemma_cta_step_ldmatrix(
        ctx,
        LdMatrixStepArgs {
            pre: tr.pre,
            post: tr.post,
            pc: tr.pc_ld,
            dst_r4: tr.dst_r4,
            addr_r: tr.addr_ld,
            trans: true,
            row_addrs: r,
        },
    );
    assert forall|k: int, col: int|
        0 <= k < 16 && 0 <= col < 8 implies #[trigger] blackwell_bfrag_cell_ok(
        spec,
        tr,
        ctx.g,
        k,
        col,
    ) by {
        let (lane, bi, h) = b_slot(k, col);
        lemma_blackwell_b_slot_cell(spec, tr.panel2, k, col, 0);
        let ma0 = warp_mat::matrix_addr(r, true, lane, bi, h);
        assert(ma0 == spec.v_addr(k, col));
        if tr.panel2 {
            lemma_blackwell_b_slot_cell(spec, tr.panel2, k, col, 1);
            let ma1 = warp_mat::matrix_addr(r, true, lane, 2 + bi, h);
            assert(ma1 == spec.v_addr(k, 8 + col));
        }
    }
}

} // verus!
