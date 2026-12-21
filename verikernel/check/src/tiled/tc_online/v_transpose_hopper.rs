//! Hopper `sm_90a` single-step warp transpose proofs (`LdMatrixX4B16 { trans: false }`
//! and `StMatrixX4B16 { trans: true }`) supporting `v_transpose`.
use super::types::*;
use super::v_transpose_addr::*;
use super::v_transpose_step::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Bundled 2-step Hopper `sm_90a` warp transpose trace (`ldmatrix.x4` -> `stmatrix.x4.trans`).
pub ghost struct HopperTransposeStep {
    pub pre: CtaState,
    pub mid: CtaState,
    pub post: CtaState,
    pub pc_ld: nat,
    pub pc_st: nat,
    pub addr_ld: Reg32,
    pub addr_st: Reg32,
    pub regs_r4: [Reg32; 4],
}

/// Slot `(lane, i, h)` transferred for `(dj, dd) in 0..16 x 0..16`.
pub open spec fn hopper_cell_slot(col_major_quads: bool, dj: int, dd: int) -> (int, int, int) {
    let qj = dj / 8;
    let g = dj % 8;
    let qd = dd / 8;
    let t = dd % 8;
    let i = if col_major_quads {
        qj + 2 * qd
    } else {
        2 * qj + qd
    };
    (4 * g + t / 2, i, t % 2)
}

/// Postcondition cell for `LdMatrixX4B16 { trans: false }` on swizzled `V[j0+dj, d0+dd]`.
pub open spec fn hopper_ld_cell_ok(
    spec: TransposeTileSpec,
    tr: HopperTransposeStep,
    g: int,
    dj: int,
    dd: int,
) -> bool {
    let (lane, i, h) = hopper_cell_slot(spec.col_major_quads, dj, dd);
    let va = spec.v_addr(dj, dd);
    let tid = 32 * g + lane;
    &&& smem_halves(tr.pre.smem).dom().contains(va)
    &&& smem_ideal_typed(Storage::Bf16, tr.pre.smem_ideal, va) is Some
    &&& spec_current_r(tr.mid.threads[tid], tr.regs_r4[i]) matches Ok(word) && 0 <= word <= u32::MAX
        && bf16_half(word as u32, h) == smem_halves(tr.pre.smem)[va]
    &&& tr.mid.packed_regs[tid].get((tr.regs_r4[i].id, h)) == smem_ideal_typed(
        Storage::Bf16,
        tr.pre.smem_ideal,
        va,
    )
}

/// Postcondition cell for `StMatrixX4B16 { trans: true }` into swizzled `V_T[d0+dd, j0+dj]`.
pub open spec fn hopper_st_cell_ok(
    spec: TransposeTileSpec,
    tr: HopperTransposeStep,
    g: int,
    dj: int,
    dd: int,
) -> bool {
    let (lane, i, h) = hopper_cell_slot(spec.col_major_quads, dj, dd);
    let vta = spec.vt_addr(dd, dj);
    let tid = 32 * g + lane;
    &&& smem_halves(tr.post.smem).dom().contains(vta)
    &&& spec_current_r(tr.mid.threads[tid], tr.regs_r4[i]) matches Ok(word) && smem_halves(
        tr.post.smem,
    )[vta] == bf16_half(word as u32, h)
    &&& smem_ideal_typed(Storage::Bf16, tr.post.smem_ideal, vta) == tr.mid.packed_regs[tid].get(
        (tr.regs_r4[i].id, h),
    )
}

/// Step 1 of Hopper `sm_90a` transpose: `LdMatrixX4B16 { trans: false }` on swizzled `V`.
pub proof fn lemma_hopper_ld_v_tile(
    ctx: TransposeWarpCtx,
    spec: TransposeTileSpec,
    tr: HopperTransposeStep,
)
    requires
        spec.hopper_valid(),
        0 <= ctx.g && 32 * ctx.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(tr.pre, ctx.contexts.len()),
        cta_state_shapes(tr.mid, ctx.contexts.len()),
        tr.pc_ld < ctx.lines.len(),
        ctx.lines[tr.pc_ld as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 {
                dst_r4: tr.regs_r4,
                addr_r: tr.addr_ld,
                trans: false,
            },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] tr.pre.threads[32 * ctx.g + p], tr.addr_ld)
                == Ok(spec.hopper_ld_row(p)),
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
    ensures
        forall|dj: int, dd: int|
            0 <= dj < 16 && 0 <= dd < 16 ==> #[trigger] hopper_ld_cell_ok(spec, tr, ctx.g, dj, dd),
{
    let r_ld = Seq::new(32, |p: int| spec.hopper_ld_row(p));
    lemma_cta_step_ldmatrix(
        ctx,
        LdMatrixStepArgs {
            pre: tr.pre,
            post: tr.mid,
            pc: tr.pc_ld,
            dst_r4: tr.regs_r4,
            addr_r: tr.addr_ld,
            trans: false,
            row_addrs: r_ld,
        },
    );
    assert forall|dj: int, dd: int|
        0 <= dj < 16 && 0 <= dd < 16 implies #[trigger] hopper_ld_cell_ok(
        spec,
        tr,
        ctx.g,
        dj,
        dd,
    ) by {
        let (lane, i, h) = lemma_hopper_quad_bij(spec.col_major_quads, dj, dd);
        let (p_ld, c_ld) = warp_mat::matrix_coord(false, lane, i, h);
        lemma_hopper_row_cell(spec, p_ld, c_ld);
        let ma = warp_mat::matrix_addr(r_ld, false, lane, i, h);
        assert(ma == spec.v_addr(dj, dd));
    }
}

/// Step 2 of Hopper `sm_90a` transpose: `StMatrixX4B16 { trans: true }` into swizzled `V_T`.
pub proof fn lemma_hopper_st_vt_tile(
    ctx: TransposeWarpCtx,
    spec: TransposeTileSpec,
    tr: HopperTransposeStep,
)
    requires
        spec.hopper_valid(),
        0 <= ctx.g && 32 * ctx.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(tr.mid, ctx.contexts.len()),
        cta_state_shapes(tr.post, ctx.contexts.len()),
        tr.pc_st < ctx.lines.len(),
        ctx.lines[tr.pc_st as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 {
                addr_r: tr.addr_st,
                vals_r4: tr.regs_r4,
                trans: true,
            },
        }),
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
            tr.mid,
            tr.post,
            ctx.g,
            tr.pc_st,
        ),
    ensures
        forall|dj: int, dd: int|
            0 <= dj < 16 && 0 <= dd < 16 ==> #[trigger] hopper_st_cell_ok(spec, tr, ctx.g, dj, dd),
{
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    lemma_cta_step_stmatrix(
        ctx,
        StMatrixStepArgs {
            pre: tr.mid,
            post: tr.post,
            pc: tr.pc_st,
            vals_r4: tr.regs_r4,
            addr_r: tr.addr_st,
            trans: true,
            row_addrs: r_st,
        },
    );
    assert forall|dj: int, dd: int|
        0 <= dj < 16 && 0 <= dd < 16 implies #[trigger] hopper_st_cell_ok(
        spec,
        tr,
        ctx.g,
        dj,
        dd,
    ) by {
        let (lane, i, h) = lemma_hopper_quad_bij(spec.col_major_quads, dj, dd);
        let (p_st, c_st) = warp_mat::matrix_coord(true, lane, i, h);
        lemma_hopper_row_cell(spec, p_st, c_st);
        let ma = warp_mat::matrix_addr(r_st, true, lane, i, h);
        assert(ma == spec.vt_addr(dd, dj));
    }
}

} // verus!
