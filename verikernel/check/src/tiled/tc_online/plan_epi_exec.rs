//! Executable O(N) hint-free epilogue extractor certifying `tc_epilogue_valid`.
use super::plan_epi::*;
pub use super::plan_epi_store_exec::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// Hint-free epilogue extractor certifying `tc_epilogue_valid`.
#[allow(clippy::type_complexity)]
pub(crate) fn extract_tc_epilogue(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    loop_exit_pc: usize,
) -> (out: Option<(TcEpiPlan, usize, usize, usize, usize, usize, usize, usize)>)
    requires
        geo.feat_dim == 64 || geo.feat_dim == 128,
        geo.d_halves == geo.feat_dim / 64,
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.q_wg_bytes <= 1_048_576,
    ensures
        out is Some ==> {
            let (epi, rcp, bar0, st, fence, bar1, st_if, ret) = out->Some_0;
            forall|pcs: TcPcs|
                pcs.loop_exit_pc == loop_exit_pc && pcs.epi_rcp_pc == rcp && pcs.epi_bar0_pc == bar0
                    && pcs.epi_st_pc == st && pcs.epi_fence_pc == fence && pcs.epi_bar1_pc == bar1
                    && pcs.epi_store_if_pc == st_if && pcs.ret_pc == ret
                    ==> #[trigger] tc_epilogue_valid(lines@, geo, regs, &pcs, &epi)
        },
{
    let o_len: usize = if geo.feat_dim == 64 {
        32
    } else {
        64
    };
    if regs.o_regs.len() != o_len || loop_exit_pc >= lines.len() {
        return None;
    }
    let rcp = loop_exit_pc + 1;
    let st_total: usize = if geo.d_halves == 1 {
        47
    } else {
        95
    };
    let w0_len: usize = if geo.d_halves == 1 {
        1
    } else {
        3
    };
    let w1_len: usize = if geo.n_wgs == 1 {
        0
    } else if geo.d_halves == 1 {
        3
    } else {
        5
    };
    let w_extra: usize = if matches!(geo.backend, TcBackend::Wgmma) {
        1
    } else {
        0
    };
    let need = 3 + o_len + 1 + w_extra + st_total + 2 + 1 + w0_len + w1_len + 2 + 1 + 1;
    if rcp > lines.len() || lines.len() - rcp != need {
        return None;
    }
    let desc_o_r = match &lines[rcp] {
        FlatPtxLine::Inst { inst: KernelInst::LoadParamTensorMap { dst_rd, param_id } } if *param_id
            == geo.o_param_id => *dst_rd,
        _ => return None,
    };
    let inv0_r = match &lines[rcp + 1] {
        FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f, src_f } } if src_f.id
            == regs.l0.id => *dst_f,
        _ => return None,
    };
    let inv1_r = match &lines[rcp + 2] {
        FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f, src_f } } if src_f.id
            == regs.l1.id => *dst_f,
        _ => return None,
    };
    let mut oi: usize = 0;
    while oi < o_len
        invariant
            oi <= o_len,
            o_len == regs.o_regs@.len(),
            rcp as int + 3 + o_len as int <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[rcp as int + 3 + k]]
                0 <= k < oi as int ==> {
                    let o_r = regs.o_regs@[k];
                    let inv_r = if (k % 4) < 2 {
                        inv0_r
                    } else {
                        inv1_r
                    };
                    lines@[rcp as int + 3 + k] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: o_r,
                            lhs_f: o_r,
                            rhs_f32: F32Operand::Reg { reg: inv_r },
                        },
                    })
                },
        decreases o_len - oi,
    {
        let o_r = regs.o_regs[oi];
        let inv_r = if (oi % 4) < 2 {
            inv0_r
        } else {
            inv1_r
        };
        let ok =
            matches!(
            &lines[rcp + 3 + oi],
            FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
                if dst_f.id == o_r.id && lhs_f.id == o_r.id && reg.id == inv_r.id
        );
        if !ok {
            return None;
        }
        oi += 1;
    }
    let bar0 = rcp + 3 + o_len;
    if !matches!(&lines[bar0], FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
        return None;
    }
    let warp_row_r = match geo.backend {
        TcBackend::Wgmma => {
            let warp = regs.warp?;
            match &lines[bar0 + 1] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MadLoU32 {
                        dst_r,
                        a_r,
                        b_u32: U32Operand::Imm { val: 16 },
                        c_r,
                    },
                } if a_r.id == warp.id && c_r.id == regs.lane_lo16.id => *dst_r,
                _ => return None,
            }
        },
        TcBackend::MmaSync => regs.warp_row?,
    };
    let st = bar0 + 1 + w_extra;
    let v0 = match &lines[st] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let v1 = match &lines[st + 1] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let v2 = match &lines[st + 2] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let v3 = match &lines[st + 3] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let lin_r = match &lines[st + 4] {
        FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let swz_r = match &lines[st + 5] {
        FlatPtxLine::Inst { inst: KernelInst::ShrU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let st_addr_r = match &lines[st + 9] {
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let col_r = match &lines[st + 15] {
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let blk_r = if geo.d_halves == 2 {
        match &lines[st + 47] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        col_r
    };
    let fence = st + st_total;
    let bar1 = fence + 1;
    let st_if = bar1 + 1;
    let store_end_pc = st_if + 1 + w0_len + w1_len + 2;
    let ret = store_end_pc + 1;
    let row_tmp_r = if geo.n_wgs == 2 {
        match &lines[st_if + 1 + w0_len] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        col_r
    };
    let src_tmp_r = if geo.d_halves == 2 {
        match &lines[st_if + 2] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else if geo.n_wgs == 2 {
        match &lines[st_if + 1 + w0_len + 1] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        col_r
    };
    let epi = TcEpiPlan {
        desc_o_r,
        inv0_r,
        inv1_r,
        warp_row_r,
        v_regs: [v0, v1, v2, v3],
        blk_r,
        col_r,
        st_addr_r,
        lin_r,
        swz_r,
        row_tmp_r,
        src_tmp_r,
        store_end_pc,
    };
    if !match_epi_st_half(lines, regs, &epi, 0, st) || (geo.d_halves == 2 && !match_epi_st_half(
        lines,
        regs,
        &epi,
        1,
        st + 47,
    )) || !matches!(&lines[fence], FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta })
        || !matches!(&lines[bar1], FlatPtxLine::Inst { inst: KernelInst::BarSync })
        || !match_if_block(lines, st_if, store_end_pc, regs.is_leader) || !match_epi_tma_stores(
        lines,
        geo,
        regs,
        &epi,
        st_if + 1,
        store_end_pc,
    ) || !matches!(&lines[ret], FlatPtxLine::Ret) {
        return None;
    }
    proof {
        reveal(tc_epilogue_valid);
    }
    Some((epi, rcp, bar0, st, fence, bar1, st_if, ret))
}

} // verus!
