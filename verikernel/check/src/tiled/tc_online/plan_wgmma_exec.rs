//! Executable O(N) Hopper (`sm_90a`) WGMMA top-level loop matcher certifying
//! `tc_wgmma_loop_valid`.
use super::plan_loop_shared::*;
use super::plan_loop_shared_exec::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::plan_wgmma_s1_exec::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Certify the complete Hopper `sm_90a` WGMMA loop body (`tc_wgmma_loop_valid`).
pub(crate) fn match_wgmma_loop(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    lp: &TcLoopPlan,
) -> (ok: bool)
    requires
        geo.feat_dim == 64 || geo.feat_dim == 128,
        geo.d_halves == geo.feat_dim / 64,
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.kv_tile_bytes <= 1_048_576,
    ensures
        ok ==> tc_wgmma_loop_valid(lines@, geo, regs, pcs, lp),
{
    if !matches!(geo.backend, TcBackend::Wgmma) || (geo.n_wgs == 2 && geo.feat_dim == 64)
        || lp.lsc.len() != 16 || lp.s_regs.len() != 32 {
        return false;
    }
    let (Some(dp), Some(gwarp), Some(dvt0), Some(da_s)) = (
        lp.is_diag_p,
        regs.gwarp,
        regs.dvt0,
        lp.da_s,
    ) else {
        return false;
    };
    if pcs.loop_hdr_pc > lines.len() || lines.len() - pcs.loop_hdr_pc < 10 || pcs.loop_body_pc
        != pcs.loop_hdr_pc + 3 || lp.pref_if_end >= lines.len() || pcs.wait_full_pc
        != lp.pref_if_end + 1 || pcs.wait_full_pc > lines.len() || lines.len() - pcs.wait_full_pc
        < 9 || pcs.stage1_pc != pcs.wait_full_pc + 9 {
        return false;
    }
    if !match_loop_bounds(
        lines,
        geo,
        regs,
        lp,
        pcs.loop_hdr_pc,
        pcs.loop_latch_pc,
        pcs.loop_exit_pc,
    ) || !match_loop_prefetch(lines, geo, regs, lp, pcs.loop_body_pc) || !match_loop_wait_full(
        lines,
        geo,
        regs,
        lp,
        pcs.wait_full_pc,
        lp.lsc[2],
    ) || !match_wgmma_stage1(lines, geo, regs, lp, pcs.stage1_pc, pcs.after_s1_pc) {
        return false;
    }
    let spw: usize = if geo.feat_dim == 128 && geo.n_wgs == 1 {
        2
    } else {
        1
    };
    let vt0 = lp.vt_start_pc;
    let vt_ok = if geo.n_wgs == 2 {
        lp.vt_bar_pre_pc == Some(pcs.after_s1_pc) && pcs.after_s1_pc < lines.len() && vt0
            == pcs.after_s1_pc + 1
            && matches!(&lines[pcs.after_s1_pc], FlatPtxLine::Inst { inst: KernelInst::BarSync })
    } else {
        lp.vt_bar_pre_pc.is_none() && vt0 == pcs.after_s1_pc
    };
    if !vt_ok || vt0 >= lines.len()
        || !matches!(&lines[vt0], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
            if dst_r.id == lp.lsc[13].id && lhs_r.id == regs.arena_base.id && *val == geo.vt_off) {
        return false;
    }
    if spw == 1 {
        if lines.len() - vt0 < 74 || lp.vt_fence_pc != vt0 + 70 || !match_vt_strip(
            lines,
            regs,
            &lp.lsc,
            gwarp,
            vt0 + 1,
        ) {
            return false;
        }
    } else {
        if lines.len() - vt0 < 146 || lp.vt_fence_pc != vt0 + 142
            || !matches!(&lines[vt0 + 1], FlatPtxLine::Inst { inst: KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 2 } } }
                if dst_r.id == lp.lsc[11].id && lhs_r.id == gwarp.id)
            || !match_vt_strip(lines, regs, &lp.lsc, lp.lsc[11], vt0 + 2)
            || !matches!(&lines[vt0 + 71], FlatPtxLine::Inst { inst: KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 2 } } }
                if dst_r.id == lp.lsc[11].id && lhs_r.id == gwarp.id)
            || !matches!(&lines[vt0 + 72], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } } }
                if dst_r.id == lp.lsc[11].id && lhs_r.id == lp.lsc[11].id)
            || !match_vt_strip(lines, regs, &lp.lsc, lp.lsc[11], vt0 + 73) {
            return false;
        }
    }
    if lp.vt_bar_post_pc != lp.vt_fence_pc + 1 || lp.wgmma_wait_s1_pc != lp.vt_fence_pc + 2
        || pcs.arrive_ce_pc != lp.vt_fence_pc + 3 || pcs.arrive_ce_pc >= lines.len()
        || !matches!(&lines[lp.vt_fence_pc], FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta })
        || !matches!(&lines[lp.vt_bar_post_pc], FlatPtxLine::Inst { inst: KernelInst::BarSync })
        || !matches!(&lines[lp.wgmma_wait_s1_pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } })
        || !matches!(&lines[pcs.arrive_ce_pc], FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } } } if addr.id == lp.lsc[15].id) {
        return false;
    }
    let sc = pcs.scale_pc;
    if sc != pcs.arrive_ce_pc + 1 || sc > lines.len() || lines.len() - sc < 164 {
        return false;
    }
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            lp.s_regs@.len() == 32,
            sc as int + 33 < lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[sc as int + k]]
                0 <= k < i as int ==> lines@[sc as int + k] == (FlatPtxLine::Inst {
                    inst: KernelInst::MulRnF32 {
                        dst_f: lp.s_regs@[k],
                        lhs_f: lp.s_regs@[k],
                        rhs_f32: tc_inv_sqrt_op(geo.feat_dim),
                    },
                }),
        decreases 32 - i,
    {
        let sr = lp.s_regs[i];
        let ok =
            matches!(&lines[sc + i], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } }
            if dst_f.id == sr.id && lhs_f.id == sr.id && match_inv_sqrt_op(rhs_f32, geo.feat_dim));
        if !ok {
            return false;
        }
        i += 1;
    }
    if !matches!(&lines[sc + 32], FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Ge, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_p.id == dp.id && lhs_r.id == regs.kv_j.id && reg.id == regs.q_wg_row0.id)
        || lp.mask1_if_pc != Some(sc + 33) || lp.mask1_end_pc != Some(sc + 130)
        || !match_wgmma_mask_block(lines, regs, lp, sc + 33, sc + 130, TC_NEG_16)
        || !match_local_max(lines, &lp.s_regs, lp.f_sc, sc + 131) || pcs.max_shfl0_pc != sc + 163
        || !match_max_and_rescale(
        lines,
        regs,
        lp,
        pcs.max_shfl0_pc,
        pcs.max_shfl1_pc,
        pcs.rescale_pc,
    ) {
        return false;
    }
    let ex = pcs.ex2_pc;
    if regs.o_regs.len() > 64 || pcs.rescale_pc > lines.len() || lines.len() - pcs.rescale_pc < 12
        + regs.o_regs.len() || ex != pcs.rescale_pc + 12 + regs.o_regs.len() || ex > lines.len()
        || lines.len() - ex < 228 {
        return false;
    }
    let mut j: usize = 0;
    while j < 32
        invariant
            j <= 32,
            lp.s_regs@.len() == 32,
            ex as int + 96 < lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[ex as int + 3 * k]]
                0 <= k < j as int ==> {
                    let q = ex as int + 3 * k;
                    let sr = lp.s_regs@[k];
                    let mr = if (k % 4) < 2 {
                        regs.m0
                    } else {
                        regs.m1
                    };
                    &&& lines@[q] == (FlatPtxLine::Inst {
                        inst: KernelInst::SubRnF32 { dst_f: sr, lhs_f: sr, rhs_f: mr },
                    })
                    &&& lines@[q + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: sr,
                            lhs_f: sr,
                            rhs_f32: tc_inv_log2_op(),
                        },
                    })
                    &&& lines@[q + 2] == (FlatPtxLine::Inst {
                        inst: KernelInst::Ex2ApproxF32 { dst_f: sr, src_f: sr, ftz: true },
                    })
                },
        decreases 32 - j,
    {
        let q = ex + 3 * j;
        let sr = lp.s_regs[j];
        let mr = if (j % 4) < 2 {
            regs.m0
        } else {
            regs.m1
        };
        let ok =
            matches!(&lines[q], FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } }
                if dst_f.id == sr.id && lhs_f.id == sr.id && rhs_f.id == mr.id)
            && matches!(&lines[q + 1], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } }
                if dst_f.id == sr.id && lhs_f.id == sr.id && match_inv_log2_op(rhs_f32))
            && matches!(&lines[q + 2], FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } }
                if dst_f.id == sr.id && src_f.id == sr.id);
        if !ok {
            return false;
        }
        j += 1;
    }
    if lp.mask2_if_pc != Some(ex + 96) || lp.mask2_end_pc != Some(ex + 193)
        || !match_wgmma_mask_block(lines, regs, lp, ex + 96, ex + 193, 0)
        || !matches!(&lines[ex + 194], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } } if dst_f.id == lp.f_sc[0].id)
        || !matches!(&lines[ex + 195], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } } if dst_f.id == lp.f_sc[1].id) {
        return false;
    }
    let mut k: usize = 0;
    while k < 32
        invariant
            k <= 32,
            lp.s_regs@.len() == 32,
            ex as int + 228 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|m: int|
                #![trigger lines@[ex as int + 196 + m]]
                0 <= m < k as int ==> {
                    let acc = if (m % 4) < 2 {
                        lp.f_sc[0]
                    } else {
                        lp.f_sc[1]
                    };
                    lines@[ex as int + 196 + m] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddRnF32 {
                            dst_f: acc,
                            lhs_f: acc,
                            rhs_f32: F32Operand::Reg { reg: lp.s_regs@[m] },
                        },
                    })
                },
        decreases 32 - k,
    {
        let acc = if (k % 4) < 2 {
            lp.f_sc[0]
        } else {
            lp.f_sc[1]
        };
        let ok =
            matches!(&lines[ex + 196 + k], FlatPtxLine::Inst { inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
            if dst_f.id == acc.id && lhs_f.id == acc.id && reg.id == lp.s_regs[k].id);
        if !ok {
            return false;
        }
        k += 1;
    }
    let s2 = pcs.stage2_pc;
    if pcs.sum_shfl0_pc != ex + 228 || !match_sum_and_pack(
        lines,
        regs,
        lp,
        pcs.sum_shfl0_pc,
        pcs.sum_shfl1_pc,
        pcs.pack_pc,
    ) || pcs.pack_pc > lines.len() || lines.len() - pcs.pack_pc < 16 || s2 != pcs.pack_pc + 16 || s2
        > lines.len() || lines.len() - s2 < 10 || pcs.advance_pc != s2 + 10 || lp.wgmma_wait_s2_pc
        != s2 + 9 || !matches!(&lines[s2], FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
        || !match_wgmma_rs(
        lines,
        s2 + 1,
        &regs.o_regs,
        [lp.lsc[0], lp.lsc[1], lp.lsc[2], lp.lsc[3]],
        dvt0,
        geo.feat_dim,
    ) || !matches!(&lines[s2 + 8], FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
        || !matches!(&lines[s2 + 9], FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } }) {
        return false;
    }
    let mut kb: usize = 1;
    while kb < 4
        invariant
            1 <= kb <= 4,
            lp.lsc@.len() == 16,
            s2 as int + 10 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|m: int|
                #![trigger lines@[s2 as int + 2 + 2 * (m - 1)]]
                1 <= m < kb as int ==> {
                    let q = s2 as int + 2 + 2 * (m - 1);
                    let a4 = [
                        lp.lsc@[4 * m],
                        lp.lsc@[4 * m + 1],
                        lp.lsc@[4 * m + 2],
                        lp.lsc@[4 * m + 3],
                    ];
                    &&& lines@[q] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU64Imm {
                            dst_rd: da_s,
                            lhs_rd: dvt0,
                            imm64: (2 * m) as u64,
                        },
                    })
                    &&& wgmma_rs_at(lines@, q + 1, regs.o_regs@, a4, da_s, geo.feat_dim)
                },
        decreases 4 - kb,
    {
        let q = s2 + 2 + 2 * (kb - 1);
        let a4 = [lp.lsc[4 * kb], lp.lsc[4 * kb + 1], lp.lsc[4 * kb + 2], lp.lsc[4 * kb + 3]];
        let ok =
            matches!(&lines[q], FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } }
                if dst_rd.id == da_s.id && lhs_rd.id == dvt0.id && *imm64 == (2 * kb) as u64)
            && match_wgmma_rs(lines, q + 1, &regs.o_regs, a4, da_s, geo.feat_dim);
        if !ok {
            return false;
        }
        kb += 1;
    }
    if !match_loop_advance(lines, geo, regs, lp, pcs.advance_pc, pcs.loop_latch_pc) {
        return false;
    }
    proof {
        reveal(tc_wgmma_loop_valid);
    }
    true
}

} // verus!
