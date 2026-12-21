//! Shared matchers for row reductions, rescaling, and packing.
use super::plan_loop_shared::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Check `F32Operand` matches `tc_inv_sqrt_op(feat_dim)`.
pub fn match_inv_sqrt_op(op: &F32Operand, feat_dim: u32) -> (ok: bool)
    ensures
        ok ==> *op == tc_inv_sqrt_op(feat_dim),
{
    if feat_dim == 64 {
        matches!(op, F32Operand::Rounded { value: Constant::InvSqrt { n: 64 }, bits } if *bits == TC_INV_SQRT_64)
    } else {
        matches!(op, F32Operand::Rounded { value: Constant::InvSqrt { n: 128 }, bits } if *bits == TC_INV_SQRT_128)
    }
}

/// Check `F32Operand` matches `tc_inv_log2_op()`.
pub fn match_inv_log2_op(op: &F32Operand) -> (ok: bool)
    ensures
        ok ==> *op == tc_inv_log2_op(),
{
    matches!(op, F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits } if *bits == TC_INV_LOG2)
}

/// Certify `tc_local_max_valid`.
pub fn match_local_max(
    lines: &Vec<FlatPtxLine>,
    s_regs: &Vec<RegF32>,
    f_sc: [RegF32; 4],
    pc: usize,
) -> (ok: bool)
    ensures
        ok ==> tc_local_max_valid(lines@, s_regs@, f_sc, pc as int),
{
    let n = s_regs.len();
    if n < 4 || pc > lines.len() || lines.len() - pc < n {
        return false;
    }
    let ok0 =
        matches!(
        &lines[pc],
        FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Reg { reg } } }
            if dst_f.id == f_sc[0].id && reg.id == s_regs[0].id
    )
        && matches!(
        &lines[pc + 1],
        FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Reg { reg } } }
            if dst_f.id == f_sc[1].id && reg.id == s_regs[2].id
    )
        && matches!(
        &lines[pc + 2],
        FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } }
            if dst_f.id == f_sc[0].id && lhs_f.id == f_sc[0].id && rhs_f.id == s_regs[1].id
    );
    if !ok0 {
        return false;
    }
    let mut i: usize = 3;
    while i < n
        invariant
            3 <= i <= n,
            n == s_regs@.len(),
            pc as int + n as int <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[pc as int + k]]
                3 <= k < i as int ==> {
                    let acc = if (k % 4) < 2 {
                        f_sc[0]
                    } else {
                        f_sc[1]
                    };
                    lines@[pc as int + k] == (FlatPtxLine::Inst {
                        inst: KernelInst::MaxF32 { dst_f: acc, lhs_f: acc, rhs_f: s_regs@[k] },
                    })
                },
        decreases n - i,
    {
        let acc = if (i % 4) < 2 {
            f_sc[0]
        } else {
            f_sc[1]
        };
        let ok =
            matches!(
            &lines[pc + i],
            FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } }
                if dst_f.id == acc.id && lhs_f.id == acc.id && rhs_f.id == s_regs[i].id
        );
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

/// Certify `tc_max_and_rescale_valid`.
pub fn match_max_and_rescale(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    max_shfl0_pc: usize,
    max_shfl1_pc: usize,
    rescale_pc: usize,
) -> (ok: bool)
    ensures
        ok ==> tc_max_and_rescale_valid(
            lines@,
            regs,
            lp,
            max_shfl0_pc as int,
            max_shfl1_pc as int,
            rescale_pc as int,
        ),
{
    let o_len = regs.o_regs.len();
    if max_shfl0_pc > lines.len() || lines.len() - max_shfl0_pc < 20 || max_shfl1_pc != max_shfl0_pc
        + 4 || rescale_pc != max_shfl0_pc + 8 || lines.len() - (rescale_pc + 12) < o_len {
        return false;
    }
    let f = lp.f_sc;
    if !match_shfl4_reduce(lines, max_shfl0_pc, true, f[0], f[2]) || !match_shfl4_reduce(
        lines,
        max_shfl1_pc,
        true,
        f[1],
        f[2],
    ) {
        return false;
    }
    let ok_a =
        matches!(&lines[rescale_pc], FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } }
            if dst_f.id == f[0].id && lhs_f.id == regs.m0.id && rhs_f.id == f[0].id)
        && matches!(&lines[rescale_pc + 1], FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } }
            if dst_f.id == f[1].id && lhs_f.id == regs.m1.id && rhs_f.id == f[1].id)
        && matches!(&lines[rescale_pc + 2], FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } }
            if dst_f.id == f[2].id && lhs_f.id == regs.m0.id && rhs_f.id == f[0].id)
        && matches!(&lines[rescale_pc + 3], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } }
            if dst_f.id == f[2].id && lhs_f.id == f[2].id && match_inv_log2_op(rhs_f32))
        && matches!(&lines[rescale_pc + 4], FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } }
            if dst_f.id == f[2].id && src_f.id == f[2].id)
        && matches!(&lines[rescale_pc + 5], FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } }
            if dst_f.id == f[3].id && lhs_f.id == regs.m1.id && rhs_f.id == f[1].id)
        && matches!(&lines[rescale_pc + 6], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } }
            if dst_f.id == f[3].id && lhs_f.id == f[3].id && match_inv_log2_op(rhs_f32))
        && matches!(&lines[rescale_pc + 7], FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } }
            if dst_f.id == f[3].id && src_f.id == f[3].id)
        && matches!(&lines[rescale_pc + 8], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Reg { reg } } }
            if dst_f.id == regs.m0.id && reg.id == f[0].id)
        && matches!(&lines[rescale_pc + 9], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Reg { reg } } }
            if dst_f.id == regs.m1.id && reg.id == f[1].id)
        && matches!(&lines[rescale_pc + 10], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
            if dst_f.id == regs.l0.id && lhs_f.id == regs.l0.id && reg.id == f[2].id)
        && matches!(&lines[rescale_pc + 11], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
            if dst_f.id == regs.l1.id && lhs_f.id == regs.l1.id && reg.id == f[3].id);
    if !ok_a {
        return false;
    }
    let base = rescale_pc + 12;
    let mut oi: usize = 0;
    while oi < o_len
        invariant
            oi <= o_len,
            o_len == regs.o_regs@.len(),
            base == rescale_pc + 12,
            base as int + o_len as int <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[base as int + k]]
                0 <= k < oi as int ==> {
                    let o_r = regs.o_regs@[k];
                    let alpha_r = if (k % 4) < 2 {
                        f[2]
                    } else {
                        f[3]
                    };
                    lines@[base as int + k] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: o_r,
                            lhs_f: o_r,
                            rhs_f32: F32Operand::Reg { reg: alpha_r },
                        },
                    })
                },
        decreases o_len - oi,
    {
        let o_r = regs.o_regs[oi];
        let alpha_r = if (oi % 4) < 2 {
            f[2]
        } else {
            f[3]
        };
        let ok =
            matches!(
            &lines[base + oi],
            FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
                if dst_f.id == o_r.id && lhs_f.id == o_r.id && reg.id == alpha_r.id
        );
        if !ok {
            return false;
        }
        oi += 1;
    }
    true
}

/// Certify `tc_sum_and_pack_valid`.
pub fn match_sum_and_pack(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    sum_shfl0_pc: usize,
    sum_shfl1_pc: usize,
    pack_pc: usize,
) -> (ok: bool)
    ensures
        ok ==> tc_sum_and_pack_valid(
            lines@,
            regs,
            lp,
            sum_shfl0_pc as int,
            sum_shfl1_pc as int,
            pack_pc as int,
        ),
{
    if lp.s_regs.len() % 2 != 0 {
        return false;
    }
    let n_pack = lp.s_regs.len() / 2;
    if n_pack > lp.lsc.len() || sum_shfl0_pc > lines.len() || lines.len() - sum_shfl0_pc < 10
        || sum_shfl1_pc != sum_shfl0_pc + 5 || pack_pc != sum_shfl0_pc + 10 || lines.len() - pack_pc
        < n_pack {
        return false;
    }
    let f = lp.f_sc;
    if !match_shfl4_reduce(lines, sum_shfl0_pc, false, f[0], f[2]) || !match_shfl4_reduce(
        lines,
        sum_shfl1_pc,
        false,
        f[1],
        f[2],
    ) {
        return false;
    }
    let ok_add =
        matches!(
        &lines[sum_shfl0_pc + 4],
        FlatPtxLine::Inst { inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
            if dst_f.id == regs.l0.id && lhs_f.id == regs.l0.id && reg.id == f[0].id
    )
        && matches!(
        &lines[sum_shfl1_pc + 4],
        FlatPtxLine::Inst { inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
            if dst_f.id == regs.l1.id && lhs_f.id == regs.l1.id && reg.id == f[1].id
    );
    if !ok_add {
        return false;
    }
    let mut r: usize = 0;
    while r < n_pack
        invariant
            r <= n_pack,
            n_pack * 2 == lp.s_regs@.len(),
            n_pack <= lp.lsc@.len(),
            lp.s_regs@.len() <= usize::MAX,
            pack_pc as int + n_pack as int <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[pack_pc as int + k]]
                0 <= k < r as int ==> lines@[pack_pc as int + k] == (FlatPtxLine::Inst {
                    inst: KernelInst::CvtRnBf16x2F32 {
                        dst_r: lp.lsc@[k],
                        hi_f: lp.s_regs@[2 * k + 1],
                        lo_f: lp.s_regs@[2 * k],
                    },
                }),
        decreases n_pack - r,
    {
        let ok =
            matches!(
            &lines[pack_pc + r],
            FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } }
                if dst_r.id == lp.lsc[r].id && hi_f.id == lp.s_regs[2 * r + 1].id && lo_f.id == lp.s_regs[2 * r].id
        );
        if !ok {
            return false;
        }
        r += 1;
    }
    true
}

} // verus!
