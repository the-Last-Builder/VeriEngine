//! Input, integer, wide-address, and predicate decoders for `KernelProgram` v1.
use super::super::operands::*;
use super::*;
use crate::wire::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub(super) fn get_inputs(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        op <= 6,
    ensures
        r is Ok ==> valid_inst(r->Ok_0.0) && inst_parts(r->Ok_0.0, r->Ok_0.1@) == (op, s@),
        forall|v: KernelInst, t: Seq<u8>|
            valid_inst(v) && #[trigger] inst_parts(v, t) == (op, s@) ==> r is Ok && spec_inst_value(
                v,
            ) == spec_inst_value(r->Ok_0.0) && r->Ok_0.1@ == t,
{
    proof {
        reveal(inst_parts);
    }
    match op {
        0 => {
            let (dst_r, s) = get_word(s)?;
            let (param_id, s) = get_word(s)?;
            Ok((KernelInst::LoadParamU32 { dst_r: Reg32 { id: dst_r }, param_id }, s))
        },
        1 => {
            let (dst_rd, s) = get_word(s)?;
            let (param_id, s) = get_word(s)?;
            Ok((KernelInst::LoadParamU64 { dst_rd: Reg64 { id: dst_rd }, param_id }, s))
        },
        2 => {
            let (dst_rd, s) = get_word(s)?;
            let (param_id, s) = get_word(s)?;
            Ok((KernelInst::LoadParamTensorMap { dst_rd: Reg64 { id: dst_rd }, param_id }, s))
        },
        3 => {
            let (dst_r, s) = get_word(s)?;
            let (reg, s) = get_special(s)?;
            Ok((KernelInst::ReadSpecial { dst_r: Reg32 { id: dst_r }, reg }, s))
        },
        4 => {
            let (dst_r, s) = get_word(s)?;
            let (src_u32, s) = get_u32_operand(s)?;
            Ok((KernelInst::MovU32 { dst_r: Reg32 { id: dst_r }, src_u32 }, s))
        },
        5 => {
            let (dst_f, s) = get_word(s)?;
            let (src_f32, s) = get_f32_operand(s)?;
            Ok((KernelInst::MovF32 { dst_f: RegF32 { id: dst_f }, src_f32 }, s))
        },
        _ => {
            let (dst_r, s) = get_word(s)?;
            let (region_id, s) = get_word(s)?;
            Ok((KernelInst::SmemBase { dst_r: Reg32 { id: dst_r }, region_id }, s))
        },
    }
}

pub(super) fn get_integer(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        7 <= op <= 16,
    ensures
        r is Ok ==> valid_inst(r->Ok_0.0) && inst_parts(r->Ok_0.0, r->Ok_0.1@) == (op, s@),
        forall|v: KernelInst, t: Seq<u8>|
            valid_inst(v) && #[trigger] inst_parts(v, t) == (op, s@) ==> r is Ok && spec_inst_value(
                v,
            ) == spec_inst_value(r->Ok_0.0) && r->Ok_0.1@ == t,
{
    proof {
        reveal(inst_parts);
    }
    match op {
        7 => {
            let (dst_r, s) = get_word(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_u32, s) = get_u32_operand(s)?;
            Ok(
                (
                    KernelInst::AddU32 {
                        dst_r: Reg32 { id: dst_r },
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_u32,
                    },
                    s,
                ),
            )
        },
        8 => {
            let (dst_r, s) = get_word(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_u32, s) = get_u32_operand(s)?;
            Ok(
                (
                    KernelInst::SubU32 {
                        dst_r: Reg32 { id: dst_r },
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_u32,
                    },
                    s,
                ),
            )
        },
        9 => {
            let (dst_r, s) = get_word(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_u32, s) = get_u32_operand(s)?;
            Ok(
                (
                    KernelInst::MulLoU32 {
                        dst_r: Reg32 { id: dst_r },
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_u32,
                    },
                    s,
                ),
            )
        },
        10 => {
            let (dst_r, s) = get_word(s)?;
            let (a_r, s) = get_word(s)?;
            let (b_u32, s) = get_u32_operand(s)?;
            let (c_r, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::MadLoU32 {
                        dst_r: Reg32 { id: dst_r },
                        a_r: Reg32 { id: a_r },
                        b_u32,
                        c_r: Reg32 { id: c_r },
                    },
                    s,
                ),
            )
        },
        11 => {
            let (dst_r, s) = get_word(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_r, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::MinU32 {
                        dst_r: Reg32 { id: dst_r },
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_r: Reg32 { id: rhs_r },
                    },
                    s,
                ),
            )
        },
        12 => {
            let (dst_r, s) = get_word(s)?;
            let (src_r, s) = get_word(s)?;
            let (shift, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::ShlB32 {
                        dst_r: Reg32 { id: dst_r },
                        src_r: Reg32 { id: src_r },
                        shift,
                    },
                    s,
                ),
            )
        },
        13 => {
            let (dst_r, s) = get_word(s)?;
            let (src_r, s) = get_word(s)?;
            let (shift, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::ShrU32 {
                        dst_r: Reg32 { id: dst_r },
                        src_r: Reg32 { id: src_r },
                        shift,
                    },
                    s,
                ),
            )
        },
        14 => {
            let (dst_r, s) = get_word(s)?;
            let (src_r, s) = get_word(s)?;
            let (mask, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::AndB32 {
                        dst_r: Reg32 { id: dst_r },
                        src_r: Reg32 { id: src_r },
                        mask,
                    },
                    s,
                ),
            )
        },
        15 => {
            let (dst_r, s) = get_word(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_u32, s) = get_u32_operand(s)?;
            Ok(
                (
                    KernelInst::XorB32 {
                        dst_r: Reg32 { id: dst_r },
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_u32,
                    },
                    s,
                ),
            )
        },
        _ => {
            let (dst_r, s) = get_word(s)?;
            let (a_u32, s) = get_u32_operand(s)?;
            let (b_u32, s) = get_u32_operand(s)?;
            let (pred, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::SelpU32 {
                        dst_r: Reg32 { id: dst_r },
                        a_u32,
                        b_u32,
                        pred: Pred { id: pred },
                    },
                    s,
                ),
            )
        },
    }
}

pub(super) fn get_wide_and_predicate(op: u8, s: &[u8]) -> (r: Result<
    (KernelInst, &[u8]),
    WireError,
>)
    requires
        17 <= op <= 22,
    ensures
        r is Ok ==> valid_inst(r->Ok_0.0) && inst_parts(r->Ok_0.0, r->Ok_0.1@) == (op, s@),
        forall|v: KernelInst, t: Seq<u8>|
            valid_inst(v) && #[trigger] inst_parts(v, t) == (op, s@) ==> r is Ok && spec_inst_value(
                v,
            ) == spec_inst_value(r->Ok_0.0) && r->Ok_0.1@ == t,
{
    proof {
        reveal(inst_parts);
    }
    match op {
        17 => {
            let (dst_rd, s) = get_word(s)?;
            let (src_r, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::CvtU64U32 {
                        dst_rd: Reg64 { id: dst_rd },
                        src_r: Reg32 { id: src_r },
                    },
                    s,
                ),
            )
        },
        18 => {
            let (dst_rd, s) = get_word(s)?;
            let (src_rd, s) = get_word(s)?;
            let (imm64, s) = get_wide(s)?;
            Ok(
                (
                    KernelInst::OrB64Imm {
                        dst_rd: Reg64 { id: dst_rd },
                        src_rd: Reg64 { id: src_rd },
                        imm64,
                    },
                    s,
                ),
            )
        },
        19 => {
            let (dst_rd, s) = get_word(s)?;
            let (lhs_rd, s) = get_word(s)?;
            let (rhs_rd, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::AddU64 {
                        dst_rd: Reg64 { id: dst_rd },
                        lhs_rd: Reg64 { id: lhs_rd },
                        rhs_rd: Reg64 { id: rhs_rd },
                    },
                    s,
                ),
            )
        },
        20 => {
            let (dst_rd, s) = get_word(s)?;
            let (lhs_rd, s) = get_word(s)?;
            let (imm64, s) = get_wide(s)?;
            Ok(
                (
                    KernelInst::AddU64Imm {
                        dst_rd: Reg64 { id: dst_rd },
                        lhs_rd: Reg64 { id: lhs_rd },
                        imm64,
                    },
                    s,
                ),
            )
        },
        21 => {
            let (dst_rd, s) = get_word(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_u32, s) = get_u32_operand(s)?;
            Ok(
                (
                    KernelInst::MulWideU32 {
                        dst_rd: Reg64 { id: dst_rd },
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_u32,
                    },
                    s,
                ),
            )
        },
        _ => {
            let (dst_p, s) = get_word(s)?;
            let (op, s) = get_cmp(s)?;
            let (lhs_r, s) = get_word(s)?;
            let (rhs_u32, s) = get_u32_operand(s)?;
            Ok(
                (
                    KernelInst::SetpU32 {
                        dst_p: Pred { id: dst_p },
                        op,
                        lhs_r: Reg32 { id: lhs_r },
                        rhs_u32,
                    },
                    s,
                ),
            )
        },
    }
}

} // verus!
