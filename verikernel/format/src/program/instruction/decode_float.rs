//! Floating-point, select, and conversion decoders for `KernelProgram` v1.
use super::super::operands::*;
use super::*;
use crate::wire::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub(super) fn get_float(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        23 <= op <= 27,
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
        23 => {
            let (dst_f, s) = get_word(s)?;
            let (lhs_f, s) = get_word(s)?;
            let (rhs_f32, s) = get_f32_operand(s)?;
            Ok(
                (
                    KernelInst::AddRnF32 {
                        dst_f: RegF32 { id: dst_f },
                        lhs_f: RegF32 { id: lhs_f },
                        rhs_f32,
                    },
                    s,
                ),
            )
        },
        24 => {
            let (dst_f, s) = get_word(s)?;
            let (lhs_f, s) = get_word(s)?;
            let (rhs_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::SubRnF32 {
                        dst_f: RegF32 { id: dst_f },
                        lhs_f: RegF32 { id: lhs_f },
                        rhs_f: RegF32 { id: rhs_f },
                    },
                    s,
                ),
            )
        },
        25 => {
            let (dst_f, s) = get_word(s)?;
            let (lhs_f, s) = get_word(s)?;
            let (rhs_f32, s) = get_f32_operand(s)?;
            Ok(
                (
                    KernelInst::MulRnF32 {
                        dst_f: RegF32 { id: dst_f },
                        lhs_f: RegF32 { id: lhs_f },
                        rhs_f32,
                    },
                    s,
                ),
            )
        },
        26 => {
            let (dst_f, s) = get_word(s)?;
            let (a_f, s) = get_word(s)?;
            let (b_f, s) = get_word(s)?;
            let (c_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::FmaRnF32 {
                        dst_f: RegF32 { id: dst_f },
                        a_f: RegF32 { id: a_f },
                        b_f: RegF32 { id: b_f },
                        c_f: RegF32 { id: c_f },
                    },
                    s,
                ),
            )
        },
        _ => {
            let (dst_f, s) = get_word(s)?;
            let (lhs_f, s) = get_word(s)?;
            let (rhs_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::MaxF32 {
                        dst_f: RegF32 { id: dst_f },
                        lhs_f: RegF32 { id: lhs_f },
                        rhs_f: RegF32 { id: rhs_f },
                    },
                    s,
                ),
            )
        },
    }
}

pub(super) fn get_select_and_convert(op: u8, s: &[u8]) -> (r: Result<
    (KernelInst, &[u8]),
    WireError,
>)
    requires
        28 <= op <= 32,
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
        28 => {
            let (dst_f, s) = get_word(s)?;
            let (a_f32, s) = get_f32_operand(s)?;
            let (b_f, s) = get_word(s)?;
            let (pred, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::SelpF32 {
                        dst_f: RegF32 { id: dst_f },
                        a_f32,
                        b_f: RegF32 { id: b_f },
                        pred: Pred { id: pred },
                    },
                    s,
                ),
            )
        },
        29 => {
            let (dst_f, s) = get_word(s)?;
            let (src_f, s) = get_word(s)?;
            let (ftz, s) = get_flag(s)?;
            Ok(
                (
                    KernelInst::Ex2ApproxF32 {
                        dst_f: RegF32 { id: dst_f },
                        src_f: RegF32 { id: src_f },
                        ftz,
                    },
                    s,
                ),
            )
        },
        30 => {
            let (dst_f, s) = get_word(s)?;
            let (src_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::RcpApproxFtzF32 {
                        dst_f: RegF32 { id: dst_f },
                        src_f: RegF32 { id: src_f },
                    },
                    s,
                ),
            )
        },
        31 => {
            let (dst_r, s) = get_word(s)?;
            let (hi_f, s) = get_word(s)?;
            let (lo_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::CvtRnBf16x2F32 {
                        dst_r: Reg32 { id: dst_r },
                        hi_f: RegF32 { id: hi_f },
                        lo_f: RegF32 { id: lo_f },
                    },
                    s,
                ),
            )
        },
        _ => {
            let (dst_f, s) = get_word(s)?;
            let (src_f, s) = get_word(s)?;
            let (offset, s) = get_word(s)?;
            let (clamp, s) = get_word(s)?;
            let (membermask, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::ShflSyncBflyF32 {
                        dst_f: RegF32 { id: dst_f },
                        src_f: RegF32 { id: src_f },
                        offset,
                        clamp,
                        membermask,
                    },
                    s,
                ),
            )
        },
    }
}

} // verus!
