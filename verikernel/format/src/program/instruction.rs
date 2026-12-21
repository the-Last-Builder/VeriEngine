//! v1 instruction discriminants are explicit, independent of Rust layout.
//! Payloads retain both typed operands and non-emitted metadata.
mod decode_bulk;
mod decode_float;
mod decode_int;
mod decode_word;
mod encode;

use super::operands::*;
use crate::wire::*;
use decode_bulk::{get_barrier, get_bulk, get_matrix, get_memory};
use decode_float::{get_float, get_select_and_convert};
use decode_int::{get_inputs, get_integer, get_wide_and_predicate};
use decode_word::get_word_access;
pub(super) use encode::put_inst;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub open spec fn valid_inst(v: KernelInst) -> bool {
    match v {
        KernelInst::TmaLoadG2S { coords, .. } => coords@.len() <= MAX_BYTES,
        KernelInst::TmaStoreS2G { coords, .. } => coords@.len() <= MAX_BYTES,
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. } => d_regs@.len() <= MAX_BYTES,
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@.len() <= MAX_BYTES,
        _ => true,
    }
}

#[verifier::opaque]
pub open spec fn inst_parts(v: KernelInst, t: Seq<u8>) -> (u8, Seq<u8>) {
    match v {
        KernelInst::LoadParamU32 { dst_r, param_id } => (0, word(dst_r.id, word(param_id, t))),
        KernelInst::LoadParamU64 { dst_rd, param_id } => (1, word(dst_rd.id, word(param_id, t))),
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => (
            2,
            word(dst_rd.id, word(param_id, t)),
        ),
        KernelInst::ReadSpecial { dst_r, reg } => (3, word(dst_r.id, special(reg, t))),
        KernelInst::MovU32 { dst_r, src_u32 } => (4, word(dst_r.id, u32_operand(src_u32, t))),
        KernelInst::MovF32 { dst_f, src_f32 } => (5, word(dst_f.id, f32_operand(src_f32, t))),
        KernelInst::SmemBase { dst_r, region_id } => (6, word(dst_r.id, word(region_id, t))),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => (
            7,
            word(dst_r.id, word(lhs_r.id, u32_operand(rhs_u32, t))),
        ),
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => (
            8,
            word(dst_r.id, word(lhs_r.id, u32_operand(rhs_u32, t))),
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => (
            9,
            word(dst_r.id, word(lhs_r.id, u32_operand(rhs_u32, t))),
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => (
            10,
            word(dst_r.id, word(a_r.id, u32_operand(b_u32, word(c_r.id, t)))),
        ),
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => (
            11,
            word(dst_r.id, word(lhs_r.id, word(rhs_r.id, t))),
        ),
        KernelInst::ShlB32 { dst_r, src_r, shift } => (
            12,
            word(dst_r.id, word(src_r.id, word(shift, t))),
        ),
        KernelInst::ShrU32 { dst_r, src_r, shift } => (
            13,
            word(dst_r.id, word(src_r.id, word(shift, t))),
        ),
        KernelInst::AndB32 { dst_r, src_r, mask } => (
            14,
            word(dst_r.id, word(src_r.id, word(mask, t))),
        ),
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => (
            15,
            word(dst_r.id, word(lhs_r.id, u32_operand(rhs_u32, t))),
        ),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => (
            16,
            word(dst_r.id, u32_operand(a_u32, u32_operand(b_u32, word(pred.id, t)))),
        ),
        KernelInst::CvtU64U32 { dst_rd, src_r } => (17, word(dst_rd.id, word(src_r.id, t))),
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => (
            18,
            word(dst_rd.id, word(src_rd.id, wide(imm64, t))),
        ),
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => (
            19,
            word(dst_rd.id, word(lhs_rd.id, word(rhs_rd.id, t))),
        ),
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => (
            20,
            word(dst_rd.id, word(lhs_rd.id, wide(imm64, t))),
        ),
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => (
            21,
            word(dst_rd.id, word(lhs_r.id, u32_operand(rhs_u32, t))),
        ),
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => (
            22,
            word(dst_p.id, cmp(op, word(lhs_r.id, u32_operand(rhs_u32, t)))),
        ),
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => (
            23,
            word(dst_f.id, word(lhs_f.id, f32_operand(rhs_f32, t))),
        ),
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => (
            24,
            word(dst_f.id, word(lhs_f.id, word(rhs_f.id, t))),
        ),
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => (
            25,
            word(dst_f.id, word(lhs_f.id, f32_operand(rhs_f32, t))),
        ),
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => (
            26,
            word(dst_f.id, word(a_f.id, word(b_f.id, word(c_f.id, t)))),
        ),
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => (
            27,
            word(dst_f.id, word(lhs_f.id, word(rhs_f.id, t))),
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => (
            28,
            word(dst_f.id, f32_operand(a_f32, word(b_f.id, word(pred.id, t)))),
        ),
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz } => (
            29,
            word(dst_f.id, word(src_f.id, flag(ftz, t))),
        ),
        KernelInst::RcpApproxFtzF32 { dst_f, src_f } => (30, word(dst_f.id, word(src_f.id, t))),
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => (
            31,
            word(dst_r.id, word(hi_f.id, word(lo_f.id, t))),
        ),
        KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => (
            32,
            word(dst_f.id, word(src_f.id, word(offset, word(clamp, word(membermask, t))))),
        ),
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => (33, word(dst_f.id, word(addr_rd.id, t))),
        KernelInst::StGlobalF32 { addr_rd, val_f } => (34, word(addr_rd.id, word(val_f.id, t))),
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => (
            35,
            word(dst_f.id, word(tmp_h.id, word(addr_rd.id, t))),
        ),
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => (
            36,
            word(addr_rd.id, word(tmp_h.id, word(val_f.id, t))),
        ),
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => (
            37,
            r4(dst_r4, word(addr_r.id, flag(trans, t))),
        ),
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => (
            38,
            word(addr_r.id, r4(vals_r4, flag(trans, t))),
        ),
        KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => (
            39,
            word(
                map_id,
                word(desc_rd.id, word(dst_smem.id, regs(coords@, super::operands::mbar(mbar, t)))),
            ),
        ),
        KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => (
            40,
            word(map_id, word(desc_rd.id, regs(coords@, word(src_smem.id, t)))),
        ),
        KernelInst::BulkCommitGroup => (41, t),
        KernelInst::BulkWaitGroup { max_pending, read_only } => (
            42,
            word(max_pending, flag(read_only, t)),
        ),
        KernelInst::FenceProxyAsyncSharedCta => (43, t),
        KernelInst::BarSync => (44, t),
        KernelInst::MbarrierInit { target, expected_arrivals } => (
            45,
            mbar(target, word(expected_arrivals, t)),
        ),
        KernelInst::FenceMbarrierInitReleaseCluster => (46, t),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => (
            47,
            mbar(target, word(tx_bytes, t)),
        ),
        KernelInst::MbarrierArrive { target } => (48, mbar(target, t)),
        KernelInst::MbarrierWaitParity { target, parity, pred } => (
            49,
            mbar(target, super::operands::parity(parity, word(pred.id, t))),
        ),
        KernelInst::SetMaxNReg { regs, is_inc } => (50, word(regs, flag(is_inc, t))),
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => (
            51,
            f4(d_f4, r4(a_r4, r2(b_r2, f4(c_f4, t)))),
        ),
        KernelInst::WgmmaFence => (52, t),
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => (
            53,
            floats(
                d_regs@,
                word(
                    desc_a.id,
                    word(desc_b.id, word(n_dim, flag(scale_d, flag(trans_a, flag(trans_b, t))))),
                ),
            ),
        ),
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, n_dim, scale_d, trans_b } => (
            54,
            floats(
                d_regs@,
                r4(a_r4, word(desc_b.id, word(n_dim, flag(scale_d, flag(trans_b, t))))),
            ),
        ),
        KernelInst::WgmmaCommitGroup => (55, t),
        KernelInst::WgmmaWaitGroup { max_pending } => (56, word(max_pending, t)),
        KernelInst::RsqrtApproxFtzF32 { dst_f, src_f } => (57, word(dst_f.id, word(src_f.id, t))),
        KernelInst::LdGlobalU32 { dst_r, addr_rd } => (58, word(dst_r.id, word(addr_rd.id, t))),
        KernelInst::StGlobalU32 { addr_rd, val_r } => (59, word(addr_rd.id, word(val_r.id, t))),
        KernelInst::LdGlobalU64 { dst_rd, addr_rd } => (60, word(dst_rd.id, word(addr_rd.id, t))),
        KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => (
            61,
            word(dst_r.id, word(addr_rd.id, t)),
        ),
        KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => (
            62,
            word(addr_rd.id, word(val_r.id, t)),
        ),
    }
}

pub open spec fn instruction(v: KernelInst, t: Seq<u8>) -> Seq<u8> {
    let (op, rest) = inst_parts(v, t);
    tag(op, rest)
}

pub(super) proof fn normalized_inst(v: KernelInst, t: Seq<u8>)
    ensures
        valid_inst(v) == valid_inst(spec_inst_value(v)),
        instruction(v, t) == instruction(spec_inst_value(v), t),
{
    match v {
        KernelInst::TmaLoadG2S { coords, .. } => {
            assert(exists|x: std::sync::Arc<Vec<Reg32>>| x@ == coords@);
            reveal(inst_parts);
        },
        KernelInst::TmaStoreS2G { coords, .. } => {
            assert(exists|x: std::sync::Arc<Vec<Reg32>>| x@ == coords@);
            reveal(inst_parts);
        },
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. } => {
            assert(exists|x: std::sync::Arc<Vec<RegF32>>| x@ == d_regs@);
            reveal(inst_parts);
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => {
            assert(exists|x: std::sync::Arc<Vec<RegF32>>| x@ == d_regs@);
            reveal(inst_parts);
        },
        _ => {},
    }
}

pub(super) fn get_inst(s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    ensures
        r is Ok ==> valid_inst(r->Ok_0.0) && s@ == instruction(r->Ok_0.0, r->Ok_0.1@),
        forall|v: KernelInst, t: Seq<u8>|
            valid_inst(v) && s@ == #[trigger] instruction(v, t) ==> r is Ok && spec_inst_value(v)
                == spec_inst_value(r->Ok_0.0) && r->Ok_0.1@ == t,
{
    let (op, s) = get_tag(s)?;
    if op <= 6 {
        return get_inputs(op, s);
    }
    if op <= 16 {
        return get_integer(op, s);
    }
    if op <= 22 {
        return get_wide_and_predicate(op, s);
    }
    if op <= 27 {
        return get_float(op, s);
    }
    if op <= 32 {
        return get_select_and_convert(op, s);
    }
    if op <= 38 {
        return get_memory(op, s);
    }
    if op <= 44 {
        return get_bulk(op, s);
    }
    if op <= 50 {
        return get_barrier(op, s);
    }
    if op <= 56 {
        return get_matrix(op, s);
    }
    if op <= 62 {
        return get_word_access(op, s);
    }
    proof {
        reveal(inst_parts);
    }
    Err(WireError::InvalidTag)
}

} // verus!
