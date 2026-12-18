//! v1 instruction discriminants are explicit, independent of Rust layout.
//! Payloads retain both typed operands and non-emitted metadata.
use super::operands::*;
use crate::wire::*;
use std::sync::Arc;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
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
            assert(exists|x: Arc<Vec<Reg32>>| x@ == coords@);
            reveal(inst_parts);
        },
        KernelInst::TmaStoreS2G { coords, .. } => {
            assert(exists|x: Arc<Vec<Reg32>>| x@ == coords@);
            reveal(inst_parts);
        },
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. } => {
            assert(exists|x: Arc<Vec<RegF32>>| x@ == d_regs@);
            reveal(inst_parts);
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => {
            assert(exists|x: Arc<Vec<RegF32>>| x@ == d_regs@);
            reveal(inst_parts);
        },
        _ => {},
    }
}

pub(super) fn put_inst(out: &mut Vec<u8>, v: &KernelInst, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, instruction(*v, t), t, valid_inst(*v), r.is_ok()),
{
    proof {
        reveal(inst_parts);
    }
    match v {
        KernelInst::LoadParamU32 { dst_r, param_id } => put_two_words(
            out,
            0,
            dst_r.id,
            *param_id,
            Ghost(t),
        ),
        KernelInst::LoadParamU64 { dst_rd, param_id } => put_two_words(
            out,
            1,
            dst_rd.id,
            *param_id,
            Ghost(t),
        ),
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => put_two_words(
            out,
            2,
            dst_rd.id,
            *param_id,
            Ghost(t),
        ),
        KernelInst::ReadSpecial { dst_r, reg } => put_special_read(out, dst_r.id, *reg, Ghost(t)),
        KernelInst::MovU32 { dst_r, src_u32 } => put_mov_u32(out, dst_r.id, *src_u32, Ghost(t)),
        KernelInst::MovF32 { dst_f, src_f32 } => put_mov_f32(out, dst_f.id, *src_f32, Ghost(t)),
        KernelInst::SmemBase { dst_r, region_id } => put_two_words(
            out,
            6,
            dst_r.id,
            *region_id,
            Ghost(t),
        ),
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => put_binary_u32(
            out,
            7,
            dst_r.id,
            lhs_r.id,
            *rhs_u32,
            Ghost(t),
        ),
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => put_binary_u32(
            out,
            8,
            dst_r.id,
            lhs_r.id,
            *rhs_u32,
            Ghost(t),
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => put_binary_u32(
            out,
            9,
            dst_r.id,
            lhs_r.id,
            *rhs_u32,
            Ghost(t),
        ),
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => put_mad(
            out,
            dst_r.id,
            a_r.id,
            *b_u32,
            c_r.id,
            Ghost(t),
        ),
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => put_three_words(
            out,
            11,
            dst_r.id,
            lhs_r.id,
            rhs_r.id,
            Ghost(t),
        ),
        KernelInst::ShlB32 { dst_r, src_r, shift } => put_three_words(
            out,
            12,
            dst_r.id,
            src_r.id,
            *shift,
            Ghost(t),
        ),
        KernelInst::ShrU32 { dst_r, src_r, shift } => put_three_words(
            out,
            13,
            dst_r.id,
            src_r.id,
            *shift,
            Ghost(t),
        ),
        KernelInst::AndB32 { dst_r, src_r, mask } => put_three_words(
            out,
            14,
            dst_r.id,
            src_r.id,
            *mask,
            Ghost(t),
        ),
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => put_binary_u32(
            out,
            15,
            dst_r.id,
            lhs_r.id,
            *rhs_u32,
            Ghost(t),
        ),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => put_selp_u32(
            out,
            dst_r.id,
            *a_u32,
            *b_u32,
            pred.id,
            Ghost(t),
        ),
        KernelInst::CvtU64U32 { dst_rd, src_r } => put_two_words(
            out,
            17,
            dst_rd.id,
            src_r.id,
            Ghost(t),
        ),
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => put_immediate64(
            out,
            18,
            dst_rd.id,
            src_rd.id,
            *imm64,
            Ghost(t),
        ),
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => put_three_words(
            out,
            19,
            dst_rd.id,
            lhs_rd.id,
            rhs_rd.id,
            Ghost(t),
        ),
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => put_immediate64(
            out,
            20,
            dst_rd.id,
            lhs_rd.id,
            *imm64,
            Ghost(t),
        ),
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => put_binary_u32(
            out,
            21,
            dst_rd.id,
            lhs_r.id,
            *rhs_u32,
            Ghost(t),
        ),
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => put_setp(
            out,
            dst_p.id,
            *op,
            lhs_r.id,
            *rhs_u32,
            Ghost(t),
        ),
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => put_binary_f32(
            out,
            23,
            dst_f.id,
            lhs_f.id,
            *rhs_f32,
            Ghost(t),
        ),
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => put_three_words(
            out,
            24,
            dst_f.id,
            lhs_f.id,
            rhs_f.id,
            Ghost(t),
        ),
        KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => put_binary_f32(
            out,
            25,
            dst_f.id,
            lhs_f.id,
            *rhs_f32,
            Ghost(t),
        ),
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => put_fma(
            out,
            dst_f.id,
            a_f.id,
            b_f.id,
            c_f.id,
            Ghost(t),
        ),
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => put_three_words(
            out,
            27,
            dst_f.id,
            lhs_f.id,
            rhs_f.id,
            Ghost(t),
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => put_selp_f32(
            out,
            dst_f.id,
            *a_f32,
            b_f.id,
            pred.id,
            Ghost(t),
        ),
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz } => put_ex2(
            out,
            dst_f.id,
            src_f.id,
            *ftz,
            Ghost(t),
        ),
        KernelInst::RcpApproxFtzF32 { dst_f, src_f } => put_two_words(
            out,
            30,
            dst_f.id,
            src_f.id,
            Ghost(t),
        ),
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => put_three_words(
            out,
            31,
            dst_r.id,
            hi_f.id,
            lo_f.id,
            Ghost(t),
        ),
        KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => put_shuffle(
            out,
            dst_f.id,
            src_f.id,
            *offset,
            *clamp,
            *membermask,
            Ghost(t),
        ),
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => put_two_words(
            out,
            33,
            dst_f.id,
            addr_rd.id,
            Ghost(t),
        ),
        KernelInst::StGlobalF32 { addr_rd, val_f } => put_two_words(
            out,
            34,
            addr_rd.id,
            val_f.id,
            Ghost(t),
        ),
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => put_three_words(
            out,
            35,
            dst_f.id,
            tmp_h.id,
            addr_rd.id,
            Ghost(t),
        ),
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => put_three_words(
            out,
            36,
            addr_rd.id,
            tmp_h.id,
            val_f.id,
            Ghost(t),
        ),
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } => put_matrix_load(
            out,
            *dst_r4,
            addr_r.id,
            *trans,
            Ghost(t),
        ),
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } => put_matrix_store(
            out,
            addr_r.id,
            *vals_r4,
            *trans,
            Ghost(t),
        ),
        KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => put_tma_load(
            out,
            *map_id,
            desc_rd.id,
            dst_smem.id,
            coords,
            *mbar,
            Ghost(t),
        ),
        KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => put_tma_store(
            out,
            *map_id,
            desc_rd.id,
            coords,
            src_smem.id,
            Ghost(t),
        ),
        KernelInst::BulkCommitGroup => put_tag(out, 41, Ghost(t)),
        KernelInst::BulkWaitGroup { max_pending, read_only } => put_word_flag(
            out,
            42,
            *max_pending,
            *read_only,
            Ghost(t),
        ),
        KernelInst::FenceProxyAsyncSharedCta => put_tag(out, 43, Ghost(t)),
        KernelInst::BarSync => put_tag(out, 44, Ghost(t)),
        KernelInst::MbarrierInit { target, expected_arrivals } => put_mbar_word(
            out,
            45,
            *target,
            *expected_arrivals,
            Ghost(t),
        ),
        KernelInst::FenceMbarrierInitReleaseCluster => put_tag(out, 46, Ghost(t)),
        KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => put_mbar_word(
            out,
            47,
            *target,
            *tx_bytes,
            Ghost(t),
        ),
        KernelInst::MbarrierArrive { target } => put_arrive(out, *target, Ghost(t)),
        KernelInst::MbarrierWaitParity { target, parity, pred } => put_wait_parity(
            out,
            *target,
            *parity,
            pred.id,
            Ghost(t),
        ),
        KernelInst::SetMaxNReg { regs, is_inc } => put_word_flag(out, 50, *regs, *is_inc, Ghost(t)),
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => put_mma(
            out,
            *d_f4,
            *a_r4,
            *b_r2,
            *c_f4,
            Ghost(t),
        ),
        KernelInst::WgmmaFence => put_tag(out, 52, Ghost(t)),
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => put_wgmma_ss(
            out,
            d_regs,
            desc_a.id,
            desc_b.id,
            *n_dim,
            *scale_d,
            *trans_a,
            *trans_b,
            Ghost(t),
        ),
        KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs,
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        } => put_wgmma_rs(out, d_regs, *a_r4, desc_b.id, *n_dim, *scale_d, *trans_b, Ghost(t)),
        KernelInst::WgmmaCommitGroup => put_tag(out, 55, Ghost(t)),
        KernelInst::WgmmaWaitGroup { max_pending } => put_wait_group(out, *max_pending, Ghost(t)),
    }
}

fn put_two_words(out: &mut Vec<u8>, op: u8, a: u32, b: u32, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, tag(op, word(a, word(b, t))), t, true, r.is_ok()),
{
    put_tag(out, op, Ghost(word(a, word(b, t))))?;
    put_word(out, a, Ghost(word(b, t)))?;
    put_word(out, b, Ghost(t))
}

fn put_special_read(out: &mut Vec<u8>, dst_r: u32, reg: SpecialReg, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tag(3, word(dst_r, special(reg, t))), t, true, r.is_ok()),
{
    put_tag(out, 3, Ghost(word(dst_r, special(reg, t))))?;
    put_word(out, dst_r, Ghost(special(reg, t)))?;
    put_special(out, reg, Ghost(t))
}

fn put_mov_u32(out: &mut Vec<u8>, dst_r: u32, src_u32: U32Operand, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(4, word(dst_r, u32_operand(src_u32, t))),
            t,
            true,
            r.is_ok(),
        ),
{
    put_tag(out, 4, Ghost(word(dst_r, u32_operand(src_u32, t))))?;
    put_word(out, dst_r, Ghost(u32_operand(src_u32, t)))?;
    put_u32_operand(out, src_u32, Ghost(t))
}

fn put_mov_f32(out: &mut Vec<u8>, dst_f: u32, src_f32: F32Operand, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(5, word(dst_f, f32_operand(src_f32, t))),
            t,
            true,
            r.is_ok(),
        ),
{
    put_tag(out, 5, Ghost(word(dst_f, f32_operand(src_f32, t))))?;
    put_word(out, dst_f, Ghost(f32_operand(src_f32, t)))?;
    put_f32_operand(out, src_f32, Ghost(t))
}

fn put_binary_u32(
    out: &mut Vec<u8>,
    op: u8,
    a: u32,
    b: u32,
    c: U32Operand,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(op, word(a, word(b, u32_operand(c, t)))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_c = u32_operand(c, t);
    let ghost before_b = word(b, before_c);
    put_tag(out, op, Ghost(word(a, before_b)))?;
    put_word(out, a, Ghost(before_b))?;
    put_word(out, b, Ghost(before_c))?;
    put_u32_operand(out, c, Ghost(t))
}

fn put_mad(
    out: &mut Vec<u8>,
    dst_r: u32,
    a_r: u32,
    b_u32: U32Operand,
    c_r: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(10, word(dst_r, word(a_r, u32_operand(b_u32, word(c_r, t))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_c_r = word(c_r, t);
    let ghost before_b_u32 = u32_operand(b_u32, before_c_r);
    let ghost before_a_r = word(a_r, before_b_u32);
    put_tag(out, 10, Ghost(word(dst_r, before_a_r)))?;
    put_word(out, dst_r, Ghost(before_a_r))?;
    put_word(out, a_r, Ghost(before_b_u32))?;
    put_u32_operand(out, b_u32, Ghost(before_c_r))?;
    put_word(out, c_r, Ghost(t))
}

fn put_three_words(
    out: &mut Vec<u8>,
    op: u8,
    a: u32,
    b: u32,
    c: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tag(op, word(a, word(b, word(c, t)))), t, true, r.is_ok()),
{
    let ghost before_c = word(c, t);
    let ghost before_b = word(b, before_c);
    put_tag(out, op, Ghost(word(a, before_b)))?;
    put_word(out, a, Ghost(before_b))?;
    put_word(out, b, Ghost(before_c))?;
    put_word(out, c, Ghost(t))
}

fn put_selp_u32(
    out: &mut Vec<u8>,
    dst_r: u32,
    a_u32: U32Operand,
    b_u32: U32Operand,
    pred: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(16, word(dst_r, u32_operand(a_u32, u32_operand(b_u32, word(pred, t))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_pred = word(pred, t);
    let ghost before_b_u32 = u32_operand(b_u32, before_pred);
    let ghost before_a_u32 = u32_operand(a_u32, before_b_u32);
    put_tag(out, 16, Ghost(word(dst_r, before_a_u32)))?;
    put_word(out, dst_r, Ghost(before_a_u32))?;
    put_u32_operand(out, a_u32, Ghost(before_b_u32))?;
    put_u32_operand(out, b_u32, Ghost(before_pred))?;
    put_word(out, pred, Ghost(t))
}

fn put_immediate64(
    out: &mut Vec<u8>,
    op: u8,
    a: u32,
    b: u32,
    c: u64,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tag(op, word(a, word(b, wide(c, t)))), t, true, r.is_ok()),
{
    let ghost before_c = wide(c, t);
    let ghost before_b = word(b, before_c);
    put_tag(out, op, Ghost(word(a, before_b)))?;
    put_word(out, a, Ghost(before_b))?;
    put_word(out, b, Ghost(before_c))?;
    put_wide(out, c, Ghost(t))
}

fn put_setp(
    out: &mut Vec<u8>,
    dst_p: u32,
    op: CmpOp,
    lhs_r: u32,
    rhs_u32: U32Operand,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(22, word(dst_p, cmp(op, word(lhs_r, u32_operand(rhs_u32, t))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_rhs_u32 = u32_operand(rhs_u32, t);
    let ghost before_lhs_r = word(lhs_r, before_rhs_u32);
    let ghost before_op = cmp(op, before_lhs_r);
    put_tag(out, 22, Ghost(word(dst_p, before_op)))?;
    put_word(out, dst_p, Ghost(before_op))?;
    put_cmp(out, op, Ghost(before_lhs_r))?;
    put_word(out, lhs_r, Ghost(before_rhs_u32))?;
    put_u32_operand(out, rhs_u32, Ghost(t))
}

fn put_binary_f32(
    out: &mut Vec<u8>,
    op: u8,
    a: u32,
    b: u32,
    c: F32Operand,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(op, word(a, word(b, f32_operand(c, t)))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_c = f32_operand(c, t);
    let ghost before_b = word(b, before_c);
    put_tag(out, op, Ghost(word(a, before_b)))?;
    put_word(out, a, Ghost(before_b))?;
    put_word(out, b, Ghost(before_c))?;
    put_f32_operand(out, c, Ghost(t))
}

fn put_fma(
    out: &mut Vec<u8>,
    dst_f: u32,
    a_f: u32,
    b_f: u32,
    c_f: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(26, word(dst_f, word(a_f, word(b_f, word(c_f, t))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_c_f = word(c_f, t);
    let ghost before_b_f = word(b_f, before_c_f);
    let ghost before_a_f = word(a_f, before_b_f);
    put_tag(out, 26, Ghost(word(dst_f, before_a_f)))?;
    put_word(out, dst_f, Ghost(before_a_f))?;
    put_word(out, a_f, Ghost(before_b_f))?;
    put_word(out, b_f, Ghost(before_c_f))?;
    put_word(out, c_f, Ghost(t))
}

fn put_selp_f32(
    out: &mut Vec<u8>,
    dst_f: u32,
    a_f32: F32Operand,
    b_f: u32,
    pred: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(28, word(dst_f, f32_operand(a_f32, word(b_f, word(pred, t))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_pred = word(pred, t);
    let ghost before_b_f = word(b_f, before_pred);
    let ghost before_a_f32 = f32_operand(a_f32, before_b_f);
    put_tag(out, 28, Ghost(word(dst_f, before_a_f32)))?;
    put_word(out, dst_f, Ghost(before_a_f32))?;
    put_f32_operand(out, a_f32, Ghost(before_b_f))?;
    put_word(out, b_f, Ghost(before_pred))?;
    put_word(out, pred, Ghost(t))
}

fn put_ex2(out: &mut Vec<u8>, dst_f: u32, src_f: u32, ftz: bool, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(29, word(dst_f, word(src_f, flag(ftz, t)))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_ftz = flag(ftz, t);
    let ghost before_src_f = word(src_f, before_ftz);
    put_tag(out, 29, Ghost(word(dst_f, before_src_f)))?;
    put_word(out, dst_f, Ghost(before_src_f))?;
    put_word(out, src_f, Ghost(before_ftz))?;
    put_flag(out, ftz, Ghost(t))
}

fn put_shuffle(
    out: &mut Vec<u8>,
    dst_f: u32,
    src_f: u32,
    offset: u32,
    clamp: u32,
    membermask: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(32, word(dst_f, word(src_f, word(offset, word(clamp, word(membermask, t)))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_membermask = word(membermask, t);
    let ghost before_clamp = word(clamp, before_membermask);
    let ghost before_offset = word(offset, before_clamp);
    let ghost before_src_f = word(src_f, before_offset);
    put_tag(out, 32, Ghost(word(dst_f, before_src_f)))?;
    put_word(out, dst_f, Ghost(before_src_f))?;
    put_word(out, src_f, Ghost(before_offset))?;
    put_word(out, offset, Ghost(before_clamp))?;
    put_word(out, clamp, Ghost(before_membermask))?;
    put_word(out, membermask, Ghost(t))
}

fn put_matrix_load(
    out: &mut Vec<u8>,
    dst_r4: [Reg32; 4],
    addr_r: u32,
    trans: bool,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(37, r4(dst_r4, word(addr_r, flag(trans, t)))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_trans = flag(trans, t);
    let ghost before_addr_r = word(addr_r, before_trans);
    put_tag(out, 37, Ghost(r4(dst_r4, before_addr_r)))?;
    put_r4(out, dst_r4, Ghost(before_addr_r))?;
    put_word(out, addr_r, Ghost(before_trans))?;
    put_flag(out, trans, Ghost(t))
}

fn put_matrix_store(
    out: &mut Vec<u8>,
    addr_r: u32,
    vals_r4: [Reg32; 4],
    trans: bool,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(38, word(addr_r, r4(vals_r4, flag(trans, t)))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_trans = flag(trans, t);
    let ghost before_vals_r4 = r4(vals_r4, before_trans);
    put_tag(out, 38, Ghost(word(addr_r, before_vals_r4)))?;
    put_word(out, addr_r, Ghost(before_vals_r4))?;
    put_r4(out, vals_r4, Ghost(before_trans))?;
    put_flag(out, trans, Ghost(t))
}

fn put_tma_load(
    out: &mut Vec<u8>,
    map_id: u32,
    desc_rd: u32,
    dst_smem: u32,
    coords: &[Reg32],
    target: MbarTarget,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(39, word(map_id, word(desc_rd, word(dst_smem, regs(coords@, mbar(target, t)))))),
            t,
            coords@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    let ghost before_target = mbar(target, t);
    let ghost before_coords = regs(coords@, before_target);
    let ghost before_dst_smem = word(dst_smem, before_coords);
    let ghost before_desc_rd = word(desc_rd, before_dst_smem);
    put_tag(out, 39, Ghost(word(map_id, before_desc_rd)))?;
    put_word(out, map_id, Ghost(before_desc_rd))?;
    put_word(out, desc_rd, Ghost(before_dst_smem))?;
    put_word(out, dst_smem, Ghost(before_coords))?;
    put_regs(out, coords, Ghost(before_target))?;
    put_mbar(out, target, Ghost(t))
}

fn put_tma_store(
    out: &mut Vec<u8>,
    map_id: u32,
    desc_rd: u32,
    coords: &[Reg32],
    src_smem: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(40, word(map_id, word(desc_rd, regs(coords@, word(src_smem, t))))),
            t,
            coords@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    let ghost before_src_smem = word(src_smem, t);
    let ghost before_coords = regs(coords@, before_src_smem);
    let ghost before_desc_rd = word(desc_rd, before_coords);
    put_tag(out, 40, Ghost(word(map_id, before_desc_rd)))?;
    put_word(out, map_id, Ghost(before_desc_rd))?;
    put_word(out, desc_rd, Ghost(before_coords))?;
    put_regs(out, coords, Ghost(before_src_smem))?;
    put_word(out, src_smem, Ghost(t))
}

fn put_word_flag(out: &mut Vec<u8>, op: u8, a: u32, b: bool, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tag(op, word(a, flag(b, t))), t, true, r.is_ok()),
{
    put_tag(out, op, Ghost(word(a, flag(b, t))))?;
    put_word(out, a, Ghost(flag(b, t)))?;
    put_flag(out, b, Ghost(t))
}

fn put_mbar_word(out: &mut Vec<u8>, op: u8, a: MbarTarget, b: u32, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tag(op, mbar(a, word(b, t))), t, true, r.is_ok()),
{
    put_tag(out, op, Ghost(mbar(a, word(b, t))))?;
    put_mbar(out, a, Ghost(word(b, t)))?;
    put_word(out, b, Ghost(t))
}

fn put_arrive(out: &mut Vec<u8>, target: MbarTarget, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, tag(48, mbar(target, t)), t, true, r.is_ok()),
{
    put_tag(out, 48, Ghost(mbar(target, t)))?;
    put_mbar(out, target, Ghost(t))
}

fn put_wait_parity(
    out: &mut Vec<u8>,
    target: MbarTarget,
    phase: ParityOperand,
    pred: u32,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(49, mbar(target, parity(phase, word(pred, t)))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_pred = word(pred, t);
    let ghost before_phase = parity(phase, before_pred);
    put_tag(out, 49, Ghost(mbar(target, before_phase)))?;
    put_mbar(out, target, Ghost(before_phase))?;
    put_parity(out, phase, Ghost(before_pred))?;
    put_word(out, pred, Ghost(t))
}

fn put_mma(
    out: &mut Vec<u8>,
    d_f4: [RegF32; 4],
    a_r4: [Reg32; 4],
    b_r2: [Reg32; 2],
    c_f4: [RegF32; 4],
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(51, f4(d_f4, r4(a_r4, r2(b_r2, f4(c_f4, t))))),
            t,
            true,
            r.is_ok(),
        ),
{
    let ghost before_c_f4 = f4(c_f4, t);
    let ghost before_b_r2 = r2(b_r2, before_c_f4);
    let ghost before_a_r4 = r4(a_r4, before_b_r2);
    put_tag(out, 51, Ghost(f4(d_f4, before_a_r4)))?;
    put_f4(out, d_f4, Ghost(before_a_r4))?;
    put_r4(out, a_r4, Ghost(before_b_r2))?;
    put_r2(out, b_r2, Ghost(before_c_f4))?;
    put_f4(out, c_f4, Ghost(t))
}

fn put_wgmma_ss(
    out: &mut Vec<u8>,
    d_regs: &[RegF32],
    desc_a: u32,
    desc_b: u32,
    n_dim: u32,
    scale_d: bool,
    trans_a: bool,
    trans_b: bool,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(
                53,
                floats(
                    d_regs@,
                    word(
                        desc_a,
                        word(desc_b, word(n_dim, flag(scale_d, flag(trans_a, flag(trans_b, t))))),
                    ),
                ),
            ),
            t,
            d_regs@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    let ghost before_trans_b = flag(trans_b, t);
    let ghost before_trans_a = flag(trans_a, before_trans_b);
    let ghost before_scale_d = flag(scale_d, before_trans_a);
    let ghost before_n_dim = word(n_dim, before_scale_d);
    let ghost before_desc_b = word(desc_b, before_n_dim);
    let ghost before_desc_a = word(desc_a, before_desc_b);
    put_tag(out, 53, Ghost(floats(d_regs@, before_desc_a)))?;
    put_floats(out, d_regs, Ghost(before_desc_a))?;
    put_word(out, desc_a, Ghost(before_desc_b))?;
    put_word(out, desc_b, Ghost(before_n_dim))?;
    put_word(out, n_dim, Ghost(before_scale_d))?;
    put_flag(out, scale_d, Ghost(before_trans_a))?;
    put_flag(out, trans_a, Ghost(before_trans_b))?;
    put_flag(out, trans_b, Ghost(t))
}

fn put_wgmma_rs(
    out: &mut Vec<u8>,
    d_regs: &[RegF32],
    a_r4: [Reg32; 4],
    desc_b: u32,
    n_dim: u32,
    scale_d: bool,
    trans_b: bool,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(
            old(out)@,
            final(out)@,
            tag(
                54,
                floats(
                    d_regs@,
                    r4(a_r4, word(desc_b, word(n_dim, flag(scale_d, flag(trans_b, t))))),
                ),
            ),
            t,
            d_regs@.len() <= MAX_BYTES,
            r.is_ok(),
        ),
{
    let ghost before_trans_b = flag(trans_b, t);
    let ghost before_scale_d = flag(scale_d, before_trans_b);
    let ghost before_n_dim = word(n_dim, before_scale_d);
    let ghost before_desc_b = word(desc_b, before_n_dim);
    let ghost before_a_r4 = r4(a_r4, before_desc_b);
    put_tag(out, 54, Ghost(floats(d_regs@, before_a_r4)))?;
    put_floats(out, d_regs, Ghost(before_a_r4))?;
    put_r4(out, a_r4, Ghost(before_desc_b))?;
    put_word(out, desc_b, Ghost(before_n_dim))?;
    put_word(out, n_dim, Ghost(before_scale_d))?;
    put_flag(out, scale_d, Ghost(before_trans_b))?;
    put_flag(out, trans_b, Ghost(t))
}

fn put_wait_group(out: &mut Vec<u8>, max_pending: u32, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, tag(56, word(max_pending, t)), t, true, r.is_ok()),
{
    put_tag(out, 56, Ghost(word(max_pending, t)))?;
    put_word(out, max_pending, Ghost(t))
}

fn get_inputs(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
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

fn get_integer(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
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

fn get_wide_and_predicate(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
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

fn get_float(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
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

fn get_select_and_convert(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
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

fn get_memory(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        33 <= op <= 38,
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
        33 => {
            let (dst_f, s) = get_word(s)?;
            let (addr_rd, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::LdGlobalF32 {
                        dst_f: RegF32 { id: dst_f },
                        addr_rd: Reg64 { id: addr_rd },
                    },
                    s,
                ),
            )
        },
        34 => {
            let (addr_rd, s) = get_word(s)?;
            let (val_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::StGlobalF32 {
                        addr_rd: Reg64 { id: addr_rd },
                        val_f: RegF32 { id: val_f },
                    },
                    s,
                ),
            )
        },
        35 => {
            let (dst_f, s) = get_word(s)?;
            let (tmp_h, s) = get_word(s)?;
            let (addr_rd, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::LdGlobalBf16ToF32 {
                        dst_f: RegF32 { id: dst_f },
                        tmp_h: Reg16 { id: tmp_h },
                        addr_rd: Reg64 { id: addr_rd },
                    },
                    s,
                ),
            )
        },
        36 => {
            let (addr_rd, s) = get_word(s)?;
            let (tmp_h, s) = get_word(s)?;
            let (val_f, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::StGlobalF32AsBf16 {
                        addr_rd: Reg64 { id: addr_rd },
                        tmp_h: Reg16 { id: tmp_h },
                        val_f: RegF32 { id: val_f },
                    },
                    s,
                ),
            )
        },
        37 => {
            let (dst_r4, s) = get_r4(s)?;
            let (addr_r, s) = get_word(s)?;
            let (trans, s) = get_flag(s)?;
            Ok((KernelInst::LdMatrixX4B16 { dst_r4, addr_r: Reg32 { id: addr_r }, trans }, s))
        },
        _ => {
            let (addr_r, s) = get_word(s)?;
            let (vals_r4, s) = get_r4(s)?;
            let (trans, s) = get_flag(s)?;
            Ok((KernelInst::StMatrixX4B16 { addr_r: Reg32 { id: addr_r }, vals_r4, trans }, s))
        },
    }
}

fn get_bulk(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        39 <= op <= 44,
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
        39 => {
            let (map_id, s) = get_word(s)?;
            let (desc_rd, s) = get_word(s)?;
            let (dst_smem, s) = get_word(s)?;
            let (coords, s) = get_regs(s)?;
            let (mbar, s) = get_mbar(s)?;
            Ok(
                (
                    KernelInst::TmaLoadG2S {
                        map_id,
                        desc_rd: Reg64 { id: desc_rd },
                        dst_smem: Reg32 { id: dst_smem },
                        coords: Arc::new(coords),
                        mbar,
                    },
                    s,
                ),
            )
        },
        40 => {
            let (map_id, s) = get_word(s)?;
            let (desc_rd, s) = get_word(s)?;
            let (coords, s) = get_regs(s)?;
            let (src_smem, s) = get_word(s)?;
            Ok(
                (
                    KernelInst::TmaStoreS2G {
                        map_id,
                        desc_rd: Reg64 { id: desc_rd },
                        coords: Arc::new(coords),
                        src_smem: Reg32 { id: src_smem },
                    },
                    s,
                ),
            )
        },
        41 => { Ok((KernelInst::BulkCommitGroup, s)) },
        42 => {
            let (max_pending, s) = get_word(s)?;
            let (read_only, s) = get_flag(s)?;
            Ok((KernelInst::BulkWaitGroup { max_pending, read_only }, s))
        },
        43 => { Ok((KernelInst::FenceProxyAsyncSharedCta, s)) },
        _ => { Ok((KernelInst::BarSync, s)) },
    }
}

fn get_barrier(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        45 <= op <= 50,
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
        45 => {
            let (target, s) = get_mbar(s)?;
            let (expected_arrivals, s) = get_word(s)?;
            Ok((KernelInst::MbarrierInit { target, expected_arrivals }, s))
        },
        46 => { Ok((KernelInst::FenceMbarrierInitReleaseCluster, s)) },
        47 => {
            let (target, s) = get_mbar(s)?;
            let (tx_bytes, s) = get_word(s)?;
            Ok((KernelInst::MbarrierArriveExpectTx { target, tx_bytes }, s))
        },
        48 => {
            let (target, s) = get_mbar(s)?;
            Ok((KernelInst::MbarrierArrive { target }, s))
        },
        49 => {
            let (target, s) = get_mbar(s)?;
            let (parity, s) = get_parity(s)?;
            let (pred, s) = get_word(s)?;
            Ok((KernelInst::MbarrierWaitParity { target, parity, pred: Pred { id: pred } }, s))
        },
        _ => {
            let (regs, s) = get_word(s)?;
            let (is_inc, s) = get_flag(s)?;
            Ok((KernelInst::SetMaxNReg { regs, is_inc }, s))
        },
    }
}

fn get_matrix(op: u8, s: &[u8]) -> (r: Result<(KernelInst, &[u8]), WireError>)
    requires
        51 <= op <= 56,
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
        51 => {
            let (d_f4, s) = get_f4(s)?;
            let (a_r4, s) = get_r4(s)?;
            let (b_r2, s) = get_r2(s)?;
            let (c_f4, s) = get_f4(s)?;
            Ok((KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 }, s))
        },
        52 => { Ok((KernelInst::WgmmaFence, s)) },
        53 => {
            let (d_regs, s) = get_floats(s)?;
            let (desc_a, s) = get_word(s)?;
            let (desc_b, s) = get_word(s)?;
            let (n_dim, s) = get_word(s)?;
            let (scale_d, s) = get_flag(s)?;
            let (trans_a, s) = get_flag(s)?;
            let (trans_b, s) = get_flag(s)?;
            Ok(
                (
                    KernelInst::WgmmaMmaAsyncSsBf16 {
                        d_regs: Arc::new(d_regs),
                        desc_a: Reg64 { id: desc_a },
                        desc_b: Reg64 { id: desc_b },
                        n_dim,
                        scale_d,
                        trans_a,
                        trans_b,
                    },
                    s,
                ),
            )
        },
        54 => {
            let (d_regs, s) = get_floats(s)?;
            let (a_r4, s) = get_r4(s)?;
            let (desc_b, s) = get_word(s)?;
            let (n_dim, s) = get_word(s)?;
            let (scale_d, s) = get_flag(s)?;
            let (trans_b, s) = get_flag(s)?;
            Ok(
                (
                    KernelInst::WgmmaMmaAsyncRsBf16 {
                        d_regs: Arc::new(d_regs),
                        a_r4,
                        desc_b: Reg64 { id: desc_b },
                        n_dim,
                        scale_d,
                        trans_b,
                    },
                    s,
                ),
            )
        },
        55 => { Ok((KernelInst::WgmmaCommitGroup, s)) },
        _ => {
            let (max_pending, s) = get_word(s)?;
            Ok((KernelInst::WgmmaWaitGroup { max_pending }, s))
        },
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
    proof {
        reveal(inst_parts);
    }
    Err(WireError::InvalidTag)
}

} // verus!
