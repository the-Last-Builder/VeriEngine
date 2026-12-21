//! Instruction encoders for frozen `KernelProgram` v1.
use super::super::operands::*;
use super::*;
use crate::wire::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use vstd::prelude::*;

verus! {

pub(crate) fn put_inst(out: &mut Vec<u8>, v: &KernelInst, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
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
        KernelInst::RsqrtApproxFtzF32 { dst_f, src_f } => put_two_words(
            out,
            57,
            dst_f.id,
            src_f.id,
            Ghost(t),
        ),
        KernelInst::LdGlobalU32 { dst_r, addr_rd } => put_two_words(
            out,
            58,
            dst_r.id,
            addr_rd.id,
            Ghost(t),
        ),
        KernelInst::StGlobalU32 { addr_rd, val_r } => put_two_words(
            out,
            59,
            addr_rd.id,
            val_r.id,
            Ghost(t),
        ),
        KernelInst::LdGlobalU64 { dst_rd, addr_rd } => put_two_words(
            out,
            60,
            dst_rd.id,
            addr_rd.id,
            Ghost(t),
        ),
        KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => put_two_words(
            out,
            61,
            dst_r.id,
            addr_rd.id,
            Ghost(t),
        ),
        KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => put_two_words(
            out,
            62,
            addr_rd.id,
            val_r.id,
            Ghost(t),
        ),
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

} // verus!
