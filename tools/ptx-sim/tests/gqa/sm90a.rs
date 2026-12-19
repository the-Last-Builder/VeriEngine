#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::{
    Control, Row, TILE, Transfers, declarations, launch_config, mask, offset, pack_weights, threads,
};
use crate::sota_dsl::try_array;
use std::array::from_fn;
use verikernel::{
    CmpOp, Def, Kernel, PtxPreview, Reg32, Reg64, RegF32, Result, SharedB8, SwizzleKind, WgmmaAcc,
    build_unverified,
};

/// Emits a 4-warp (`64x64` BF16 `Xor128B`) `cvt.rn.bf16x2.f32` + `stmatrix.sync.aligned.m8n8.x4`
/// epilogue storing 32 `f32` accumulator registers into `dst_region` (8192 B, aligned 128 B).
fn emit_stmatrix_epilogue_64x64<'k>(
    k: &mut Kernel<'k>,
    d_regs: &[Def<'k, RegF32>; 32],
    dst_region: SharedB8<'k>,
    wg_warp: Def<'k, Reg32>,
    lane: Def<'k, Reg32>,
) -> Result<()> {
    let (
        dst_r,
        lr8_r,
        lm_r,
        lmr_r,
        lmc_r,
        riw_r,
        wrow_r,
        rbyte_r,
        cbyte_r,
        off_r,
        stb_r,
        swzb_r,
        swz_r,
    ) = (
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
        k.r()?,
    );
    let dst_base = k.smem_base(dst_r, dst_region)?;
    let lr8 = k.and_b32(lr8_r, lane, 7)?;
    let lm = k.shr_u32(lm_r, lane, 3)?;
    let lmr = k.and_b32(lmr_r, lm, 1)?;
    let lmc = k.shr_u32(lmc_r, lm, 1)?;
    let riw = k.mad_lo_u32(riw_r, lmr, 8, lr8)?;
    let wrow = k.mad_lo_u32(wrow_r, wg_warp, 16, riw)?;
    let rbyte = k.mul_lo_u32(rbyte_r, wrow, 128)?;
    let cbyte = k.mul_lo_u32(cbyte_r, lmc, 16)?;
    let off = k.add_u32(off_r, rbyte, cbyte)?;
    let stbase = k.add_u32(stb_r, dst_base, off)?;
    let swzb = k.and_b32(swzb_r, wrow, 7)?;
    let swz = k.shl_b32(swz_r, swzb, 4)?;

    for strip in 0..4usize {
        let pk: [Def<'k, Reg32>; 4] = try_array(|p| {
            let lo = strip * 8 + p * 2;
            let hi = lo + 1;
            let dst = k.r()?;
            k.cvt_rn_bf16x2_f32(dst, d_regs[hi], d_regs[lo])
        })?;
        let unswz = offset(k, stbase, (strip * 32) as u32)?;
        let addr_r = k.r()?;
        let addr = k.xor_b32(addr_r, unswz, swz)?;
        k.stmatrix_x4_b16(addr, pk, false)?;
    }
    Ok(())
}

pub fn wgmma_kernel(control: Control, slots: u32, reverse_rescale: bool) -> PtxPreview {
    fn emit<'k>(
        k: &mut Kernel<'k>,
        control: Control,
        slots: u32,
        reverse_rescale: bool,
    ) -> Result<()> {
        let storage = declarations(k, true, slots)?;
        let t = threads(k)?;
        let tr = Transfers::start(k, &storage, &t, slots, control)?;
        let columns: [_; 8] = from_fn(|i| if reverse_rescale { 7 - i } else { i });
        let prod_p = k.pred()?;
        let producer = k.setp_u32(prod_p, CmpOp::Eq, t.group, 0)?;
        let consumer = |k: &mut Kernel<'k>, half: usize| -> Result<()> {
            k.setmaxnreg_inc(168)?;
            let lo = offset(k, tr.q, half as u32 * 2 * TILE)?;
            let hi_r = k.r()?;
            let hi = k.add_u32(hi_r, lo, TILE)?;
            let q: [Def<'_, Reg64>; 2] = try_array(|i| {
                let d = k.rd()?;
                k.gmma_smem_desc(d, [lo, hi][i], SwizzleKind::Xor128B)
            })?;
            let (r1_r, r2_r, r3_r) = (k.r()?, k.r()?, k.r()?);
            let row = k.add_u32(
                r1_r,
                [tr.row, tr.bottom.expect("hopper bottom row")][half],
                t.row,
            )?;
            let row = k.mad_lo_u32(r2_r, t.warp, 16, row)?;
            let rows = [row, k.add_u32(r3_r, row, 8)?];
            let state = [Row::new(k)?, Row::new(k)?];
            let out_init: [Def<'_, RegF32>; 64] = try_array(|_| {
                let r = k.f32()?;
                k.mov_f32(r, 0.0f32.to_bits())
            })?;
            let mut carries = [state[0].max; 68];
            carries[0] = state[0].max;
            carries[1] = state[0].sum;
            carries[2] = state[1].max;
            carries[3] = state[1].sum;
            carries[4..68].copy_from_slice(&out_init);

            let carries = tr.consume(k, carries, |k, key, [kl, kh, vl, vh], empty, carries| {
                let state = [
                    Row {
                        max: carries[0],
                        sum: carries[1],
                    },
                    Row {
                        max: carries[2],
                        sum: carries[3],
                    },
                ];
                let mut out: [[Def<'_, RegF32>; 32]; 2] =
                    [from_fn(|i| carries[4 + i]), from_fn(|i| carries[36 + i])];
                let k_descs: [Def<'_, Reg64>; 2] = try_array(|i| {
                    let d = k.rd()?;
                    k.gmma_smem_desc(d, [kl, kh][i], SwizzleKind::Xor128B)
                })?;
                let mut scores: [Def<'_, RegF32>; 32] = try_array(|_| {
                    let r = k.f32()?;
                    k.mov_f32(r, 0.0f32.to_bits())
                })?;
                k.wgmma_fence()?;
                for i in 0..8 {
                    let [a, b]: [Def<'_, Reg64>; 2] = try_array(|idx| {
                        let base = [q[i / 4], k_descs[i / 4]][idx];
                        if i % 4 == 0 {
                            Ok(base)
                        } else {
                            let d = k.rd()?;
                            k.gmma_desc_add_byte_offset(d, base, (i % 4) as u32 * 32)
                        }
                    })?;
                    if control != Control::OmitFirstQk || (half, i) != (0, 0) {
                        let acc = if i == 0 {
                            WgmmaAcc::New(scores.map(Def::reg))
                        } else {
                            WgmmaAcc::InPlace(scores)
                        };
                        scores = k.wgmma_mma_async_ss_bf16(acc, a, b, false, false)?;
                    }
                }
                k.wgmma_commit_group()?;
                k.wgmma_wait_group(0)?;
                let mut scores: [Def<'_, RegF32>; 32] = try_array(|i| {
                    let dst = k.f32()?;
                    k.mul_rn_f32(dst, scores[i], 0.088_388_35f32.to_bits())
                })?;
                if control == Control::OmitDiagonalMask && half == 0 {
                    let later_p = k.pred()?;
                    let later = k.setp_u32(later_p, CmpOp::Gt, key, tr.row)?;
                    let ([], masked) =
                        k.if_then_state(later, ([], scores), |k, ([], scores)| {
                            Ok(([], mask(k, scores, rows, key, t.col)?))
                        })?;
                    scores = masked;
                } else {
                    scores = mask(k, scores, rows, key, t.col)?;
                }
                let updates = try_array(|r| {
                    let update = state[r].update(k, &scores, r, false, [2, 1])?;
                    for col in columns {
                        let i = col * 4 + r * 2;
                        for regs in &mut out {
                            for x in &mut regs[i..i + 2] {
                                *x = k.mul_rn_f32(x.reg(), *x, update.alpha)?;
                            }
                        }
                    }
                    Ok(update)
                })?;
                let v: [Def<'_, Reg64>; 2] = try_array(|i| {
                    let d = k.rd()?;
                    k.gmma_smem_desc(d, [vl, vh][i], SwizzleKind::Xor128B)
                })?;
                let weights = pack_weights(k, &updates)?;
                k.wgmma_fence()?;
                for (i, quad) in weights.into_iter().enumerate() {
                    let descriptors: [Def<'_, Reg64>; 2] = try_array(|idx| {
                        let base = v[idx];
                        if i == 0 {
                            Ok(base)
                        } else {
                            let d = k.rd()?;
                            k.gmma_desc_add_byte_offset(d, base, i as u32 * 2048)
                        }
                    })?;
                    for (col, (regs, desc)) in out.iter_mut().zip(descriptors).enumerate() {
                        let mut fragment = quad;
                        if control == Control::SwapPvFragment && (half, i, col) == (0, 0, 0) {
                            fragment.swap(0, 1);
                        }
                        *regs = k.wgmma_mma_async_rs_bf16(
                            WgmmaAcc::InPlace(*regs),
                            fragment,
                            desc,
                            true,
                        )?;
                    }
                }
                k.wgmma_commit_group()?;
                k.wgmma_wait_group(0)?;
                k.mbarrier_arrive(empty)?;
                let max0 = k.mov_f32(state[0].max.reg(), updates[0].max)?;
                let max1 = k.mov_f32(state[1].max.reg(), updates[1].max)?;
                let mut next = [max0; 68];
                next[0] = max0;
                next[1] = updates[0].sum;
                next[2] = max1;
                next[3] = updates[1].sum;
                next[4..36].copy_from_slice(&out[0]);
                next[36..68].copy_from_slice(&out[1]);
                Ok(next)
            })?;
            let (inv0_r, inv1_r) = (k.f32()?, k.f32()?);
            let inv = [
                k.rcp_approx_ftz_f32(inv0_r, carries[1])?,
                k.rcp_approx_ftz_f32(inv1_r, carries[3])?,
            ];
            let mut out: [[Def<'_, RegF32>; 32]; 2] =
                [from_fn(|i| carries[4 + i]), from_fn(|i| carries[36 + i])];
            for i in 0..8 {
                for regs in &mut out {
                    for (j, x) in regs[4 * i..4 * i + 4].iter_mut().enumerate() {
                        let dst = k.f32()?;
                        *x = k.mul_rn_f32(dst, *x, inv[j / 2])?;
                    }
                }
            }
            for (i, regs) in out.iter().enumerate() {
                emit_stmatrix_epilogue_64x64(
                    k,
                    regs,
                    storage.output[2 * half + i],
                    t.warp,
                    t.lane,
                )?;
            }
            Ok(())
        };
        k.if_else(
            producer,
            |k| {
                k.setmaxnreg_dec(40)?;
                tr.produce(k, &storage)
            },
            |k| {
                let top_p = k.pred()?;
                let top = k.setp_u32(top_p, CmpOp::Eq, t.group, 1)?;
                k.if_else(top, |k| consumer(k, 0), |k| consumer(k, 1))
            },
        )?;
        tr.store(k, &storage)
    }

    build_unverified(launch_config(true), |k| {
        emit(k, control, slots, reverse_rescale)
    })
    .expect("build Hopper GQA kernel")
}
