#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::{Control, Row, TILE, Transfers, declarations, mask, offset, pack_weights, threads};
use std::array::from_fn;
use verikernel_dsl::{KernelBuilder, Reg32, RegF32, SmemRegion, SwizzleLayout};

/// Emits a 4-warp (`64x64` BF16 `Xor128B`) `cvt.rn.bf16x2.f32` + `stmatrix.sync.aligned.m8n8.x4`
/// epilogue storing 32 `f32` accumulator registers into `dst_region` (8192 B, aligned 128 B).
fn emit_stmatrix_epilogue_64x64(
    kb: &mut KernelBuilder,
    d_regs: &[RegF32],
    dst_region: &SmemRegion,
    wg_warp: Reg32,
    lane: Reg32,
) {
    assert_eq!(d_regs.len(), 32, "64x64 epilogue expects 32 f32 acc regs");
    let dst_base = kb.smem_base(dst_region);
    let lr8 = kb.and_b32_imm(lane, 7);
    let lm = kb.shr_u32_imm(lane, 3);
    let lmr = kb.and_b32_imm(lm, 1);
    let lmc = kb.shr_u32_imm(lm, 1);
    let riw = kb.mad_lo_u32_imm(lmr, 8, lr8);
    let wrow = kb.mad_lo_u32_imm(wg_warp, 16, riw);
    let rbyte = kb.mul_lo_u32_imm(wrow, 128);
    let cbyte = kb.mul_lo_u32_imm(lmc, 16);
    let off = kb.add_u32(rbyte, cbyte);
    let stbase = kb.add_u32(dst_base, off);
    let swzb = kb.and_b32_imm(wrow, 7);
    let swz = kb.shl_b32_imm(swzb, 4);

    for strip in 0..4usize {
        let mut pk = [lr8; 4];
        for (p, dst_pk) in pk.iter_mut().enumerate() {
            let lo = strip * 8 + p * 2;
            let hi = lo + 1;
            *dst_pk = kb.cvt_rn_bf16x2_f32(d_regs[hi], d_regs[lo]);
        }
        let unswz = if strip == 0 {
            stbase
        } else {
            kb.add_u32_imm(stbase, (strip * 32) as u32)
        };
        let addr = kb.xor_b32(unswz, swz);
        kb.stmatrix_x4_b16(addr, pk, false);
    }
}

pub fn wgmma_kernel(control: Control, slots: u32, reverse_rescale: bool) -> KernelBuilder {
    let (mut kb, storage) = declarations(true, slots);
    let t = threads(&mut kb);
    let tr = Transfers::start(&mut kb, &storage, &t, slots, control);
    let columns: [_; 8] = from_fn(|i| if reverse_rescale { 7 - i } else { i });
    let producer = kb.setp_eq_u32_imm(t.group, 0);
    let consumer = |kb: &mut KernelBuilder, half: usize| {
        kb.setmaxnreg_inc(168);
        let lo = offset(kb, tr.q, half as u32 * 2 * TILE);
        let hi = kb.add_u32_imm(lo, TILE);
        let q = [lo, hi].map(|base| kb.gmma_smem_desc(base, SwizzleLayout::Xor128B));
        let row = kb.add_u32([tr.row, tr.bottom.unwrap()][half], t.row);
        let row = kb.mad_lo_u32_imm(t.warp, 16, row);
        let rows = [row, kb.add_u32_imm(row, 8)];
        let state = [Row::new(kb), Row::new(kb)];
        let mut out: [[_; 32]; 2] = from_fn(|_| from_fn(|_| kb.const_f32(0.0)));
        tr.consume(kb, |kb, key, [kl, kh, vl, vh], empty| {
            let k = [kl, kh].map(|base| kb.gmma_smem_desc(base, SwizzleLayout::Xor128B));
            let mut scores: [_; 32] = from_fn(|_| kb.const_f32(0.0));
            kb.wgmma_fence();
            for i in 0..8 {
                let [a, b] = [q[i / 4], k[i / 4]].map(|base| {
                    if i % 4 == 0 {
                        base
                    } else {
                        kb.gmma_desc_add_byte_offset(base, (i % 4) as u32 * 32)
                    }
                });
                if control != Control::OmitFirstQk || (half, i) != (0, 0) {
                    kb.wgmma_ss_bf16_f32(&scores, a, b, i != 0).unwrap();
                }
            }
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);
            for x in &mut scores {
                *x = kb.mul_f32_imm(*x, 0.088_388_35);
            }
            if control == Control::OmitDiagonalMask && half == 0 {
                let later = kb.setp_gt_u32(key, tr.row);
                kb.if_then(later, |kb| mask(kb, &mut scores, rows, key, t.col, true));
            } else {
                mask(kb, &mut scores, rows, key, t.col, false);
            }
            let updates = from_fn(|r| {
                let update = state[r].update(kb, &scores, r, false, [2, 1]);
                for col in columns {
                    let i = col * 4 + r * 2;
                    for regs in &out {
                        for &x in &regs[i..i + 2] {
                            kb.mul_f32_into(x, x, update.alpha);
                        }
                    }
                }
                update
            });
            let v = [vl, vh].map(|base| kb.gmma_smem_desc(base, SwizzleLayout::Xor128B));
            let weights = pack_weights(kb, &updates);
            kb.wgmma_fence();
            for (i, quad) in weights.into_iter().enumerate() {
                let descriptors = v.map(|base| {
                    if i == 0 {
                        base
                    } else {
                        kb.gmma_desc_add_byte_offset(base, i as u32 * 2048)
                    }
                });
                for (col, (regs, desc)) in out.iter().zip(descriptors).enumerate() {
                    let mut fragment = quad;
                    if control == Control::SwapPvFragment && (half, i, col) == (0, 0, 0) {
                        fragment.swap(0, 1);
                    }
                    kb.wgmma_rs_bf16_f32_trans_b(regs, fragment, desc, true)
                        .unwrap();
                }
            }
            kb.wgmma_commit_group();
            kb.wgmma_wait_group(0);
            empty.arrive_cta(kb);
            for (row, update) in state.iter().zip(updates) {
                kb.assign_f32(row.max, update.max);
            }
        });
        let inv = state.map(|row| kb.rcp_approx_ftz_f32(row.sum));
        for i in 0..8 {
            for regs in &mut out {
                for (j, x) in regs[4 * i..4 * i + 4].iter_mut().enumerate() {
                    *x = kb.mul_f32(*x, inv[j / 2]);
                }
            }
        }
        for (i, regs) in out.iter().enumerate() {
            emit_stmatrix_epilogue_64x64(kb, regs, &storage.output[2 * half + i], t.warp, t.lane);
        }
    };
    kb.if_else(
        producer,
        |kb| {
            kb.setmaxnreg_dec(40);
            tr.produce(kb, &storage);
        },
        |kb| {
            let top = kb.setp_eq_u32_imm(t.group, 1);
            kb.if_else(top, |kb| consumer(kb, 0), |kb| consumer(kb, 1));
        },
    );
    tr.store(&mut kb, &storage);
    kb
}
