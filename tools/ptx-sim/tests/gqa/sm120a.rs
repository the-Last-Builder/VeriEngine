#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::{Control, Row, TILE, Transfers, declarations, mask, offset, pack_weights, threads};
use std::array::from_fn;
use verikernel_dsl::{KernelBuilder, MmaAcc};

/// Choose when to issue K loads and independent value accumulations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AttentionSchedule {
    Baseline,
    PrefetchKeys,
    StripeKeys,
    InterleaveValues,
    StripeKeysAndValues,
}

pub fn mma_kernel(
    control: Control,
    schedule: AttentionSchedule,
    offsets: [u32; 2],
) -> KernelBuilder {
    use AttentionSchedule::*;
    let (mut kb, storage) = declarations(false, 2);
    let t = threads(&mut kb);
    let lane16 = kb.and_b32_imm(t.lane, 15);
    let lane8 = kb.and_b32_imm(t.lane, 7);
    let bit4 = kb.shr_u32_imm(t.lane, 4);
    let upper = kb.shr_u32_imm(t.lane, 3);
    let bit3 = kb.and_b32_imm(upper, 1);
    let col_qv = kb.shl_b32_imm(bit4, 4);
    let col_k = kb.shl_b32_imm(bit3, 4);
    let row_k = kb.mad_lo_u32_imm(bit4, 8, lane8);
    let tr = Transfers::start(&mut kb, &storage, &t, 2, control);
    let group = kb.shr_u32_imm(t.group, 1);
    let zero = kb.const_f32(0.0);
    let packed: [[_; 16]; 2] = from_fn(|_| from_fn(|_| kb.cvt_rn_bf16x2_f32(zero, zero)));
    let producer = kb.setp_eq_u32_imm(t.group, 0);
    kb.if_else(
        producer,
        |kb| tr.produce(kb, &storage),
        |kb| {
            let q_high = kb.add_u32_imm(tr.q, 2 * TILE);
            let first = kb.shl_b32_imm(group, 6);
            let warp_row = kb.mad_lo_u32_imm(t.warp, 16, first);
            let lane_row = kb.add_u32(warp_row, lane16);
            let bytes = kb.mul_lo_u32_imm(lane_row, 128);
            let q_offset = kb.add_u32(bytes, col_qv);
            let bits = kb.and_b32_imm(lane16, 7);
            let q_swizzle = kb.shl_b32_imm(bits, 4);
            let q_bases = [tr.q, q_high].map(|base| kb.add_u32(base, q_offset));
            let bytes = kb.mul_lo_u32_imm(row_k, 128);
            let k_offset = kb.add_u32(bytes, col_k);
            let bits = kb.and_b32_imm(lane8, 7);
            let k_swizzle = kb.shl_b32_imm(bits, 4);
            let bytes = kb.mul_lo_u32_imm(lane16, 128);
            let v_offset = kb.add_u32(bytes, col_qv);
            let query = kb.add_u32(tr.row, warp_row);
            let first = kb.add_u32(query, t.row);
            let rows = [first, kb.add_u32_imm(first, 8)];
            let state = [Row::new(kb), Row::new(kb)];
            let mut out: [[_; 8]; 2] = from_fn(|_| from_fn(|_| MmaAcc::zero(kb)));
            let q = q_bases.map(|base| {
                from_fn::<_, 4, _>(|i| {
                    let addr = offset(kb, base, i as u32 * 32);
                    let addr = kb.xor_b32(addr, q_swizzle);
                    kb.ldmatrix_x4_b16(addr)
                })
            });
            tr.consume(kb, |kb, key, [kl, kh, vl, vh], empty| {
                let mut dots: [_; 8] = from_fn(|_| MmaAcc::zero(kb));
                let prefetch = matches!(schedule, PrefetchKeys | StripeKeysAndValues);
                let columns = if matches!(schedule, StripeKeys | StripeKeysAndValues) {
                    [0, 2, 1, 3]
                } else {
                    [0, 1, 2, 3]
                };
                for (half, (base, queries)) in [kl, kh].into_iter().zip(q).enumerate() {
                    let base = kb.add_u32(base, k_offset);
                    for (i, query) in queries.into_iter().enumerate() {
                        for pairs in columns.chunks(if prefetch { 2 } else { 1 }) {
                            let mut keys = [[tr.columns[0]; 4]; 2];
                            for (&pair, dest) in pairs.iter().zip(&mut keys) {
                                let addr = offset(kb, base, (pair * 2048 + i * 32) as u32);
                                let addr = kb.xor_b32(addr, k_swizzle);
                                *dest = kb.ldmatrix_x4_b16(addr);
                            }
                            for (&pair, [a, b, c, d]) in pairs.iter().zip(keys) {
                                if control != Control::OmitFirstQk || (half, i, pair) != (0, 0, 0) {
                                    dots[pair * 2].mma_bf16(kb, query, [a, b]);
                                }
                                dots[pair * 2 + 1].mma_bf16(kb, query, [c, d]);
                            }
                        }
                    }
                }
                let mut scores: Vec<_> = dots
                    .into_iter()
                    .flat_map(|dot| dot.regs())
                    .map(|x| kb.mul_f32_imm(x, 0.127_517_43))
                    .collect();
                let boundary = if control == Control::OmitDiagonalMask {
                    kb.setp_gt_u32(key, tr.row)
                } else {
                    kb.setp_ge_u32(key, tr.row)
                };
                kb.if_then(boundary, |kb| mask(kb, &mut scores, rows, key, t.col, true));
                let updates: [_; 2] = from_fn(|r| state[r].update(kb, &scores, r, true, offsets));
                let rescale = |kb: &mut KernelBuilder, tile: &mut MmaAcc| {
                    tile.scale_in_place_f32(kb, updates[0].alpha, updates[1].alpha)
                };
                let interleave = matches!(schedule, InterleaveValues | StripeKeysAndValues);
                let order = if interleave {
                    [(0, 0), (1, 0), (0, 1), (1, 1)]
                } else {
                    for tile in out.iter_mut().flatten() {
                        rescale(kb, tile);
                    }
                    [(0, 0), (0, 1), (1, 0), (1, 1)]
                };
                let weights = pack_weights(kb, &updates);
                let bases = [vl, vh].map(|base| kb.add_u32(base, v_offset));
                let columns = if schedule == StripeKeysAndValues && control != Control::SequentialPv
                {
                    columns
                } else {
                    [0, 1, 2, 3]
                };
                for (i, quad) in weights.into_iter().enumerate() {
                    for pair in columns {
                        let addresses =
                            bases.map(|base| offset(kb, base, (i * 2048 + pair * 32) as u32));
                        let values = addresses.map(|addr| {
                            let addr = kb.xor_b32(addr, q_swizzle);
                            kb.ldmatrix_x4_trans_b16(addr)
                        });
                        for (half, col) in order {
                            let tile = &mut out[half][pair * 2 + col];
                            if interleave && i == 0 {
                                rescale(kb, tile);
                            }
                            let v = values[half];
                            let mut fragment = [v[2 * col], v[2 * col + 1]];
                            if control == Control::SwapPvFragment
                                && (i, pair, half, col) == (0, 0, 0, 0)
                            {
                                fragment.swap(0, 1);
                            }
                            tile.mma_bf16(kb, quad, fragment);
                        }
                    }
                }
                empty.arrive_cta(kb);
                for (row, update) in state.iter().zip(updates) {
                    kb.assign_f32(row.max, update.max);
                }
            });
            let inv = state.map(|row| kb.rcp_approx_ftz_f32(row.sum));
            for (tiles, dst) in out.into_iter().zip(packed) {
                for (tile, pair) in tiles.into_iter().zip(dst.as_chunks::<2>().0) {
                    let regs = tile.regs();
                    let [a, b, c, d] = from_fn(|j| kb.mul_f32(regs[j], inv[j / 2]));
                    let lo = kb.cvt_rn_bf16x2_f32(b, a);
                    let hi = kb.cvt_rn_bf16x2_f32(d, c);
                    kb.assign_u32(pair[0], lo);
                    kb.assign_u32(pair[1], hi);
                }
            }
        },
    );
    // The full CTA must release Q before the consumers reuse it for the output.
    kb.bar_sync();
    let consumer = kb.setp_ne_u32_imm(t.group, 0);
    kb.if_then(consumer, |kb| {
        let low = kb.and_b32_imm(t.lane, 7);
        let matrix = kb.shr_u32_imm(t.lane, 3);
        let r = kb.and_b32_imm(matrix, 1);
        let c = kb.shr_u32_imm(matrix, 1);
        let row = kb.mad_lo_u32_imm(r, 8, low);
        let col = kb.mul_lo_u32_imm(c, 16);
        let first = kb.shl_b32_imm(group, 7);
        let first = kb.mad_lo_u32_imm(t.warp, 16, first);
        let row = kb.add_u32(first, row);
        for (row, regs) in [row, kb.add_u32_imm(row, 64)].into_iter().zip(packed) {
            let bytes = kb.mul_lo_u32_imm(row, 128);
            let bytes = kb.add_u32(bytes, col);
            let base = kb.add_u32(tr.q, bytes);
            let bits = kb.and_b32_imm(row, 7);
            let swizzle = kb.shl_b32_imm(bits, 4);
            for (i, &quad) in regs.as_chunks::<4>().0.iter().enumerate() {
                let addr = offset(kb, base, i as u32 * 32);
                let addr = kb.xor_b32(addr, swizzle);
                kb.stmatrix_x4_b16(addr, quad, false);
            }
        }
    });
    tr.store(&mut kb, &storage);
    kb
}
