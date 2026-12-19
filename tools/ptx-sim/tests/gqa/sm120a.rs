#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use super::{
    Control, Row, TILE, Transfers, declarations, launch_config, mask, offset, pack_weights, threads,
};
use crate::sota_dsl::try_array;
use verikernel::{CmpOp, Def, Kernel, PtxPreview, Reg32, RegF32, Result, build_unverified};

/// Choose when to issue K loads and independent value accumulations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AttentionSchedule {
    Baseline,
    PrefetchKeys,
    StripeKeys,
    InterleaveValues,
    StripeKeysAndValues,
}

fn rescale_tile<'k>(
    k: &mut Kernel<'k>,
    tile: &mut [Def<'k, RegF32>; 4],
    alpha0: Def<'k, RegF32>,
    alpha1: Def<'k, RegF32>,
) -> Result<()> {
    tile[0] = k.mul_rn_f32(tile[0].reg(), tile[0], alpha0)?;
    tile[1] = k.mul_rn_f32(tile[1].reg(), tile[1], alpha0)?;
    tile[2] = k.mul_rn_f32(tile[2].reg(), tile[2], alpha1)?;
    tile[3] = k.mul_rn_f32(tile[3].reg(), tile[3], alpha1)?;
    Ok(())
}

pub fn mma_kernel(control: Control, schedule: AttentionSchedule, offsets: [u32; 2]) -> PtxPreview {
    use AttentionSchedule::*;
    build_unverified(launch_config(false), |k| {
        let storage = declarations(k, false, 2)?;
        let t = threads(k)?;
        let (l16_r, l8_r, b4_r, up_r, b3_r, cqv_r, ck_r, rk_r) = (
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
        );
        let lane16 = k.and_b32(l16_r, t.lane, 15)?;
        let lane8 = k.and_b32(l8_r, t.lane, 7)?;
        let bit4 = k.shr_u32(b4_r, t.lane, 4)?;
        let upper = k.shr_u32(up_r, t.lane, 3)?;
        let bit3 = k.and_b32(b3_r, upper, 1)?;
        let col_qv = k.shl_b32(cqv_r, bit4, 4)?;
        let col_k = k.shl_b32(ck_r, bit3, 4)?;
        let row_k = k.mad_lo_u32(rk_r, bit4, 8, lane8)?;
        let tr = Transfers::start(k, &storage, &t, 2, control)?;
        let (grp_r, zero_r) = (k.r()?, k.f32()?);
        let group = k.shr_u32(grp_r, t.group, 1)?;
        let zero = k.mov_f32(zero_r, 0.0f32.to_bits())?;
        let packed: [Def<'_, Reg32>; 32] = try_array(|_| {
            let dst = k.r()?;
            k.cvt_rn_bf16x2_f32(dst, zero, zero)
        })?;
        let prod_p = k.pred()?;
        let producer = k.setp_u32(prod_p, CmpOp::Eq, t.group, 0)?;
        let (packed, []) = k.if_else_state(
            producer,
            (packed, []),
            |k, (packed, [])| {
                tr.produce(k, &storage)?;
                Ok((packed, []))
            },
            |k, (mut packed, [])| {
                let (
                    qh_r,
                    first_r,
                    wr_r,
                    lr_r,
                    qb_r,
                    qo_r,
                    qbi_r,
                    qsw_r,
                    kb_r,
                    ko_r,
                    kbi_r,
                    ksw_r,
                    vb_r,
                    vo_r,
                    qry_r,
                    f1_r,
                    f2_r,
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
                    k.r()?,
                    k.r()?,
                    k.r()?,
                    k.r()?,
                );
                let q_high = k.add_u32(qh_r, tr.q, 2 * TILE)?;
                let first = k.shl_b32(first_r, group, 6)?;
                let warp_row = k.mad_lo_u32(wr_r, t.warp, 16, first)?;
                let lane_row = k.add_u32(lr_r, warp_row, lane16)?;
                let bytes = k.mul_lo_u32(qb_r, lane_row, 128)?;
                let q_offset = k.add_u32(qo_r, bytes, col_qv)?;
                let bits = k.and_b32(qbi_r, lane16, 7)?;
                let q_swizzle = k.shl_b32(qsw_r, bits, 4)?;
                let q_bases = try_array::<_, 2>(|i| {
                    let dst = k.r()?;
                    k.add_u32(dst, [tr.q, q_high][i], q_offset)
                })?;
                let bytes = k.mul_lo_u32(kb_r, row_k, 128)?;
                let k_offset = k.add_u32(ko_r, bytes, col_k)?;
                let bits = k.and_b32(kbi_r, lane8, 7)?;
                let k_swizzle = k.shl_b32(ksw_r, bits, 4)?;
                let bytes = k.mul_lo_u32(vb_r, lane16, 128)?;
                let v_offset = k.add_u32(vo_r, bytes, col_qv)?;
                let query = k.add_u32(qry_r, tr.row, warp_row)?;
                let first = k.add_u32(f1_r, query, t.row)?;
                let rows = [first, k.add_u32(f2_r, first, 8)?];
                let state = [Row::new(k)?, Row::new(k)?];
                let out_init: [Def<'_, RegF32>; 64] = try_array(|_| {
                    let r = k.f32()?;
                    k.mov_f32(r, 0.0f32.to_bits())
                })?;
                let q: [[[Def<'_, Reg32>; 4]; 4]; 2] = try_array(|h| {
                    try_array(|i| {
                        let addr = offset(k, q_bases[h], i as u32 * 32)?;
                        let addr_r = k.r()?;
                        let addr = k.xor_b32(addr_r, addr, q_swizzle)?;
                        let dst = try_array(|_| k.r())?;
                        k.ldmatrix_x4_b16(dst, addr, false)
                    })
                })?;

                let mut carries = [state[0].max; 68];
                carries[0] = state[0].max;
                carries[1] = state[0].sum;
                carries[2] = state[1].max;
                carries[3] = state[1].sum;
                carries[4..68].copy_from_slice(&out_init);

                let carries =
                    tr.consume(k, carries, |k, key, [kl, kh, vl, vh], empty, carries| {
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
                        let mut out: [[[Def<'_, RegF32>; 4]; 8]; 2] = std::array::from_fn(|h| {
                            std::array::from_fn(|t_idx| {
                                let idx = 4 + (h * 8 + t_idx) * 4;
                                [
                                    carries[idx],
                                    carries[idx + 1],
                                    carries[idx + 2],
                                    carries[idx + 3],
                                ]
                            })
                        });
                        let mut dots: [[Def<'_, RegF32>; 4]; 8] = try_array(|_| {
                            try_array(|_| {
                                let r = k.f32()?;
                                k.mov_f32(r, 0.0f32.to_bits())
                            })
                        })?;
                        let prefetch = matches!(schedule, PrefetchKeys | StripeKeysAndValues);
                        let columns = if matches!(schedule, StripeKeys | StripeKeysAndValues) {
                            [0, 2, 1, 3]
                        } else {
                            [0, 1, 2, 3]
                        };
                        for (half, (base, queries)) in [kl, kh].into_iter().zip(q).enumerate() {
                            let b_r = k.r()?;
                            let base = k.add_u32(b_r, base, k_offset)?;
                            for (i, query) in queries.into_iter().enumerate() {
                                for pairs in columns.chunks(if prefetch { 2 } else { 1 }) {
                                    let mut keys = [[tr.columns[0]; 4]; 2];
                                    for (&pair, dest) in pairs.iter().zip(&mut keys) {
                                        let addr = offset(k, base, (pair * 2048 + i * 32) as u32)?;
                                        let xr = k.r()?;
                                        let addr = k.xor_b32(xr, addr, k_swizzle)?;
                                        let dst = try_array(|_| k.r())?;
                                        *dest = k.ldmatrix_x4_b16(dst, addr, false)?;
                                    }
                                    for (&pair, [a, b, c, d]) in pairs.iter().zip(keys) {
                                        if control != Control::OmitFirstQk
                                            || (half, i, pair) != (0, 0, 0)
                                        {
                                            let cur = dots[pair * 2];
                                            dots[pair * 2] = k.mma_sync_bf16_m16n8k16(
                                                cur.map(Def::reg),
                                                query,
                                                [a, b],
                                                cur,
                                            )?;
                                        }
                                        let cur = dots[pair * 2 + 1];
                                        dots[pair * 2 + 1] = k.mma_sync_bf16_m16n8k16(
                                            cur.map(Def::reg),
                                            query,
                                            [c, d],
                                            cur,
                                        )?;
                                    }
                                }
                            }
                        }
                        let scores: [Def<'_, RegF32>; 32] = try_array(|idx| {
                            let dst = k.f32()?;
                            k.mul_rn_f32(dst, dots[idx / 4][idx % 4], 0.127_517_43f32.to_bits())
                        })?;
                        let b_p = k.pred()?;
                        let boundary = if control == Control::OmitDiagonalMask {
                            k.setp_u32(b_p, CmpOp::Gt, key, tr.row)?
                        } else {
                            k.setp_u32(b_p, CmpOp::Ge, key, tr.row)?
                        };
                        let ([], scores) =
                            k.if_then_state(boundary, ([], scores), |k, ([], scores)| {
                                Ok(([], mask(k, scores, rows, key, t.col)?))
                            })?;
                        let updates = try_array(|r| state[r].update(k, &scores, r, true, offsets))?;
                        let interleave = matches!(schedule, InterleaveValues | StripeKeysAndValues);
                        let order = if interleave {
                            [(0, 0), (1, 0), (0, 1), (1, 1)]
                        } else {
                            for half_tiles in &mut out {
                                for tile in half_tiles {
                                    rescale_tile(k, tile, updates[0].alpha, updates[1].alpha)?;
                                }
                            }
                            [(0, 0), (0, 1), (1, 0), (1, 1)]
                        };
                        let weights = pack_weights(k, &updates)?;
                        let bases: [Def<'_, Reg32>; 2] = try_array(|i| {
                            let r = k.r()?;
                            k.add_u32(r, [vl, vh][i], v_offset)
                        })?;
                        let columns = if schedule == StripeKeysAndValues
                            && control != Control::SequentialPv
                        {
                            columns
                        } else {
                            [0, 1, 2, 3]
                        };
                        for (i, quad) in weights.into_iter().enumerate() {
                            for pair in columns {
                                let addresses: [Def<'_, Reg32>; 2] = try_array(|h| {
                                    offset(k, bases[h], (i * 2048 + pair * 32) as u32)
                                })?;
                                let values: [[Def<'_, Reg32>; 4]; 2] = try_array(|h| {
                                    let xr = k.r()?;
                                    let addr = k.xor_b32(xr, addresses[h], q_swizzle)?;
                                    let dst = try_array(|_| k.r())?;
                                    k.ldmatrix_x4_b16(dst, addr, true)
                                })?;
                                for (half, col) in order {
                                    let tile = &mut out[half][pair * 2 + col];
                                    if interleave && i == 0 {
                                        rescale_tile(k, tile, updates[0].alpha, updates[1].alpha)?;
                                    }
                                    let v = values[half];
                                    let mut fragment = [v[2 * col], v[2 * col + 1]];
                                    if control == Control::SwapPvFragment
                                        && (i, pair, half, col) == (0, 0, 0, 0)
                                    {
                                        fragment.swap(0, 1);
                                    }
                                    *tile = k.mma_sync_bf16_m16n8k16(
                                        tile.map(Def::reg),
                                        quad,
                                        fragment,
                                        *tile,
                                    )?;
                                }
                            }
                        }
                        k.mbarrier_arrive(empty)?;
                        let max0 = k.mov_f32(state[0].max.reg(), updates[0].max)?;
                        let max1 = k.mov_f32(state[1].max.reg(), updates[1].max)?;
                        let mut next = [max0; 68];
                        next[0] = max0;
                        next[1] = updates[0].sum;
                        next[2] = max1;
                        next[3] = updates[1].sum;
                        for (h, half_tiles) in out.iter().enumerate() {
                            for (t_idx, tile) in half_tiles.iter().enumerate() {
                                let idx = 4 + (h * 8 + t_idx) * 4;
                                next[idx..idx + 4].copy_from_slice(tile);
                            }
                        }
                        Ok(next)
                    })?;
                let (inv0_r, inv1_r) = (k.f32()?, k.f32()?);
                let inv = [
                    k.rcp_approx_ftz_f32(inv0_r, carries[1])?,
                    k.rcp_approx_ftz_f32(inv1_r, carries[3])?,
                ];
                for half in 0..2 {
                    for tile_idx in 0..8 {
                        let base_idx = 4 + (half * 8 + tile_idx) * 4;
                        let [a, b, c, d]: [Def<'_, RegF32>; 4] = try_array(|j| {
                            let dst = k.f32()?;
                            k.mul_rn_f32(dst, carries[base_idx + j], inv[j / 2])
                        })?;
                        let p_idx = half * 16 + tile_idx * 2;
                        packed[p_idx] = k.cvt_rn_bf16x2_f32(packed[p_idx].reg(), b, a)?;
                        packed[p_idx + 1] = k.cvt_rn_bf16x2_f32(packed[p_idx + 1].reg(), d, c)?;
                    }
                }
                Ok((packed, []))
            },
        )?;
        // The full CTA must release Q before the consumers reuse it for the output.
        k.bar_sync()?;
        let cons_p = k.pred()?;
        let consumer = k.setp_u32(cons_p, CmpOp::Ne, t.group, 0)?;
        k.if_then(consumer, |k| {
            let (low_r, mat_r, rr_r, cc_r, row1_r, col_r, f1_r, f2_r, row_r, row2_r) = (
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
            let low = k.and_b32(low_r, t.lane, 7)?;
            let matrix = k.shr_u32(mat_r, t.lane, 3)?;
            let r = k.and_b32(rr_r, matrix, 1)?;
            let c = k.shr_u32(cc_r, matrix, 1)?;
            let row = k.mad_lo_u32(row1_r, r, 8, low)?;
            let col = k.mul_lo_u32(col_r, c, 16)?;
            let first = k.shl_b32(f1_r, group, 7)?;
            let first = k.mad_lo_u32(f2_r, t.warp, 16, first)?;
            let row = k.add_u32(row_r, first, row)?;
            let row_hi = k.add_u32(row2_r, row, 64)?;
            for (row, regs) in [row, row_hi].into_iter().zip(packed.as_chunks::<16>().0) {
                let (b1_r, b2_r, base_r, bits_r, swz_r) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
                let bytes = k.mul_lo_u32(b1_r, row, 128)?;
                let bytes = k.add_u32(b2_r, bytes, col)?;
                let base = k.add_u32(base_r, tr.q, bytes)?;
                let bits = k.and_b32(bits_r, row, 7)?;
                let swizzle = k.shl_b32(swz_r, bits, 4)?;
                for (i, &quad) in regs.as_chunks::<4>().0.iter().enumerate() {
                    let addr = offset(k, base, i as u32 * 32)?;
                    let xr = k.r()?;
                    let addr = k.xor_b32(xr, addr, swizzle)?;
                    k.stmatrix_x4_b16(addr, quad, false)?;
                }
            }
            Ok(())
        })?;
        tr.store(k, &storage)
    })
    .expect("build Blackwell GQA kernel")
}
