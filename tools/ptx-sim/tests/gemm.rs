#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Generated warp-specialized BF16 GEMM: issue order, assembly and CPU experiments.

mod sota_dsl;

use sota_dsl::{
    accumulator_id, assemble_without_spills, bf16_bytes, bf16_map, emitted_instructions, mma_base,
    offset, output_values, try_array,
};
use std::collections::BTreeMap;
use verikernel::{
    CmpOp, Def, Kernel, Launch, MbarrierRing, Reg32, RegF32, Result, SharedB8, SpecialReg,
    SwizzleKind, TargetArch, WgmmaAcc, build_unverified,
};
use verikernel_sim::ptx::{Operand, PtxInst, parse_ptx};
use verikernel_sim::sim::{SimConfig, simulate_grid_with_tensor_maps};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Baseline,
    ColumnMajor,
    LatePrefetch,
    PipelinedPacking,
    ReversePacking,
    Serpentine,
    Wgmma,
    ScheduledGemm,
    TwoSlotWgmma,
}

const FORWARD: [u32; 4] = [0, 1, 2, 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Control {
    Original,
    RepeatFirstTile,
    SkipSecondTile,
    SwapAccumulators,
    SwapBFragments,
}

struct Gemm {
    ptx: String,
    rows_per_box: usize,
    smem_bytes: usize,
}

struct Cta<'k> {
    control: Control,
    lane: Def<'k, Reg32>,
    wg: Def<'k, Reg32>,
    warp_in_group: Def<'k, Reg32>,
    a: Def<'k, Reg32>,
    b: Def<'k, Reg32>,
    ring: MbarrierRing<'k>,
    k_dim: Def<'k, Reg32>,
}

impl<'k> Cta<'k> {
    fn k_step(&self) -> u32 {
        if self.control == Control::SkipSecondTile {
            128
        } else {
            64
        }
    }

    fn for_each_k_producer(
        &self,
        k: &mut Kernel<'k>,
        issue: impl FnOnce(
            &mut Kernel<'k>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
        ) -> Result<()>,
    ) -> Result<()> {
        let k_r = k.r()?;
        let k0 = k.mov_u32(k_r, 0)?;
        let _ = self.ring.producer_loop(
            k,
            k0,
            self.k_dim,
            self.k_step(),
            [],
            |k, iv, slot, full, []| {
                issue(k, iv, slot, full)?;
                Ok([])
            },
        )?;
        Ok(())
    }

    fn for_each_k_consumer<const F: usize>(
        &self,
        k: &mut Kernel<'k>,
        acc: [Def<'k, RegF32>; F],
        issue: impl FnOnce(
            &mut Kernel<'k>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            [Def<'k, RegF32>; F],
        ) -> Result<[Def<'k, RegF32>; F]>,
    ) -> Result<[Def<'k, RegF32>; F]> {
        let k_r = k.r()?;
        let k0 = k.mov_u32(k_r, 0)?;
        let (_, acc) = self.ring.consumer_loop(
            k,
            k0,
            self.k_dim,
            self.k_step(),
            acc,
            |k, iv, slot, empty, acc| {
                let acc = issue(k, iv, slot, acc)?;
                k.mbarrier_arrive(empty)?;
                Ok(acc)
            },
        )?;
        Ok(acc)
    }
}

// Each strip stores two adjacent m16n8 accumulator tuples. Packing order can
// change independently of the order of the four source registers at stmatrix.
fn store_strips<'k>(
    control: Control,
    k: &mut Kernel<'k>,
    schedule: Schedule,
    base: Def<'k, Reg32>,
    swizzle: Def<'k, Reg32>,
    values: &[Def<'k, RegF32>; 32],
) -> Result<()> {
    let mut pending = None;
    for strip in 0..4 {
        let reverse = schedule == Schedule::ReversePacking
            || (schedule == Schedule::Serpentine && strip % 2 == 1);
        let mut packed = [base; 4];
        for issue in 0..4 {
            let pair = if reverse { 3 - issue } else { issue };
            let lo = strip * 8 + 2 * pair;
            let swap = control == Control::SwapAccumulators && strip == 0 && pair == 0;
            let [hi, lo] = if swap { [lo, lo + 1] } else { [lo + 1, lo] };
            let dst = k.r()?;
            packed[pair] = k.cvt_rn_bf16x2_f32(dst, values[hi], values[lo])?;
        }
        if let Some((addr, regs)) = pending.take() {
            k.stmatrix_x4_b16(addr, regs, false)?;
        }
        let unswizzled = offset(k, base, strip as u32 * 32)?;
        let addr_r = k.r()?;
        let addr = k.xor_b32(addr_r, unswizzled, swizzle)?;
        if schedule == Schedule::PipelinedPacking && strip < 3 {
            pending = Some((addr, packed));
        } else {
            k.stmatrix_x4_b16(addr, packed, false)?;
        }
    }
    Ok(())
}

fn mma_subtile<'k>(
    k: &mut Kernel<'k>,
    schedule: Schedule,
    sub: u32,
    control: Control,
    a: (Def<'k, Reg32>, Def<'k, Reg32>),
    b: (Def<'k, Reg32>, Def<'k, Reg32>),
    acc: &mut [Def<'k, RegF32>; 128],
) -> Result<()> {
    let load = |k: &mut Kernel<'k>, (base, swizzle), row: usize| -> Result<[Def<'k, Reg32>; 4]> {
        let ptr = offset(k, base, row as u32 * 2048 + sub * 32)?;
        let addr_r = k.r()?;
        let addr = k.xor_b32(addr_r, ptr, swizzle)?;
        let dst = try_array(|_| k.r())?;
        k.ldmatrix_x4_b16(dst, addr, false)
    };
    let lhs: [_; 4] = try_array(|row| load(k, a, row))?;
    let mut rhs = load(k, b, 0)?;
    let column_first = matches!(schedule, Schedule::ColumnMajor | Schedule::Serpentine);
    let prefetch = if matches!(schedule, Schedule::LatePrefetch | Schedule::Serpentine) {
        4
    } else {
        0
    };
    for pair in 0..4 {
        let mut next = None;
        for issue in 0..8 {
            if issue == prefetch && pair < 3 {
                next = Some(load(k, b, pair + 1)?);
            }
            let (row, col) = if column_first {
                (issue % 4, issue / 4)
            } else {
                (issue / 2, issue % 2)
            };
            let mut frag = [rhs[2 * col], rhs[2 * col + 1]];
            if control == Control::SwapBFragments && (sub, pair, issue) == (0, 0, 0) {
                frag.swap(0, 1);
            }
            let base_idx = (row * 8 + pair * 2 + col) * 4;
            let cur = [
                acc[base_idx],
                acc[base_idx + 1],
                acc[base_idx + 2],
                acc[base_idx + 3],
            ];
            let updated = k.mma_sync_bf16_m16n8k16(cur.map(Def::reg), lhs[row], frag, cur)?;
            acc[base_idx..base_idx + 4].copy_from_slice(&updated);
        }
        if let Some(next) = next {
            rhs = next;
        }
    }
    Ok(())
}

fn blackwell<'k>(
    k: &mut Kernel<'k>,
    cta: &Cta<'k>,
    schedule: Schedule,
    subtiles: [u32; 4],
    producer: impl FnOnce(&mut Kernel<'k>) -> Result<()>,
) -> Result<()> {
    let (group_r, half_r, warp_n_r, warp_m_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
    let group = k.shr_u32(group_r, cta.wg, 1)?;
    let half = k.shr_u32(half_r, cta.warp_in_group, 1)?;
    let warp_n = k.and_b32(warp_n_r, cta.warp_in_group, 1)?;
    let warp_m = k.mad_lo_u32(warp_m_r, group, 2, half)?;
    let acc: [Def<'k, RegF32>; 128] = try_array(|_| {
        let r = k.f32()?;
        k.mov_f32(r, 0.0f32.to_bits())
    })?;
    let prod_p = k.pred()?;
    let producing = k.setp_u32(prod_p, CmpOp::Eq, cta.wg, 0)?;
    let ([], acc) = k.if_else_state(
        producing,
        ([], acc),
        |k, ([], acc)| {
            producer(k)?;
            Ok(([], acc))
        },
        |k, ([], acc)| {
            let (l16_r, l8_r, b4_r, q_r, b3_r, ac_r, bc_r, bl_r) = (
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
                k.r()?,
            );
            let low16 = k.and_b32(l16_r, cta.lane, 15)?;
            let low8 = k.and_b32(l8_r, cta.lane, 7)?;
            let bit4 = k.shr_u32(b4_r, cta.lane, 4)?;
            let quad = k.shr_u32(q_r, cta.lane, 3)?;
            let bit3 = k.and_b32(b3_r, quad, 1)?;
            let a_col = k.shl_b32(ac_r, bit4, 4)?;
            let b_col = k.shl_b32(bc_r, bit3, 4)?;
            let b_lane = k.mad_lo_u32(bl_r, bit4, 8, low8)?;
            let lane_address = |k: &mut Kernel<'k>,
                                warp: Def<'k, Reg32>,
                                row: Def<'k, Reg32>,
                                col: Def<'k, Reg32>,
                                lane: Def<'k, Reg32>|
             -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)> {
                let (r1, r2, r3, r4, r5) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
                let row = k.mad_lo_u32(r1, warp, 64, row)?;
                let bytes = k.mul_lo_u32(r2, row, 128)?;
                let addr = k.add_u32(r3, bytes, col)?;
                let bits = k.and_b32(r4, lane, 7)?;
                let swz = k.shl_b32(r5, bits, 4)?;
                Ok((addr, swz))
            };
            let (a_lane_off, a_swizzle) = lane_address(k, warp_m, low16, a_col, low16)?;
            let (b_lane_off, b_swizzle) = lane_address(k, warp_n, b_lane, b_col, low8)?;
            let acc = cta.for_each_k_consumer(k, acc, |k, _, slot, mut acc| {
                let (ao_r, bo_r, a1_r, b1_r, a2_r, b2_r) =
                    (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
                let a_off = k.shl_b32(ao_r, slot, 15)?;
                let b_off = k.shl_b32(bo_r, slot, 14)?;
                let a = k.add_u32(a1_r, cta.a, a_off)?;
                let b = k.add_u32(b1_r, cta.b, b_off)?;
                let a = (k.add_u32(a2_r, a, a_lane_off)?, a_swizzle);
                let b = (k.add_u32(b2_r, b, b_lane_off)?, b_swizzle);
                for sub in subtiles {
                    mma_subtile(k, schedule, sub, cta.control, a, b, &mut acc)?;
                }
                Ok(acc)
            })?;
            Ok(([], acc))
        },
    )?;

    // Reuse the A slab only after every consumer has finished the reduction.
    k.bar_sync()?;
    let cons_p = k.pred()?;
    let consuming = k.setp_u32(cons_p, CmpOp::Ne, cta.wg, 0)?;
    k.if_then(consuming, |k| {
        let (t_r, low_r, q_r, r1_r, c_r, r2_r, cb_r, f_r) = (
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
            k.r()?,
        );
        let tile = k.mad_lo_u32(t_r, group, 4, cta.warp_in_group)?;
        let low = k.and_b32(low_r, cta.lane, 7)?;
        let quad = k.shr_u32(q_r, cta.lane, 3)?;
        let row = k.and_b32(r1_r, quad, 1)?;
        let col = k.shr_u32(c_r, quad, 1)?;
        let row = k.mad_lo_u32(r2_r, row, 8, low)?;
        let col_bytes = k.mul_lo_u32(cb_r, col, 16)?;
        let first = k.mad_lo_u32(f_r, tile, 64, row)?;
        for (i, values) in acc.as_chunks::<32>().0.iter().enumerate() {
            let row = offset(k, first, i as u32 * 16)?;
            let (rb_r, off_r, base_r, bits_r, swz_r) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
            let row_bytes = k.mul_lo_u32(rb_r, row, 128)?;
            let off = k.add_u32(off_r, row_bytes, col_bytes)?;
            let base = k.add_u32(base_r, cta.a, off)?;
            let bits = k.and_b32(bits_r, row, 7)?;
            let swizzle = k.shl_b32(swz_r, bits, 4)?;
            store_strips(cta.control, k, schedule, base, swizzle, values)?;
        }
        Ok(())
    })
}

fn hopper_consumer<'k>(
    k: &mut Kernel<'k>,
    cta: &Cta<'k>,
    schedule: Schedule,
    subtiles: [u32; 4],
    a_offset: u32,
    output: SharedB8<'k>,
) -> Result<()> {
    k.setmaxnreg_inc(88)?;
    let values: [Def<'k, RegF32>; 32] = try_array(|_| {
        let r = k.f32()?;
        k.mov_f32(r, 0.0f32.to_bits())
    })?;
    let values = cta.for_each_k_consumer(k, values, |k, _, slot, mut values| {
        let (ao_r, bo_r) = (k.r()?, k.r()?);
        let a_off = k.shl_b32(ao_r, slot, 14)?;
        let b_off = k.shl_b32(bo_r, slot, 13)?;
        let early_b = if schedule == Schedule::ScheduledGemm {
            let b_r = k.r()?;
            Some(k.add_u32(b_r, cta.b, b_off)?)
        } else {
            None
        };
        let top_r = k.r()?;
        let top = k.add_u32(top_r, cta.a, a_off)?;
        let a = offset(k, top, a_offset)?;
        let b = match early_b {
            Some(b) => b,
            None => {
                let b_r = k.r()?;
                k.add_u32(b_r, cta.b, b_off)?
            }
        };
        let (da_r, db_r) = (k.rd()?, k.rd()?);
        let da = k.gmma_smem_desc(da_r, a, SwizzleKind::Xor128B)?;
        let db = k.gmma_smem_desc(db_r, b, SwizzleKind::Xor128B)?;
        k.wgmma_fence()?;
        for sub in subtiles {
            // Hopper uses shared descriptors: exchange the first two B slices.
            let b_sub = if cta.control == Control::SwapBFragments && sub < 2 {
                1 - sub
            } else {
                sub
            };
            let a_desc = if sub == 0 {
                da
            } else {
                let d_r = k.rd()?;
                k.gmma_desc_add_byte_offset(d_r, da, sub * 32)?
            };
            let b_desc = if b_sub == 0 {
                db
            } else {
                let d_r = k.rd()?;
                k.gmma_desc_add_byte_offset(d_r, db, b_sub * 32)?
            };
            values =
                k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(values), a_desc, b_desc, false, false)?;
        }
        k.wgmma_commit_group()?;
        k.wgmma_wait_group(0)?;
        Ok(values)
    })?;
    let (base_r, low_r, q_r, r1_r, c_r, r2_r, r3_r, rb_r, cb_r, off_r, st_r, bits_r, swz_r) = (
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
    let base = k.smem_base(base_r, output)?;
    let low = k.and_b32(low_r, cta.lane, 7)?;
    let quad = k.shr_u32(q_r, cta.lane, 3)?;
    let row = k.and_b32(r1_r, quad, 1)?;
    let col = k.shr_u32(c_r, quad, 1)?;
    let row = k.mad_lo_u32(r2_r, row, 8, low)?;
    let row = k.mad_lo_u32(r3_r, cta.warp_in_group, 16, row)?;
    let row_bytes = k.mul_lo_u32(rb_r, row, 128)?;
    let col_bytes = k.mul_lo_u32(cb_r, col, 16)?;
    let off = k.add_u32(off_r, row_bytes, col_bytes)?;
    let base = k.add_u32(st_r, base, off)?;
    let bits = k.and_b32(bits_r, row, 7)?;
    let swizzle = k.shl_b32(swz_r, bits, 4)?;
    store_strips(cta.control, k, schedule, base, swizzle, &values)
}

fn gemm(schedule: Schedule, subtiles: [u32; 4], control: Control) -> Gemm {
    let hopper = matches!(
        schedule,
        Schedule::Wgmma | Schedule::ScheduledGemm | Schedule::TwoSlotWgmma
    );
    let target = if hopper {
        TargetArch::Sm90a
    } else {
        TargetArch::Sm120a
    };
    let log_rows = if hopper { 6 } else { 7 };

    fn emit_gemm<'k>(
        k: &mut Kernel<'k>,
        schedule: Schedule,
        subtiles: [u32; 4],
        control: Control,
    ) -> Result<()> {
        let hopper = matches!(
            schedule,
            Schedule::Wgmma | Schedule::ScheduledGemm | Schedule::TwoSlotWgmma
        );
        let slots = if hopper && schedule != Schedule::TwoSlotWgmma {
            3
        } else {
            2
        };
        let log_rows = if hopper { 6 } else { 7 };
        let box_bytes = 128 << log_rows;
        let align = if hopper { 128 } else { 1024 };
        let arena_bytes = 3 * slots * box_bytes;
        let rows = 1u32 << log_rows;
        let mut arena = k.shared_arena(arena_bytes, align)?;
        let a_slice = arena.alloc(2 * slots * box_bytes, align)?;
        let b_slice = arena.alloc(slots * box_bytes, align)?;
        let map_a =
            k.param_tensor_map("tmap_a", [64, rows], [1, 1], SwizzleKind::Xor128B, false)?;
        let map_b =
            k.param_tensor_map("tmap_b", [64, rows], [1, 1], SwizzleKind::Xor128B, false)?;
        let map_c = k.param_tensor_map("tmap_c", [64, 64], [1, 1], SwizzleKind::Xor128B, false)?;
        let (ma_r, mb_r, mc_r, kdim_r) = (k.rd()?, k.rd()?, k.rd()?, k.r()?);
        let desc_a = k.ld_param_tensor_map(ma_r, map_a)?;
        let desc_b = k.ld_param_tensor_map(mb_r, map_b)?;
        let desc_c = k.ld_param_tensor_map(mc_r, map_c)?;
        let k_dim = k.param_u32(kdim_r, "k_dim")?;
        let outputs = if hopper {
            Some([
                k.shared_b8_aligned(8192, 128)?,
                k.shared_b8_aligned(8192, 128)?,
            ])
        } else {
            None
        };
        let ring = MbarrierRing::declare(k, slots)?;
        let (tid_r, lane_r, warp_r, wg_r, wig_r, x_r, y_r, n_r, m_r, bm_r, a_r, b_r) = (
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
        let tid = k.read_special(tid_r, SpecialReg::TidX)?;
        let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
        let warp = k.shr_u32(warp_r, tid, 5)?;
        let wg = k.shr_u32(wg_r, tid, 7)?;
        let warp_in_group = k.and_b32(wig_r, warp, 3)?;
        let x = k.read_special(x_r, SpecialReg::CtaIdX)?;
        let y = k.read_special(y_r, SpecialReg::CtaIdY)?;
        let n = k.shl_b32(n_r, x, log_rows)?;
        let m = k.shl_b32(m_r, y, log_rows + 1)?;
        let bottom_m = k.add_u32(bm_r, m, 1 << log_rows)?;
        let cta = Cta {
            control,
            lane,
            wg,
            warp_in_group,
            a: a_slice.addr(k, a_r)?,
            b: b_slice.addr(k, b_r)?,
            ring,
            k_dim,
        };
        let leader_p = k.pred()?;
        let leader = k.setp_u32(leader_p, CmpOp::Eq, tid, 0)?;
        k.if_then(leader, |k| ring.init(k, 1, 256))?;
        k.bar_sync()?;
        let producer = |k: &mut Kernel<'k>| -> Result<()> {
            if hopper {
                k.setmaxnreg_dec(40)?;
            }
            cta.for_each_k_producer(k, |k, k_iv, slot, full| {
                k.if_then(leader, |k| {
                    let (ao_r, bo_r, top_r, bot_r, b_r) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
                    let a_off = k.shl_b32(ao_r, slot, log_rows + 8)?;
                    let b_off = k.shl_b32(bo_r, slot, log_rows + 7)?;
                    let top = k.add_u32(top_r, cta.a, a_off)?;
                    let bottom = k.add_u32(bot_r, top, box_bytes)?;
                    let b = k.add_u32(b_r, cta.b, b_off)?;
                    k.mbarrier_arrive_expect_tx(full, 3 * box_bytes)?;
                    // WG0 produces: its zero group index pins all three TMA loads
                    // to K=0 without changing the loop step or barrier ring.
                    let k_coord = if control == Control::RepeatFirstTile {
                        wg
                    } else {
                        k_iv
                    };
                    k.tma_load_g2s(top, desc_a, [k_coord, m], full)?;
                    k.tma_load_g2s(bottom, desc_a, [k_coord, bottom_m], full)?;
                    k.tma_load_g2s(b, desc_b, [k_coord, n], full)
                })
            })
        };
        if let Some([top, bottom]) = outputs {
            let prod_p = k.pred()?;
            let producing = k.setp_u32(prod_p, CmpOp::Eq, wg, 0)?;
            k.if_else(producing, producer, |k| {
                let up_p = k.pred()?;
                let upper = k.setp_u32(up_p, CmpOp::Eq, wg, 1)?;
                k.if_else(
                    upper,
                    |k| hopper_consumer(k, &cta, schedule, subtiles, 0, top),
                    |k| hopper_consumer(k, &cta, schedule, subtiles, box_bytes, bottom),
                )
            })?;
        } else {
            blackwell(k, &cta, schedule, subtiles, producer)?;
        }
        k.bar_sync()?;
        k.fence_proxy_async_shared_cta()?;
        k.if_then(leader, |k| {
            if let Some([top, bottom]) = outputs {
                let (t_r, b_r) = (k.r()?, k.r()?);
                let top = k.smem_base(t_r, top)?;
                let bottom = k.smem_base(b_r, bottom)?;
                k.tma_store_s2g(desc_c, [n, m], top)?;
                k.tma_store_s2g(desc_c, [n, bottom_m], bottom)?;
            } else {
                let rn_r = k.r()?;
                let right_n = k.add_u32(rn_r, n, 64)?;
                for band in 0..4 {
                    let row = offset(k, m, band * 64)?;
                    let left = offset(k, cta.a, band * 16384)?;
                    let right_r = k.r()?;
                    let right = k.add_u32(right_r, cta.a, band * 16384 + 8192)?;
                    k.tma_store_s2g(desc_c, [n, row], left)?;
                    k.tma_store_s2g(desc_c, [right_n, row], right)?;
                }
            }
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        })
    }

    let preview = build_unverified(
        Launch {
            entry: "gemm",
            target,
            grid: [1, 1, 1],
            block: [384, 1, 1],
        },
        |k| emit_gemm(k, schedule, subtiles, control),
    )
    .expect("build GEMM kernel");

    Gemm {
        ptx: preview.ptx_text().to_owned(),
        rows_per_box: 1 << log_rows,
        smem_bytes: (preview.static_smem_bytes().next_multiple_of(1024)
            + preview.dynamic_smem_bytes()) as usize,
    }
}

fn matches_mma_schedule(insts: &[PtxInst], schedule: Schedule) -> bool {
    use Schedule::*;
    let mma: Vec<_> = insts.iter().filter(|i| i.opcode == "mma").collect();
    let (pack_positions, packs): (Vec<_>, Vec<_>) = insts
        .iter()
        .enumerate()
        .filter(|(_, i)| i.has_modifier("bf16x2"))
        .unzip();
    let stores: Vec<_> = insts
        .iter()
        .enumerate()
        .filter(|(_, i)| i.opcode == "stmatrix")
        .collect();
    assert_eq!((mma.len(), packs.len(), stores.len()), (128, 64, 16));
    // Four A fragments and one B are resident before the first multiply.
    // Early prefetch also brings in the second B fragment.
    let loads = insts
        .iter()
        .take_while(|i| i.opcode != "mma")
        .filter(|i| i.opcode == "ldmatrix")
        .count();
    let late = matches!(schedule, LatePrefetch | Serpentine);
    if loads != if late { 5 } else { 6 } {
        return false;
    }
    // One set of 32 tiles is updated four times. Each pair of columns
    // traverses four rows, with a stride of eight accumulator tuples per row.
    let order = if matches!(schedule, ColumnMajor | Serpentine) {
        [0, 8, 16, 24, 1, 9, 17, 25]
    } else {
        [0, 1, 8, 9, 16, 17, 24, 25]
    };
    let base = mma_base(mma[0]);
    for (i, group) in mma.as_chunks::<8>().0.iter().enumerate() {
        let pair = (i % 4) as u32 * 2;
        if group.map(mma_base) != order.map(|tile| base + 4 * (pair + tile)) {
            return false;
        }
    }
    for (strip, (store_position, store)) in stores.into_iter().enumerate() {
        let Operand::Tuple(src) = &store.operands[1] else {
            panic!("expected stmatrix tuple")
        };
        assert_eq!(src.len(), 4);
        let ahead = schedule == PipelinedPacking && strip % 4 != 3;
        let packed = pack_positions.partition_point(|&position| position < store_position);
        if packed != 4 * (strip + 1 + usize::from(ahead)) {
            return false;
        }
        let reverse = schedule == ReversePacking || (schedule == Serpentine && strip % 2 == 1);
        let pairs = if reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
        for (issue, pair) in pairs.into_iter().enumerate() {
            let args = &packs[strip * 4 + issue].operands;
            let lo = base + (strip * 8 + pair * 2) as u32;
            if args[0] != src[pair]
                || accumulator_id(&args[1]) != lo + 1
                || accumulator_id(&args[2]) != lo
            {
                return false;
            }
        }
    }
    true
}

#[test]
fn sm120a_mma_schedules() {
    use Schedule::*;
    let schedules = [
        Baseline,
        ColumnMajor,
        LatePrefetch,
        PipelinedPacking,
        ReversePacking,
        Serpentine,
    ];
    for schedule in schedules {
        let ptx = gemm(schedule, FORWARD, Control::Original).ptx;
        let insts = emitted_instructions(&ptx);
        // Every other schedule is a negative control, including ColumnMajor
        // versus ReversePacking which have identical load and pack counts.
        let matches: Vec<_> = schedules
            .into_iter()
            .filter(|&candidate| matches_mma_schedule(&insts, candidate))
            .collect();
        assert_eq!(matches, [schedule]);
    }
}

#[test]
fn sm90a_wgmma_schedules() {
    let baseline = gemm(Schedule::Wgmma, FORWARD, Control::Original).ptx;
    let scheduled = gemm(Schedule::ScheduledGemm, FORWARD, Control::Original).ptx;
    assert_ne!(baseline, scheduled);
    for (ptx, early_b) in [(&baseline, false), (&scheduled, true)] {
        let insts = emitted_instructions(ptx);
        let consumers: Vec<_> = insts
            .split(|i| i.has_modifier("try_wait"))
            .skip(2)
            .collect();
        assert_eq!(consumers.len(), 2);
        // Each consumer computes A and B slot offsets in that order. Only
        // the scheduled version forms the B address before the A address.
        for body in consumers {
            let offsets: Vec<_> = body.iter().filter(|i| i.opcode == "shl").take(2).collect();
            let first = body.iter().find(|i| i.opcode == "add").unwrap();
            assert_eq!(first.operands[2], offsets[usize::from(early_b)].operands[0]);
        }
    }
}

#[test]
fn flagship_assembles() {
    for (schedule, arch) in [(Schedule::Baseline, "sm_120a"), (Schedule::Wgmma, "sm_90a")] {
        let kernel = gemm(schedule, FORWARD, Control::Original);
        assemble_without_spills(arch, &kernel.ptx);
    }
}

const M: usize = 256;
const N: usize = 128;
const K: usize = 128;

fn simulate(kernel: &Gemm, a: &[f32], b: &[f32]) -> Vec<f64> {
    let module = parse_ptx(&kernel.ptx).expect("parse GEMM");
    let rows = kernel.rows_per_box;
    let cfg = SimConfig {
        grid: [(N / rows) as u32, (M / (2 * rows)) as u32, 1],
        block: [384, 1, 1],
        smem_bytes: kernel.smem_bytes,
        buffers: BTreeMap::from([
            ("a".into(), bf16_bytes(a)),
            ("b".into(), bf16_bytes(b)),
            ("c".into(), vec![0xff; 2 * M * N]),
        ]),
        scalars: BTreeMap::from([("k_dim".into(), K as u64)]),
        max_steps_per_cta: 20_000,
        ..Default::default()
    };
    let maps = BTreeMap::from([
        ("tmap_a".into(), bf16_map("a", [K, M], [64, rows])),
        ("tmap_b".into(), bf16_map("b", [K, N], [64, rows])),
        ("tmap_c".into(), bf16_map("c", [N, M], [64, 64])),
    ]);
    let result =
        simulate_grid_with_tensor_maps(&module, "gemm", &cfg, &maps).expect("simulate GEMM");
    output_values(&result.buffers["c"], M * N)
}

fn dense_input(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as f32 / 256.0 - 0.5
        })
        .collect()
}

#[test]
fn dense_gemm_matches_every_dot_product_including_reversed_k_subtiles() {
    let a = dense_input(M * K, 37);
    let b = dense_input(N * K, 83);
    let mut reference = Vec::with_capacity(M * N);
    for lhs in a.as_chunks::<K>().0 {
        for rhs in b.as_chunks::<K>().0 {
            let mut dot = 0.0;
            let mut magnitude = 0.0;
            for (&x, &y) in lhs.iter().zip(rhs) {
                let term = f64::from(x) * f64::from(y);
                dot += term;
                magnitude += term.abs();
            }
            reference.push((dot, 0.01 + 0.015 * magnitude));
        }
    }
    for (schedule, order) in [
        (Schedule::Baseline, FORWARD),
        (Schedule::Wgmma, FORWARD),
        (Schedule::Baseline, [3, 2, 1, 0]),
        (Schedule::TwoSlotWgmma, [3, 2, 1, 0]),
    ] {
        let kernel = gemm(schedule, order, Control::Original);
        let actual = simulate(&kernel, &a, &b);
        for (i, (&value, &(dot, budget))) in actual.iter().zip(&reference).enumerate() {
            assert!(
                (value - dot).abs() <= budget,
                "{schedule:?} c[{i}] = {value}, expected {dot} ± {budget}"
            );
        }
    }
}

#[test]
fn two_k_tiles_distinguish_repetition_omission_and_swaps() {
    // Each K=64 tile contains a single nonzero outer product in the top-left 2x2.
    let mut a = vec![0.0; M * K];
    let mut b = vec![0.0; N * K];
    (a[0], a[K], b[0], b[K]) = (0.5, 0.25, 0.5, -0.5);
    (a[64], a[K + 64], b[64], b[K + 64]) = (0.5, -0.25, 0.25, 0.5);
    let reference = [0.375, 0.0, 0.0625, -0.25];
    for schedule in [Schedule::Baseline, Schedule::Wgmma] {
        for (control, expected) in [
            (Control::Original, reference),
            (Control::RepeatFirstTile, [0.5, -0.5, 0.25, -0.25]),
            (Control::SkipSecondTile, [0.25, -0.25, 0.125, -0.125]),
            (Control::SwapAccumulators, [0.0, 0.375, -0.25, 0.0625]),
            // The nonzero A columns now meet zero B columns in each tile.
            (Control::SwapBFragments, [0.0; 4]),
        ] {
            let kernel = gemm(schedule, FORWARD, control);
            let c = simulate(&kernel, &a, &b);
            let corner = [c[0], c[1], c[N], c[N + 1]];
            assert_eq!(corner, expected, "{schedule:?} {control:?}");
            if control != Control::Original {
                assert!((corner[0] - reference[0]).abs() > 0.01 + 0.015 * 0.375);
            }
        }
    }
}
