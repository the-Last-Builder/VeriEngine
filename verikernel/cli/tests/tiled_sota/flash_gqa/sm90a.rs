//! Hopper `sm_90a` Two-Stage WGMMA Causal GQA (`Br = 64 | 128`, `Bc = 64`,
//! `D = 64 | 128`, `stages = 2 | 3` `MbarrierRing` with KV prologue prefetch).

use verikernel::{
    CmpOp, Constant, Def, DimExpr, Kernel, LaunchConfig, MbarrierRing, Reg32, RegF32, Result,
    Source, SpecialReg, Submission, SwizzleKind, TargetArch, WgmmaAcc, build,
};
use verimath::{Axis, CoreDy, Storage, Tensor};

use super::super::{align_up, bounded_contract, online_gqa_4d_causal, swizzle_align, sym_range};

const INV_SQRT_128: u32 = 0x3db5_04f3;
const INV_SQRT_64: u32 = 0x3e00_0000;
const INV_LOG2: u32 = 0x3fb8_aa3b;
const NEG_16: u32 = 0xc180_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashGqaFault {
    None,
    /// Omit causal `j > i` masking (attends to future keys).
    OmitCausalMask,
    /// Omit `O *= alpha` rescaling when running row max increases.
    MissingRescale,
    /// Omit `mbarrier_arrive(empty_bar)` on KV ring (deadlocks on wrap).
    BadStageBarrier,
}

#[derive(Clone, Copy, Debug)]
pub struct FlashGqaSm90aCfg {
    pub name: &'static str,
    pub entry: &'static str,
    pub batch: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub seq_len: u64,
    pub head_dim: u32,
    pub n_wgs: u32,
    pub stages: u32,
    pub swap_grid_xy: bool,
    pub maxnreg: Option<u32>,
    pub abs_tol: CoreDy,
    pub fault: FlashGqaFault,
}

impl FlashGqaSm90aCfg {
    /// `[2, 8/2, 512, 128]` 1-WG (`Br=64, Bc=64, stages=2`).
    pub fn d128_s512() -> Self {
        Self {
            name: "flash_gqa_sm90a_d128_s512",
            entry: "flash_gqa_sm90a_d128_s512",
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_len: 512,
            head_dim: 128,
            n_wgs: 1,
            stages: 2,
            swap_grid_xy: false,
            maxnreg: Some(168),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// `[2, 8/2, 512, 64]` 1-WG (`Br=64, Bc=64, D=64, stages=2`).
    pub fn d64_s512() -> Self {
        Self {
            name: "flash_gqa_sm90a_d64_s512",
            entry: "flash_gqa_sm90a_d64_s512",
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_len: 512,
            head_dim: 64,
            n_wgs: 1,
            stages: 2,
            swap_grid_xy: false,
            maxnreg: Some(128),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// Hero H20 SOTA shape `[2, 32/8, 4096, 128]` 1-WG (`Br=64, Bc=64, stages=2`, 2 CTAs/SM).
    pub fn d128_s4096_h32_wg1() -> Self {
        Self {
            name: "flash_gqa_sm90a_d128_s4096_h32_wg1",
            entry: "flash_gqa_sm90a_d128_s4096_h32_wg1",
            batch: 2,
            heads: 32,
            kv_heads: 8,
            seq_len: 4096,
            head_dim: 128,
            n_wgs: 1,
            stages: 2,
            swap_grid_xy: false,
            maxnreg: Some(168),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// Hero H20 SOTA shape `[2, 32/8, 4096, 128]` 2-WG (`Br=128, Bc=64, stages=2`,
    /// 2x KV SMEM reuse & 2 CTAs/SM at `112 KiB`!).
    pub fn d128_s4096_h32_wg2() -> Self {
        Self {
            name: "flash_gqa_sm90a_d128_s4096_h32_wg2",
            entry: "flash_gqa_sm90a_d128_s4096_h32_wg2",
            batch: 2,
            heads: 32,
            kv_heads: 8,
            seq_len: 4096,
            head_dim: 128,
            n_wgs: 2,
            stages: 2,
            swap_grid_xy: false,
            maxnreg: Some(168),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// Frozen-checker blind schedule variant (`stages=3`, swapped grid `[H, S/Br, B]`, `S=1024`).
    pub fn d128_s1024_s3_swap() -> Self {
        Self {
            name: "flash_gqa_sm90a_d128_s1024_s3_swap",
            entry: "flash_gqa_sm90a_d128_s1024_s3_swap",
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_len: 1024,
            head_dim: 128,
            n_wgs: 1,
            stages: 3,
            swap_grid_xy: true,
            maxnreg: Some(168),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    pub fn br(self) -> u32 {
        64 * self.n_wgs
    }

    pub fn block_x(self) -> u32 {
        128 * self.n_wgs
    }

    pub fn grid_dims(self) -> [u64; 3] {
        let q_blocks = self.seq_len / u64::from(self.br());
        let h = u64::from(self.heads);
        if self.swap_grid_xy {
            [h, q_blocks, self.batch]
        } else {
            [q_blocks, h, self.batch]
        }
    }
}

pub fn build_flash_gqa_sm90a(cfg: FlashGqaSm90aCfg) -> Submission {
    match cfg.head_dim {
        64 => build_flash_gqa_sm90a_d::<32>(cfg),
        128 => build_flash_gqa_sm90a_d::<64>(cfg),
        other => panic!("unsupported head_dim {other} (expected 64 or 128)"),
    }
}

fn build_flash_gqa_sm90a_d<const O_REGS: usize>(cfg: FlashGqaSm90aCfg) -> Submission {
    assert!(cfg.n_wgs == 1 || cfg.n_wgs == 2);
    assert!(cfg.stages >= 2);
    assert!(cfg.heads.is_multiple_of(cfg.kv_heads));
    let per_group = cfg.heads / cfg.kv_heads;
    assert!(per_group.is_power_of_two());
    let g_shift = per_group.trailing_zeros();

    let br = cfg.br();
    let bc = 64u32;
    let d_halves = cfg.head_dim / 64;
    let sw = SwizzleKind::Xor128B;
    let sw_al = swizzle_align(sw);

    let q_wg_bytes = 64 * cfg.head_dim * 2;
    let q_bytes = cfg.n_wgs * q_wg_bytes;
    let kv_tile_bytes = bc * cfg.head_dim * 2;
    let slot_stride = align_up(2 * kv_tile_bytes, sw_al);
    let kv_ring_off = align_up(q_bytes, sw_al);
    let vt_off = align_up(kv_ring_off + cfg.stages * slot_stride, sw_al);
    let vt_bytes = cfg.head_dim * bc * 2;
    let arena_bytes = vt_off + vt_bytes;

    let grid = cfg.grid_dims();
    let mut launch = LaunchConfig::new(
        cfg.entry,
        TargetArch::Sm90a,
        [
            DimExpr::Const { val: grid[0] },
            DimExpr::Const { val: grid[1] },
            DimExpr::Const { val: grid[2] },
        ],
        [cfg.block_x(), 1, 1],
    )
    .with_dynamic_smem(arena_bytes);
    if let Some(regs) = cfg.maxnreg {
        launch = launch.with_maxnreg(regs);
    }

    let rng = sym_range(CoreDy { m: 1, e: 0 });
    let d_ax = Axis::Const(u64::from(cfg.head_dim));
    let q_t = Tensor::bf16_axes([
        Axis::Const(cfg.batch),
        Axis::Const(u64::from(cfg.heads)),
        Axis::Const(cfg.seq_len),
        d_ax,
    ])
    .range(rng);
    let kv_t = Tensor::bf16_axes([
        Axis::Const(cfg.batch),
        Axis::Const(u64::from(cfg.kv_heads)),
        Axis::Const(cfg.seq_len),
        d_ax,
    ])
    .range(rng);
    let o_t = Tensor::with_axes(
        Storage::Bf16,
        [
            Axis::Const(cfg.batch),
            Axis::Const(u64::from(cfg.heads)),
            Axis::Const(cfg.seq_len),
            d_ax,
        ],
    );
    let op = online_gqa_4d_causal::freeze(
        online_gqa_4d_causal::Tensors {
            q: q_t,
            k: kv_t,
            v: kv_t,
            o: o_t,
        },
        bounded_contract(cfg.abs_tol),
    )
    .expect("freeze flash_gqa_sm90a");

    build(&op, launch, |k, op| {
        let p = *op.ports();
        let map_q = k.tensor_map(p.q, [64, 64, 1, 1], [1, 1, 1, 1], sw, true)?;
        let map_k = k.tensor_map(p.k, [64, 64, 1, 1], [1, 1, 1, 1], sw, true)?;
        let map_v = k.tensor_map(p.v, [64, 64, 1, 1], [1, 1, 1, 1], sw, true)?;
        let map_o = k.tensor_map(p.o, [64, 64, 1, 1], [1, 1, 1, 1], sw, true)?;

        let desc_q_r = k.rd()?;
        let desc_k_r = k.rd()?;
        let desc_v_r = k.rd()?;
        let desc_o_r = k.rd()?;
        let desc_q = k.ld_param_tensor_map(desc_q_r, map_q)?;
        let desc_k = k.ld_param_tensor_map(desc_k_r, map_k)?;
        let desc_v = k.ld_param_tensor_map(desc_v_r, map_v)?;
        let desc_o = k.ld_param_tensor_map(desc_o_r, map_o)?;

        let q_bar = k.shared_b8(8)?;
        let ring = MbarrierRing::declare(k, cfg.stages)?;
        let arena = k.extern_shared_b8(arena_bytes, sw_al)?;

        let tid_r = k.r()?;
        let lane_r = k.r()?;
        let cta_q_r = k.r()?;
        let head_r = k.r()?;
        let batch_r = k.r()?;
        let tid = k.read_special(tid_r, SpecialReg::TidX)?;
        let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
        let (q_sp, h_sp) = if cfg.swap_grid_xy {
            (SpecialReg::CtaIdY, SpecialReg::CtaIdX)
        } else {
            (SpecialReg::CtaIdX, SpecialReg::CtaIdY)
        };
        let cta_q = k.read_special(cta_q_r, q_sp)?;
        let head = k.read_special(head_r, h_sp)?;
        let batch = k.read_special(batch_r, SpecialReg::CtaIdZ)?;

        let kv_head = if g_shift == 0 {
            head
        } else {
            let r = k.r()?;
            k.shr_u32(r, head, g_shift)?
        };
        let n_q_tiles = (cfg.seq_len as u32) / br;
        let last_q_r = k.r()?;
        let last_q = k.mov_u32(last_q_r, n_q_tiles - 1)?;
        let q_tile_r = k.r()?;
        let q_tile = k.sub_u32(q_tile_r, last_q, cta_q)?;
        let q_cta_row0_r = k.r()?;
        let q_cta_row0 = k.mul_lo_u32(q_cta_row0_r, q_tile, br)?;
        let kv_limit_r = k.r()?;
        let kv_limit = k.add_u32(kv_limit_r, q_cta_row0, br)?;

        let wg_id_r = k.r()?;
        let wg_tid_r = k.r()?;
        let warp_r = k.r()?;
        let gwarp_r = k.r()?;
        let wg_id = k.shr_u32(wg_id_r, tid, 7)?;
        let wg_tid = k.and_b32(wg_tid_r, tid, 127)?;
        let warp = k.shr_u32(warp_r, wg_tid, 5)?;
        let gwarp = k.shr_u32(gwarp_r, tid, 5)?;

        let q_wg_row0 = if cfg.n_wgs == 1 {
            q_cta_row0
        } else {
            let off_r = k.r()?;
            let off = k.shl_b32(off_r, wg_id, 6)?;
            let r = k.r()?;
            k.add_u32(r, q_cta_row0, off)?
        };

        let is_leader_p = k.pred()?;
        let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, tid, 0)?;
        k.if_then(is_leader, |k| {
            k.mbarrier_init(q_bar, 1)?;
            ring.init(k, 1, cfg.block_x())
        })?;
        k.bar_sync()?;

        let arena_base_r = k.r()?;
        let full_base_r = k.r()?;
        let empty_base_r = k.r()?;
        let kv_ring_base_r = k.r()?;
        let vt_base_r = k.r()?;
        let arena_base = k.smem_base(arena_base_r, arena)?;
        let full_base = k.smem_base(full_base_r, ring.full_region())?;
        let empty_base = k.smem_base(empty_base_r, ring.empty_region())?;
        let kv_ring_base = k.add_u32(kv_ring_base_r, arena_base, kv_ring_off)?;
        let vt_base = k.add_u32(vt_base_r, arena_base, vt_off)?;

        let q_wg_smem = if cfg.n_wgs == 1 {
            arena_base
        } else {
            let r = k.r()?;
            k.mad_lo_u32(r, wg_id, q_wg_bytes, arena_base)?
        };

        // Leader loads Q once into `q_smem` and prefetches up to `stages - 1` KV tiles.
        let kv_tx_bytes = 2 * kv_tile_bytes;
        let prefetch = cfg.stages - 1;
        let d0_r = k.r()?;
        let d0 = k.mov_u32(d0_r, 0)?;
        let d64_opt = if d_halves == 2 {
            let r = k.r()?;
            Some(k.mov_u32(r, 64)?)
        } else {
            None
        };

        k.if_then(is_leader, |k| {
            let dst_r = k.r()?;
            let row_r = k.r()?;
            for w in 0..cfg.n_wgs {
                let q_row = if w == 0 {
                    q_cta_row0
                } else {
                    k.add_u32(row_r, q_cta_row0, 64 * w)?
                };
                for dh in 0..d_halves {
                    let off = w * q_wg_bytes + dh * 8192;
                    let dst = if off == 0 {
                        arena_base
                    } else {
                        k.add_u32(dst_r, arena_base, off)?
                    };
                    let d_coord = if dh == 0 { d0 } else { d64_opt.unwrap_or(d0) };
                    k.tma_load_g2s(dst, desc_q, [d_coord, q_row, head, batch], q_bar)?;
                }
            }
            k.mbarrier_arrive_expect_tx(q_bar, q_bytes)?;

            let s_r = k.r()?;
            let k_r = k.r()?;
            let ks_r = k.r()?;
            let vs_r = k.r()?;
            let h1_r = k.r()?;
            for s in 0..prefetch {
                let kv_j = k.mov_u32(k_r, s * bc)?;
                let in_p = k.pred()?;
                let in_b = k.setp_u32(in_p, CmpOp::Lt, kv_j, kv_limit)?;
                k.if_then(in_b, |k| {
                    let s_def = k.mov_u32(s_r, s)?;
                    let (f_bar, _) = ring.slot_barriers(k, full_base, empty_base, s_def)?;
                    let k_smem = if s == 0 {
                        kv_ring_base
                    } else {
                        k.add_u32(ks_r, kv_ring_base, s * slot_stride)?
                    };
                    let v_smem = k.add_u32(vs_r, k_smem, kv_tile_bytes)?;
                    k.tma_load_g2s(k_smem, desc_k, [d0, kv_j, kv_head, batch], f_bar)?;
                    k.tma_load_g2s(v_smem, desc_v, [d0, kv_j, kv_head, batch], f_bar)?;
                    if let Some(d64) = d64_opt {
                        let k_h1 = k.add_u32(h1_r, k_smem, 8192)?;
                        k.tma_load_g2s(k_h1, desc_k, [d64, kv_j, kv_head, batch], f_bar)?;
                        let v_h1 = k.add_u32(h1_r, v_smem, 8192)?;
                        k.tma_load_g2s(v_h1, desc_v, [d64, kv_j, kv_head, batch], f_bar)?;
                    }
                    k.mbarrier_arrive_expect_tx(f_bar, kv_tx_bytes)
                })?;
            }
            Ok(())
        })?;

        // Wait for Q to arrive in SMEM (stays resident for entire KV loop).
        let q_wp = k.pred()?;
        k.mbarrier_wait_parity(q_wp, q_bar, 0u32)?;

        // Precompute per-thread row/column coordinates for WGMMA fragments & V transpose.
        let quad_r = k.r()?;
        let lmod4_r = k.r()?;
        let pair_r = k.r()?;
        let row0_loc_r = k.r()?;
        let row0_glob_r = k.r()?;
        let row1_glob_r = k.r()?;
        let quad = k.shr_u32(quad_r, lane, 2)?;
        let lmod4 = k.and_b32(lmod4_r, lane, 3)?;
        let pair = k.shl_b32(pair_r, lmod4, 1)?;
        let row0_loc = k.mad_lo_u32(row0_loc_r, warp, 16, quad)?;
        let row0_glob = k.add_u32(row0_glob_r, q_wg_row0, row0_loc)?;
        let row1_glob = k.add_u32(row1_glob_r, row0_glob, 8)?;

        // Precompute lane terms for `V[0..64, 0..D] -> V_T[0..D, 0..64]` transpose:
        //   src_row = j0 + (lane & 15)
        //   src_col_bytes = d_in_half * 2 + ((lane >> 4) << 4)
        //   dst_row = d0 + (lane & 7) + ((lane >> 4) << 3)
        //   dst_col_bytes = j0 * 2 + (((lane >> 3) & 1) << 4)
        let lane_lo16_r = k.r()?;
        let lane_hi16_r = k.r()?;
        let lane_lo8_r = k.r()?;
        let lane_b3_r = k.r()?;
        let src_col_lane_r = k.r()?;
        let dst_row_hi_r = k.r()?;
        let dst_row_lane_r = k.r()?;
        let dst_col_lane_r = k.r()?;
        let lane_lo16 = k.and_b32(lane_lo16_r, lane, 15)?;
        let lane_hi16 = k.shr_u32(lane_hi16_r, lane, 4)?;
        let lane_lo8 = k.and_b32(lane_lo8_r, lane, 7)?;
        let lane_b3_t = k.shr_u32(lane_b3_r, lane, 3)?;
        let lane_b3 = k.and_b32(lane_b3_r, lane_b3_t, 1)?;
        let src_col_lane = k.shl_b32(src_col_lane_r, lane_hi16, 4)?;
        let dst_row_hi = k.shl_b32(dst_row_hi_r, lane_hi16, 3)?;
        let dst_row_lane = k.add_u32(dst_row_lane_r, lane_lo8, dst_row_hi)?;
        let dst_col_lane = k.shl_b32(dst_col_lane_r, lane_b3, 4)?;

        // Precompute `Q` and `V_T` WGMMA descriptors once (constant across all KV tiles!).
        let dq0_r = k.rd()?;
        let dq0 = k.gmma_smem_desc(dq0_r, q_wg_smem, sw)?;
        let dq1_opt = if d_halves == 2 {
            let q1_r = k.r()?;
            let q1_smem = k.add_u32(q1_r, q_wg_smem, 8192)?;
            let r = k.rd()?;
            Some(k.gmma_smem_desc(r, q1_smem, sw)?)
        } else {
            None
        };
        let dvt0_r = k.rd()?;
        let dvt0 = k.gmma_smem_desc(dvt0_r, vt_base, sw)?;

        // Initialize loop state: `(c_slot, c_par, p_slot, p_par, k_prod)` + `(m0, m1, l0, l1, O[..])`.
        let kv0_r = k.r()?;
        let c_s_r = k.r()?;
        let c_p_r = k.r()?;
        let p_s_r = k.r()?;
        let p_p_r = k.r()?;
        let kp_r = k.r()?;
        let kv0 = k.mov_u32(kv0_r, 0)?;
        let c_s0 = k.mov_u32(c_s_r, 0)?;
        let c_p0 = k.mov_u32(c_p_r, 0)?;
        let p_s0 = k.mov_u32(p_s_r, prefetch)?;
        let p_p0 = k.mov_u32(p_p_r, 1)?;
        let kp0 = k.mov_u32(kp_r, prefetch * bc)?;

        let m0_r = k.f32()?;
        let m1_r = k.f32()?;
        let l0_r = k.f32()?;
        let l1_r = k.f32()?;
        let m0_init = k.mov_f32(m0_r, NEG_16)?;
        let m1_init = k.mov_f32(m1_r, NEG_16)?;
        let l0_init = k.mov_f32(l0_r, 0u32)?;
        let l1_init = k.mov_f32(l1_r, 0u32)?;

        let mut floats_init: Vec<Def<'_, RegF32>> = Vec::with_capacity(4 + O_REGS);
        floats_init.push(m0_init);
        floats_init.push(m1_init);
        floats_init.push(l0_init);
        floats_init.push(l1_init);
        for _ in 0..O_REGS {
            let r = k.f32()?;
            floats_init.push(k.mov_f32(r, 0u32)?);
        }

        // Dispatch on `O_REGS + 4` (`36` for `D=64`, `68` for `D=128`).
        let (final_l0, final_l1, final_o) = if O_REGS == 32 {
            let f_arr: [Def<'_, RegF32>; 36] = floats_init
                .try_into()
                .map_err(|_| verikernel::Error::Capacity)?;
            let (_, (_, f_out)) = k.while_lt_u32(
                kv0,
                kv_limit,
                bc,
                ([c_s0, c_p0, p_s0, p_p0, kp0], f_arr),
                |k, kv_j, (u_st, f_st)| {
                    emit_kv_tile_step::<32, 36>(
                        k,
                        cfg,
                        KvStepCtx {
                            desc_k,
                            desc_v,
                            ring,
                            full_base,
                            empty_base,
                            kv_ring_base,
                            vt_base,
                            kv_limit,
                            q_wg_row0,
                            kv_head,
                            batch,
                            is_leader,
                            gwarp,
                            row0_glob,
                            row1_glob,
                            pair,
                            lane_lo16,
                            src_col_lane,
                            dst_row_lane,
                            dst_col_lane,
                            dq0,
                            dq1_opt,
                            dvt0,
                            d0,
                            d64_opt,
                            slot_stride,
                            kv_tile_bytes,
                            kv_tx_bytes,
                            sw,
                        },
                        kv_j,
                        u_st,
                        f_st,
                    )
                },
            )?;
            let mut o_out = Vec::with_capacity(32);
            o_out.extend_from_slice(&f_out[4..36]);
            (f_out[2], f_out[3], o_out)
        } else {
            let f_arr: [Def<'_, RegF32>; 68] = floats_init
                .try_into()
                .map_err(|_| verikernel::Error::Capacity)?;
            let (_, (_, f_out)) = k.while_lt_u32(
                kv0,
                kv_limit,
                bc,
                ([c_s0, c_p0, p_s0, p_p0, kp0], f_arr),
                |k, kv_j, (u_st, f_st)| {
                    emit_kv_tile_step::<64, 68>(
                        k,
                        cfg,
                        KvStepCtx {
                            desc_k,
                            desc_v,
                            ring,
                            full_base,
                            empty_base,
                            kv_ring_base,
                            vt_base,
                            kv_limit,
                            q_wg_row0,
                            kv_head,
                            batch,
                            is_leader,
                            gwarp,
                            row0_glob,
                            row1_glob,
                            pair,
                            lane_lo16,
                            src_col_lane,
                            dst_row_lane,
                            dst_col_lane,
                            dq0,
                            dq1_opt,
                            dvt0,
                            d0,
                            d64_opt,
                            slot_stride,
                            kv_tile_bytes,
                            kv_tx_bytes,
                            sw,
                        },
                        kv_j,
                        u_st,
                        f_st,
                    )
                },
            )?;
            let mut o_out = Vec::with_capacity(64);
            o_out.extend_from_slice(&f_out[4..68]);
            (f_out[2], f_out[3], o_out)
        };

        // Final normalization epilogue: `inv_l = rcp_approx_ftz(l)`, `O *= inv_l`,
        // then reuse `q_smem` (`arena_base`) for `stmatrix_x4_b16` + `tma_store_s2g`!
        let inv0_r = k.f32()?;
        let inv1_r = k.f32()?;
        let inv0 = k.rcp_approx_ftz_f32(inv0_r, final_l0)?;
        let inv1 = k.rcp_approx_ftz_f32(inv1_r, final_l1)?;

        let mut o_norm = Vec::with_capacity(O_REGS);
        for (i, &oi) in final_o.iter().enumerate() {
            let inv = if (i % 4) < 2 { inv0 } else { inv1 };
            o_norm.push(k.mul_rn_f32(oi.reg(), oi, inv)?);
        }

        // Synchronize CTA before reusing `q_smem` as `O` epilogue staging buffer.
        k.bar_sync()?;

        let warp_row_r = k.r()?;
        let warp_row = k.mad_lo_u32(warp_row_r, warp, 16, lane_lo16)?;
        let (v0_r, v1_r, v2_r, v3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let blk_base_r = k.r()?;
        let col_r = k.r()?;
        let st_addr_r = k.r()?;

        for dh in 0..d_halves {
            let blk_base = if dh == 0 {
                q_wg_smem
            } else {
                k.add_u32(blk_base_r, q_wg_smem, dh * 8192)?
            };
            for chunk in 0..4u32 {
                let bi = ((dh * 4 + chunk) * 8) as usize;
                let v0 = k.cvt_rn_bf16x2_f32(v0_r, o_norm[bi + 1], o_norm[bi])?;
                let v1 = k.cvt_rn_bf16x2_f32(v1_r, o_norm[bi + 3], o_norm[bi + 2])?;
                let v2 = k.cvt_rn_bf16x2_f32(v2_r, o_norm[bi + 5], o_norm[bi + 4])?;
                let v3 = k.cvt_rn_bf16x2_f32(v3_r, o_norm[bi + 7], o_norm[bi + 6])?;
                let col_bytes = if chunk == 0 {
                    src_col_lane
                } else {
                    k.add_u32(col_r, src_col_lane, chunk * 32)?
                };
                let st_addr =
                    k.swizzled_smem_addr(st_addr_r, blk_base, warp_row, col_bytes, 128, sw)?;
                k.stmatrix_x4_b16(st_addr, [v0, v1, v2, v3], false)?;
            }
        }

        k.fence_proxy_async_shared_cta()?;
        k.bar_sync()?;

        k.if_then(is_leader, |k| {
            let src_r = k.r()?;
            let row_r = k.r()?;
            for w in 0..cfg.n_wgs {
                let o_row = if w == 0 {
                    q_cta_row0
                } else {
                    k.add_u32(row_r, q_cta_row0, 64 * w)?
                };
                for dh in 0..d_halves {
                    let off = w * q_wg_bytes + dh * 8192;
                    let src = if off == 0 {
                        arena_base
                    } else {
                        k.add_u32(src_r, arena_base, off)?
                    };
                    let d_coord = if dh == 0 { d0 } else { d64_opt.unwrap_or(d0) };
                    k.tma_store_s2g(desc_o, [d_coord, o_row, head, batch], src)?;
                }
            }
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        })
    })
    .expect("build flash_gqa_sm90a")
}

struct KvStepCtx<'k> {
    desc_k: verikernel::TensorDescriptor<'k, 4>,
    desc_v: verikernel::TensorDescriptor<'k, 4>,
    ring: MbarrierRing<'k>,
    full_base: Def<'k, Reg32>,
    empty_base: Def<'k, Reg32>,
    kv_ring_base: Def<'k, Reg32>,
    vt_base: Def<'k, Reg32>,
    kv_limit: Def<'k, Reg32>,
    q_wg_row0: Def<'k, Reg32>,
    kv_head: Def<'k, Reg32>,
    batch: Def<'k, Reg32>,
    is_leader: Def<'k, verikernel::Pred>,
    gwarp: Def<'k, Reg32>,
    row0_glob: Def<'k, Reg32>,
    row1_glob: Def<'k, Reg32>,
    pair: Def<'k, Reg32>,
    lane_lo16: Def<'k, Reg32>,
    src_col_lane: Def<'k, Reg32>,
    dst_row_lane: Def<'k, Reg32>,
    dst_col_lane: Def<'k, Reg32>,
    dq0: Def<'k, verikernel::Reg64>,
    dq1_opt: Option<Def<'k, verikernel::Reg64>>,
    dvt0: Def<'k, verikernel::Reg64>,
    d0: Def<'k, Reg32>,
    d64_opt: Option<Def<'k, Reg32>>,
    slot_stride: u32,
    kv_tile_bytes: u32,
    kv_tx_bytes: u32,
    sw: SwizzleKind,
}

fn emit_kv_tile_step<'k, const O_REGS: usize, const F_TOT: usize>(
    k: &mut Kernel<'k>,
    cfg: FlashGqaSm90aCfg,
    c: KvStepCtx<'k>,
    kv_j: Def<'k, Reg32>,
    u_st: [Def<'k, Reg32>; 5],
    f_st: [Def<'k, RegF32>; F_TOT],
) -> Result<([Def<'k, Reg32>; 5], [Def<'k, RegF32>; F_TOT])> {
    let [c_slot, c_par, p_slot, p_par, k_prod] = u_st;
    let m0_prev = f_st[0];
    let m1_prev = f_st[1];
    let l0_prev = f_st[2];
    let l1_prev = f_st[3];

    // 1. Issue next prefetched KV tile into `p_slot` if `k_prod < kv_limit`.
    let more_p = k.pred()?;
    let has_more = k.setp_u32(more_p, CmpOp::Lt, k_prod, c.kv_limit)?;
    k.if_then(c.is_leader, |k| {
        k.if_then(has_more, |k| {
            let (pf, pe) = c.ring.slot_barriers(k, c.full_base, c.empty_base, p_slot)?;
            let wp = k.pred()?;
            k.mbarrier_wait_parity(wp, pe, p_par)?;
            let pk_r = k.r()?;
            let pv_r = k.r()?;
            let h1_r = k.r()?;
            let pk = k.mad_lo_u32(pk_r, p_slot, c.slot_stride, c.kv_ring_base)?;
            let pv = k.add_u32(pv_r, pk, c.kv_tile_bytes)?;
            k.tma_load_g2s(pk, c.desc_k, [c.d0, k_prod, c.kv_head, c.batch], pf)?;
            k.tma_load_g2s(pv, c.desc_v, [c.d0, k_prod, c.kv_head, c.batch], pf)?;
            if let Some(d64) = c.d64_opt {
                let pk1 = k.add_u32(h1_r, pk, 8192)?;
                k.tma_load_g2s(pk1, c.desc_k, [d64, k_prod, c.kv_head, c.batch], pf)?;
                let pv1 = k.add_u32(h1_r, pv, 8192)?;
                k.tma_load_g2s(pv1, c.desc_v, [d64, k_prod, c.kv_head, c.batch], pf)?;
            }
            k.mbarrier_arrive_expect_tx(pf, c.kv_tx_bytes)
        })
    })?;

    // 2. Wait for current KV slot `c_slot`.
    let (cf, ce) = c.ring.slot_barriers(k, c.full_base, c.empty_base, c_slot)?;
    let wf = k.pred()?;
    k.mbarrier_wait_parity(wf, cf, c_par)?;

    let ck_r = k.r()?;
    let cv_r = k.r()?;
    let ck = k.mad_lo_u32(ck_r, c_slot, c.slot_stride, c.kv_ring_base)?;
    let cv = k.add_u32(cv_r, ck, c.kv_tile_bytes)?;

    // 3. Stage 1: `S[64 x 64] = Q[64 x D] * K[64 x D]^T` via `WgmmaMmaAsyncSsBf16`.
    let dk0_r = k.rd()?;
    let dk0 = k.gmma_smem_desc(dk0_r, ck, c.sw)?;
    let dk1_opt = if c.dq1_opt.is_some() {
        let ck1_r = k.r()?;
        let ck1 = k.add_u32(ck1_r, ck, 8192)?;
        let r = k.rd()?;
        Some(k.gmma_smem_desc(r, ck1, c.sw)?)
    } else {
        None
    };

    let mut s_regs = Vec::with_capacity(32);
    for _ in 0..32 {
        s_regs.push(k.f32()?);
    }
    let s_regs_arr: [verikernel::Reg<'k, RegF32>; 32] = s_regs
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;

    k.wgmma_fence()?;
    let mut s_cur =
        k.wgmma_mma_async_ss_bf16(WgmmaAcc::New(s_regs_arr), c.dq0, dk0, false, false)?;
    let dq_s_r = k.rd()?;
    let dk_s_r = k.rd()?;
    for ks in 1..4u32 {
        let delta = 32 * ks;
        let da = k.gmma_desc_add_byte_offset(dq_s_r, c.dq0, delta)?;
        let db = k.gmma_desc_add_byte_offset(dk_s_r, dk0, delta)?;
        s_cur = k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(s_cur), da, db, false, false)?;
    }
    if let (Some(dq1), Some(dk1)) = (c.dq1_opt, dk1_opt) {
        for ks in 0..4u32 {
            let (da, db) = if ks == 0 {
                (dq1, dk1)
            } else {
                let delta = 32 * ks;
                (
                    k.gmma_desc_add_byte_offset(dq_s_r, dq1, delta)?,
                    k.gmma_desc_add_byte_offset(dk_s_r, dk1, delta)?,
                )
            };
            s_cur = k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(s_cur), da, db, false, false)?;
        }
    }
    k.wgmma_commit_group()?;

    // 4. Cooperative in-SMEM transpose `V[0..64, 0..D] -> V_T[0..D, 0..64]` (`Xor128B`),
    // overlapped directly with the in-flight Stage-1 `Q*K^T` WGMMA (disjoint SMEM & regs!).
    if cfg.n_wgs > 1 {
        k.bar_sync()?;
    }
    emit_v_transpose_smem(
        k,
        cfg,
        VTransposeArgs {
            v_smem: cv,
            vt_base: c.vt_base,
            gwarp: c.gwarp,
            lane_lo16: c.lane_lo16,
            src_col_lane: c.src_col_lane,
            dst_row_lane: c.dst_row_lane,
            dst_col_lane: c.dst_col_lane,
            sw: c.sw,
        },
    )?;
    k.fence_proxy_async_shared_cta()?;
    k.bar_sync()?;
    k.wgmma_wait_group(0)?;

    // Both `K[c_slot]` (Stage 1) and `V[c_slot]` (V->V_T transpose) are now fully
    // consumed; release `c_slot` early so TMA prefetch overlaps Softmax + Stage 2.
    if cfg.fault != FlashGqaFault::BadStageBarrier {
        k.mbarrier_arrive(ce)?;
    }

    // 5. Online Softmax + Causal Mask + BF16 pack (`S[0..32]` -> `P_bf16[0..16]`).
    let inv_sqrt = if cfg.head_dim == 64 {
        Source::Rounded {
            value: Constant::InvSqrt { n: 64 },
            bits: INV_SQRT_64,
        }
    } else {
        Source::Rounded {
            value: Constant::InvSqrt { n: 128 },
            bits: INV_SQRT_128,
        }
    };
    let inv_log2 = Source::Rounded {
        value: Constant::InvLog { n: 2 },
        bits: INV_LOG2,
    };

    // Scale `S` by `1/sqrt(D)` in-place.
    let mut s_scaled_vec = Vec::with_capacity(32);
    for &sv in &s_cur {
        s_scaled_vec.push(k.mul_rn_f32(sv.reg(), sv, inv_sqrt)?);
    }
    let s_scaled_arr: [Def<'k, RegF32>; 32] = s_scaled_vec
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;

    // Apply causal mask (`j > i`) ONLY on diagonal/upper tiles (`kv_j >= q_wg_row0`),
    // skipping 192 scalar mask ops on the ~97% strictly below-diagonal tiles!
    let apply_mask = cfg.fault != FlashGqaFault::OmitCausalMask;
    let is_diag_p = k.pred()?;
    let is_diag = k.setp_u32(is_diag_p, CmpOp::Ge, kv_j, c.q_wg_row0)?;
    let col_base_r = k.r()?;
    let col_r = k.r()?;
    let mp_r = k.pred()?;
    let ([], s_eff) = if apply_mask {
        k.if_then_state(is_diag, ([], s_scaled_arr), |k, ([], mut sv_arr)| {
            let col_base = k.add_u32(col_base_r, kv_j, c.pair)?;
            for (i, slot) in sv_arr.iter_mut().enumerate() {
                let c_off = 8 * ((i / 4) as u32) + ((i % 2) as u32);
                let j_col = if c_off == 0 {
                    col_base
                } else {
                    k.add_u32(col_r, col_base, c_off)?
                };
                let row_g = if (i % 4) < 2 {
                    c.row0_glob
                } else {
                    c.row1_glob
                };
                let mp = k.setp_u32(mp_r, CmpOp::Gt, j_col, row_g)?;
                *slot = k.selp_f32(slot.reg(), NEG_16, *slot, mp)?;
            }
            Ok(([], sv_arr))
        })?
    } else {
        ([], s_scaled_arr)
    };

    // Local row maxes for `row0` (`i % 4 < 2`) and `row1` (`i % 4 >= 2`).
    let m0_loc_r = k.f32()?;
    let m1_loc_r = k.f32()?;
    let mut m0_loc = k.mov_f32(m0_loc_r, s_eff[0])?;
    let mut m1_loc = k.mov_f32(m1_loc_r, s_eff[2])?;
    for (i, &sv) in s_eff.iter().enumerate() {
        if i == 0 || i == 2 {
            continue;
        }
        if (i % 4) < 2 {
            m0_loc = k.max_f32(m0_loc_r, m0_loc, sv)?;
        } else {
            m1_loc = k.max_f32(m1_loc_r, m1_loc, sv)?;
        }
    }

    // 4-lane warp butterfly max reduction (`offset = 1`, then `offset = 2`).
    let shfl_r = k.f32()?;
    let m0_s1 = k.shfl_bfly_f32(shfl_r, m0_loc, 1)?;
    let m0_t1 = k.max_f32(m0_loc_r, m0_loc, m0_s1)?;
    let m0_s2 = k.shfl_bfly_f32(shfl_r, m0_t1, 2)?;
    let m0_tile = k.max_f32(m0_loc_r, m0_t1, m0_s2)?;

    let m1_s1 = k.shfl_bfly_f32(shfl_r, m1_loc, 1)?;
    let m1_t1 = k.max_f32(m1_loc_r, m1_loc, m1_s1)?;
    let m1_s2 = k.shfl_bfly_f32(shfl_r, m1_t1, 2)?;
    let m1_tile = k.max_f32(m1_loc_r, m1_t1, m1_s2)?;

    // Running max update and rescaling factors `alpha0`, `alpha1`.
    // Compute `m_new` into `m0_loc_r`/`m1_loc_r` first so `m_prev` stays live
    // for `m_prev - m_new`, then write `m_new` back to `m_prev.reg()`.
    let m0_tmp = k.max_f32(m0_loc_r, m0_prev, m0_tile)?;
    let m1_tmp = k.max_f32(m1_loc_r, m1_prev, m1_tile)?;

    let a0_r = k.f32()?;
    let a1_r = k.f32()?;
    let d0_m = k.sub_rn_f32(a0_r, m0_prev, m0_tmp)?;
    let d0_l = k.mul_rn_f32(a0_r, d0_m, inv_log2)?;
    let alpha0 = k.ex2_approx_ftz_f32(a0_r, d0_l)?;

    let d1_m = k.sub_rn_f32(a1_r, m1_prev, m1_tmp)?;
    let d1_l = k.mul_rn_f32(a1_r, d1_m, inv_log2)?;
    let alpha1 = k.ex2_approx_ftz_f32(a1_r, d1_l)?;

    let m0_new = k.mov_f32(m0_prev.reg(), m0_tmp)?;
    let m1_new = k.mov_f32(m1_prev.reg(), m1_tmp)?;

    // Rescale running `l` and `O` accumulators.
    let l0_scaled = k.mul_rn_f32(l0_prev.reg(), l0_prev, alpha0)?;
    let l1_scaled = k.mul_rn_f32(l1_prev.reg(), l1_prev, alpha1)?;

    let mut o_scaled: Vec<Def<'k, RegF32>> = Vec::with_capacity(O_REGS);
    for oi in 0..O_REGS {
        let cur_o = f_st[4 + oi];
        if cfg.fault == FlashGqaFault::MissingRescale {
            o_scaled.push(cur_o);
        } else {
            let alpha = if (oi % 4) < 2 { alpha0 } else { alpha1 };
            o_scaled.push(k.mul_rn_f32(cur_o.reg(), cur_o, alpha)?);
        }
    }

    // Compute unnormalized weights `p_i = exp2((s_eff[i] - m_new) * inv_log2)`,
    // zero masked entries ONLY on diagonal/upper tiles, and accumulate `l0_loc`, `l1_loc`.
    let mut ex_vec = Vec::with_capacity(32);
    for (i, &sv) in s_eff.iter().enumerate() {
        let m_new_row = if (i % 4) < 2 { m0_new } else { m1_new };
        let diff = k.sub_rn_f32(sv.reg(), sv, m_new_row)?;
        let scaled = k.mul_rn_f32(sv.reg(), diff, inv_log2)?;
        ex_vec.push(k.ex2_approx_ftz_f32(sv.reg(), scaled)?);
    }
    let ex_arr: [Def<'k, RegF32>; 32] = ex_vec
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;
    let ([], p_f32) = if apply_mask {
        k.if_then_state(is_diag, ([], ex_arr), |k, ([], mut pv_arr)| {
            let col_base = k.add_u32(col_base_r, kv_j, c.pair)?;
            for (i, slot) in pv_arr.iter_mut().enumerate() {
                let c_off = 8 * ((i / 4) as u32) + ((i % 2) as u32);
                let j_col = if c_off == 0 {
                    col_base
                } else {
                    k.add_u32(col_r, col_base, c_off)?
                };
                let row_g = if (i % 4) < 2 {
                    c.row0_glob
                } else {
                    c.row1_glob
                };
                let mp = k.setp_u32(mp_r, CmpOp::Gt, j_col, row_g)?;
                *slot = k.selp_f32(slot.reg(), 0u32, *slot, mp)?;
            }
            Ok(([], pv_arr))
        })?
    } else {
        ([], ex_arr)
    };

    let l0_loc_r = k.f32()?;
    let l1_loc_r = k.f32()?;
    let mut l0_loc = k.mov_f32(l0_loc_r, 0u32)?;
    let mut l1_loc = k.mov_f32(l1_loc_r, 0u32)?;
    for (i, &pv) in p_f32.iter().enumerate() {
        if (i % 4) < 2 {
            l0_loc = k.add_rn_f32(l0_loc_r, l0_loc, pv)?;
        } else {
            l1_loc = k.add_rn_f32(l1_loc_r, l1_loc, pv)?;
        }
    }

    // 4-lane warp butterfly sum reduction for `l0`, `l1`.
    let l0_s1 = k.shfl_bfly_f32(shfl_r, l0_loc, 1)?;
    let l0_t1 = k.add_rn_f32(l0_loc_r, l0_loc, l0_s1)?;
    let l0_s2 = k.shfl_bfly_f32(shfl_r, l0_t1, 2)?;
    let l0_tile = k.add_rn_f32(l0_loc_r, l0_t1, l0_s2)?;
    let l0_new = k.add_rn_f32(l0_scaled.reg(), l0_scaled, l0_tile)?;

    let l1_s1 = k.shfl_bfly_f32(shfl_r, l1_loc, 1)?;
    let l1_t1 = k.add_rn_f32(l1_loc_r, l1_loc, l1_s1)?;
    let l1_s2 = k.shfl_bfly_f32(shfl_r, l1_t1, 2)?;
    let l1_tile = k.add_rn_f32(l1_loc_r, l1_t1, l1_s2)?;
    let l1_new = k.add_rn_f32(l1_scaled.reg(), l1_scaled, l1_tile)?;

    // Pack `P[0..32]` F32 into `16` packed BF16x2 `Reg32` words (`4` groups of `a_r4`).
    let mut p_bf16 = Vec::with_capacity(16);
    for r in 0..16usize {
        let pr = k.r()?;
        p_bf16.push(k.cvt_rn_bf16x2_f32(pr, p_f32[2 * r + 1], p_f32[2 * r])?);
    }

    // 6. Stage 2: `O[64 x D] += P_bf16[64 x 64] * V_T[D x 64]` via `WgmmaMmaAsyncRsBf16`.
    let mut o_cur: [Def<'k, RegF32>; O_REGS] = o_scaled
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;
    k.wgmma_fence()?;
    let dvt_s_r = k.rd()?;
    for k_blk in 0..4u32 {
        let dvt = if k_blk == 0 {
            c.dvt0
        } else {
            k.gmma_desc_add_byte_offset(dvt_s_r, c.dvt0, 32 * k_blk)?
        };
        let base = (4 * k_blk) as usize;
        let a_r4 = [
            p_bf16[base],
            p_bf16[base + 1],
            p_bf16[base + 2],
            p_bf16[base + 3],
        ];
        o_cur = k.wgmma_mma_async_rs_bf16(WgmmaAcc::InPlace(o_cur), a_r4, dvt, false)?;
    }
    k.wgmma_commit_group()?;
    k.wgmma_wait_group(0)?;

    let (nc_s, nc_p) = c.ring.advance_slot(k, c_slot, c_par)?;
    let (np_s, np_p) = c.ring.advance_slot(k, p_slot, p_par)?;
    let nkp = k.add_u32(k_prod.reg(), k_prod, 64)?;

    let mut f_out_vec = Vec::with_capacity(F_TOT);
    f_out_vec.push(m0_new);
    f_out_vec.push(m1_new);
    f_out_vec.push(l0_new);
    f_out_vec.push(l1_new);
    f_out_vec.extend_from_slice(&o_cur);
    let f_out: [Def<'k, RegF32>; F_TOT] = f_out_vec
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;
    Ok(([nc_s, nc_p, np_s, np_p, nkp], f_out))
}

struct VTransposeArgs<'k> {
    v_smem: Def<'k, Reg32>,
    vt_base: Def<'k, Reg32>,
    gwarp: Def<'k, Reg32>,
    lane_lo16: Def<'k, Reg32>,
    src_col_lane: Def<'k, Reg32>,
    dst_row_lane: Def<'k, Reg32>,
    dst_col_lane: Def<'k, Reg32>,
    sw: SwizzleKind,
}

/// Cooperative warp-parallel in-SMEM transpose of `V[0..64, 0..D]` (`Xor128B`,
/// stored as 1 or 2 `64x64` halves) into `V_T[0..D, 0..64]` (`Xor128B`, `128B`
/// row stride) using `ldmatrix_x4_b16(trans=false)` + `stmatrix_x4_b16(trans=true)`.
fn emit_v_transpose_smem<'k>(
    k: &mut Kernel<'k>,
    cfg: FlashGqaSm90aCfg,
    a: VTransposeArgs<'k>,
) -> Result<()> {
    let total_warps = 4 * cfg.n_wgs;
    let total_strips = cfg.head_dim / 16; // 4 for D=64, 8 for D=128
    assert!(total_strips.is_multiple_of(total_warps));
    let strips_per_warp = total_strips / total_warps; // 1 or 2

    let (t0_r, t1_r, t2_r, t3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
    let src_row_r = k.r()?;
    let src_col_r = k.r()?;
    let src_addr_r = k.r()?;
    let dst_row_r = k.r()?;
    let dst_col_r = k.r()?;
    let dst_addr_r = k.r()?;
    let strip_r = k.r()?;
    let d0_r = k.r()?;
    let half_idx_r = k.r()?;
    let d_in_half_r = k.r()?;
    let v_half_r = k.r()?;
    let d_in_half_b_r = k.r()?;

    for sp in 0..strips_per_warp {
        let strip = if strips_per_warp == 1 {
            a.gwarp
        } else {
            let t = k.mul_lo_u32(strip_r, a.gwarp, strips_per_warp)?;
            if sp == 0 {
                t
            } else {
                k.add_u32(strip_r, t, sp)?
            }
        };
        let d0 = k.shl_b32(d0_r, strip, 4)?;
        let half_idx = k.shr_u32(half_idx_r, strip, 2)?;
        let d_in_half_strip = k.and_b32(d_in_half_r, strip, 3)?;
        let d_in_half_bytes = k.shl_b32(d_in_half_b_r, d_in_half_strip, 5)?;
        let v_half_base = k.mad_lo_u32(v_half_r, half_idx, 8192, a.v_smem)?;
        let src_col_base = k.add_u32(src_col_r, d_in_half_bytes, a.src_col_lane)?;
        let dst_row_base = k.add_u32(dst_row_r, d0, a.dst_row_lane)?;

        for j_tile in 0..4u32 {
            let src_row = if j_tile == 0 {
                a.lane_lo16
            } else {
                k.add_u32(src_row_r, a.lane_lo16, 16 * j_tile)?
            };
            let src_addr =
                k.swizzled_smem_addr(src_addr_r, v_half_base, src_row, src_col_base, 128, a.sw)?;
            let vals = k.ldmatrix_x4_b16([t0_r, t1_r, t2_r, t3_r], src_addr, false)?;

            let dst_col = if j_tile == 0 {
                a.dst_col_lane
            } else {
                k.add_u32(dst_col_r, a.dst_col_lane, 32 * j_tile)?
            };
            let dst_addr =
                k.swizzled_smem_addr(dst_addr_r, a.vt_base, dst_row_base, dst_col, 128, a.sw)?;
            k.stmatrix_x4_b16(dst_addr, vals, true)?;
        }
    }
    Ok(())
}
