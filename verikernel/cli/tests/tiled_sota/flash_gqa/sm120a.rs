//! Blackwell `sm_120a` (and Hopper `sm_90a` warp-level) Two-Stage `ldmatrix + mma.sync`
//! Causal GQA (`Br = 64` = 4 warps x 16 rows, `Bc = 32`, `D = 64 | 128`, `stages = 2 | 3`
//! `MbarrierRing` with KV prologue prefetch and on-the-fly `ldmatrix.x4.trans` for `V`).

use verikernel::{
    CmpOp, Constant, Def, DimExpr, Kernel, LaunchConfig, MbarrierRing, Reg32, RegF32, Result,
    Source, SpecialReg, Submission, SwizzleKind, TargetArch, build,
};
use verimath::{Axis, CoreDy, Storage, Tensor};

use super::super::{align_up, bounded_contract, online_gqa_4d_causal, swizzle_align, sym_range};
use super::sm90a::FlashGqaFault;

const INV_SQRT_128: u32 = 0x3db5_04f3;
const INV_SQRT_64: u32 = 0x3e00_0000;
const INV_LOG2: u32 = 0x3fb8_aa3b;
const NEG_16: u32 = 0xc180_0000;

#[derive(Clone, Copy, Debug)]
pub struct FlashGqaSm120aCfg {
    pub name: &'static str,
    pub entry: &'static str,
    pub target: TargetArch,
    pub batch: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub seq_len: u64,
    pub head_dim: u32,
    pub stages: u32,
    pub swap_grid_xy: bool,
    pub maxnreg: Option<u32>,
    pub abs_tol: CoreDy,
    pub fault: FlashGqaFault,
}

impl FlashGqaSm120aCfg {
    /// Blackwell `sm_120a` `[2, 8/2, 512, 128]` (`Br=64` 4 warps, `Bc=32`, `stages=2`).
    pub fn d128_s512() -> Self {
        Self {
            name: "flash_gqa_sm120a_d128_s512",
            entry: "flash_gqa_sm120a_d128_s512",
            target: TargetArch::Sm120a,
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_len: 512,
            head_dim: 128,
            stages: 2,
            swap_grid_xy: false,
            maxnreg: Some(168),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// Blackwell `sm_120a` `[2, 8/2, 512, 64]` (`Br=64`, `Bc=32`, `D=64`, `stages=2`).
    pub fn d64_s512() -> Self {
        Self {
            name: "flash_gqa_sm120a_d64_s512",
            entry: "flash_gqa_sm120a_d64_s512",
            target: TargetArch::Sm120a,
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_len: 512,
            head_dim: 64,
            stages: 2,
            swap_grid_xy: false,
            maxnreg: Some(128),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// Blackwell `sm_120a` hero shape `[2, 32/8, 4096, 128]` (`Br=64`, `Bc=32`, `stages=3`).
    pub fn d128_s4096_h32() -> Self {
        Self {
            name: "flash_gqa_sm120a_d128_s4096_h32",
            entry: "flash_gqa_sm120a_d128_s4096_h32",
            target: TargetArch::Sm120a,
            batch: 2,
            heads: 32,
            kv_heads: 8,
            seq_len: 4096,
            head_dim: 128,
            stages: 3,
            swap_grid_xy: false,
            maxnreg: Some(168),
            abs_tol: CoreDy { m: 1, e: -4 },
            fault: FlashGqaFault::None,
        }
    }

    /// Same warp-MMA two-stage kernel compiled for `sm_90a` so we can directly
    /// H20-silicon-verify the exact `ldmatrix.x4.trans` Stage-2 data path!
    pub fn sm90a_parity_check() -> Self {
        let mut cfg = Self::d128_s512();
        cfg.name = "flash_gqa_mma_sm90a_d128_s512";
        cfg.entry = "flash_gqa_mma_sm90a_d128_s512";
        cfg.target = TargetArch::Sm90a;
        cfg
    }

    pub fn grid_dims(self) -> [u64; 3] {
        let q_blocks = self.seq_len / 64;
        let h = u64::from(self.heads);
        if self.swap_grid_xy {
            [h, q_blocks, self.batch]
        } else {
            [q_blocks, h, self.batch]
        }
    }
}

pub fn build_flash_gqa_sm120a(cfg: FlashGqaSm120aCfg) -> Submission {
    match cfg.head_dim {
        64 => build_flash_gqa_sm120a_d::<32>(cfg),
        128 => build_flash_gqa_sm120a_d::<64>(cfg),
        other => panic!("unsupported head_dim {other} (expected 64 or 128)"),
    }
}

fn build_flash_gqa_sm120a_d<const O_REGS: usize>(cfg: FlashGqaSm120aCfg) -> Submission {
    assert!(cfg.stages >= 2);
    assert!(cfg.heads.is_multiple_of(cfg.kv_heads));
    let per_group = cfg.heads / cfg.kv_heads;
    assert!(per_group.is_power_of_two());
    let g_shift = per_group.trailing_zeros();

    let br = 64u32;
    let bc = 32u32;
    let d_halves = cfg.head_dim / 64;
    let sw = SwizzleKind::Xor128B;
    let sw_al = swizzle_align(sw);

    let q_bytes = br * cfg.head_dim * 2;
    let kv_tile_bytes = bc * cfg.head_dim * 2;
    let slot_stride = align_up(2 * kv_tile_bytes, sw_al);
    let kv_ring_off = align_up(q_bytes, sw_al);
    let arena_bytes = kv_ring_off + cfg.stages * slot_stride;

    let grid = cfg.grid_dims();
    let mut launch = LaunchConfig::new(
        cfg.entry,
        cfg.target,
        [
            DimExpr::Const { val: grid[0] },
            DimExpr::Const { val: grid[1] },
            DimExpr::Const { val: grid[2] },
        ],
        [128, 1, 1],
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
    .expect("freeze flash_gqa_sm120a");

    build(&op, launch, |k, op| {
        let p = *op.ports();
        let map_q = k.tensor_map(p.q, [64, 64, 1, 1], [1, 1, 1, 1], sw, true)?;
        let map_k = k.tensor_map(p.k, [64, 32, 1, 1], [1, 1, 1, 1], sw, true)?;
        let map_v = k.tensor_map(p.v, [64, 32, 1, 1], [1, 1, 1, 1], sw, true)?;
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
        let q_cta_row0_r = k.r()?;
        let q_cta_row0 = k.mul_lo_u32(q_cta_row0_r, cta_q, br)?;
        let kv_limit_r = k.r()?;
        let kv_limit = k.add_u32(kv_limit_r, q_cta_row0, br)?;

        let warp_r = k.r()?;
        let warp = k.shr_u32(warp_r, tid, 5)?;

        let is_leader_p = k.pred()?;
        let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, tid, 0)?;
        k.if_then(is_leader, |k| {
            k.mbarrier_init(q_bar, 1)?;
            ring.init(k, 1, 128)
        })?;
        k.bar_sync()?;

        let arena_base_r = k.r()?;
        let full_base_r = k.r()?;
        let empty_base_r = k.r()?;
        let kv_ring_base_r = k.r()?;
        let arena_base = k.smem_base(arena_base_r, arena)?;
        let full_base = k.smem_base(full_base_r, ring.full_region())?;
        let empty_base = k.smem_base(empty_base_r, ring.empty_region())?;
        let kv_ring_base = k.add_u32(kv_ring_base_r, arena_base, kv_ring_off)?;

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
            k.tma_load_g2s(arena_base, desc_q, [d0, q_cta_row0, head, batch], q_bar)?;
            if let Some(d64) = d64_opt {
                let q1_r = k.r()?;
                let q1 = k.add_u32(q1_r, arena_base, 8192)?;
                k.tma_load_g2s(q1, desc_q, [d64, q_cta_row0, head, batch], q_bar)?;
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
                        let k1 = k.add_u32(h1_r, k_smem, 4096)?;
                        k.tma_load_g2s(k1, desc_k, [d64, kv_j, kv_head, batch], f_bar)?;
                        let v1 = k.add_u32(h1_r, v_smem, 4096)?;
                        k.tma_load_g2s(v1, desc_v, [d64, kv_j, kv_head, batch], f_bar)?;
                    }
                    k.mbarrier_arrive_expect_tx(f_bar, kv_tx_bytes)
                })?;
            }
            Ok(())
        })?;

        let q_wp = k.pred()?;
        k.mbarrier_wait_parity(q_wp, q_bar, 0u32)?;

        // Per-lane geometry for `ldmatrix.x4` (`non-trans` and `.trans`) and `mma.sync`.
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
        let row0_glob = k.add_u32(row0_glob_r, q_cta_row0, row0_loc)?;
        let row1_glob = k.add_u32(row1_glob_r, row0_glob, 8)?;

        let lane_lo16_r = k.r()?;
        let lane_hi16_r = k.r()?;
        let lane_col_r = k.r()?;
        let warp_row_r = k.r()?;
        let lane_lo16 = k.and_b32(lane_lo16_r, lane, 15)?;
        let lane_hi16 = k.shr_u32(lane_hi16_r, lane, 4)?;
        let lane_col_b = k.shl_b32(lane_col_r, lane_hi16, 4)?;
        let warp_row = k.mad_lo_u32(warp_row_r, warp, 16, lane_lo16)?;

        // For `ldmatrix.x4.trans` on `V[j0..j0+16, d0..d0+16]` (`row_bytes = 128`):
        // Remember `matrix_coord(trans=true, lane, i, h) = (8*i + t, g)` where
        // `t = 2*(lane%4) + h` (`k % 8`), `g = lane/4` (`col` in `0..8`)!
        // We want `b_slot(k, col) = (4*col + (k%8)/2, k/8, k%2)` ->
        //   - for `np_even` (`d0..d0+8`): `b_r2 = [r[0], r[1]]` where `i=0 -> k=0..8, col=0..8`, `i=1 -> k=8..16, col=0..8`!
        //   - for `np_odd` (`d0+8..d0+16`): `b_r2 = [r[2], r[3]]` where `i=2 -> k=0..8, col=8..16`, `i=3 -> k=8..16, col=8..16`!
        // Therefore provider `p in 0..32` supplies:
        //   - `p = 0..16`: row `j0 + p`, col `d0` (`+0B`)
        //   - `p = 16..32`: row `j0 + (p - 16)`, col `d0 + 8` (`+16B`)
        // WHICH IS THE EXACT SAME `lane_lo16` and `lane_col_b` AS `ldmatrix.x4(trans=false)`!!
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
        let mut floats_init: Vec<Def<'_, RegF32>> = Vec::with_capacity(4 + O_REGS);
        floats_init.push(k.mov_f32(m0_r, NEG_16)?);
        floats_init.push(k.mov_f32(m1_r, NEG_16)?);
        floats_init.push(k.mov_f32(l0_r, 0u32)?);
        floats_init.push(k.mov_f32(l1_r, 0u32)?);
        for _ in 0..O_REGS {
            let r = k.f32()?;
            floats_init.push(k.mov_f32(r, 0u32)?);
        }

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
                    emit_mma_kv_step::<32, 36>(
                        k,
                        cfg,
                        MmaKvCtx {
                            desc_k,
                            desc_v,
                            ring,
                            full_base,
                            empty_base,
                            q_smem: arena_base,
                            kv_ring_base,
                            kv_limit,
                            kv_head,
                            batch,
                            is_leader,
                            row0_glob,
                            row1_glob,
                            pair,
                            warp_row,
                            lane_lo16,
                            lane_col_b,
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
                    emit_mma_kv_step::<64, 68>(
                        k,
                        cfg,
                        MmaKvCtx {
                            desc_k,
                            desc_v,
                            ring,
                            full_base,
                            empty_base,
                            q_smem: arena_base,
                            kv_ring_base,
                            kv_limit,
                            kv_head,
                            batch,
                            is_leader,
                            row0_glob,
                            row1_glob,
                            pair,
                            warp_row,
                            lane_lo16,
                            lane_col_b,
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

        let inv0_r = k.f32()?;
        let inv1_r = k.f32()?;
        let inv0 = k.rcp_approx_ftz_f32(inv0_r, final_l0)?;
        let inv1 = k.rcp_approx_ftz_f32(inv1_r, final_l1)?;
        let mut o_norm = Vec::with_capacity(O_REGS);
        for (i, &oi) in final_o.iter().enumerate() {
            let inv = if (i % 4) < 2 { inv0 } else { inv1 };
            o_norm.push(k.mul_rn_f32(oi.reg(), oi, inv)?);
        }

        k.bar_sync()?;
        let (v0_r, v1_r, v2_r, v3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let blk_r = k.r()?;
        let col_r = k.r()?;
        let st_addr_r = k.r()?;
        for dh in 0..d_halves {
            let blk_base = if dh == 0 {
                arena_base
            } else {
                k.add_u32(blk_r, arena_base, dh * 8192)?
            };
            for chunk in 0..4u32 {
                let bi = ((dh * 4 + chunk) * 8) as usize;
                let v0 = k.cvt_rn_bf16x2_f32(v0_r, o_norm[bi + 1], o_norm[bi])?;
                let v1 = k.cvt_rn_bf16x2_f32(v1_r, o_norm[bi + 3], o_norm[bi + 2])?;
                let v2 = k.cvt_rn_bf16x2_f32(v2_r, o_norm[bi + 5], o_norm[bi + 4])?;
                let v3 = k.cvt_rn_bf16x2_f32(v3_r, o_norm[bi + 7], o_norm[bi + 6])?;
                let col_b = if chunk == 0 {
                    lane_col_b
                } else {
                    k.add_u32(col_r, lane_col_b, chunk * 32)?
                };
                let st_addr =
                    k.swizzled_smem_addr(st_addr_r, blk_base, warp_row, col_b, 128, sw)?;
                k.stmatrix_x4_b16(st_addr, [v0, v1, v2, v3], false)?;
            }
        }
        k.fence_proxy_async_shared_cta()?;
        k.bar_sync()?;
        k.if_then(is_leader, |k| {
            k.tma_store_s2g(desc_o, [d0, q_cta_row0, head, batch], arena_base)?;
            if let Some(d64) = d64_opt {
                let s1_r = k.r()?;
                let s1 = k.add_u32(s1_r, arena_base, 8192)?;
                k.tma_store_s2g(desc_o, [d64, q_cta_row0, head, batch], s1)?;
            }
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        })
    })
    .expect("build flash_gqa_sm120a")
}

struct MmaKvCtx<'k> {
    desc_k: verikernel::TensorDescriptor<'k, 4>,
    desc_v: verikernel::TensorDescriptor<'k, 4>,
    ring: MbarrierRing<'k>,
    full_base: Def<'k, Reg32>,
    empty_base: Def<'k, Reg32>,
    q_smem: Def<'k, Reg32>,
    kv_ring_base: Def<'k, Reg32>,
    kv_limit: Def<'k, Reg32>,
    kv_head: Def<'k, Reg32>,
    batch: Def<'k, Reg32>,
    is_leader: Def<'k, verikernel::Pred>,
    row0_glob: Def<'k, Reg32>,
    row1_glob: Def<'k, Reg32>,
    pair: Def<'k, Reg32>,
    warp_row: Def<'k, Reg32>,
    lane_lo16: Def<'k, Reg32>,
    lane_col_b: Def<'k, Reg32>,
    d0: Def<'k, Reg32>,
    d64_opt: Option<Def<'k, Reg32>>,
    slot_stride: u32,
    kv_tile_bytes: u32,
    kv_tx_bytes: u32,
    sw: SwizzleKind,
}

fn emit_mma_kv_step<'k, const O_REGS: usize, const F_TOT: usize>(
    k: &mut Kernel<'k>,
    cfg: FlashGqaSm120aCfg,
    c: MmaKvCtx<'k>,
    kv_j: Def<'k, Reg32>,
    u_st: [Def<'k, Reg32>; 5],
    f_st: [Def<'k, RegF32>; F_TOT],
) -> Result<([Def<'k, Reg32>; 5], [Def<'k, RegF32>; F_TOT])> {
    let [c_slot, c_par, p_slot, p_par, k_prod] = u_st;
    let (m0_prev, m1_prev, l0_prev, l1_prev) = (f_st[0], f_st[1], f_st[2], f_st[3]);
    let d_halves = cfg.head_dim / 64;

    // 1. Prefetch next KV tile if `k_prod < kv_limit`.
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
                let pk1 = k.add_u32(h1_r, pk, 4096)?;
                k.tma_load_g2s(pk1, c.desc_k, [d64, k_prod, c.kv_head, c.batch], pf)?;
                let pv1 = k.add_u32(h1_r, pv, 4096)?;
                k.tma_load_g2s(pv1, c.desc_v, [d64, k_prod, c.kv_head, c.batch], pf)?;
            }
            k.mbarrier_arrive_expect_tx(pf, c.kv_tx_bytes)
        })
    })?;

    // 2. Wait for current KV slot.
    let (cf, ce) = c.ring.slot_barriers(k, c.full_base, c.empty_base, c_slot)?;
    let wf = k.pred()?;
    k.mbarrier_wait_parity(wf, cf, c_par)?;

    let ck_r = k.r()?;
    let cv_r = k.r()?;
    let ck = k.mad_lo_u32(ck_r, c_slot, c.slot_stride, c.kv_ring_base)?;
    let cv = k.add_u32(cv_r, ck, c.kv_tile_bytes)?;

    // 3. Stage 1: `S[16 x 32] = Q_warp[16 x D] * K[32 x D]^T` (`4` n-panels of 8 = `16` F32 regs).
    let mut s_cur = Vec::with_capacity(16);
    for _ in 0..16 {
        let r = k.f32()?;
        s_cur.push(k.mov_f32(r, 0u32)?);
    }

    let (a0_r, a1_r, a2_r, a3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
    let (b0_r, b1_r, b2_r, b3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
    let q_h_r = k.r()?;
    let k_h_r = k.r()?;
    let row_r = k.r()?;
    let col_r = k.r()?;
    let addr_r = k.r()?;

    for dh in 0..d_halves {
        let q_h = if dh == 0 {
            c.q_smem
        } else {
            k.add_u32(q_h_r, c.q_smem, dh * 8192)?
        };
        let k_h = if dh == 0 {
            ck
        } else {
            k.add_u32(k_h_r, ck, dh * 4096)?
        };
        for ks in 0..4u32 {
            let col_k = if ks == 0 {
                c.lane_col_b
            } else {
                k.add_u32(col_r, c.lane_col_b, ks * 32)?
            };
            let qa = k.swizzled_smem_addr(addr_r, q_h, c.warp_row, col_k, 128, c.sw)?;
            let a_frag = k.ldmatrix_x4_b16([a0_r, a1_r, a2_r, a3_r], qa, false)?;
            for bp in 0..2u32 {
                let r_k = if bp == 0 {
                    c.lane_lo16
                } else {
                    k.add_u32(row_r, c.lane_lo16, 16 * bp)?
                };
                let ka = k.swizzled_smem_addr(addr_r, k_h, r_k, col_k, 128, c.sw)?;
                let b_frag = k.ldmatrix_x4_b16([b0_r, b1_r, b2_r, b3_r], ka, false)?;
                for sub in 0..2usize {
                    let np = (2 * bp as usize) + sub;
                    let base = 4 * np;
                    let dst = [
                        s_cur[base].reg(),
                        s_cur[base + 1].reg(),
                        s_cur[base + 2].reg(),
                        s_cur[base + 3].reg(),
                    ];
                    let c_in = [
                        s_cur[base],
                        s_cur[base + 1],
                        s_cur[base + 2],
                        s_cur[base + 3],
                    ];
                    let b_pair = if sub == 0 {
                        [b_frag[0], b_frag[2]]
                    } else {
                        [b_frag[1], b_frag[3]]
                    };
                    let out = k.mma_sync_bf16_m16n8k16(dst, a_frag, b_pair, c_in)?;
                    s_cur[base..base + 4].copy_from_slice(&out);
                }
            }
        }
    }

    // 4. Online Softmax + Causal Mask + BF16 pack (`S[0..16]` -> `P_bf16[0..8]`).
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

    let apply_mask = cfg.fault != FlashGqaFault::OmitCausalMask;
    let col_base_r = k.r()?;
    let col_base = k.add_u32(col_base_r, kv_j, c.pair)?;
    let mp_r = k.pred()?;
    let mut s_eff = Vec::with_capacity(16);
    for (i, &sv) in s_cur.iter().enumerate() {
        let sc = k.mul_rn_f32(sv.reg(), sv, inv_sqrt)?;
        if apply_mask {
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
            s_eff.push(k.selp_f32(sc.reg(), NEG_16, sc, mp)?);
        } else {
            s_eff.push(sc);
        }
    }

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
    let shfl_r = k.f32()?;
    let m0_s1 = k.shfl_bfly_f32(shfl_r, m0_loc, 1)?;
    let m0_t1 = k.max_f32(m0_loc_r, m0_loc, m0_s1)?;
    let m0_s2 = k.shfl_bfly_f32(shfl_r, m0_t1, 2)?;
    let m0_tile = k.max_f32(m0_loc_r, m0_t1, m0_s2)?;

    let m1_s1 = k.shfl_bfly_f32(shfl_r, m1_loc, 1)?;
    let m1_t1 = k.max_f32(m1_loc_r, m1_loc, m1_s1)?;
    let m1_s2 = k.shfl_bfly_f32(shfl_r, m1_t1, 2)?;
    let m1_tile = k.max_f32(m1_loc_r, m1_t1, m1_s2)?;

    let m0_tmp = k.max_f32(m0_loc_r, m0_prev, m0_tile)?;
    let m1_tmp = k.max_f32(m1_loc_r, m1_prev, m1_tile)?;

    let a0_f_r = k.f32()?;
    let a1_f_r = k.f32()?;
    let d0_m = k.sub_rn_f32(a0_f_r, m0_prev, m0_tmp)?;
    let d0_l = k.mul_rn_f32(a0_f_r, d0_m, inv_log2)?;
    let alpha0 = k.ex2_approx_ftz_f32(a0_f_r, d0_l)?;

    let d1_m = k.sub_rn_f32(a1_f_r, m1_prev, m1_tmp)?;
    let d1_l = k.mul_rn_f32(a1_f_r, d1_m, inv_log2)?;
    let alpha1 = k.ex2_approx_ftz_f32(a1_f_r, d1_l)?;

    let m0_new = k.mov_f32(m0_prev.reg(), m0_tmp)?;
    let m1_new = k.mov_f32(m1_prev.reg(), m1_tmp)?;

    let l0_scaled = k.mul_rn_f32(l0_prev.reg(), l0_prev, alpha0)?;
    let l1_scaled = k.mul_rn_f32(l1_prev.reg(), l1_prev, alpha1)?;

    let mut o_cur: Vec<Def<'k, RegF32>> = Vec::with_capacity(O_REGS);
    for oi in 0..O_REGS {
        let cur_o = f_st[4 + oi];
        if cfg.fault == FlashGqaFault::MissingRescale {
            o_cur.push(cur_o);
        } else {
            let alpha = if (oi % 4) < 2 { alpha0 } else { alpha1 };
            o_cur.push(k.mul_rn_f32(cur_o.reg(), cur_o, alpha)?);
        }
    }

    let l0_loc_r = k.f32()?;
    let l1_loc_r = k.f32()?;
    let mut l0_loc = k.mov_f32(l0_loc_r, 0u32)?;
    let mut l1_loc = k.mov_f32(l1_loc_r, 0u32)?;
    let mut p_f32 = Vec::with_capacity(16);
    for (i, &sv) in s_eff.iter().enumerate() {
        let m_new_row = if (i % 4) < 2 { m0_new } else { m1_new };
        let diff = k.sub_rn_f32(sv.reg(), sv, m_new_row)?;
        let scaled = k.mul_rn_f32(sv.reg(), diff, inv_log2)?;
        let ex = k.ex2_approx_ftz_f32(sv.reg(), scaled)?;
        let pv = if apply_mask {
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
            k.selp_f32(sv.reg(), 0u32, ex, mp)?
        } else {
            ex
        };
        if (i % 4) < 2 {
            l0_loc = k.add_rn_f32(l0_loc_r, l0_loc, pv)?;
        } else {
            l1_loc = k.add_rn_f32(l1_loc_r, l1_loc, pv)?;
        }
        p_f32.push(pv);
    }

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

    // Pack `P[0..16]` -> `8` BF16x2 `Reg32` words (`2` k-blocks of `a_r4`).
    let mut p_bf16 = Vec::with_capacity(8);
    for r in 0..8usize {
        let pr = k.r()?;
        p_bf16.push(k.cvt_rn_bf16x2_f32(pr, p_f32[2 * r + 1], p_f32[2 * r])?);
    }

    // 5. Stage 2: `O[16 x D] += P_bf16[16 x 32] * V[32 x D]` via `ldmatrix.x4.trans` + `mma.sync`.
    for dh in 0..d_halves {
        let v_h = if dh == 0 {
            cv
        } else {
            k.add_u32(k_h_r, cv, dh * 4096)?
        };
        for k_blk in 0..2u32 {
            let r_v = if k_blk == 0 {
                c.lane_lo16
            } else {
                k.add_u32(row_r, c.lane_lo16, 16 * k_blk)?
            };
            let p_base = (4 * k_blk) as usize;
            let a_frag = [
                p_bf16[p_base],
                p_bf16[p_base + 1],
                p_bf16[p_base + 2],
                p_bf16[p_base + 3],
            ];
            for dp in 0..4u32 {
                let col_v = if dp == 0 {
                    c.lane_col_b
                } else {
                    k.add_u32(col_r, c.lane_col_b, dp * 32)?
                };
                let va = k.swizzled_smem_addr(addr_r, v_h, r_v, col_v, 128, c.sw)?;
                let b_frag = k.ldmatrix_x4_b16([b0_r, b1_r, b2_r, b3_r], va, true)?;
                for sub in 0..2usize {
                    let np = (dh as usize) * 8 + (dp as usize) * 2 + sub;
                    let base = 4 * np;
                    let dst = [
                        o_cur[base].reg(),
                        o_cur[base + 1].reg(),
                        o_cur[base + 2].reg(),
                        o_cur[base + 3].reg(),
                    ];
                    let c_in = [
                        o_cur[base],
                        o_cur[base + 1],
                        o_cur[base + 2],
                        o_cur[base + 3],
                    ];
                    let b_pair = if sub == 0 {
                        [b_frag[0], b_frag[1]]
                    } else {
                        [b_frag[2], b_frag[3]]
                    };
                    let out = k.mma_sync_bf16_m16n8k16(dst, a_frag, b_pair, c_in)?;
                    o_cur[base..base + 4].copy_from_slice(&out);
                }
            }
        }
    }

    if cfg.fault != FlashGqaFault::BadStageBarrier {
        k.mbarrier_arrive(ce)?;
    }

    let (nc_s, nc_p) = c.ring.advance_slot(k, c_slot, c_par)?;
    let (np_s, np_p) = c.ring.advance_slot(k, p_slot, p_par)?;
    let nkp = k.add_u32(k_prod.reg(), k_prod, 32)?;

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
