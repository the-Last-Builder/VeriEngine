//! High-throughput multi-tile / deep-pipeline BF16 GEMM schedules on Hopper
//! `sm_90a` (software-pipelined `stages-1` TMA prologue prefetch `64x128x64` /
//! `64x256x64` and warp-specialized `128x128x64` / `128x256x64` WGMMA with
//! `stmatrix_x4_b16` + `tma_store_s2g` epilogue) and Blackwell `sm_120a`
//! (prefetched `ldmatrix.x4` + `mma.sync.m16n8k16`), authored 100% through
//! native `verimath::#[function]` (`contraction_2d_fold`).

use verikernel::{
    CmpOp, Def, DimExpr, Kernel, LaunchConfig, MbarrierRing, Reg, Reg32, RegF32, Result,
    SpecialReg, Submission, SwizzleKind, TargetArch, WgmmaAcc, build,
};
use verimath::{CoreDy, Storage, Tensor};

use super::flash_gqa::{
    advance_slot_in, gmma_desc_xor128b, init_ring_bars, slot_bars, swizzled_xor128b,
};
use super::{
    ContractionSpecCfg, align_up, bounded_contract, contraction_2d_fold, swizzle_align, sym_range,
};

mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmScheduleKind {
    /// Single-warpgroup (`128` threads) software-pipelined with `stages - 1`
    /// prologue TMA prefetch and `Xor128B` `stmatrix + tma_store_s2g` epilogue.
    SingleWgPrefetch,
    /// Warp-specialized (`384` threads: 1 producer WG + 2 consumer WGs,
    /// `setmaxnreg` `dec 40 / inc 232`) with `Xor128B` `tma_store_s2g` epilogue.
    WarpSpecialized2Cons,
}

#[derive(Clone, Copy, Debug)]
pub struct GemmSotaCfg {
    pub name: &'static str,
    pub entry: &'static str,
    pub kind: GemmScheduleKind,
    pub m_val: u64,
    pub n_val: u64,
    pub k_val: u64,
    pub n_dim: u32,
    pub k_steps: u32,
    pub stages: u32,
    pub base_regs: Option<u32>,
    pub prod_regs: u32,
    pub cons_regs: u32,
    pub abs_tol: CoreDy,
}

impl GemmSotaCfg {
    pub fn sm90a_64x128x64_p3_4096() -> Self {
        Self {
            name: "gemm_sota_sm90a_64x128x64_p3_4096",
            entry: "gemm_sota_sm90a_64x128x64_p3",
            kind: GemmScheduleKind::SingleWgPrefetch,
            m_val: 4096,
            n_val: 4096,
            k_val: 4096,
            n_dim: 128,
            k_steps: 4,
            stages: 3,
            base_regs: Some(128),
            prod_regs: 0,
            cons_regs: 0,
            abs_tol: CoreDy { m: 48, e: 0 },
        }
    }

    pub fn sm90a_64x128x64_p4_4096() -> Self {
        Self {
            name: "gemm_sota_sm90a_64x128x64_p4_4096",
            entry: "gemm_sota_sm90a_64x128x64_p4",
            kind: GemmScheduleKind::SingleWgPrefetch,
            m_val: 4096,
            n_val: 4096,
            k_val: 4096,
            n_dim: 128,
            k_steps: 4,
            stages: 4,
            base_regs: Some(128),
            prod_regs: 0,
            cons_regs: 0,
            abs_tol: CoreDy { m: 48, e: 0 },
        }
    }

    pub fn sm90a_64x256x64_p4_4096() -> Self {
        Self {
            name: "gemm_sota_sm90a_64x256x64_p4_4096",
            entry: "gemm_sota_sm90a_64x256x64_p4",
            kind: GemmScheduleKind::SingleWgPrefetch,
            m_val: 4096,
            n_val: 4096,
            k_val: 4096,
            n_dim: 256,
            k_steps: 4,
            stages: 4,
            base_regs: None,
            prod_regs: 0,
            cons_regs: 0,
            abs_tol: CoreDy { m: 48, e: 0 },
        }
    }

    pub fn sm90a_wg384_128x128x64_s4_4096() -> Self {
        Self {
            name: "gemm_sota_sm90a_wg384_128x128x64_s4_4096",
            entry: "gemm_sota_sm90a_wg384_128x128x64_s4",
            kind: GemmScheduleKind::WarpSpecialized2Cons,
            m_val: 4096,
            n_val: 4096,
            k_val: 4096,
            n_dim: 128,
            k_steps: 4,
            stages: 4,
            base_regs: Some(168),
            prod_regs: 40,
            cons_regs: 232,
            abs_tol: CoreDy { m: 48, e: 0 },
        }
    }

    pub fn sm90a_wg384_128x256x64_s3_4096() -> Self {
        Self {
            name: "gemm_sota_sm90a_wg384_128x256x64_s3_4096",
            entry: "gemm_sota_sm90a_wg384_128x256x64_s3",
            kind: GemmScheduleKind::WarpSpecialized2Cons,
            m_val: 4096,
            n_val: 4096,
            k_val: 4096,
            n_dim: 256,
            k_steps: 4,
            stages: 3,
            base_regs: Some(168),
            prod_regs: 40,
            cons_regs: 232,
            abs_tol: CoreDy { m: 48, e: 0 },
        }
    }

    pub fn tile_m(self) -> u32 {
        match self.kind {
            GemmScheduleKind::SingleWgPrefetch => 64,
            GemmScheduleKind::WarpSpecialized2Cons => 128,
        }
    }

    pub fn tile_k(self) -> u32 {
        16 * self.k_steps
    }

    pub fn block_x(self) -> u32 {
        match self.kind {
            GemmScheduleKind::SingleWgPrefetch => 128,
            GemmScheduleKind::WarpSpecialized2Cons => 384,
        }
    }

    pub fn grid_dims(self) -> [u64; 3] {
        [
            self.n_val / u64::from(self.n_dim),
            self.m_val / u64::from(self.tile_m()),
            1,
        ]
    }
}

pub fn build_gemm_sota(cfg: GemmSotaCfg) -> Submission {
    match cfg.n_dim {
        64 => build_gemm_sota_d::<32>(cfg),
        128 => build_gemm_sota_d::<64>(cfg),
        256 => build_gemm_sota_d::<128>(cfg),
        other => panic!("unsupported WGMMA n_dim {other} (expected 64, 128, or 256)"),
    }
}

fn build_gemm_sota_d<const D: usize>(cfg: GemmSotaCfg) -> Submission {
    let tile_m = cfg.tile_m();
    let tile_n = cfg.n_dim;
    let tile_k = cfg.tile_k();
    let sw = SwizzleKind::Xor128B;
    let sw_al = swizzle_align(sw);
    let a_bytes = tile_m * tile_k * 2;
    let b_bytes = tile_n * tile_k * 2;
    let b_off = align_up(a_bytes, sw_al);
    let slot_stride = align_up(b_off + b_bytes, sw_al);
    let pipe_bytes = cfg.stages * slot_stride;
    // Epilogue staging: `tile_n / 64` blocks of `tile_m x 64` BF16 (`Xor128B`).
    let epi_off = align_up(pipe_bytes, sw_al);
    let epi_blk_bytes = tile_m * 64 * 2;
    let epi_bytes = (tile_n / 64) * epi_blk_bytes;
    let arena_bytes = epi_off + epi_bytes;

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
    if let Some(regs) = cfg.base_regs {
        launch = launch.with_maxnreg(regs);
    }

    let mut spec = ContractionSpecCfg::standard_2d(cfg.m_val, cfg.n_val, cfg.k_val, Storage::Bf16);
    spec.abs_tol = cfg.abs_tol;
    let rng = sym_range(spec.input_bound);
    let op = contraction_2d_fold::freeze(
        contraction_2d_fold::Tensors {
            a: Tensor::bf16_axes([spec.m, spec.k]).range(rng),
            b: Tensor::bf16_axes([spec.n, spec.k]).range(rng),
            c: Tensor::with_axes(Storage::Bf16, [spec.m, spec.n]),
        },
        bounded_contract(spec.abs_tol),
    )
    .expect("freeze gemm_sota contraction");

    build(&op, launch, |k, op| {
        let p = *op.ports();
        let map_a = k.tensor_map_2d(p.a, [tile_k, tile_m], sw, true)?;
        let map_b = k.tensor_map_2d(p.b, [tile_k, tile_n], sw, true)?;
        let map_c = k.tensor_map_2d(p.c, [64, tile_m], sw, true)?;

        let ring = MbarrierRing::declare(k, cfg.stages)?;
        let epi_bar = k.shared_b8(8)?;
        let arena = k.extern_shared_b8(arena_bytes, sw_al)?;

        let tid_r = k.r()?;
        let sc0 = k.r()?;
        let sc1 = k.r()?;
        let m_base_r = k.r()?;
        let n_base_r = k.r()?;
        let tid = k.read_special(tid_r, SpecialReg::TidX)?;
        let cta_n = k.read_special(sc0, SpecialReg::CtaIdX)?;
        let cta_m = k.read_special(sc1, SpecialReg::CtaIdY)?;
        let m_base = k.mul_lo_u32(m_base_r, cta_m, tile_m)?;
        let n_base = k.mul_lo_u32(n_base_r, cta_n, tile_n)?;

        let arena_base_r = k.r()?;
        let arena_base = k.smem_base(arena_base_r, arena)?;
        let full_base_r = k.r()?;
        let empty_base_r = k.r()?;
        let full_base = k.smem_base(full_base_r, ring.full_region())?;
        let empty_base = k.smem_base(empty_base_r, ring.empty_region())?;

        let cons_threads = match cfg.kind {
            GemmScheduleKind::SingleWgPrefetch => 128u32,
            GemmScheduleKind::WarpSpecialized2Cons => 256u32,
        };
        let is_leader_p = k.pred()?;
        let tmp_p = k.pred()?;
        let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, tid, 0)?;
        k.if_then(is_leader, |k| {
            k.mbarrier_init(epi_bar, cons_threads)?;
            init_ring_bars(k, cfg.stages, sc0, full_base, empty_base, 1, cons_threads)
        })?;
        k.bar_sync()?;

        match cfg.kind {
            GemmScheduleKind::SingleWgPrefetch => emit_single_wg_prefetch::<D>(
                k,
                cfg,
                SingleWgArgs {
                    map_a,
                    map_b,
                    map_c,
                    epi_bar,
                    tid,
                    is_leader,
                    tmp_p,
                    arena_base,
                    full_base,
                    empty_base,
                    m_base,
                    n_base,
                    sc0,
                    sc1,
                    tile_k,
                    b_off,
                    slot_stride,
                    tx_bytes: a_bytes + b_bytes,
                    epi_off,
                    epi_blk_bytes,
                },
            ),
            GemmScheduleKind::WarpSpecialized2Cons => emit_ws2_gemm::<D>(
                k,
                cfg,
                Ws2Args {
                    map_a,
                    map_b,
                    map_c,
                    ring,
                    epi_bar,
                    tid,
                    is_leader,
                    arena_base,
                    m_base,
                    n_base,
                    tile_k,
                    b_off,
                    slot_stride,
                    tx_bytes: a_bytes + b_bytes,
                    epi_off,
                    epi_blk_bytes,
                    sw,
                },
            ),
        }
    })
    .expect("build gemm_sota")
}

struct SingleWgArgs<'k> {
    map_a: verikernel::TensorMap<'k, 2>,
    map_b: verikernel::TensorMap<'k, 2>,
    map_c: verikernel::TensorMap<'k, 2>,
    epi_bar: verikernel::SharedB8<'k>,
    tid: Def<'k, Reg32>,
    is_leader: Def<'k, verikernel::Pred>,
    tmp_p: Reg<'k, verikernel::Pred>,
    arena_base: Def<'k, Reg32>,
    full_base: Def<'k, Reg32>,
    empty_base: Def<'k, Reg32>,
    m_base: Def<'k, Reg32>,
    n_base: Def<'k, Reg32>,
    sc0: Reg<'k, Reg32>,
    sc1: Reg<'k, Reg32>,
    tile_k: u32,
    b_off: u32,
    slot_stride: u32,
    tx_bytes: u32,
    epi_off: u32,
    epi_blk_bytes: u32,
}

fn emit_single_wg_prefetch<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: GemmSotaCfg,
    a: SingleWgArgs<'k>,
) -> Result<()> {
    let desc_a_r = k.rd()?;
    let desc_b_r = k.rd()?;
    let desc_a = k.ld_param_tensor_map(desc_a_r, a.map_a)?;
    let desc_b = k.ld_param_tensor_map(desc_b_r, a.map_b)?;

    let sc2 = k.r()?;
    let sc3 = k.r()?;
    let sc4 = k.r()?;
    let sc5 = k.r()?;

    // Prologue: prefetch `stages - 1` K-tiles into slots `0..stages-1`.
    let prefetch = cfg.stages - 1;
    k.if_then(a.is_leader, |k| {
        for s in 0..prefetch {
            let s_def = k.mov_u32(a.sc0, s)?;
            let (full_bar, _) = slot_bars(k, sc2, sc3, a.full_base, a.empty_base, s_def)?;
            let k_off = k.mov_u32(a.sc1, s * a.tile_k)?;
            let a_smem = k.add_u32(sc4, a.arena_base, s * a.slot_stride)?;
            let b_smem = k.add_u32(sc5, a_smem, a.b_off)?;
            k.tma_load_g2s(a_smem, desc_a, [k_off, a.m_base], full_bar)?;
            k.tma_load_g2s(b_smem, desc_b, [k_off, a.n_base], full_bar)?;
            k.mbarrier_arrive_expect_tx(full_bar, a.tx_bytes)?;
        }
        Ok(())
    })?;

    let k0_r = k.r()?;
    let k_lim_r = k.r()?;
    let c_slot_r = k.r()?;
    let c_par_r = k.r()?;
    let p_slot_r = k.r()?;
    let p_par_r = k.r()?;
    let k_prod_r = k.r()?;
    let k0 = k.mov_u32(k0_r, 0)?;
    let k_lim = k.mov_u32(k_lim_r, cfg.k_val as u32)?;
    let c_slot0 = k.mov_u32(c_slot_r, 0)?;
    let c_par0 = k.mov_u32(c_par_r, 0)?;
    let p_slot0 = k.mov_u32(p_slot_r, prefetch)?;
    let p_par0 = k.mov_u32(p_par_r, 1)?;
    let k_prod0 = k.mov_u32(k_prod_r, prefetch * a.tile_k)?;

    let mut acc_vec: Vec<Def<'k, RegF32>> = Vec::with_capacity(D);
    for _ in 0..D {
        let r = k.f32()?;
        acc_vec.push(k.mov_f32(r, 0u32)?);
    }
    let acc0: [Def<'k, RegF32>; D] = acc_vec
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;

    let (_, ([_, _, _, _, _], exit_acc)) = k.while_lt_u32(
        k0,
        k_lim,
        a.tile_k,
        ([c_slot0, c_par0, p_slot0, p_par0, k_prod0], acc0),
        |k, _iv, ([c_slot, c_par, p_slot, p_par, k_prod], acc)| {
            let lsc0 = k.r()?;
            let lsc1 = k.r()?;
            let lsc2 = k.r()?;
            let lsc3 = k.r()?;
            let lsc4 = k.r()?;
            let loop_p = k.pred()?;
            let da_r = k.rd()?;
            let db_r = k.rd()?;
            let da_s_r = k.rd()?;
            let db_s_r = k.rd()?;

            // Issue next prefetched TMA (`p_slot`) BEFORE waiting on `c_slot`,
            // overlapping TMA descriptor launch with in-flight data.
            let has_more = k.setp_u32(loop_p, CmpOp::Lt, k_prod, k_lim)?;
            k.if_then(a.is_leader, |k| {
                k.if_then(has_more, |k| {
                    let (p_full, p_empty) =
                        slot_bars(k, lsc0, lsc1, a.full_base, a.empty_base, p_slot)?;
                    k.mbarrier_wait_parity(loop_p, p_empty, p_par)?;
                    let pa = k.mad_lo_u32(lsc2, p_slot, a.slot_stride, a.arena_base)?;
                    let pb = k.add_u32(lsc3, pa, a.b_off)?;
                    k.tma_load_g2s(pa, desc_a, [k_prod, a.m_base], p_full)?;
                    k.tma_load_g2s(pb, desc_b, [k_prod, a.n_base], p_full)?;
                    k.mbarrier_arrive_expect_tx(p_full, a.tx_bytes)
                })
            })?;

            // Wait on already-prefetched consumer slot `c_slot` and execute WGMMA.
            let (c_full, c_empty) = slot_bars(k, lsc0, lsc1, a.full_base, a.empty_base, c_slot)?;
            k.mbarrier_wait_parity(loop_p, c_full, c_par)?;

            let ca = k.mad_lo_u32(lsc2, c_slot, a.slot_stride, a.arena_base)?;
            let cb = k.add_u32(lsc3, ca, a.b_off)?;

            let da0 = gmma_desc_xor128b(k, da_r, lsc4, ca)?;
            let db0 = gmma_desc_xor128b(k, db_r, lsc4, cb)?;
            k.wgmma_fence()?;

            let mut cur_acc = acc;
            for ks in 0..cfg.k_steps {
                let (da, db) = if ks == 0 {
                    (da0, db0)
                } else {
                    let delta = 32 * ks;
                    (
                        k.gmma_desc_add_byte_offset(da_s_r, da0, delta)?,
                        k.gmma_desc_add_byte_offset(db_s_r, db0, delta)?,
                    )
                };
                cur_acc =
                    k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(cur_acc), da, db, false, false)?;
            }
            k.wgmma_commit_group()?;
            k.wgmma_wait_group(0)?;
            k.mbarrier_arrive(c_empty)?;

            let (nc_slot, nc_par) =
                advance_slot_in(k, cfg.stages, lsc0, lsc1, loop_p, c_slot, c_par)?;
            let (np_slot, np_par) =
                advance_slot_in(k, cfg.stages, lsc0, lsc1, loop_p, p_slot, p_par)?;
            let nk_prod = k.add_u32(k_prod.reg(), k_prod, a.tile_k)?;
            Ok(([nc_slot, nc_par, np_slot, np_par, nk_prod], cur_acc))
        },
    )?;

    emit_sota_tma_epilogue::<D>(
        k,
        cfg,
        SotaEpiArgs {
            map_c: a.map_c,
            desc_c_r: desc_a_r,
            epi_bar: a.epi_bar,
            tid: a.tid,
            leader_tid: 0,
            tmp_p: a.tmp_p,
            arena_base: a.arena_base,
            m_base: a.m_base,
            n_base: a.n_base,
            wg_m_off: None,
            epi_off: a.epi_off,
            epi_blk_bytes: a.epi_blk_bytes,
            sc: [
                a.sc0, a.sc1, sc2, sc3, sc4, sc5, k0_r, k_lim_r, c_slot_r, c_par_r, p_slot_r,
                p_par_r,
            ],
            exit_acc,
        },
    )
}

struct Ws2Args<'k> {
    map_a: verikernel::TensorMap<'k, 2>,
    map_b: verikernel::TensorMap<'k, 2>,
    map_c: verikernel::TensorMap<'k, 2>,
    ring: MbarrierRing<'k>,
    epi_bar: verikernel::SharedB8<'k>,
    tid: Def<'k, Reg32>,
    is_leader: Def<'k, verikernel::Pred>,
    arena_base: Def<'k, Reg32>,
    m_base: Def<'k, Reg32>,
    n_base: Def<'k, Reg32>,
    tile_k: u32,
    b_off: u32,
    slot_stride: u32,
    tx_bytes: u32,
    epi_off: u32,
    epi_blk_bytes: u32,
    sw: SwizzleKind,
}

fn emit_ws2_gemm<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: GemmSotaCfg,
    a: Ws2Args<'k>,
) -> Result<()> {
    k.warpgroup_specialize(
        a.tid,
        |k| {
            k.setmaxnreg_dec(cfg.prod_regs)?;
            let desc_a_r = k.rd()?;
            let desc_b_r = k.rd()?;
            let desc_a = k.ld_param_tensor_map(desc_a_r, a.map_a)?;
            let desc_b = k.ld_param_tensor_map(desc_b_r, a.map_b)?;

            let k0_r = k.r()?;
            let k_lim_r = k.r()?;
            let k0 = k.mov_u32(k0_r, 0)?;
            let k_lim = k.mov_u32(k_lim_r, cfg.k_val as u32)?;

            let _ =
                a.ring
                    .producer_loop(k, k0, k_lim, a.tile_k, [], |k, iv, slot, full_bar, []| {
                        k.if_then(a.is_leader, |k| {
                            let a_smem_r = k.r()?;
                            let b_smem_r = k.r()?;
                            let a_smem =
                                k.mad_lo_u32(a_smem_r, slot, a.slot_stride, a.arena_base)?;
                            let b_smem = k.add_u32(b_smem_r, a_smem, a.b_off)?;
                            k.tma_load_g2s(a_smem, desc_a, [iv, a.m_base], full_bar)?;
                            k.tma_load_g2s(b_smem, desc_b, [iv, a.n_base], full_bar)?;
                            k.mbarrier_arrive_expect_tx(full_bar, a.tx_bytes)
                        })?;
                        Ok([])
                    })?;
            Ok(())
        },
        |k, wg| {
            k.setmaxnreg_inc(cfg.cons_regs)?;
            let cwg_r = k.r()?;
            let wg_m_off_r = k.r()?;
            let a_wg_off_r = k.r()?;
            let cwg = k.sub_u32(cwg_r, wg, 1)?;
            let wg_m_off = k.shl_b32(wg_m_off_r, cwg, 6)?;
            let a_wg_off = k.mul_lo_u32(a_wg_off_r, cwg, 64 * a.tile_k * 2)?;

            let k0_r = k.r()?;
            let k_lim_r = k.r()?;
            let k0 = k.mov_u32(k0_r, 0)?;
            let k_lim = k.mov_u32(k_lim_r, cfg.k_val as u32)?;

            let mut acc_vec: Vec<Def<'k, RegF32>> = Vec::with_capacity(D);
            for _ in 0..D {
                let r = k.f32()?;
                acc_vec.push(k.mov_f32(r, 0u32)?);
            }
            let acc0: [Def<'k, RegF32>; D] = acc_vec
                .try_into()
                .map_err(|_| verikernel::Error::Capacity)?;

            let (_, exit_acc) = a.ring.consumer_loop(
                k,
                k0,
                k_lim,
                a.tile_k,
                acc0,
                |k, _iv, slot, empty_bar, acc| {
                    let a_slot_r = k.r()?;
                    let a_smem_r = k.r()?;
                    let b_smem_r = k.r()?;
                    let a_slot = k.mad_lo_u32(a_slot_r, slot, a.slot_stride, a.arena_base)?;
                    let a_smem = k.add_u32(a_smem_r, a_slot, a_wg_off)?;
                    let b_smem = k.add_u32(b_smem_r, a_slot, a.b_off)?;

                    let da_r = k.rd()?;
                    let db_r = k.rd()?;
                    let da0 = k.gmma_smem_desc(da_r, a_smem, a.sw)?;
                    let db0 = k.gmma_smem_desc(db_r, b_smem, a.sw)?;
                    k.wgmma_fence()?;

                    let mut cur_acc = acc;
                    let da_s_r = k.rd()?;
                    let db_s_r = k.rd()?;
                    for ks in 0..cfg.k_steps {
                        let (da, db) = if ks == 0 {
                            (da0, db0)
                        } else {
                            let delta = 32 * ks;
                            (
                                k.gmma_desc_add_byte_offset(da_s_r, da0, delta)?,
                                k.gmma_desc_add_byte_offset(db_s_r, db0, delta)?,
                            )
                        };
                        cur_acc = k.wgmma_mma_async_ss_bf16(
                            WgmmaAcc::InPlace(cur_acc),
                            da,
                            db,
                            false,
                            false,
                        )?;
                    }
                    k.wgmma_commit_group()?;
                    k.wgmma_wait_group(0)?;
                    k.mbarrier_arrive(empty_bar)?;
                    Ok(cur_acc)
                },
            )?;

            let desc_c_r = k.rd()?;
            let epi_p = k.pred()?;
            let epi_sc = [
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
            ];
            emit_sota_tma_epilogue::<D>(
                k,
                cfg,
                SotaEpiArgs {
                    map_c: a.map_c,
                    desc_c_r,
                    epi_bar: a.epi_bar,
                    tid: a.tid,
                    leader_tid: 128,
                    tmp_p: epi_p,
                    arena_base: a.arena_base,
                    m_base: a.m_base,
                    n_base: a.n_base,
                    wg_m_off: Some(wg_m_off),
                    epi_off: a.epi_off,
                    epi_blk_bytes: a.epi_blk_bytes,
                    sc: epi_sc,
                    exit_acc,
                },
            )
        },
    )
}

struct SotaEpiArgs<'k, const D: usize> {
    map_c: verikernel::TensorMap<'k, 2>,
    desc_c_r: Reg<'k, verikernel::Reg64>,
    epi_bar: verikernel::SharedB8<'k>,
    tid: Def<'k, Reg32>,
    leader_tid: u32,
    tmp_p: Reg<'k, verikernel::Pred>,
    arena_base: Def<'k, Reg32>,
    m_base: Def<'k, Reg32>,
    n_base: Def<'k, Reg32>,
    wg_m_off: Option<Def<'k, Reg32>>,
    epi_off: u32,
    epi_blk_bytes: u32,
    sc: [Reg<'k, Reg32>; 12],
    exit_acc: [Def<'k, RegF32>; D],
}

/// Multi-64-column `Xor128B` `stmatrix_x4_b16` + `tma_store_s2g` BF16 epilogue
/// supporting arbitrary `n_dim in {64, 128, 256}` and `tile_m in {64, 128}`.
fn emit_sota_tma_epilogue<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: GemmSotaCfg,
    a: SotaEpiArgs<'k, D>,
) -> Result<()> {
    let desc_c = k.ld_param_tensor_map(a.desc_c_r, a.map_c)?;

    let [
        epi_base_r,
        st_row_r,
        lane_col_r,
        v0_r,
        v1_r,
        v2_r,
        v3_r,
        blk_base_r,
        col_r,
        st_addr_r,
        lin_r,
        swz_r,
    ] = a.sc;
    let epi_base = k.add_u32(epi_base_r, a.arena_base, a.epi_off)?;

    let lane = k.read_special(v0_r, SpecialReg::LaneId)?;
    let wg_tid = k.and_b32(v1_r, a.tid, 127)?;
    let warp = k.shr_u32(v1_r, wg_tid, 5)?;
    let lane_lo16 = k.and_b32(v2_r, lane, 15)?;
    let lane_hi16 = k.shr_u32(v3_r, lane, 4)?;
    let warp_row = k.mad_lo_u32(st_row_r, warp, 16, lane_lo16)?;
    let st_row = match a.wg_m_off {
        Some(off) => k.add_u32(st_row_r, off, warp_row)?,
        None => warp_row,
    };
    let lane_col_bytes = k.shl_b32(lane_col_r, lane_hi16, 4)?;

    let n_blks = cfg.n_dim / 64;

    for blk in 0..n_blks {
        let blk_base = if blk == 0 {
            epi_base
        } else {
            k.add_u32(blk_base_r, epi_base, blk * a.epi_blk_bytes)?
        };
        for chunk in 0..4u32 {
            let bi = ((blk * 4 + chunk) * 8) as usize;
            let v0 = k.cvt_rn_bf16x2_f32(v0_r, a.exit_acc[bi + 1], a.exit_acc[bi])?;
            let v1 = k.cvt_rn_bf16x2_f32(v1_r, a.exit_acc[bi + 3], a.exit_acc[bi + 2])?;
            let v2 = k.cvt_rn_bf16x2_f32(v2_r, a.exit_acc[bi + 5], a.exit_acc[bi + 4])?;
            let v3 = k.cvt_rn_bf16x2_f32(v3_r, a.exit_acc[bi + 7], a.exit_acc[bi + 6])?;
            let col_bytes = if chunk == 0 {
                lane_col_bytes
            } else {
                k.add_u32(col_r, lane_col_bytes, chunk * 32)?
            };
            let st_addr =
                swizzled_xor128b(k, st_addr_r, lin_r, swz_r, blk_base, st_row, col_bytes)?;
            k.stmatrix_x4_b16(st_addr, [v0, v1, v2, v3], false)?;
        }
    }

    k.fence_proxy_async_shared_cta()?;
    k.mbarrier_arrive(a.epi_bar)?;
    k.mbarrier_wait_parity(a.tmp_p, a.epi_bar, 0u32)?;

    let cons_leader = k.setp_u32(a.tmp_p, CmpOp::Eq, a.tid, a.leader_tid)?;
    k.if_then(cons_leader, |k| {
        for blk in 0..n_blks {
            let n_coord = if blk == 0 {
                a.n_base
            } else {
                k.add_u32(v0_r, a.n_base, blk * 64)?
            };
            let src_smem = if blk == 0 {
                epi_base
            } else {
                k.add_u32(v1_r, epi_base, blk * a.epi_blk_bytes)?
            };
            k.tma_store_s2g(desc_c, [n_coord, a.m_base], src_smem)?;
        }
        k.bulk_commit_group()?;
        k.bulk_wait_group(0)
    })
}

/// Blackwell `sm_120a` prefetched multi-stage warp-MMA (`32x32x64`, `stages=3`,
/// `ldmatrix.x4` + `mma.sync.m16n8k16`) GEMM schedule.
pub fn build_gemm_sota_sm120a_32x32x64_p3(m_val: u64, n_val: u64, k_val: u64) -> Submission {
    let (tile_m, tile_n, tile_k, stages) = (32u32, 32u32, 64u32, 3u32);
    let sw = SwizzleKind::Xor128B;
    let sw_al = swizzle_align(sw);
    let a_bytes = tile_m * tile_k * 2;
    let b_bytes = tile_n * tile_k * 2;
    let b_off = align_up(a_bytes, sw_al);
    let slot_stride = align_up(b_off + b_bytes, sw_al);
    let arena_bytes = stages * slot_stride;

    let launch = LaunchConfig::new(
        "gemm_sota_sm120a_32x32x64_p3",
        TargetArch::Sm120a,
        [
            DimExpr::Const {
                val: n_val / u64::from(tile_n),
            },
            DimExpr::Const {
                val: m_val / u64::from(tile_m),
            },
            DimExpr::Const { val: 1 },
        ],
        [32, 1, 1],
    )
    .with_dynamic_smem(arena_bytes)
    .with_maxnreg(128);

    let mut spec = ContractionSpecCfg::standard_2d(m_val, n_val, k_val, Storage::Bf16);
    spec.abs_tol = CoreDy { m: 48, e: 0 };
    let rng = sym_range(spec.input_bound);
    let op = contraction_2d_fold::freeze(
        contraction_2d_fold::Tensors {
            a: Tensor::bf16_axes([spec.m, spec.k]).range(rng),
            b: Tensor::bf16_axes([spec.n, spec.k]).range(rng),
            c: Tensor::with_axes(Storage::Bf16, [spec.m, spec.n]),
        },
        bounded_contract(spec.abs_tol),
    )
    .expect("freeze sm120a gemm_sota");

    build(&op, launch, |k, op| {
        let p = *op.ports();
        let out_rd = k.rd()?;
        let out_ptr = k.ld_param_u64(out_rd, p.c)?;
        let map_a = k.tensor_map_2d(p.a, [tile_k, tile_m], sw, true)?;
        let map_b = k.tensor_map_2d(p.b, [tile_k, tile_n], sw, true)?;
        let desc_a_r = k.rd()?;
        let desc_b_r = k.rd()?;
        let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
        let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;

        let ring = MbarrierRing::declare(k, stages)?;
        let arena = k.extern_shared_b8(arena_bytes, sw_al)?;

        let lane_r = k.r()?;
        let sc0 = k.r()?;
        let sc1 = k.r()?;
        let sc2 = k.r()?;
        let sc3 = k.r()?;
        let sc4 = k.r()?;
        let sc5 = k.r()?;
        let sc6 = k.r()?;
        let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
        let cta_n = k.read_special(sc0, SpecialReg::CtaIdX)?;
        let cta_m = k.read_special(sc1, SpecialReg::CtaIdY)?;

        let m_base_r = k.r()?;
        let n_base_r = k.r()?;
        let m_base = k.mul_lo_u32(m_base_r, cta_m, tile_m)?;
        let n_base = k.mul_lo_u32(n_base_r, cta_n, tile_n)?;

        let full_r = k.r()?;
        let empty_r = k.r()?;
        let arena_r = k.r()?;
        let full_base = k.smem_base(full_r, ring.full_region())?;
        let empty_base = k.smem_base(empty_r, ring.empty_region())?;
        let arena_base = k.smem_base(arena_r, arena)?;

        let is_leader_p = k.pred()?;
        let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, lane, 0)?;
        k.if_then(is_leader, |k| {
            init_ring_bars(k, stages, sc0, full_base, empty_base, 1, 32)
        })?;
        k.bar_sync()?;

        let tx_bytes = a_bytes + b_bytes;
        let prefetch = stages - 1;
        k.if_then(is_leader, |k| {
            for s in 0..prefetch {
                let s_def = k.mov_u32(sc0, s)?;
                let (full_bar, _) = slot_bars(k, sc2, sc3, full_base, empty_base, s_def)?;
                let k_off = k.mov_u32(sc1, s * tile_k)?;
                let a_smem = k.add_u32(sc4, arena_base, s * slot_stride)?;
                let b_smem = k.add_u32(sc5, a_smem, b_off)?;
                k.tma_load_g2s(a_smem, desc_a, [k_off, m_base], full_bar)?;
                k.tma_load_g2s(b_smem, desc_b, [k_off, n_base], full_bar)?;
                k.mbarrier_arrive_expect_tx(full_bar, tx_bytes)?;
            }
            Ok(())
        })?;

        let lane_lo16_r = k.r()?;
        let lane_col_r = k.r()?;
        let lane_lo16 = k.and_b32(lane_lo16_r, lane, 15)?;
        let lane_hi16 = k.shr_u32(sc0, lane, 4)?;
        let lane_col_b = k.shl_b32(lane_col_r, lane_hi16, 4)?;

        let k0_r = k.r()?;
        let k_lim_r = k.r()?;
        let c_s_r = k.r()?;
        let c_p_r = k.r()?;
        let p_s_r = k.r()?;
        let p_p_r = k.r()?;
        let kp_r = k.r()?;
        let k0 = k.mov_u32(k0_r, 0)?;
        let k_lim = k.mov_u32(k_lim_r, k_val as u32)?;
        let c_s0 = k.mov_u32(c_s_r, 0)?;
        let c_p0 = k.mov_u32(c_p_r, 0)?;
        let p_s0 = k.mov_u32(p_s_r, prefetch)?;
        let p_p0 = k.mov_u32(p_p_r, 1)?;
        let kp0 = k.mov_u32(kp_r, prefetch * tile_k)?;

        let mut acc_vec: Vec<Def<'_, RegF32>> = Vec::with_capacity(32);
        for _ in 0..32 {
            let r = k.f32()?;
            acc_vec.push(k.mov_f32(r, 0u32)?);
        }
        let acc0: [Def<'_, RegF32>; 32] = acc_vec
            .try_into()
            .map_err(|_| verikernel::Error::Capacity)?;

        let (_, ([_, _, _, _, _], exit_acc)) = k.while_lt_u32(
            k0,
            k_lim,
            tile_k,
            ([c_s0, c_p0, p_s0, p_p0, kp0], acc0),
            |k, _iv, ([c_slot, c_par, p_slot, p_par, k_prod], mut acc)| {
                let lsc0 = k.r()?;
                let lsc1 = k.r()?;
                let lsc2 = k.r()?;
                let lsc3 = k.r()?;
                let lsc4 = k.r()?;
                let lsc5 = k.r()?;
                let lsc6 = k.r()?;
                let lsc7 = k.r()?;
                let loop_p = k.pred()?;
                let a_regs: [[Reg<'_, Reg32>; 4]; 2] = [
                    [k.r()?, k.r()?, k.r()?, k.r()?],
                    [k.r()?, k.r()?, k.r()?, k.r()?],
                ];
                let b_regs: [[Reg<'_, Reg32>; 4]; 2] = [
                    [k.r()?, k.r()?, k.r()?, k.r()?],
                    [k.r()?, k.r()?, k.r()?, k.r()?],
                ];

                let has_more = k.setp_u32(loop_p, CmpOp::Lt, k_prod, k_lim)?;
                k.if_then(is_leader, |k| {
                    k.if_then(has_more, |k| {
                        let (pf, pe) = slot_bars(k, lsc0, lsc1, full_base, empty_base, p_slot)?;
                        k.mbarrier_wait_parity(loop_p, pe, p_par)?;
                        let pa = k.mad_lo_u32(lsc2, p_slot, slot_stride, arena_base)?;
                        let pb = k.add_u32(lsc3, pa, b_off)?;
                        k.tma_load_g2s(pa, desc_a, [k_prod, m_base], pf)?;
                        k.tma_load_g2s(pb, desc_b, [k_prod, n_base], pf)?;
                        k.mbarrier_arrive_expect_tx(pf, tx_bytes)
                    })
                })?;

                let (cf, ce) = slot_bars(k, lsc0, lsc1, full_base, empty_base, c_slot)?;
                k.mbarrier_wait_parity(loop_p, cf, c_par)?;

                let ca = k.mad_lo_u32(lsc2, c_slot, slot_stride, arena_base)?;
                let cb = k.add_u32(lsc3, ca, b_off)?;

                for ks in 0..4u32 {
                    let col_k = if ks == 0 {
                        lane_col_b
                    } else {
                        k.add_u32(lsc4, lane_col_b, ks * 32)?
                    };
                    let mut a_frags = Vec::with_capacity(2);
                    for mp in 0..2u32 {
                        let r_a = if mp == 0 {
                            lane_lo16
                        } else {
                            k.add_u32(lsc5, lane_lo16, 16 * mp)?
                        };
                        let addr = swizzled_xor128b(k, lsc6, lsc7, lsc0, ca, r_a, col_k)?;
                        a_frags.push(k.ldmatrix_x4_b16(a_regs[mp as usize], addr, false)?);
                    }
                    let mut b_frags = Vec::with_capacity(2);
                    for bp in 0..2u32 {
                        let r_b = if bp == 0 {
                            lane_lo16
                        } else {
                            k.add_u32(lsc5, lane_lo16, 16 * bp)?
                        };
                        let addr = swizzled_xor128b(k, lsc6, lsc7, lsc0, cb, r_b, col_k)?;
                        b_frags.push(k.ldmatrix_x4_b16(b_regs[bp as usize], addr, false)?);
                    }
                    for (mp, &a_frag) in a_frags.iter().enumerate().take(2) {
                        for np in 0..4usize {
                            let base = 4 * (mp * 4 + np);
                            let dst = [
                                acc[base].reg(),
                                acc[base + 1].reg(),
                                acc[base + 2].reg(),
                                acc[base + 3].reg(),
                            ];
                            let c_in = [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]];
                            let b_pair = if np % 2 == 0 {
                                [b_frags[np / 2][0], b_frags[np / 2][2]]
                            } else {
                                [b_frags[np / 2][1], b_frags[np / 2][3]]
                            };
                            let out = k.mma_sync_bf16_m16n8k16(dst, a_frag, b_pair, c_in)?;
                            acc[base..base + 4].copy_from_slice(&out);
                        }
                    }
                }
                k.mbarrier_arrive(ce)?;
                let (nc_s, nc_p) = advance_slot_in(k, stages, lsc0, lsc1, loop_p, c_slot, c_par)?;
                let (np_s, np_p) = advance_slot_in(k, stages, lsc0, lsc1, loop_p, p_slot, p_par)?;
                let nkp = k.add_u32(k_prod.reg(), k_prod, tile_k)?;
                Ok(([nc_s, nc_p, np_s, np_p, nkp], acc))
            },
        )?;

        let quad = k.shr_u32(sc0, lane, 2)?;
        let lmod4 = k.and_b32(sc1, lane, 3)?;
        let pair = k.shl_b32(sc1, lmod4, 1)?;
        let row_base = k.add_u32(sc2, m_base, quad)?;
        let col_base = k.add_u32(sc3, n_base, pair)?;
        for mp in 0..2u32 {
            for np in 0..4u32 {
                let base = (4 * (mp * 4 + np)) as usize;
                for i in 0..4usize {
                    let r_off = 16 * mp + 8 * ((i / 2) as u32);
                    let c_off = 8 * np + ((i % 2) as u32);
                    let rr = if r_off == 0 {
                        row_base
                    } else {
                        k.add_u32(sc4, row_base, r_off)?
                    };
                    let cc = if c_off == 0 {
                        col_base
                    } else {
                        k.add_u32(sc5, col_base, c_off)?
                    };
                    let flat = k.mad_lo_u32(sc6, rr, n_val as u32, cc)?;
                    let byte_off = k.mul_wide_u32(desc_a_r, flat, 2)?;
                    let addr = k.add_u64(desc_b_r, out_ptr, byte_off)?;
                    k.st_global_f32_as_bf16(addr, exit_acc[base + i])?;
                }
            }
        }
        Ok(())
    })
    .expect("build sm120a gemm_sota")
}
