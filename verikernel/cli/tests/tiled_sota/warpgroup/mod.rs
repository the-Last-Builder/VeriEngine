//! Hopper `sm_90a` warp-specialized (`warpgroup_specialize` + `setmaxnreg` +
//! `MbarrierRing` + WGMMA + GlobalStore / `stmatrix_x4_b16` + `tma_store_s2g`)
//! production DSL builders, 3-primitive `Hints`, and heterogeneous concurrency
//! negative-twin builders.

use std::cell::Cell;

use verikernel::{
    CmpOp, Def, DimExpr, HintSite, Kernel, LaunchConfig, MbarrierRing, Projection, Reg32, RegF32,
    Result, SpecialReg, Submission, SwizzleKind, TargetArch, WgmmaAcc, build,
};
use verimath::{Axis, CoreDy, Input, Output, Port, Real, Reference, Storage, Tensor};

use super::{
    ContractionSpecCfg, align_up, bounded_contract, contraction_2d_fold, swizzle_align, sym_range,
};

mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpilogueKind {
    /// Direct register-to-global epilogue (`st.global.f32` / `st.global.b16`).
    GlobalStore,
    /// Shared-memory `stmatrix_x4_b16` + consumer-WG `mbarrier` + `tma_store_s2g`.
    TmaStoreS2g,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgFault {
    None,
    /// (N1) Producer calls `setmaxnreg_inc` instead of `setmaxnreg_dec` (register deadlock).
    MissingSetMaxNRegDec,
    /// (N2) CTA post-reallocation register sum exceeds 65,536 (e.g. `128*40 + 256*240 = 66,560`).
    ImbalancedSetMaxNReg,
    /// (N3a) Consumer omits `mbarrier_arrive(empty_bar)` (producer deadlocks on wrap 1).
    MissingArriveEmpty,
    /// (N3b) Consumer omits `mbarrier_wait_parity(full_bar)` (reads in-flight TMA slot).
    MissingWaitFull,
    /// (N4) Advisory `ReadsFrom` lag tampered to `(stride=2, offset=1)` (tests Hint Erasure).
    WrongReadsFromLag,
    /// (N5a) Epilogue `tma_store_s2g` waits only with `bulk_wait_group_read(0)`, omitting global retire.
    EpilogueReadOnlyWaitOnly,
    /// (N5b) Epilogue overwrites staging smem via `stmatrix_x4_b16` before `bulk_wait_group_read(0)`.
    EpilogueOverwriteBeforeReadWait,
    /// (N6) Producer non-leader threads enter `ring.producer_loop` and poll `empty_bar`
    /// while only thread 0 issues TMA + `arrive_expect_tx` (Hopper silicon ABA parity deadlock).
    ProducerNonLeaderAbaDeadlock,
}

#[derive(Clone, Copy, Debug)]
pub struct WarpgroupGemmCfg {
    pub entry: &'static str,
    pub spec: ContractionSpecCfg,
    pub block_x: u32,
    pub base_regs: u32,
    pub prod_regs: u32,
    pub cons_regs: u32,
    pub m_val: u64,
    pub n_val: u64,
    pub k_val: u64,
    pub n_dim: u32,
    pub k_steps: u32,
    pub stages: u32,
    pub swizzle_a: SwizzleKind,
    pub swizzle_b: SwizzleKind,
    pub epilogue: EpilogueKind,
    pub epilogue_swizzle: SwizzleKind,
    pub fault: WgFault,
}

impl WarpgroupGemmCfg {
    /// 256-thread (1 producer WG + 1 consumer WG), 2-stage ring, 10 K-trips
    /// (`5` full generation wraparounds `> 4`), GlobalStore F32 epilogue.
    pub fn wg256_global_2stage() -> Self {
        let mut spec = ContractionSpecCfg::standard_2d(128, 128, 320, Storage::F32);
        spec.abs_tol = CoreDy { m: 4, e: 0 };
        Self {
            entry: "wg_gemm_256_2stage_global",
            spec,
            block_x: 256,
            base_regs: 128,
            prod_regs: 40,
            cons_regs: 216,
            m_val: 128,
            n_val: 128,
            k_val: 320,
            n_dim: 64,
            k_steps: 2,
            stages: 2,
            swizzle_a: SwizzleKind::Xor64B,
            swizzle_b: SwizzleKind::Xor64B,
            epilogue: EpilogueKind::GlobalStore,
            epilogue_swizzle: SwizzleKind::Linear,
            fault: WgFault::None,
        }
    }

    /// 256-thread (1 producer WG + 1 consumer WG), 2-stage ring (`5` wraps `> 4`),
    /// GlobalStore BF16 epilogue (`st_global_f32_as_bf16`).
    pub fn wg256_global_bf16_2stage() -> Self {
        let mut cfg = Self::wg256_global_2stage();
        cfg.entry = "wg_gemm_256_2stage_global_bf16";
        cfg.spec.out_dtype = Storage::Bf16;
        cfg
    }

    /// 384-thread (1 producer WG + 2 consumer WGs), 3-stage ring, 15 K-trips
    /// (`5` full generation wraparounds `> 4`), `128*40 + 256*232 = 64,512 <= 65,536`,
    /// GlobalStore F32 epilogue.
    pub fn wg384_global_3stage() -> Self {
        let mut spec = ContractionSpecCfg::standard_2d(256, 128, 480, Storage::F32);
        spec.abs_tol = CoreDy { m: 6, e: 0 };
        Self {
            entry: "wg_gemm_384_3stage_global",
            spec,
            block_x: 384,
            base_regs: 168,
            prod_regs: 40,
            cons_regs: 232,
            m_val: 256,
            n_val: 128,
            k_val: 480,
            n_dim: 64,
            k_steps: 2,
            stages: 3,
            swizzle_a: SwizzleKind::Xor64B,
            swizzle_b: SwizzleKind::Xor64B,
            epilogue: EpilogueKind::GlobalStore,
            epilogue_swizzle: SwizzleKind::Linear,
            fault: WgFault::None,
        }
    }

    /// 256-thread (1 producer WG + 1 consumer WG), 2-stage ring (`5` wraps `> 4`),
    /// BF16 `stmatrix_x4_b16` + `fence_proxy_async_shared_cta` + consumer `mbarrier`
    /// + `tma_store_s2g` + `bulk_commit_group` + `bulk_wait_group(0)` epilogue.
    pub fn wg256_tma_epilogue_2stage() -> Self {
        let mut cfg = Self::wg256_global_2stage();
        cfg.entry = "wg_gemm_256_2stage_tma_s2g";
        cfg.spec.out_dtype = Storage::Bf16;
        cfg.epilogue = EpilogueKind::TmaStoreS2g;
        cfg.epilogue_swizzle = SwizzleKind::Xor128B;
        cfg
    }

    /// 384-thread (1 producer WG + 2 consumer WGs), 3-stage ring (`5` wraps `> 4`),
    /// `> 48 KiB` dynamic smem (`53,248 B`), BF16 `stmatrix_x4_b16` + `tma_store_s2g` epilogue.
    pub fn wg384_tma_epilogue_3stage() -> Self {
        let mut cfg = Self::wg384_global_3stage();
        cfg.entry = "wg_gemm_384_3stage_tma_s2g";
        cfg.spec.out_dtype = Storage::Bf16;
        cfg.epilogue = EpilogueKind::TmaStoreS2g;
        cfg.epilogue_swizzle = SwizzleKind::Xor128B;
        cfg
    }

    pub fn cons_wgs(self) -> u32 {
        assert!(self.block_x >= 256 && self.block_x.is_multiple_of(128));
        (self.block_x / 128) - 1
    }

    pub fn tile_m(self) -> u32 {
        64 * self.cons_wgs()
    }

    pub fn tile_k(self) -> u32 {
        16 * self.k_steps
    }

    pub fn wraparounds(self) -> u64 {
        let trips = self.k_val / u64::from(self.tile_k());
        trips / u64::from(self.stages)
    }

    pub fn cta_register_sum(self) -> u32 {
        let prod_r = if self.fault == WgFault::MissingSetMaxNRegDec {
            self.cons_regs
        } else {
            self.prod_regs
        };
        let cons_r = if self.fault == WgFault::ImbalancedSetMaxNReg {
            240
        } else {
            self.cons_regs
        };
        128 * prod_r + (self.block_x - 128) * cons_r
    }
}

struct WgLayout {
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    cons_wgs: u32,
    consumer_threads: u32,
    a_bytes: u32,
    b_bytes: u32,
    b_off: u32,
    slot_stride: u32,
    epi_off: u32,
    arena_bytes: u32,
    arena_align: u32,
}

impl WgLayout {
    fn from_cfg(cfg: WarpgroupGemmCfg) -> Self {
        let cons_wgs = cfg.cons_wgs();
        let consumer_threads = cfg.block_x - 128;
        let tile_m = cfg.tile_m();
        let tile_n = cfg.n_dim;
        let tile_k = cfg.tile_k();
        let a_bytes = tile_m * tile_k * 2;
        let b_bytes = tile_n * tile_k * 2;
        let epi_align = match cfg.epilogue {
            EpilogueKind::GlobalStore => 128,
            EpilogueKind::TmaStoreS2g => swizzle_align(cfg.epilogue_swizzle),
        };
        let arena_align = 128u32
            .max(swizzle_align(cfg.swizzle_a))
            .max(swizzle_align(cfg.swizzle_b))
            .max(epi_align);
        let b_off = align_up(a_bytes, swizzle_align(cfg.swizzle_b));
        let slot_stride = align_up(b_off + b_bytes, arena_align);
        let pipe_bytes = cfg.stages * slot_stride;
        let (epi_off, arena_bytes) = match cfg.epilogue {
            EpilogueKind::GlobalStore => (0, pipe_bytes),
            EpilogueKind::TmaStoreS2g => {
                let off = align_up(pipe_bytes, epi_align);
                let epi_bytes = tile_m * tile_n * 2;
                (off, off + epi_bytes)
            }
        };
        Self {
            tile_m,
            tile_n,
            tile_k,
            cons_wgs,
            consumer_threads,
            a_bytes,
            b_bytes,
            b_off,
            slot_stride,
            epi_off,
            arena_bytes,
            arena_align,
        }
    }
}

pub fn build_warpgroup_gemm(cfg: WarpgroupGemmCfg, attach_hints: bool) -> Submission {
    match cfg.n_dim {
        32 => build_warpgroup_gemm_d::<16>(cfg, attach_hints),
        64 => build_warpgroup_gemm_d::<32>(cfg, attach_hints),
        other => panic!("unsupported warpgroup WGMMA n_dim {other} (expected 32 or 64)"),
    }
}

fn build_warpgroup_gemm_d<const D: usize>(cfg: WarpgroupGemmCfg, attach_hints: bool) -> Submission {
    let layout = WgLayout::from_cfg(cfg);
    assert_eq!(cfg.m_val % u64::from(layout.tile_m), 0);
    assert_eq!(cfg.n_val % u64::from(layout.tile_n), 0);
    assert_eq!(cfg.k_val % u64::from(layout.tile_k), 0);

    let grid = [
        DimExpr::Const {
            val: cfg.n_val / u64::from(layout.tile_n),
        },
        DimExpr::Const {
            val: cfg.m_val / u64::from(layout.tile_m),
        },
        DimExpr::Const { val: 1 },
    ];
    let launch = LaunchConfig::new(cfg.entry, TargetArch::Sm90a, grid, [cfg.block_x, 1, 1])
        .with_dynamic_smem(layout.arena_bytes)
        .with_maxnreg(cfg.base_regs);

    let rng = sym_range(cfg.spec.input_bound);
    let contract = bounded_contract(cfg.spec.abs_tol);
    let op = contraction_2d_fold::freeze(
        contraction_2d_fold::Tensors {
            a: Tensor::bf16_axes([Axis::Const(cfg.m_val), Axis::Const(cfg.k_val)]).range(rng),
            b: Tensor::bf16_axes([Axis::Const(cfg.n_val), Axis::Const(cfg.k_val)]).range(rng),
            c: Tensor::with_axes(
                cfg.spec.out_dtype,
                [Axis::Const(cfg.m_val), Axis::Const(cfg.n_val)],
            ),
        },
        contract,
    )
    .expect("freeze 2d contraction spec");

    build(&op, launch, |k, op| {
        let p = *op.ports();
        let c_math = attach_hints.then(|| op.math().c);
        emit_warpgroup_gemm::<D>(k, cfg, layout, p.a, p.b, p.c, c_math)
    })
    .expect("build warpgroup-specialized WGMMA GEMM")
}

fn emit_warpgroup_gemm<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: WarpgroupGemmCfg,
    l: WgLayout,
    a_port: Port<'k, Input, Real, 2>,
    b_port: Port<'k, Input, Real, 2>,
    c_port: Port<'k, Output, Real, 2>,
    c_math: Option<Reference<'k, Real, 2>>,
) -> Result<()> {
    // Kernel-scope declarations (tensor maps and shared regions must be scope 0).
    let map_a = k.tensor_map_2d(a_port, [l.tile_k, l.tile_m], cfg.swizzle_a, true)?;
    let map_b = k.tensor_map_2d(b_port, [l.tile_k, l.tile_n], cfg.swizzle_b, true)?;
    let map_c = if cfg.epilogue == EpilogueKind::TmaStoreS2g {
        Some(k.tensor_map_2d(c_port, [l.tile_n, l.tile_m], cfg.epilogue_swizzle, false)?)
    } else {
        None
    };

    let ring = MbarrierRing::declare(k, cfg.stages)?;
    let epi_bar = if cfg.epilogue == EpilogueKind::TmaStoreS2g {
        Some(k.shared_b8(8)?)
    } else {
        None
    };
    let arena = k.extern_shared_b8(l.arena_bytes, l.arena_align)?;

    // Shared CTA prologue: coordinates, barrier initialization, and CTA sync.
    let tid_r = k.r()?;
    let cta_n_r = k.r()?;
    let cta_m_r = k.r()?;
    let tid = k.read_special(tid_r, SpecialReg::TidX)?;
    let cta_n = k.read_special(cta_n_r, SpecialReg::CtaIdX)?;
    let cta_m = k.read_special(cta_m_r, SpecialReg::CtaIdY)?;

    let m_base_r = k.r()?;
    let n_base_r = k.r()?;
    let m_base = k.mul_lo_u32(m_base_r, cta_m, l.tile_m)?;
    let n_base = k.mul_lo_u32(n_base_r, cta_n, l.tile_n)?;

    let is_leader_p = k.pred()?;
    let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, tid, 0)?;
    k.if_then(is_leader, |k| {
        if let Some(eb) = epi_bar {
            k.mbarrier_init(eb, l.consumer_threads)?;
        }
        ring.init(k, 1, l.consumer_threads)
    })?;
    k.bar_sync()?;

    let arena_base_r = k.r()?;
    let arena_base = k.smem_base(arena_base_r, arena)?;
    let k_lim_r = k.r()?;
    let k_lim = k.mov_u32(k_lim_r, cfg.k_val as u32)?;

    let tx_bytes = l.a_bytes + l.b_bytes;
    let prod_site: Cell<Option<HintSite<'k>>> = Cell::new(None);

    k.warpgroup_specialize(
        tid,
        |k| {
            // Producer warpgroup (WG 0): shed registers first so producer live set fits `prod_regs`,
            // then elect thread 0 to own the entire producer ring loop (avoiding non-leader ABA deadlock).
            if cfg.fault == WgFault::MissingSetMaxNRegDec {
                k.setmaxnreg_inc(cfg.cons_regs)?;
            } else {
                k.setmaxnreg_dec(cfg.prod_regs)?;
            }
            if cfg.fault == WgFault::ProducerNonLeaderAbaDeadlock {
                let desc_a_r = k.rd()?;
                let desc_b_r = k.rd()?;
                let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
                let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;
                let k0_r = k.r()?;
                let k0 = k.mov_u32(k0_r, 0)?;

                let _ =
                    ring.producer_loop(k, k0, k_lim, l.tile_k, [], |k, iv, slot, full_bar, []| {
                        k.if_then(is_leader, |k| {
                            let a_smem_r = k.r()?;
                            let a_smem = k.mad_lo_u32(a_smem_r, slot, l.slot_stride, arena_base)?;
                            let b_smem_r = k.r()?;
                            let b_smem = k.add_u32(b_smem_r, a_smem, l.b_off)?;
                            k.tma_load_g2s(a_smem, desc_a, [iv, m_base], full_bar)?;
                            k.tma_load_g2s(b_smem, desc_b, [iv, n_base], full_bar)?;
                            k.mbarrier_arrive_expect_tx(full_bar, tx_bytes)?;
                            prod_site.set(Some(k.hint_site()?));
                            Ok(())
                        })?;
                        Ok([])
                    })?;
                Ok(())
            } else {
                k.if_then(is_leader, |k| {
                    let desc_a_r = k.rd()?;
                    let desc_b_r = k.rd()?;
                    let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
                    let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;
                    let k0_r = k.r()?;
                    let k0 = k.mov_u32(k0_r, 0)?;

                    let _ = ring.producer_loop(
                        k,
                        k0,
                        k_lim,
                        l.tile_k,
                        [],
                        |k, iv, slot, full_bar, []| {
                            let a_smem_r = k.r()?;
                            let a_smem = k.mad_lo_u32(a_smem_r, slot, l.slot_stride, arena_base)?;
                            let b_smem_r = k.r()?;
                            let b_smem = k.add_u32(b_smem_r, a_smem, l.b_off)?;
                            k.tma_load_g2s(a_smem, desc_a, [iv, m_base], full_bar)?;
                            k.tma_load_g2s(b_smem, desc_b, [iv, n_base], full_bar)?;
                            k.mbarrier_arrive_expect_tx(full_bar, tx_bytes)?;
                            prod_site.set(Some(k.hint_site()?));
                            Ok([])
                        },
                    )?;
                    Ok(())
                })
            }
        },
        |k, wg| {
            // Consumer warpgroup(s) (WG >= 1): acquire expanded register allocation first.
            let cons_regs = if cfg.fault == WgFault::ImbalancedSetMaxNReg {
                240
            } else {
                cfg.cons_regs
            };
            k.setmaxnreg_inc(cons_regs)?;

            let (wg_m_off, wg_m_base, a_wg_off) = if l.cons_wgs > 1 {
                let cwg_r = k.r()?;
                let cwg = k.sub_u32(cwg_r, wg, 1)?;
                let moff_r = k.r()?;
                let moff = k.shl_b32(moff_r, cwg, 6)?;
                let wmb_r = k.r()?;
                let wmb = k.add_u32(wmb_r, m_base, moff)?;
                let aoff_r = k.r()?;
                let aoff = k.mul_lo_u32(aoff_r, cwg, 64 * l.tile_k * 2)?;
                (Some(moff), wmb, Some(aoff))
            } else {
                (None, m_base, None)
            };

            let mut acc_vec: Vec<Def<'k, RegF32>> = Vec::with_capacity(D);
            for _ in 0..D {
                let r = k.f32()?;
                acc_vec.push(k.mov_f32(r, 0u32)?);
            }
            let acc0: [Def<'k, RegF32>; D] = acc_vec
                .try_into()
                .map_err(|_| verikernel::Error::Capacity)?;
            let k0_r = k.r()?;
            let k0 = k.mov_u32(k0_r, 0)?;

            let exit_acc = emit_consumer_mainloop::<D>(
                k,
                cfg,
                &l,
                ring,
                ConsumerMainArgs {
                    k0,
                    k_lim,
                    arena_base,
                    a_wg_off,
                    acc0,
                    c_math,
                    prod_site: prod_site.get(),
                },
            )?;

            match cfg.epilogue {
                EpilogueKind::GlobalStore => {
                    emit_global_epilogue::<D>(k, cfg, c_port, tid, wg_m_base, n_base, exit_acc)
                }
                EpilogueKind::TmaStoreS2g => emit_tma_s2g_epilogue::<D>(
                    k,
                    cfg,
                    &l,
                    TmaEpilogueArgs {
                        map_c: map_c.expect("tma epilogue map_c"),
                        epi_bar: epi_bar.expect("tma epilogue barrier"),
                        tid,
                        arena_base,
                        m_base,
                        n_base,
                        wg_m_off,
                        exit_acc,
                    },
                ),
            }
        },
    )
}

struct ConsumerMainArgs<'k, const D: usize> {
    k0: Def<'k, Reg32>,
    k_lim: Def<'k, Reg32>,
    arena_base: Def<'k, Reg32>,
    a_wg_off: Option<Def<'k, Reg32>>,
    acc0: [Def<'k, RegF32>; D],
    c_math: Option<Reference<'k, Real, 2>>,
    prod_site: Option<HintSite<'k>>,
}

struct ConsumerStepCtx<'k> {
    arena_base: Def<'k, Reg32>,
    a_wg_off: Option<Def<'k, Reg32>>,
    c_math: Option<Reference<'k, Real, 2>>,
    prod_site: Option<HintSite<'k>>,
}

struct ConsumerStepIter<'k, const D: usize> {
    iv: Def<'k, Reg32>,
    slot: Def<'k, Reg32>,
    empty_bar: Def<'k, Reg32>,
    acc: [Def<'k, RegF32>; D],
}

fn emit_consumer_step<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: WarpgroupGemmCfg,
    l: &WgLayout,
    ctx: &ConsumerStepCtx<'k>,
    iter: ConsumerStepIter<'k, D>,
) -> Result<[Def<'k, RegF32>; D]> {
    let a_slot_r = k.r()?;
    let a_slot = k.mad_lo_u32(a_slot_r, iter.slot, l.slot_stride, ctx.arena_base)?;
    let a_smem = match ctx.a_wg_off {
        Some(off) => {
            let r = k.r()?;
            k.add_u32(r, a_slot, off)?
        }
        None => a_slot,
    };
    let b_smem_r = k.r()?;
    let b_smem = k.add_u32(b_smem_r, a_slot, l.b_off)?;

    let da_r = k.rd()?;
    let db_r = k.rd()?;
    let da0 = k.gmma_smem_desc(da_r, a_smem, cfg.swizzle_a)?;
    let db0 = k.gmma_smem_desc(db_r, b_smem, cfg.swizzle_b)?;
    k.wgmma_fence()?;

    let mut cur_acc = iter.acc;
    let da_step_r = k.rd()?;
    let db_step_r = k.rd()?;
    for ks in 0..cfg.k_steps {
        let (da, db) = if ks == 0 {
            (da0, db0)
        } else {
            let delta = 32 * ks;
            (
                k.gmma_desc_add_byte_offset(da_step_r, da0, delta)?,
                k.gmma_desc_add_byte_offset(db_step_r, db0, delta)?,
            )
        };
        cur_acc = k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(cur_acc), da, db, false, false)?;
    }

    if let Some(c_ref) = ctx.c_math {
        let cons_site = k.hint_site()?;
        k.hint(cur_acc[0]).represents_prefix(c_ref, iter.iv);
        let (stride, offset) = if cfg.fault == WgFault::WrongReadsFromLag {
            (2, 1)
        } else {
            (1, 0)
        };
        if let Some(ps) = ctx.prod_site {
            k.hint_reads_from(cons_site, ps, stride, offset);
        }
        k.hint_track_at(cons_site, |t| {
            let acc_v = t.reg(cur_acc[0], Projection::Ideal);
            let spec_v = t.spec_value(c_ref);
            t.eq(acc_v, spec_v)
        })?;
    }

    k.wgmma_commit_group()?;
    k.wgmma_wait_group(0)?;
    if cfg.fault != WgFault::MissingArriveEmpty {
        k.mbarrier_arrive(iter.empty_bar)?;
    }
    Ok(cur_acc)
}

fn emit_consumer_mainloop<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: WarpgroupGemmCfg,
    l: &WgLayout,
    ring: MbarrierRing<'k>,
    args: ConsumerMainArgs<'k, D>,
) -> Result<[Def<'k, RegF32>; D]> {
    let ctx = ConsumerStepCtx {
        arena_base: args.arena_base,
        a_wg_off: args.a_wg_off,
        c_math: args.c_math,
        prod_site: args.prod_site,
    };
    if cfg.fault == WgFault::MissingWaitFull {
        let (full_r, empty_r, slot_r, par_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let full_base = k.smem_base(full_r, ring.full_region())?;
        let empty_base = k.smem_base(empty_r, ring.empty_region())?;
        let slot0 = k.mov_u32(slot_r, 0)?;
        let par0 = k.mov_u32(par_r, 0)?;
        let (_, ([_, _], exit_acc)) = k.while_lt_u32(
            args.k0,
            args.k_lim,
            l.tile_k,
            ([slot0, par0], args.acc0),
            |k, iv, ([slot, par], acc)| {
                let (_full_addr, empty_addr) =
                    ring.slot_barriers(k, full_base, empty_base, slot)?;
                let cur_acc = emit_consumer_step::<D>(
                    k,
                    cfg,
                    l,
                    &ctx,
                    ConsumerStepIter {
                        iv,
                        slot,
                        empty_bar: empty_addr,
                        acc,
                    },
                )?;
                let (next_slot, next_par) = ring.advance_slot(k, slot, par)?;
                Ok(([next_slot, next_par], cur_acc))
            },
        )?;
        Ok(exit_acc)
    } else {
        let (_, exit_acc) = ring.consumer_loop(
            k,
            args.k0,
            args.k_lim,
            l.tile_k,
            args.acc0,
            |k, iv, slot, empty_bar, acc| {
                emit_consumer_step::<D>(
                    k,
                    cfg,
                    l,
                    &ctx,
                    ConsumerStepIter {
                        iv,
                        slot,
                        empty_bar,
                        acc,
                    },
                )
            },
        )?;
        Ok(exit_acc)
    }
}

fn emit_global_epilogue<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: WarpgroupGemmCfg,
    c_port: Port<'k, Output, Real, 2>,
    tid: Def<'k, Reg32>,
    wg_m_base: Def<'k, Reg32>,
    n_base: Def<'k, Reg32>,
    exit_acc: [Def<'k, RegF32>; D],
) -> Result<()> {
    let out_rd = k.rd()?;
    let out_ptr = k.ld_param_u64(out_rd, c_port)?;
    let lane_r = k.r()?;
    let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
    let wg_tid_r = k.r()?;
    let warp_r = k.r()?;
    let quad_r = k.r()?;
    let lmod4_r = k.r()?;
    let pair_r = k.r()?;
    let local_row_r = k.r()?;
    let row_base_r = k.r()?;
    let col_base_r = k.r()?;

    let wg_tid = k.and_b32(wg_tid_r, tid, 127)?;
    let warp = k.shr_u32(warp_r, wg_tid, 5)?;
    let quad = k.shr_u32(quad_r, lane, 2)?;
    let lmod4 = k.and_b32(lmod4_r, lane, 3)?;
    let pair = k.shl_b32(pair_r, lmod4, 1)?;
    let local_row = k.mad_lo_u32(local_row_r, warp, 16, quad)?;
    let row_base = k.add_u32(row_base_r, wg_m_base, local_row)?;
    let col_base = k.add_u32(col_base_r, n_base, pair)?;

    let elem_bytes = match cfg.spec.out_dtype {
        Storage::F32 => 4u32,
        Storage::Bf16 => 2u32,
        other => panic!("unsupported warpgroup epilogue dtype {other:?}"),
    };
    let row_r = k.r()?;
    let col_r = k.r()?;
    let flat_r = k.r()?;
    let off_rd = k.rd()?;
    let addr_rd = k.rd()?;

    for (i, &acc_def) in exit_acc.iter().enumerate() {
        let r_off = 8 * (((i % 4) / 2) as u32);
        let c_off = 8 * ((i / 4) as u32) + ((i % 2) as u32);
        let row_i = if r_off == 0 {
            row_base
        } else {
            k.add_u32(row_r, row_base, r_off)?
        };
        let col_i = if c_off == 0 {
            col_base
        } else {
            k.add_u32(col_r, col_base, c_off)?
        };
        let flat_i = k.mad_lo_u32(flat_r, row_i, cfg.n_val as u32, col_i)?;
        let byte_off = k.mul_wide_u32(off_rd, flat_i, elem_bytes)?;
        let addr = k.add_u64(addr_rd, out_ptr, byte_off)?;
        match cfg.spec.out_dtype {
            Storage::F32 => k.st_global_f32(addr, acc_def)?,
            Storage::Bf16 => k.st_global_f32_as_bf16(addr, acc_def)?,
            _ => unreachable!(),
        }
    }
    Ok(())
}

struct TmaEpilogueArgs<'k, const D: usize> {
    map_c: verikernel::TensorMap<'k, 2>,
    epi_bar: verikernel::SharedB8<'k>,
    tid: Def<'k, Reg32>,
    arena_base: Def<'k, Reg32>,
    m_base: Def<'k, Reg32>,
    n_base: Def<'k, Reg32>,
    wg_m_off: Option<Def<'k, Reg32>>,
    exit_acc: [Def<'k, RegF32>; D],
}

fn emit_tma_s2g_epilogue<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: WarpgroupGemmCfg,
    l: &WgLayout,
    a: TmaEpilogueArgs<'k, D>,
) -> Result<()> {
    let desc_c_r = k.rd()?;
    let desc_c = k.ld_param_tensor_map(desc_c_r, a.map_c)?;

    let epi_base_r = k.r()?;
    let epi_base = k.add_u32(epi_base_r, a.arena_base, l.epi_off)?;

    let lane_r = k.r()?;
    let lane = k.read_special(lane_r, SpecialReg::LaneId)?;
    let wg_tid_r = k.r()?;
    let warp_r = k.r()?;
    let lane_lo16_r = k.r()?;
    let lane_hi16_r = k.r()?;
    let warp_row_r = k.r()?;
    let lane_col_r = k.r()?;

    let wg_tid = k.and_b32(wg_tid_r, a.tid, 127)?;
    let warp = k.shr_u32(warp_r, wg_tid, 5)?;
    let lane_lo16 = k.and_b32(lane_lo16_r, lane, 15)?;
    let lane_hi16 = k.shr_u32(lane_hi16_r, lane, 4)?;
    let warp_row = k.mad_lo_u32(warp_row_r, warp, 16, lane_lo16)?;
    let st_row = match a.wg_m_off {
        Some(off) => {
            let r = k.r()?;
            k.add_u32(r, off, warp_row)?
        }
        None => warp_row,
    };
    let lane_col_bytes = k.shl_b32(lane_col_r, lane_hi16, 4)?;

    let (v0_r, v1_r, v2_r, v3_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
    let col_r = k.r()?;
    let st_addr_r = k.r()?;
    let row_bytes = l.tile_n * 2;

    let mut last_st: Option<(Def<'k, Reg32>, [Def<'k, Reg32>; 4])> = None;
    for chunk in 0..(D / 8) {
        let bi = chunk * 8;
        let v0 = k.cvt_rn_bf16x2_f32(v0_r, a.exit_acc[bi + 1], a.exit_acc[bi])?;
        let v1 = k.cvt_rn_bf16x2_f32(v1_r, a.exit_acc[bi + 3], a.exit_acc[bi + 2])?;
        let v2 = k.cvt_rn_bf16x2_f32(v2_r, a.exit_acc[bi + 5], a.exit_acc[bi + 4])?;
        let v3 = k.cvt_rn_bf16x2_f32(v3_r, a.exit_acc[bi + 7], a.exit_acc[bi + 6])?;
        let col_bytes = if chunk == 0 {
            lane_col_bytes
        } else {
            k.add_u32(col_r, lane_col_bytes, (chunk as u32) * 32)?
        };
        let st_addr = k.swizzled_smem_addr(
            st_addr_r,
            epi_base,
            st_row,
            col_bytes,
            row_bytes,
            cfg.epilogue_swizzle,
        )?;
        k.stmatrix_x4_b16(st_addr, [v0, v1, v2, v3], false)?;
        last_st = Some((st_addr, [v0, v1, v2, v3]));
    }

    // Publish generic-proxy `stmatrix` writes to async proxy, synchronize ONLY consumer WG(s)
    // via `epi_bar` (avoiding CTA-wide `bar.sync 0` deadlock), then elect thread 128 for S2G.
    k.fence_proxy_async_shared_cta()?;
    k.mbarrier_arrive(a.epi_bar)?;
    let epi_wait_p = k.pred()?;
    k.mbarrier_wait_parity(epi_wait_p, a.epi_bar, 0u32)?;

    let cons_leader_p = k.pred()?;
    let cons_leader = k.setp_u32(cons_leader_p, CmpOp::Eq, a.tid, 128)?;

    match cfg.fault {
        WgFault::EpilogueReadOnlyWaitOnly => k.if_then(cons_leader, |k| {
            k.tma_store_s2g(desc_c, [a.n_base, a.m_base], epi_base)?;
            k.bulk_commit_group()?;
            k.bulk_wait_group_read(0)
        }),
        WgFault::EpilogueOverwriteBeforeReadWait => {
            k.if_then(cons_leader, |k| {
                k.tma_store_s2g(desc_c, [a.n_base, a.m_base], epi_base)?;
                k.bulk_commit_group()
            })?;
            if let Some((st_addr, vals)) = last_st {
                // Faulty overwrite of epilogue smem before `bulk_wait_group_read(0)`!
                k.stmatrix_x4_b16(st_addr, vals, false)?;
            }
            k.if_then(cons_leader, |k| k.bulk_wait_group(0))
        }
        _ => k.if_then(cons_leader, |k| {
            k.tma_store_s2g(desc_c, [a.n_base, a.m_base], epi_base)?;
            k.bulk_commit_group()?;
            k.bulk_wait_group(0)
        }),
    }
}
