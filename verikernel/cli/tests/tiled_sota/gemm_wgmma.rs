//! Hopper `sm_90a` WGMMA multi-stage (`TMA + MbarrierRing + Swizzle + WgmmaSs`)
//! looped GEMM production DSL builders and integration tests.

use verikernel::{
    CmpOp, Def, DimExpr, Kernel, LaunchConfig, MbarrierRing, Reg32, Reg64, RegF32, Result,
    SpecialReg, SwizzleKind, TargetArch, WgmmaAcc, build,
};
use verimath::{CoreDy, Storage};

use super::{
    ContractionSpecCfg, DimCfg, align_up, build_contraction_spec_bytes, dummy_op_2d,
    dummy_op_2d_1sym, dummy_op_3d, dummy_op_3d_1sym, swizzle_align, verify_pass_timed,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProducerOrder {
    AbTx,
    BaTx,
    BTxA,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgmmaFault {
    None,
    MissingWaitFull,
    WrongEmptyParity,
    WrongFullParity,
    WrongExpectTx,
    MissingArriveEmpty,
    BadInitArrivals,
    WrongSwizzleDesc,
    WrongDescStep,
    OffByOneKLimit,
    WrongKStep,
    EarlyArriveBeforeWait,
    SmemSlotOverlap,
    OobStoreRow,
    WrongEpilogueScale,
}

#[derive(Clone, Copy, Debug)]
pub struct WgmmaGemmCfg {
    pub entry: &'static str,
    pub target: TargetArch,
    pub spec: ContractionSpecCfg,
    pub m_val: u64,
    pub n_val: u64,
    pub k_val: u64,
    pub n_dim: u32,
    pub k_steps: u32,
    pub stages: u32,
    pub swizzle_a: SwizzleKind,
    pub swizzle_b: SwizzleKind,
    pub swap_grid_xy: bool,
    pub prod_order: ProducerOrder,
    pub maxnreg: Option<u32>,
    pub fault: WgmmaFault,
}

impl WgmmaGemmCfg {
    pub fn hopper_baseline() -> Self {
        Self {
            entry: "wgmma_gemm_sm90a_base",
            target: TargetArch::Sm90a,
            spec: ContractionSpecCfg::standard_2d(128, 64, 128, Storage::F32),
            m_val: 128,
            n_val: 64,
            k_val: 128,
            n_dim: 32,
            k_steps: 2,
            stages: 3,
            swizzle_a: SwizzleKind::Xor64B,
            swizzle_b: SwizzleKind::Xor64B,
            swap_grid_xy: false,
            prod_order: ProducerOrder::AbTx,
            maxnreg: None,
            fault: WgmmaFault::None,
        }
    }

    pub fn hopper_schedule_variant() -> Self {
        let mut spec = ContractionSpecCfg::standard_2d(128, 192, 256, Storage::Bf16);
        spec.abs_tol = CoreDy { m: 3, e: 0 };
        Self {
            entry: "wgmma_gemm_sm90a_sched_var",
            target: TargetArch::Sm90a,
            spec,
            m_val: 128,
            n_val: 192,
            k_val: 256,
            n_dim: 64,
            k_steps: 4,
            stages: 2,
            swizzle_a: SwizzleKind::Xor128B,
            swizzle_b: SwizzleKind::Xor128B,
            swap_grid_xy: true,
            prod_order: ProducerOrder::BaTx,
            maxnreg: Some(128),
            fault: WgmmaFault::None,
        }
    }
}

pub fn dy_to_f32_bits(d: CoreDy) -> u32 {
    let val = (d.m as f64) * 2.0f64.powi(d.e as i32);
    (val as f32).to_bits()
}

pub fn build_wgmma_gemm(cfg: WgmmaGemmCfg) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    match cfg.n_dim {
        16 => build_wgmma_gemm_d::<8>(cfg),
        32 => build_wgmma_gemm_d::<16>(cfg),
        64 => build_wgmma_gemm_d::<32>(cfg),
        other => panic!("unsupported WGMMA n_dim {other} (expected 16, 32, or 64)"),
    }
}

fn build_wgmma_gemm_d<const D: usize>(cfg: WgmmaGemmCfg) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let spec_bytes = build_contraction_spec_bytes(cfg.spec);
    let tile_m = 64u32;
    let tile_n = cfg.n_dim;
    let tile_k = 16 * cfg.k_steps;
    let a_bytes = tile_m * tile_k * 2;
    let b_bytes = tile_n * tile_k * 2;
    let arena_align = 128u32
        .max(swizzle_align(cfg.swizzle_a))
        .max(swizzle_align(cfg.swizzle_b));
    let b_off = if cfg.fault == WgmmaFault::SmemSlotOverlap {
        0
    } else {
        align_up(a_bytes, swizzle_align(cfg.swizzle_b))
    };
    let slot_stride = align_up(b_off + b_bytes, arena_align);
    let arena_bytes = cfg.stages * slot_stride;

    let gm = DimExpr::Const {
        val: cfg.m_val / u64::from(tile_m),
    };
    let gn = DimExpr::Const {
        val: cfg.n_val / u64::from(tile_n),
    };
    let gz = match cfg.spec.batch {
        None => DimExpr::Const { val: 1 },
        Some(DimCfg::Const(b)) => DimExpr::Const { val: b },
        Some(DimCfg::Sym { dim_id, .. }) => DimExpr::Dim { dim_id },
    };
    let grid = if cfg.swap_grid_xy {
        [gm, gn, gz]
    } else {
        [gn, gm, gz]
    };
    let mut launch =
        LaunchConfig::new(cfg.entry, cfg.target, grid, [128, 1, 1]).with_dynamic_smem(arena_bytes);
    if let Some(regs) = cfg.maxnreg {
        launch = launch.with_maxnreg(regs);
    }

    let is_3d = cfg.spec.batch.is_some();
    let has_sym_k = cfg.spec.scalar_dim_id.is_some();
    let sub = match (is_3d, has_sym_k) {
        (false, false) => {
            let op = dummy_op_2d();
            build(&op, launch, |k, op| {
                let p = op.ports();
                let out_ptr = {
                    let rd = k.rd()?;
                    match cfg.spec.out_buf {
                        0 => k.ld_param_u64(rd, p.b0)?,
                        1 => k.ld_param_u64(rd, p.b1)?,
                        2 => k.ld_param_u64(rd, p.b2)?,
                        _ => unreachable!(),
                    }
                };
                let map_a = match cfg.spec.lhs_buf {
                    0 => k.tensor_map_2d(p.b0, [tile_k, tile_m], cfg.swizzle_a, true)?,
                    1 => k.tensor_map_2d(p.b1, [tile_k, tile_m], cfg.swizzle_a, true)?,
                    2 => k.tensor_map_2d(p.b2, [tile_k, tile_m], cfg.swizzle_a, true)?,
                    _ => unreachable!(),
                };
                let map_b = match cfg.spec.rhs_buf {
                    0 => k.tensor_map_2d(p.b0, [tile_k, tile_n], cfg.swizzle_b, true)?,
                    1 => k.tensor_map_2d(p.b1, [tile_k, tile_n], cfg.swizzle_b, true)?,
                    2 => k.tensor_map_2d(p.b2, [tile_k, tile_n], cfg.swizzle_b, true)?,
                    _ => unreachable!(),
                };
                let desc_a_r = k.rd()?;
                let desc_b_r = k.rd()?;
                let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
                let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;
                let k_lim_r = k.r()?;
                let k_lim_val = if cfg.fault == WgmmaFault::OffByOneKLimit {
                    (cfg.k_val as u32) - tile_k
                } else {
                    cfg.k_val as u32
                };
                let k_lim = k.mov_u32(k_lim_r, k_lim_val)?;
                emit_wgmma_body::<D>(
                    k,
                    cfg,
                    WgmmaBodyArgs {
                        out_ptr,
                        k_lim,
                        arena_bytes,
                        arena_align,
                        slot_stride,
                        b_off,
                        a_bytes,
                        b_bytes,
                    },
                    |k, args| emit_prod_2d(k, cfg.prod_order, desc_a, desc_b, args),
                )
            })
            .expect("build 2d const wgmma")
        }
        (false, true) => {
            let op = dummy_op_2d_1sym();
            build(&op, launch, |k, op| {
                let p = op.ports();
                let out_ptr = {
                    let rd = k.rd()?;
                    match cfg.spec.out_buf {
                        0 => k.ld_param_u64(rd, p.b0)?,
                        1 => k.ld_param_u64(rd, p.b1)?,
                        2 => k.ld_param_u64(rd, p.b2)?,
                        _ => unreachable!(),
                    }
                };
                let map_a = match cfg.spec.lhs_buf {
                    0 => k.tensor_map_2d(p.b0, [tile_k, tile_m], cfg.swizzle_a, true)?,
                    1 => k.tensor_map_2d(p.b1, [tile_k, tile_m], cfg.swizzle_a, true)?,
                    2 => k.tensor_map_2d(p.b2, [tile_k, tile_m], cfg.swizzle_a, true)?,
                    _ => unreachable!(),
                };
                let map_b = match cfg.spec.rhs_buf {
                    0 => k.tensor_map_2d(p.b0, [tile_k, tile_n], cfg.swizzle_b, true)?,
                    1 => k.tensor_map_2d(p.b1, [tile_k, tile_n], cfg.swizzle_b, true)?,
                    2 => k.tensor_map_2d(p.b2, [tile_k, tile_n], cfg.swizzle_b, true)?,
                    _ => unreachable!(),
                };
                let desc_a_r = k.rd()?;
                let desc_b_r = k.rd()?;
                let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
                let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;
                let k_lim_r = k.r()?;
                let k_lim = k.ld_param_u32(k_lim_r, p.d0)?;
                emit_wgmma_body::<D>(
                    k,
                    cfg,
                    WgmmaBodyArgs {
                        out_ptr,
                        k_lim,
                        arena_bytes,
                        arena_align,
                        slot_stride,
                        b_off,
                        a_bytes,
                        b_bytes,
                    },
                    |k, args| emit_prod_2d(k, cfg.prod_order, desc_a, desc_b, args),
                )
            })
            .expect("build 2d sym-k wgmma")
        }
        (true, false) => {
            let op = dummy_op_3d();
            build(&op, launch, |k, op| {
                let p = op.ports();
                let out_ptr = {
                    let rd = k.rd()?;
                    match cfg.spec.out_buf {
                        0 => k.ld_param_u64(rd, p.b0)?,
                        1 => k.ld_param_u64(rd, p.b1)?,
                        2 => k.ld_param_u64(rd, p.b2)?,
                        _ => unreachable!(),
                    }
                };
                let map_a = match cfg.spec.lhs_buf {
                    0 => k.tensor_map(p.b0, [tile_k, tile_m, 1], [1, 1, 1], cfg.swizzle_a, true)?,
                    1 => k.tensor_map(p.b1, [tile_k, tile_m, 1], [1, 1, 1], cfg.swizzle_a, true)?,
                    2 => k.tensor_map(p.b2, [tile_k, tile_m, 1], [1, 1, 1], cfg.swizzle_a, true)?,
                    _ => unreachable!(),
                };
                let map_b = match cfg.spec.rhs_buf {
                    0 => k.tensor_map(p.b0, [tile_k, tile_n, 1], [1, 1, 1], cfg.swizzle_b, true)?,
                    1 => k.tensor_map(p.b1, [tile_k, tile_n, 1], [1, 1, 1], cfg.swizzle_b, true)?,
                    2 => k.tensor_map(p.b2, [tile_k, tile_n, 1], [1, 1, 1], cfg.swizzle_b, true)?,
                    _ => unreachable!(),
                };
                let desc_a_r = k.rd()?;
                let desc_b_r = k.rd()?;
                let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
                let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;
                let k_lim_r = k.r()?;
                let k_lim = k.mov_u32(k_lim_r, cfg.k_val as u32)?;
                emit_wgmma_body::<D>(
                    k,
                    cfg,
                    WgmmaBodyArgs {
                        out_ptr,
                        k_lim,
                        arena_bytes,
                        arena_align,
                        slot_stride,
                        b_off,
                        a_bytes,
                        b_bytes,
                    },
                    |k, args| emit_prod_3d(k, cfg.prod_order, desc_a, desc_b, args),
                )
            })
            .expect("build 3d const wgmma")
        }
        (true, true) => {
            let op = dummy_op_3d_1sym();
            build(&op, launch, |k, op| {
                let p = op.ports();
                let out_ptr = {
                    let rd = k.rd()?;
                    match cfg.spec.out_buf {
                        0 => k.ld_param_u64(rd, p.b0)?,
                        1 => k.ld_param_u64(rd, p.b1)?,
                        2 => k.ld_param_u64(rd, p.b2)?,
                        _ => unreachable!(),
                    }
                };
                let map_a = match cfg.spec.lhs_buf {
                    0 => k.tensor_map(p.b0, [tile_k, tile_m, 1], [1, 1, 1], cfg.swizzle_a, true)?,
                    1 => k.tensor_map(p.b1, [tile_k, tile_m, 1], [1, 1, 1], cfg.swizzle_a, true)?,
                    2 => k.tensor_map(p.b2, [tile_k, tile_m, 1], [1, 1, 1], cfg.swizzle_a, true)?,
                    _ => unreachable!(),
                };
                let map_b = match cfg.spec.rhs_buf {
                    0 => k.tensor_map(p.b0, [tile_k, tile_n, 1], [1, 1, 1], cfg.swizzle_b, true)?,
                    1 => k.tensor_map(p.b1, [tile_k, tile_n, 1], [1, 1, 1], cfg.swizzle_b, true)?,
                    2 => k.tensor_map(p.b2, [tile_k, tile_n, 1], [1, 1, 1], cfg.swizzle_b, true)?,
                    _ => unreachable!(),
                };
                let desc_a_r = k.rd()?;
                let desc_b_r = k.rd()?;
                let desc_a = k.ld_param_tensor_map(desc_a_r, map_a)?;
                let desc_b = k.ld_param_tensor_map(desc_b_r, map_b)?;
                let k_lim_r = k.r()?;
                let k_lim = k.ld_param_u32(k_lim_r, p.d0)?;
                emit_wgmma_body::<D>(
                    k,
                    cfg,
                    WgmmaBodyArgs {
                        out_ptr,
                        k_lim,
                        arena_bytes,
                        arena_align,
                        slot_stride,
                        b_off,
                        a_bytes,
                        b_bytes,
                    },
                    |k, args| emit_prod_3d(k, cfg.prod_order, desc_a, desc_b, args),
                )
            })
            .expect("build 3d sym-k wgmma")
        }
    };

    let (_, p, l) = sub.frames();
    (spec_bytes, p.to_vec(), l.to_vec())
}

pub struct ProdEmitArgs<'k> {
    pub a_smem: Def<'k, Reg32>,
    pub b_smem: Def<'k, Reg32>,
    pub iv: Def<'k, Reg32>,
    pub m_base: Def<'k, Reg32>,
    pub n_base: Def<'k, Reg32>,
    pub cta_z: Option<Def<'k, Reg32>>,
    pub full_bar: Def<'k, Reg32>,
    pub tx: u32,
}

struct WgmmaBodyArgs<'k> {
    out_ptr: Def<'k, Reg64>,
    k_lim: Def<'k, Reg32>,
    arena_bytes: u32,
    arena_align: u32,
    slot_stride: u32,
    b_off: u32,
    a_bytes: u32,
    b_bytes: u32,
}

pub fn emit_prod_2d<'k>(
    k: &mut Kernel<'k>,
    order: ProducerOrder,
    desc_a: verikernel::TensorDescriptor<'k, 2>,
    desc_b: verikernel::TensorDescriptor<'k, 2>,
    a: ProdEmitArgs<'k>,
) -> Result<()> {
    match order {
        ProducerOrder::AbTx => {
            k.tma_load_g2s(a.a_smem, desc_a, [a.iv, a.m_base], a.full_bar)?;
            k.tma_load_g2s(a.b_smem, desc_b, [a.iv, a.n_base], a.full_bar)?;
            k.mbarrier_arrive_expect_tx(a.full_bar, a.tx)
        }
        ProducerOrder::BaTx => {
            k.tma_load_g2s(a.b_smem, desc_b, [a.iv, a.n_base], a.full_bar)?;
            k.tma_load_g2s(a.a_smem, desc_a, [a.iv, a.m_base], a.full_bar)?;
            k.mbarrier_arrive_expect_tx(a.full_bar, a.tx)
        }
        ProducerOrder::BTxA => {
            k.tma_load_g2s(a.b_smem, desc_b, [a.iv, a.n_base], a.full_bar)?;
            k.mbarrier_arrive_expect_tx(a.full_bar, a.tx)?;
            k.tma_load_g2s(a.a_smem, desc_a, [a.iv, a.m_base], a.full_bar)
        }
    }
}

pub fn emit_prod_3d<'k>(
    k: &mut Kernel<'k>,
    order: ProducerOrder,
    desc_a: verikernel::TensorDescriptor<'k, 3>,
    desc_b: verikernel::TensorDescriptor<'k, 3>,
    a: ProdEmitArgs<'k>,
) -> Result<()> {
    let bz = a.cta_z.expect("3d cta_z");
    match order {
        ProducerOrder::AbTx => {
            k.tma_load_g2s(a.a_smem, desc_a, [a.iv, a.m_base, bz], a.full_bar)?;
            k.tma_load_g2s(a.b_smem, desc_b, [a.iv, a.n_base, bz], a.full_bar)?;
            k.mbarrier_arrive_expect_tx(a.full_bar, a.tx)
        }
        ProducerOrder::BaTx => {
            k.tma_load_g2s(a.b_smem, desc_b, [a.iv, a.n_base, bz], a.full_bar)?;
            k.tma_load_g2s(a.a_smem, desc_a, [a.iv, a.m_base, bz], a.full_bar)?;
            k.mbarrier_arrive_expect_tx(a.full_bar, a.tx)
        }
        ProducerOrder::BTxA => {
            k.tma_load_g2s(a.b_smem, desc_b, [a.iv, a.n_base, bz], a.full_bar)?;
            k.mbarrier_arrive_expect_tx(a.full_bar, a.tx)?;
            k.tma_load_g2s(a.a_smem, desc_a, [a.iv, a.m_base, bz], a.full_bar)
        }
    }
}

fn emit_wgmma_body<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: WgmmaGemmCfg,
    args: WgmmaBodyArgs<'k>,
    emit_prod: impl FnOnce(&mut Kernel<'k>, ProdEmitArgs<'k>) -> Result<()>,
) -> Result<()> {
    let WgmmaBodyArgs {
        out_ptr,
        k_lim,
        arena_bytes,
        arena_align,
        slot_stride,
        b_off,
        a_bytes,
        b_bytes,
    } = args;
    let tile_m = 64u32;
    let tile_n = cfg.n_dim;
    let tile_k = 16 * cfg.k_steps;

    let ring = MbarrierRing::declare(k, cfg.stages)?;
    let arena = k.extern_shared_b8(arena_bytes, arena_align)?;

    let tid_r = k.r()?;
    let lane_r = k.r()?;
    let tid = k.read_special(tid_r, SpecialReg::TidX)?;
    let lane = k.read_special(lane_r, SpecialReg::LaneId)?;

    let (m_cta_sp, n_cta_sp) = if cfg.swap_grid_xy {
        (SpecialReg::CtaIdX, SpecialReg::CtaIdY)
    } else {
        (SpecialReg::CtaIdY, SpecialReg::CtaIdX)
    };
    let cta_m_r = k.r()?;
    let cta_n_r = k.r()?;
    let cta_m = k.read_special(cta_m_r, m_cta_sp)?;
    let cta_n = k.read_special(cta_n_r, n_cta_sp)?;
    let cta_z = if cfg.spec.batch.is_some() {
        let r = k.r()?;
        Some(k.read_special(r, SpecialReg::CtaIdZ)?)
    } else {
        None
    };

    let m_base_r = k.r()?;
    let n_base_r = k.r()?;
    let m_base = k.mul_lo_u32(m_base_r, cta_m, tile_m)?;
    let n_base = k.mul_lo_u32(n_base_r, cta_n, tile_n)?;

    let is_leader_p = k.pred()?;
    let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, tid, 0)?;
    let init_empty_arrivals = if cfg.fault == WgmmaFault::BadInitArrivals {
        64
    } else {
        128
    };
    k.if_then(is_leader, |k| ring.init(k, 1, init_empty_arrivals))?;
    k.bar_sync()?;

    let full_base_r = k.r()?;
    let empty_base_r = k.r()?;
    let arena_base_r = k.r()?;
    let full_base = k.smem_base(full_base_r, ring.full_region())?;
    let empty_base = k.smem_base(empty_base_r, ring.empty_region())?;
    let arena_base = k.smem_base(arena_base_r, arena)?;

    let k0_r = k.r()?;
    let slot0_r = k.r()?;
    let par0_r = k.r()?;
    let empty_par0_r = k.r()?;
    let k0 = k.mov_u32(k0_r, 0)?;
    let slot0 = k.mov_u32(slot0_r, 0)?;
    let par0 = k.mov_u32(par0_r, 0)?;
    let empty_par0 = k.mov_u32(empty_par0_r, 1)?;

    let mut acc_vec: Vec<Def<'k, RegF32>> = Vec::with_capacity(D);
    for _ in 0..D {
        let r = k.f32()?;
        acc_vec.push(k.mov_f32(r, 0u32)?);
    }
    let acc0: [Def<'k, RegF32>; D] = acc_vec
        .try_into()
        .map_err(|_| verikernel::Error::Capacity)?;

    let loop_step = if cfg.fault == WgmmaFault::WrongKStep {
        tile_k + 16
    } else {
        tile_k
    };
    let tx_bytes = if cfg.fault == WgmmaFault::WrongExpectTx {
        a_bytes + b_bytes - 16
    } else {
        a_bytes + b_bytes
    };

    let (_, ([_, _, _], exit_acc)) = k.while_lt_u32(
        k0,
        k_lim,
        loop_step,
        ([slot0, par0, empty_par0], acc0),
        |k, iv, ([slot, par, empty_par], acc)| {
            let (full_bar, empty_bar) = ring.slot_barriers(k, full_base, empty_base, slot)?;
            let a_smem_r = k.r()?;
            let a_smem = k.mad_lo_u32(a_smem_r, slot, slot_stride, arena_base)?;
            let b_smem = if b_off == 0 {
                a_smem
            } else {
                let b_smem_r = k.r()?;
                k.add_u32(b_smem_r, a_smem, b_off)?
            };
            let prod_wait_par = if cfg.fault == WgmmaFault::WrongEmptyParity {
                par
            } else {
                empty_par
            };
            k.if_then(is_leader, |k| {
                let wp = k.pred()?;
                k.mbarrier_wait_parity(wp, empty_bar, prod_wait_par)?;
                emit_prod(
                    k,
                    ProdEmitArgs {
                        a_smem,
                        b_smem,
                        iv,
                        m_base,
                        n_base,
                        cta_z,
                        full_bar,
                        tx: tx_bytes,
                    },
                )
            })?;

            if cfg.fault != WgmmaFault::MissingWaitFull {
                let full_wait_par = if cfg.fault == WgmmaFault::WrongFullParity {
                    empty_par
                } else {
                    par
                };
                let wp = k.pred()?;
                k.mbarrier_wait_parity(wp, full_bar, full_wait_par)?;
            }

            let da_sw = if cfg.fault == WgmmaFault::WrongSwizzleDesc {
                SwizzleKind::Linear
            } else {
                cfg.swizzle_a
            };
            let da_r = k.rd()?;
            let db_r = k.rd()?;
            let da0 = k.gmma_smem_desc(da_r, a_smem, da_sw)?;
            let db0 = k.gmma_smem_desc(db_r, b_smem, cfg.swizzle_b)?;
            k.wgmma_fence()?;

            let mut cur_acc = acc;
            let da_step_r = k.rd()?;
            let db_step_r = k.rd()?;
            for ks in 0..cfg.k_steps {
                let step_bytes = if cfg.fault == WgmmaFault::WrongDescStep {
                    16 * ks
                } else {
                    32 * ks
                };
                let (da, db) = if ks == 0 {
                    (da0, db0)
                } else {
                    (
                        k.gmma_desc_add_byte_offset(da_step_r, da0, step_bytes)?,
                        k.gmma_desc_add_byte_offset(db_step_r, db0, step_bytes)?,
                    )
                };
                cur_acc =
                    k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(cur_acc), da, db, false, false)?;
            }
            k.wgmma_commit_group()?;
            if cfg.fault == WgmmaFault::EarlyArriveBeforeWait {
                k.mbarrier_arrive(empty_bar)?;
                k.wgmma_wait_group(0)?;
            } else {
                k.wgmma_wait_group(0)?;
                if cfg.fault != WgmmaFault::MissingArriveEmpty {
                    k.mbarrier_arrive(empty_bar)?;
                }
            }

            let (next_r, tmp_r, wrap_p) = (k.r()?, k.r()?, k.pred()?);
            let next_s = k.add_u32(next_r, slot, 1)?;
            let wrap = k.setp_u32(wrap_p, CmpOp::Eq, next_s, cfg.stages)?;
            let par_saved = k.mov_u32(tmp_r, par)?;
            let next_par = k.selp_u32(par.reg(), empty_par, par, wrap)?;
            let next_empty_par = k.selp_u32(empty_par.reg(), par_saved, empty_par, wrap)?;
            let next_slot = k.selp_u32(slot.reg(), 0, next_s, wrap)?;
            Ok(([next_slot, next_par, next_empty_par], cur_acc))
        },
    )?;

    // Epilogue: store all D accumulators to global memory.
    let warp_r = k.r()?;
    let quad_r = k.r()?;
    let lmod4_r = k.r()?;
    let pair_r = k.r()?;
    let local_row_r = k.r()?;
    let row_base_r = k.r()?;
    let col_base_r = k.r()?;

    let warp = k.shr_u32(warp_r, tid, 5)?;
    let quad = k.shr_u32(quad_r, lane, 2)?;
    let lmod4 = k.and_b32(lmod4_r, lane, 3)?;
    let pair = k.shl_b32(pair_r, lmod4, 1)?;
    let local_row = k.mad_lo_u32(local_row_r, warp, 16, quad)?;
    let row_base = k.add_u32(row_base_r, m_base, local_row)?;
    let col_base = k.add_u32(col_base_r, n_base, pair)?;

    let elem_bytes = match cfg.spec.out_dtype {
        Storage::Bf16 => 2u32,
        Storage::F32 => 4u32,
        other => panic!("unsupported out_dtype {other:?}"),
    };
    let row_r = k.r()?;
    let col_r = k.r()?;
    let brow_r = k.r()?;
    let flat_r = k.r()?;
    let off_rd = k.rd()?;
    let addr_rd = k.rd()?;
    let scaled_r = k.f32()?;

    let scale_bits = match (cfg.spec.epilogue_scale, cfg.fault) {
        (_, WgmmaFault::WrongEpilogueScale) => Some(0.5f32.to_bits()),
        (Some(dy), _) => Some(dy_to_f32_bits(dy)),
        (None, _) => None,
    };

    for (i, &acc_def) in exit_acc.iter().enumerate() {
        let mut r_off = 8 * (((i % 4) / 2) as u32);
        let c_off = 8 * ((i / 4) as u32) + ((i % 2) as u32);
        if cfg.fault == WgmmaFault::OobStoreRow && i == D - 1 {
            r_off += 1;
        }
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
        let flat_i = match cta_z {
            None => k.mad_lo_u32(flat_r, row_i, cfg.n_val as u32, col_i)?,
            Some(bz) => {
                let br = k.mad_lo_u32(brow_r, bz, cfg.m_val as u32, row_i)?;
                k.mad_lo_u32(flat_r, br, cfg.n_val as u32, col_i)?
            }
        };
        let byte_off = k.mul_wide_u32(off_rd, flat_i, elem_bytes)?;
        let addr = k.add_u64(addr_rd, out_ptr, byte_off)?;
        let val = match scale_bits {
            None => acc_def,
            Some(bits) => k.mul_rn_f32(scaled_r, acc_def, bits)?,
        };
        match cfg.spec.out_dtype {
            Storage::F32 => k.st_global_f32(addr, val)?,
            Storage::Bf16 => k.st_global_f32_as_bf16(addr, val)?,
            _ => unreachable!(),
        }
    }

    Ok(())
}

#[test]
fn hopper_sm90a_wgmma_multistage_gemm_passes_under_50ms() {
    let (s, p, l) = build_wgmma_gemm(WgmmaGemmCfg::hopper_baseline());
    let _ = verify_pass_timed("sm90a_wgmma_3stage_64x32x32_f32", &s, &p, &l);
}

#[test]
fn hopper_sm90a_wgmma_schedule_variant_passes_under_50ms() {
    let (s, p, l) = build_wgmma_gemm(WgmmaGemmCfg::hopper_schedule_variant());
    let _ = verify_pass_timed("sm90a_wgmma_2stage_64x64x64_bf16_swapped_batx", &s, &p, &l);
}
