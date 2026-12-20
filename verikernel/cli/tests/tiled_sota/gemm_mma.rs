//! Blackwell `sm_120a` & Hopper `sm_90a` warp MMA multi-stage
//! (`TMA + MbarrierRing + Swizzle + ldmatrix.x4 + mma.sync.m16n8k16`)
//! looped GEMM production DSL builders and integration tests.

use verikernel::{
    CmpOp, Def, DimExpr, Kernel, LaunchConfig, MbarrierRing, Reg, Reg32, Reg64, RegF32, Result,
    SpecialReg, SwizzleKind, TargetArch, build,
};
use verimath::{CoreDy, Storage};

use super::gemm_wgmma::{ProdEmitArgs, ProducerOrder, dy_to_f32_bits, emit_prod_2d, emit_prod_3d};
use super::{
    ContractionSpecCfg, DimCfg, align_up, build_contraction_spec_bytes, dummy_op_2d,
    dummy_op_2d_1sym, dummy_op_3d, dummy_op_3d_1sym, swizzle_align, verify_pass_timed,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmaLoadOrder {
    ABeforeB,
    BBeforeA,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmaFault {
    None,
    WrongSwizzleAddr,
    SwappedBFragments,
    WrongKStep,
    WrongEmptyParity,
    MissingArriveEmpty,
    OobStoreCol,
    WrongEpilogueScale,
}

#[derive(Clone, Copy, Debug)]
pub struct MmaGemmCfg {
    pub entry: &'static str,
    pub target: TargetArch,
    pub spec: ContractionSpecCfg,
    pub m_val: u64,
    pub n_val: u64,
    pub k_val: u64,
    pub m_panels: u32,
    pub n_panels: u32,
    pub k_steps: u32,
    pub stages: u32,
    pub swizzle_a: SwizzleKind,
    pub swizzle_b: SwizzleKind,
    pub swap_grid_xy: bool,
    pub prod_order: ProducerOrder,
    pub load_order: MmaLoadOrder,
    pub maxnreg: Option<u32>,
    pub fault: MmaFault,
}

impl MmaGemmCfg {
    pub fn blackwell_baseline() -> Self {
        Self {
            entry: "mma_gemm_sm120a_base",
            target: TargetArch::Sm120a,
            spec: ContractionSpecCfg::standard_2d(64, 32, 128, Storage::F32),
            m_val: 64,
            n_val: 32,
            k_val: 128,
            m_panels: 2,
            n_panels: 2,
            k_steps: 2,
            stages: 2,
            swizzle_a: SwizzleKind::Xor64B,
            swizzle_b: SwizzleKind::Xor64B,
            swap_grid_xy: false,
            prod_order: ProducerOrder::AbTx,
            load_order: MmaLoadOrder::ABeforeB,
            maxnreg: None,
            fault: MmaFault::None,
        }
    }

    pub fn blackwell_schedule_variant() -> Self {
        let mut spec = ContractionSpecCfg::standard_2d(64, 96, 256, Storage::Bf16);
        spec.abs_tol = CoreDy { m: 3, e: 0 };
        Self {
            entry: "mma_gemm_sm120a_sched_var",
            target: TargetArch::Sm120a,
            spec,
            m_val: 64,
            n_val: 96,
            k_val: 256,
            m_panels: 2,
            n_panels: 4,
            k_steps: 4,
            stages: 3,
            swizzle_a: SwizzleKind::Xor128B,
            swizzle_b: SwizzleKind::Xor128B,
            swap_grid_xy: true,
            prod_order: ProducerOrder::BTxA,
            load_order: MmaLoadOrder::BBeforeA,
            maxnreg: Some(160),
            fault: MmaFault::None,
        }
    }

    pub fn hopper_mma_variant() -> Self {
        let mut cfg = Self::blackwell_baseline();
        cfg.entry = "mma_gemm_sm90a_var";
        cfg.target = TargetArch::Sm90a;
        cfg.stages = 3;
        cfg.prod_order = ProducerOrder::BaTx;
        cfg.load_order = MmaLoadOrder::BBeforeA;
        cfg
    }
}

pub fn build_mma_gemm(cfg: MmaGemmCfg) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let num_acc = 4 * cfg.m_panels * cfg.n_panels;
    match num_acc {
        4 => build_mma_gemm_d::<4>(cfg),
        8 => build_mma_gemm_d::<8>(cfg),
        16 => build_mma_gemm_d::<16>(cfg),
        32 => build_mma_gemm_d::<32>(cfg),
        other => panic!("unsupported MMA accumulator count {other}"),
    }
}

fn build_mma_gemm_d<const D: usize>(cfg: MmaGemmCfg) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let spec_bytes = build_contraction_spec_bytes(cfg.spec);
    let tile_m = 16 * cfg.m_panels;
    let tile_n = 8 * cfg.n_panels;
    let tile_k = 16 * cfg.k_steps;
    let a_bytes = tile_m * tile_k * 2;
    let b_bytes = tile_n * tile_k * 2;
    let arena_align = 128u32
        .max(swizzle_align(cfg.swizzle_a))
        .max(swizzle_align(cfg.swizzle_b));
    let b_off = align_up(a_bytes, swizzle_align(cfg.swizzle_b));
    // Pad slot_stride so swizzled smem bounds satisfy
    // `const_off + 16 * row_bytes + col_off + 16 + 128 <= slot_stride`
    // for every panel and every k_step.
    let slot_stride = align_up(b_off + b_bytes + 32 * cfg.k_steps + 144, arena_align);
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
        LaunchConfig::new(cfg.entry, cfg.target, grid, [32, 1, 1]).with_dynamic_smem(arena_bytes);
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
                let k_lim = k.mov_u32(k_lim_r, cfg.k_val as u32)?;
                emit_mma_body::<D>(
                    k,
                    cfg,
                    MmaBodyArgs {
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
            .expect("build 2d const mma")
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
                emit_mma_body::<D>(
                    k,
                    cfg,
                    MmaBodyArgs {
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
            .expect("build 2d sym-k mma")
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
                emit_mma_body::<D>(
                    k,
                    cfg,
                    MmaBodyArgs {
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
            .expect("build 3d const mma")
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
                emit_mma_body::<D>(
                    k,
                    cfg,
                    MmaBodyArgs {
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
            .expect("build 3d sym-k mma")
        }
    };

    let (_, p, l) = sub.frames();
    (spec_bytes, p.to_vec(), l.to_vec())
}

struct MmaBodyArgs<'k> {
    out_ptr: Def<'k, Reg64>,
    k_lim: Def<'k, Reg32>,
    arena_bytes: u32,
    arena_align: u32,
    slot_stride: u32,
    b_off: u32,
    a_bytes: u32,
    b_bytes: u32,
}

fn emit_mma_body<'k, const D: usize>(
    k: &mut Kernel<'k>,
    cfg: MmaGemmCfg,
    args: MmaBodyArgs<'k>,
    emit_prod: impl FnOnce(&mut Kernel<'k>, ProdEmitArgs<'k>) -> Result<()>,
) -> Result<()> {
    let MmaBodyArgs {
        out_ptr,
        k_lim,
        arena_bytes,
        arena_align,
        slot_stride,
        b_off,
        a_bytes,
        b_bytes,
    } = args;
    let tile_m = 16 * cfg.m_panels;
    let tile_n = 8 * cfg.n_panels;
    let tile_k = 16 * cfg.k_steps;
    let row_bytes = 2 * tile_k;
    let b_panels = if cfg.n_panels == 1 {
        1
    } else {
        cfg.n_panels / 2
    };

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

    let lane16_r = k.r()?;
    let lane8_r = k.r()?;
    let col_base_r = k.r()?;
    let lane16 = k.and_b32(lane16_r, lane, 15)?;
    let lane8 = k.and_b32(lane8_r, lane, 7)?;
    let col_base = k.and_b32(col_base_r, lane, 16)?;

    let is_leader_p = k.pred()?;
    let is_leader = k.setp_u32(is_leader_p, CmpOp::Eq, tid, 0)?;
    k.if_then(is_leader, |k| ring.init(k, 1, 32))?;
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

    let loop_step = if cfg.fault == MmaFault::WrongKStep {
        tile_k + 16
    } else {
        tile_k
    };
    let tx_bytes = a_bytes + b_bytes;

    let (_, ([_, _, _], exit_acc)) = k.while_lt_u32(
        k0,
        k_lim,
        loop_step,
        ([slot0, par0, empty_par0], acc0),
        |k, iv, ([slot, par, empty_par], acc)| {
            let (full_bar, empty_bar) = ring.slot_barriers(k, full_base, empty_base, slot)?;
            let a_smem_r = k.r()?;
            let b_smem_r = k.r()?;
            let a_smem = k.mad_lo_u32(a_smem_r, slot, slot_stride, arena_base)?;
            let b_smem = k.add_u32(b_smem_r, a_smem, b_off)?;

            let prod_wait_par = if cfg.fault == MmaFault::WrongEmptyParity {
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

            let wp_full = k.pred()?;
            k.mbarrier_wait_parity(wp_full, full_bar, par)?;

            let mut cur_acc = acc;
            let mut a_frag_regs: Vec<[Reg<'k, Reg32>; 4]> =
                Vec::with_capacity(cfg.m_panels as usize);
            for _ in 0..cfg.m_panels {
                a_frag_regs.push([k.r()?, k.r()?, k.r()?, k.r()?]);
            }
            let mut b_frag_regs: Vec<[Reg<'k, Reg32>; 4]> = Vec::with_capacity(b_panels as usize);
            for _ in 0..b_panels {
                b_frag_regs.push([k.r()?, k.r()?, k.r()?, k.r()?]);
            }
            let col_k_r = k.r()?;
            let pan_base_r = k.r()?;
            let addr_r = k.r()?;

            let sw_a = if cfg.fault == MmaFault::WrongSwizzleAddr {
                SwizzleKind::Linear
            } else {
                cfg.swizzle_a
            };
            let b_row = if cfg.n_panels == 1 { lane8 } else { lane16 };

            for ks in 0..cfg.k_steps {
                let col_k = if ks == 0 {
                    col_base
                } else {
                    k.add_u32(col_k_r, col_base, 32 * ks)?
                };
                let mut a_frags: Vec<[Def<'k, Reg32>; 4]> =
                    Vec::with_capacity(cfg.m_panels as usize);
                let mut b_frags: Vec<[Def<'k, Reg32>; 4]> = Vec::with_capacity(b_panels as usize);
                match cfg.load_order {
                    MmaLoadOrder::ABeforeB => {
                        for mp in 0..cfg.m_panels {
                            let pan_base = if mp == 0 {
                                a_smem
                            } else {
                                k.add_u32(pan_base_r, a_smem, mp * 32 * tile_k)?
                            };
                            let addr = k.swizzled_smem_addr(
                                addr_r, pan_base, lane16, col_k, row_bytes, sw_a,
                            )?;
                            a_frags.push(k.ldmatrix_x4_b16(
                                a_frag_regs[mp as usize],
                                addr,
                                false,
                            )?);
                        }
                        for bp in 0..b_panels {
                            let pan_base = if bp == 0 {
                                b_smem
                            } else {
                                k.add_u32(pan_base_r, b_smem, bp * 32 * tile_k)?
                            };
                            let addr = k.swizzled_smem_addr(
                                addr_r,
                                pan_base,
                                b_row,
                                col_k,
                                row_bytes,
                                cfg.swizzle_b,
                            )?;
                            b_frags.push(k.ldmatrix_x4_b16(
                                b_frag_regs[bp as usize],
                                addr,
                                false,
                            )?);
                        }
                    }
                    MmaLoadOrder::BBeforeA => {
                        for bp in 0..b_panels {
                            let pan_base = if bp == 0 {
                                b_smem
                            } else {
                                k.add_u32(pan_base_r, b_smem, bp * 32 * tile_k)?
                            };
                            let addr = k.swizzled_smem_addr(
                                addr_r,
                                pan_base,
                                b_row,
                                col_k,
                                row_bytes,
                                cfg.swizzle_b,
                            )?;
                            b_frags.push(k.ldmatrix_x4_b16(
                                b_frag_regs[bp as usize],
                                addr,
                                false,
                            )?);
                        }
                        for mp in 0..cfg.m_panels {
                            let pan_base = if mp == 0 {
                                a_smem
                            } else {
                                k.add_u32(pan_base_r, a_smem, mp * 32 * tile_k)?
                            };
                            let addr = k.swizzled_smem_addr(
                                addr_r, pan_base, lane16, col_k, row_bytes, sw_a,
                            )?;
                            a_frags.push(k.ldmatrix_x4_b16(
                                a_frag_regs[mp as usize],
                                addr,
                                false,
                            )?);
                        }
                    }
                }

                for mp in 0..cfg.m_panels {
                    for np in 0..cfg.n_panels {
                        let bp = if cfg.n_panels == 1 { 0 } else { np / 2 } as usize;
                        let b_half = if cfg.n_panels == 1 { 0 } else { np % 2 };
                        let bf = b_frags[bp];
                        let b_r2 = if cfg.fault == MmaFault::SwappedBFragments {
                            if b_half == 0 {
                                [bf[1], bf[3]]
                            } else {
                                [bf[0], bf[2]]
                            }
                        } else if b_half == 0 {
                            [bf[0], bf[2]]
                        } else {
                            [bf[1], bf[3]]
                        };
                        let base = (4 * (mp * cfg.n_panels + np)) as usize;
                        let c_defs = [
                            cur_acc[base],
                            cur_acc[base + 1],
                            cur_acc[base + 2],
                            cur_acc[base + 3],
                        ];
                        let d_regs = [
                            c_defs[0].reg(),
                            c_defs[1].reg(),
                            c_defs[2].reg(),
                            c_defs[3].reg(),
                        ];
                        let next_d =
                            k.mma_sync_bf16_m16n8k16(d_regs, a_frags[mp as usize], b_r2, c_defs)?;
                        cur_acc[base] = next_d[0];
                        cur_acc[base + 1] = next_d[1];
                        cur_acc[base + 2] = next_d[2];
                        cur_acc[base + 3] = next_d[3];
                    }
                }
            }

            if cfg.fault != MmaFault::MissingArriveEmpty {
                k.mbarrier_arrive(empty_bar)?;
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
    let quad_r = k.r()?;
    let lmod4_r = k.r()?;
    let pair_r = k.r()?;
    let row_base_r = k.r()?;
    let col_base_r = k.r()?;

    let quad = k.shr_u32(quad_r, lane, 2)?;
    let lmod4 = k.and_b32(lmod4_r, lane, 3)?;
    let pair = k.shl_b32(pair_r, lmod4, 1)?;
    let row_base = k.add_u32(row_base_r, m_base, quad)?;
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
        (_, MmaFault::WrongEpilogueScale) => Some(0.25f32.to_bits()),
        (Some(dy), _) => Some(dy_to_f32_bits(dy)),
        (None, _) => None,
    };

    for (i, &acc_def) in exit_acc.iter().enumerate() {
        let panel = (i / 4) as u32;
        let j = (i % 4) as u32;
        let mp = panel / cfg.n_panels;
        let np = panel % cfg.n_panels;
        let r_off = 16 * mp + 8 * (j / 2);
        let mut c_off = 8 * np + (j % 2);
        if cfg.fault == MmaFault::OobStoreCol && i == D - 1 {
            c_off += 1;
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
fn blackwell_sm120a_mma_multistage_gemm_passes_under_50ms() {
    let (s, p, l) = build_mma_gemm(MmaGemmCfg::blackwell_baseline());
    let _ = verify_pass_timed("sm120a_mma_2stage_32x16x32_f32", &s, &p, &l);
}

#[test]
fn blackwell_sm120a_mma_schedule_variant_passes_under_50ms() {
    let (s, p, l) = build_mma_gemm(MmaGemmCfg::blackwell_schedule_variant());
    let _ = verify_pass_timed(
        "sm120a_mma_3stage_32x32x64_bf16_bbeforea_swapped",
        &s,
        &p,
        &l,
    );
}

#[test]
fn hopper_sm90a_mma_multistage_gemm_passes_under_50ms() {
    let (s, p, l) = build_mma_gemm(MmaGemmCfg::hopper_mma_variant());
    let _ = verify_pass_timed("sm90a_mma_3stage_32x16x32_f32_bbeforea", &s, &p, &l);
}
