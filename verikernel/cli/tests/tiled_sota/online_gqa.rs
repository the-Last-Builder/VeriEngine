//! Hopper `sm_90a` & Blackwell `sm_120a` Tiled Online-Softmax Causal GQA
//! production DSL builders (both multi-dim `[B, H, S, 128]` and 1D flattened
//! `[H*S*128]` via `verimath::#[function]`) and integration tests.

use verikernel::{
    CmpOp, Constant, Def, DimExpr, Kernel, Launch, LaunchConfig, Pred, Reg, Reg32, Reg64, RegF32,
    Result, Source, SpecialReg, TargetArch, build,
};
use verimath::{
    Axis, Contract, CoreDy, CoreValueRange, Dim, Input, Int, Output, Port, Real, Storage, Tensor,
    TolerancePolicy, ToleranceScale, Value, function,
};

use super::{
    OnlineGqaSpecCfg, OnlineMask, bounded_contract, online_gqa_4d_causal, online_gqa_4d_causal_sym,
    online_gqa_4d_full, online_gqa_4d_sliding32_ovqk, sym_range, verify_pass_timed,
};

const INV_SQRT_128: u32 = 0x3db5_04f3;
const INV_LOG2: u32 = 0x3fb8_aa3b;
const NEG_16: u32 = 0xc180_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineFault {
    None,
    OmitMask,
    OffByOneCausalGe,
    BrokenExp2Rescale,
    WrongGqaGroupShift,
    SkipLastTile,
    OmitHalfDot,
    TightTolerance,
}

#[derive(Clone, Copy, Debug)]
pub struct MdOnlineGqaCfg {
    pub entry: &'static str,
    pub target: TargetArch,
    pub spec: OnlineGqaSpecCfg,
    pub seq_const: Option<u32>,
    pub swap_xy: bool,
    pub bc: u32,
    pub has_min: bool,
    pub fault: OnlineFault,
}

impl MdOnlineGqaCfg {
    pub fn sm120a_causal_gqa() -> Self {
        Self {
            entry: "online_gqa_causal_sm120a",
            target: TargetArch::Sm120a,
            spec: OnlineGqaSpecCfg {
                batch: Axis::Const(2),
                heads: 8,
                kv_heads: 2,
                seq: Axis::Const(128),
                seq_scalar_dim: None,
                q_buf: 0,
                k_buf: 1,
                v_buf: 2,
                o_buf: 3,
                out_dtype: Storage::Bf16,
                mask: OnlineMask::Causal,
                abs_tol: CoreDy { m: 51, e: -10 },
            },
            seq_const: Some(128),
            swap_xy: false,
            bc: 32,
            has_min: false,
            fault: OnlineFault::None,
        }
    }

    pub fn sm90a_causal_sym_tail_variant() -> Self {
        let s_dim = Dim::new(0, 64, 512, 1);
        Self {
            entry: "online_gqa_causal_sm90a_sym",
            target: TargetArch::Sm90a,
            spec: OnlineGqaSpecCfg {
                batch: Axis::Const(2),
                heads: 8,
                kv_heads: 4,
                seq: Axis::Sym(s_dim),
                seq_scalar_dim: Some(s_dim),
                q_buf: 0,
                k_buf: 1,
                v_buf: 2,
                o_buf: 3,
                out_dtype: Storage::F32,
                mask: OnlineMask::Causal,
                abs_tol: CoreDy { m: 51, e: -10 },
            },
            seq_const: None,
            swap_xy: true,
            bc: 64,
            has_min: true,
            fault: OnlineFault::None,
        }
    }
}

pub fn build_md_online_gqa(mut cfg: MdOnlineGqaCfg) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if cfg.fault == OnlineFault::TightTolerance {
        cfg.spec.abs_tol = CoreDy { m: 1, e: -14 };
    }

    let s_ex = match cfg.spec.seq {
        Axis::Const(val) => DimExpr::Const { val },
        Axis::Sym(d) => DimExpr::Dim { dim_id: d.id },
    };
    let h_ex = DimExpr::Const {
        val: u64::from(cfg.spec.heads),
    };
    let b_ex = match cfg.spec.batch {
        Axis::Const(val) => DimExpr::Const { val },
        Axis::Sym(d) => DimExpr::Dim { dim_id: d.id },
    };
    let grid = if cfg.swap_xy {
        [h_ex, s_ex, b_ex]
    } else {
        [s_ex, h_ex, b_ex]
    };
    let launch = LaunchConfig::new(cfg.entry, cfg.target, grid, [128, 1, 1]);

    let rng = sym_range(CoreDy { m: 1, e: 0 });
    let contract = bounded_contract(cfg.spec.abs_tol);
    let q_t = Tensor::bf16_axes([
        cfg.spec.batch,
        Axis::Const(u64::from(cfg.spec.heads)),
        cfg.spec.seq,
        Axis::Const(128),
    ])
    .range(rng);
    let kv_t = Tensor::bf16_axes([
        cfg.spec.batch,
        Axis::Const(u64::from(cfg.spec.kv_heads)),
        cfg.spec.seq,
        Axis::Const(128),
    ])
    .range(rng);
    let o_t = Tensor::with_axes(
        cfg.spec.out_dtype,
        [
            cfg.spec.batch,
            Axis::Const(u64::from(cfg.spec.heads)),
            cfg.spec.seq,
            Axis::Const(128),
        ],
    );

    fn emit_4d<'k>(
        k: &mut Kernel<'k>,
        cfg: MdOnlineGqaCfg,
        q_port: Port<'k, Input, Real, 4>,
        k_port: Port<'k, Input, Real, 4>,
        v_port: Port<'k, Input, Real, 4>,
        o_port: Port<'k, Output, Real, 4>,
        s_port: Option<Port<'k, Input, Int, 0>>,
    ) -> Result<()> {
        let (q_rd, k_rd, v_rd, o_rd) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
        let q_ptr = k.ld_param_u64(q_rd, q_port)?;
        let k_ptr = k.ld_param_u64(k_rd, k_port)?;
        let v_ptr = k.ld_param_u64(v_rd, v_port)?;
        let o_ptr = k.ld_param_u64(o_rd, o_port)?;
        let seq_reg = match s_port {
            Some(sp) => {
                let seq_r = k.r()?;
                Some(k.ld_param_u32(seq_r, sp)?)
            }
            None => None,
        };
        emit_md_online_body(k, cfg, q_ptr, k_ptr, v_ptr, o_ptr, seq_reg)
    }

    let sub = match (
        cfg.spec.mask,
        cfg.spec.seq_scalar_dim,
        (
            cfg.spec.q_buf,
            cfg.spec.k_buf,
            cfg.spec.v_buf,
            cfg.spec.o_buf,
        ),
    ) {
        (OnlineMask::Causal, None, (0, 1, 2, 3)) => {
            let op = online_gqa_4d_causal::freeze(
                online_gqa_4d_causal::Tensors {
                    q: q_t,
                    k: kv_t,
                    v: kv_t,
                    o: o_t,
                },
                contract,
            )
            .expect("freeze 4d causal gqa");
            build(&op, launch, |k, op| {
                let p = op.ports();
                emit_4d(k, cfg, p.q, p.k, p.v, p.o, None)
            })
            .expect("build const causal md online gqa")
        }
        (OnlineMask::Full, None, (0, 1, 2, 3)) => {
            let op = online_gqa_4d_full::freeze(
                online_gqa_4d_full::Tensors {
                    q: q_t,
                    k: kv_t,
                    v: kv_t,
                    o: o_t,
                },
                contract,
            )
            .expect("freeze 4d full gqa");
            build(&op, launch, |k, op| {
                let p = op.ports();
                emit_4d(k, cfg, p.q, p.k, p.v, p.o, None)
            })
            .expect("build const full md online gqa")
        }
        (OnlineMask::Causal, Some(s_dim), (0, 1, 2, 3)) => {
            let op = online_gqa_4d_causal_sym::freeze(
                online_gqa_4d_causal_sym::Tensors {
                    q: q_t,
                    k: kv_t,
                    v: kv_t,
                    s_dim: Tensor::<Int, 0>::dim_u32(s_dim),
                    o: o_t,
                },
                contract,
            )
            .expect("freeze 4d sym causal gqa");
            build(&op, launch, |k, op| {
                let p = op.ports();
                emit_4d(k, cfg, p.q, p.k, p.v, p.o, Some(p.s_dim))
            })
            .expect("build sym md online gqa")
        }
        (OnlineMask::SlidingWindow(32), None, (2, 3, 1, 0)) => {
            let op = online_gqa_4d_sliding32_ovqk::freeze(
                online_gqa_4d_sliding32_ovqk::Tensors {
                    q: q_t,
                    k: kv_t,
                    v: kv_t,
                    o: o_t,
                },
                contract,
            )
            .expect("freeze 4d sliding32 ovqk gqa");
            build(&op, launch, |k, op| {
                let p = op.ports();
                emit_4d(k, cfg, p.q, p.k, p.v, p.o, None)
            })
            .expect("build sliding32 md online gqa")
        }
        other => panic!("unsupported 4D online GQA spec configuration: {other:?}"),
    };

    let (s, p, l) = sub.frames();
    (s.to_vec(), p.to_vec(), l.to_vec())
}

struct DotMaskCtx<'k> {
    q_row_ptr: Def<'k, Reg64>,
    k_ptr: Def<'k, Reg64>,
    kv_head_row_base: Def<'k, Reg32>,
    seq_src: Source<'k, Reg32>,
    i: Def<'k, Reg32>,
    d_lim: Def<'k, Reg32>,
    mask: OnlineMask,
    fault: OnlineFault,
}

struct DotMaskOut<'k> {
    k_row: Def<'k, Reg32>,
    score: Def<'k, RegF32>,
    mask_pred: Option<Def<'k, Pred>>,
}

fn emit_dot_and_mask<'k>(
    k: &mut Kernel<'k>,
    ctx: DotMaskCtx<'k>,
    j: Def<'k, Reg32>,
    k_row_r: Reg<'k, Reg32>,
    score_r: Reg<'k, RegF32>,
) -> Result<DotMaskOut<'k>> {
    let k_row = k.mad_lo_u32(k_row_r, ctx.kv_head_row_base, ctx.seq_src, j)?;
    let k_off_rd = k.rd()?;
    let k_row_rd = k.rd()?;
    let k_off = k.mul_wide_u32(k_off_rd, k_row, 256)?;
    let k_row_ptr = k.add_u64(k_row_rd, ctx.k_ptr, k_off)?;

    let d0_r = k.r()?;
    let d0 = k.mov_u32(d0_r, 0)?;
    let acc0 = k.mov_f32(score_r, 0u32)?;
    let (_, (_, [dot])) = k.while_lt_u32(d0, ctx.d_lim, 1, ([], [acc0]), |k, d, ([], [acc])| {
        let off_rd = k.rd()?;
        let qa_rd = k.rd()?;
        let ka_rd = k.rd()?;
        let qv_r = k.f32()?;
        let kv_r = k.f32()?;
        let off = k.mul_wide_u32(off_rd, d, 2)?;
        let qa = k.add_u64(qa_rd, ctx.q_row_ptr, off)?;
        let qv = k.ld_global_bf16_to_f32(qv_r, qa)?;
        let ka = k.add_u64(ka_rd, k_row_ptr, off)?;
        let kv = k.ld_global_bf16_to_f32(kv_r, ka)?;
        let next_acc = k.fma_rn_f32(acc.reg(), qv, kv, acc)?;
        Ok(([], [next_acc]))
    })?;

    let score = k.mul_rn_f32(
        dot.reg(),
        dot,
        Source::Rounded {
            value: Constant::InvSqrt { n: 128 },
            bits: INV_SQRT_128,
        },
    )?;

    let mask_pred = if ctx.fault == OnlineFault::OmitMask {
        None
    } else {
        match ctx.mask {
            OnlineMask::Full => None,
            OnlineMask::Causal => {
                let mp = k.pred()?;
                let cmp = if ctx.fault == OnlineFault::OffByOneCausalGe {
                    CmpOp::Ge
                } else {
                    CmpOp::Gt
                };
                Some(k.setp_u32(mp, cmp, j, ctx.i)?)
            }
            OnlineMask::SlidingWindow(window) => {
                let diff_r = k.r()?;
                let diff = k.sub_u32(diff_r, ctx.i, j)?;
                let mp = k.pred()?;
                Some(k.setp_u32(mp, CmpOp::Ge, diff, window)?)
            }
        }
    };
    Ok(DotMaskOut {
        k_row,
        score,
        mask_pred,
    })
}

fn emit_md_online_body<'k>(
    k: &mut Kernel<'k>,
    cfg: MdOnlineGqaCfg,
    q_ptr: Def<'k, Reg64>,
    k_ptr: Def<'k, Reg64>,
    v_ptr: Def<'k, Reg64>,
    o_ptr: Def<'k, Reg64>,
    seq_reg: Option<Def<'k, Reg32>>,
) -> Result<()> {
    let tid_r = k.r()?;
    let i_r = k.r()?;
    let h_r = k.r()?;
    let b_r = k.r()?;
    let g_r = k.r()?;
    let bh_r = k.r()?;
    let bg_r = k.r()?;
    let qrow_r = k.r()?;

    let (i_sp, h_sp) = if cfg.swap_xy {
        (SpecialReg::CtaIdY, SpecialReg::CtaIdX)
    } else {
        (SpecialReg::CtaIdX, SpecialReg::CtaIdY)
    };
    let tid = k.read_special(tid_r, SpecialReg::TidX)?;
    let i = k.read_special(i_r, i_sp)?;
    let h = k.read_special(h_r, h_sp)?;
    let b = k.read_special(b_r, SpecialReg::CtaIdZ)?;

    let gsh = if cfg.fault == OnlineFault::WrongGqaGroupShift {
        (cfg.spec.heads / cfg.spec.kv_heads).ilog2() + 1
    } else {
        (cfg.spec.heads / cfg.spec.kv_heads).ilog2()
    };
    let g = k.shr_u32(g_r, h, gsh)?;
    let bh = k.mad_lo_u32(bh_r, b, cfg.spec.heads, h)?;
    let bg = k.mad_lo_u32(bg_r, b, cfg.spec.kv_heads, g)?;

    let seq_src: Source<'k, Reg32> = match seq_reg {
        Some(r) => r.into(),
        None => cfg.seq_const.expect("const seq").into(),
    };
    let q_row = k.mad_lo_u32(qrow_r, bh, seq_src, i)?;

    let (out_row_bytes, out_col_bytes) = match cfg.spec.out_dtype {
        Storage::F32 => (512u32, 4u32),
        Storage::Bf16 => (256u32, 2u32),
        other => panic!("unsupported out_dtype {other:?}"),
    };

    let q_off_rd = k.rd()?;
    let q_row_rd = k.rd()?;
    let o_off_rd = k.rd()?;
    let o_row_rd = k.rd()?;
    let v_col_rd = k.rd()?;
    let o_col_rd = k.rd()?;
    let o_addr_rd = k.rd()?;

    let q_off = k.mul_wide_u32(q_off_rd, q_row, 256)?;
    let q_row_ptr = k.add_u64(q_row_rd, q_ptr, q_off)?;
    let o_off = k.mul_wide_u32(o_off_rd, q_row, out_row_bytes)?;
    let o_row_ptr = k.add_u64(o_row_rd, o_ptr, o_off)?;
    let v_col_off = k.mul_wide_u32(v_col_rd, tid, 2)?;
    let o_col_off = k.mul_wide_u32(o_col_rd, tid, out_col_bytes)?;
    let o_addr = k.add_u64(o_addr_rd, o_row_ptr, o_col_off)?;

    let d_lim_r = k.r()?;
    let d_lim_val = if cfg.fault == OnlineFault::OmitHalfDot {
        64u32
    } else {
        128u32
    };
    let d_lim = k.mov_u32(d_lim_r, d_lim_val)?;

    let s_lim = match seq_reg {
        Some(r) => r,
        None => {
            let sr = k.r()?;
            let s_val = cfg.seq_const.expect("const seq");
            let eff = if cfg.fault == OnlineFault::SkipLastTile {
                s_val - cfg.bc
            } else {
                s_val
            };
            k.mov_u32(sr, eff)?
        }
    };

    let m_r = k.f32()?;
    let num_r = k.f32()?;
    let mass_r = k.f32()?;
    let m0 = k.mov_f32(m_r, NEG_16)?;
    let num0 = k.mov_f32(num_r, 0u32)?;
    let mass0 = k.mov_f32(mass_r, 0u32)?;
    let tj0_r = k.r()?;
    let tj0 = k.mov_u32(tj0_r, 0)?;

    let (_, (_, [_, num_out, mass_out])) = k.while_lt_u32(
        tj0,
        s_lim,
        cfg.bc,
        ([], [m0, num0, mass0]),
        |k, tj, ([], [m, num, mass])| {
            let tend_r = k.r()?;
            let tend = k.add_u32(tend_r, tj, cfg.bc)?;
            let tend = if cfg.has_min {
                k.min_u32(tend.reg(), tend, s_lim)?
            } else {
                tend
            };
            let m_prev_r = k.f32()?;
            let m_prev = k.mov_f32(m_prev_r, m)?;

            // Pass 1 over current Bc tile: update running max `m`.
            let j1_r = k.r()?;
            let j1 = k.mov_u32(j1_r, tj)?;
            let (_, (_, [m_new])) =
                k.while_lt_u32(j1, tend, 1, ([], [m]), |k, j, ([], [cur_m])| {
                    let kr_r = k.r()?;
                    let sc_r = k.f32()?;
                    let DotMaskOut {
                        score,
                        mask_pred: mp,
                        ..
                    } = emit_dot_and_mask(
                        k,
                        DotMaskCtx {
                            q_row_ptr,
                            k_ptr,
                            kv_head_row_base: bg,
                            seq_src,
                            i,
                            d_lim,
                            mask: cfg.spec.mask,
                            fault: cfg.fault,
                        },
                        j,
                        kr_r,
                        sc_r,
                    )?;
                    let masked = match mp {
                        Some(p) => k.selp_f32(score.reg(), cur_m, score, p)?,
                        None => score,
                    };
                    let next_m = k.max_f32(cur_m.reg(), cur_m, masked)?;
                    Ok(([], [next_m]))
                })?;

            // Online-softmax rescale factor: exp2((m_prev - m_new) * log2(e)).
            let delta_r = k.f32()?;
            let delta = if cfg.fault == OnlineFault::BrokenExp2Rescale {
                // Wrong sign: m_new - m_prev instead of m_prev - m_new.
                k.sub_rn_f32(delta_r, m_new, m_prev)?
            } else {
                k.sub_rn_f32(delta_r, m_prev, m_new)?
            };
            let delta = k.mul_rn_f32(
                delta.reg(),
                delta,
                Source::Rounded {
                    value: Constant::InvLog { n: 2 },
                    bits: INV_LOG2,
                },
            )?;
            let alpha = k.ex2_approx_ftz_f32(delta.reg(), delta)?;
            let num_rescaled = k.mul_rn_f32(num.reg(), num, alpha)?;
            let mass_rescaled = k.mul_rn_f32(mass.reg(), mass, alpha)?;

            // Pass 2 over current Bc tile: accumulate exp2((s - m_new)*log2(e)) * V and mass.
            let j2_r = k.r()?;
            let j2 = k.mov_u32(j2_r, tj)?;
            let (_, (_, [num_next, mass_next])) = k.while_lt_u32(
                j2,
                tend,
                1,
                ([], [num_rescaled, mass_rescaled]),
                |k, j, ([], [cur_num, cur_mass])| {
                    let kr_r = k.r()?;
                    let sc_r = k.f32()?;
                    let DotMaskOut {
                        k_row,
                        score,
                        mask_pred: mp,
                    } = emit_dot_and_mask(
                        k,
                        DotMaskCtx {
                            q_row_ptr,
                            k_ptr,
                            kv_head_row_base: bg,
                            seq_src,
                            i,
                            d_lim,
                            mask: cfg.spec.mask,
                            fault: cfg.fault,
                        },
                        j,
                        kr_r,
                        sc_r,
                    )?;
                    let v_off_rd = k.rd()?;
                    let v_row_rd = k.rd()?;
                    let v_addr_rd = k.rd()?;
                    let v_val_r = k.f32()?;
                    let v_off = k.mul_wide_u32(v_off_rd, k_row, 256)?;
                    let v_row = k.add_u64(v_row_rd, v_ptr, v_off)?;
                    let v_addr = k.add_u64(v_addr_rd, v_row, v_col_off)?;
                    let v_val = k.ld_global_bf16_to_f32(v_val_r, v_addr)?;

                    let shifted = match mp {
                        Some(p) => k.selp_f32(score.reg(), m_new, score, p)?,
                        None => score,
                    };
                    let shifted = k.sub_rn_f32(shifted.reg(), shifted, m_new)?;
                    let scaled = k.mul_rn_f32(
                        shifted.reg(),
                        shifted,
                        Source::Rounded {
                            value: Constant::InvLog { n: 2 },
                            bits: INV_LOG2,
                        },
                    )?;
                    let w = k.ex2_approx_ftz_f32(scaled.reg(), scaled)?;
                    let w = match mp {
                        Some(p) => k.selp_f32(w.reg(), 0u32, w, p)?,
                        None => w,
                    };
                    let n2 = k.fma_rn_f32(cur_num.reg(), w, v_val, cur_num)?;
                    let l2 = k.add_rn_f32(cur_mass.reg(), cur_mass, w)?;
                    Ok(([], [n2, l2]))
                },
            )?;

            Ok(([], [m_new, num_next, mass_next]))
        },
    )?;

    let inv_mass = k.rcp_approx_ftz_f32(mass_out.reg(), mass_out)?;
    let out_val = k.mul_rn_f32(num_out.reg(), num_out, inv_mass)?;
    match cfg.spec.out_dtype {
        Storage::F32 => k.st_global_f32(o_addr, out_val),
        Storage::Bf16 => k.st_global_f32_as_bf16(o_addr, out_val),
        _ => unreachable!(),
    }
}

// ============================================================================
// 1D flattened `[H * S * 128]` Causal GQA authored 100% via `verimath::#[function]`
// ============================================================================

const FLAT_HEADS: u32 = 4;
const FLAT_KV_HEADS: u32 = 2;
const FLAT_SEQ: u32 = 128;
const FLAT_D: u32 = 128;

#[function(outputs(o))]
pub fn flat1d_causal_gqa_s128_kv2(
    q: Value<Real, 1>,
    k: Value<Real, 1>,
    v: Value<Real, 1>,
) -> Value<Real, 1> {
    let pair = q.indices_in(u64::from(FLAT_HEADS * FLAT_SEQ * FLAT_SEQ));
    let s = pair.integer_like(FLAT_SEQ.into());
    let width = pair.integer_like(FLAT_D.into());
    let query = pair.floor_div(s);
    let i = query.floor_mod(s);
    let j = pair.floor_mod(s);
    let group = query
        .floor_div(s)
        .floor_div(pair.integer_like((FLAT_HEADS / FLAT_KV_HEADS).into()));
    let key = group * s + j;
    let q_base = query * width;
    let k_base = key * width;
    let dimension = width.real();
    let zero = dimension.dyadic_like(CoreDy { m: 0, e: 0 });
    let dot = zero.fold(0..FLAT_D.into(), |d, acc| {
        acc + q.at(q_base + d) * k.at(k_base + d)
    });
    let weight = i.less(j).select(zero, (dot / dimension.sqrt()).exp());

    let out = q.indices();
    let width = out.integer_like(FLAT_D.into());
    let first = out.floor_div(width) * out.integer_like(FLAT_SEQ.into());
    let component = out.floor_mod(width);
    let zero = q.dyadic_like(CoreDy { m: 0, e: 0 });
    let numerator = zero.fold(0..FLAT_SEQ.into(), |j, acc| {
        let p = first + j;
        acc + weight.at(p) * v.at(key.at(p) * width + component)
    });
    let denominator = zero.fold(0..FLAT_SEQ.into(), |j, acc| acc + weight.at(first + j));
    numerator / denominator
}

pub fn build_flat1d_online_gqa(target: TargetArch, bc: u32) -> verikernel::Submission {
    let range = CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let q_tensor = Tensor::bf16([u64::from(FLAT_HEADS * FLAT_SEQ * FLAT_D)]);
    let kv_tensor = Tensor::bf16([u64::from(FLAT_KV_HEADS * FLAT_SEQ * FLAT_D)]).range(range);
    let contract = Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 51, e: -10 },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    });
    let op = flat1d_causal_gqa_s128_kv2::freeze(
        flat1d_causal_gqa_s128_kv2::Tensors {
            q: q_tensor.range(range),
            k: kv_tensor,
            v: kv_tensor,
            o: q_tensor,
        },
        contract,
    )
    .expect("freeze flat1d causal gqa");

    let launch = Launch {
        entry: "flat1d_online_causal_gqa",
        target,
        grid: [u64::from(FLAT_HEADS * FLAT_SEQ), 1, 1],
        block: [128, 1, 1],
    };

    build(&op, launch, |k, op| {
        let p = op.ports();
        let (q_rd, k_rd, v_rd, o_rd) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
        let q_ptr = k.ld_param_u64(q_rd, p.q)?;
        let k_ptr = k.ld_param_u64(k_rd, p.k)?;
        let v_ptr = k.ld_param_u64(v_rd, p.v)?;
        let o_ptr = k.ld_param_u64(o_rd, p.o)?;

        let cta_r = k.r()?;
        let tid_r = k.r()?;
        let h_r = k.r()?;
        let i_r = k.r()?;
        let g_r = k.r()?;
        let qrow_r = k.r()?;

        let cta = k.read_special(cta_r, SpecialReg::CtaIdX)?;
        let tid = k.read_special(tid_r, SpecialReg::TidX)?;
        let h = k.and_b32(h_r, cta, FLAT_HEADS - 1)?;
        let i = k.shr_u32(i_r, cta, FLAT_HEADS.ilog2())?;
        let g = k.shr_u32(g_r, h, (FLAT_HEADS / FLAT_KV_HEADS).ilog2())?;
        let q_row = k.mad_lo_u32(qrow_r, h, FLAT_SEQ, i)?;

        let q_off_rd = k.rd()?;
        let q_row_rd = k.rd()?;
        let o_off_rd = k.rd()?;
        let o_row_rd = k.rd()?;
        let v_col_rd = k.rd()?;
        let o_addr_rd = k.rd()?;

        let q_off = k.mul_wide_u32(q_off_rd, q_row, 256)?;
        let q_row_ptr = k.add_u64(q_row_rd, q_ptr, q_off)?;
        let o_off = k.mul_wide_u32(o_off_rd, q_row, 256)?;
        let o_row_ptr = k.add_u64(o_row_rd, o_ptr, o_off)?;
        let v_col_off = k.mul_wide_u32(v_col_rd, tid, 2)?;
        let o_addr = k.add_u64(o_addr_rd, o_row_ptr, v_col_off)?;

        let d_lim_r = k.r()?;
        let s_lim_r = k.r()?;
        let d_lim = k.mov_u32(d_lim_r, FLAT_D)?;
        let s_lim = k.mov_u32(s_lim_r, FLAT_SEQ)?;

        let m_r = k.f32()?;
        let num_r = k.f32()?;
        let mass_r = k.f32()?;
        let m0 = k.mov_f32(m_r, NEG_16)?;
        let num0 = k.mov_f32(num_r, 0u32)?;
        let mass0 = k.mov_f32(mass_r, 0u32)?;
        let tj0_r = k.r()?;
        let tj0 = k.mov_u32(tj0_r, 0)?;

        let (_, (_, [_, num_out, mass_out])) = k.while_lt_u32(
            tj0,
            s_lim,
            bc,
            ([], [m0, num0, mass0]),
            |k, tj, ([], [m, num, mass])| {
                let tend_r = k.r()?;
                let tend = k.add_u32(tend_r, tj, bc)?;
                let m_prev_r = k.f32()?;
                let m_prev = k.mov_f32(m_prev_r, m)?;

                let j1_r = k.r()?;
                let j1 = k.mov_u32(j1_r, tj)?;
                let (_, (_, [m_new])) =
                    k.while_lt_u32(j1, tend, 1, ([], [m]), |k, j, ([], [cur_m])| {
                        let kr_r = k.r()?;
                        let sc_r = k.f32()?;
                        let DotMaskOut {
                            score,
                            mask_pred: mp,
                            ..
                        } = emit_dot_and_mask(
                            k,
                            DotMaskCtx {
                                q_row_ptr,
                                k_ptr,
                                kv_head_row_base: g,
                                seq_src: FLAT_SEQ.into(),
                                i,
                                d_lim,
                                mask: OnlineMask::Causal,
                                fault: OnlineFault::None,
                            },
                            j,
                            kr_r,
                            sc_r,
                        )?;
                        let p = mp.expect("causal pred");
                        let masked = k.selp_f32(score.reg(), cur_m, score, p)?;
                        let next_m = k.max_f32(cur_m.reg(), cur_m, masked)?;
                        Ok(([], [next_m]))
                    })?;

                let delta_r = k.f32()?;
                let delta = k.sub_rn_f32(delta_r, m_prev, m_new)?;
                let delta = k.mul_rn_f32(
                    delta.reg(),
                    delta,
                    Source::Rounded {
                        value: Constant::InvLog { n: 2 },
                        bits: INV_LOG2,
                    },
                )?;
                let alpha = k.ex2_approx_ftz_f32(delta.reg(), delta)?;
                let num_rescaled = k.mul_rn_f32(num.reg(), num, alpha)?;
                let mass_rescaled = k.mul_rn_f32(mass.reg(), mass, alpha)?;

                let j2_r = k.r()?;
                let j2 = k.mov_u32(j2_r, tj)?;
                let (_, (_, [num_next, mass_next])) = k.while_lt_u32(
                    j2,
                    tend,
                    1,
                    ([], [num_rescaled, mass_rescaled]),
                    |k, j, ([], [cur_num, cur_mass])| {
                        let kr_r = k.r()?;
                        let sc_r = k.f32()?;
                        let DotMaskOut {
                            k_row,
                            score,
                            mask_pred: mp,
                        } = emit_dot_and_mask(
                            k,
                            DotMaskCtx {
                                q_row_ptr,
                                k_ptr,
                                kv_head_row_base: g,
                                seq_src: FLAT_SEQ.into(),
                                i,
                                d_lim,
                                mask: OnlineMask::Causal,
                                fault: OnlineFault::None,
                            },
                            j,
                            kr_r,
                            sc_r,
                        )?;
                        let p = mp.expect("causal pred");
                        let v_off_rd = k.rd()?;
                        let v_row_rd = k.rd()?;
                        let v_addr_rd = k.rd()?;
                        let v_val_r = k.f32()?;
                        let v_off = k.mul_wide_u32(v_off_rd, k_row, 256)?;
                        let v_row = k.add_u64(v_row_rd, v_ptr, v_off)?;
                        let v_addr = k.add_u64(v_addr_rd, v_row, v_col_off)?;
                        let v_val = k.ld_global_bf16_to_f32(v_val_r, v_addr)?;

                        let shifted = k.selp_f32(score.reg(), m_new, score, p)?;
                        let shifted = k.sub_rn_f32(shifted.reg(), shifted, m_new)?;
                        let scaled = k.mul_rn_f32(
                            shifted.reg(),
                            shifted,
                            Source::Rounded {
                                value: Constant::InvLog { n: 2 },
                                bits: INV_LOG2,
                            },
                        )?;
                        let w = k.ex2_approx_ftz_f32(scaled.reg(), scaled)?;
                        let w = k.selp_f32(w.reg(), 0u32, w, p)?;
                        let n2 = k.fma_rn_f32(cur_num.reg(), w, v_val, cur_num)?;
                        let l2 = k.add_rn_f32(cur_mass.reg(), cur_mass, w)?;
                        Ok(([], [n2, l2]))
                    },
                )?;

                Ok(([], [m_new, num_next, mass_next]))
            },
        )?;

        let inv_mass = k.rcp_approx_ftz_f32(mass_out.reg(), mass_out)?;
        let out_val = k.mul_rn_f32(num_out.reg(), num_out, inv_mass)?;
        k.st_global_f32_as_bf16(o_addr, out_val)
    })
    .expect("build flat1d online causal gqa")
}

#[test]
fn blackwell_sm120a_md_online_causal_gqa_passes_under_50ms() {
    let (s, p, l) = build_md_online_gqa(MdOnlineGqaCfg::sm120a_causal_gqa());
    let _ = verify_pass_timed("sm120a_md_online_causal_gqa_bc32_bf16", &s, &p, &l);
}

#[test]
fn hopper_sm90a_md_online_causal_gqa_sym_tail_passes_under_50ms() {
    let (s, p, l) = build_md_online_gqa(MdOnlineGqaCfg::sm90a_causal_sym_tail_variant());
    let _ = verify_pass_timed("sm90a_md_online_causal_gqa_sym_bc64_min_f32", &s, &p, &l);
}

#[test]
fn blackwell_sm120a_md_online_full_gqa_passes_under_50ms() {
    let mut cfg = MdOnlineGqaCfg::sm120a_causal_gqa();
    cfg.entry = "online_gqa_full_sm120a";
    cfg.spec.mask = OnlineMask::Full;
    cfg.bc = 16;
    let (s, p, l) = build_md_online_gqa(cfg);
    let _ = verify_pass_timed("sm120a_md_online_full_gqa_bc16_bf16", &s, &p, &l);
}

#[test]
fn flat1d_verimath_macro_online_causal_gqa_passes_both_targets_under_50ms() {
    for (target, tag) in [
        (TargetArch::Sm90a, "sm90a_flat1d_verimath_online_gqa_bc32"),
        (TargetArch::Sm120a, "sm120a_flat1d_verimath_online_gqa_bc32"),
    ] {
        let sub = build_flat1d_online_gqa(target, 32);
        let (s, p, l) = sub.frames();
        let _ = verify_pass_timed(tag, s, p, l);
    }
}
