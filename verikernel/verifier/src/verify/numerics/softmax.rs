//! Online-softmax and tiled FlashAttention algebraic tag tracking, denominator/accumulator
//! recurrence detection, coupled score-sensitivity + recurrence error bounds, and epilogue quotient clamping.

use super::domain::{BlockState, FloatInterval, RegVal, dy_ex2_up, range_abs_max, range_abs_min};
use super::error::{ErrorEnvelope, ln2_up, log2e_up};
use super::loops::{LoopRecurrence, LoopTripBounds};
use super::transfer::{
    FloatOpEnv, TransferCtx, eval_add_est, eval_float_operand, eval_mma_dot_unrounded,
    eval_mma_subnormal_abs, eval_operand_reg_val, eval_real_add_unrounded, eval_real_mul_unrounded,
    eval_wgmma_ab_intervals, eval_wgmma_dot_unrounded, eval_wgmma_subnormal_abs, inst_float_format,
    is_float_inst,
};
use crate::hw_numerics::{
    Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, SfuOp, mma_step_error, sfu_envelope,
    wgmma_step_error,
};
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst, WgmmaDescriptor};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::DType;

/// Online-softmax algebraic structure tag tracked across CFG edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SoftmaxTag {
    /// Result of `shfl.sync.bfly` with power-of-two `xor_mask`, full-warp clamp, and `0xffff_ffff` mask.
    ShflBfly { src_reg: String, xor_mask: u32 },
    /// Intra-tile maximum over leaf score registers and warp-butterfly XOR masks (both unioned).
    TileMax {
        leaf_scores: BTreeSet<String>,
        shfl_masks: BTreeSet<u32>,
    },
    /// Result of `max(m_old, score_or_tile_max)`.
    MaxOf {
        m_old: Option<String>,
        required_scores: BTreeSet<String>,
        live_scores: BTreeSet<String>,
        required_shfl_masks: BTreeSet<u32>,
        /// Tightest known finite lower bound across the score operands entering this `max`.
        score_lo: Option<Dy>,
        /// Worst-case base-2 or base-e score absolute error across the score leaves (`None` if unknown).
        score_max_err: Option<Dy>,
    },
    /// Difference `m_old - m_new` (optionally multiplied by verified `log2(e)` factor with relative error).
    AlphaDiff {
        m_new: String,
        log2e_scale_rel: Option<Dy>,
    },
    /// Difference `score - m_new` (optionally multiplied by verified `log2(e)` factor with relative error).
    ProbDiff {
        m_new: String,
        score: String,
        log2e_scale_rel: Option<Dy>,
        score_max_err: Option<Dy>,
    },
    /// `ex2(m_old - m_new)`.
    Alpha {
        m_new: String,
        ex2_fmt: FloatFormat,
        ex2_ftz: bool,
        log2e_scale_rel: Option<Dy>,
    },
    /// Sum / warp-butterfly reduction of `ex2(score - m_new)` terms.
    Prob {
        m_new: String,
        covered_scores: BTreeSet<String>,
        covered_shfl_masks: BTreeSet<u32>,
        ex2_fmt: FloatFormat,
        ex2_ftz: bool,
        log2e_scale_rel: Option<Dy>,
        num_terms: u64,
        red_depth: u64,
        score_max_err: Option<Dy>,
    },
    /// Packed `bf16x2`/`f16x2` probability weights cast from `Prob` registers for `PV` MMA.
    PackedProb {
        m_new: String,
        u_cast: Dy,
        eta_cast: Dy,
    },
    /// Intermediate `l_old * alpha`.
    ScaledDenom { m_new: String, l_was_valid: bool },
    /// Coupled online-softmax denominator `l` after a verified loop or row-softmax reduction.
    CoupledDenom { group_id: u64 },
    /// Reciprocal `rcp(l)` or `1.0 / l` of a coupled online-softmax denominator.
    CoupledInvDenom {
        group_id: u64,
        inv_rel: Dy,
        inv_abs: Dy,
    },
    /// Coupled online-softmax numerator `O` matching `CoupledDenom { group_id }`.
    CoupledAccum {
        group_id: u64,
        summary: CoupledSoftmaxSummary,
    },
}

/// Quantitative metadata for a coupled online-softmax denominator recurrence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SoftmaxDenomMeta {
    pub(super) m_new: String,
    pub(super) ex2_fmt: FloatFormat,
    pub(super) ex2_ftz: bool,
    pub(super) log2e_scale_rel: Option<Dy>,
    pub(super) zero_init: bool,
    pub(super) tile_keys: u64,
    pub(super) rowsum_depth: u64,
    pub(super) score_eps_s: Option<Dy>,
    pub(super) u_acc_l: Dy,
    pub(super) eta_acc_l: Dy,
}

/// Quantitative metadata for a coupled online-softmax numerator accumulator recurrence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SoftmaxAccumMeta {
    pub(super) m_new: String,
    pub(super) zero_init: bool,
    pub(super) u_p: Dy,
    pub(super) eta_p_cast: Dy,
    pub(super) u_scale: Dy,
    pub(super) eta_scale: Dy,
    pub(super) pv_steps_per_tile: u64,
    pub(super) rho_step: Dy,
    pub(super) eta_step: Dy,
    pub(super) v_bounds: Option<(Dy, Dy, Dy)>, // `(v_lo, v_hi, eps_v)`
}

/// Denominator parameters extracted from a coupled online-softmax loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CoupledDenomParams {
    /// Maximum number of loop trips `T` (`>= 1`).
    pub(super) max_trips: u64,
    /// Keys per tile (`B_c >= 1`).
    pub(super) tile_keys: u64,
    /// Row-sum reduction depth `d_red` within one tile (`0` for scalar, `ceil(log2 B_c)` for butterfly).
    pub(super) rowsum_depth: u64,
    /// Base-`e` score absolute error `eps_s >= |s_tilde_j - s*_j|`.
    pub(super) eps_s: Dy,
    /// Base-2 difference relative/absolute rounding parameters `(beta_z, eta_z)`.
    pub(super) beta_z: Dy,
    pub(super) eta_z: Dy,
    /// `ex2.approx` SFU envelope `(rho_ex2, eta_ex2)`.
    pub(super) rho_ex2: Dy,
    pub(super) eta_ex2: Dy,
    /// Denominator accumulator update rounding `(u_acc_l, eta_acc_l)`.
    pub(super) u_acc_l: Dy,
    pub(super) eta_acc_l: Dy,
}

/// Closed-form denominator error summary shared across all numerator accumulators in a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CoupledDenomSummary {
    pub(super) max_trips: u64,
    pub(super) tile_keys: u64,
    pub(super) eps_s: Dy,
    pub(super) rho_p: Dy,
    pub(super) eta_p: Dy,
    pub(super) rho_alpha: Dy,
    /// Standalone relative error of `l_hw` relative to ideal `L_T*(s*)` (for `l` / `lse`).
    pub(super) denom_rel_ideal: Dy,
    /// Relative error of `l_hw` relative to hardware-score `L_T*(s_tilde)` (`< 1`).
    pub(super) delta_l: Dy,
}

/// Accumulator-specific parameters for one numerator `O` coupled to a [`CoupledDenomSummary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CoupledAccumParams {
    /// Optional quantization error `(u_p, eta_p_cast)` when casting/multiplying `P` before `PV`.
    pub(super) u_p: Dy,
    pub(super) eta_p_cast: Dy,
    /// Rescaling multiply error `(u_scale, eta_scale)` (`0` when fused into `fma`, `(u_f32, eta_f32)` for `mul+mma`).
    pub(super) u_scale: Dy,
    pub(super) eta_scale: Dy,
    /// Number of `PV` accumulation steps per tile (`1` for scalar FMA, `m_K` for tiled MMA).
    pub(super) pv_steps_per_tile: u64,
    /// Per-step `PV` accumulation rounding `(rho_step, eta_step)`.
    pub(super) rho_step: Dy,
    pub(super) eta_step: Dy,
    /// Value operand error `eps_v >= |v_hw - v*|` and ideal bounds `[v_lo, v_hi]`.
    pub(super) eps_v: Dy,
    pub(super) v_lo: Dy,
    pub(super) v_hi: Dy,
}

/// Closed-form coupled online-softmax error summary for a matched `(O, l)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CoupledSoftmaxSummary {
    /// Relative error of `l_hw` relative to hardware-score `L_T*(s_tilde)` (`< 1`).
    pub(super) delta_l: Dy,
    /// Convex-combination score/value sensitivity `e_score_sens = eps_v + min(eps_s, 2) * V_span`.
    pub(super) e_score_sens: Dy,
    /// Recurrence numerator bound `delta_u = mu_T * V_max_hw + xi_T`.
    pub(super) delta_u: Dy,
    pub(super) v_lo: Dy,
    pub(super) v_hi: Dy,
    pub(super) v_max_hw: Dy,
}

/// Forms of online-softmax denominator updates (`fma(l, alpha, p)` or `add(l * alpha, p)`).
pub(super) enum SoftmaxDenomUpdate<'a> {
    Fma {
        a: &'a Operand,
        b: &'a Operand,
        c: &'a Operand,
        ba: &'a FloatInterval,
        bb: &'a FloatInterval,
        bc: &'a FloatInterval,
    },
    Add {
        a: &'a Operand,
        b: &'a Operand,
        ba: &'a FloatInterval,
        bb: &'a FloatInterval,
    },
}

pub(super) fn score_leaves_and_masks(
    reg: &str,
    tags: &BTreeMap<String, SoftmaxTag>,
) -> (BTreeSet<String>, BTreeSet<u32>) {
    if let Some(SoftmaxTag::TileMax {
        leaf_scores,
        shfl_masks,
    }) = tags.get(reg)
    {
        (leaf_scores.clone(), shfl_masks.clone())
    } else {
        let mut set = BTreeSet::new();
        set.insert(reg.to_string());
        (set, BTreeSet::new())
    }
}

pub(super) fn invalidate_stale_softmax_tags(
    tags: &mut BTreeMap<String, SoftmaxTag>,
    written_reg: &str,
) {
    let mut to_remove = Vec::new();
    for (k, tag) in tags.iter_mut() {
        if k == written_reg {
            continue;
        }
        match tag {
            SoftmaxTag::ShflBfly { src_reg, .. } if src_reg == written_reg => {
                to_remove.push(k.clone());
            }
            SoftmaxTag::TileMax { leaf_scores, .. } if leaf_scores.contains(written_reg) => {
                to_remove.push(k.clone());
            }
            SoftmaxTag::MaxOf {
                m_old, live_scores, ..
            } => {
                if m_old.as_deref() == Some(written_reg) {
                    *m_old = None;
                }
                live_scores.remove(written_reg);
            }
            SoftmaxTag::AlphaDiff { m_new, .. }
            | SoftmaxTag::ProbDiff { m_new, .. }
            | SoftmaxTag::Alpha { m_new, .. }
            | SoftmaxTag::Prob { m_new, .. }
            | SoftmaxTag::PackedProb { m_new, .. }
            | SoftmaxTag::ScaledDenom { m_new, .. }
                if m_new == written_reg =>
            {
                to_remove.push(k.clone());
            }
            _ => {}
        }
    }
    for k in to_remove {
        tags.remove(&k);
    }
}

/// Merges two `log2(e)` scaling provenance tags; returns `None` if one is post-scaled and the
/// other is pre-scaled (base-2 vs base-e mismatch).
pub(super) fn merge_log2e_scale_rel(a: Option<Dy>, b: Option<Dy>) -> Option<Option<Dy>> {
    match (a, b) {
        (None, None) => Some(None),
        (Some(r1), Some(r2)) => Some(Some(r1.max(r2))),
        _ => None,
    }
}

/// Returns `true` iff `est` is proven to be exact zero (`hw == 0.0` and `ideal == 0.0` with zero error).
pub(super) fn is_exact_zero_init(est: &FloatInterval) -> bool {
    est.is_strictly_finite()
        && est.finite_range == Some((Dy::ZERO, Dy::ZERO))
        && est.err.is_some_and(|e| {
            e.max_abs_err.is_zero() && e.ideal_lo.is_zero() && e.ideal_hi.is_zero()
        })
}

pub(super) fn prob_covers_max_of(
    m_new: &str,
    covered_scores: &BTreeSet<String>,
    covered_shfl_masks: &BTreeSet<u32>,
    st: &BlockState,
) -> bool {
    let Some(SoftmaxTag::MaxOf {
        required_scores,
        required_shfl_masks,
        ..
    }) = st.tags.get(m_new)
    else {
        return false;
    };
    covered_scores == required_scores && required_shfl_masks.is_subset(covered_shfl_masks)
}

/// Validates whether `l_old` and `m_new` satisfy the online-softmax denominator base invariant.
/// Under explicit `ValueRange` bounds, finite sentinels `m_0` (read from `m_old_st`) must satisfy
/// `m_0.hi <= score_lo` so at least one `score - m_new == 0` term guarantees `l_new >= 1.0`.
pub(super) fn online_softmax_l_init_valid(
    lb: &FloatInterval,
    m_new: &str,
    fmt: FloatFormat,
    st: &BlockState,
    m_old_st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> bool {
    if lb.pos_lb(Dy::ONE).is_some() {
        return true;
    }
    if !lb.non_neg() {
        return false;
    }
    let Some(mb) = st.regs.get(m_new).and_then(|rv| rv.as_float_interval(fmt)) else {
        return false;
    };
    if !ctx.spec.has_explicit_numerics_bounds() {
        return mb.is_neg_sentinel;
    }
    let Some(SoftmaxTag::MaxOf {
        m_old, score_lo, ..
    }) = st.tags.get(m_new)
    else {
        return false;
    };
    let Some(m_old_reg) = m_old else {
        return mb.is_neg_sentinel;
    };
    let Some(m_old_est) = m_old_st
        .regs
        .get(m_old_reg)
        .and_then(|rv| rv.as_float_interval(fmt))
    else {
        return false;
    };
    if m_old_est.is_pure_neg_inf() {
        return true;
    }
    if let (Some((_, m0_hi)), Some(s_lo)) = (m_old_est.finite_range, *score_lo) {
        return !m_old_est.may_pos_inf() && !m_old_est.may_be_nan() && m0_hi <= s_lo;
    }
    false
}

/// Unified transfer for fused `fma(l, alpha, p)` and unfused `add(l * alpha, p)` online-softmax
/// denominator updates, enforcing the `l_new >= 1.0` invariant once `p` covers `m_new`.
pub(super) fn try_online_softmax_denom_update(
    update: SoftmaxDenomUpdate<'_>,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    env: FloatOpEnv,
) -> Option<FloatInterval> {
    let mut sum = match update {
        SoftmaxDenomUpdate::Fma {
            a,
            b,
            c,
            ba,
            bb,
            bc,
        } => {
            let Operand::Reg(rc) = c else {
                return None;
            };
            let SoftmaxTag::Prob {
                m_new: m_p,
                covered_scores,
                covered_shfl_masks,
                ..
            } = st.tags.get(rc)?
            else {
                return None;
            };
            if !prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st) {
                return None;
            }
            let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
                return None;
            };
            let check_pair =
                |l_reg: &str, l_est: &FloatInterval, alpha_reg: &str, alpha_est: &FloatInterval| {
                    if let Some(SoftmaxTag::Alpha { m_new: m_a, .. }) = st.tags.get(alpha_reg)
                        && m_a == m_p
                        && online_softmax_l_init_valid(l_est, m_a, env.fmt, st, st, ctx)
                    {
                        let prod = eval_real_mul_unrounded(
                            &Operand::Reg(l_reg.to_string()),
                            &Operand::Reg(alpha_reg.to_string()),
                            l_est,
                            alpha_est,
                        );
                        return Some(
                            eval_real_add_unrounded(&prod, bc)
                                .round_to_format(env.fmt, env.rmode, env.ftz, false),
                        );
                    }
                    None
                };
            check_pair(ra, ba, rb, bb).or_else(|| check_pair(rb, bb, ra, ba))?
        }
        SoftmaxDenomUpdate::Add { a, b, ba, bb } => {
            let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) else {
                return None;
            };
            let check_pair = |scaled_reg: &str, p_reg: &str| {
                if let (
                    Some(SoftmaxTag::ScaledDenom {
                        m_new: m_a,
                        l_was_valid: true,
                    }),
                    Some(SoftmaxTag::Prob {
                        m_new: m_p,
                        covered_scores,
                        covered_shfl_masks,
                        ..
                    }),
                ) = (st.tags.get(scaled_reg), st.tags.get(p_reg))
                    && m_a == m_p
                    && prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st)
                {
                    return Some(eval_add_est(ba, bb, env.fmt, env.rmode, env.ftz));
                }
                None
            };
            check_pair(ra, rb).or_else(|| check_pair(rb, ra))?
        }
    };

    if !sum.intrinsic_nan {
        // `l_new = l_old * alpha + p >= 1.0` whenever `m_new` is attained by a covered score.
        let hi = sum.finite_range.map_or(Dy::ONE, |(_, h)| h.max(Dy::ONE));
        sum.finite_range = Some((Dy::ONE, hi));
        sum.intrinsic_neg_inf = false;
        sum.overflow_neg_inf = false;
        if !ctx.spec.has_explicit_numerics_bounds() {
            sum.overflow_nan = false;
        }
        if let Some(mut e) = sum.err {
            e.ideal_lo = e.ideal_lo.max(Dy::ONE);
            e.ideal_hi = e.ideal_hi.max(e.ideal_lo);
            sum.err = Some(e.tighten());
        }
    }
    Some(sum)
}

/// Computes the closed-form recurrence denominator error summary across `T` tiles.
pub(super) fn compute_denom_summary(p: &CoupledDenomParams) -> Option<CoupledDenomSummary> {
    if p.beta_z > Dy::pow2(-1) {
        return None;
    }
    let t = p.max_trips.max(1);
    let tile_keys = p.tile_keys.max(1);
    let n_keys = t.checked_mul(tile_keys)?;
    let t_dy = Dy::normalize(i128::from(t), 0);
    let n_dy = Dy::normalize(i128::from(n_keys), 0);
    let bc_dy = Dy::normalize(i128::from(tile_keys), 0);
    let d_red = p.rowsum_depth;
    let d_red_dy = Dy::normalize(i128::from(d_red), 0);

    // Non-positive `ex2.approx` cutoff lemma (`K = 32`, `beta_z <= 0.5`):
    // - On `z* in [-32, 0]`: `|z_hw - z*| <= d32 = 32 * beta_z + eta_z`, giving relative error
    //   `rho_p = (1 + rho_ex2) * 2^d32 - 1` and additive error `eta_ex2`.
    // - On `z* < -32`: `z_hw <= (1 - beta_z) * z* + eta_z <= -32 + d32`, so both `2^z*` and
    //   `ex2_hw(z_hw)` lie in `[0, (1 + rho_ex2) * 2^d32 * 2^-32 + eta_ex2] = [0, eta_p]`.
    let d32 = Dy::from_int(32).mul_up(p.beta_z).add_up(p.eta_z);
    let exp_d32 = dy_ex2_up(d32)?;
    let one_plus_ex2 = Dy::ONE.add_up(p.rho_ex2);
    let rho_p = one_plus_ex2
        .mul_up(exp_d32)
        .sub_up(Dy::ONE)
        .cap_up(MAX_MANTISSA_BITS);
    let eta_p = one_plus_ex2
        .mul_up(exp_d32)
        .mul_up(Dy::pow2(-32))
        .add_up(p.eta_ex2)
        .cap_up(MAX_MANTISSA_BITS);
    // Include `eta_p` in rescaling factor bound `alpha_k_hw <= 1 + rho_p + eta_p`.
    let rho_alpha = rho_p.add_up(eta_p).cap_up(MAX_MANTISSA_BITS);

    // Denominator recurrence: `|l_T - L_T*| <= gamma_T * L_T* + zeta_T`, with `L_T* >= 1`.
    let (u_f32, eta_f32) = FloatFormat::F32.round_error_rn();
    let red_pow = Dy::ONE.add_up(u_f32).pow_up(d_red);
    let rho_prob = Dy::ONE.add_up(rho_p).mul_up(red_pow).sub_up(Dy::ONE);
    let eta_prob = red_pow.mul_up(bc_dy.mul_up(eta_p).add_up(d_red_dy.mul_up(eta_f32)));

    let g_l = Dy::ONE
        .add_up(p.u_acc_l)
        .mul_up(Dy::ONE.add_up(rho_alpha.max(rho_prob)));
    let g_l_t = g_l.pow_up(t);
    let gamma_t = g_l_t.sub_up(Dy::ONE);
    let zeta_t = t_dy.mul_up(g_l_t).mul_up(
        g_l_t
            .mul_up(n_dy)
            .mul_up(eta_p)
            .add_up(eta_prob)
            .add_up(p.eta_acc_l),
    );
    let delta_l = gamma_t.add_up(zeta_t).cap_up(MAX_MANTISSA_BITS);
    if delta_l >= Dy::ONE {
        return None;
    }

    // Standalone denominator relative error against ideal `L_T*(s*)`: `(1 + delta_l) * e^(2*eps_s) - 1`.
    let two_eps_log2e = Dy::from_int(2).mul_up(p.eps_s).mul_up(log2e_up());
    let exp_2eps = dy_ex2_up(two_eps_log2e)?;
    let denom_rel_ideal = Dy::ONE
        .add_up(delta_l)
        .mul_up(exp_2eps)
        .sub_up(Dy::ONE)
        .cap_up(MAX_MANTISSA_BITS);

    Some(CoupledDenomSummary {
        max_trips: t,
        tile_keys,
        eps_s: p.eps_s,
        rho_p,
        eta_p,
        rho_alpha,
        denom_rel_ideal,
        delta_l,
    })
}

/// Computes the closed-form coupled numerator summary for one accumulator `O`
/// paired with `denom`.
pub(super) fn compute_accum_summary(
    denom: &CoupledDenomSummary,
    ap: &CoupledAccumParams,
) -> Option<CoupledSoftmaxSummary> {
    let t = denom.max_trips.max(1);
    let tile_keys = denom.tile_keys.max(1);
    let n_keys = t.checked_mul(tile_keys)?;
    let t_dy = Dy::normalize(i128::from(t), 0);
    let n_dy = Dy::normalize(i128::from(n_keys), 0);
    let bc_dy = Dy::normalize(i128::from(tile_keys), 0);

    // Score/value convex-combination sensitivity: `|y_tilde - y*| <= eps_v + min(eps_s, 2) * V_span`.
    let v_span = ap.v_hi.sub_up(ap.v_lo).mul_up(Dy::pow2(-1));
    let v_max = range_abs_max(ap.v_lo, ap.v_hi);
    let v_max_hw = v_max.add_up(ap.eps_v);
    let e_score_sens = ap
        .eps_v
        .add_up(denom.eps_s.min(Dy::from_int(2)).mul_up(v_span))
        .cap_up(MAX_MANTISSA_BITS);

    // Recurrence numerator bound across `T` tiles and `m_K` PV steps per tile.
    let m_k = ap.pv_steps_per_tile.max(1);
    let m_k_dy = Dy::normalize(i128::from(m_k), 0);
    let one_plus_up = Dy::ONE.add_up(ap.u_p);
    let rho_p_elem = one_plus_up
        .mul_up(Dy::ONE.add_up(denom.rho_p))
        .sub_up(Dy::ONE);
    let eta_p_elem = one_plus_up.mul_up(denom.eta_p).add_up(ap.eta_p_cast);

    let step_pow = Dy::ONE.add_up(ap.rho_step).pow_up(m_k);
    let g_o = Dy::ONE
        .add_up(ap.u_scale)
        .mul_up(Dy::ONE.add_up(denom.rho_alpha))
        .mul_up(step_pow);
    let one_plus_beta_p = Dy::ONE.add_up(rho_p_elem).mul_up(step_pow);
    let g_o_tm1 = g_o.pow_up(t - 1);
    let g_o_t = g_o_tm1.mul_up(g_o);
    let mu_t = g_o_tm1
        .mul_up(one_plus_beta_p)
        .sub_up(Dy::ONE)
        .max(Dy::ZERO);
    let xi_t = t_dy.mul_up(g_o_t).mul_up(
        g_o.mul_up(
            Dy::ONE
                .add_up(mu_t)
                .mul_up(v_max_hw)
                .mul_up(n_dy)
                .mul_up(denom.eta_p)
                .add_up(bc_dy.mul_up(eta_p_elem).mul_up(v_max_hw))
                .add_up(ap.eta_scale),
        )
        .add_up(m_k_dy.mul_up(step_pow).mul_up(ap.eta_step)),
    );
    let delta_u = mu_t.mul_up(v_max_hw).add_up(xi_t).cap_up(MAX_MANTISSA_BITS);

    Some(CoupledSoftmaxSummary {
        delta_l: denom.delta_l,
        e_score_sens,
        delta_u,
        v_lo: ap.v_lo,
        v_hi: ap.v_hi,
        v_max_hw,
    })
}

/// Computes the final epilogue quotient error envelope for `O / l` (or `O * rcp(l)`) from a
/// matched coupled online-softmax pair, given total quotient rounding `(div_rel, div_abs)`.
pub(super) fn compute_coupled_softmax_quotient_err(
    summary: &CoupledSoftmaxSummary,
    div_rel: Dy,
    div_abs: Dy,
) -> Option<ErrorEnvelope> {
    if summary.delta_l >= Dy::ONE {
        return None;
    }
    let one_minus_dl = Dy::ONE.sub_down(summary.delta_l);
    let quot_num = summary
        .delta_u
        .add_up(summary.v_max_hw.mul_up(summary.delta_l));
    let e_quot = Dy::ONE
        .add_up(div_rel)
        .mul_up(quot_num.div_up(one_minus_dl)?)
        .add_up(div_rel.mul_up(summary.v_max_hw))
        .add_up(div_abs);
    let total_abs = summary
        .e_score_sens
        .add_up(e_quot)
        .cap_up(MAX_MANTISSA_BITS);
    let v_min = range_abs_min(summary.v_lo, summary.v_hi);
    let v_max = range_abs_max(summary.v_lo, summary.v_hi);
    Some(
        ErrorEnvelope {
            ideal_lo: summary.v_lo,
            ideal_hi: summary.v_hi,
            mag_lo: v_min,
            mag_hi: v_max,
            exact_rel: Dy::ZERO,
            exact_abs: total_abs,
            mag_rel: Dy::ZERO,
            mag_abs: total_abs,
            max_abs_err: total_abs,
        }
        .tighten(),
    )
}

/// Clamps a strictly finite epilogue quotient interval `out` (`O / l` or `O * inv_l`) using
/// the matched coupled online-softmax error summary.
pub(super) fn apply_coupled_softmax_quotient(
    out: &mut FloatInterval,
    summary: &CoupledSoftmaxSummary,
    div_rel: Dy,
    div_abs: Dy,
) {
    if !out.is_strictly_finite() {
        return;
    }
    let Some(coupled_err) = compute_coupled_softmax_quotient_err(summary, div_rel, div_abs) else {
        return;
    };
    let v_hw_lo = summary.v_lo.sub_down(coupled_err.max_abs_err);
    let v_hw_hi = summary.v_hi.add_up(coupled_err.max_abs_err);
    if let Some((lo, hi)) = out.finite_range {
        let new_lo = lo.max(v_hw_lo);
        let new_hi = hi.min(v_hw_hi);
        if new_lo <= new_hi {
            out.finite_range = Some((new_lo, new_hi));
        }
    }
    out.err = Some(match out.err {
        Some(prev) if prev.max_abs_err < coupled_err.max_abs_err => prev,
        _ => coupled_err,
    });
}

/// Attaches closed-form coupled online-softmax quotient tags (`CoupledDenom` /
/// `CoupledAccum`) and standalone `l_T` error envelopes on loop exit states.
pub(super) fn attach_coupled_softmax_tags(
    header_bb: usize,
    exit_state: &mut BlockState,
    recurrences: &BTreeMap<String, LoopRecurrence>,
    trips: LoopTripBounds,
) {
    if exit_state.inexact_control {
        return;
    }
    let Some(max_t) = trips.max_trips else {
        return;
    };
    if max_t == 0 || trips.min_trips == 0 {
        return;
    }

    let mut denoms_by_m: BTreeMap<String, (String, &SoftmaxDenomMeta)> = BTreeMap::new();
    for (reg, rec) in recurrences {
        if let LoopRecurrence::OnlineSoftmaxDenom {
            valid_lb_one: true,
            meta,
            ..
        } = rec
            && meta.zero_init
        {
            denoms_by_m.insert(meta.m_new.clone(), (reg.clone(), meta.as_ref()));
        }
    }
    if denoms_by_m.is_empty() {
        return;
    }

    let (u_f32, eta_f32) = FloatFormat::F32.round_error_rn();
    let one_plus_u = Dy::ONE.add_up(u_f32);
    for (group_idx, (m_new, (l_reg, dmeta))) in denoms_by_m.iter().enumerate() {
        let Some(eps_s) = dmeta.score_eps_s else {
            continue;
        };
        let group_id = ((header_bb as u64) << 32) | ((group_idx as u64) + 1);
        let sfu_op = match dmeta.ex2_fmt {
            FloatFormat::F16 => SfuOp::Ex2F16,
            FloatFormat::Bf16 => SfuOp::Ex2Bf16,
            _ => SfuOp::Ex2F32,
        };
        let sfu = sfu_envelope(sfu_op, Dy::from_int(-128), Dy::ZERO, dmeta.ex2_ftz);
        let (beta_z, mut eta_z) = match dmeta.log2e_scale_rel {
            Some(s_rel) => {
                let one_plus_s = Dy::ONE.add_up(s_rel);
                let beta = one_plus_u
                    .mul_up(one_plus_u)
                    .mul_up(one_plus_s)
                    .sub_up(Dy::ONE)
                    .cap_up(MAX_MANTISSA_BITS);
                let eta = one_plus_u
                    .mul_up(one_plus_s)
                    .mul_up(log2e_up())
                    .mul_up(eta_f32)
                    .add_up(eta_f32)
                    .cap_up(MAX_MANTISSA_BITS);
                (beta, eta)
            }
            None => (u_f32, eta_f32),
        };
        if dmeta.ex2_ftz {
            eta_z = eta_z.add_up(FloatFormat::F32.min_pos_normal());
        }

        let denom_params = CoupledDenomParams {
            max_trips: max_t,
            tile_keys: dmeta.tile_keys.max(1),
            rowsum_depth: dmeta.rowsum_depth,
            eps_s,
            beta_z,
            eta_z,
            rho_ex2: sfu.rel_err,
            eta_ex2: sfu.abs_err,
            u_acc_l: dmeta.u_acc_l,
            eta_acc_l: dmeta.eta_acc_l,
        };
        let Some(denom_summary) = compute_denom_summary(&denom_params) else {
            continue;
        };

        // Upgrade `l_reg`'s standalone `ErrorEnvelope` (`(1 + delta_l) * e^(2*eps_s) - 1`) for LSE.
        if let Some(RegVal::Scalar { est, .. }) = exit_state.regs.get_mut(l_reg)
            && est.is_strictly_finite()
            && let Some((lo, hi)) = est.finite_range
        {
            let i_lo = lo.max(Dy::ONE);
            let i_hi = hi.max(i_lo);
            let rel = denom_summary.denom_rel_ideal;
            let l_env = ErrorEnvelope {
                ideal_lo: i_lo,
                ideal_hi: i_hi,
                mag_lo: i_lo,
                mag_hi: i_hi,
                exact_rel: rel,
                exact_abs: Dy::ZERO,
                mag_rel: rel,
                mag_abs: Dy::ZERO,
                max_abs_err: rel.mul_up(i_hi),
            }
            .tighten();
            est.err = Some(match est.err {
                Some(prev) if prev.exact_rel < l_env.exact_rel && prev.exact_abs.is_zero() => prev,
                _ => l_env,
            });
        }
        exit_state
            .tags
            .insert(l_reg.clone(), SoftmaxTag::CoupledDenom { group_id });

        // Attach matching `CoupledAccum` tags to every zero-initialized accumulator `O` sharing `m_new`.
        for (o_reg, rec) in recurrences {
            if let LoopRecurrence::OnlineSoftmaxAccum { meta: ometa, .. } = rec
                && ometa.m_new == *m_new
                && ometa.zero_init
                && let Some((v_lo, v_hi, eps_v)) = ometa.v_bounds
            {
                let accum_params = CoupledAccumParams {
                    u_p: ometa.u_p,
                    eta_p_cast: ometa.eta_p_cast,
                    u_scale: ometa.u_scale,
                    eta_scale: ometa.eta_scale,
                    pv_steps_per_tile: ometa.pv_steps_per_tile.max(1),
                    rho_step: ometa.rho_step,
                    eta_step: ometa.eta_step,
                    eps_v,
                    v_lo,
                    v_hi,
                };
                if let Some(o_summary) = compute_accum_summary(&denom_summary, &accum_params) {
                    exit_state.tags.insert(
                        o_reg.clone(),
                        SoftmaxTag::CoupledAccum {
                            group_id,
                            summary: o_summary,
                        },
                    );
                }
            }
        }
    }
}

fn compute_score_eps_s(score_max_err: Option<Dy>, log2e_scale_rel: Option<Dy>) -> Option<Dy> {
    let raw = score_max_err?;
    if log2e_scale_rel.is_some() {
        Some(raw.cap_up(MAX_MANTISSA_BITS))
    } else {
        Some(raw.mul_up(ln2_up()).cap_up(MAX_MANTISSA_BITS))
    }
}

struct ScalarPvBounds {
    v_lo: Dy,
    v_hi: Dy,
    eps_v: Dy,
    u_pv: Dy,
    eta_p_cast: Dy,
    eta_pv: Dy,
}

/// Extracts value bounds and exact `p * v` multiply rounding/FTZ parameters from the instruction
/// defining `c_reg`.
fn extract_scalar_pv_value_bounds(
    c_reg: &str,
    m_new: &str,
    fmt: FloatFormat,
    all_writes: &BTreeMap<String, Vec<(usize, &PtxInst)>>,
    pre_inst_states: &BTreeMap<(usize, u32), BlockState>,
    ctx: &TransferCtx<'_>,
) -> Option<ScalarPvBounds> {
    let c_writes = all_writes.get(c_reg)?;
    if c_writes.len() != 1 {
        return None;
    }
    let (cbb, cinst) = c_writes[0];
    if cinst.opcode != "mul" || !is_float_inst(cinst) {
        return None;
    }
    let pv_env = FloatOpEnv::from_inst(cinst);
    if pv_env.fmt != fmt {
        return None;
    }
    let cst = pre_inst_states.get(&(cbb, cinst.site_id))?;
    let (a, b) = (cinst.operands.get(1)?, cinst.operands.get(2)?);
    let v_op = match (a, b) {
        (Operand::Reg(ra), other) if matches!(cst.tags.get(ra), Some(SoftmaxTag::Prob { m_new: mp, .. }) if mp == m_new) => {
            other
        }
        (other, Operand::Reg(rb)) if matches!(cst.tags.get(rb), Some(SoftmaxTag::Prob { m_new: mp, .. }) if mp == m_new) => {
            other
        }
        _ => return None,
    };
    let v_est = eval_float_operand(v_op, pv_env.fmt, cst, ctx.spec_basis.as_ref())
        .apply_input_ftz(pv_env.fmt, pv_env.ftz);
    if !v_est.is_strictly_finite() {
        return None;
    }
    let ve = v_est.err?;
    let (u_pv, eta_pv) = pv_env.fmt.round_error(pv_env.rmode, pv_env.ftz);
    let eta_p_cast = if pv_env.ftz {
        pv_env.fmt.min_pos_normal()
    } else {
        Dy::ZERO
    };
    Some(ScalarPvBounds {
        v_lo: ve.ideal_lo,
        v_hi: ve.ideal_hi,
        eps_v: ve.max_abs_err,
        u_pv,
        eta_p_cast,
        eta_pv,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_detect_softmax_recurrence(
    reg: &str,
    reg_writes: &[(usize, &PtxInst)],
    all_writes: &BTreeMap<String, Vec<(usize, &PtxInst)>>,
    pre_header: &BlockState,
    pre_inst_states: &BTreeMap<(usize, u32), BlockState>,
    detected_minmax: &BTreeMap<String, LoopRecurrence>,
    modified: &BTreeSet<String>,
    ctx: &TransferCtx<'_>,
) -> Option<LoopRecurrence> {
    let basis = ctx.spec_basis.as_ref();

    // Multi-write Pattern: `mul.f32 %o, %o, %alpha` followed by `1..=m_K` `mma.sync` PV updates.
    if reg_writes.len() >= 2 {
        return try_detect_mma_softmax_accum_recurrence(
            reg,
            reg_writes,
            pre_header,
            pre_inst_states,
            ctx,
        );
    }

    let (bb, inst) = reg_writes[0];
    if !matches!(inst.opcode.as_str(), "fma" | "mad")
        || !is_float_inst(inst)
        || inst.parse_float_round_mode() != FloatRoundMode::Rn
    {
        return None;
    }
    let fmt = inst_float_format(inst);
    let ftz = inst.has_modifier("ftz");
    let r0_est = pre_header
        .regs
        .get(reg)
        .and_then(|rv| rv.as_float_interval(fmt))?;
    if !r0_est.is_strictly_finite() {
        return None;
    }
    let zero_init = is_exact_zero_init(&r0_est);

    let st = pre_inst_states.get(&(bb, inst.site_id))?;
    let (a, b, c) = (
        inst.operands.get(1)?,
        inst.operands.get(2)?,
        inst.operands.get(3)?,
    );
    let alpha_reg = match (a, b) {
        (Operand::Reg(ra), Operand::Reg(rb)) if ra == reg && rb != reg => rb.as_str(),
        (Operand::Reg(ra), Operand::Reg(rb)) if rb == reg && ra != reg => ra.as_str(),
        _ => return None,
    };
    if matches!(c, Operand::Reg(rc) if rc == reg) {
        return None;
    }
    let Some(SoftmaxTag::Alpha {
        m_new: m_a,
        ex2_fmt: alpha_ex2_fmt,
        ex2_ftz: alpha_ex2_ftz,
        log2e_scale_rel: alpha_scale_rel,
    }) = st.tags.get(alpha_reg)
    else {
        return None;
    };
    let alpha_est = eval_float_operand(&Operand::Reg(alpha_reg.to_string()), fmt, st, basis)
        .apply_input_ftz(fmt, ftz);
    if !alpha_est.is_strictly_finite()
        || !alpha_est
            .finite_range
            .is_some_and(|(alo, ahi)| alo >= Dy::ZERO && ahi <= Dy::ONE)
    {
        return None;
    }

    let c_est = eval_float_operand(c, fmt, st, basis).apply_input_ftz(fmt, ftz);
    if !c_est.is_strictly_finite() {
        return None;
    }
    let merged_unbounded: BTreeSet<String> = alpha_est
        .unbounded_params
        .union(&c_est.unbounded_params)
        .cloned()
        .collect();
    let (u_rn, eff_eta) = fmt.round_error(FloatRoundMode::Rn, ftz);

    if r0_est.non_neg()
        && let Operand::Reg(rc) = c
        && let Some(SoftmaxTag::Prob {
            m_new: m_p,
            covered_scores,
            covered_shfl_masks,
            ex2_fmt: prob_ex2_fmt,
            ex2_ftz: prob_ex2_ftz,
            log2e_scale_rel: prob_scale_rel,
            num_terms,
            red_depth,
            score_max_err,
        }) = st.tags.get(rc)
        && m_a == m_p
        && prob_covers_max_of(m_p, covered_scores, covered_shfl_masks, st)
    {
        let (_, p_hi) = c_est.finite_range?;
        let m_old_is_running_max = match st.tags.get(m_a) {
            Some(SoftmaxTag::MaxOf {
                m_old: Some(m_old_reg),
                ..
            }) => {
                !modified.contains(m_old_reg)
                    || matches!(
                        detected_minmax.get(m_old_reg),
                        Some(LoopRecurrence::IdempotentMinMax { is_max: true, .. })
                    )
            }
            _ => false,
        };
        let m_old_st = if m_old_is_running_max { pre_header } else { st };
        let valid_lb_one = online_softmax_l_init_valid(&r0_est, m_a, fmt, st, m_old_st, ctx);
        let (log2e_scale_rel, score_eps_s) =
            match merge_log2e_scale_rel(*alpha_scale_rel, *prob_scale_rel) {
                Some(merged) => (merged, compute_score_eps_s(*score_max_err, merged)),
                None => (None, None),
            };
        // Use the coarser `ex2` format across `alpha` and `prob` for sound worst-case SFU bounds.
        let eff_ex2_fmt =
            if *alpha_ex2_fmt == FloatFormat::Bf16 || *prob_ex2_fmt == FloatFormat::Bf16 {
                FloatFormat::Bf16
            } else if *alpha_ex2_fmt == FloatFormat::F16 || *prob_ex2_fmt == FloatFormat::F16 {
                FloatFormat::F16
            } else {
                FloatFormat::F32
            };
        return Some(LoopRecurrence::OnlineSoftmaxDenom {
            prob_hi: p_hi.max(Dy::ZERO),
            prob_unbounded: merged_unbounded,
            valid_lb_one,
            fmt,
            ftz,
            meta: Box::new(SoftmaxDenomMeta {
                m_new: m_a.clone(),
                ex2_fmt: eff_ex2_fmt,
                ex2_ftz: *alpha_ex2_ftz || *prob_ex2_ftz,
                log2e_scale_rel,
                zero_init,
                tile_keys: (*num_terms).max(1),
                rowsum_depth: *red_depth,
                score_eps_s,
                u_acc_l: u_rn,
                eta_acc_l: eff_eta,
            }),
        });
    }

    let (clo, chi) = c_est.finite_range?;
    let pv = match c {
        Operand::Reg(rc) => {
            extract_scalar_pv_value_bounds(rc, m_a, fmt, all_writes, pre_inst_states, ctx)
        }
        _ => None,
    };
    let (u_p, eta_p_cast, eta_step, v_bounds) = match pv {
        Some(pv) => (
            pv.u_pv,
            pv.eta_p_cast,
            eff_eta.add_up(pv.eta_pv),
            Some((pv.v_lo, pv.v_hi, pv.eps_v)),
        ),
        None => (u_rn, Dy::ZERO, eff_eta, None),
    };
    Some(LoopRecurrence::OnlineSoftmaxAccum {
        step_abs_max: range_abs_max(clo, chi),
        unbounded: merged_unbounded,
        fmt,
        ftz,
        meta: Box::new(SoftmaxAccumMeta {
            m_new: m_a.clone(),
            zero_init,
            u_p,
            eta_p_cast,
            u_scale: Dy::ZERO,
            eta_scale: Dy::ZERO,
            pv_steps_per_tile: 1,
            rho_step: u_rn,
            eta_step,
            v_bounds,
        }),
    })
}

/// Detects tiled Tensor-Core MMA FlashAttention accumulator updates:
/// `mul.f32 %o, %o, %alpha` followed by `1..=m_K` `mma.sync` updates with `PackedProb` A-fragments.
pub(super) fn try_detect_mma_softmax_accum_recurrence(
    reg: &str,
    reg_writes: &[(usize, &PtxInst)],
    pre_header: &BlockState,
    pre_inst_states: &BTreeMap<(usize, u32), BlockState>,
    ctx: &TransferCtx<'_>,
) -> Option<LoopRecurrence> {
    let (mul_bb, mul_inst) = reg_writes[0];
    if mul_inst.opcode != "mul"
        || !is_float_inst(mul_inst)
        || mul_inst.parse_float_round_mode() != FloatRoundMode::Rn
    {
        return None;
    }
    let fmt = inst_float_format(mul_inst);
    if fmt != FloatFormat::F32 {
        return None;
    }
    let ftz = mul_inst.has_modifier("ftz");
    let r0_est = pre_header
        .regs
        .get(reg)
        .and_then(|rv| rv.as_float_interval(fmt))?;
    if !r0_est.is_strictly_finite() {
        return None;
    }
    let zero_init = is_exact_zero_init(&r0_est);

    let mul_st = pre_inst_states.get(&(mul_bb, mul_inst.site_id))?;
    let (ma, mb) = (mul_inst.operands.get(1)?, mul_inst.operands.get(2)?);
    let alpha_reg = match (ma, mb) {
        (Operand::Reg(ra), Operand::Reg(rb)) if ra == reg && rb != reg => rb.as_str(),
        (Operand::Reg(ra), Operand::Reg(rb)) if rb == reg && ra != reg => ra.as_str(),
        _ => return None,
    };
    let Some(SoftmaxTag::Alpha { m_new: m_a, .. }) = mul_st.tags.get(alpha_reg) else {
        return None;
    };
    let alpha_est = eval_float_operand(
        &Operand::Reg(alpha_reg.to_string()),
        fmt,
        mul_st,
        ctx.spec_basis.as_ref(),
    )
    .apply_input_ftz(fmt, ftz);
    if !alpha_est.is_strictly_finite()
        || !alpha_est
            .finite_range
            .is_some_and(|(alo, ahi)| alo >= Dy::ZERO && ahi <= Dy::ONE)
    {
        return None;
    }

    let mut unbounded = alpha_est.unbounded_params.clone();
    let mut step_abs_sum = Dy::ZERO;
    let mut pv_steps = 0u64;
    let mut max_rho_step = Dy::ZERO;
    let mut max_eta_step = Dy::ZERO;
    let mut max_u_p = Dy::ZERO;
    let mut max_eta_p = Dy::ZERO;
    let mut v_bounds_acc: Option<(Dy, Dy, Dy)> = None;

    for &(mbb, minst) in &reg_writes[1..] {
        if minst.opcode == "wgmma" && minst.has_modifier("mma_async") {
            let desc = WgmmaDescriptor::parse(minst).ok()?;
            if !desc.a_in_regs || desc.d_dtype == DType::F16 {
                return None;
            }
            if !matches!(minst.operands.get(3), Some(Operand::ImmInt(1)))
                || !matches!(minst.operands.get(4), Some(Operand::ImmInt(1)))
                || !matches!(minst.operands.get(5), Some(Operand::ImmInt(1)))
            {
                return None;
            }
            let Operand::Tuple(d_ops) = minst.operands.first()? else {
                return None;
            };
            let Operand::Tuple(a_ops) = minst.operands.get(1)? else {
                return None;
            };
            if a_ops.len() != 4 {
                return None;
            }
            let pos = d_ops
                .iter()
                .position(|o| matches!(o, Operand::Reg(r) if r == reg))?;
            let mst = pre_inst_states.get(&(mbb, minst.site_id))?;
            // Hopper RS `wgmma` packs 2 query rows per thread across each 4-reg N8 chunk:
            // `(pos / 2) % 2 == 0` -> row 0 (`a_ops[0, 2]`), `== 1` -> row 1 (`a_ops[1, 3]`).
            let slot_indices: &[usize] = if (pos / 2).is_multiple_of(2) {
                &[0, 2]
            } else {
                &[1, 3]
            };
            for &si in slot_indices {
                let Operand::Reg(ar) = a_ops.get(si)? else {
                    return None;
                };
                let Some(SoftmaxTag::PackedProb {
                    m_new: mp,
                    u_cast,
                    eta_cast,
                }) = mst.tags.get(ar)
                else {
                    return None;
                };
                if mp != m_a {
                    return None;
                }
                max_u_p = max_u_p.max(*u_cast);
                max_eta_p = max_eta_p.max(*eta_cast);
            }

            let dot = eval_wgmma_dot_unrounded(minst, &desc, mst, ctx)?;
            if !dot.is_strictly_finite() {
                return None;
            }
            let (dlo, dhi) = dot.finite_range?;
            step_abs_sum = step_abs_sum.add_up(range_abs_max(dlo, dhi));
            unbounded.extend(dot.unbounded_params.iter().cloned());

            let (sr, sa) = wgmma_step_error(desc.kind, false);
            let sub_abs = eval_wgmma_subnormal_abs(minst, &desc, false, mst, ctx);
            max_rho_step = max_rho_step.max(sr);
            max_eta_step = max_eta_step.max(sa.add_up(sub_abs));

            let (_, b_est, _) = eval_wgmma_ab_intervals(minst, &desc, mst, ctx)?;
            if !b_est.is_strictly_finite() {
                return None;
            }
            let be = b_est.err?;
            v_bounds_acc = Some(match v_bounds_acc {
                None => (be.ideal_lo, be.ideal_hi, be.max_abs_err),
                Some((lo, hi, ev)) => (
                    lo.min(be.ideal_lo),
                    hi.max(be.ideal_hi),
                    ev.max(be.max_abs_err),
                ),
            });
            pv_steps += 1;
            continue;
        }
        if minst.opcode != "mma" {
            return None;
        }
        let desc = MmaDescriptor::parse(minst).ok()?;
        let kind = desc.kind;
        let out_is_f16 = desc.d_dtype == DType::F16;
        if out_is_f16 {
            return None;
        }
        let Operand::Tuple(d_ops) = minst.operands.first()? else {
            return None;
        };
        let Operand::Tuple(a_ops) = minst.operands.get(1)? else {
            return None;
        };
        let Operand::Tuple(b_ops) = minst.operands.get(2)? else {
            return None;
        };
        let Operand::Tuple(c_ops) = minst.operands.get(3)? else {
            return None;
        };
        let pos = d_ops
            .iter()
            .position(|o| matches!(o, Operand::Reg(r) if r == reg))?;
        if !matches!(c_ops.get(pos), Some(Operand::Reg(r)) if r == reg) {
            return None;
        }
        if a_ops.len() != 4 {
            return None;
        }
        let mst = pre_inst_states.get(&(mbb, minst.site_id))?;
        // For `m16n8k16`, row-0 `d[0..2]` reads A-slots `{0, 2}` and row-1 `d[2..4]` reads `{1, 3}`.
        let slot_indices: &[usize] = if pos < 2 { &[0, 2] } else { &[1, 3] };
        for &si in slot_indices {
            let Operand::Reg(ar) = a_ops.get(si)? else {
                return None;
            };
            let Some(SoftmaxTag::PackedProb {
                m_new: mp,
                u_cast,
                eta_cast,
            }) = mst.tags.get(ar)
            else {
                return None;
            };
            if mp != m_a {
                return None;
            }
            max_u_p = max_u_p.max(*u_cast);
            max_eta_p = max_eta_p.max(*eta_cast);
        }

        let dot = eval_mma_dot_unrounded(minst, kind, mst)?;
        if !dot.is_strictly_finite() {
            return None;
        }
        let (dlo, dhi) = dot.finite_range?;
        step_abs_sum = step_abs_sum.add_up(range_abs_max(dlo, dhi));
        unbounded.extend(dot.unbounded_params.iter().cloned());

        let arch = ctx.lowered.launch_contract.target_sm;
        let (sr, sa) = mma_step_error(arch, kind, false);
        let sub_abs = eval_mma_subnormal_abs(minst, arch, kind, false, mst);
        max_rho_step = max_rho_step.max(sr);
        max_eta_step = max_eta_step.max(sa.add_up(sub_abs));

        // Extract `V` value bounds across all `b_ops` (fail closed if any operand lacks `err`).
        for b_op in b_ops {
            let b_val = eval_operand_reg_val(b_op, mst, None);
            let b_est = match b_val {
                RegVal::Packed { est, .. } if est.is_strictly_finite() => est,
                _ => return None,
            };
            let be = b_est.err?;
            v_bounds_acc = Some(match v_bounds_acc {
                None => (be.ideal_lo, be.ideal_hi, be.max_abs_err),
                Some((lo, hi, ev)) => (
                    lo.min(be.ideal_lo),
                    hi.max(be.ideal_hi),
                    ev.max(be.max_abs_err),
                ),
            });
        }
        pv_steps += 1;
    }

    let v_bounds = v_bounds_acc?;
    let (u_f32, eta_scale) = FloatFormat::F32.round_error(FloatRoundMode::Rn, ftz);
    Some(LoopRecurrence::OnlineSoftmaxAccum {
        step_abs_max: step_abs_sum,
        unbounded,
        fmt,
        ftz,
        meta: Box::new(SoftmaxAccumMeta {
            m_new: m_a.clone(),
            zero_init,
            u_p: max_u_p,
            eta_p_cast: max_eta_p,
            u_scale: u_f32,
            eta_scale,
            pv_steps_per_tile: pv_steps.max(1),
            rho_step: max_rho_step,
            eta_step: max_eta_step,
            v_bounds: Some(v_bounds),
        }),
    })
}
