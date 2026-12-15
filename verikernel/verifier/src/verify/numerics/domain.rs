//! Outward-rounded dyadic floating-point abstract domain, typed register values,
//! integer range bounds, slice-aware shared-memory summaries, and square-dominance bounds.

use super::error::ErrorEnvelope;
use super::exp_range::{ExpRangeTag, keep_const_exp_tags_only};
use super::softmax::SoftmaxTag;
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS};
use crate::spec::SpecDType;
pub(super) use crate::verify::SmemSpan;
use crate::verify::functional::basis::SpecBasis;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::CmpOp;

/// Widening cap sentinel (`2^1024`) guaranteeing finite ascending chain height on unbounded loops.
pub(super) fn widen_sentinel_pos() -> Dy {
    Dy::pow2(1024)
}

pub(super) fn widen_sentinel_neg() -> Dy {
    Dy::pow2(1024).neg()
}

pub(super) fn min_pos_normal_f32() -> Dy {
    FloatFormat::F32.min_pos_normal()
}

pub(super) fn min_pos_normal_f16() -> Dy {
    FloatFormat::F16.min_pos_normal()
}

pub(super) fn neg_sentinel_threshold() -> Dy {
    Dy::from_int(-10_000_000_000)
}

/// Outward-sound lower bound on `2^x` for finite dyadic `x` (returns `>= 0`).
pub(super) fn dy_ex2_down(x: Dy) -> Dy {
    let n = x.normalized();
    if n.m == 0 {
        return Dy::ONE;
    }
    if n.e >= 0
        && let Some(exp) = exact_int_as_i64(n)
    {
        if exp < -200 {
            return Dy::ZERO;
        }
        if exp <= 1024 {
            return Dy::pow2(exp);
        }
    }
    if x <= Dy::from_int(-160) {
        return Dy::ZERO;
    }
    if x >= Dy::from_int(140) {
        return Dy::pow2(140);
    }
    let xf = x.to_f64_down();
    let yf = xf.exp2();
    let Some(base) = Dy::from_f64_exact(yf) else {
        return Dy::ZERO;
    };
    let margin = Dy::ONE.sub_down(Dy::pow2(-46));
    base.mul_down(margin).max(Dy::ZERO)
}

/// Outward-sound upper bound on `2^x` for finite dyadic `x` (`None` when `x > 140`, exceeding f32 range).
pub(super) fn dy_ex2_up(x: Dy) -> Option<Dy> {
    let n = x.normalized();
    if n.m == 0 {
        return Some(Dy::ONE);
    }
    if n.e >= 0
        && let Some(exp) = exact_int_as_i64(n)
    {
        if exp < -200 {
            return Some(Dy::pow2(-200));
        }
        if exp <= 140 {
            return Some(Dy::pow2(exp));
        }
        return None;
    }
    if x <= Dy::from_int(-160) {
        return Some(Dy::pow2(-150));
    }
    if x > Dy::from_int(140) {
        return None;
    }
    let xf = x.to_f64_up();
    let yf = xf.exp2();
    let base = Dy::from_f64_exact(yf)?;
    let margin = Dy::ONE.add_up(Dy::pow2(-46));
    Some(base.mul_up(margin))
}

/// Outward-sound lower bound on `log2(x)` for `x > 0`.
pub(super) fn dy_lg2_down(x: Dy) -> Option<Dy> {
    let n = x.normalized();
    if n.m <= 0 {
        return None;
    }
    if n.m == 1 {
        return Some(Dy::from_int(n.e));
    }
    let mag = n.m.unsigned_abs();
    let bits = 128 - mag.leading_zeros();
    let msb = n.e.checked_add(i64::from(bits - 1))?;
    let sig = Dy::normalize(n.m, -(i64::from(bits) - 1));
    let sf = sig.to_f64_down().max(1.0);
    let lg = Dy::from_f64_exact(sf.log2())?;
    Some(Dy::from_int(msb).add_down(lg).sub_down(Dy::pow2(-46)))
}

/// Outward-sound upper bound on `log2(x)` for `x > 0`.
pub(super) fn dy_lg2_up(x: Dy) -> Option<Dy> {
    let n = x.normalized();
    if n.m <= 0 {
        return None;
    }
    if n.m == 1 {
        return Some(Dy::from_int(n.e));
    }
    let mag = n.m.unsigned_abs();
    let bits = 128 - mag.leading_zeros();
    let msb = n.e.checked_add(i64::from(bits - 1))?;
    let sig = Dy::normalize(n.m, -(i64::from(bits) - 1));
    let sf = sig.to_f64_up().clamp(1.0, 2.0);
    let lg = Dy::from_f64_exact(sf.log2())?;
    Some(Dy::from_int(msb).add_up(lg).add_up(Dy::pow2(-46)))
}

/// Outward-sound lower bound on `tanh(x)` in `[-1, 1]`.
pub(super) fn dy_tanh_down(x: Dy) -> Dy {
    if x.is_zero() {
        return Dy::ZERO;
    }
    if x <= Dy::from_int(-20) {
        return Dy::ONE.neg();
    }
    if x >= Dy::from_int(20) {
        return Dy::ONE.sub_down(Dy::pow2(-40));
    }
    let tf = x.to_f64_down().tanh();
    let base = Dy::from_f64_exact(tf).unwrap_or(Dy::ONE.neg());
    base.sub_down(Dy::pow2(-46)).max(Dy::ONE.neg())
}

/// Outward-sound upper bound on `tanh(x)` in `[-1, 1]`.
pub(super) fn dy_tanh_up(x: Dy) -> Dy {
    if x.is_zero() {
        return Dy::ZERO;
    }
    if x >= Dy::from_int(20) {
        return Dy::ONE;
    }
    if x <= Dy::from_int(-20) {
        return Dy::ONE.neg().add_up(Dy::pow2(-40));
    }
    let tf = x.to_f64_up().tanh();
    let base = Dy::from_f64_exact(tf).unwrap_or(Dy::ONE);
    base.add_up(Dy::pow2(-46)).min(Dy::ONE)
}

fn exact_int_as_i64(n: Dy) -> Option<i64> {
    if n.m == 0 {
        return Some(0);
    }
    if n.e < 0 || n.e > 62 {
        return None;
    }
    let val = n.m.checked_shl(n.e as u32)?;
    i64::try_from(val).ok()
}

pub(super) fn range_abs_max(lo: Dy, hi: Dy) -> Dy {
    lo.abs().max(hi.abs())
}

pub(super) fn range_abs_min(lo: Dy, hi: Dy) -> Dy {
    if lo <= Dy::ZERO && hi >= Dy::ZERO {
        Dy::ZERO
    } else {
        lo.abs().min(hi.abs())
    }
}

/// Returns `true` iff an input parameter of `dtype` without an explicit `value_range` spans a wide
/// exponent range (`emax >= 127`) capable of overflowing intermediate sums/products on its own.
pub(super) fn is_wide_unbounded_dtype(dtype: SpecDType) -> bool {
    matches!(dtype, SpecDType::Bf16 | SpecDType::F32 | SpecDType::Ue8m0)
}

/// Outward-rounded dyadic floating-point abstract interval.
///
/// Tracks exact finite range `[lo, hi]` and distinguishes unconditional intrinsic non-finite
/// values (`intrinsic_pos_inf`, `intrinsic_neg_inf`, `intrinsic_nan`) from overflow-induced
/// non-finite values (`overflow_pos_inf`, `overflow_neg_inf`, `overflow_nan`) caused solely by
/// wide input parameters lacking explicit `value_range` preconditions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FloatInterval {
    pub(super) finite_range: Option<(Dy, Dy)>,
    pub(super) intrinsic_pos_inf: bool,
    pub(super) intrinsic_neg_inf: bool,
    pub(super) overflow_pos_inf: bool,
    pub(super) overflow_neg_inf: bool,
    pub(super) intrinsic_nan: bool,
    pub(super) overflow_nan: bool,
    pub(super) unbounded_params: BTreeSet<String>,
    /// True if initialized to `-Inf` or a finite negative sentinel (`<= -1e10`), preserved across `max`.
    pub(super) is_neg_sentinel: bool,
    /// Lower bound `z_min > 0` on the ideal exponent `z*` whenever `+Inf` on this interval arose
    /// solely from `ex2(z)` overflow or `c + ex2(z)` with `c >= 0, c* >= 0`, proving `b* >= 2^z_min`
    /// on the `+Inf` branch for downstream `div`/`rcp`.
    pub(super) ex2_pos_inf_min_ideal_exp: Option<Dy>,
    /// Outward-rounded pointwise affine error envelope (`None` = unknown/unbounded error).
    pub(super) err: Option<ErrorEnvelope>,
}

impl FloatInterval {
    pub(super) fn unknown() -> Self {
        Self {
            finite_range: Some((widen_sentinel_neg(), widen_sentinel_pos())),
            intrinsic_pos_inf: true,
            intrinsic_neg_inf: true,
            overflow_pos_inf: false,
            overflow_neg_inf: false,
            intrinsic_nan: true,
            overflow_nan: false,
            unbounded_params: BTreeSet::new(),
            is_neg_sentinel: false,
            ex2_pos_inf_min_ideal_exp: None,
            err: None,
        }
    }

    pub(super) fn finite_interval(lo: Dy, hi: Dy) -> Self {
        let lo = lo.cap_down(MAX_MANTISSA_BITS);
        let hi = hi.cap_up(MAX_MANTISSA_BITS);
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        Self {
            finite_range: Some((lo, hi)),
            intrinsic_pos_inf: false,
            intrinsic_neg_inf: false,
            overflow_pos_inf: false,
            overflow_neg_inf: false,
            intrinsic_nan: false,
            overflow_nan: false,
            unbounded_params: BTreeSet::new(),
            is_neg_sentinel: hi <= neg_sentinel_threshold(),
            ex2_pos_inf_min_ideal_exp: None,
            err: Some(ErrorEnvelope::exact(lo, hi)),
        }
    }

    pub(super) fn from_f32_bits(bits: u32) -> Self {
        Self::from_f32_bits_with_basis(bits, None)
    }

    pub(super) fn from_f32_bits_with_basis(bits: u32, basis: Option<&SpecBasis>) -> Self {
        let exp = (bits >> 23) & 0xff;
        let frac = bits & 0x007f_ffff;
        let neg = (bits >> 31) != 0;
        if exp == 0xff {
            if frac != 0 {
                return Self {
                    finite_range: None,
                    intrinsic_pos_inf: false,
                    intrinsic_neg_inf: false,
                    overflow_pos_inf: false,
                    overflow_neg_inf: false,
                    intrinsic_nan: true,
                    overflow_nan: false,
                    unbounded_params: BTreeSet::new(),
                    is_neg_sentinel: false,
                    ex2_pos_inf_min_ideal_exp: None,
                    err: None,
                };
            }
            return if neg {
                Self {
                    finite_range: None,
                    intrinsic_pos_inf: false,
                    intrinsic_neg_inf: true,
                    overflow_pos_inf: false,
                    overflow_neg_inf: false,
                    intrinsic_nan: false,
                    overflow_nan: false,
                    unbounded_params: BTreeSet::new(),
                    is_neg_sentinel: true,
                    ex2_pos_inf_min_ideal_exp: None,
                    err: None,
                }
            } else {
                Self {
                    finite_range: None,
                    intrinsic_pos_inf: true,
                    intrinsic_neg_inf: false,
                    overflow_pos_inf: false,
                    overflow_neg_inf: false,
                    intrinsic_nan: false,
                    overflow_nan: false,
                    unbounded_params: BTreeSet::new(),
                    is_neg_sentinel: false,
                    ex2_pos_inf_min_ideal_exp: None,
                    err: None,
                }
            };
        }
        match Dy::from_f32_bits(bits) {
            Some(d) => {
                let mut est = Self::finite_interval(d, d);
                if let Some((c_lo, c_hi)) = basis.and_then(|b| b.snapped_f32_enclosure(bits)) {
                    est.err = Some(ErrorEnvelope::from_snapped_literal(d, c_lo, c_hi));
                }
                est
            }
            None => Self::unknown(),
        }
    }

    pub(super) fn from_f64_bits(bits: u64) -> Self {
        let v = f64::from_bits(bits);
        if v.is_nan() {
            return Self {
                finite_range: None,
                intrinsic_pos_inf: false,
                intrinsic_neg_inf: false,
                overflow_pos_inf: false,
                overflow_neg_inf: false,
                intrinsic_nan: true,
                overflow_nan: false,
                unbounded_params: BTreeSet::new(),
                is_neg_sentinel: false,
                ex2_pos_inf_min_ideal_exp: None,
                err: None,
            };
        }
        if v == f64::NEG_INFINITY {
            return Self {
                finite_range: None,
                intrinsic_pos_inf: false,
                intrinsic_neg_inf: true,
                overflow_pos_inf: false,
                overflow_neg_inf: false,
                intrinsic_nan: false,
                overflow_nan: false,
                unbounded_params: BTreeSet::new(),
                is_neg_sentinel: true,
                ex2_pos_inf_min_ideal_exp: None,
                err: None,
            };
        }
        if v == f64::INFINITY {
            return Self {
                finite_range: None,
                intrinsic_pos_inf: true,
                intrinsic_neg_inf: false,
                overflow_pos_inf: false,
                overflow_neg_inf: false,
                intrinsic_nan: false,
                overflow_nan: false,
                unbounded_params: BTreeSet::new(),
                is_neg_sentinel: false,
                ex2_pos_inf_min_ideal_exp: None,
                err: None,
            };
        }
        match Dy::from_f64_exact(v) {
            Some(d) => Self::finite_interval(d, d),
            None => Self::unknown(),
        }
    }

    /// Promotes all overflow non-finite flags to intrinsic whenever `unbounded_params` is empty.
    pub(super) fn enforce_invariants(&mut self) {
        if self.unbounded_params.is_empty() {
            if self.overflow_nan {
                self.intrinsic_nan = true;
                self.overflow_nan = false;
            }
            if self.overflow_pos_inf {
                self.intrinsic_pos_inf = true;
                self.overflow_pos_inf = false;
            }
            if self.overflow_neg_inf {
                self.intrinsic_neg_inf = true;
                self.overflow_neg_inf = false;
            }
        }
    }

    /// Records a `+Inf` arising from finite-range overflow or widening.
    pub(super) fn mark_overflow_pos_inf(&mut self) {
        if self.unbounded_params.is_empty() {
            self.intrinsic_pos_inf = true;
        } else {
            self.overflow_pos_inf = true;
        }
    }

    /// Records a `-Inf` arising from finite-range overflow or widening.
    pub(super) fn mark_overflow_neg_inf(&mut self) {
        if self.unbounded_params.is_empty() {
            self.intrinsic_neg_inf = true;
        } else {
            self.overflow_neg_inf = true;
        }
    }

    /// Records a `NaN` arising from an overflow-induced indeterminate form (`(+Inf)+(-Inf)`,
    /// `0*(+/-Inf)`, `(+/-Inf)/(+/-Inf)`, `sin/cos(+/-Inf)`, or Inf-less format overflow).
    pub(super) fn mark_overflow_nan(&mut self) {
        if self.unbounded_params.is_empty() {
            self.intrinsic_nan = true;
        } else {
            self.overflow_nan = true;
        }
    }

    pub(super) fn may_pos_inf(&self) -> bool {
        self.intrinsic_pos_inf || self.overflow_pos_inf
    }

    pub(super) fn may_neg_inf(&self) -> bool {
        self.intrinsic_neg_inf || self.overflow_neg_inf
    }

    pub(super) fn may_intrinsic_inf(&self) -> bool {
        self.intrinsic_pos_inf || self.intrinsic_neg_inf
    }

    pub(super) fn may_be_nan(&self) -> bool {
        self.intrinsic_nan || self.overflow_nan
    }

    pub(super) fn not_nan(&self) -> bool {
        !self.may_be_nan()
    }

    pub(super) fn is_strictly_finite(&self) -> bool {
        self.not_nan() && !self.may_pos_inf() && !self.may_neg_inf() && self.finite_range.is_some()
    }

    pub(super) fn non_neg(&self) -> bool {
        self.not_nan()
            && !self.may_neg_inf()
            && self.finite_range.is_none_or(|(lo, _)| lo >= Dy::ZERO)
            && (self.finite_range.is_some() || self.may_pos_inf())
    }

    pub(super) fn pos_lb(&self, min_norm: Dy) -> Option<Dy> {
        if self.may_be_nan() || self.may_neg_inf() {
            return None;
        }
        match (self.finite_range, self.may_pos_inf()) {
            (Some((lo, _)), _) if lo >= min_norm => Some(lo),
            (None, true) => Some(Dy::ONE.max(min_norm)),
            _ => None,
        }
    }

    pub(super) fn non_zero_finite(&self, min_norm: Dy) -> bool {
        if !self.is_strictly_finite() {
            return false;
        }
        match self.finite_range {
            Some((lo, hi)) => lo >= min_norm || hi <= min_norm.neg(),
            None => false,
        }
    }

    pub(super) fn may_be_zero(&self) -> bool {
        self.finite_range
            .is_some_and(|(lo, hi)| lo <= Dy::ZERO && hi >= Dy::ZERO)
    }

    pub(super) fn is_pure_neg_inf(&self) -> bool {
        self.finite_range.is_none() && self.may_neg_inf() && !self.may_pos_inf() && self.not_nan()
    }

    /// True iff this interval represents solely the exact `-Inf` sentinel (e.g. causal mask),
    /// carrying zero error perturbation on the `-Inf` branch.
    pub(super) fn is_exact_neg_inf(&self) -> bool {
        self.is_pure_neg_inf() && self.intrinsic_neg_inf && !self.overflow_neg_inf
    }

    /// Flushes subnormal finite inputs to `0.0` when `.ftz` is enabled, widening `err` by at most
    /// `min(min_pos_normal, |x|_max)`.
    pub(super) fn apply_input_ftz(mut self, fmt: FloatFormat, ftz: bool) -> Self {
        if !ftz {
            return self;
        }
        if let Some((lo, hi)) = self.finite_range {
            let min_norm = fmt.min_pos_normal();
            if lo < min_norm && hi > min_norm.neg() && !(lo.is_zero() && hi.is_zero()) {
                self.finite_range = Some(if lo > min_norm.neg() && hi < min_norm {
                    (Dy::ZERO, Dy::ZERO)
                } else {
                    (
                        if lo > Dy::ZERO && lo < min_norm {
                            Dy::ZERO
                        } else {
                            lo
                        },
                        if hi < Dy::ZERO && hi > min_norm.neg() {
                            Dy::ZERO
                        } else {
                            hi
                        },
                    )
                });
                let sub_err = min_norm.min(range_abs_max(lo, hi));
                self.err = self.err.map(|e| e.add_abs_perturbation(sub_err));
            }
        }
        self
    }

    /// Rounds an arithmetically computed real interval into `fmt` under `mode`, optional `.ftz`,
    /// and optional `.satfinite`, updating non-finite flags and `err` on format rounding/clamping.
    pub(super) fn round_to_format(
        mut self,
        fmt: FloatFormat,
        mode: FloatRoundMode,
        ftz: bool,
        satfinite: bool,
    ) -> Self {
        let (u, eta) = fmt.round_error(mode, ftz);
        let max_f = fmt.max_finite();
        let min_clamp = if fmt.spec().unsigned {
            Dy::ZERO
        } else {
            max_f.neg()
        };
        let mut sat_excess = Dy::ZERO;
        if let Some((lo, hi)) = self.finite_range {
            if satfinite {
                if hi > max_f {
                    sat_excess = sat_excess.max(hi.sub_up(max_f));
                }
                if lo < min_clamp {
                    sat_excess = sat_excess.max(min_clamp.sub_up(lo));
                }
            }
            let new_lo = if lo.is_zero() || (lo > Dy::ZERO && ftz && lo < fmt.min_pos_normal()) {
                Dy::ZERO
            } else {
                let slack = lo.abs().mul_up(u).add_up(eta);
                let r = lo.sub_down(slack).cap_down(MAX_MANTISSA_BITS);
                if lo >= Dy::ZERO { r.max(Dy::ZERO) } else { r }
            };
            let new_hi =
                if hi.is_zero() || (hi < Dy::ZERO && ftz && hi.abs() < fmt.min_pos_normal()) {
                    Dy::ZERO
                } else {
                    let slack = hi.abs().mul_up(u).add_up(eta);
                    let r = hi.add_up(slack).cap_up(MAX_MANTISSA_BITS);
                    if hi <= Dy::ZERO { r.min(Dy::ZERO) } else { r }
                };
            self.finite_range = Some((new_lo, new_hi));
        }
        let had_nonfinite_before_sat =
            self.may_pos_inf() || self.may_neg_inf() || self.may_be_nan();
        let mut out = self.clamp_to_format_overflow(fmt, mode, satfinite);
        if (out.is_strictly_finite() && !(satfinite && had_nonfinite_before_sat))
            || (!satfinite
                && out.ex2_pos_inf_min_ideal_exp.is_some()
                && out.not_nan()
                && !out.may_neg_inf())
        {
            out.err = out
                .err
                .map(|e| e.compose_local_error(u, eta.add_up(sat_excess)));
        } else {
            out.err = None;
            out.ex2_pos_inf_min_ideal_exp = None;
        }
        out
    }

    /// Checks and clamps `self` against `fmt`'s representable finite range under `mode` and `satfinite`.
    pub(super) fn clamp_to_format_overflow(
        mut self,
        fmt: FloatFormat,
        mode: FloatRoundMode,
        satfinite: bool,
    ) -> Self {
        let max_f = fmt.max_finite();
        let min_f = if fmt.spec().unsigned {
            if fmt == FloatFormat::Ue8m0 {
                Dy::pow2(-127)
            } else {
                Dy::ZERO
            }
        } else {
            max_f.neg()
        };

        if satfinite {
            if fmt == FloatFormat::E2m1 {
                // Per PTX ISA, `cvt.rn.satfinite.e2m1x2.f32` maps NaN to 0.
                self.intrinsic_nan = false;
                self.overflow_nan = false;
            }
            let mut range = self.finite_range;
            if self.may_pos_inf() {
                range = join_finite_ranges(range, Some((max_f, max_f)));
                self.intrinsic_pos_inf = false;
                self.overflow_pos_inf = false;
            }
            if self.may_neg_inf() {
                range = join_finite_ranges(range, Some((min_f, min_f)));
                self.intrinsic_neg_inf = false;
                self.overflow_neg_inf = false;
            }
            self.ex2_pos_inf_min_ideal_exp = None;
            self.finite_range =
                range.map(|(lo, hi)| (lo.clamp(min_f, max_f), hi.clamp(min_f, max_f)));
            self.enforce_invariants();
            return self;
        }

        let ov_thresh = match mode {
            FloatRoundMode::Rn => fmt.rn_overflow_threshold(),
            FloatRoundMode::Rz | FloatRoundMode::Rm | FloatRoundMode::Rp => max_f,
        };
        if let Some((mut lo, mut hi)) = self.finite_range {
            let hi_overflows = match mode {
                FloatRoundMode::Rn => hi >= ov_thresh,
                FloatRoundMode::Rp => hi > max_f,
                FloatRoundMode::Rz | FloatRoundMode::Rm => false,
            };
            if hi_overflows {
                if fmt.spec().has_inf {
                    self.mark_overflow_pos_inf();
                } else {
                    self.mark_overflow_nan();
                }
                hi = max_f;
            } else if hi > max_f {
                hi = max_f;
            }

            let lo_overflows = if fmt.spec().unsigned {
                false
            } else {
                match mode {
                    FloatRoundMode::Rn => lo <= ov_thresh.neg(),
                    FloatRoundMode::Rm => lo < min_f,
                    FloatRoundMode::Rz | FloatRoundMode::Rp => false,
                }
            };
            if lo_overflows {
                if fmt.spec().has_inf {
                    self.mark_overflow_neg_inf();
                } else {
                    self.mark_overflow_nan();
                }
                lo = min_f;
            } else if lo < min_f {
                lo = min_f;
            }

            if lo > hi {
                self.finite_range = None;
            } else {
                self.finite_range = Some((lo, hi));
            }
        }
        if !fmt.spec().has_inf {
            if self.may_intrinsic_inf() {
                self.intrinsic_nan = true;
            } else if self.may_pos_inf() || self.may_neg_inf() {
                self.mark_overflow_nan();
            }
            self.intrinsic_pos_inf = false;
            self.intrinsic_neg_inf = false;
            self.overflow_pos_inf = false;
            self.overflow_neg_inf = false;
            self.ex2_pos_inf_min_ideal_exp = None;
        }
        if !self.is_strictly_finite()
            && !(self.ex2_pos_inf_min_ideal_exp.is_some()
                && self.not_nan()
                && !self.may_neg_inf()
                && self.finite_range.is_some())
        {
            self.err = None;
            self.ex2_pos_inf_min_ideal_exp = None;
        }
        self.enforce_invariants();
        self
    }

    pub(super) fn join(a: &Self, b: &Self) -> Self {
        let finite_range = join_finite_ranges(a.finite_range, b.finite_range);
        let unbounded_params: BTreeSet<String> = a
            .unbounded_params
            .union(&b.unbounded_params)
            .cloned()
            .collect();
        let ex2_pos_inf_min_ideal_exp =
            if a.may_be_nan() || b.may_be_nan() || a.may_neg_inf() || b.may_neg_inf() {
                None
            } else if a.may_pos_inf() && b.may_pos_inf() {
                a.ex2_pos_inf_min_ideal_exp
                    .zip(b.ex2_pos_inf_min_ideal_exp)
                    .map(|(x, y)| x.min(y))
            } else if a.may_pos_inf() && b.is_strictly_finite() {
                a.ex2_pos_inf_min_ideal_exp
            } else if b.may_pos_inf() && a.is_strictly_finite() {
                b.ex2_pos_inf_min_ideal_exp
            } else {
                None
            };
        let err = if a.is_exact_neg_inf() && b.is_strictly_finite() {
            b.err
        } else if b.is_exact_neg_inf() && a.is_strictly_finite() {
            a.err
        } else if (a.is_strictly_finite()
            || (a.ex2_pos_inf_min_ideal_exp.is_some()
                && a.not_nan()
                && !a.may_neg_inf()
                && a.finite_range.is_some()))
            && (b.is_strictly_finite()
                || (b.ex2_pos_inf_min_ideal_exp.is_some()
                    && b.not_nan()
                    && !b.may_neg_inf()
                    && b.finite_range.is_some()))
        {
            a.err.zip(b.err).map(|(ea, eb)| ErrorEnvelope::join(ea, eb))
        } else {
            None
        };
        let mut out = Self {
            finite_range,
            intrinsic_pos_inf: a.intrinsic_pos_inf || b.intrinsic_pos_inf,
            intrinsic_neg_inf: a.intrinsic_neg_inf || b.intrinsic_neg_inf,
            overflow_pos_inf: a.overflow_pos_inf || b.overflow_pos_inf,
            overflow_neg_inf: a.overflow_neg_inf || b.overflow_neg_inf,
            intrinsic_nan: a.intrinsic_nan || b.intrinsic_nan,
            overflow_nan: a.overflow_nan || b.overflow_nan,
            unbounded_params,
            is_neg_sentinel: a.is_neg_sentinel && b.is_neg_sentinel,
            ex2_pos_inf_min_ideal_exp,
            err,
        };
        out.enforce_invariants();
        out
    }

    /// 1-step widening at loop headers for non-summarized recurrences, guaranteeing convergence.
    pub(super) fn widen_loop(prev: &Self, incoming: &Self) -> Self {
        let mut joined = Self::join(prev, incoming);
        let mut widened_range = false;
        if let (Some((plo, phi)), Some((nlo, nhi))) = (prev.finite_range, joined.finite_range) {
            let mut lo = nlo;
            let mut hi = nhi;
            if nlo < plo {
                widened_range = true;
                if prev.non_neg() && incoming.non_neg() {
                    lo = Dy::ZERO;
                } else {
                    lo = widen_sentinel_neg();
                    joined.mark_overflow_neg_inf();
                }
            }
            if nhi > phi {
                widened_range = true;
                hi = widen_sentinel_pos();
                joined.mark_overflow_pos_inf();
            }
            joined.finite_range = Some((lo, hi));
        }
        joined.ex2_pos_inf_min_ideal_exp = if !widened_range
            && let (Some(pz), Some(jz)) = (
                prev.ex2_pos_inf_min_ideal_exp,
                joined.ex2_pos_inf_min_ideal_exp,
            )
            && jz >= pz
        {
            Some(pz)
        } else {
            None
        };
        joined.err = if widened_range
            || (!joined.is_strictly_finite() && joined.ex2_pos_inf_min_ideal_exp.is_none())
        {
            None
        } else {
            prev.err
                .zip(incoming.err)
                .and_then(|(pe, ie)| ErrorEnvelope::widen_loop(pe, ie))
        };
        joined.enforce_invariants();
        joined
    }
}

pub(super) fn join_finite_ranges(a: Option<(Dy, Dy)>, b: Option<(Dy, Dy)>) -> Option<(Dy, Dy)> {
    match (a, b) {
        (Some((alo, ahi)), Some((blo, bhi))) => Some((
            alo.min(blo).cap_down(MAX_MANTISSA_BITS),
            ahi.max(bhi).cap_up(MAX_MANTISSA_BITS),
        )),
        (Some(r), None) | (None, Some(r)) => Some(r),
        (None, None) => None,
    }
}

/// Typed floating-point or packed-element register value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RegVal {
    Scalar {
        fmt: FloatFormat,
        est: FloatInterval,
    },
    Packed {
        dtype: SpecDType,
        est: FloatInterval,
    },
    Unknown,
}

impl RegVal {
    /// Extracts the underlying [`FloatInterval`] iff `self` matches `expected_fmt`'s register
    /// representation (`Scalar` for `F32`/`F64`, `Packed` for `F16`/`Bf16`).
    pub(super) fn as_float_interval(&self, expected_fmt: FloatFormat) -> Option<FloatInterval> {
        match (expected_fmt, self) {
            (
                FloatFormat::F32,
                Self::Scalar {
                    fmt: FloatFormat::F32,
                    est,
                },
            )
            | (
                FloatFormat::F64,
                Self::Scalar {
                    fmt: FloatFormat::F64,
                    est,
                },
            )
            | (
                FloatFormat::F16,
                Self::Packed {
                    dtype: SpecDType::F16,
                    est,
                },
            )
            | (
                FloatFormat::Bf16,
                Self::Packed {
                    dtype: SpecDType::Bf16,
                    est,
                },
            ) => Some(est.clone()),
            _ => None,
        }
    }

    pub(super) fn clear_err(&mut self) {
        match self {
            Self::Scalar { est, .. } | Self::Packed { est, .. } => {
                est.err = None;
                est.ex2_pos_inf_min_ideal_exp = None;
            }
            Self::Unknown => {}
        }
    }

    pub(super) fn join(a: &Self, b: &Self) -> Self {
        match (a, b) {
            (Self::Scalar { fmt: fa, est: ea }, Self::Scalar { fmt: fb, est: eb }) if fa == fb => {
                Self::Scalar {
                    fmt: *fa,
                    est: FloatInterval::join(ea, eb),
                }
            }
            (Self::Packed { dtype: da, est: ea }, Self::Packed { dtype: db, est: eb })
                if da == db =>
            {
                Self::Packed {
                    dtype: *da,
                    est: FloatInterval::join(ea, eb),
                }
            }
            _ => Self::Unknown,
        }
    }

    pub(super) fn widen_loop(prev: &Self, incoming: &Self) -> Self {
        match (prev, incoming) {
            (Self::Scalar { fmt: fa, est: ea }, Self::Scalar { fmt: fb, est: eb }) if fa == fb => {
                Self::Scalar {
                    fmt: *fa,
                    est: FloatInterval::widen_loop(ea, eb),
                }
            }
            (Self::Packed { dtype: da, est: ea }, Self::Packed { dtype: db, est: eb })
                if da == db =>
            {
                Self::Packed {
                    dtype: *da,
                    est: FloatInterval::widen_loop(ea, eb),
                }
            }
            _ => Self::Unknown,
        }
    }
}

/// Exact integer register interval `[lo, hi]` for sound `cvt.<float>.<int>` bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IntRange {
    pub(super) lo: i128,
    pub(super) hi: i128,
}

impl IntRange {
    pub(super) fn single(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    pub(super) fn new(lo: i128, hi: i128) -> Self {
        if lo <= hi {
            Self { lo, hi }
        } else {
            Self { lo: hi, hi: lo }
        }
    }

    pub(super) fn join(a: Self, b: Self) -> Self {
        Self {
            lo: a.lo.min(b.lo),
            hi: a.hi.max(b.hi),
        }
    }

    pub(super) fn widen_loop(prev: Self, incoming: Self) -> Self {
        const CAP: i128 = 1i128 << 64;
        let joined = Self::join(prev, incoming);
        let lo = if joined.lo < prev.lo {
            if prev.lo >= 0 && incoming.lo >= 0 {
                0
            } else {
                -CAP
            }
        } else {
            joined.lo
        };
        let hi = if joined.hi > prev.hi { CAP } else { joined.hi };
        Self { lo, hi }
    }
}

/// Unified typed value summary stored in a shared-memory region slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SmemSliceEntry {
    pub(super) dtype: Option<SpecDType>,
    pub(super) val: FloatInterval,
    pub(super) tainted_unknown: bool,
}

/// Per-region slice-aware shared-memory summary collected across CFG passes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SmemSummary {
    pub(super) regions: BTreeMap<u32, BTreeMap<SmemSpan, SmemSliceEntry>>,
}

impl SmemSummary {
    /// Records a weak-update write of `(dtype, val)` into `(region_id, span)`.
    /// Overlapping writes of distinct dtypes or unknown/unverified sources taint the slice.
    pub(super) fn record_write(
        &mut self,
        region_id: u32,
        span: SmemSpan,
        dtype: Option<SpecDType>,
        val: FloatInterval,
        unknown_write: bool,
    ) {
        let map = self.regions.entry(region_id).or_default();
        if let Some(existing) = map.get_mut(&span) {
            if unknown_write || dtype.is_none() || existing.dtype != dtype {
                existing.tainted_unknown = true;
                existing.val = FloatInterval::unknown();
            } else if !existing.tainted_unknown {
                existing.val = FloatInterval::join(&existing.val, &val);
            }
        } else {
            let tainted = unknown_write || dtype.is_none();
            map.insert(
                span,
                SmemSliceEntry {
                    dtype,
                    val: if tainted {
                        FloatInterval::unknown()
                    } else {
                        val
                    },
                    tainted_unknown: tainted,
                },
            );
        }
    }

    fn combine_entries(a: &SmemSliceEntry, b: &SmemSliceEntry, widen: bool) -> SmemSliceEntry {
        if a.tainted_unknown || b.tainted_unknown || a.dtype.is_none() || a.dtype != b.dtype {
            SmemSliceEntry {
                dtype: a.dtype.filter(|&dt| Some(dt) == b.dtype),
                val: FloatInterval::unknown(),
                tainted_unknown: true,
            }
        } else {
            SmemSliceEntry {
                dtype: a.dtype,
                val: if widen {
                    FloatInterval::widen_loop(&a.val, &b.val)
                } else {
                    FloatInterval::join(&a.val, &b.val)
                },
                tainted_unknown: false,
            }
        }
    }

    fn combine(a: &Self, b: &Self, widen: bool) -> Self {
        let mut regions: BTreeMap<u32, BTreeMap<SmemSpan, SmemSliceEntry>> = BTreeMap::new();
        for (&reg_id, map_a) in &a.regions {
            let mut merged = map_a.clone();
            if let Some(map_b) = b.regions.get(&reg_id) {
                for (&span, eb) in map_b {
                    merged
                        .entry(span)
                        .and_modify(|ea| *ea = Self::combine_entries(ea, eb, widen))
                        .or_insert_with(|| eb.clone());
                }
            }
            regions.insert(reg_id, merged);
        }
        for (&reg_id, map_b) in &b.regions {
            regions.entry(reg_id).or_insert_with(|| map_b.clone());
        }
        Self { regions }
    }

    /// Joins two flow-sensitive shared-memory summaries pointwise across written `(region, span)`
    /// slices. Unioning present keys is sound because `read_verified` only consumes regions in
    /// `verified_smem_regions` where Verus proved `Sync`, `SharedAccessDisjoint`, and
    /// `SharedReadInitialized`.
    pub(super) fn join(a: &Self, b: &Self) -> Self {
        Self::combine(a, b, false)
    }

    /// Widens shared-memory slice summaries across a loop back-edge to guarantee finite convergence.
    pub(super) fn widen_loop(prev: &Self, incoming: &Self) -> Self {
        Self::combine(prev, incoming, true)
    }

    /// Taints every slice whose summary changed since `prev` (or was newly inserted) to `Unknown`.
    pub(super) fn taint_changed_slices(&mut self, prev: &SmemSummary) {
        for (&region_id, map) in &mut self.regions {
            let prev_map = prev.regions.get(&region_id);
            for (span, entry) in map.iter_mut() {
                let changed = match prev_map.and_then(|pm| pm.get(span)) {
                    Some(prev_entry) => prev_entry != entry,
                    None => true,
                };
                if changed {
                    entry.tainted_unknown = true;
                    entry.val = FloatInterval::unknown();
                }
            }
        }
    }

    /// Clears pointwise error envelopes across every tracked shared-memory slice.
    pub(super) fn clear_all_err_envelopes(&mut self) {
        for map in self.regions.values_mut() {
            for entry in map.values_mut() {
                entry.val.err = None;
                entry.val.ex2_pos_inf_min_ideal_exp = None;
            }
        }
    }

    /// Reads the joined typed summary overlapping `(region_id, span)` iff `region_id` is in
    /// `verified_smem_regions`, at least one overlapping write exists, zero overlapping writes are
    /// tainted, and all overlapping writes agree on a single compatible `SpecDType`.
    pub(super) fn read_verified(
        &self,
        region_id: u32,
        span: SmemSpan,
        verified_smem_regions: &BTreeSet<u32>,
    ) -> Option<(SpecDType, FloatInterval)> {
        if !verified_smem_regions.contains(&region_id) {
            return None;
        }
        let map = self.regions.get(&region_id)?;
        let mut dtype_acc: Option<SpecDType> = None;
        let mut val_acc: Option<FloatInterval> = None;
        for (entry_span, entry) in map {
            if !entry_span.overlaps(&span) {
                continue;
            }
            if entry.tainted_unknown {
                return None;
            }
            let dt = entry.dtype?;
            if let Some(prev_dt) = dtype_acc
                && prev_dt != dt
            {
                return None;
            }
            dtype_acc = Some(dt);
            val_acc = Some(match val_acc {
                Some(prev) => FloatInterval::join(&prev, &entry.val),
                None => entry.val.clone(),
            });
        }
        Some((dtype_acc?, val_acc?))
    }
}

/// Pointwise square-dominance lower bound `u_hw + sub_hw >= c_hw * x_hw^2` and
/// (when `c_ideal = Some(ci)`) `u* >= ci * (x*)^2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SqLowerBound {
    pub(super) c_hw: Dy,
    pub(super) sub_hw: Dy,
    pub(super) c_ideal: Option<Dy>,
}

impl SqLowerBound {
    pub(super) fn join(a: Self, b: Self) -> Self {
        Self {
            c_hw: a.c_hw.min(b.c_hw),
            sub_hw: a.sub_hw.max(b.sub_hw),
            c_ideal: a.c_ideal.zip(b.c_ideal).map(|(x, y)| x.min(y)),
        }
    }

    /// Combines two simultaneously valid bounds on the same register while keeping `(c_hw, sub_hw)` paired.
    pub(super) fn tighten_max(a: Self, b: Self) -> Self {
        let (c_hw, sub_hw) = if a.c_hw > b.c_hw || (a.c_hw == b.c_hw && a.sub_hw < b.sub_hw) {
            (a.c_hw, a.sub_hw)
        } else {
            (b.c_hw, b.sub_hw)
        };
        let c_ideal = match (a.c_ideal, b.c_ideal) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
        Self {
            c_hw,
            sub_hw,
            c_ideal,
        }
    }
}

/// Derived reciprocal-sqrt product bound:
/// `|x_hw * rsqrt_hw(u_hw)| <= hw_slope + |x_hw|_max * sfu_abs`, and
/// (when `ideal_bound = Some(ib)`) `|x* * rsqrt(u*)| <= ib`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RsqrtSqBound {
    pub(super) hw_slope: Dy,
    pub(super) sfu_abs: Dy,
    pub(super) ideal_bound: Option<Dy>,
}

impl RsqrtSqBound {
    pub(super) fn join(a: Self, b: Self) -> Self {
        Self {
            hw_slope: a.hw_slope.max(b.hw_slope),
            sfu_abs: a.sfu_abs.max(b.sfu_abs),
            ideal_bound: a.ideal_bound.zip(b.ideal_bound).map(|(x, y)| x.max(y)),
        }
    }
}

/// Invalidates every square-dominance lower bound referencing `written_reg`.
pub(super) fn invalidate_stale_sq_lbs(
    sq_sum_lbs: &mut BTreeMap<String, BTreeMap<String, SqLowerBound>>,
    rsqrt_sq_lbs: &mut BTreeMap<String, BTreeMap<String, RsqrtSqBound>>,
    written_reg: &str,
) {
    sq_sum_lbs.remove(written_reg);
    for lbs in sq_sum_lbs.values_mut() {
        lbs.remove(written_reg);
    }
    sq_sum_lbs.retain(|_, lbs| !lbs.is_empty());

    rsqrt_sq_lbs.remove(written_reg);
    for lbs in rsqrt_sq_lbs.values_mut() {
        lbs.remove(written_reg);
    }
    rsqrt_sq_lbs.retain(|_, lbs| !lbs.is_empty());
}

/// Simple single-source integer register provenance used for sound branch-guard refinement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum IntDef {
    Mov(String),
    AddConst(String, i128),
    MinConst(String, i128),
    MaxConst(String, i128),
    BitAndConst(String, i128),
}

impl IntDef {
    pub(super) fn src_reg(&self) -> &str {
        match self {
            Self::Mov(s)
            | Self::AddConst(s, _)
            | Self::MinConst(s, _)
            | Self::MaxConst(s, _)
            | Self::BitAndConst(s, _) => s.as_str(),
        }
    }
}

/// Simple integer predicate comparison `reg <op> rhs` for sound branch-guard pruning/refinement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct IntPredCmp {
    pub(super) reg: String,
    pub(super) op: CmpOp,
    pub(super) rhs: i128,
}

impl IntPredCmp {
    pub(super) fn negated(&self) -> Self {
        let op = match self.op {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Lt => CmpOp::Ge,
            CmpOp::Le => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Le,
            CmpOp::Ge => CmpOp::Lt,
        };
        Self {
            reg: self.reg.clone(),
            op,
            rhs: self.rhs,
        }
    }
}

/// Abstract program state at a basic-block boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BlockState {
    pub(super) regs: BTreeMap<String, RegVal>,
    pub(super) int_ranges: BTreeMap<String, IntRange>,
    pub(super) int_defs: BTreeMap<String, IntDef>,
    pub(super) int_preds: BTreeMap<String, IntPredCmp>,
    pub(super) tags: BTreeMap<String, SoftmaxTag>,
    /// Flow-sensitive provenance tags for magic-integer range-reduced `exp2`/`exp` sequences.
    pub(super) exp_tags: BTreeMap<String, ExpRangeTag>,
    /// Registers fed by `shfl`, `ld.shared`, or shared `atom` (cross-lane reduction inputs).
    pub(super) from_cross_lane: BTreeSet<String>,
    /// Flow-sensitive slice-aware shared-memory summary along CFG paths reaching this point.
    pub(super) smem: SmemSummary,
    /// Predicate registers derived from inexact floating-point comparisons where hardware and
    /// ideal execution may disagree on branch direction.
    pub(super) inexact_preds: BTreeSet<String>,
    /// Sticky taint indicating control flow reaching this block depended on an inexact float branch.
    pub(super) inexact_control: bool,
    /// Pointwise square-dominance lower bounds `sq_sum_lbs[u][x]` proving `u_hw + sub_hw >= c_hw * x_hw^2`.
    pub(super) sq_sum_lbs: BTreeMap<String, BTreeMap<String, SqLowerBound>>,
    /// Derived reciprocal-sqrt product bounds `rsqrt_sq_lbs[inv][x]`.
    pub(super) rsqrt_sq_lbs: BTreeMap<String, BTreeMap<String, RsqrtSqBound>>,
}

fn combine_sq_sum_lbs(
    a: &BTreeMap<String, BTreeMap<String, SqLowerBound>>,
    b: &BTreeMap<String, BTreeMap<String, SqLowerBound>>,
    widen: bool,
) -> BTreeMap<String, BTreeMap<String, SqLowerBound>> {
    let mut out = BTreeMap::new();
    for (u, ma) in a {
        if let Some(mb) = b.get(u) {
            let mut merged = BTreeMap::new();
            for (x, &ca) in ma {
                if let Some(&cb) = mb.get(x) {
                    let j = SqLowerBound::join(ca, cb);
                    if !widen
                        || (j.c_hw == ca.c_hw
                            && j.sub_hw == ca.sub_hw
                            && (j.c_ideal == ca.c_ideal || j.c_ideal.is_none()))
                    {
                        merged.insert(x.clone(), j);
                    }
                }
            }
            if !merged.is_empty() {
                out.insert(u.clone(), merged);
            }
        }
    }
    out
}

fn combine_rsqrt_sq_lbs(
    a: &BTreeMap<String, BTreeMap<String, RsqrtSqBound>>,
    b: &BTreeMap<String, BTreeMap<String, RsqrtSqBound>>,
    widen: bool,
) -> BTreeMap<String, BTreeMap<String, RsqrtSqBound>> {
    let mut out = BTreeMap::new();
    for (u, ma) in a {
        if let Some(mb) = b.get(u) {
            let mut merged = BTreeMap::new();
            for (x, &ca) in ma {
                if let Some(&cb) = mb.get(x) {
                    let j = RsqrtSqBound::join(ca, cb);
                    if !widen
                        || (j.hw_slope == ca.hw_slope
                            && j.sfu_abs == ca.sfu_abs
                            && (j.ideal_bound == ca.ideal_bound || j.ideal_bound.is_none()))
                    {
                        merged.insert(x.clone(), j);
                    }
                }
            }
            if !merged.is_empty() {
                out.insert(u.clone(), merged);
            }
        }
    }
    out
}

impl BlockState {
    /// Clears all register and shared-memory error envelopes along with relational/softmax tags.
    pub(super) fn clear_all_err_envelopes(&mut self) {
        for rv in self.regs.values_mut() {
            rv.clear_err();
        }
        self.smem.clear_all_err_envelopes();
        self.tags.clear();
        self.exp_tags.clear();
        self.sq_sum_lbs.clear();
        self.rsqrt_sq_lbs.clear();
    }

    /// Marks control flow as dependent on an inexact floating-point branch and clears all error envelopes.
    pub(super) fn taint_inexact_control(&mut self) {
        self.inexact_control = true;
        self.clear_all_err_envelopes();
    }

    pub(super) fn join(a: &Self, b: &Self) -> Self {
        let mut regs = BTreeMap::new();
        for (k, va) in &a.regs {
            if let Some(vb) = b.regs.get(k) {
                regs.insert(k.clone(), RegVal::join(va, vb));
            }
        }
        let mut int_ranges = BTreeMap::new();
        for (k, &ia) in &a.int_ranges {
            if let Some(&ib) = b.int_ranges.get(k) {
                int_ranges.insert(k.clone(), IntRange::join(ia, ib));
            }
        }
        let mut tags = BTreeMap::new();
        for (k, ta) in &a.tags {
            if b.tags.get(k) == Some(ta) {
                tags.insert(k.clone(), ta.clone());
            }
        }
        let mut exp_tags = BTreeMap::new();
        for (k, ta) in &a.exp_tags {
            if b.exp_tags.get(k) == Some(ta) {
                exp_tags.insert(k.clone(), ta.clone());
            }
        }
        let from_cross_lane: BTreeSet<String> = a
            .from_cross_lane
            .union(&b.from_cross_lane)
            .cloned()
            .collect();
        let smem = SmemSummary::join(&a.smem, &b.smem);
        let inexact_preds: BTreeSet<String> =
            a.inexact_preds.union(&b.inexact_preds).cloned().collect();
        let inexact_control = a.inexact_control || b.inexact_control;
        let sq_sum_lbs = combine_sq_sum_lbs(&a.sq_sum_lbs, &b.sq_sum_lbs, false);
        let rsqrt_sq_lbs = combine_rsqrt_sq_lbs(&a.rsqrt_sq_lbs, &b.rsqrt_sq_lbs, false);
        let mut int_defs = BTreeMap::new();
        for (k, da) in &a.int_defs {
            if b.int_defs.get(k) == Some(da) {
                int_defs.insert(k.clone(), da.clone());
            }
        }
        let mut int_preds = BTreeMap::new();
        for (k, pa) in &a.int_preds {
            if b.int_preds.get(k) == Some(pa) {
                int_preds.insert(k.clone(), pa.clone());
            }
        }
        let mut out = Self {
            regs,
            int_ranges,
            int_defs,
            int_preds,
            tags,
            exp_tags,
            from_cross_lane,
            smem,
            inexact_preds,
            inexact_control,
            sq_sum_lbs,
            rsqrt_sq_lbs,
        };
        if out.inexact_control {
            out.clear_all_err_envelopes();
        }
        out
    }

    pub(super) fn widen_loop(prev: &Self, incoming: &Self) -> Self {
        let mut regs = BTreeMap::new();
        for (k, va) in &prev.regs {
            if let Some(vb) = incoming.regs.get(k) {
                regs.insert(k.clone(), RegVal::widen_loop(va, vb));
            }
        }
        let mut int_ranges = BTreeMap::new();
        for (k, &ia) in &prev.int_ranges {
            if let Some(&ib) = incoming.int_ranges.get(k) {
                int_ranges.insert(k.clone(), IntRange::widen_loop(ia, ib));
            }
        }
        let mut tags = BTreeMap::new();
        for (k, ta) in &prev.tags {
            if incoming.tags.get(k) == Some(ta) {
                tags.insert(k.clone(), ta.clone());
            }
        }
        let exp_tags = keep_const_exp_tags_only(&prev.exp_tags, &incoming.exp_tags);
        let from_cross_lane: BTreeSet<String> = prev
            .from_cross_lane
            .union(&incoming.from_cross_lane)
            .cloned()
            .collect();
        let smem = SmemSummary::widen_loop(&prev.smem, &incoming.smem);
        let inexact_preds: BTreeSet<String> = prev
            .inexact_preds
            .union(&incoming.inexact_preds)
            .cloned()
            .collect();
        let inexact_control = prev.inexact_control || incoming.inexact_control;
        let sq_sum_lbs = combine_sq_sum_lbs(&prev.sq_sum_lbs, &incoming.sq_sum_lbs, true);
        let rsqrt_sq_lbs = combine_rsqrt_sq_lbs(&prev.rsqrt_sq_lbs, &incoming.rsqrt_sq_lbs, true);
        let mut int_defs = BTreeMap::new();
        for (k, da) in &prev.int_defs {
            if incoming.int_defs.get(k) == Some(da) {
                int_defs.insert(k.clone(), da.clone());
            }
        }
        let mut int_preds = BTreeMap::new();
        for (k, pa) in &prev.int_preds {
            if incoming.int_preds.get(k) == Some(pa) {
                int_preds.insert(k.clone(), pa.clone());
            }
        }
        let mut out = Self {
            regs,
            int_ranges,
            int_defs,
            int_preds,
            tags,
            exp_tags,
            from_cross_lane,
            smem,
            inexact_preds,
            inexact_control,
            sq_sum_lbs,
            rsqrt_sq_lbs,
        };
        if out.inexact_control {
            out.clear_all_err_envelopes();
        }
        out
    }
}
