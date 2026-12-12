//! Outward-rounded pointwise affine error envelopes (`ErrorEnvelope`), exact nonlinear
//! sensitivity transfers, and concave 3-point `ErrorTolerance` certification.

use super::domain::{
    dy_ex2_down, dy_ex2_up, dy_lg2_down, dy_lg2_up, dy_tanh_down, dy_tanh_up, range_abs_max,
    range_abs_min,
};
use crate::hw_numerics::{Dy, MAX_MANTISSA_BITS, dy_ln_2_bounds, dy_log2_e_bounds};
use crate::spec::{ErrorTolerance, ToleranceScale};

/// Certified lower bound on `pi / 2` (`1.5707963267948966...`).
fn half_pi_lo() -> Dy {
    Dy::from_f64_exact(std::f64::consts::FRAC_PI_2)
        .unwrap_or(Dy::ONE)
        .sub_down(Dy::pow2(-52))
}

pub(super) fn log2e_up() -> Dy {
    dy_log2_e_bounds().1
}

pub(super) fn ln2_up() -> Dy {
    dy_ln_2_bounds().1
}

pub(super) fn dy_abs_diff_up(a: Dy, b: Dy) -> Dy {
    if a >= b { a.sub_up(b) } else { b.sub_up(a) }
}

/// Outward-rounded pointwise affine + worst-case error envelope over `hw_numerics::Dy`.
///
/// Soundness invariants for every concrete execution `w` reaching a strictly finite value:
/// 1. `ideal_lo <= x*(w) <= ideal_hi`
/// 2. `0 <= mag_lo <= M*(w) <= mag_hi` and `|x*(w)| <= M*(w)`
/// 3. `|h(w) - x*(w)| <= max_abs_err`
/// 4. `|h(w) - x*(w)| <= exact_rel * |x*(w)| + exact_abs`
/// 5. `|h(w) - x*(w)| <= mag_rel   * M*(w)   + mag_abs`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ErrorEnvelope {
    pub(super) ideal_lo: Dy,
    pub(super) ideal_hi: Dy,
    pub(super) mag_lo: Dy,
    pub(super) mag_hi: Dy,
    pub(super) exact_rel: Dy,
    pub(super) exact_abs: Dy,
    pub(super) mag_rel: Dy,
    pub(super) mag_abs: Dy,
    pub(super) max_abs_err: Dy,
}

impl ErrorEnvelope {
    /// Zero-error envelope for an exact finite input or unsnapped literal in `[lo, hi]`.
    pub(super) fn exact(lo: Dy, hi: Dy) -> Self {
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let lo = lo.cap_down(MAX_MANTISSA_BITS);
        let hi = hi.cap_up(MAX_MANTISSA_BITS);
        let m_lo = range_abs_min(lo, hi);
        let m_hi = range_abs_max(lo, hi);
        Self {
            ideal_lo: lo,
            ideal_hi: hi,
            mag_lo: m_lo,
            mag_hi: m_hi,
            exact_rel: Dy::ZERO,
            exact_abs: Dy::ZERO,
            mag_rel: Dy::ZERO,
            mag_abs: Dy::ZERO,
            max_abs_err: Dy::ZERO,
        }
    }

    /// Envelope for an `f32` literal `hw` that `SpecBasis` snapped to ideal enclosure `[c_lo, c_hi]`.
    pub(super) fn from_snapped_literal(hw: Dy, c_lo: Dy, c_hi: Dy) -> Self {
        let (c_lo, c_hi) = if c_lo <= c_hi {
            (c_lo, c_hi)
        } else {
            (c_hi, c_lo)
        };
        let lo = c_lo.cap_down(MAX_MANTISSA_BITS);
        let hi = c_hi.cap_up(MAX_MANTISSA_BITS);
        let e = dy_abs_diff_up(hw, lo)
            .max(dy_abs_diff_up(hw, hi))
            .cap_up(MAX_MANTISSA_BITS);
        let min_abs = range_abs_min(lo, hi);
        let max_abs = range_abs_max(lo, hi);
        let (rel, abs) = if min_abs > Dy::ZERO {
            match e.div_up(min_abs) {
                Some(r) => (r, Dy::ZERO),
                None => (Dy::ZERO, e),
            }
        } else {
            (Dy::ZERO, e)
        };
        Self {
            ideal_lo: lo,
            ideal_hi: hi,
            mag_lo: min_abs,
            mag_hi: max_abs,
            exact_rel: rel,
            exact_abs: abs,
            mag_rel: rel,
            mag_abs: abs,
            max_abs_err: e,
        }
        .tighten()
    }

    /// Normalizes, caps mantissas outward to `MAX_MANTISSA_BITS`, and enforces cross-field bounds.
    pub(super) fn tighten(mut self) -> Self {
        if self.ideal_lo > self.ideal_hi {
            std::mem::swap(&mut self.ideal_lo, &mut self.ideal_hi);
        }
        self.ideal_lo = self.ideal_lo.cap_down(MAX_MANTISSA_BITS);
        self.ideal_hi = self.ideal_hi.cap_up(MAX_MANTISSA_BITS);
        let i_min = range_abs_min(self.ideal_lo, self.ideal_hi);
        let i_max = range_abs_max(self.ideal_lo, self.ideal_hi);
        self.mag_lo = self
            .mag_lo
            .max(Dy::ZERO)
            .max(i_min)
            .cap_down(MAX_MANTISSA_BITS);
        self.mag_hi = self
            .mag_hi
            .max(i_max)
            .max(self.mag_lo)
            .cap_up(MAX_MANTISSA_BITS);
        self.exact_rel = self.exact_rel.max(Dy::ZERO).cap_up(MAX_MANTISSA_BITS);
        self.exact_abs = self.exact_abs.max(Dy::ZERO).cap_up(MAX_MANTISSA_BITS);
        self.mag_rel = self.mag_rel.max(Dy::ZERO).cap_up(MAX_MANTISSA_BITS);
        self.mag_abs = self.mag_abs.max(Dy::ZERO).cap_up(MAX_MANTISSA_BITS);
        if self.exact_rel <= self.mag_rel && self.exact_abs <= self.mag_abs {
            self.mag_rel = self.exact_rel;
            self.mag_abs = self.exact_abs;
        }
        let from_ex = self.exact_rel.mul_up(i_max).add_up(self.exact_abs);
        let from_mag = self.mag_rel.mul_up(self.mag_hi).add_up(self.mag_abs);
        self.max_abs_err = self
            .max_abs_err
            .max(Dy::ZERO)
            .min(from_ex)
            .min(from_mag)
            .cap_up(MAX_MANTISSA_BITS);
        self
    }

    /// Composes a local hardware rounding or SFU error `|h - z| <= delta_rel * |z| + delta_abs`.
    pub(super) fn compose_local_error(self, delta_rel: Dy, delta_abs: Dy) -> Self {
        let q = Dy::ONE.add_up(delta_rel);
        let i_max = range_abs_max(self.ideal_lo, self.ideal_hi);
        Self {
            ideal_lo: self.ideal_lo,
            ideal_hi: self.ideal_hi,
            mag_lo: self.mag_lo,
            mag_hi: self.mag_hi,
            exact_rel: delta_rel.add_up(q.mul_up(self.exact_rel)),
            exact_abs: q.mul_up(self.exact_abs).add_up(delta_abs),
            mag_rel: delta_rel.add_up(q.mul_up(self.mag_rel)),
            mag_abs: q.mul_up(self.mag_abs).add_up(delta_abs),
            max_abs_err: delta_rel
                .mul_up(i_max)
                .add_up(q.mul_up(self.max_abs_err))
                .add_up(delta_abs),
        }
        .tighten()
    }

    /// Adds a purely additive perturbation `delta >= 0` (e.g. integer-rounding or predicate flip).
    pub(super) fn add_abs_perturbation(self, delta: Dy) -> Self {
        Self {
            exact_abs: self.exact_abs.add_up(delta),
            mag_abs: self.mag_abs.add_up(delta),
            max_abs_err: self.max_abs_err.add_up(delta),
            ..self
        }
        .tighten()
    }

    /// Pointwise sound join across control-flow merges or vector lanes.
    pub(super) fn join(a: Self, b: Self) -> Self {
        Self {
            ideal_lo: a.ideal_lo.min(b.ideal_lo),
            ideal_hi: a.ideal_hi.max(b.ideal_hi),
            mag_lo: a.mag_lo.min(b.mag_lo),
            mag_hi: a.mag_hi.max(b.mag_hi),
            exact_rel: a.exact_rel.max(b.exact_rel),
            exact_abs: a.exact_abs.max(b.exact_abs),
            mag_rel: a.mag_rel.max(b.mag_rel),
            mag_abs: a.mag_abs.max(b.mag_abs),
            max_abs_err: a.max_abs_err.max(b.max_abs_err),
        }
        .tighten()
    }

    /// One-step widening on unsummarized loop back-edges: keeps `Some` iff error bounds stabilized
    /// (chain height <= 2), otherwise fails closed to `None`.
    pub(super) fn widen_loop(prev: Self, incoming: Self) -> Option<Self> {
        let j = Self::join(prev, incoming);
        if j.exact_rel <= prev.exact_rel
            && j.exact_abs <= prev.exact_abs
            && j.mag_rel <= prev.mag_rel
            && j.mag_abs <= prev.mag_abs
            && j.max_abs_err <= prev.max_abs_err
            && j.ideal_lo >= prev.ideal_lo
            && j.ideal_hi <= prev.ideal_hi
            && j.mag_lo >= prev.mag_lo
            && j.mag_hi <= prev.mag_hi
        {
            Some(j)
        } else {
            None
        }
    }

    /// Returns `true` iff every bound in `inner` is subsumed by `outer`.
    pub(super) fn subsumed(inner: Self, outer: Self) -> bool {
        inner.ideal_lo >= outer.ideal_lo
            && inner.ideal_hi <= outer.ideal_hi
            && inner.mag_lo >= outer.mag_lo
            && inner.mag_hi <= outer.mag_hi
            && inner.exact_rel <= outer.exact_rel
            && inner.exact_abs <= outer.exact_abs
            && inner.mag_rel <= outer.mag_rel
            && inner.mag_abs <= outer.mag_abs
            && inner.max_abs_err <= outer.max_abs_err
    }

    /// Returns `true` iff `ideal` does not straddle zero and the `exact` error envelope is
    /// cancellation-free (`M*(w) == |x*(w)|`, with `exact <= mag`).
    pub(super) fn is_cancellation_free_sign_definite(&self) -> bool {
        (self.ideal_lo >= Dy::ZERO || self.ideal_hi <= Dy::ZERO)
            && self.mag_hi <= range_abs_max(self.ideal_lo, self.ideal_hi)
            && self.exact_rel <= self.mag_rel
            && self.exact_abs <= self.mag_abs
    }

    /// Re-centers an error envelope measured against exact real `s*` onto the rounded spec
    /// reference `y_spec = RN_cast(s*)` satisfying `|y_spec - s*| <= u_cast * |s*| + eta_cast`.
    pub(super) fn against_rounded_spec(self, u_cast: Dy, eta_cast: Dy) -> Option<Self> {
        if u_cast >= Dy::ONE {
            return None;
        }
        let one_minus_u = Dy::ONE.sub_down(u_cast);
        let i_max = range_abs_max(self.ideal_lo, self.ideal_hi);
        let s_lo = self.ideal_lo.abs().mul_up(u_cast).add_up(eta_cast);
        let new_ilo = if self.ideal_lo >= Dy::ZERO {
            self.ideal_lo.sub_down(s_lo).max(Dy::ZERO)
        } else {
            self.ideal_lo.sub_down(s_lo)
        };
        let s_hi = self.ideal_hi.abs().mul_up(u_cast).add_up(eta_cast);
        let new_ihi = if self.ideal_hi <= Dy::ZERO {
            self.ideal_hi.add_up(s_hi).min(Dy::ZERO)
        } else {
            self.ideal_hi.add_up(s_hi)
        };
        let new_mag_hi = self.mag_hi.mul_up(Dy::ONE.add_up(u_cast)).add_up(eta_cast);
        let r_ex = self.exact_rel.add_up(u_cast).div_up(one_minus_u)?;
        let a_ex = self.exact_abs.add_up(Dy::ONE.add_up(r_ex).mul_up(eta_cast));
        let r_mag = self.mag_rel.add_up(u_cast);
        let a_mag = self.mag_abs.add_up(eta_cast);
        let max_e = self
            .max_abs_err
            .add_up(u_cast.mul_up(i_max))
            .add_up(eta_cast);
        Some(
            ErrorEnvelope {
                ideal_lo: new_ilo,
                ideal_hi: new_ihi,
                mag_lo: self.mag_lo,
                mag_hi: new_mag_hi,
                exact_rel: r_ex,
                exact_abs: a_ex,
                mag_rel: r_mag,
                mag_abs: a_mag,
                max_abs_err: max_e,
            }
            .tighten(),
        )
    }
}

/// Negation preserves all error and magnitude coefficients exactly.
pub(super) fn err_neg(a: ErrorEnvelope) -> ErrorEnvelope {
    ErrorEnvelope {
        ideal_lo: a.ideal_hi.neg(),
        ideal_hi: a.ideal_lo.neg(),
        ..a
    }
}

/// Absolute value is 1-Lipschitz and preserves pointwise relative/magnitude envelopes.
pub(super) fn err_abs(a: ErrorEnvelope) -> ErrorEnvelope {
    ErrorEnvelope {
        ideal_lo: range_abs_min(a.ideal_lo, a.ideal_hi),
        ideal_hi: range_abs_max(a.ideal_lo, a.ideal_hi),
        ..a
    }
    .tighten()
}

/// Unrounded addition `a + b` using the exact bounded-cancellation theorem on `exact` and
/// cancellation-free magnitude accumulation `M(a + b) = M(a) + M(b)`.
pub(super) fn err_add_unrounded(a: ErrorEnvelope, b: ErrorEnvelope) -> ErrorEnvelope {
    let a_pos = a.ideal_hi.max(Dy::ZERO);
    let a_neg = a.ideal_lo.neg().max(Dy::ZERO);
    let b_pos = b.ideal_hi.max(Dy::ZERO);
    let b_neg = b.ideal_lo.neg().max(Dy::ZERO);
    let c_cancel = a_pos.min(b_neg).max(a_neg.min(b_pos));

    let exact_rel = a.exact_rel.max(b.exact_rel);
    let exact_abs = a
        .exact_abs
        .add_up(b.exact_abs)
        .add_up(a.exact_rel.add_up(b.exact_rel).mul_up(c_cancel));
    let mag_rel = a.mag_rel.max(b.mag_rel);
    let mag_abs = a.mag_abs.add_up(b.mag_abs);
    let max_abs_err = a.max_abs_err.add_up(b.max_abs_err);

    ErrorEnvelope {
        ideal_lo: a.ideal_lo.add_down(b.ideal_lo),
        ideal_hi: a.ideal_hi.add_up(b.ideal_hi),
        mag_lo: a.mag_lo.add_down(b.mag_lo),
        mag_hi: a.mag_hi.add_up(b.mag_hi),
        exact_rel,
        exact_abs,
        mag_rel,
        mag_abs,
        max_abs_err,
    }
    .tighten()
}

/// Unrounded multiplication `a * b` retaining all quadratic error cross-terms.
pub(super) fn err_mul_unrounded(
    a: ErrorEnvelope,
    b: ErrorEnvelope,
    same_operand: bool,
) -> ErrorEnvelope {
    let (ideal_lo, ideal_hi) = if same_operand {
        let mn = range_abs_min(a.ideal_lo, a.ideal_hi);
        let mx = range_abs_max(a.ideal_lo, a.ideal_hi);
        (mn.mul_down(mn), mx.mul_up(mx))
    } else {
        let lo = [
            a.ideal_lo.mul_down(b.ideal_lo),
            a.ideal_lo.mul_down(b.ideal_hi),
            a.ideal_hi.mul_down(b.ideal_lo),
            a.ideal_hi.mul_down(b.ideal_hi),
        ]
        .into_iter()
        .min()
        .unwrap_or(Dy::ZERO);
        let hi = [
            a.ideal_lo.mul_up(b.ideal_lo),
            a.ideal_lo.mul_up(b.ideal_hi),
            a.ideal_hi.mul_up(b.ideal_lo),
            a.ideal_hi.mul_up(b.ideal_hi),
        ]
        .into_iter()
        .max()
        .unwrap_or(Dy::ZERO);
        (lo, hi)
    };
    let a_imax = range_abs_max(a.ideal_lo, a.ideal_hi);
    let b_imax = range_abs_max(b.ideal_lo, b.ideal_hi);

    let exact_rel = a
        .exact_rel
        .add_up(b.exact_rel)
        .add_up(a.exact_rel.mul_up(b.exact_rel));
    let exact_abs = a
        .exact_abs
        .mul_up(Dy::ONE.add_up(b.exact_rel))
        .mul_up(b_imax)
        .add_up(
            b.exact_abs
                .mul_up(Dy::ONE.add_up(a.exact_rel))
                .mul_up(a_imax),
        )
        .add_up(a.exact_abs.mul_up(b.exact_abs));

    let mag_rel = a
        .mag_rel
        .add_up(b.mag_rel)
        .add_up(a.mag_rel.mul_up(b.mag_rel));
    let mag_abs = a
        .mag_abs
        .mul_up(Dy::ONE.add_up(b.mag_rel))
        .mul_up(b.mag_hi)
        .add_up(b.mag_abs.mul_up(Dy::ONE.add_up(a.mag_rel)).mul_up(a.mag_hi))
        .add_up(a.mag_abs.mul_up(b.mag_abs));

    let max_abs_err = a
        .max_abs_err
        .mul_up(b_imax)
        .add_up(a_imax.mul_up(b.max_abs_err))
        .add_up(a.max_abs_err.mul_up(b.max_abs_err));

    ErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo: a.mag_lo.mul_down(b.mag_lo),
        mag_hi: a.mag_hi.mul_up(b.mag_hi),
        exact_rel,
        exact_abs,
        mag_rel,
        mag_abs,
        max_abs_err,
    }
    .tighten()
}

/// Idempotent `min`/`max` transfer using the pointwise relative nonexpansiveness theorem (`r <= 1`).
pub(super) fn err_minmax(a: ErrorEnvelope, b: ErrorEnvelope, is_max: bool) -> ErrorEnvelope {
    let (ideal_lo, ideal_hi) = if is_max {
        (a.ideal_lo.max(b.ideal_lo), a.ideal_hi.max(b.ideal_hi))
    } else {
        (a.ideal_lo.min(b.ideal_lo), a.ideal_hi.min(b.ideal_hi))
    };
    let max_r_ex = a.exact_rel.max(b.exact_rel);
    let max_a_ex = a.exact_abs.max(b.exact_abs);
    let (exact_rel, exact_abs) = if max_r_ex <= Dy::ONE {
        (max_r_ex, max_a_ex)
    } else {
        let m_in = range_abs_max(a.ideal_lo, a.ideal_hi).max(range_abs_max(b.ideal_lo, b.ideal_hi));
        (
            Dy::ONE,
            max_a_ex.add_up(max_r_ex.sub_up(Dy::ONE).mul_up(m_in)),
        )
    };
    let mag_rel = a.mag_rel.max(b.mag_rel);
    let mag_abs = a.mag_abs.max(b.mag_abs);
    let max_abs_err = a.max_abs_err.max(b.max_abs_err);
    ErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo: a.mag_lo.max(b.mag_lo),
        mag_hi: a.mag_hi.max(b.mag_hi),
        exact_rel,
        exact_abs,
        mag_rel,
        mag_abs,
        max_abs_err,
    }
    .tighten()
}

/// Unrounded reciprocal `1 / b` when both `b_hw` and `b*` have matching strict sign (`|b| > 0`).
pub(super) fn err_rcp_unrounded(
    b: ErrorEnvelope,
    b_hw_lo: Dy,
    b_hw_hi: Dy,
) -> Option<ErrorEnvelope> {
    let same_pos = b_hw_lo > Dy::ZERO && b.ideal_lo > Dy::ZERO;
    let same_neg = b_hw_hi < Dy::ZERO && b.ideal_hi < Dy::ZERO;
    if !same_pos && !same_neg {
        return None;
    }
    let b_imin = range_abs_min(b.ideal_lo, b.ideal_hi);
    let b_hmin = range_abs_min(b_hw_lo, b_hw_hi);
    if b_imin <= Dy::ZERO || b_hmin <= Dy::ZERO {
        return None;
    }
    let (ideal_lo, ideal_hi) = (Dy::ONE.div_down(b.ideal_hi)?, Dy::ONE.div_up(b.ideal_lo)?);
    let delta_b = b.exact_rel.add_up(b.exact_abs.div_up(b_imin)?);
    let (exact_rel, exact_abs) = if delta_b < Dy::ONE {
        let one_minus = Dy::ONE.sub_down(delta_b);
        let r = delta_b.div_up(one_minus)?;
        (r, Dy::ZERO)
    } else {
        let b_imax = range_abs_max(b.ideal_lo, b.ideal_hi);
        let kappa = b_imax.div_up(b_hmin)?;
        let denom_prod = b_hmin.mul_down(b_imin);
        (kappa.mul_up(b.exact_rel), b.exact_abs.div_up(denom_prod)?)
    };
    let denom_prod = b_hmin.mul_down(b_imin);
    let max_abs_err = b.max_abs_err.div_up(denom_prod)?;
    let y_min = range_abs_min(ideal_lo, ideal_hi);
    let y_max = range_abs_max(ideal_lo, ideal_hi);
    Some(
        ErrorEnvelope {
            ideal_lo,
            ideal_hi,
            mag_lo: y_min,
            mag_hi: y_max,
            exact_rel,
            exact_abs,
            mag_rel: exact_rel,
            mag_abs: exact_abs,
            max_abs_err,
        }
        .tighten(),
    )
}

/// Unrounded division `a / b` using the exact pointwise relative-perturbation theorem (`delta_b < 1`).
pub(super) fn err_div_unrounded(
    a: ErrorEnvelope,
    b: ErrorEnvelope,
    b_hw_lo: Dy,
    b_hw_hi: Dy,
) -> Option<ErrorEnvelope> {
    let same_pos = b_hw_lo > Dy::ZERO && b.ideal_lo > Dy::ZERO;
    let same_neg = b_hw_hi < Dy::ZERO && b.ideal_hi < Dy::ZERO;
    if !same_pos && !same_neg {
        return None;
    }
    let b_imin = range_abs_min(b.ideal_lo, b.ideal_hi);
    let b_imax = range_abs_max(b.ideal_lo, b.ideal_hi);
    let b_hmin = range_abs_min(b_hw_lo, b_hw_hi);
    if b_imin <= Dy::ZERO || b_hmin <= Dy::ZERO {
        return None;
    }

    let (ideal_lo, ideal_hi) = if same_pos {
        let q0 = a.ideal_lo.div_down(b.ideal_lo)?;
        let q1 = a.ideal_lo.div_down(b.ideal_hi)?;
        let q2 = a.ideal_hi.div_up(b.ideal_lo)?;
        let q3 = a.ideal_hi.div_up(b.ideal_hi)?;
        (q0.min(q1), q2.max(q3))
    } else {
        let q0 = a.ideal_hi.div_down(b.ideal_hi)?;
        let q1 = a.ideal_hi.div_down(b.ideal_lo)?;
        let q2 = a.ideal_lo.div_up(b.ideal_hi)?;
        let q3 = a.ideal_lo.div_up(b.ideal_lo)?;
        (q0.min(q1), q2.max(q3))
    };
    let mag_lo = a.mag_lo.div_down(b_imax)?;
    let mag_hi = a.mag_hi.div_up(b_imin)?;

    let delta_b = b.exact_rel.add_up(b.exact_abs.div_up(b_imin)?);
    if delta_b < Dy::ONE {
        let one_minus = Dy::ONE.sub_down(delta_b);
        let denom_scale = one_minus.mul_down(b_imin);
        let exact_rel = a.exact_rel.add_up(delta_b).div_up(one_minus)?;
        let exact_abs = a.exact_abs.div_up(denom_scale)?;
        let mag_rel = a.mag_rel.add_up(delta_b).div_up(one_minus)?;
        let mag_abs = a.mag_abs.div_up(denom_scale)?;
        let y_max = range_abs_max(ideal_lo, ideal_hi);
        let max_abs_err = a
            .max_abs_err
            .add_up(y_max.mul_up(b.max_abs_err))
            .div_up(b_hmin)?;
        Some(
            ErrorEnvelope {
                ideal_lo,
                ideal_hi,
                mag_lo,
                mag_hi,
                exact_rel,
                exact_abs,
                mag_rel,
                mag_abs,
                max_abs_err,
            }
            .tighten(),
        )
    } else {
        let inv_b = err_rcp_unrounded(b, b_hw_lo, b_hw_hi)?;
        Some(err_mul_unrounded(a, inv_b, false))
    }
}

/// Unrounded square root `sqrt(a)` covering both strictly positive (`1 - sqrt(1 - delta_a)`) and
/// zero-touching (`r_a * sqrt(a*) + sqrt(alpha_a)`) inputs without singularity blowup.
pub(super) fn err_sqrt_unrounded(a: ErrorEnvelope, a_hw_lo: Dy) -> Option<ErrorEnvelope> {
    if a_hw_lo < Dy::ZERO || a.ideal_lo < Dy::ZERO {
        return None;
    }
    let ideal_lo = a.ideal_lo.sqrt_down()?;
    let ideal_hi = a.ideal_hi.sqrt_up()?;
    let mag_lo = a.mag_lo.sqrt_down()?;
    let mag_hi = a.mag_hi.sqrt_up()?;

    let (exact_rel, exact_abs, max_abs_err) = if a.ideal_lo > Dy::ZERO && a_hw_lo > Dy::ZERO {
        let delta_a = a.exact_rel.add_up(a.exact_abs.div_up(a.ideal_lo)?);
        let sum_sq = a_hw_lo.sqrt_down()?.add_down(ideal_lo);
        let e_rat = a.max_abs_err.div_up(sum_sq)?;
        let e_zero = a.max_abs_err.sqrt_up()?;
        let max_e = e_rat.min(e_zero);
        if delta_a < Dy::ONE {
            let sq_1m = Dy::ONE.sub_down(delta_a).sqrt_down()?;
            let r = Dy::ONE.sub_up(sq_1m);
            (r, Dy::ZERO, max_e)
        } else {
            let a_rat = a.exact_abs.div_up(sum_sq)?;
            let a_zero = a.exact_abs.sqrt_up()?;
            (a.exact_rel, a_rat.min(a_zero), max_e)
        }
    } else {
        let a_zero = a.exact_abs.sqrt_up()?;
        let e_zero = a.max_abs_err.sqrt_up()?;
        (a.exact_rel, a_zero, e_zero)
    };

    Some(
        ErrorEnvelope {
            ideal_lo,
            ideal_hi,
            mag_lo,
            mag_hi,
            exact_rel,
            exact_abs,
            mag_rel: exact_rel,
            mag_abs: exact_abs,
            max_abs_err,
        }
        .tighten(),
    )
}

/// Unrounded reciprocal square root `1 / sqrt(a)` using the exact convex relative bound
/// `1 / sqrt(1 - delta_a) - 1`, avoiding `eps^(-3/2)` blowup on RMSNorm/LayerNorm.
pub(super) fn err_rsqrt_unrounded(a: ErrorEnvelope, a_hw_lo: Dy) -> Option<ErrorEnvelope> {
    if a_hw_lo <= Dy::ZERO || a.ideal_lo <= Dy::ZERO {
        return None;
    }
    let sq_lo = a.ideal_lo.sqrt_down()?;
    let sq_hi = a.ideal_hi.sqrt_up()?;
    let ideal_lo = Dy::ONE.div_down(sq_hi)?;
    let ideal_hi = Dy::ONE.div_up(sq_lo)?;

    let delta_a = a.exact_rel.add_up(a.exact_abs.div_up(a.ideal_lo)?);
    if delta_a < Dy::ONE {
        let sq_1m = Dy::ONE.sub_down(delta_a).sqrt_down()?;
        let rel = Dy::ONE.div_up(sq_1m)?.sub_up(Dy::ONE);
        Some(
            ErrorEnvelope {
                ideal_lo,
                ideal_hi,
                mag_lo: ideal_lo,
                mag_hi: ideal_hi,
                exact_rel: rel,
                exact_abs: Dy::ZERO,
                mag_rel: rel,
                mag_abs: Dy::ZERO,
                max_abs_err: rel.mul_up(ideal_hi),
            }
            .tighten(),
        )
    } else {
        let sq = err_sqrt_unrounded(a, a_hw_lo)?;
        let hw_sq_lo = a_hw_lo.sqrt_down()?;
        let hw_sq_hi = a.ideal_hi.add_up(a.max_abs_err).sqrt_up()?;
        err_rcp_unrounded(sq, hw_sq_lo, hw_sq_hi)
    }
}

/// Unrounded base-2 exponential `2^a`, using the Elementary Non-Positive Cutoff Lemma (`K = 48`)
/// when `a* <= 0 && a_hw <= 0` so negative sentinels (`-2^98`) and wide `SiLU` inputs stay tight.
pub(super) fn err_ex2_unrounded(
    a: ErrorEnvelope,
    a_hw_hi: Dy,
    clamp_unit: bool,
) -> Option<ErrorEnvelope> {
    let mut ideal_lo = dy_ex2_down(a.ideal_lo);
    let mut ideal_hi = if clamp_unit {
        dy_ex2_up(a.ideal_hi.min(Dy::ZERO))?.min(Dy::ONE)
    } else {
        dy_ex2_up(a.ideal_hi)?
    };
    if clamp_unit {
        ideal_lo = ideal_lo.clamp(Dy::ZERO, Dy::ONE);
        ideal_hi = ideal_hi.clamp(ideal_lo, Dy::ONE);
    }

    let direct_mu = dy_ex2_up(a.max_abs_err).map(|v| v.sub_up(Dy::ONE));
    let mut best_rel_abs: Option<(Dy, Dy)> = direct_mu.map(|mu| (mu, Dy::ZERO));

    // Elementary Non-Positive Cutoff Lemma (`K = 48`):
    // For `z* <= 0, z_hw <= 0` and `r_z <= 0.5`:
    //   - On `z* in [-48, 0]`: `|dz| <= 48 * r_z + a_z => |2^z_hw - 2^z*| <= (2^d48 - 1) * 2^z*`.
    //   - On `z* < -48`: `2^z* < 2^-48` and `2^z_hw <= 2^(-48*(1 - r_z) + a_z)`.
    let half = Dy::pow2(-1);
    if a.ideal_hi <= Dy::ZERO && a_hw_hi <= Dy::ZERO && a.exact_rel <= half {
        let k48 = Dy::from_int(48);
        let d48 = k48.mul_up(a.exact_rel).add_up(a.exact_abs);
        if let Some(rho_raw) = dy_ex2_up(d48) {
            let rho_cut = rho_raw.sub_up(Dy::ONE);
            let tail_exp = k48
                .mul_down(Dy::ONE.sub_down(a.exact_rel))
                .neg()
                .add_up(a.exact_abs);
            if let Some(hw_tail) = dy_ex2_up(tail_exp) {
                let alpha_cut = Dy::pow2(-48).max(hw_tail);
                let cut_worst = rho_cut.mul_up(ideal_hi).add_up(alpha_cut);
                let use_cut = match best_rel_abs {
                    None => true,
                    Some((dr, da)) => cut_worst < dr.mul_up(ideal_hi).add_up(da),
                };
                if use_cut {
                    best_rel_abs = Some((rho_cut, alpha_cut));
                }
            }
        }
    }

    let (exact_rel, exact_abs) = best_rel_abs?;
    let max_abs_err = exact_rel.mul_up(ideal_hi).add_up(exact_abs);
    Some(
        ErrorEnvelope {
            ideal_lo,
            ideal_hi,
            mag_lo: ideal_lo,
            mag_hi: ideal_hi,
            exact_rel,
            exact_abs,
            mag_rel: exact_rel,
            mag_abs: exact_abs,
            max_abs_err,
        }
        .tighten(),
    )
}

/// Unrounded base-2 logarithm `log2(a)` on strictly positive finite inputs.
pub(super) fn err_lg2_unrounded(a: ErrorEnvelope, a_hw_lo: Dy) -> Option<ErrorEnvelope> {
    if a_hw_lo <= Dy::ZERO || a.ideal_lo <= Dy::ZERO {
        return None;
    }
    let ideal_lo = dy_lg2_down(a.ideal_lo)?;
    let ideal_hi = dy_lg2_up(a.ideal_hi)?;
    let l2 = log2e_up();
    let min_pos = a_hw_lo.min(a.ideal_lo);
    let mvt_direct = l2.mul_up(a.max_abs_err.div_up(min_pos)?);

    let delta_a = a.exact_rel.add_up(a.exact_abs.div_up(a.ideal_lo)?);
    let alpha_unr = if delta_a < Dy::ONE {
        // `|log2(1 + xi)| <= log2(e) * (delta / (1 - delta))` for `|xi| <= delta < 1`.
        let one_minus = Dy::ONE.sub_down(delta_a);
        let rel_log = l2.mul_up(delta_a.div_up(one_minus)?);
        mvt_direct.min(rel_log)
    } else {
        mvt_direct
    };

    let y_min = range_abs_min(ideal_lo, ideal_hi);
    let y_max = range_abs_max(ideal_lo, ideal_hi);
    Some(
        ErrorEnvelope {
            ideal_lo,
            ideal_hi,
            mag_lo: y_min,
            mag_hi: y_max,
            exact_rel: Dy::ZERO,
            exact_abs: alpha_unr,
            mag_rel: Dy::ZERO,
            mag_abs: alpha_unr,
            max_abs_err: alpha_unr,
        }
        .tighten(),
    )
}

/// Unrounded `tanh(a)` combining odd concavity through `0` (`r_a <= 1`) with the global
/// bounded-derivative bound `sup_w (w * sech^2(w)) < 1/2` (preventing `x^3` blowup in GeLU).
pub(super) fn err_tanh_unrounded(a: ErrorEnvelope) -> ErrorEnvelope {
    let ideal_lo = dy_tanh_down(a.ideal_lo);
    let ideal_hi = dy_tanh_up(a.ideal_hi);
    let y_min = range_abs_min(ideal_lo, ideal_hi);
    let y_max = range_abs_max(ideal_lo, ideal_hi);
    let two = Dy::from_int(2);

    // Since `sup_{w >= 0} w * sech^2(w) ~ 0.453 < 1/2`, MVT over `[a*, a_hw]` gives
    // `|tanh(a_hw) - tanh(a*)| <= 0.5 * r_a + alpha_a` whenever `r_a <= 1/2` (and in general
    // `<= (1/2) * r_a / (1 - r_a) + alpha_a` when `r_a < 1`, plus the unconditional `min(E_a, 2)`).
    let deriv_abs = if a.exact_rel < Dy::ONE {
        let factor = Dy::pow2(-1)
            .div_up(Dy::ONE.sub_down(a.exact_rel))
            .unwrap_or(two);
        factor
            .mul_up(a.exact_rel)
            .add_up(a.exact_abs)
            .min(a.max_abs_err)
            .min(two)
    } else {
        a.max_abs_err.min(two)
    };

    let (exact_rel, exact_abs) = if a.exact_rel <= Dy::ONE {
        let conc_worst = a.exact_rel.mul_up(y_max).add_up(a.exact_abs);
        if a.exact_abs <= deriv_abs && conc_worst <= deriv_abs.mul_up(Dy::from_int(2)) {
            (a.exact_rel, a.exact_abs)
        } else {
            (Dy::ZERO, deriv_abs)
        }
    } else {
        (Dy::ZERO, deriv_abs)
    };
    let max_abs_err = deriv_abs.min(exact_rel.mul_up(y_max).add_up(exact_abs));
    ErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo: y_min,
        mag_hi: y_max,
        exact_rel,
        exact_abs,
        mag_rel: exact_rel,
        mag_abs: exact_abs,
        max_abs_err,
    }
    .tighten()
}

/// Unrounded `sin(a)` / `cos(a)` (`1`-Lipschitz, plus `sin` concavity through `0` on `[-pi/2, pi/2]`).
pub(super) fn err_trig_unrounded(a: ErrorEnvelope, is_sin: bool) -> ErrorEnvelope {
    let two = Dy::from_int(2);
    let e_in = a.max_abs_err.min(two);
    let a_max = range_abs_max(a.ideal_lo, a.ideal_hi);
    let (exact_rel, exact_abs) = if is_sin && a_max <= half_pi_lo() && a.exact_rel <= Dy::ONE {
        (a.exact_rel, a.exact_abs)
    } else {
        (Dy::ZERO, e_in)
    };
    ErrorEnvelope {
        ideal_lo: Dy::ONE.neg(),
        ideal_hi: Dy::ONE,
        mag_lo: Dy::ZERO,
        mag_hi: Dy::ONE,
        exact_rel,
        exact_abs,
        mag_rel: exact_rel,
        mag_abs: exact_abs,
        max_abs_err: e_in,
    }
    .tighten()
}

/// Scales a per-product `ErrorEnvelope` across `k_len` terms of an `mma.sync` dot product.
pub(super) fn err_mma_dot_scale(prod: ErrorEnvelope, k_len: i64) -> ErrorEnvelope {
    let k_dy = Dy::from_int(k_len);
    let same_sign = prod.ideal_lo >= Dy::ZERO || prod.ideal_hi <= Dy::ZERO;
    let p_pos = prod.ideal_hi.max(Dy::ZERO);
    let p_neg = prod.ideal_lo.neg().max(Dy::ZERO);
    let cancel = p_pos.min(p_neg);
    let exact_abs = if same_sign {
        k_dy.mul_up(prod.exact_abs)
    } else {
        k_dy.mul_up(
            prod.exact_abs
                .add_up(Dy::from_int(2).mul_up(prod.exact_rel).mul_up(cancel)),
        )
    };
    ErrorEnvelope {
        ideal_lo: k_dy.mul_down(prod.ideal_lo),
        ideal_hi: k_dy.mul_up(prod.ideal_hi),
        mag_lo: k_dy.mul_down(prod.mag_lo),
        mag_hi: k_dy.mul_up(prod.mag_hi),
        exact_rel: prod.exact_rel,
        exact_abs,
        mag_rel: prod.mag_rel,
        mag_abs: k_dy.mul_up(prod.mag_abs),
        max_abs_err: k_dy.mul_up(prod.max_abs_err),
    }
    .tighten()
}

/// Applies one `mma.sync` BFMA step's pre-cancellation truncation and output rounding error
/// `(step_rel, step_abs_eff)` to the unrounded sum `dot + c`.
pub(super) fn err_mma_step(
    sum: ErrorEnvelope,
    step_rel: Dy,
    step_abs_eff: Dy,
    same_sign_terms: bool,
) -> ErrorEnvelope {
    let q = Dy::ONE.add_up(step_rel);
    let mag_rel = step_rel.add_up(q.mul_up(sum.mag_rel));
    let mag_abs = q.mul_up(sum.mag_abs).add_up(step_abs_eff);
    let max_abs_err = step_rel
        .mul_up(sum.mag_hi)
        .add_up(q.mul_up(sum.max_abs_err))
        .add_up(step_abs_eff);
    let (exact_rel, exact_abs) = if same_sign_terms {
        (mag_rel, mag_abs)
    } else {
        (Dy::ZERO, max_abs_err)
    };
    ErrorEnvelope {
        ideal_lo: sum.ideal_lo,
        ideal_hi: sum.ideal_hi,
        mag_lo: sum.mag_lo,
        mag_hi: sum.mag_hi,
        exact_rel,
        exact_abs,
        mag_rel,
        mag_abs,
        max_abs_err,
    }
    .tighten()
}

/// Exact necessary-and-sufficient 3-point concave piecewise-linear check certifying:
/// `forall s in [s_min, s_max]: min(max_e, e_rel * s + e_abs) <= abs_tol + rel_tol * s`.
pub(super) fn certify_affine_bound(
    s_min: Dy,
    s_max: Dy,
    e_rel: Dy,
    e_abs: Dy,
    max_e: Dy,
    abs_tol: Dy,
    rel_tol: Dy,
) -> bool {
    let s_lo = s_min.max(Dy::ZERO);
    let s_hi = s_max.max(s_lo);

    // 1. Left endpoint `s_lo`.
    let lhs_lo = max_e.min(e_rel.mul_up(s_lo).add_up(e_abs));
    let rhs_lo = abs_tol.add_down(rel_tol.mul_down(s_lo));
    if lhs_lo > rhs_lo {
        return false;
    }

    // 2. Right endpoint `s_hi`.
    let lhs_hi = max_e.min(e_rel.mul_up(s_hi).add_up(e_abs));
    let rhs_hi = abs_tol.add_down(rel_tol.mul_down(s_hi));
    if lhs_hi > rhs_hi {
        return false;
    }

    // 3. Interior kink `s_kink = (max_e - e_abs) / e_rel`, checked division-free iff it lies in `(s_lo, s_hi)`.
    if e_rel > Dy::ZERO
        && max_e > e_abs
        && e_rel.mul_down(s_lo).add_down(e_abs) < max_e
        && max_e < e_rel.mul_up(s_hi).add_up(e_abs)
    {
        let kink_lhs = e_rel.mul_up(max_e);
        let kink_rhs = e_rel
            .mul_down(abs_tol)
            .add_down(rel_tol.mul_down(max_e.sub_down(e_abs)));
        if kink_lhs > kink_rhs {
            return false;
        }
    }

    true
}

/// Checks whether `env` certifies `tol` (testing the uninflated `Exact` envelope first, and
/// unlocking the `Magnitude` envelope iff `allow_magnitude` is true).
pub(super) fn certify_error_tolerance(
    env: ErrorEnvelope,
    tol: ErrorTolerance,
    allow_magnitude: bool,
) -> bool {
    let (Some(abs_tol), Some(rel_tol)) = (
        Dy::from_f64_exact(tol.abs_tol),
        Dy::from_f64_exact(tol.rel_tol),
    ) else {
        return false;
    };
    let i_min = range_abs_min(env.ideal_lo, env.ideal_hi);
    let i_max = range_abs_max(env.ideal_lo, env.ideal_hi);
    if certify_affine_bound(
        i_min,
        i_max,
        env.exact_rel,
        env.exact_abs,
        env.max_abs_err,
        abs_tol,
        rel_tol,
    ) {
        return true;
    }
    if allow_magnitude && tol.scale == ToleranceScale::Magnitude {
        return certify_affine_bound(
            env.mag_lo,
            env.mag_hi,
            env.mag_rel,
            env.mag_abs,
            env.max_abs_err,
            abs_tol,
            rel_tol,
        );
    }
    false
}
