//! Bounded exact rational polynomial (`RatPoly`) canonicalizer and `ExactRat` arithmetic.
//!
//! Covers residual post-`rewrite_transcendentals_and_divs` rational normalization (specifically
//! `InvSqrt(n)^2 -> 1/n` and bounded polynomial cancellation) after `verikernel_core::algebra::canonicalize_algebraic_core`.

use super::canon::{build_add_chain, build_mul_chain};
use super::expr::{BinaryMathOp, ExactAlg, ScalarConst, TensorExpr, UnaryMathOp, gcd_u128};
use std::collections::BTreeMap;

/// Maximum monomial count for bounded exact rational polynomial expansion.
const MAX_POLY_TERMS: usize = 64;

// ============================================================================
// Bounded Exact Rational Polynomial (`RatPoly`) Normalizer
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ExactRat {
    pub(super) num: i128,
    pub(super) den: i128,
}

impl ExactRat {
    fn zero() -> Self {
        Self { num: 0, den: 1 }
    }

    fn one() -> Self {
        Self { num: 1, den: 1 }
    }

    fn new(mut num: i128, mut den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if num == 0 {
            return Some(Self::zero());
        }
        if den < 0 {
            num = num.checked_neg()?;
            den = den.checked_neg()?;
        }
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs());
        let g_i = i128::try_from(g).ok()?;
        Some(Self {
            num: num / g_i,
            den: den / g_i,
        })
    }

    pub(super) fn from_exact_alg(alg: &ExactAlg) -> Option<Self> {
        match alg {
            ExactAlg::Dyadic { num, shift } => {
                if *num == 0 {
                    return Some(Self::zero());
                }
                if *shift >= 0 && *shift <= 60 {
                    let mult = 1i128.checked_shl(*shift as u32)?;
                    Self::new(num.checked_mul(mult)?, 1)
                } else if *shift < 0 && -*shift <= 60 {
                    let den = 1i128.checked_shl((-*shift) as u32)?;
                    Self::new(*num, den)
                } else {
                    None
                }
            }
            ExactAlg::Rational { num, den } => Self::new(*num, *den),
            ExactAlg::InvSqrt(_) | ExactAlg::Log2E | ExactAlg::Ln2 => None,
        }
    }

    pub(super) fn to_scalar_const(self) -> ScalarConst {
        ScalarConst::from_rational(self.num, self.den)
    }

    pub(super) fn is_zero(self) -> bool {
        self.num == 0
    }

    fn is_one(self) -> bool {
        self.num == 1 && self.den == 1
    }

    pub(super) fn neg(self) -> Self {
        Self {
            num: self.num.saturating_neg(),
            den: self.den,
        }
    }

    pub(super) fn recip(self) -> Option<Self> {
        if self.num == 0 {
            None
        } else {
            Self::new(self.den, self.num)
        }
    }

    fn checked_add(self, rhs: Self) -> Option<Self> {
        let g = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs());
        let g_i = i128::try_from(g).ok()?;
        let a_den = self.den / g_i;
        let b_den = rhs.den / g_i;
        let den = a_den.checked_mul(rhs.den)?;
        let num = self
            .num
            .checked_mul(b_den)?
            .checked_add(rhs.num.checked_mul(a_den)?)?;
        Self::new(num, den)
    }

    fn checked_mul(self, rhs: Self) -> Option<Self> {
        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs());
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs());
        let g1_i = i128::try_from(g1).ok()?;
        let g2_i = i128::try_from(g2).ok()?;
        let num = (self.num / g1_i).checked_mul(rhs.num / g2_i)?;
        let den = (self.den / g2_i).checked_mul(rhs.den / g1_i)?;
        Self::new(num, den)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Monomial {
    factors: BTreeMap<TensorExpr, u32>,
}

impl Monomial {
    fn one() -> Self {
        Self {
            factors: BTreeMap::new(),
        }
    }

    fn atom(e: TensorExpr) -> Self {
        let mut factors = BTreeMap::new();
        factors.insert(e, 1);
        Self { factors }
    }

    /// Multiplies two monomials, reducing `InvSqrt(n)^2 -> 1/n` into the scalar multiplier.
    fn mul_with_scale(&self, other: &Self) -> Option<(Self, ExactRat)> {
        let mut factors = self.factors.clone();
        let mut extra_scale = ExactRat::one();
        for (atom, &exp) in &other.factors {
            let entry = factors.entry(atom.clone()).or_insert(0);
            *entry = entry.checked_add(exp)?;
        }
        let mut to_remove = Vec::new();
        for (atom, exp) in &mut factors {
            if let TensorExpr::Const(c) = atom
                && let ExactAlg::InvSqrt(n) = c.exact
                && *exp >= 2
                && n > 0
            {
                let pairs = *exp / 2;
                *exp %= 2;
                let inv_n = ExactRat::new(1, i128::from(n))?;
                for _ in 0..pairs {
                    extra_scale = extra_scale.checked_mul(inv_n)?;
                }
                if *exp == 0 {
                    to_remove.push(atom.clone());
                }
            }
        }
        for k in to_remove {
            factors.remove(&k);
        }
        Some((Self { factors }, extra_scale))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RatPoly {
    terms: BTreeMap<Monomial, ExactRat>,
}

impl RatPoly {
    fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    fn constant(c: ExactRat) -> Self {
        let mut terms = BTreeMap::new();
        if !c.is_zero() {
            terms.insert(Monomial::one(), c);
        }
        Self { terms }
    }

    pub(crate) fn atom(e: TensorExpr) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(Monomial::atom(e), ExactRat::one());
        Self { terms }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub(super) fn all_coeffs_negative(&self) -> bool {
        self.terms.values().all(|r| r.num < 0)
    }

    pub(super) fn negate(&self) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|(m, &c)| (m.clone(), c.neg()))
            .collect();
        Self { terms }
    }

    pub(crate) fn add(&self, other: &Self) -> Option<Self> {
        let mut terms = self.terms.clone();
        for (m, &c) in &other.terms {
            if let Some(&prev) = terms.get(m) {
                let sum = prev.checked_add(c)?;
                if sum.is_zero() {
                    terms.remove(m);
                } else {
                    terms.insert(m.clone(), sum);
                }
            } else {
                terms.insert(m.clone(), c);
            }
            if terms.len() > MAX_POLY_TERMS {
                return None;
            }
        }
        Some(Self { terms })
    }

    pub(crate) fn mul(&self, other: &Self) -> Option<Self> {
        if self.terms.is_empty() || other.terms.is_empty() {
            return Some(Self::zero());
        }
        let mut acc = Self::zero();
        for (lhs_mono, &c1) in &self.terms {
            for (rhs_mono, &c2) in &other.terms {
                let (m_prod, extra) = lhs_mono.mul_with_scale(rhs_mono)?;
                let coeff = c1.checked_mul(c2)?.checked_mul(extra)?;
                if coeff.is_zero() {
                    continue;
                }
                if let Some(&prev) = acc.terms.get(&m_prod) {
                    let sum = prev.checked_add(coeff)?;
                    if sum.is_zero() {
                        acc.terms.remove(&m_prod);
                    } else {
                        acc.terms.insert(m_prod, sum);
                    }
                } else {
                    acc.terms.insert(m_prod, coeff);
                }
                if acc.terms.len() > MAX_POLY_TERMS {
                    return None;
                }
            }
        }
        Some(acc)
    }
}

pub(super) fn expr_to_poly(expr: &TensorExpr) -> Option<RatPoly> {
    match expr {
        TensorExpr::Const(c) => {
            if !c.is_finite_f32() {
                return None;
            }
            if let Some(r) = ExactRat::from_exact_alg(&c.exact) {
                Some(RatPoly::constant(r))
            } else {
                Some(RatPoly::atom(expr.clone()))
            }
        }
        TensorExpr::Unary {
            op: UnaryMathOp::Neg,
            arg,
        } => Some(expr_to_poly(arg)?.negate()),
        TensorExpr::Binary {
            op: BinaryMathOp::Add,
            lhs,
            rhs,
        } => expr_to_poly(lhs)?.add(&expr_to_poly(rhs)?),
        TensorExpr::Binary {
            op: BinaryMathOp::Sub,
            lhs,
            rhs,
        } => expr_to_poly(lhs)?.add(&expr_to_poly(rhs)?.negate()),
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => expr_to_poly(lhs)?.mul(&expr_to_poly(rhs)?),
        TensorExpr::Fma { a, b, c } => expr_to_poly(a)?
            .mul(&expr_to_poly(b)?)?
            .add(&expr_to_poly(c)?),
        other => Some(RatPoly::atom(other.clone())),
    }
}

pub(super) fn poly_to_expr(poly: &RatPoly) -> TensorExpr {
    if poly.terms.is_empty() {
        return TensorExpr::Const(ScalarConst::from_int(0));
    }
    let mut sum_terms = Vec::with_capacity(poly.terms.len());
    for (mono, &coeff) in &poly.terms {
        let mut prod_factors = Vec::new();
        if mono.factors.is_empty() {
            prod_factors.push(TensorExpr::Const(coeff.to_scalar_const()));
        } else {
            if !coeff.is_one() {
                prod_factors.push(TensorExpr::Const(coeff.to_scalar_const()));
            }
            for (atom, &exp) in &mono.factors {
                for _ in 0..exp {
                    prod_factors.push(atom.clone());
                }
            }
        }
        sum_terms.push(build_mul_chain(prod_factors));
    }
    build_add_chain(sum_terms)
}

/// Recursively normalizes subexpressions with bounded `RatPoly` expansion.
pub(super) fn normalize_ratpoly(expr: &TensorExpr) -> TensorExpr {
    let rec = match expr {
        TensorExpr::Const(_)
        | TensorExpr::ScalarParam(_)
        | TensorExpr::Load { .. }
        | TensorExpr::Opaque(_) => {
            return expr.clone();
        }
        TensorExpr::Unary { op, arg } => TensorExpr::Unary {
            op: *op,
            arg: Box::new(normalize_ratpoly(arg)),
        },
        TensorExpr::Binary { op, lhs, rhs } => TensorExpr::Binary {
            op: *op,
            lhs: Box::new(normalize_ratpoly(lhs)),
            rhs: Box::new(normalize_ratpoly(rhs)),
        },
        TensorExpr::Fma { a, b, c } => TensorExpr::Fma {
            a: Box::new(normalize_ratpoly(a)),
            b: Box::new(normalize_ratpoly(b)),
            c: Box::new(normalize_ratpoly(c)),
        },
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(normalize_ratpoly(then_val)),
            else_val: Box::new(normalize_ratpoly(else_val)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => TensorExpr::Reduce {
            kind: *kind,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            step: *step,
            body: Box::new(normalize_ratpoly(body)),
        },
        TensorExpr::TopK {
            output,
            largest,
            tie_break,
            bound_id,
            lo,
            hi,
            rank,
            body,
        } => TensorExpr::TopK {
            output: *output,
            largest: *largest,
            tie_break: *tie_break,
            bound_id: *bound_id,
            lo: lo.clone(),
            hi: hi.clone(),
            rank: rank.clone(),
            body: Box::new(normalize_ratpoly(body)),
        },
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => TensorExpr::DequantElem {
            format: *format,
            codes_buf: codes_buf.clone(),
            code_coords: code_coords.clone(),
            scales_buf: scales_buf.clone(),
            scale_coords: scale_coords.clone(),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(normalize_ratpoly(ts))),
        },
        TensorExpr::QuantizeCode {
            format,
            input,
            scale,
            tensor_scale,
        } => TensorExpr::QuantizeCode {
            format: *format,
            input: Box::new(normalize_ratpoly(input)),
            scale: Box::new(normalize_ratpoly(scale)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(normalize_ratpoly(ts))),
        },
        TensorExpr::QuantizeScale {
            format,
            amax,
            tensor_scale,
        } => TensorExpr::QuantizeScale {
            format: *format,
            amax: Box::new(normalize_ratpoly(amax)),
            tensor_scale: tensor_scale
                .as_ref()
                .map(|ts| Box::new(normalize_ratpoly(ts))),
        },
    };

    if matches!(
        rec,
        TensorExpr::Binary {
            op: BinaryMathOp::Add | BinaryMathOp::Sub | BinaryMathOp::Mul,
            ..
        } | TensorExpr::Unary {
            op: UnaryMathOp::Neg,
            ..
        } | TensorExpr::Fma { .. }
    ) && let Some(poly) = expr_to_poly(&rec)
    {
        return poly_to_expr(&poly);
    }
    rec
}
