//! `OpSpec`-derived algebraic constant basis (`SpecBasis`) for `<= 2` `f32`-ULP literal snapping
//! and certified 96-bit dyadic enclosures shared by `functional` and `numerics`.

use super::expr::{BinaryMathOp, ExactAlg, ScalarConst, TensorExpr, expr_mul};
use crate::hw_numerics::{Dy, MAX_MANTISSA_BITS, dy_ln_2_bounds, dy_log2_e_bounds};
use crate::spec::{OpSpec, ParamSpec, ShapeDimExpr, TensorNode};
use std::collections::BTreeSet;

// --- Spec-Basis Constant Snapping ---

fn dy_interval_mul(a: (Dy, Dy), b: (Dy, Dy)) -> (Dy, Dy) {
    let lo = [
        a.0.mul_down(b.0),
        a.0.mul_down(b.1),
        a.1.mul_down(b.0),
        a.1.mul_down(b.1),
    ]
    .into_iter()
    .min()
    .unwrap_or(Dy::ZERO)
    .cap_down(MAX_MANTISSA_BITS);
    let hi = [
        a.0.mul_up(b.0),
        a.0.mul_up(b.1),
        a.1.mul_up(b.0),
        a.1.mul_up(b.1),
    ]
    .into_iter()
    .max()
    .unwrap_or(Dy::ZERO)
    .cap_up(MAX_MANTISSA_BITS);
    (lo, hi)
}

fn exact_alg_dy_enclosure(alg: &ExactAlg) -> Option<(Dy, Dy)> {
    match alg {
        ExactAlg::Dyadic { num, shift } => {
            let d = Dy::normalize(*num, i64::from(*shift));
            Some((d.cap_down(MAX_MANTISSA_BITS), d.cap_up(MAX_MANTISSA_BITS)))
        }
        ExactAlg::Rational { num, den } => {
            if *den <= 0 {
                return None;
            }
            let n = Dy::normalize(*num, 0);
            let d = Dy::normalize(*den, 0);
            Some((
                n.div_down(d)?.cap_down(MAX_MANTISSA_BITS),
                n.div_up(d)?.cap_up(MAX_MANTISSA_BITS),
            ))
        }
        ExactAlg::InvSqrt(n) => {
            if *n == 0 {
                return None;
            }
            let nd = Dy::from_int(i64::from(*n));
            let sq_lo = nd.sqrt_down()?;
            let sq_hi = nd.sqrt_up()?;
            Some((
                Dy::ONE.div_down(sq_hi)?.cap_down(MAX_MANTISSA_BITS),
                Dy::ONE.div_up(sq_lo)?.cap_up(MAX_MANTISSA_BITS),
            ))
        }
        ExactAlg::Log2E => Some(dy_log2_e_bounds()),
        ExactAlg::Ln2 => Some(dy_ln_2_bounds()),
    }
}

fn expr_const_dy_enclosure(expr: &TensorExpr) -> Option<(Dy, Dy)> {
    match expr {
        TensorExpr::Const(sc) => exact_alg_dy_enclosure(&sc.exact),
        TensorExpr::Binary {
            op: BinaryMathOp::Mul,
            lhs,
            rhs,
        } => Some(dy_interval_mul(
            expr_const_dy_enclosure(lhs)?,
            expr_const_dy_enclosure(rhs)?,
        )),
        _ => None,
    }
}

struct BasisEntry {
    target_f32: f32,
    replacement: TensorExpr,
    priority: u8,
    ideal_range: (Dy, Dy),
}

pub(crate) struct SpecBasis {
    entries: Vec<BasisEntry>,
    pub(super) preserve_rounding: bool,
}

impl SpecBasis {
    fn push_entry(
        entries: &mut Vec<BasisEntry>,
        target_f32: f32,
        replacement: TensorExpr,
        priority: u8,
    ) {
        if !target_f32.is_finite() || target_f32 == 0.0 {
            return;
        }
        let ideal_range = expr_const_dy_enclosure(&replacement).unwrap_or_else(|| {
            let d = Dy::from_f32_bits(target_f32.to_bits()).unwrap_or(Dy::ZERO);
            (d, d)
        });
        entries.push(BasisEntry {
            target_f32,
            replacement,
            priority,
            ideal_range,
        });
    }

    fn push_const(entries: &mut Vec<BasisEntry>, sc: ScalarConst, priority: u8) {
        let f = sc.to_f64() as f32;
        if f.is_finite() && f != 0.0 {
            Self::push_entry(
                entries,
                f,
                TensorExpr::Const(sc.canonicalize_algebraic()),
                priority,
            );
        }
    }

    pub(crate) fn from_spec(spec: &OpSpec) -> Self {
        let mut entries = Vec::new();
        let mut spec_f64_consts: Vec<f64> = Vec::new();

        // Fundamental exact basis constants.
        Self::push_const(&mut entries, ScalarConst::from_int(1), 0);
        Self::push_const(&mut entries, ScalarConst::from_int(-1), 0);
        Self::push_const(&mut entries, ScalarConst::from_int(2), 0);
        Self::push_const(&mut entries, ScalarConst::from_int(-2), 0);
        Self::push_const(&mut entries, ScalarConst::from_rational(1, 2), 0);
        Self::push_const(&mut entries, ScalarConst::from_rational(-1, 2), 0);
        Self::push_const(&mut entries, ScalarConst::log2e(), 0);
        Self::push_const(&mut entries, ScalarConst::ln2(), 0);
        Self::push_entry(
            &mut entries,
            -(std::f64::consts::LOG2_E as f32),
            expr_mul(
                TensorExpr::Const(ScalarConst::from_int(-1)),
                TensorExpr::Const(ScalarConst::log2e()),
            ),
            0,
        );
        Self::push_entry(
            &mut entries,
            -(std::f64::consts::LN_2 as f32),
            expr_mul(
                TensorExpr::Const(ScalarConst::from_int(-1)),
                TensorExpr::Const(ScalarConst::ln2()),
            ),
            0,
        );

        // Collect constant dimensions from `spec.dims` and `spec.params` buffer shapes.
        let mut const_dims: BTreeSet<u64> = BTreeSet::new();
        for b in spec.dims.values() {
            if let Some(eq) = b.eq
                && eq > 0
            {
                const_dims.insert(eq);
            }
        }
        for p in &spec.params {
            if let ParamSpec::Buffer { shape, .. } = p {
                for tok in shape {
                    if let Ok(e) = ShapeDimExpr::parse(tok)
                        && let ShapeDimExpr::Const(v) = e.simplify(&spec.dims)
                        && v > 0
                    {
                        const_dims.insert(v);
                    }
                }
            }
        }

        let mut base_scalars: Vec<ScalarConst> = Vec::new();
        for d in const_dims {
            if let Ok(di) = i64::try_from(d) {
                Self::push_const(&mut entries, ScalarConst::from_int(di), 1);
                let inv_d = ScalarConst::from_rational(1, i128::from(d));
                Self::push_const(&mut entries, inv_d.clone(), 1);
                base_scalars.push(inv_d);
            }
            if let Ok(du) = u32::try_from(d) {
                let inv_sq = ScalarConst::inv_sqrt(du);
                Self::push_const(&mut entries, inv_sq.clone(), 1);
                base_scalars.push(inv_sq);
            }
        }

        // Collect all explicit floating-point constants from `spec.math`.
        for node in &spec.math {
            let mut node_vals = Vec::new();
            match node {
                TensorNode::Pointwise {
                    const_f64: Some(v), ..
                } => node_vals.push(*v),
                TensorNode::Reduce { eps: Some(v), .. } => node_vals.push(*v),
                TensorNode::Attention {
                    scale,
                    score_softcap,
                    ..
                } => {
                    node_vals.push(*scale);
                    if let Some(cap) = score_softcap {
                        node_vals.push(*cap);
                        if cap.is_finite() && *cap != 0.0 {
                            let scaled_cap = *scale / *cap;
                            if scaled_cap.is_finite() && scaled_cap != 0.0 {
                                node_vals.push(scaled_cap);
                            }
                        }
                    }
                }
                TensorNode::CausalConv1d { scale, .. } => node_vals.push(*scale),
                _ => {}
            }
            for v in node_vals {
                if !v.is_finite() || v == 0.0 {
                    continue;
                }
                spec_f64_consts.push(v);
                spec_f64_consts.push(-v);
                let v_l2e = v * std::f64::consts::LOG2_E;
                if v_l2e.is_finite() && v_l2e != 0.0 {
                    spec_f64_consts.push(v_l2e);
                    spec_f64_consts.push(-v_l2e);
                }
                let sc = ScalarConst::from_f64(v).canonicalize_algebraic();
                Self::push_const(&mut entries, sc.clone(), 2);
                base_scalars.push(sc.clone());
                let neg_sc = ScalarConst::from_f64(-v).canonicalize_algebraic();
                Self::push_const(&mut entries, neg_sc, 2);
                let inv_v = 1.0 / v;
                if inv_v.is_finite() && inv_v != 0.0 {
                    spec_f64_consts.push(inv_v);
                    let inv_sc = ScalarConst::from_f64(inv_v).canonicalize_algebraic();
                    Self::push_const(&mut entries, inv_sc, 3);
                }
            }
        }

        // Composite basis products with `Log2E` (e.g., `scale * log2(e)` and `-scale * log2(e)`).
        for sc in &base_scalars {
            let v = sc.to_f64();
            let prod = (v * std::f64::consts::LOG2_E) as f32;
            if prod.is_finite() && prod != 0.0 {
                Self::push_entry(
                    &mut entries,
                    prod,
                    expr_mul(
                        TensorExpr::Const(sc.canonicalize_algebraic()),
                        TensorExpr::Const(ScalarConst::log2e()),
                    ),
                    4,
                );
                Self::push_entry(
                    &mut entries,
                    -prod,
                    expr_mul(
                        TensorExpr::Const(ScalarConst::from_int(-1)),
                        expr_mul(
                            TensorExpr::Const(sc.canonicalize_algebraic()),
                            TensorExpr::Const(ScalarConst::log2e()),
                        ),
                    ),
                    4,
                );
            }
        }

        let mut basis = Self {
            entries,
            preserve_rounding: spec.has_explicit_rounding(),
        };
        // Widen each entry's ideal enclosure to also cover any explicit `spec.math` `f64` constant
        // that snaps to the same replacement, closing potential `f64`-vs-basis collision gaps.
        for v in spec_f64_consts {
            let Some(v_dy) = Dy::from_f64_exact(v) else {
                continue;
            };
            let sc = ScalarConst::from_f64(v);
            if matches!(
                sc.exact,
                ExactAlg::Log2E | ExactAlg::Ln2 | ExactAlg::InvSqrt(_) | ExactAlg::Rational { .. }
            ) {
                continue;
            }
            let val_f32 = sc.to_f64() as f32;
            if let Some(best_idx) = basis.best_entry_index(val_f32) {
                let repl = basis.entries[best_idx].replacement.clone();
                for entry in &mut basis.entries {
                    if entry.replacement == repl {
                        entry.ideal_range = (
                            entry.ideal_range.0.min(v_dy).cap_down(MAX_MANTISSA_BITS),
                            entry.ideal_range.1.max(v_dy).cap_up(MAX_MANTISSA_BITS),
                        );
                    }
                }
            }
        }

        basis
    }

    /// Returns `true` iff two finite `f32` values have the same sign and lie within `<= 2` ULPs.
    pub(crate) fn matches_f32_ulp2(a: f32, b: f32) -> bool {
        f32_ulp_distance(a, b).is_some_and(|u| u <= 2)
    }

    fn best_entry_index(&self, val_f32: f32) -> Option<usize> {
        let mut best: Option<(u32, u8, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if let Some(ulps) = f32_ulp_distance(val_f32, entry.target_f32)
                && ulps <= 2
            {
                let key = (ulps, entry.priority);
                if best.is_none_or(|(bu, bp, _)| key < (bu, bp)) {
                    best = Some((ulps, entry.priority, idx));
                }
            }
        }
        best.map(|(_, _, idx)| idx)
    }

    /// Returns the certified 96-bit dyadic enclosure of the `SpecBasis` target that `f32_bits`
    /// snaps to under `NumericsMode::ExactAlgebraic`, or `None` if `f32_bits` does not snap.
    pub(crate) fn snapped_f32_enclosure(&self, bits: u32) -> Option<(Dy, Dy)> {
        let val_f32 = f32::from_bits(bits);
        if !val_f32.is_finite() || val_f32 == 0.0 {
            return None;
        }
        let idx = self.best_entry_index(val_f32)?;
        Some(self.entries[idx].ideal_range)
    }

    pub(super) fn snap(&self, sc: &ScalarConst) -> TensorExpr {
        if !sc.is_finite_f32() {
            return TensorExpr::Const(sc.clone());
        }
        if sc.is_zero() {
            return TensorExpr::Const(ScalarConst::from_int(0));
        }
        // Preserve already-exact symbolic constants (`Log2E`, `Ln2`, `InvSqrt`, `Rational`).
        let val_f32 = sc.to_f64() as f32;
        let is_already_symbolic = matches!(
            sc.exact,
            ExactAlg::Log2E | ExactAlg::Ln2 | ExactAlg::InvSqrt(_) | ExactAlg::Rational { .. }
        );
        if is_already_symbolic {
            return TensorExpr::Const(sc.canonicalize_algebraic());
        }

        if let Some(idx) = self.best_entry_index(val_f32) {
            self.entries[idx].replacement.clone()
        } else {
            TensorExpr::Const(sc.canonicalize_algebraic())
        }
    }
}

fn f32_ulp_distance(a: f32, b: f32) -> Option<u32> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return (a == b).then_some(0);
    }
    if a.is_sign_negative() != b.is_sign_negative() {
        return None;
    }
    Some(a.to_bits().abs_diff(b.to_bits()))
}
