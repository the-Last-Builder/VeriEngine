//! Verified index Euclidean algebra, exact rational expression semantics (`CoreMathExpr`),
//! certified magnitude-dual construction, and bitwise/algebraic canonicalization.
mod canon;
mod canon_add_reduce;
mod canon_mul_div;
pub(crate) mod canon_seq;
mod idx;
mod magnitude;
pub mod math;
pub(crate) mod poly;

pub use canon::canonicalize_algebraic_core as canonicalize;
pub use canon::{canonicalize_algebraic_core, canonicalize_bitwise_core};
pub use math::CoreMathExpr as TensorExpr;

pub use idx::{
    checked_div_rem_euclid_i64, idx_expr_in_mod_range, simplify_idx_floor_div,
    simplify_idx_floor_mod,
};
pub use magnitude::magnitude_dual_core;
pub use math::{
    core_rat_try_reduce, dup_expr, CoreBinOp, CoreMathExpr, CoreRat, CoreUnaryOp,
    CORE_LOG2E_ATOM_ID,
};

#[cfg(verus_only)]
pub use idx::idx_expr_bounded_in_mod_range;
#[cfg(verus_only)]
pub use magnitude::{lemma_magnitude_dual_sound, mag_dual_spec};
#[cfg(verus_only)]
pub use math::{
    core_rat_to_spec, core_rat_wf, env_bind, eval_bin_op, eval_math, eval_reduce_max,
    eval_reduce_min, eval_reduce_sum, eval_unary_op, expr_wf, math_env_wf, rat_div, MathEnv,
};
#[cfg(verus_only)]
pub use poly::{
    eval_mono_factors, eval_poly, eval_poly_terms, eval_pow, mono_factors_wf, poly_terms_wf,
    poly_wf,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn r_int(n: i128) -> CoreMathExpr {
        CoreMathExpr::Const(CoreRat { num: n, den: 1 })
    }

    fn r_frac(num: i128, den: u128) -> CoreMathExpr {
        CoreMathExpr::Const(core_rat_try_reduce(num, den).expect("positive den"))
    }

    fn atom(id: u32) -> CoreMathExpr {
        CoreMathExpr::Atom(id)
    }

    fn unary(op: CoreUnaryOp, x: CoreMathExpr) -> CoreMathExpr {
        CoreMathExpr::Unary(op, Box::new(x))
    }

    fn bin(op: CoreBinOp, a: CoreMathExpr, b: CoreMathExpr) -> CoreMathExpr {
        CoreMathExpr::Binary(op, Box::new(a), Box::new(b))
    }

    fn fma(a: CoreMathExpr, b: CoreMathExpr, c: CoreMathExpr) -> CoreMathExpr {
        CoreMathExpr::Fma(Box::new(a), Box::new(b), Box::new(c))
    }

    /// Concrete floating-point evaluator for sanity-checking certified `CoreMathExpr` rewrites.
    fn eval_f64(e: &CoreMathExpr, vars: &dyn Fn(u32) -> f64) -> f64 {
        match e {
            CoreMathExpr::Const(c) => (c.num as f64) / (c.den as f64),
            CoreMathExpr::Atom(id) => {
                if *id == CORE_LOG2E_ATOM_ID {
                    std::f64::consts::LOG2_E
                } else {
                    vars(*id)
                }
            }
            CoreMathExpr::Unary(op, b) => {
                let x = eval_f64(b, vars);
                match op {
                    CoreUnaryOp::Neg => -x,
                    CoreUnaryOp::Abs => x.abs(),
                    CoreUnaryOp::Sqrt => x.sqrt(),
                    CoreUnaryOp::Exp => x.exp(),
                    CoreUnaryOp::Exp2 => x.exp2(),
                    CoreUnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                    CoreUnaryOp::Sin => x.sin(),
                    CoreUnaryOp::Cos => x.cos(),
                    CoreUnaryOp::Log => x.ln(),
                    CoreUnaryOp::Rsqrt => 1.0 / x.sqrt(),
                    CoreUnaryOp::Cast(_) => f64::from(x as f32),
                    CoreUnaryOp::Load(id) => vars(*id + x as u32),
                    CoreUnaryOp::Cmp(_) => f64::from(x > 0.0),
                    CoreUnaryOp::Silu => x / (1.0 + (-x).exp()),
                    CoreUnaryOp::OpaqueNonneg(k) => x.abs() + (*k as f64) + 0.5,
                    CoreUnaryOp::OpaqueAbsBounded(_) => x.tanh(),
                    CoreUnaryOp::OpaqueSigned(_) => x * 0.75 - 0.25,
                }
            }
            CoreMathExpr::Binary(op, l, r) => {
                let a = eval_f64(l, vars);
                let b = eval_f64(r, vars);
                match op {
                    CoreBinOp::Add => a + b,
                    CoreBinOp::Sub => a - b,
                    CoreBinOp::Mul => a * b,
                    CoreBinOp::Div => a / b,
                    CoreBinOp::Max => a.max(b),
                    CoreBinOp::Min => a.min(b),
                }
            }
            CoreMathExpr::Fma(a, b, c) => eval_f64(a, vars) * eval_f64(b, vars) + eval_f64(c, vars),
            CoreMathExpr::Ite(cid, t, f) => {
                if *cid % 2 == 0 {
                    eval_f64(t, vars)
                } else {
                    eval_f64(f, vars)
                }
            }
            CoreMathExpr::ReduceSum {
                var_id,
                lo,
                hi,
                body,
            } => {
                let mut acc = 0.0;
                for k in *lo..*hi {
                    acc += eval_f64(body, &|id| if id == *var_id { k as f64 } else { vars(id) });
                }
                acc
            }
            CoreMathExpr::ReduceMax {
                var_id,
                lo,
                hi,
                body,
            } => (*lo..*hi)
                .map(|k| eval_f64(body, &|id| if id == *var_id { k as f64 } else { vars(id) }))
                .fold(f64::NEG_INFINITY, f64::max),
            CoreMathExpr::ReduceMin {
                var_id,
                lo,
                hi,
                body,
            } => (*lo..*hi)
                .map(|k| eval_f64(body, &|id| if id == *var_id { k as f64 } else { vars(id) }))
                .fold(f64::INFINITY, f64::min),
        }
    }

    #[test]
    fn idx_euclidean_div_mod_splits_and_collapses_bounded_remainders() {
        use crate::ir_aux::{LinearExpr, LinearTerm, VarScope};
        use crate::linear::{expr_interval_bounds, VarIntervalBound};

        // 32 * row + lane + 64 divided by 32 with lane in [0, 31] -> q = row + 2, r = lane.
        let expr = LinearExpr {
            terms: vec![
                LinearTerm {
                    coeff: 32,
                    var_id: 0,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 1,
                    var_id: 1,
                    scope: VarScope::ThreadLocal,
                },
            ],
            constant: 64,
        };
        let bounds = vec![
            VarIntervalBound {
                var_id: 0,
                scope: VarScope::ThreadLocal,
                lo: 0,
                hi: 1024,
            },
            VarIntervalBound {
                var_id: 1,
                scope: VarScope::ThreadLocal,
                lo: 0,
                hi: 31,
            },
        ];
        let (q, r) = simplify_idx_floor_div(&expr, 32, &bounds).expect("floor_div split");
        assert!(idx_expr_in_mod_range(&r, 32, &bounds));
        assert_eq!(q.constant, 2);
        assert_eq!(
            q.terms,
            vec![LinearTerm {
                coeff: 1,
                var_id: 0,
                scope: VarScope::ThreadLocal,
            }]
        );
        assert_eq!(r.constant, 0);
        assert_eq!(
            r.terms,
            vec![LinearTerm {
                coeff: 1,
                var_id: 1,
                scope: VarScope::ThreadLocal,
            }]
        );

        let (r_only, exact_mod) =
            simplify_idx_floor_mod(&expr, 32, &bounds).expect("floor_mod split");
        assert!(exact_mod);
        assert_eq!(r_only, r);

        // Negative constant Euclidean normalization: (8 * x - 1) / 8 with x >= 0 -> q = x - 1, r = 7.
        let neg_expr = LinearExpr {
            terms: vec![LinearTerm {
                coeff: 8,
                var_id: 0,
                scope: VarScope::ThreadLocal,
            }],
            constant: -1,
        };
        let (q_neg, r_neg) = simplify_idx_floor_div(&neg_expr, 8, &bounds).expect("neg split");
        assert!(idx_expr_in_mod_range(&r_neg, 8, &bounds));
        assert_eq!(q_neg.constant, -1);
        assert_eq!(r_neg.constant, 7);
        assert!(r_neg.terms.is_empty());

        // Single-bucket shift: (16 * x + y + 5) / 8 where y in [3, 10] -> r_probe = y + 5 in [8, 15]
        // shifts bucket k = 1 into q (+1) and r (-8 -> y - 3 in [0, 7]).
        let bucket_expr = LinearExpr {
            terms: vec![
                LinearTerm {
                    coeff: 16,
                    var_id: 0,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 1,
                    var_id: 1,
                    scope: VarScope::ThreadLocal,
                },
            ],
            constant: 5,
        };
        let bucket_bounds = vec![VarIntervalBound {
            var_id: 1,
            scope: VarScope::ThreadLocal,
            lo: 3,
            hi: 10,
        }];
        let (qb, rb) =
            simplify_idx_floor_div(&bucket_expr, 8, &bucket_bounds).expect("bucket shift");
        assert!(idx_expr_in_mod_range(&rb, 8, &bucket_bounds));
        assert_eq!(qb.constant, 1);
        assert_eq!(rb.constant, -3);
        assert_eq!(expr_interval_bounds(&rb, &bucket_bounds), Some((0, 7)));

        // Non-positive divisor and zero denominator fail closed cleanly.
        assert!(simplify_idx_floor_div(&expr, 0, &bounds).is_none());
        assert!(simplify_idx_floor_div(&expr, -4, &bounds).is_none());
        assert!(core_rat_try_reduce(1, 0).is_none());
    }

    #[test]
    fn magnitude_dual_core_bounds_abs_across_all_operators() {
        let x = || atom(1);
        let y = || atom(2);
        let z = || atom(3);
        let pos_expr = bin(CoreBinOp::Add, unary(CoreUnaryOp::Exp, x()), r_int(1));

        let cases = vec![
            r_frac(-7, 4),
            x(),
            atom(CORE_LOG2E_ATOM_ID),
            unary(CoreUnaryOp::Neg, x()),
            unary(CoreUnaryOp::Abs, x()),
            unary(CoreUnaryOp::Sqrt, pos_expr),
            unary(CoreUnaryOp::Exp, x()),
            unary(CoreUnaryOp::Exp2, y()),
            unary(CoreUnaryOp::Sigmoid, x()),
            unary(CoreUnaryOp::Silu, x()),
            unary(CoreUnaryOp::OpaqueNonneg(0), x()),
            unary(CoreUnaryOp::OpaqueAbsBounded(1), x()),
            unary(CoreUnaryOp::OpaqueSigned(2), x()),
            bin(CoreBinOp::Sub, x(), y()),
            bin(CoreBinOp::Div, bin(CoreBinOp::Sub, x(), y()), z()),
            bin(CoreBinOp::Max, x(), y()),
            bin(CoreBinOp::Min, x(), y()),
            fma(x(), y(), z()),
            CoreMathExpr::Ite(0, Box::new(x()), Box::new(y())),
            CoreMathExpr::ReduceSum {
                var_id: 9,
                lo: -2,
                hi: 4,
                body: Box::new(bin(CoreBinOp::Mul, atom(9), x())),
            },
            CoreMathExpr::ReduceMax {
                var_id: 9,
                lo: -2,
                hi: 4,
                body: Box::new(bin(CoreBinOp::Sub, atom(9), y())),
            },
            CoreMathExpr::ReduceMin {
                var_id: 9,
                lo: -2,
                hi: 4,
                body: Box::new(bin(CoreBinOp::Sub, atom(9), y())),
            },
        ];

        // Concrete positive & negative assignments (nonzero z for Div).
        let envs: [[f64; 4]; 3] = [
            [0.0, -2.5, 1.75, -0.5],
            [0.0, 3.25, -4.0, 2.0],
            [0.0, -0.125, -0.25, -1.25],
        ];
        for expr in &cases {
            let dual = magnitude_dual_core(expr);
            for vals in &envs {
                let lookup = |id: u32| vals[(id as usize) % vals.len()];
                let v = eval_f64(expr, &lookup);
                let m = eval_f64(&dual, &lookup);
                assert!(m >= -1e-12, "M(e) must be non-negative: m={m}");
                assert!(
                    v.abs() <= m + 1e-12,
                    "|e| <= M(e) failed: |v|={}, m={m}",
                    v.abs()
                );
            }
        }
    }

    #[test]
    fn canonicalize_bitwise_core_sorts_commutatives_only_without_reassociation() {
        let a = || atom(1);
        let b = || atom(2);
        let c = || atom(3);

        // Commutative ops sort operands identically regardless of original order.
        for op in [
            CoreBinOp::Add,
            CoreBinOp::Mul,
            CoreBinOp::Max,
            CoreBinOp::Min,
        ] {
            let e1 = bin(op, b(), a());
            let e2 = bin(op, a(), b());
            assert_eq!(
                canonicalize_bitwise_core(&e1),
                canonicalize_bitwise_core(&e2)
            );
        }

        // Non-commutative Sub and Div preserve operand order.
        let sub_ba = bin(CoreBinOp::Sub, b(), a());
        let sub_ab = bin(CoreBinOp::Sub, a(), b());
        assert_ne!(
            canonicalize_bitwise_core(&sub_ba),
            canonicalize_bitwise_core(&sub_ab)
        );
        let div_ba = bin(CoreBinOp::Div, b(), a());
        let div_ab = bin(CoreBinOp::Div, a(), b());
        assert_ne!(
            canonicalize_bitwise_core(&div_ba),
            canonicalize_bitwise_core(&div_ab)
        );

        // Zero reassociation: (a + b) + c != a + (b + c) under bitwise canonicalization.
        let left_assoc = bin(CoreBinOp::Add, bin(CoreBinOp::Add, a(), b()), c());
        let right_assoc = bin(CoreBinOp::Add, a(), bin(CoreBinOp::Add, b(), c()));
        assert_ne!(
            canonicalize_bitwise_core(&left_assoc),
            canonicalize_bitwise_core(&right_assoc)
        );

        // Zero Fma desugaring, zero Neg desugaring, zero constant folding.
        let fma_e = fma(a(), b(), c());
        assert_eq!(canonicalize_bitwise_core(&fma_e), fma_e);
        let neg_e = unary(CoreUnaryOp::Neg, a());
        assert_eq!(canonicalize_bitwise_core(&neg_e), neg_e);
        let zero_add = bin(CoreBinOp::Add, a(), r_int(0));
        assert!(matches!(
            canonicalize_bitwise_core(&zero_add),
            CoreMathExpr::Binary(CoreBinOp::Add, _, _)
        ));
    }

    #[test]
    fn canonicalize_algebraic_core_normalizes_identities_fractions_activations_and_reductions() {
        let x = || atom(1);
        let y = || atom(2);
        let z = || atom(3);

        // 1. Polynomial expansion, desugaring (`Sub`/`Neg`/`Fma`), and like-monomial cancellation:
        //    fma(x, y, z) - (y * x + z) -> 0
        let cancel = bin(
            CoreBinOp::Sub,
            fma(x(), y(), z()),
            bin(CoreBinOp::Add, bin(CoreBinOp::Mul, y(), x()), z()),
        );
        assert_eq!(canonicalize_algebraic_core(&cancel), r_int(0));

        // 2. Abs cancellation: abs(abs(-x)) -> abs(x), abs(exp(x)) -> exp(x).
        assert_eq!(
            canonicalize_algebraic_core(&unary(
                CoreUnaryOp::Abs,
                unary(CoreUnaryOp::Abs, unary(CoreUnaryOp::Neg, x()))
            )),
            canonicalize_algebraic_core(&unary(CoreUnaryOp::Abs, x()))
        );
        assert_eq!(
            canonicalize_algebraic_core(&unary(CoreUnaryOp::Abs, unary(CoreUnaryOp::Exp, x()))),
            unary(CoreUnaryOp::Exp, x())
        );

        // 3. Fraction rules: a/c + b/c == (b + a)/c; (a/b)/c == a/(b*c); (a/b)*c == (a*c)/b.
        let sum_frac = bin(
            CoreBinOp::Add,
            bin(CoreBinOp::Div, x(), z()),
            bin(CoreBinOp::Div, y(), z()),
        );
        let combined_frac = bin(CoreBinOp::Div, bin(CoreBinOp::Add, y(), x()), z());
        assert_eq!(
            canonicalize_algebraic_core(&sum_frac),
            canonicalize_algebraic_core(&combined_frac)
        );
        let div_div = bin(CoreBinOp::Div, bin(CoreBinOp::Div, x(), y()), z());
        let flat_div = bin(CoreBinOp::Div, x(), bin(CoreBinOp::Mul, z(), y()));
        assert_eq!(
            canonicalize_algebraic_core(&div_div),
            canonicalize_algebraic_core(&flat_div)
        );
        let mul_frac = bin(CoreBinOp::Mul, bin(CoreBinOp::Div, x(), y()), z());
        let num_frac = bin(CoreBinOp::Div, bin(CoreBinOp::Mul, z(), x()), y());
        assert_eq!(
            canonicalize_algebraic_core(&mul_frac),
            canonicalize_algebraic_core(&num_frac)
        );

        // 4. Activation identities:
        //    exp2(x * LOG2E) -> exp(x)
        let exp2_scaled = unary(
            CoreUnaryOp::Exp2,
            bin(CoreBinOp::Mul, x(), atom(CORE_LOG2E_ATOM_ID)),
        );
        assert_eq!(
            canonicalize_algebraic_core(&exp2_scaled),
            unary(CoreUnaryOp::Exp, x())
        );
        //    1 / (1 + exp(-x)) -> sigmoid(x)
        let sig_raw = bin(
            CoreBinOp::Div,
            r_int(1),
            bin(
                CoreBinOp::Add,
                r_int(1),
                unary(CoreUnaryOp::Exp, unary(CoreUnaryOp::Neg, x())),
            ),
        );
        assert_eq!(
            canonicalize_algebraic_core(&sig_raw),
            unary(CoreUnaryOp::Sigmoid, x())
        );
        //    x * sigmoid(x) -> silu(x) and x / (1 + exp(-x)) -> silu(x)
        let x_sig = bin(CoreBinOp::Mul, x(), unary(CoreUnaryOp::Sigmoid, x()));
        let x_div_exp = bin(
            CoreBinOp::Div,
            x(),
            bin(
                CoreBinOp::Add,
                r_int(1),
                unary(CoreUnaryOp::Exp, unary(CoreUnaryOp::Neg, x())),
            ),
        );
        assert_eq!(
            canonicalize_algebraic_core(&x_sig),
            unary(CoreUnaryOp::Silu, x())
        );
        assert_eq!(
            canonicalize_algebraic_core(&x_div_exp),
            unary(CoreUnaryOp::Silu, x())
        );

        // 5. ReduceSum hoisting, linearity, invariant divisor hoisting, and adjacent-range fusion:
        //    sum(k in 0..4, x * k + y * k) == (x + y) * sum(k in 0..4, k)
        let r_lin = CoreMathExpr::ReduceSum {
            var_id: 9,
            lo: 0,
            hi: 4,
            body: Box::new(bin(
                CoreBinOp::Add,
                bin(CoreBinOp::Mul, x(), atom(9)),
                bin(CoreBinOp::Mul, y(), atom(9)),
            )),
        };
        let r_hoisted = bin(
            CoreBinOp::Mul,
            bin(CoreBinOp::Add, x(), y()),
            CoreMathExpr::ReduceSum {
                var_id: 9,
                lo: 0,
                hi: 4,
                body: Box::new(atom(9)),
            },
        );
        assert_eq!(
            canonicalize_algebraic_core(&r_lin),
            canonicalize_algebraic_core(&r_hoisted)
        );
        //    sum(k in 0..4, k) + sum(k in 4..8, k) == sum(k in 0..8, k) (both orders)
        let r_a = CoreMathExpr::ReduceSum {
            var_id: 9,
            lo: 0,
            hi: 4,
            body: Box::new(atom(9)),
        };
        let r_b = CoreMathExpr::ReduceSum {
            var_id: 9,
            lo: 4,
            hi: 8,
            body: Box::new(atom(9)),
        };
        let r_merged = CoreMathExpr::ReduceSum {
            var_id: 9,
            lo: 0,
            hi: 8,
            body: Box::new(atom(9)),
        };
        assert_eq!(
            canonicalize_algebraic_core(&bin(CoreBinOp::Add, dup_expr(&r_a), dup_expr(&r_b))),
            r_merged
        );
        assert_eq!(
            canonicalize_algebraic_core(&bin(CoreBinOp::Add, r_b, r_a)),
            r_merged
        );
        //    sum(k in 0..4, k / z) == sum(k in 0..4, k) / z
        let r_div = CoreMathExpr::ReduceSum {
            var_id: 9,
            lo: 0,
            hi: 4,
            body: Box::new(bin(CoreBinOp::Div, atom(9), z())),
        };
        let r_div_hoisted = bin(
            CoreBinOp::Div,
            CoreMathExpr::ReduceSum {
                var_id: 9,
                lo: 0,
                hi: 4,
                body: Box::new(atom(9)),
            },
            z(),
        );
        assert_eq!(
            canonicalize_algebraic_core(&r_div),
            canonicalize_algebraic_core(&r_div_hoisted)
        );

        // 6. Checked i128 overflow falls back cleanly without panicking.
        let huge = CoreMathExpr::Const(CoreRat {
            num: i128::MAX,
            den: 1,
        });
        let huge_sum = bin(CoreBinOp::Add, dup_expr(&huge), huge);
        let canon_huge = canonicalize_algebraic_core(&huge_sum);
        assert!(matches!(
            canon_huge,
            CoreMathExpr::Binary(CoreBinOp::Add, _, _)
        ));
    }
}
