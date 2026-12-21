//! Verified Euclidean index simplifier (`simplify_idx_floor_div` and `simplify_idx_floor_mod`)
//! over canonical [`LinearExpr`] expressions with optional static [`VarIntervalBound`] intervals.
use crate::lifting::*;
use crate::linear::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Predicate asserting `0 <= eval_linear_expr(*e, env) < d` for every valuation satisfying `bounds`.
pub open spec fn idx_expr_bounded_in_mod_range(
    e: &LinearExpr,
    d: i64,
    bounds: Seq<VarIntervalBound>,
) -> bool {
    forall|env: spec_fn(u32) -> int|
        vars_within_bounds(env, bounds) ==> 0 <= #[trigger] eval_linear_expr(*e, env) < (d as int)
}

proof fn lemma_eval_linear_terms_push(
    terms: Seq<LinearTerm>,
    t: LinearTerm,
    env: spec_fn(u32) -> int,
)
    ensures
        eval_linear_terms(terms.push(t), env) == eval_linear_terms(terms, env) + (t.coeff as int)
            * env(t.var_id),
{
    let pushed = terms.push(t);
    assert(pushed.len() == terms.len() + 1);
    assert(pushed.subrange(0, terms.len() as int) =~= terms);
    assert(pushed[terms.len() as int] == t);
}

/// Checked Euclidean division and remainder `(q, r)` of `a` by `d > 0` satisfying
/// `a == q * d + r` and `0 <= r < d`.
pub fn checked_div_rem_euclid_i64(a: i64, d: i64) -> (res: Option<(i64, i64)>)
    ensures
        match res {
            Some((q, r)) => d > 0 && 0 <= (r as int) < (d as int) && (a as int) == (q as int) * (
            d as int) + (r as int) && (q as int) == (a as int) / (d as int) && (r as int) == (
            a as int) % (d as int),
            None => true,
        },
{
    if d <= 0 {
        return None;
    }
    if d == 1 {
        proof {
            lemma_mul_basics(a as int);
            lemma_fundamental_div_mod_converse(a as int, 1int, a as int, 0int);
        }
        return Some((a, 0));
    }
    if a >= 0 {
        let q = a / d;
        let r = a % d;
        proof {
            lemma_fundamental_div_mod(a as int, d as int);
            lemma_mul_is_commutative(d as int, q as int);
        }
        return Some((q, r));
    }
    // `a < 0` and `d >= 2`: Rust `/` and `%` truncate toward zero, so `-d < tr <= 0`
    // and `tq * d` lies in `[a, 0]`, never overflowing `i64`.

    let tq = a / d;
    let tr = a % d;
    let tprod = match tq.checked_mul(d) {
        Some(v) => v,
        None => return None,
    };
    let check_sum = match tprod.checked_add(tr) {
        Some(v) => v,
        None => return None,
    };
    if check_sum != a {
        return None;
    }
    if tr == 0 {
        proof {
            lemma_fundamental_div_mod_converse(a as int, d as int, tq as int, 0int);
        }
        Some((tq, 0))
    } else {
        let q = match tq.checked_sub(1) {
            Some(v) => v,
            None => return None,
        };
        let r = match tr.checked_add(d) {
            Some(v) => v,
            None => return None,
        };
        if r < 0 || r >= d {
            return None;
        }
        proof {
            lemma_mul_is_distributive_add_other_way(d as int, tq as int, -1int);
            assert((q as int) * (d as int) + (r as int) == (tq as int) * (d as int) + (tr as int));
            lemma_fundamental_div_mod_converse(a as int, d as int, q as int, r as int);
        }
        Some((q, r))
    }
}

/// Returns `true` only when `d > 0` and `0 <= eval_linear_expr(*e, env) < d` is proved for all
/// valuations satisfying `bounds`.
pub fn idx_expr_in_mod_range(e: &LinearExpr, d: i64, bounds: &Vec<VarIntervalBound>) -> (res: bool)
    ensures
        res ==> (d > 0 && idx_expr_bounded_in_mod_range(e, d, bounds@)),
{
    if d <= 0 {
        return false;
    }
    match expr_interval_bounds(e, bounds) {
        Some((lo, hi)) => lo >= 0 && hi < d,
        None => false,
    }
}

proof fn lemma_euclid_split_identities(x: int, q: int, r: int, d: int)
    requires
        d > 0,
        x == q * d + r,
    ensures
        x / d == q + r / d,
        x % d == r % d,
        (0 <= r < d) ==> (q == x / d && r == x % d),
{
    lemma_mul_is_commutative(q, d);
    lemma_div_multiples_vanish(q, d);
    lemma_mod_multiples_vanish(q, r, d);
    lemma_fundamental_div_mod(r, d);
    // `x = d * q + (d * (r / d) + r % d) = d * (q + r / d) + r % d` with `0 <= r % d < d`.
    lemma_mul_is_distributive_add(d, q, r / d);
    assert(x == d * (q + r / d) + r % d);
    lemma_fundamental_div_mod_converse(x, d, q + r / d, r % d);
    if 0 <= r < d {
        lemma_fundamental_div_mod_converse(x, d, q, r);
    }
}

/// Splits an affine index expression `x` modulo `d > 0` into `(q, r)` satisfying:
/// - Unconditionally: `eval(x) == eval(q) * d + eval(r)`, `eval(x) / d == eval(q) + eval(r) / d`,
///   and `eval(x) % d == eval(r) % d`.
/// - When static `bounds` place `eval(r)` inside a single bucket `[k * d, (k + 1) * d)`, folds
///   `k` into `q` and subtracts `k * d` from `r` so `0 <= eval(r) < d`, proving
///   `eval(q) == eval(x) / d` and `eval(r) == eval(x) % d` for all valuations in `bounds`.
pub fn simplify_idx_floor_div(x: &LinearExpr, d: i64, bounds: &Vec<VarIntervalBound>) -> (res:
    Option<(LinearExpr, LinearExpr)>)
    ensures
        match res {
            Some((q, r)) => d > 0 && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(*x, env) == eval_linear_expr(q, env) * (d as int)
                    + eval_linear_expr(r, env) && eval_linear_expr(*x, env) / (d as int)
                    == eval_linear_expr(q, env) + eval_linear_expr(r, env) / (d as int)
                    && eval_linear_expr(*x, env) % (d as int) == eval_linear_expr(r, env) % (
                d as int)) && (idx_expr_bounded_in_mod_range(&r, d, bounds@) ==> (forall|
                env: spec_fn(u32) -> int,
            |
                vars_within_bounds(env, bounds@) ==> #[trigger] eval_linear_expr(q, env)
                    == eval_linear_expr(*x, env) / (d as int) && eval_linear_expr(r, env)
                    == eval_linear_expr(*x, env) % (d as int))),
            None => true,
        },
{
    if d <= 0 {
        return None;
    }
    let (cq, cr) = match checked_div_rem_euclid_i64(x.constant, d) {
        Some(pair) => pair,
        None => return None,
    };
    let mut q_terms: Vec<LinearTerm> = Vec::new();
    let mut r_terms: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < x.terms.len()
        invariant
            d > 0,
            0 <= i <= x.terms@.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(x.terms@.subrange(0, i as int), env) == eval_linear_terms(
                    q_terms@,
                    env,
                ) * (d as int) + eval_linear_terms(r_terms@, env),
        decreases x.terms@.len() - i,
    {
        let t = x.terms[i];
        let (tq, tr) = match checked_div_rem_euclid_i64(t.coeff, d) {
            Some(pair) => pair,
            None => return None,
        };
        let ghost prev_sub = x.terms@.subrange(0, i as int);
        let ghost prev_q = q_terms@;
        let ghost prev_r = r_terms@;
        if tq != 0 {
            q_terms.push(LinearTerm { coeff: tq, var_id: t.var_id, scope: t.scope });
        }
        if tr != 0 {
            r_terms.push(LinearTerm { coeff: tr, var_id: t.var_id, scope: t.scope });
        }
        proof {
            assert(x.terms@.subrange(0, (i + 1) as int) =~= prev_sub.push(t));
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(x.terms@.subrange(0, (i + 1) as int), env) == eval_linear_terms(
                    q_terms@,
                    env,
                ) * (d as int) + eval_linear_terms(r_terms@, env) by {
                lemma_eval_linear_terms_push(prev_sub, t, env);
                let v = env(t.var_id);
                if tq != 0 {
                    lemma_eval_linear_terms_push(
                        prev_q,
                        LinearTerm { coeff: tq, var_id: t.var_id, scope: t.scope },
                        env,
                    );
                } else {
                    lemma_mul_basics(v);
                }
                if tr != 0 {
                    lemma_eval_linear_terms_push(
                        prev_r,
                        LinearTerm { coeff: tr, var_id: t.var_id, scope: t.scope },
                        env,
                    );
                } else {
                    lemma_mul_basics(v);
                }
                assert(eval_linear_terms(q_terms@, env) == eval_linear_terms(prev_q, env) + (
                tq as int) * v);
                assert(eval_linear_terms(r_terms@, env) == eval_linear_terms(prev_r, env) + (
                tr as int) * v);
                lemma_mul_is_distributive_add_other_way(
                    d as int,
                    eval_linear_terms(prev_q, env),
                    (tq as int) * v,
                );
                lemma_mul_is_distributive_add_other_way(v, (tq as int) * (d as int), tr as int);
                lemma_mul_is_associative(tq as int, d as int, v);
                lemma_mul_is_commutative(d as int, v);
                lemma_mul_is_associative(tq as int, v, d as int);
                assert(eval_linear_terms(prev_sub, env) == eval_linear_terms(prev_q, env) * (
                d as int) + eval_linear_terms(prev_r, env));
            }
        }
        i = i + 1;
    }

    let mut q_const = cq;
    let mut r_const = cr;
    let r_probe = LinearExpr { terms: r_terms, constant: r_const };
    // If static `bounds` confine `r_probe` to a single Euclidean bucket `[k * d, (k + 1) * d)`,
    // fold `k` into `q_const` and shift `r_const` by `-k * d` so `0 <= eval(r) < d`.
    let ghost mut shift_k: i64 = 0;
    if let Some((r_lo, r_hi)) = expr_interval_bounds(&r_probe, bounds) {
        if let (Some((k0, _)), Some((k1, _))) = (
            checked_div_rem_euclid_i64(r_lo, d),
            checked_div_rem_euclid_i64(r_hi, d),
        ) {
            if k0 == k1 && k0 != 0 {
                if let (Some(new_q_c), Some(kd)) = (q_const.checked_add(k0), k0.checked_mul(d)) {
                    if let Some(new_r_c) = r_const.checked_sub(kd) {
                        q_const = new_q_c;
                        r_const = new_r_c;
                        proof {
                            shift_k = k0;
                        }
                    }
                }
            }
        }
    }
    let q_out = LinearExpr { terms: q_terms, constant: q_const };
    let r_out = LinearExpr { terms: r_probe.terms, constant: r_const };
    proof {
        assert(x.terms@.subrange(0, x.terms@.len() as int) =~= x.terms@);
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(*x, env) == eval_linear_expr(q_out, env) * (d as int)
                + eval_linear_expr(r_out, env) && eval_linear_expr(*x, env) / (d as int)
                == eval_linear_expr(q_out, env) + eval_linear_expr(r_out, env) / (d as int)
                && eval_linear_expr(*x, env) % (d as int) == eval_linear_expr(r_out, env) % (
            d as int) by {
            assert(eval_linear_terms(x.terms@, env) == eval_linear_terms(q_out.terms@, env) * (
            d as int) + eval_linear_terms(r_out.terms@, env));
            lemma_mul_is_distributive_add_other_way(
                d as int,
                cq as int,
                eval_linear_terms(q_out.terms@, env),
            );
            lemma_mul_is_distributive_add_other_way(
                d as int,
                (cq as int) + (shift_k as int),
                eval_linear_terms(q_out.terms@, env),
            );
            lemma_mul_is_distributive_add_other_way(d as int, cq as int, shift_k as int);
            assert(eval_linear_expr(*x, env) == eval_linear_expr(q_out, env) * (d as int)
                + eval_linear_expr(r_out, env));
            lemma_euclid_split_identities(
                eval_linear_expr(*x, env),
                eval_linear_expr(q_out, env),
                eval_linear_expr(r_out, env),
                d as int,
            );
        }
        if idx_expr_bounded_in_mod_range(&r_out, d, bounds@) {
            assert forall|env: spec_fn(u32) -> int|
                vars_within_bounds(env, bounds@) implies #[trigger] eval_linear_expr(q_out, env)
                == eval_linear_expr(*x, env) / (d as int) && eval_linear_expr(r_out, env)
                == eval_linear_expr(*x, env) % (d as int) by {
                assert(0 <= eval_linear_expr(r_out, env) < (d as int));
                lemma_euclid_split_identities(
                    eval_linear_expr(*x, env),
                    eval_linear_expr(q_out, env),
                    eval_linear_expr(r_out, env),
                    d as int,
                );
            }
        }
    }
    Some((q_out, r_out))
}

/// Simplifies Euclidean remainder `x mod d` (`d > 0`), returning `(r, exact)` where:
/// - Unconditionally: `eval(x) % d == eval(r) % d`.
/// - When `exact == true`: `0 <= eval(r) < d` and `eval(r) == eval(x) % d` for every valuation
///   satisfying `bounds`.
pub fn simplify_idx_floor_mod(x: &LinearExpr, d: i64, bounds: &Vec<VarIntervalBound>) -> (res:
    Option<(LinearExpr, bool)>)
    ensures
        match res {
            Some((r, exact)) => d > 0 && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(*x, env) % (d as int) == eval_linear_expr(r, env) % (d as int))
                && (exact ==> (idx_expr_bounded_in_mod_range(&r, d, bounds@) && (forall|
                env: spec_fn(u32) -> int,
            |
                vars_within_bounds(env, bounds@) ==> #[trigger] eval_linear_expr(r, env)
                    == eval_linear_expr(*x, env) % (d as int)))),
            None => true,
        },
{
    let (_q, r) = match simplify_idx_floor_div(x, d, bounds) {
        Some(pair) => pair,
        None => return None,
    };
    let exact = idx_expr_in_mod_range(&r, d, bounds);
    proof {
        if exact {
            assert forall|env: spec_fn(u32) -> int|
                vars_within_bounds(env, bounds@) implies #[trigger] eval_linear_expr(r, env)
                == eval_linear_expr(*x, env) % (d as int) by {
                assert(eval_linear_expr(*x, env) == eval_linear_expr(_q, env) * (d as int)
                    + eval_linear_expr(r, env));
                assert(0 <= eval_linear_expr(r, env) < (d as int));
                lemma_euclid_split_identities(
                    eval_linear_expr(*x, env),
                    eval_linear_expr(_q, env),
                    eval_linear_expr(r, env),
                    d as int,
                );
            }
        }
    }
    Some((r, exact))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_check::algebra::core_rat_try_reduce;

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
}
