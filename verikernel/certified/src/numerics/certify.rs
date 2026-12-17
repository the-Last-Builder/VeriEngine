//! Concave 3-point piecewise-linear tolerance certifier (`certify_affine_bound`).
use super::dyadic::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};
// ============================================================================
// 3. Crown-Jewel Theorem 1: Concave 3-point `certify_affine_bound`
// ============================================================================

/// Helper: when `a1 <= a2` and `a1 * s_lo + b1 <= b2 + a2 * s_lo`, the inequality holds for all `s >= s_lo`.
proof fn lemma_affine_le_above_lo(
    s_lo: SpecRat,
    s: SpecRat,
    a1: SpecRat,
    b1: SpecRat,
    a2: SpecRat,
    b2: SpecRat,
)
    requires
        rat_wf(s_lo),
        rat_wf(s),
        rat_wf(a1),
        rat_wf(b1),
        rat_wf(a2),
        rat_wf(b2),
        rat_le(s_lo, s),
        rat_le(a1, a2),
        rat_le(rat_add(rat_mul(a1, s_lo), b1), rat_add(b2, rat_mul(a2, s_lo))),
    ensures
        rat_le(rat_add(rat_mul(a1, s), b1), rat_add(b2, rat_mul(a2, s))),
{
    let ds = rat_sub(s, s_lo);
    lemma_rat_wf_ops(s, s_lo);
    lemma_rat_wf_ops(a1, s_lo);
    lemma_rat_wf_ops(a1, s);
    lemma_rat_wf_ops(a1, ds);
    lemma_rat_wf_ops(a2, s_lo);
    lemma_rat_wf_ops(a2, s);
    lemma_rat_wf_ops(a2, ds);
    lemma_rat_wf_ops(rat_mul(a1, s_lo), b1);
    lemma_rat_wf_ops(b2, rat_mul(a2, s_lo));
    lemma_rat_wf_ops(rat_mul(a1, s), b1);
    lemma_rat_wf_ops(b2, rat_mul(a2, s));
    lemma_rat_wf_ops(rat_add(rat_mul(a1, s_lo), b1), rat_mul(a1, ds));
    lemma_rat_wf_ops(rat_add(b2, rat_mul(a2, s_lo)), rat_mul(a2, ds));
    lemma_rat_wf_ops(s_lo, ds);
    lemma_rat_wf_ops(ds, s_lo);
    lemma_rat_wf_ops(a1, rat_add(s_lo, ds));
    lemma_rat_wf_ops(a2, rat_add(s_lo, ds));
    lemma_rat_wf_ops(rat_mul(a1, s_lo), rat_mul(a1, ds));
    lemma_rat_wf_ops(rat_mul(a2, s_lo), rat_mul(a2, ds));
    lemma_rat_wf_ops(rat_add(rat_mul(a1, s_lo), rat_mul(a1, ds)), b1);
    lemma_rat_wf_ops(b2, rat_add(rat_mul(a2, s_lo), rat_mul(a2, ds)));
    lemma_rat_sub_le_compat(s_lo, s, s_lo, s_lo);
    lemma_rat_sub_self_zero(s_lo);
    lemma_rat_eq_le_congr(rat_zero(), rat_sub(s_lo, s_lo), ds, ds);
    lemma_rat_mul_le_nonneg(ds, a1, a2);
    lemma_rat_add_le_compat(
        rat_add(rat_mul(a1, s_lo), b1),
        rat_add(b2, rat_mul(a2, s_lo)),
        rat_mul(a1, ds),
        rat_mul(a2, ds),
    );
    // LHS: `(a1*s_lo + b1) + a1*(s - s_lo) == (a1*s_lo + a1*(s - s_lo)) + b1 == a1*s + b1`.
    assert(rat_eq(
        rat_add(rat_add(rat_mul(a1, s_lo), b1), rat_mul(a1, ds)),
        rat_add(rat_mul(a1, s), b1),
    )) by {
        lemma_rat_add_rot3(rat_mul(a1, s_lo), b1, rat_mul(a1, ds));
        lemma_rat_mul_distrib_add_left(a1, s_lo, ds);
        lemma_rat_eq_sym(
            rat_mul(a1, rat_add(s_lo, ds)),
            rat_add(rat_mul(a1, s_lo), rat_mul(a1, ds)),
        );
        lemma_rat_add_comm(s_lo, ds);
        lemma_rat_sub_add_cancel(s, s_lo);
        lemma_rat_eq_trans(rat_add(s_lo, ds), rat_add(ds, s_lo), s);
        lemma_rat_mul_congr(a1, a1, rat_add(s_lo, ds), s);
        lemma_rat_eq_trans(
            rat_add(rat_mul(a1, s_lo), rat_mul(a1, ds)),
            rat_mul(a1, rat_add(s_lo, ds)),
            rat_mul(a1, s),
        );
        lemma_rat_add_congr(rat_add(rat_mul(a1, s_lo), rat_mul(a1, ds)), rat_mul(a1, s), b1, b1);
        lemma_rat_eq_trans(
            rat_add(rat_add(rat_mul(a1, s_lo), b1), rat_mul(a1, ds)),
            rat_add(rat_add(rat_mul(a1, s_lo), rat_mul(a1, ds)), b1),
            rat_add(rat_mul(a1, s), b1),
        );
    }
    // RHS: `(b2 + a2*s_lo) + a2*(s - s_lo) == b2 + (a2*s_lo + a2*(s - s_lo)) == b2 + a2*s`.
    assert(rat_eq(
        rat_add(rat_add(b2, rat_mul(a2, s_lo)), rat_mul(a2, ds)),
        rat_add(b2, rat_mul(a2, s)),
    )) by {
        lemma_rat_add_assoc(b2, rat_mul(a2, s_lo), rat_mul(a2, ds));
        lemma_rat_mul_distrib_add_left(a2, s_lo, ds);
        lemma_rat_eq_sym(
            rat_mul(a2, rat_add(s_lo, ds)),
            rat_add(rat_mul(a2, s_lo), rat_mul(a2, ds)),
        );
        lemma_rat_add_comm(s_lo, ds);
        lemma_rat_sub_add_cancel(s, s_lo);
        lemma_rat_eq_trans(rat_add(s_lo, ds), rat_add(ds, s_lo), s);
        lemma_rat_mul_congr(a2, a2, rat_add(s_lo, ds), s);
        lemma_rat_eq_trans(
            rat_add(rat_mul(a2, s_lo), rat_mul(a2, ds)),
            rat_mul(a2, rat_add(s_lo, ds)),
            rat_mul(a2, s),
        );
        lemma_rat_add_congr(b2, b2, rat_add(rat_mul(a2, s_lo), rat_mul(a2, ds)), rat_mul(a2, s));
        lemma_rat_eq_trans(
            rat_add(rat_add(b2, rat_mul(a2, s_lo)), rat_mul(a2, ds)),
            rat_add(b2, rat_add(rat_mul(a2, s_lo), rat_mul(a2, ds))),
            rat_add(b2, rat_mul(a2, s)),
        );
    }
    lemma_rat_eq_le_congr(
        rat_add(rat_add(rat_mul(a1, s_lo), b1), rat_mul(a1, ds)),
        rat_add(rat_mul(a1, s), b1),
        rat_add(rat_add(b2, rat_mul(a2, s_lo)), rat_mul(a2, ds)),
        rat_add(b2, rat_mul(a2, s)),
    );
}

/// Helper: for affine `a1 * s + b1 <= a2 * s + b2` at both endpoints `s_lo <= s <= s_hi`,
/// it holds at `s`.
proof fn lemma_affine_le_on_interval(
    s_lo: SpecRat,
    s_hi: SpecRat,
    s: SpecRat,
    a1: SpecRat,
    b1: SpecRat,
    a2: SpecRat,
    b2: SpecRat,
)
    requires
        rat_wf(s_lo),
        rat_wf(s_hi),
        rat_wf(s),
        rat_wf(a1),
        rat_wf(b1),
        rat_wf(a2),
        rat_wf(b2),
        rat_le(s_lo, s),
        rat_le(s, s_hi),
        rat_le(rat_add(rat_mul(a1, s_lo), b1), rat_add(b2, rat_mul(a2, s_lo))),
        rat_le(rat_add(rat_mul(a1, s_hi), b1), rat_add(b2, rat_mul(a2, s_hi))),
    ensures
        rat_le(rat_add(rat_mul(a1, s), b1), rat_add(b2, rat_mul(a2, s))),
{
    lemma_rat_order_props(a1, a2);
    if rat_le(a1, a2) {
        lemma_affine_le_above_lo(s_lo, s, a1, b1, a2, b2);
    } else {
        // `s_hi - s >= 0` and `a2 <= a1`, so `a2*(s_hi - s) <= a1*(s_hi - s)`.
        // `(a1*s + b1) + a1*(s_hi - s) == a1*s_hi + b1 <= b2 + a2*s_hi == (b2 + a2*s) + a2*(s_hi - s) <= (b2 + a2*s) + a1*(s_hi - s)`.
        let ds = rat_sub(s_hi, s);
        lemma_rat_wf_ops(s_hi, s);
        lemma_rat_wf_ops(a1, s);
        lemma_rat_wf_ops(a1, s_hi);
        lemma_rat_wf_ops(a2, s);
        lemma_rat_wf_ops(a2, s_hi);
        lemma_rat_wf_ops(rat_mul(a1, s), b1);
        lemma_rat_wf_ops(rat_mul(a1, s_hi), b1);
        lemma_rat_wf_ops(b2, rat_mul(a2, s));
        lemma_rat_wf_ops(b2, rat_mul(a2, s_hi));
        lemma_rat_sub_le_compat(s, s_hi, s, s);
        lemma_rat_sub_self_zero(s);
        lemma_rat_eq_le_congr(rat_zero(), rat_sub(s, s), ds, ds);
        lemma_rat_mul_le_nonneg(ds, a2, a1);
        lemma_rat_wf_ops(a1, ds);
        lemma_rat_wf_ops(a2, ds);
        lemma_rat_wf_ops(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds));
        lemma_rat_wf_ops(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds));
        lemma_rat_wf_ops(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds));
        lemma_rat_wf_ops(rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)), rat_mul(a1, ds));
        lemma_rat_wf_ops(rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds)), rat_mul(a1, ds));
        assert(rat_eq(
            rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)),
            rat_add(rat_mul(a1, s_hi), b1),
        )) by {
            lemma_rat_add_rot3(rat_mul(a1, s), b1, rat_mul(a1, ds));
            lemma_rat_mul_distrib_add_left(a1, s, ds);
            lemma_rat_eq_sym(rat_mul(a1, rat_add(s, ds)), rat_add(rat_mul(a1, s), rat_mul(a1, ds)));
            lemma_rat_add_comm(s, ds);
            lemma_rat_sub_add_cancel(s_hi, s);
            lemma_rat_wf_ops(s, ds);
            lemma_rat_wf_ops(ds, s);
            lemma_rat_eq_trans(rat_add(s, ds), rat_add(ds, s), s_hi);
            lemma_rat_mul_congr(a1, a1, rat_add(s, ds), s_hi);
            lemma_rat_wf_ops(a1, rat_add(s, ds));
            lemma_rat_wf_ops(rat_mul(a1, s), rat_mul(a1, ds));
            lemma_rat_eq_trans(
                rat_add(rat_mul(a1, s), rat_mul(a1, ds)),
                rat_mul(a1, rat_add(s, ds)),
                rat_mul(a1, s_hi),
            );
            lemma_rat_add_congr(
                rat_add(rat_mul(a1, s), rat_mul(a1, ds)),
                rat_mul(a1, s_hi),
                b1,
                b1,
            );
            lemma_rat_wf_ops(rat_add(rat_mul(a1, s), rat_mul(a1, ds)), b1);
            lemma_rat_eq_trans(
                rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)),
                rat_add(rat_add(rat_mul(a1, s), rat_mul(a1, ds)), b1),
                rat_add(rat_mul(a1, s_hi), b1),
            );
        }
        assert(rat_eq(
            rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds)),
            rat_add(b2, rat_mul(a2, s_hi)),
        )) by {
            lemma_rat_add_assoc(b2, rat_mul(a2, s), rat_mul(a2, ds));
            lemma_rat_mul_distrib_add_left(a2, s, ds);
            lemma_rat_eq_sym(rat_mul(a2, rat_add(s, ds)), rat_add(rat_mul(a2, s), rat_mul(a2, ds)));
            lemma_rat_add_comm(s, ds);
            lemma_rat_sub_add_cancel(s_hi, s);
            lemma_rat_wf_ops(s, ds);
            lemma_rat_wf_ops(ds, s);
            lemma_rat_eq_trans(rat_add(s, ds), rat_add(ds, s), s_hi);
            lemma_rat_mul_congr(a2, a2, rat_add(s, ds), s_hi);
            lemma_rat_wf_ops(a2, rat_add(s, ds));
            lemma_rat_wf_ops(rat_mul(a2, s), rat_mul(a2, ds));
            lemma_rat_eq_trans(
                rat_add(rat_mul(a2, s), rat_mul(a2, ds)),
                rat_mul(a2, rat_add(s, ds)),
                rat_mul(a2, s_hi),
            );
            lemma_rat_add_congr(
                b2,
                b2,
                rat_add(rat_mul(a2, s), rat_mul(a2, ds)),
                rat_mul(a2, s_hi),
            );
            lemma_rat_wf_ops(b2, rat_add(rat_mul(a2, s), rat_mul(a2, ds)));
            lemma_rat_eq_trans(
                rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds)),
                rat_add(b2, rat_add(rat_mul(a2, s), rat_mul(a2, ds))),
                rat_add(b2, rat_mul(a2, s_hi)),
            );
        }
        lemma_rat_add_le_compat(
            rat_add(b2, rat_mul(a2, s)),
            rat_add(b2, rat_mul(a2, s)),
            rat_mul(a2, ds),
            rat_mul(a1, ds),
        );
        lemma_rat_wf_ops(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds));
        lemma_rat_wf_ops(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds));
        lemma_rat_wf_ops(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds));
        lemma_rat_eq_sym(
            rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds)),
            rat_add(b2, rat_mul(a2, s_hi)),
        );
        lemma_rat_le_trans(
            rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)),
            rat_add(rat_mul(a1, s_hi), b1),
            rat_add(b2, rat_mul(a2, s_hi)),
        );
        lemma_rat_le_trans(
            rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)),
            rat_add(b2, rat_mul(a2, s_hi)),
            rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds)),
        );
        lemma_rat_le_trans(
            rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)),
            rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a2, ds)),
            rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds)),
        );
        lemma_rat_sub_le_compat(
            rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)),
            rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds)),
            rat_mul(a1, ds),
            rat_mul(a1, ds),
        );
        lemma_rat_sub_add_cancel(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds));
        lemma_rat_sub_add_cancel(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds));
        lemma_rat_eq_le_congr(
            rat_sub(rat_add(rat_add(rat_mul(a1, s), b1), rat_mul(a1, ds)), rat_mul(a1, ds)),
            rat_add(rat_mul(a1, s), b1),
            rat_sub(rat_add(rat_add(b2, rat_mul(a2, s)), rat_mul(a1, ds)), rat_mul(a1, ds)),
            rat_add(b2, rat_mul(a2, s)),
        );
    }
}

proof fn lemma_kink_rhs_identity(e_rel: SpecRat, rel_tol: SpecRat, e_abs: SpecRat, max_e: SpecRat)
    requires
        rat_wf(e_rel),
        rat_wf(rel_tol),
        rat_wf(e_abs),
        rat_wf(max_e),
    ensures
        rat_eq(
            rat_add(rat_mul(rat_sub(e_rel, rel_tol), rat_sub(max_e, e_abs)), rat_mul(e_rel, e_abs)),
            rat_sub(rat_mul(e_rel, max_e), rat_mul(rel_tol, rat_sub(max_e, e_abs))),
        ),
{
    let diff_r = rat_sub(e_rel, rel_tol);
    let gap_e = rat_sub(max_e, e_abs);
    let rhs_1 = rat_add(rat_mul(diff_r, gap_e), rat_mul(e_rel, e_abs));
    let rhs_2 = rat_sub(rat_mul(e_rel, max_e), rat_mul(rel_tol, gap_e));
    lemma_rat_wf_ops(e_rel, rel_tol);
    lemma_rat_wf_ops(max_e, e_abs);
    lemma_rat_wf_ops(e_rel, max_e);
    lemma_rat_wf_ops(e_rel, e_abs);
    lemma_rat_wf_ops(e_rel, gap_e);
    lemma_rat_wf_ops(rel_tol, gap_e);
    lemma_rat_wf_ops(diff_r, gap_e);
    lemma_rat_wf_ops(rat_mul(diff_r, gap_e), rat_mul(e_rel, e_abs));
    lemma_rat_wf_ops(rat_mul(e_rel, max_e), rat_mul(rel_tol, gap_e));
    lemma_rat_wf_ops(rat_mul(e_rel, gap_e), rat_mul(rel_tol, gap_e));
    lemma_rat_wf_ops(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs));
    lemma_rat_wf_ops(gap_e, e_abs);
    lemma_rat_wf_ops(e_rel, rat_add(gap_e, e_abs));
    lemma_rat_wf_ops(
        rat_sub(rat_mul(e_rel, gap_e), rat_mul(rel_tol, gap_e)),
        rat_mul(e_rel, e_abs),
    );
    lemma_rat_wf_ops(
        rat_add(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs)),
        rat_mul(rel_tol, gap_e),
    );
    lemma_rat_mul_distrib_sub_right(e_rel, rel_tol, gap_e);
    lemma_rat_add_congr(
        rat_mul(diff_r, gap_e),
        rat_sub(rat_mul(e_rel, gap_e), rat_mul(rel_tol, gap_e)),
        rat_mul(e_rel, e_abs),
        rat_mul(e_rel, e_abs),
    );
    lemma_rat_add_sub_comm(rat_mul(e_rel, gap_e), rat_mul(rel_tol, gap_e), rat_mul(e_rel, e_abs));
    lemma_rat_mul_distrib_add_left(e_rel, gap_e, e_abs);
    lemma_rat_eq_sym(
        rat_mul(e_rel, rat_add(gap_e, e_abs)),
        rat_add(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs)),
    );
    lemma_rat_sub_add_cancel(max_e, e_abs);
    lemma_rat_mul_congr(e_rel, e_rel, rat_add(gap_e, e_abs), max_e);
    lemma_rat_eq_trans(
        rat_add(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs)),
        rat_mul(e_rel, rat_add(gap_e, e_abs)),
        rat_mul(e_rel, max_e),
    );
    lemma_rat_sub_congr(
        rat_add(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs)),
        rat_mul(e_rel, max_e),
        rat_mul(rel_tol, gap_e),
        rat_mul(rel_tol, gap_e),
    );
    lemma_rat_eq_trans(
        rhs_1,
        rat_add(rat_sub(rat_mul(e_rel, gap_e), rat_mul(rel_tol, gap_e)), rat_mul(e_rel, e_abs)),
        rat_sub(rat_add(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs)), rat_mul(rel_tol, gap_e)),
    );
    lemma_rat_eq_trans(
        rhs_1,
        rat_sub(rat_add(rat_mul(e_rel, gap_e), rat_mul(e_rel, e_abs)), rat_mul(rel_tol, gap_e)),
        rhs_2,
    );
}

proof fn lemma_kink_lhs_identity(e_rel: SpecRat, rel_tol: SpecRat, e_abs: SpecRat, s: SpecRat)
    requires
        rat_wf(e_rel),
        rat_wf(rel_tol),
        rat_wf(e_abs),
        rat_wf(s),
    ensures
        rat_eq(
            rat_add(
                rat_add(rat_mul(rat_sub(e_rel, rel_tol), rat_mul(e_rel, s)), rat_mul(e_rel, e_abs)),
                rat_mul(e_rel, rat_mul(rel_tol, s)),
            ),
            rat_mul(e_rel, rat_add(rat_mul(e_rel, s), e_abs)),
        ),
{
    let diff_r = rat_sub(e_rel, rel_tol);
    let es = rat_mul(e_rel, s);
    let term_rs = rat_mul(e_rel, rat_mul(rel_tol, s));
    let lhs_1 = rat_add(rat_mul(diff_r, es), rat_mul(e_rel, e_abs));
    let lhs_scaled = rat_mul(e_rel, rat_add(es, e_abs));
    lemma_rat_wf_ops(e_rel, rel_tol);
    lemma_rat_wf_ops(e_rel, s);
    lemma_rat_wf_ops(e_rel, e_abs);
    lemma_rat_wf_ops(rel_tol, s);
    lemma_rat_wf_ops(e_rel, rat_mul(rel_tol, s));
    lemma_rat_wf_ops(es, e_abs);
    lemma_rat_wf_ops(e_rel, rat_add(es, e_abs));
    lemma_rat_wf_ops(diff_r, es);
    lemma_rat_wf_ops(rat_mul(diff_r, es), rat_mul(e_rel, e_abs));
    lemma_rat_wf_ops(lhs_1, term_rs);
    lemma_rat_wf_ops(e_rel, es);
    lemma_rat_wf_ops(rel_tol, es);
    lemma_rat_wf_ops(rat_mul(e_rel, es), rat_mul(rel_tol, es));
    lemma_rat_wf_ops(rat_mul(e_rel, es), term_rs);
    lemma_rat_wf_ops(rat_mul(diff_r, es), term_rs);
    lemma_rat_wf_ops(rat_sub(rat_mul(e_rel, es), rat_mul(rel_tol, es)), term_rs);
    lemma_rat_wf_ops(rat_sub(rat_mul(e_rel, es), term_rs), term_rs);
    lemma_rat_wf_ops(rat_add(rat_mul(diff_r, es), term_rs), rat_mul(e_rel, e_abs));
    lemma_rat_wf_ops(rat_mul(e_rel, es), rat_mul(e_rel, e_abs));
    lemma_rat_add_rot3(rat_mul(diff_r, es), rat_mul(e_rel, e_abs), term_rs);
    lemma_rat_mul_distrib_sub_right(e_rel, rel_tol, es);
    lemma_rat_mul_swap_left(rel_tol, e_rel, s);
    lemma_rat_sub_congr(rat_mul(e_rel, es), rat_mul(e_rel, es), rat_mul(rel_tol, es), term_rs);
    lemma_rat_eq_trans(
        rat_mul(diff_r, es),
        rat_sub(rat_mul(e_rel, es), rat_mul(rel_tol, es)),
        rat_sub(rat_mul(e_rel, es), term_rs),
    );
    lemma_rat_add_congr(
        rat_mul(diff_r, es),
        rat_sub(rat_mul(e_rel, es), term_rs),
        term_rs,
        term_rs,
    );
    lemma_rat_sub_add_cancel(rat_mul(e_rel, es), term_rs);
    lemma_rat_eq_trans(
        rat_add(rat_mul(diff_r, es), term_rs),
        rat_add(rat_sub(rat_mul(e_rel, es), term_rs), term_rs),
        rat_mul(e_rel, es),
    );
    lemma_rat_add_congr(
        rat_add(rat_mul(diff_r, es), term_rs),
        rat_mul(e_rel, es),
        rat_mul(e_rel, e_abs),
        rat_mul(e_rel, e_abs),
    );
    lemma_rat_mul_distrib_add_left(e_rel, es, e_abs);
    lemma_rat_eq_sym(lhs_scaled, rat_add(rat_mul(e_rel, es), rat_mul(e_rel, e_abs)));
    lemma_rat_eq_trans(
        rat_add(lhs_1, term_rs),
        rat_add(rat_add(rat_mul(diff_r, es), term_rs), rat_mul(e_rel, e_abs)),
        rat_add(rat_mul(e_rel, es), rat_mul(e_rel, e_abs)),
    );
    lemma_rat_eq_trans(
        rat_add(lhs_1, term_rs),
        rat_add(rat_mul(e_rel, es), rat_mul(e_rel, e_abs)),
        lhs_scaled,
    );
}

proof fn lemma_concave_kink_above_max(
    s: SpecRat,
    e_rel: SpecRat,
    e_abs: SpecRat,
    max_e: SpecRat,
    abs_tol: SpecRat,
    rel_tol: SpecRat,
)
    requires
        rat_wf(s),
        rat_wf(e_rel),
        rat_wf(e_abs),
        rat_wf(max_e),
        rat_wf(abs_tol),
        rat_wf(rel_tol),
        rat_lt(rat_zero(), e_rel),
        rat_le(rat_zero(), rel_tol),
        rat_le(max_e, rat_add(rat_mul(e_rel, s), e_abs)),
        rat_le(
            rat_mul(e_rel, max_e),
            rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, rat_sub(max_e, e_abs))),
        ),
    ensures
        rat_le(
            rat_min(max_e, rat_add(rat_mul(e_rel, s), e_abs)),
            rat_add(abs_tol, rat_mul(rel_tol, s)),
        ),
{
    let lin_s = rat_add(rat_mul(e_rel, s), e_abs);
    let rhs_s = rat_add(abs_tol, rat_mul(rel_tol, s));
    let gap_e = rat_sub(max_e, e_abs);
    lemma_rat_wf_ops(e_rel, s);
    lemma_rat_wf_ops(rat_mul(e_rel, s), e_abs);
    lemma_rat_wf_ops(rel_tol, s);
    lemma_rat_wf_ops(abs_tol, rat_mul(rel_tol, s));
    lemma_rat_wf_ops(max_e, e_abs);
    lemma_rat_wf_ops(max_e, lin_s);
    lemma_rat_wf_ops(lin_s, e_abs);
    lemma_rat_sub_le_compat(max_e, lin_s, e_abs, e_abs);
    lemma_rat_sub_add_cancel(rat_mul(e_rel, s), e_abs);
    lemma_rat_eq_le_congr(gap_e, gap_e, rat_sub(lin_s, e_abs), rat_mul(e_rel, s));
    lemma_rat_mul_le_nonneg(rel_tol, gap_e, rat_mul(e_rel, s));
    lemma_rat_wf_ops(rel_tol, gap_e);
    lemma_rat_wf_ops(rel_tol, rat_mul(e_rel, s));
    lemma_rat_wf_ops(e_rel, max_e);
    lemma_rat_wf_ops(e_rel, abs_tol);
    lemma_rat_wf_ops(e_rel, rat_mul(rel_tol, s));
    lemma_rat_wf_ops(e_rel, rhs_s);
    lemma_rat_wf_ops(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e));
    lemma_rat_wf_ops(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, rat_mul(e_rel, s)));
    lemma_rat_wf_ops(rat_mul(e_rel, abs_tol), rat_mul(e_rel, rat_mul(rel_tol, s)));
    lemma_rat_add_le_compat(
        rat_mul(e_rel, abs_tol),
        rat_mul(e_rel, abs_tol),
        rat_mul(rel_tol, gap_e),
        rat_mul(rel_tol, rat_mul(e_rel, s)),
    );
    lemma_rat_le_trans(
        rat_mul(e_rel, max_e),
        rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e)),
        rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, rat_mul(e_rel, s))),
    );
    lemma_rat_mul_swap_left(rel_tol, e_rel, s);
    lemma_rat_add_le_compat(
        rat_mul(e_rel, abs_tol),
        rat_mul(e_rel, abs_tol),
        rat_mul(rel_tol, rat_mul(e_rel, s)),
        rat_mul(e_rel, rat_mul(rel_tol, s)),
    );
    lemma_rat_mul_distrib_add_left(e_rel, abs_tol, rat_mul(rel_tol, s));
    lemma_rat_eq_sym(
        rat_mul(e_rel, rhs_s),
        rat_add(rat_mul(e_rel, abs_tol), rat_mul(e_rel, rat_mul(rel_tol, s))),
    );
    lemma_rat_le_trans(
        rat_mul(e_rel, max_e),
        rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, rat_mul(e_rel, s))),
        rat_add(rat_mul(e_rel, abs_tol), rat_mul(e_rel, rat_mul(rel_tol, s))),
    );
    lemma_rat_le_trans(
        rat_mul(e_rel, max_e),
        rat_add(rat_mul(e_rel, abs_tol), rat_mul(e_rel, rat_mul(rel_tol, s))),
        rat_mul(e_rel, rhs_s),
    );
    lemma_rat_mul_cancel_pos(e_rel, max_e, rhs_s);
    lemma_rat_max_min_props(max_e, lin_s);
    lemma_rat_le_trans(rat_min(max_e, lin_s), max_e, rhs_s);
}

/// Helper for interior kink subcase: when `e_rel > 0`, `e_rel * max_e <= e_rel * abs_tol + rel_tol * (max_e - e_abs)`,
/// proves `min(max_e, e_rel * s + e_abs) <= abs_tol + rel_tol * s` using endpoint `s_lo` and the kink.
proof fn lemma_concave_kink_at_s(
    s_lo: SpecRat,
    s: SpecRat,
    e_rel: SpecRat,
    e_abs: SpecRat,
    max_e: SpecRat,
    abs_tol: SpecRat,
    rel_tol: SpecRat,
)
    requires
        rat_wf(s_lo),
        rat_wf(s),
        rat_wf(e_rel),
        rat_wf(e_abs),
        rat_wf(max_e),
        rat_wf(abs_tol),
        rat_wf(rel_tol),
        rat_lt(rat_zero(), e_rel),
        rat_le(rat_zero(), rel_tol),
        rat_le(s_lo, s),
        rat_le(rat_add(rat_mul(e_rel, s_lo), e_abs), rat_add(abs_tol, rat_mul(rel_tol, s_lo))),
        rat_le(
            rat_mul(e_rel, max_e),
            rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, rat_sub(max_e, e_abs))),
        ),
    ensures
        rat_le(
            rat_min(max_e, rat_add(rat_mul(e_rel, s), e_abs)),
            rat_add(abs_tol, rat_mul(rel_tol, s)),
        ),
{
    lemma_rat_wf_ops(e_rel, s);
    lemma_rat_wf_ops(rat_mul(e_rel, s), e_abs);
    lemma_rat_wf_ops(rel_tol, s);
    lemma_rat_wf_ops(abs_tol, rat_mul(rel_tol, s));
    lemma_rat_wf_ops(max_e, e_abs);
    let lin_s = rat_add(rat_mul(e_rel, s), e_abs);
    let rhs_s = rat_add(abs_tol, rat_mul(rel_tol, s));
    lemma_rat_wf_ops(max_e, lin_s);
    lemma_rat_wf_ops(lin_s, e_abs);
    lemma_rat_order_props(lin_s, max_e);
    if rat_le(lin_s, max_e) {
        lemma_rat_order_props(e_rel, rel_tol);
        if rat_le(e_rel, rel_tol) {
            lemma_affine_le_above_lo(s_lo, s, e_rel, e_abs, rel_tol, abs_tol);
        } else {
            let diff_r = rat_sub(e_rel, rel_tol);
            let gap_e = rat_sub(max_e, e_abs);
            let lhs_scaled = rat_mul(e_rel, lin_s);
            let rhs_scaled = rat_mul(e_rel, rhs_s);
            let lhs_1 = rat_add(rat_mul(diff_r, rat_mul(e_rel, s)), rat_mul(e_rel, e_abs));
            let rhs_1 = rat_add(rat_mul(diff_r, gap_e), rat_mul(e_rel, e_abs));
            let rhs_2 = rat_sub(rat_mul(e_rel, max_e), rat_mul(rel_tol, gap_e));
            let term_rs = rat_mul(e_rel, rat_mul(rel_tol, s));
            lemma_rat_wf_ops(e_rel, rel_tol);
            lemma_rat_wf_ops(e_rel, lin_s);
            lemma_rat_wf_ops(e_rel, rhs_s);
            lemma_rat_wf_ops(e_rel, max_e);
            lemma_rat_wf_ops(e_rel, abs_tol);
            lemma_rat_wf_ops(rel_tol, gap_e);
            lemma_rat_wf_ops(diff_r, rat_mul(e_rel, s));
            lemma_rat_wf_ops(diff_r, gap_e);
            lemma_rat_wf_ops(e_rel, e_abs);
            lemma_rat_wf_ops(rat_mul(diff_r, rat_mul(e_rel, s)), rat_mul(e_rel, e_abs));
            lemma_rat_wf_ops(rat_mul(diff_r, gap_e), rat_mul(e_rel, e_abs));
            lemma_rat_wf_ops(rat_mul(e_rel, max_e), rat_mul(rel_tol, gap_e));
            lemma_rat_wf_ops(rat_mul(e_rel, max_e), rat_mul(rel_tol, gap_e));
            lemma_rat_wf_ops(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e));
            lemma_rat_wf_ops(
                rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e)),
                rat_mul(rel_tol, gap_e),
            );
            lemma_rat_wf_ops(e_rel, rat_mul(rel_tol, s));
            lemma_rat_wf_ops(lhs_1, term_rs);
            lemma_rat_wf_ops(rat_mul(e_rel, abs_tol), term_rs);

            lemma_rat_sub_le_compat(rel_tol, e_rel, rel_tol, rel_tol);
            lemma_rat_sub_self_zero(rel_tol);
            lemma_rat_eq_le_congr(rat_zero(), rat_sub(rel_tol, rel_tol), diff_r, diff_r);
            lemma_rat_sub_le_compat(lin_s, max_e, e_abs, e_abs);
            lemma_rat_sub_add_cancel(rat_mul(e_rel, s), e_abs);
            lemma_rat_eq_le_congr(rat_sub(lin_s, e_abs), rat_mul(e_rel, s), gap_e, gap_e);
            lemma_rat_mul_le_nonneg(diff_r, rat_mul(e_rel, s), gap_e);
            lemma_rat_add_le_compat(
                rat_mul(diff_r, rat_mul(e_rel, s)),
                rat_mul(diff_r, gap_e),
                rat_mul(e_rel, e_abs),
                rat_mul(e_rel, e_abs),
            );
            lemma_kink_rhs_identity(e_rel, rel_tol, e_abs, max_e);
            lemma_rat_sub_le_compat(
                rat_mul(e_rel, max_e),
                rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e)),
                rat_mul(rel_tol, gap_e),
                rat_mul(rel_tol, gap_e),
            );
            lemma_rat_sub_add_cancel(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e));
            lemma_rat_eq_le_congr(
                rhs_2,
                rhs_2,
                rat_sub(
                    rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, gap_e)),
                    rat_mul(rel_tol, gap_e),
                ),
                rat_mul(e_rel, abs_tol),
            );
            lemma_rat_le_trans(lhs_1, rhs_1, rhs_2);
            lemma_rat_le_trans(lhs_1, rhs_2, rat_mul(e_rel, abs_tol));
            lemma_rat_add_le_compat(lhs_1, rat_mul(e_rel, abs_tol), term_rs, term_rs);
            lemma_kink_lhs_identity(e_rel, rel_tol, e_abs, s);
            lemma_rat_mul_distrib_add_left(e_rel, abs_tol, rat_mul(rel_tol, s));
            lemma_rat_eq_sym(rhs_scaled, rat_add(rat_mul(e_rel, abs_tol), term_rs));
            lemma_rat_eq_le_congr(
                rat_add(lhs_1, term_rs),
                lhs_scaled,
                rat_add(rat_mul(e_rel, abs_tol), term_rs),
                rhs_scaled,
            );
            lemma_rat_mul_cancel_pos(e_rel, lin_s, rhs_s);
        }
        lemma_rat_max_min_props(max_e, lin_s);
        lemma_rat_le_trans(rat_min(max_e, lin_s), lin_s, rhs_s);
    } else {
        lemma_concave_kink_above_max(s, e_rel, e_abs, max_e, abs_tol, rel_tol);
    }
}

/// Quantifier-free 3-point concave piecewise-linear soundness lemma.
proof fn lemma_concave_3pt_at_s(
    s_lo: SpecRat,
    s_hi: SpecRat,
    s: SpecRat,
    e_rel: SpecRat,
    e_abs: SpecRat,
    max_e: SpecRat,
    abs_tol: SpecRat,
    rel_tol: SpecRat,
)
    requires
        rat_wf(s_lo),
        rat_wf(s_hi),
        rat_wf(s),
        rat_wf(e_rel),
        rat_wf(e_abs),
        rat_wf(max_e),
        rat_wf(abs_tol),
        rat_wf(rel_tol),
        rat_le(rat_zero(), s_lo),
        rat_le(s_lo, s),
        rat_le(s, s_hi),
        rat_le(rat_zero(), e_rel),
        rat_le(rat_zero(), e_abs),
        rat_le(rat_zero(), max_e),
        rat_le(rat_zero(), abs_tol),
        rat_le(rat_zero(), rel_tol),
        rat_le(
            rat_min(max_e, rat_add(rat_mul(e_rel, s_lo), e_abs)),
            rat_add(abs_tol, rat_mul(rel_tol, s_lo)),
        ),
        rat_le(
            rat_min(max_e, rat_add(rat_mul(e_rel, s_hi), e_abs)),
            rat_add(abs_tol, rat_mul(rel_tol, s_hi)),
        ),
        (rat_lt(rat_zero(), e_rel) && rat_lt(e_abs, max_e) && rat_lt(
            rat_add(rat_mul(e_rel, s_lo), e_abs),
            max_e,
        ) && rat_lt(max_e, rat_add(rat_mul(e_rel, s_hi), e_abs))) ==> rat_le(
            rat_mul(e_rel, max_e),
            rat_add(rat_mul(e_rel, abs_tol), rat_mul(rel_tol, rat_sub(max_e, e_abs))),
        ),
    ensures
        rat_le(
            rat_min(max_e, rat_add(rat_mul(e_rel, s), e_abs)),
            rat_add(abs_tol, rat_mul(rel_tol, s)),
        ),
{
    lemma_rat_wf_ops(e_rel, s_lo);
    lemma_rat_wf_ops(e_rel, s_hi);
    lemma_rat_wf_ops(e_rel, s);
    lemma_rat_wf_ops(rat_mul(e_rel, s_lo), e_abs);
    lemma_rat_wf_ops(rat_mul(e_rel, s_hi), e_abs);
    lemma_rat_wf_ops(rat_mul(e_rel, s), e_abs);
    lemma_rat_wf_ops(rel_tol, s_lo);
    lemma_rat_wf_ops(rel_tol, s_hi);
    lemma_rat_wf_ops(rel_tol, s);
    lemma_rat_wf_ops(abs_tol, rat_mul(rel_tol, s_lo));
    lemma_rat_wf_ops(abs_tol, rat_mul(rel_tol, s_hi));
    lemma_rat_wf_ops(abs_tol, rat_mul(rel_tol, s));
    let lin_lo = rat_add(rat_mul(e_rel, s_lo), e_abs);
    let lin_hi = rat_add(rat_mul(e_rel, s_hi), e_abs);
    let lin_s = rat_add(rat_mul(e_rel, s), e_abs);
    let rhs_lo = rat_add(abs_tol, rat_mul(rel_tol, s_lo));
    let rhs_s = rat_add(abs_tol, rat_mul(rel_tol, s));
    lemma_rat_wf_ops(max_e, lin_s);
    lemma_rat_order_props(lin_hi, max_e);
    lemma_rat_order_props(max_e, lin_lo);

    if rat_le(lin_hi, max_e) {
        let rhs_hi = rat_add(abs_tol, rat_mul(rel_tol, s_hi));
        lemma_rat_mul_le_nonneg(e_rel, s_lo, s);
        lemma_rat_mul_le_nonneg(e_rel, s, s_hi);
        lemma_rat_add_le_compat(rat_mul(e_rel, s_lo), rat_mul(e_rel, s), e_abs, e_abs);
        lemma_rat_add_le_compat(rat_mul(e_rel, s), rat_mul(e_rel, s_hi), e_abs, e_abs);
        lemma_rat_le_trans(lin_lo, lin_s, lin_hi);
        lemma_rat_le_trans(lin_lo, lin_hi, max_e);
        lemma_rat_le_trans(lin_s, lin_hi, max_e);
        if rat_le(max_e, lin_lo) {
            lemma_rat_le_trans(lin_lo, max_e, rhs_lo);
        }
        if rat_le(max_e, lin_hi) {
            lemma_rat_le_trans(lin_hi, max_e, rhs_hi);
        }
        lemma_affine_le_on_interval(s_lo, s_hi, s, e_rel, e_abs, rel_tol, abs_tol);
        lemma_rat_max_min_props(max_e, lin_s);
        lemma_rat_le_trans(rat_min(max_e, lin_s), lin_s, rhs_s);
    } else if rat_le(max_e, lin_lo) {
        lemma_rat_mul_le_nonneg(rel_tol, s_lo, s);
        lemma_rat_add_le_compat(abs_tol, abs_tol, rat_mul(rel_tol, s_lo), rat_mul(rel_tol, s));
        lemma_rat_le_trans(max_e, rhs_lo, rhs_s);
        lemma_rat_max_min_props(max_e, lin_s);
        lemma_rat_le_trans(rat_min(max_e, lin_s), max_e, rhs_s);
    } else {
        // Strict interior kink: `lin_lo < max_e < lin_hi`.
        assert(rat_lt(rat_zero(), e_rel)) by {
            if rat_le(e_rel, rat_zero()) {
                lemma_rat_le_antisym(e_rel, rat_zero());
                assert(rat_eq(lin_lo, lin_hi)) by {
                    lemma_rat_mul_congr(e_rel, rat_zero(), s_lo, s_lo);
                    lemma_rat_mul_congr(e_rel, rat_zero(), s_hi, s_hi);
                    lemma_rat_mul_one_zero(s_lo);
                    lemma_rat_mul_one_zero(s_hi);
                    lemma_rat_wf_ops(rat_zero(), s_lo);
                    lemma_rat_wf_ops(rat_zero(), s_hi);
                    lemma_rat_eq_trans(rat_mul(e_rel, s_lo), rat_mul(rat_zero(), s_lo), rat_zero());
                    lemma_rat_eq_trans(rat_mul(e_rel, s_hi), rat_mul(rat_zero(), s_hi), rat_zero());
                    lemma_rat_add_congr(rat_mul(e_rel, s_lo), rat_zero(), e_abs, e_abs);
                    lemma_rat_add_congr(rat_mul(e_rel, s_hi), rat_zero(), e_abs, e_abs);
                    lemma_rat_add_zero(e_abs);
                    lemma_rat_wf_ops(rat_zero(), e_abs);
                    lemma_rat_eq_trans(lin_lo, rat_add(rat_zero(), e_abs), e_abs);
                    lemma_rat_eq_trans(lin_hi, rat_add(rat_zero(), e_abs), e_abs);
                    lemma_rat_eq_sym(lin_hi, e_abs);
                    lemma_rat_eq_trans(lin_lo, e_abs, lin_hi);
                }
                lemma_rat_le_trans(max_e, lin_hi, lin_lo);
                assert(false);
            }
        }
        assert(rat_lt(e_abs, max_e)) by {
            lemma_rat_mul_le_compat_nonneg(rat_zero(), e_rel, rat_zero(), s_lo);
            lemma_rat_add_le_compat(rat_zero(), rat_mul(e_rel, s_lo), e_abs, e_abs);
            lemma_rat_add_zero(e_abs);
            lemma_rat_wf_ops(rat_zero(), e_abs);
            lemma_rat_le_trans(e_abs, rat_add(rat_zero(), e_abs), lin_lo);
            if rat_le(max_e, e_abs) {
                lemma_rat_le_trans(max_e, e_abs, lin_lo);
                assert(false);
            }
        }
        lemma_concave_kink_at_s(s_lo, s, e_rel, e_abs, max_e, abs_tol, rel_tol);
    }
}

proof fn lemma_certify_endpoint_lift(
    s_pt: CoreDy,
    e_rel: CoreDy,
    e_abs: CoreDy,
    max_e: CoreDy,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    prod_up: CoreDy,
    lin_up: CoreDy,
    lhs: CoreDy,
    tol_prod: CoreDy,
    rhs: CoreDy,
)
    requires
        rat_le(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_pt)), dy_to_rat(prod_up)),
        rat_le(rat_add(dy_to_rat(prod_up), dy_to_rat(e_abs)), dy_to_rat(lin_up)),
        rat_eq(dy_to_rat(lhs), rat_min(dy_to_rat(max_e), dy_to_rat(lin_up))),
        rat_le(dy_to_rat(tol_prod), rat_mul(dy_to_rat(rel_tol), dy_to_rat(s_pt))),
        rat_le(dy_to_rat(rhs), rat_add(dy_to_rat(abs_tol), dy_to_rat(tol_prod))),
        rat_le(dy_to_rat(lhs), dy_to_rat(rhs)),
    ensures
        rat_le(
            rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_pt)), dy_to_rat(e_abs)),
            dy_to_rat(lin_up),
        ),
        rat_le(
            rat_min(
                dy_to_rat(max_e),
                rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_pt)), dy_to_rat(e_abs)),
            ),
            rat_add(dy_to_rat(abs_tol), rat_mul(dy_to_rat(rel_tol), dy_to_rat(s_pt))),
        ),
{
    let r_s = dy_to_rat(s_pt);
    let r_er = dy_to_rat(e_rel);
    let r_ea = dy_to_rat(e_abs);
    let r_me = dy_to_rat(max_e);
    let r_at = dy_to_rat(abs_tol);
    let r_rt = dy_to_rat(rel_tol);
    lemma_rat_wf_ops(r_er, r_s);
    lemma_rat_wf_ops(rat_mul(r_er, r_s), r_ea);
    lemma_rat_wf_ops(dy_to_rat(prod_up), r_ea);
    lemma_rat_wf_ops(r_me, rat_add(rat_mul(r_er, r_s), r_ea));
    lemma_rat_wf_ops(r_rt, r_s);
    lemma_rat_wf_ops(r_at, dy_to_rat(tol_prod));
    lemma_rat_wf_ops(r_at, rat_mul(r_rt, r_s));

    lemma_rat_add_le_compat(rat_mul(r_er, r_s), dy_to_rat(prod_up), r_ea, r_ea);
    lemma_rat_le_trans(
        rat_add(rat_mul(r_er, r_s), r_ea),
        rat_add(dy_to_rat(prod_up), r_ea),
        dy_to_rat(lin_up),
    );
    lemma_rat_max_min_props(r_me, rat_add(rat_mul(r_er, r_s), r_ea));
    if rat_le(r_me, dy_to_rat(lin_up)) {
        lemma_rat_eq_le_congr(
            rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
            rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
            r_me,
            dy_to_rat(lhs),
        );
    } else {
        lemma_rat_le_trans(
            rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
            rat_add(rat_mul(r_er, r_s), r_ea),
            dy_to_rat(lin_up),
        );
        lemma_rat_eq_le_congr(
            rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
            rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
            dy_to_rat(lin_up),
            dy_to_rat(lhs),
        );
    }
    lemma_rat_add_le_compat(r_at, r_at, dy_to_rat(tol_prod), rat_mul(r_rt, r_s));
    lemma_rat_le_trans(
        dy_to_rat(rhs),
        rat_add(r_at, dy_to_rat(tol_prod)),
        rat_add(r_at, rat_mul(r_rt, r_s)),
    );
    lemma_rat_le_trans(
        rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
        dy_to_rat(lhs),
        dy_to_rat(rhs),
    );
    lemma_rat_le_trans(
        rat_min(r_me, rat_add(rat_mul(r_er, r_s), r_ea)),
        dy_to_rat(rhs),
        rat_add(r_at, rat_mul(r_rt, r_s)),
    );
}

proof fn lemma_certify_kink_lift(
    e_rel: CoreDy,
    e_abs: CoreDy,
    max_e: CoreDy,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    kink_lhs: CoreDy,
    t1: CoreDy,
    gap: CoreDy,
    t2: CoreDy,
    kink_rhs: CoreDy,
)
    requires
        rel_tol.m >= 0,
        rat_le(rat_mul(dy_to_rat(e_rel), dy_to_rat(max_e)), dy_to_rat(kink_lhs)),
        rat_le(dy_to_rat(t1), rat_mul(dy_to_rat(e_rel), dy_to_rat(abs_tol))),
        rat_le(dy_to_rat(gap), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
        rat_le(dy_to_rat(t2), rat_mul(dy_to_rat(rel_tol), dy_to_rat(gap))),
        rat_le(dy_to_rat(kink_rhs), rat_add(dy_to_rat(t1), dy_to_rat(t2))),
        rat_le(dy_to_rat(kink_lhs), dy_to_rat(kink_rhs)),
    ensures
        rat_le(
            rat_mul(dy_to_rat(e_rel), dy_to_rat(max_e)),
            rat_add(
                rat_mul(dy_to_rat(e_rel), dy_to_rat(abs_tol)),
                rat_mul(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
            ),
        ),
{
    lemma_dy_nonneg_iff(rel_tol);
    lemma_rat_wf_ops(dy_to_rat(e_rel), dy_to_rat(max_e));
    lemma_rat_wf_ops(dy_to_rat(e_rel), dy_to_rat(abs_tol));
    lemma_rat_wf_ops(dy_to_rat(max_e), dy_to_rat(e_abs));
    lemma_rat_wf_ops(dy_to_rat(rel_tol), dy_to_rat(gap));
    lemma_rat_wf_ops(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs)));
    lemma_rat_wf_ops(dy_to_rat(t1), dy_to_rat(t2));
    lemma_rat_wf_ops(
        rat_mul(dy_to_rat(e_rel), dy_to_rat(abs_tol)),
        rat_mul(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
    );
    lemma_rat_mul_le_nonneg(
        dy_to_rat(rel_tol),
        dy_to_rat(gap),
        rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs)),
    );
    lemma_rat_le_trans(
        dy_to_rat(t2),
        rat_mul(dy_to_rat(rel_tol), dy_to_rat(gap)),
        rat_mul(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
    );
    lemma_rat_add_le_compat(
        dy_to_rat(t1),
        rat_mul(dy_to_rat(e_rel), dy_to_rat(abs_tol)),
        dy_to_rat(t2),
        rat_mul(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
    );
    lemma_rat_le_trans(
        rat_mul(dy_to_rat(e_rel), dy_to_rat(max_e)),
        dy_to_rat(kink_lhs),
        dy_to_rat(kink_rhs),
    );
    lemma_rat_le_trans(
        rat_mul(dy_to_rat(e_rel), dy_to_rat(max_e)),
        dy_to_rat(kink_rhs),
        rat_add(dy_to_rat(t1), dy_to_rat(t2)),
    );
    lemma_rat_le_trans(
        rat_mul(dy_to_rat(e_rel), dy_to_rat(max_e)),
        rat_add(dy_to_rat(t1), dy_to_rat(t2)),
        rat_add(
            rat_mul(dy_to_rat(e_rel), dy_to_rat(abs_tol)),
            rat_mul(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
        ),
    );
}

proof fn lemma_certify_finalize(
    r_smin: SpecRat,
    r_smax: SpecRat,
    r_er: SpecRat,
    r_ea: SpecRat,
    r_me: SpecRat,
    r_at: SpecRat,
    r_rt: SpecRat,
)
    requires
        rat_wf(r_smin),
        rat_wf(r_smax),
        rat_wf(r_er),
        rat_wf(r_ea),
        rat_wf(r_me),
        rat_wf(r_at),
        rat_wf(r_rt),
        rat_le(rat_zero(), r_smin),
        rat_le(r_smin, r_smax),
        rat_le(rat_zero(), r_er),
        rat_le(rat_zero(), r_ea),
        rat_le(rat_zero(), r_me),
        rat_le(rat_zero(), r_at),
        rat_le(rat_zero(), r_rt),
        rat_le(
            rat_min(r_me, rat_add(rat_mul(r_er, r_smin), r_ea)),
            rat_add(r_at, rat_mul(r_rt, r_smin)),
        ),
        rat_le(
            rat_min(r_me, rat_add(rat_mul(r_er, r_smax), r_ea)),
            rat_add(r_at, rat_mul(r_rt, r_smax)),
        ),
        (rat_lt(rat_zero(), r_er) && rat_lt(r_ea, r_me) && rat_lt(
            rat_add(rat_mul(r_er, r_smin), r_ea),
            r_me,
        ) && rat_lt(r_me, rat_add(rat_mul(r_er, r_smax), r_ea))) ==> rat_le(
            rat_mul(r_er, r_me),
            rat_add(rat_mul(r_er, r_at), rat_mul(r_rt, rat_sub(r_me, r_ea))),
        ),
    ensures
        forall|s: SpecRat| #[trigger]
            rat_wf(s) && rat_le(r_smin, s) && rat_le(s, r_smax) ==> rat_le(
                rat_min(r_me, rat_add(rat_mul(r_er, s), r_ea)),
                rat_add(r_at, rat_mul(r_rt, s)),
            ),
{
    assert forall|s: SpecRat| #[trigger]
        rat_wf(s) && rat_le(r_smin, s) && rat_le(s, r_smax) implies rat_le(
        rat_min(r_me, rat_add(rat_mul(r_er, s), r_ea)),
        rat_add(r_at, rat_mul(r_rt, s)),
    ) by {
        lemma_concave_3pt_at_s(r_smin, r_smax, s, r_er, r_ea, r_me, r_at, r_rt);
    }
}

fn certify_check_endpoint(
    s_pt: CoreDy,
    e_rel: CoreDy,
    e_abs: CoreDy,
    max_e: CoreDy,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(lin_up) => rat_le(
                rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_pt)), dy_to_rat(e_abs)),
                dy_to_rat(lin_up),
            ) && rat_le(
                rat_min(
                    dy_to_rat(max_e),
                    rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_pt)), dy_to_rat(e_abs)),
                ),
                rat_add(dy_to_rat(abs_tol), rat_mul(dy_to_rat(rel_tol), dy_to_rat(s_pt))),
            ),
            None => true,
        },
{
    let prod_up = match dy_mul_up(e_rel, s_pt) {
        Some(v) => v,
        None => return None,
    };
    let lin_up = match dy_add_up(prod_up, e_abs) {
        Some(v) => v,
        None => return None,
    };
    let lhs = dy_min(max_e, lin_up);
    let tol_prod = match dy_mul_down(rel_tol, s_pt) {
        Some(v) => v,
        None => return None,
    };
    let rhs = match dy_add_down(abs_tol, tol_prod) {
        Some(v) => v,
        None => return None,
    };
    if !dy_le(lhs, rhs) {
        return None;
    }
    proof {
        lemma_certify_endpoint_lift(
            s_pt,
            e_rel,
            e_abs,
            max_e,
            abs_tol,
            rel_tol,
            prod_up,
            lin_up,
            lhs,
            tol_prod,
            rhs,
        );
    }
    Some(lin_up)
}

fn certify_check_kink(
    s_min: CoreDy,
    lin_hi_up: CoreDy,
    e_rel: CoreDy,
    e_abs: CoreDy,
    max_e: CoreDy,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
) -> (ok: bool)
    requires
        rel_tol.m >= 0,
    ensures
        ok ==> ((rat_lt(rat_zero(), dy_to_rat(e_rel)) && rat_lt(dy_to_rat(e_abs), dy_to_rat(max_e))
            && rat_lt(
            rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_min)), dy_to_rat(e_abs)),
            dy_to_rat(max_e),
        ) && rat_lt(dy_to_rat(max_e), dy_to_rat(lin_hi_up))) ==> rat_le(
            rat_mul(dy_to_rat(e_rel), dy_to_rat(max_e)),
            rat_add(
                rat_mul(dy_to_rat(e_rel), dy_to_rat(abs_tol)),
                rat_mul(dy_to_rat(rel_tol), rat_sub(dy_to_rat(max_e), dy_to_rat(e_abs))),
            ),
        )),
{
    let z = core_dy_zero();
    let check_kink = if dy_lt(z, e_rel) && dy_lt(e_abs, max_e) {
        let prod_lo_dn = match dy_mul_down(e_rel, s_min) {
            Some(v) => v,
            None => return false,
        };
        let lin_lo_dn = match dy_add_down(prod_lo_dn, e_abs) {
            Some(v) => v,
            None => return false,
        };
        proof {
            lemma_rat_wf_ops(dy_to_rat(e_rel), dy_to_rat(s_min));
            lemma_rat_wf_ops(dy_to_rat(prod_lo_dn), dy_to_rat(e_abs));
            lemma_rat_wf_ops(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_min)), dy_to_rat(e_abs));
            lemma_rat_add_le_compat(
                dy_to_rat(prod_lo_dn),
                rat_mul(dy_to_rat(e_rel), dy_to_rat(s_min)),
                dy_to_rat(e_abs),
                dy_to_rat(e_abs),
            );
            lemma_rat_le_trans(
                dy_to_rat(lin_lo_dn),
                rat_add(dy_to_rat(prod_lo_dn), dy_to_rat(e_abs)),
                rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_min)), dy_to_rat(e_abs)),
            );
            if rat_lt(
                rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_min)), dy_to_rat(e_abs)),
                dy_to_rat(max_e),
            ) {
                if rat_le(dy_to_rat(max_e), dy_to_rat(lin_lo_dn)) {
                    lemma_rat_le_trans(
                        dy_to_rat(max_e),
                        dy_to_rat(lin_lo_dn),
                        rat_add(rat_mul(dy_to_rat(e_rel), dy_to_rat(s_min)), dy_to_rat(e_abs)),
                    );
                    assert(false);
                }
            }
        }
        dy_lt(lin_lo_dn, max_e) && dy_lt(max_e, lin_hi_up)
    } else {
        false
    };
    if !check_kink {
        return true;
    }
    let kink_lhs = match dy_mul_up(e_rel, max_e) {
        Some(v) => v,
        None => return false,
    };
    let t1 = match dy_mul_down(e_rel, abs_tol) {
        Some(v) => v,
        None => return false,
    };
    let gap = match dy_sub_down(max_e, e_abs) {
        Some(v) => v,
        None => return false,
    };
    let t2 = match dy_mul_down(rel_tol, gap) {
        Some(v) => v,
        None => return false,
    };
    let kink_rhs = match dy_add_down(t1, t2) {
        Some(v) => v,
        None => return false,
    };
    if !dy_le(kink_lhs, kink_rhs) {
        return false;
    }
    proof {
        lemma_certify_kink_lift(
            e_rel,
            e_abs,
            max_e,
            abs_tol,
            rel_tol,
            kink_lhs,
            t1,
            gap,
            t2,
            kink_rhs,
        );
    }
    true
}

/// Three-point sufficient check for a concave piecewise-linear bound:
/// `forall s in [s_min, s_max]: min(max_e, e_rel * s + e_abs) <= abs_tol + rel_tol * s`.
/// A false result can also reflect rounding or arithmetic limits, not a violated bound.
pub fn certify_affine_bound(
    s_min: CoreDy,
    s_max: CoreDy,
    e_rel: CoreDy,
    e_abs: CoreDy,
    max_e: CoreDy,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
) -> (ok: bool)
    ensures
        ok ==> forall|s: SpecRat| #[trigger]
            rat_wf(s) && rat_le(dy_to_rat(s_min), s) && rat_le(s, dy_to_rat(s_max)) ==> rat_le(
                rat_min(dy_to_rat(max_e), rat_add(rat_mul(dy_to_rat(e_rel), s), dy_to_rat(e_abs))),
                rat_add(dy_to_rat(abs_tol), rat_mul(dy_to_rat(rel_tol), s)),
            ),
{
    if s_min.m < 0 || s_max.m < 0 || e_rel.m < 0 || e_abs.m < 0 || max_e.m < 0 || abs_tol.m < 0
        || rel_tol.m < 0 || !dy_le(s_min, s_max) {
        return false;
    }
    if certify_check_endpoint(s_min, e_rel, e_abs, max_e, abs_tol, rel_tol).is_none() {
        return false;
    }
    let lin_hi_up = match certify_check_endpoint(s_max, e_rel, e_abs, max_e, abs_tol, rel_tol) {
        Some(v) => v,
        None => return false,
    };
    if !certify_check_kink(s_min, lin_hi_up, e_rel, e_abs, max_e, abs_tol, rel_tol) {
        return false;
    }
    proof {
        lemma_dy_nonneg_iff(s_min);
        lemma_dy_nonneg_iff(s_max);
        lemma_dy_nonneg_iff(e_rel);
        lemma_dy_nonneg_iff(e_abs);
        lemma_dy_nonneg_iff(max_e);
        lemma_dy_nonneg_iff(abs_tol);
        lemma_dy_nonneg_iff(rel_tol);
        let r_smin = dy_to_rat(s_min);
        let r_smax = dy_to_rat(s_max);
        let r_er = dy_to_rat(e_rel);
        let r_ea = dy_to_rat(e_abs);
        let r_me = dy_to_rat(max_e);
        let r_at = dy_to_rat(abs_tol);
        let r_rt = dy_to_rat(rel_tol);
        if rat_lt(rat_zero(), r_er) && rat_lt(r_ea, r_me) && rat_lt(
            rat_add(rat_mul(r_er, r_smin), r_ea),
            r_me,
        ) && rat_lt(r_me, rat_add(rat_mul(r_er, r_smax), r_ea)) {
            lemma_rat_wf_ops(r_er, r_smax);
            lemma_rat_wf_ops(rat_mul(r_er, r_smax), r_ea);
            if rat_le(dy_to_rat(lin_hi_up), r_me) {
                lemma_rat_le_trans(
                    rat_add(rat_mul(r_er, r_smax), r_ea),
                    dy_to_rat(lin_hi_up),
                    r_me,
                );
                assert(false);
            }
        }
        lemma_certify_finalize(r_smin, r_smax, r_er, r_ea, r_me, r_at, r_rt);
    }
    true
}

} // verus!
