//! Idempotent `min`/`max` transfer combinator (`err_minmax`) via pointwise relative nonexpansiveness.
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

proof fn lemma_minmax_f_monotone(r: SpecRat, alpha: SpecRat, t1: SpecRat, t2: SpecRat)
    requires
        rat_wf(r),
        rat_wf(alpha),
        rat_wf(t1),
        rat_wf(t2),
        rat_le(rat_zero(), r),
        rat_le(r, rat_one()),
        rat_le(t1, t2),
    ensures
        rat_le(
            rat_add(t1, rat_add(rat_mul(r, rat_abs(t1)), alpha)),
            rat_add(t2, rat_add(rat_mul(r, rat_abs(t2)), alpha)),
        ),
        rat_le(
            rat_sub(t1, rat_add(rat_mul(r, rat_abs(t1)), alpha)),
            rat_sub(t2, rat_add(rat_mul(r, rat_abs(t2)), alpha)),
        ),
{
    lemma_rat_f_lo_hi_monotone(r, t1, t2);
    let m1 = rat_mul(r, rat_abs(t1));
    let m2 = rat_mul(r, rat_abs(t2));
    // Upper: `t1 + (m1 + alpha) == (t1 + m1) + alpha <= (t2 + m2) + alpha == t2 + (m2 + alpha)`.
    lemma_rat_add_le_compat(rat_add(t1, m1), rat_add(t2, m2), alpha, alpha);
    lemma_rat_add_assoc(t1, m1, alpha);
    lemma_rat_add_assoc(t2, m2, alpha);
    lemma_rat_eq_le_congr(
        rat_add(rat_add(t1, m1), alpha),
        rat_add(t1, rat_add(m1, alpha)),
        rat_add(rat_add(t2, m2), alpha),
        rat_add(t2, rat_add(m2, alpha)),
    );
    // Lower: `t1 - (m1 + alpha) == (t1 - m1) - alpha <= (t2 - m2) - alpha == t2 - (m2 + alpha)`.
    lemma_rat_sub_le_compat(rat_sub(t1, m1), rat_sub(t2, m2), alpha, alpha);
    lemma_rat_sub_as_add_neg(rat_sub(t1, m1), alpha);
    lemma_rat_sub_as_add_neg(rat_sub(t2, m2), alpha);
    lemma_rat_add_sub_comm(t1, m1, rat_neg(alpha));
    lemma_rat_add_sub_comm(t2, m2, rat_neg(alpha));
    lemma_rat_neg_props(alpha, alpha);
    lemma_rat_add_congr(m1, m1, rat_neg(rat_neg(alpha)), alpha);
    lemma_rat_add_congr(m2, m2, rat_neg(rat_neg(alpha)), alpha);
    lemma_rat_sub_congr(t1, t1, rat_add(m1, rat_neg(rat_neg(alpha))), rat_add(m1, alpha));
    lemma_rat_sub_congr(t2, t2, rat_add(m2, rat_neg(rat_neg(alpha))), rat_add(m2, alpha));
    lemma_rat_eq_trans(
        rat_sub(rat_sub(t1, m1), alpha),
        rat_add(rat_sub(t1, m1), rat_neg(alpha)),
        rat_sub(t1, rat_add(m1, rat_neg(rat_neg(alpha)))),
    );
    lemma_rat_eq_trans(
        rat_sub(rat_sub(t1, m1), alpha),
        rat_sub(t1, rat_add(m1, rat_neg(rat_neg(alpha)))),
        rat_sub(t1, rat_add(m1, alpha)),
    );
    lemma_rat_eq_trans(
        rat_sub(rat_sub(t2, m2), alpha),
        rat_add(rat_sub(t2, m2), rat_neg(alpha)),
        rat_sub(t2, rat_add(m2, rat_neg(rat_neg(alpha)))),
    );
    lemma_rat_eq_trans(
        rat_sub(rat_sub(t2, m2), alpha),
        rat_sub(t2, rat_add(m2, rat_neg(rat_neg(alpha)))),
        rat_sub(t2, rat_add(m2, alpha)),
    );
    lemma_rat_eq_le_congr(
        rat_sub(rat_sub(t1, m1), alpha),
        rat_sub(t1, rat_add(m1, alpha)),
        rat_sub(rat_sub(t2, m2), alpha),
        rat_sub(t2, rat_add(m2, alpha)),
    );
}

/// Pointwise relative nonexpansiveness of `min` and `max` for `0 <= r <= 1`.
proof fn lemma_minmax_rel_nonexpansive(
    ha: SpecRat,
    xa: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    r: SpecRat,
    alpha: SpecRat,
    is_max: bool,
)
    requires
        rat_wf(ha),
        rat_wf(xa),
        rat_wf(hb),
        rat_wf(xb),
        rat_wf(r),
        rat_wf(alpha),
        rat_le(rat_zero(), r),
        rat_le(r, rat_one()),
        rat_le(rat_zero(), alpha),
        rat_le(rat_abs(rat_sub(ha, xa)), rat_add(rat_mul(r, rat_abs(xa)), alpha)),
        rat_le(rat_abs(rat_sub(hb, xb)), rat_add(rat_mul(r, rat_abs(xb)), alpha)),
    ensures
        ({
            let h = if is_max {
                rat_max(ha, hb)
            } else {
                rat_min(ha, hb)
            };
            let x = if is_max {
                rat_max(xa, xb)
            } else {
                rat_min(xa, xb)
            };
            rat_le(rat_abs(rat_sub(h, x)), rat_add(rat_mul(r, rat_abs(x)), alpha))
        }),
{
    let h = if is_max {
        rat_max(ha, hb)
    } else {
        rat_min(ha, hb)
    };
    let x = if is_max {
        rat_max(xa, xb)
    } else {
        rat_min(xa, xb)
    };
    let band_a = rat_add(rat_mul(r, rat_abs(xa)), alpha);
    let band_b = rat_add(rat_mul(r, rat_abs(xb)), alpha);
    let band_x = rat_add(rat_mul(r, rat_abs(x)), alpha);
    let f_hi_a = rat_add(xa, band_a);
    let f_lo_a = rat_sub(xa, band_a);
    let f_hi_b = rat_add(xb, band_b);
    let f_lo_b = rat_sub(xb, band_b);
    lemma_rat_abs_le_band_iff(ha, xa, band_a);
    lemma_rat_abs_le_band_iff(hb, xb, band_b);
    lemma_rat_order_props(xa, xb);
    lemma_rat_max_min_props(ha, hb);

    if is_max {
        if rat_le(xa, xb) {
            lemma_minmax_f_monotone(r, alpha, xa, xb);
            lemma_rat_le_trans(f_lo_b, hb, h);
            lemma_rat_le_trans(ha, f_hi_a, f_hi_b);
        } else {
            lemma_minmax_f_monotone(r, alpha, xb, xa);
            lemma_rat_le_trans(f_lo_a, ha, h);
            lemma_rat_le_trans(hb, f_hi_b, f_hi_a);
        }
    } else {
        if rat_le(xa, xb) {
            lemma_minmax_f_monotone(r, alpha, xa, xb);
            lemma_rat_le_trans(h, ha, f_hi_a);
            lemma_rat_le_trans(f_lo_a, f_lo_b, hb);
        } else {
            lemma_minmax_f_monotone(r, alpha, xb, xa);
            lemma_rat_le_trans(h, hb, f_hi_b);
            lemma_rat_le_trans(f_lo_b, f_lo_a, ha);
        }
    }
    lemma_rat_abs_le_band_iff(h, x, band_x);
}

proof fn lemma_minmax_zero_rel_nonexpansive(
    ha: SpecRat,
    xa: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    bound: SpecRat,
    is_max: bool,
)
    requires
        rat_wf(ha),
        rat_wf(xa),
        rat_wf(hb),
        rat_wf(xb),
        rat_wf(bound),
        rat_le(rat_zero(), bound),
        rat_le(rat_abs(rat_sub(ha, xa)), bound),
        rat_le(rat_abs(rat_sub(hb, xb)), bound),
    ensures
        ({
            let h = if is_max {
                rat_max(ha, hb)
            } else {
                rat_min(ha, hb)
            };
            let x = if is_max {
                rat_max(xa, xb)
            } else {
                rat_min(xa, xb)
            };
            rat_le(rat_abs(rat_sub(h, x)), bound)
        }),
{
    let h = if is_max {
        rat_max(ha, hb)
    } else {
        rat_min(ha, hb)
    };
    let x = if is_max {
        rat_max(xa, xb)
    } else {
        rat_min(xa, xb)
    };
    lemma_rat_from_int_order(0, 1);
    lemma_rat_mul_one_zero(rat_abs(xa));
    lemma_rat_mul_one_zero(rat_abs(xb));
    lemma_rat_mul_one_zero(rat_abs(x));
    lemma_rat_add_zero(bound);
    lemma_rat_eq_sym(rat_mul(rat_zero(), rat_abs(xa)), rat_zero());
    lemma_rat_eq_sym(rat_mul(rat_zero(), rat_abs(xb)), rat_zero());
    lemma_rat_add_congr(rat_zero(), rat_mul(rat_zero(), rat_abs(xa)), bound, bound);
    lemma_rat_add_congr(rat_zero(), rat_mul(rat_zero(), rat_abs(xb)), bound, bound);
    lemma_rat_add_congr(rat_mul(rat_zero(), rat_abs(x)), rat_zero(), bound, bound);
    lemma_rat_eq_sym(rat_add(rat_zero(), bound), bound);
    lemma_rat_eq_trans(
        bound,
        rat_add(rat_zero(), bound),
        rat_add(rat_mul(rat_zero(), rat_abs(xa)), bound),
    );
    lemma_rat_eq_trans(
        bound,
        rat_add(rat_zero(), bound),
        rat_add(rat_mul(rat_zero(), rat_abs(xb)), bound),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(rat_zero(), rat_abs(x)), bound),
        rat_add(rat_zero(), bound),
        bound,
    );
    lemma_rat_eq_le_congr(
        rat_abs(rat_sub(ha, xa)),
        rat_abs(rat_sub(ha, xa)),
        bound,
        rat_add(rat_mul(rat_zero(), rat_abs(xa)), bound),
    );
    lemma_rat_eq_le_congr(
        rat_abs(rat_sub(hb, xb)),
        rat_abs(rat_sub(hb, xb)),
        bound,
        rat_add(rat_mul(rat_zero(), rat_abs(xb)), bound),
    );
    lemma_minmax_rel_nonexpansive(ha, xa, hb, xb, rat_zero(), bound, is_max);
    lemma_rat_eq_le_congr(
        rat_abs(rat_sub(h, x)),
        rat_abs(rat_sub(h, x)),
        rat_add(rat_mul(rat_zero(), rat_abs(x)), bound),
        bound,
    );
}

proof fn lemma_minmax_excess_reduce(
    mr: SpecRat,
    ma_e: SpecRat,
    mi: SpecRat,
    r_out: SpecRat,
    a_out: SpecRat,
    t: SpecRat,
)
    requires
        rat_wf(mr),
        rat_wf(ma_e),
        rat_wf(mi),
        rat_wf(r_out),
        rat_wf(a_out),
        rat_wf(t),
        !rat_le(mr, rat_one()),
        rat_le(rat_zero(), t),
        rat_le(t, mi),
        rat_eq(r_out, rat_one()),
        rat_le(rat_add(ma_e, rat_mul(rat_sub(mr, rat_one()), mi)), a_out),
    ensures
        rat_le(rat_add(rat_mul(mr, t), ma_e), rat_add(rat_mul(r_out, t), a_out)),
{
    lemma_rat_order_props(mr, rat_one());
    let diff_r = rat_sub(mr, rat_one());
    lemma_rat_sub_le_compat(rat_one(), mr, rat_one(), rat_one());
    lemma_rat_sub_self_zero(rat_one());
    lemma_rat_eq_le_congr(rat_zero(), rat_sub(rat_one(), rat_one()), diff_r, diff_r);
    lemma_rat_mul_le_nonneg(diff_r, t, mi);

    // `mr * t + ma_e == 1 * t + (ma_e + diff_r * t)`.
    lemma_rat_sub_add_cancel(mr, rat_one());
    lemma_rat_add_comm(diff_r, rat_one());
    lemma_rat_eq_trans(rat_add(rat_one(), diff_r), rat_add(diff_r, rat_one()), mr);
    lemma_rat_eq_sym(rat_add(rat_one(), diff_r), mr);
    lemma_rat_mul_congr(mr, rat_add(rat_one(), diff_r), t, t);
    lemma_rat_mul_distrib_add_right(rat_one(), diff_r, t);
    lemma_rat_eq_trans(
        rat_mul(mr, t),
        rat_mul(rat_add(rat_one(), diff_r), t),
        rat_add(rat_mul(rat_one(), t), rat_mul(diff_r, t)),
    );
    lemma_rat_add_congr(
        rat_mul(mr, t),
        rat_add(rat_mul(rat_one(), t), rat_mul(diff_r, t)),
        ma_e,
        ma_e,
    );
    lemma_rat_add_assoc(rat_mul(rat_one(), t), rat_mul(diff_r, t), ma_e);
    lemma_rat_add_comm(rat_mul(diff_r, t), ma_e);
    lemma_rat_add_congr(
        rat_mul(rat_one(), t),
        rat_mul(rat_one(), t),
        rat_add(rat_mul(diff_r, t), ma_e),
        rat_add(ma_e, rat_mul(diff_r, t)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(mr, t), ma_e),
        rat_add(rat_add(rat_mul(rat_one(), t), rat_mul(diff_r, t)), ma_e),
        rat_add(rat_mul(rat_one(), t), rat_add(rat_mul(diff_r, t), ma_e)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(mr, t), ma_e),
        rat_add(rat_mul(rat_one(), t), rat_add(rat_mul(diff_r, t), ma_e)),
        rat_add(rat_mul(rat_one(), t), rat_add(ma_e, rat_mul(diff_r, t))),
    );

    lemma_rat_add_le_compat(ma_e, ma_e, rat_mul(diff_r, t), rat_mul(diff_r, mi));
    lemma_rat_le_trans(
        rat_add(ma_e, rat_mul(diff_r, t)),
        rat_add(ma_e, rat_mul(diff_r, mi)),
        a_out,
    );
    lemma_rat_mul_le_nonneg(t, rat_one(), r_out);
    lemma_rat_add_le_compat(
        rat_mul(rat_one(), t),
        rat_mul(r_out, t),
        rat_add(ma_e, rat_mul(diff_r, t)),
        a_out,
    );
    lemma_rat_le_trans(
        rat_add(rat_mul(mr, t), ma_e),
        rat_add(rat_mul(rat_one(), t), rat_add(ma_e, rat_mul(diff_r, t))),
        rat_add(rat_mul(r_out, t), a_out),
    );
}

fn minmax_compute_eff_abs(max_r_ex: CoreDy, max_a_ex: CoreDy, m_in: CoreDy) -> (res: Option<CoreDy>)
    requires
        !rat_le(dy_to_rat(max_r_ex), rat_one()),
        rat_le(rat_zero(), dy_to_rat(max_a_ex)),
        rat_le(rat_zero(), dy_to_rat(m_in)),
    ensures
        match res {
            Some(eff_abs) => rat_le(rat_zero(), dy_to_rat(eff_abs)) && rat_le(
                rat_add(
                    dy_to_rat(max_a_ex),
                    rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
                ),
                dy_to_rat(eff_abs),
            ),
            None => true,
        },
{
    let one = core_dy_one();
    let r_excess = match dy_sub_up(max_r_ex, one) {
        Some(v) => v,
        None => return None,
    };
    let excess_mul = match dy_mul_up(r_excess, m_in) {
        Some(v) => v,
        None => return None,
    };
    let eff_abs = match dy_add_up(max_a_ex, excess_mul) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_order_props(dy_to_rat(max_r_ex), rat_one());
        lemma_rat_sub_le_compat(rat_one(), dy_to_rat(max_r_ex), rat_one(), rat_one());
        lemma_rat_sub_self_zero(rat_one());
        lemma_rat_eq_le_congr(
            rat_zero(),
            rat_sub(rat_one(), rat_one()),
            rat_sub(dy_to_rat(max_r_ex), rat_one()),
            rat_sub(dy_to_rat(max_r_ex), rat_one()),
        );
        lemma_rat_mul_le_compat_nonneg(
            rat_zero(),
            rat_sub(dy_to_rat(max_r_ex), rat_one()),
            rat_zero(),
            dy_to_rat(m_in),
        );
        lemma_rat_mul_le_nonneg(
            dy_to_rat(m_in),
            rat_sub(dy_to_rat(max_r_ex), rat_one()),
            dy_to_rat(r_excess),
        );
        lemma_rat_le_trans(
            rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            rat_mul(dy_to_rat(r_excess), dy_to_rat(m_in)),
            dy_to_rat(excess_mul),
        );
        lemma_rat_le_trans(
            rat_zero(),
            rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            dy_to_rat(excess_mul),
        );
        lemma_rat_add_le_compat(rat_zero(), dy_to_rat(max_a_ex), rat_zero(), dy_to_rat(excess_mul));
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(
            rat_zero(),
            rat_add(rat_zero(), rat_zero()),
            rat_add(dy_to_rat(max_a_ex), dy_to_rat(excess_mul)),
        );
        lemma_rat_le_trans(
            rat_zero(),
            rat_add(dy_to_rat(max_a_ex), dy_to_rat(excess_mul)),
            dy_to_rat(eff_abs),
        );
        lemma_rat_add_le_compat(
            dy_to_rat(max_a_ex),
            dy_to_rat(max_a_ex),
            rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            dy_to_rat(excess_mul),
        );
        lemma_rat_le_trans(
            rat_add(
                dy_to_rat(max_a_ex),
                rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            ),
            rat_add(dy_to_rat(max_a_ex), dy_to_rat(excess_mul)),
            dy_to_rat(eff_abs),
        );
    }
    Some(eff_abs)
}

proof fn lemma_err_minmax_mag_bound(
    ha: SpecRat,
    xa: SpecRat,
    ma: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
    a_mr: SpecRat,
    a_ma: SpecRat,
    b_mr: SpecRat,
    b_ma: SpecRat,
    out_mr: SpecRat,
    out_ma: SpecRat,
    is_max: bool,
)
    requires
        rat_wf(ha),
        rat_wf(xa),
        rat_wf(ma),
        rat_wf(hb),
        rat_wf(xb),
        rat_wf(mb),
        rat_wf(a_mr),
        rat_wf(a_ma),
        rat_wf(b_mr),
        rat_wf(b_ma),
        rat_wf(out_mr),
        rat_wf(out_ma),
        rat_le(rat_zero(), a_mr),
        rat_le(rat_zero(), b_mr),
        rat_le(rat_abs(xa), ma),
        rat_le(rat_abs(xb), mb),
        rat_le(rat_abs(rat_sub(ha, xa)), rat_add(rat_mul(a_mr, ma), a_ma)),
        rat_le(rat_abs(rat_sub(hb, xb)), rat_add(rat_mul(b_mr, mb), b_ma)),
        rat_eq(out_mr, rat_max(a_mr, b_mr)),
        rat_eq(out_ma, rat_max(a_ma, b_ma)),
    ensures
        ({
            let h = if is_max {
                rat_max(ha, hb)
            } else {
                rat_min(ha, hb)
            };
            let x = if is_max {
                rat_max(xa, xb)
            } else {
                rat_min(xa, xb)
            };
            rat_le(rat_abs(rat_sub(h, x)), rat_add(rat_mul(out_mr, rat_max(ma, mb)), out_ma))
        }),
{
    let m = rat_max(ma, mb);
    let bound_mag = rat_add(rat_mul(out_mr, m), out_ma);
    lemma_rat_max_min_props(ma, mb);
    lemma_rat_abs_props(xa, ma);
    lemma_rat_abs_props(xb, mb);
    lemma_rat_abs_props(rat_sub(ha, xa), bound_mag);
    lemma_rat_le_trans(rat_zero(), rat_abs(xa), ma);
    lemma_rat_le_trans(rat_zero(), rat_abs(xb), mb);
    lemma_rat_le_trans(rat_zero(), ma, m);
    lemma_rat_max_min_props(a_mr, b_mr);
    lemma_rat_max_min_props(a_ma, b_ma);
    lemma_rat_le_trans(rat_zero(), a_mr, rat_max(a_mr, b_mr));
    lemma_rat_eq_le_congr(rat_zero(), rat_zero(), rat_max(a_mr, b_mr), out_mr);
    lemma_rat_le_trans(a_mr, rat_max(a_mr, b_mr), out_mr);
    lemma_rat_le_trans(b_mr, rat_max(a_mr, b_mr), out_mr);
    lemma_rat_le_trans(a_ma, rat_max(a_ma, b_ma), out_ma);
    lemma_rat_le_trans(b_ma, rat_max(a_ma, b_ma), out_ma);
    lemma_rat_mul_le_compat_nonneg(a_mr, out_mr, ma, m);
    lemma_rat_mul_le_compat_nonneg(b_mr, out_mr, mb, m);
    lemma_rat_add_le_compat(rat_mul(a_mr, ma), rat_mul(out_mr, m), a_ma, out_ma);
    lemma_rat_add_le_compat(rat_mul(b_mr, mb), rat_mul(out_mr, m), b_ma, out_ma);
    lemma_rat_le_trans(rat_abs(rat_sub(ha, xa)), rat_add(rat_mul(a_mr, ma), a_ma), bound_mag);
    lemma_rat_le_trans(rat_abs(rat_sub(hb, xb)), rat_add(rat_mul(b_mr, mb), b_ma), bound_mag);
    lemma_rat_le_trans(rat_zero(), rat_abs(rat_sub(ha, xa)), bound_mag);
    lemma_minmax_zero_rel_nonexpansive(ha, xa, hb, xb, bound_mag, is_max);
}

proof fn lemma_err_minmax_exact_bound(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    is_max: bool,
    max_r_ex: CoreDy,
    max_a_ex: CoreDy,
    a_imax: CoreDy,
    b_imax: CoreDy,
    m_in: CoreDy,
    ha: SpecRat,
    xa: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
)
    requires
        rat_wf(ha),
        rat_wf(xa),
        rat_wf(hb),
        rat_wf(xb),
        a.exact_rel.m >= 0,
        a.exact_abs.m >= 0,
        b.exact_rel.m >= 0,
        b.exact_abs.m >= 0,
        rat_le(dy_to_rat(a.ideal_lo), xa),
        rat_le(xa, dy_to_rat(a.ideal_hi)),
        rat_le(dy_to_rat(b.ideal_lo), xb),
        rat_le(xb, dy_to_rat(b.ideal_hi)),
        rat_le(
            rat_abs(rat_sub(ha, xa)),
            rat_add(rat_mul(dy_to_rat(a.exact_rel), rat_abs(xa)), dy_to_rat(a.exact_abs)),
        ),
        rat_le(
            rat_abs(rat_sub(hb, xb)),
            rat_add(rat_mul(dy_to_rat(b.exact_rel), rat_abs(xb)), dy_to_rat(b.exact_abs)),
        ),
        rat_eq(dy_to_rat(max_r_ex), rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel))),
        rat_eq(dy_to_rat(max_a_ex), rat_max(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs))),
        rat_eq(
            dy_to_rat(a_imax),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
        ),
        rat_eq(
            dy_to_rat(b_imax),
            rat_max(rat_abs(dy_to_rat(b.ideal_lo)), rat_abs(dy_to_rat(b.ideal_hi))),
        ),
        rat_eq(dy_to_rat(m_in), rat_max(dy_to_rat(a_imax), dy_to_rat(b_imax))),
        rat_le(rat_zero(), dy_to_rat(unnorm.exact_rel)),
        rat_le(dy_to_rat(unnorm.exact_rel), rat_one()),
        rat_le(rat_zero(), dy_to_rat(unnorm.exact_abs)),
        rat_le(dy_to_rat(max_r_ex), rat_one()) ==> (unnorm.exact_rel == max_r_ex && unnorm.exact_abs
            == max_a_ex),
        !rat_le(dy_to_rat(max_r_ex), rat_one()) ==> (rat_eq(dy_to_rat(unnorm.exact_rel), rat_one())
            && rat_le(
            rat_add(
                dy_to_rat(max_a_ex),
                rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            ),
            dy_to_rat(unnorm.exact_abs),
        )),
    ensures
        ({
            let h = if is_max {
                rat_max(ha, hb)
            } else {
                rat_min(ha, hb)
            };
            let x = if is_max {
                rat_max(xa, xb)
            } else {
                rat_min(xa, xb)
            };
            rat_le(
                rat_abs(rat_sub(h, x)),
                rat_add(
                    rat_mul(dy_to_rat(unnorm.exact_rel), rat_abs(x)),
                    dy_to_rat(unnorm.exact_abs),
                ),
            )
        }),
{
    lemma_rat_abs_props(xa, xb);
    lemma_rat_abs_props(xb, xa);
    lemma_rat_max_min_props(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel));
    lemma_rat_max_min_props(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs));
    lemma_rat_le_trans(
        dy_to_rat(a.exact_rel),
        rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
        dy_to_rat(max_r_ex),
    );
    lemma_rat_le_trans(
        dy_to_rat(b.exact_rel),
        rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
        dy_to_rat(max_r_ex),
    );
    lemma_rat_le_trans(
        dy_to_rat(a.exact_abs),
        rat_max(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
        dy_to_rat(max_a_ex),
    );
    lemma_rat_le_trans(
        dy_to_rat(b.exact_abs),
        rat_max(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
        dy_to_rat(max_a_ex),
    );
    lemma_affine_err_monotone(
        rat_abs(rat_sub(ha, xa)),
        rat_abs(xa),
        dy_to_rat(a.exact_rel),
        dy_to_rat(a.exact_abs),
        dy_to_rat(max_r_ex),
        dy_to_rat(max_a_ex),
    );
    lemma_affine_err_monotone(
        rat_abs(rat_sub(hb, xb)),
        rat_abs(xb),
        dy_to_rat(b.exact_rel),
        dy_to_rat(b.exact_abs),
        dy_to_rat(max_r_ex),
        dy_to_rat(max_a_ex),
    );
    if !rat_le(dy_to_rat(max_r_ex), rat_one()) {
        lemma_range_abs_max_bounds_x(a.ideal_lo, a.ideal_hi, xa);
        lemma_range_abs_max_bounds_x(b.ideal_lo, b.ideal_hi, xb);
        lemma_rat_max_min_props(dy_to_rat(a_imax), dy_to_rat(b_imax));
        lemma_rat_eq_le_congr(
            rat_abs(xa),
            rat_abs(xa),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
            dy_to_rat(a_imax),
        );
        lemma_rat_eq_le_congr(
            rat_abs(xb),
            rat_abs(xb),
            rat_max(rat_abs(dy_to_rat(b.ideal_lo)), rat_abs(dy_to_rat(b.ideal_hi))),
            dy_to_rat(b_imax),
        );
        lemma_rat_eq_le_congr(
            dy_to_rat(a_imax),
            dy_to_rat(a_imax),
            rat_max(dy_to_rat(a_imax), dy_to_rat(b_imax)),
            dy_to_rat(m_in),
        );
        lemma_rat_eq_le_congr(
            dy_to_rat(b_imax),
            dy_to_rat(b_imax),
            rat_max(dy_to_rat(a_imax), dy_to_rat(b_imax)),
            dy_to_rat(m_in),
        );
        lemma_rat_le_trans(rat_abs(xa), dy_to_rat(a_imax), dy_to_rat(m_in));
        lemma_rat_le_trans(rat_abs(xb), dy_to_rat(b_imax), dy_to_rat(m_in));
        lemma_minmax_excess_reduce(
            dy_to_rat(max_r_ex),
            dy_to_rat(max_a_ex),
            dy_to_rat(m_in),
            dy_to_rat(unnorm.exact_rel),
            dy_to_rat(unnorm.exact_abs),
            rat_abs(xa),
        );
        lemma_minmax_excess_reduce(
            dy_to_rat(max_r_ex),
            dy_to_rat(max_a_ex),
            dy_to_rat(m_in),
            dy_to_rat(unnorm.exact_rel),
            dy_to_rat(unnorm.exact_abs),
            rat_abs(xb),
        );
        lemma_rat_le_trans(
            rat_abs(rat_sub(ha, xa)),
            rat_add(rat_mul(dy_to_rat(max_r_ex), rat_abs(xa)), dy_to_rat(max_a_ex)),
            rat_add(rat_mul(dy_to_rat(unnorm.exact_rel), rat_abs(xa)), dy_to_rat(unnorm.exact_abs)),
        );
        lemma_rat_le_trans(
            rat_abs(rat_sub(hb, xb)),
            rat_add(rat_mul(dy_to_rat(max_r_ex), rat_abs(xb)), dy_to_rat(max_a_ex)),
            rat_add(rat_mul(dy_to_rat(unnorm.exact_rel), rat_abs(xb)), dy_to_rat(unnorm.exact_abs)),
        );
    }
    lemma_minmax_rel_nonexpansive(
        ha,
        xa,
        hb,
        xb,
        dy_to_rat(unnorm.exact_rel),
        dy_to_rat(unnorm.exact_abs),
        is_max,
    );
}

proof fn lemma_err_minmax_range_and_maxe(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    is_max: bool,
    ha: SpecRat,
    xa: SpecRat,
    ma: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
)
    requires
        env_sound(a, ha, xa, ma),
        env_sound(b, hb, xb, mb),
        is_max ==> (rat_eq(
            dy_to_rat(unnorm.ideal_lo),
            rat_max(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        ) && rat_eq(
            dy_to_rat(unnorm.ideal_hi),
            rat_max(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        )),
        !is_max ==> (rat_eq(
            dy_to_rat(unnorm.ideal_lo),
            rat_min(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        ) && rat_eq(
            dy_to_rat(unnorm.ideal_hi),
            rat_min(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        )),
        rat_eq(dy_to_rat(unnorm.mag_lo), rat_max(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo))),
        rat_eq(dy_to_rat(unnorm.mag_hi), rat_max(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi))),
        rat_eq(
            dy_to_rat(unnorm.max_abs_err),
            rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        ),
    ensures
        ({
            let h = if is_max {
                rat_max(ha, hb)
            } else {
                rat_min(ha, hb)
            };
            let x = if is_max {
                rat_max(xa, xb)
            } else {
                rat_min(xa, xb)
            };
            let m = rat_max(ma, mb);
            rat_le(dy_to_rat(unnorm.ideal_lo), x) && rat_le(x, dy_to_rat(unnorm.ideal_hi))
                && rat_le(dy_to_rat(unnorm.mag_lo), m) && rat_le(m, dy_to_rat(unnorm.mag_hi))
                && rat_le(rat_abs(x), m) && rat_le(
                rat_abs(rat_sub(h, x)),
                dy_to_rat(unnorm.max_abs_err),
            )
        }),
{
    let x = if is_max {
        rat_max(xa, xb)
    } else {
        rat_min(xa, xb)
    };
    let m = rat_max(ma, mb);
    lemma_rat_max_min_props(xa, xb);
    lemma_rat_max_min_props(ma, mb);

    if is_max {
        lemma_rat_le_trans(dy_to_rat(a.ideal_lo), xa, x);
        lemma_rat_le_trans(dy_to_rat(b.ideal_lo), xb, x);
        lemma_rat_eq_le_congr(
            dy_to_rat(unnorm.ideal_lo),
            rat_max(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
            x,
            x,
        );
        lemma_rat_max_min_props(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi));
        lemma_rat_le_trans(
            xa,
            dy_to_rat(a.ideal_hi),
            rat_max(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        );
        lemma_rat_le_trans(
            xb,
            dy_to_rat(b.ideal_hi),
            rat_max(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        );
        lemma_rat_eq_le_congr(
            x,
            x,
            rat_max(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
            dy_to_rat(unnorm.ideal_hi),
        );
    } else {
        lemma_rat_max_min_props(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo));
        lemma_rat_le_trans(
            rat_min(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
            dy_to_rat(a.ideal_lo),
            xa,
        );
        lemma_rat_le_trans(
            rat_min(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
            dy_to_rat(b.ideal_lo),
            xb,
        );
        lemma_rat_eq_le_congr(
            dy_to_rat(unnorm.ideal_lo),
            rat_min(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
            x,
            x,
        );
        lemma_rat_le_trans(x, xa, dy_to_rat(a.ideal_hi));
        lemma_rat_le_trans(x, xb, dy_to_rat(b.ideal_hi));
        lemma_rat_eq_le_congr(
            x,
            x,
            rat_min(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
            dy_to_rat(unnorm.ideal_hi),
        );
    }
    lemma_rat_le_trans(dy_to_rat(a.mag_lo), ma, m);
    lemma_rat_le_trans(dy_to_rat(b.mag_lo), mb, m);
    lemma_rat_eq_le_congr(
        dy_to_rat(unnorm.mag_lo),
        rat_max(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo)),
        m,
        m,
    );
    lemma_rat_max_min_props(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi));
    lemma_rat_le_trans(ma, dy_to_rat(a.mag_hi), rat_max(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)));
    lemma_rat_le_trans(mb, dy_to_rat(b.mag_hi), rat_max(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)));
    lemma_rat_eq_le_congr(
        m,
        m,
        rat_max(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)),
        dy_to_rat(unnorm.mag_hi),
    );
    lemma_rat_le_trans(rat_abs(xa), ma, m);
    lemma_rat_le_trans(rat_abs(xb), mb, m);

    let bound_maxe = dy_to_rat(unnorm.max_abs_err);
    lemma_rat_max_min_props(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err));
    lemma_rat_abs_props(rat_sub(ha, xa), dy_to_rat(a.max_abs_err));
    lemma_rat_le_trans(rat_zero(), rat_abs(rat_sub(ha, xa)), dy_to_rat(a.max_abs_err));
    lemma_rat_le_trans(
        rat_zero(),
        dy_to_rat(a.max_abs_err),
        rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
    );
    lemma_rat_eq_le_congr(
        rat_zero(),
        rat_zero(),
        rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        bound_maxe,
    );
    lemma_rat_eq_le_congr(
        dy_to_rat(a.max_abs_err),
        dy_to_rat(a.max_abs_err),
        rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        bound_maxe,
    );
    lemma_rat_eq_le_congr(
        dy_to_rat(b.max_abs_err),
        dy_to_rat(b.max_abs_err),
        rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        bound_maxe,
    );
    lemma_rat_le_trans(rat_abs(rat_sub(ha, xa)), dy_to_rat(a.max_abs_err), bound_maxe);
    lemma_rat_le_trans(rat_abs(rat_sub(hb, xb)), dy_to_rat(b.max_abs_err), bound_maxe);
    lemma_minmax_zero_rel_nonexpansive(ha, xa, hb, xb, bound_maxe, is_max);
}

proof fn lemma_err_minmax_sound_at(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    is_max: bool,
    max_r_ex: CoreDy,
    max_a_ex: CoreDy,
    a_imax: CoreDy,
    b_imax: CoreDy,
    m_in: CoreDy,
    ha: SpecRat,
    xa: SpecRat,
    ma: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
)
    requires
        a.exact_rel.m >= 0,
        a.exact_abs.m >= 0,
        b.exact_rel.m >= 0,
        b.exact_abs.m >= 0,
        a.mag_rel.m >= 0,
        b.mag_rel.m >= 0,
        env_sound(a, ha, xa, ma),
        env_sound(b, hb, xb, mb),
        rat_eq(dy_to_rat(max_r_ex), rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel))),
        rat_eq(dy_to_rat(max_a_ex), rat_max(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs))),
        rat_eq(
            dy_to_rat(a_imax),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
        ),
        rat_eq(
            dy_to_rat(b_imax),
            rat_max(rat_abs(dy_to_rat(b.ideal_lo)), rat_abs(dy_to_rat(b.ideal_hi))),
        ),
        rat_eq(dy_to_rat(m_in), rat_max(dy_to_rat(a_imax), dy_to_rat(b_imax))),
        is_max ==> (rat_eq(
            dy_to_rat(unnorm.ideal_lo),
            rat_max(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        ) && rat_eq(
            dy_to_rat(unnorm.ideal_hi),
            rat_max(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        )),
        !is_max ==> (rat_eq(
            dy_to_rat(unnorm.ideal_lo),
            rat_min(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        ) && rat_eq(
            dy_to_rat(unnorm.ideal_hi),
            rat_min(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        )),
        rat_le(rat_zero(), dy_to_rat(unnorm.exact_rel)),
        rat_le(dy_to_rat(unnorm.exact_rel), rat_one()),
        rat_le(rat_zero(), dy_to_rat(unnorm.exact_abs)),
        rat_le(dy_to_rat(max_r_ex), rat_one()) ==> (unnorm.exact_rel == max_r_ex && unnorm.exact_abs
            == max_a_ex),
        !rat_le(dy_to_rat(max_r_ex), rat_one()) ==> (rat_eq(dy_to_rat(unnorm.exact_rel), rat_one())
            && rat_le(
            rat_add(
                dy_to_rat(max_a_ex),
                rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            ),
            dy_to_rat(unnorm.exact_abs),
        )),
        rat_eq(dy_to_rat(unnorm.mag_lo), rat_max(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo))),
        rat_eq(dy_to_rat(unnorm.mag_hi), rat_max(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi))),
        rat_eq(dy_to_rat(unnorm.mag_rel), rat_max(dy_to_rat(a.mag_rel), dy_to_rat(b.mag_rel))),
        rat_eq(dy_to_rat(unnorm.mag_abs), rat_max(dy_to_rat(a.mag_abs), dy_to_rat(b.mag_abs))),
        rat_eq(
            dy_to_rat(unnorm.max_abs_err),
            rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        ),
    ensures
        env_sound(
            unnorm,
            if is_max {
                rat_max(ha, hb)
            } else {
                rat_min(ha, hb)
            },
            if is_max {
                rat_max(xa, xb)
            } else {
                rat_min(xa, xb)
            },
            rat_max(ma, mb),
        ),
{
    lemma_dy_nonneg_iff(a.mag_rel);
    lemma_dy_nonneg_iff(b.mag_rel);
    lemma_err_minmax_range_and_maxe(a, b, unnorm, is_max, ha, xa, ma, hb, xb, mb);
    lemma_err_minmax_mag_bound(
        ha,
        xa,
        ma,
        hb,
        xb,
        mb,
        dy_to_rat(a.mag_rel),
        dy_to_rat(a.mag_abs),
        dy_to_rat(b.mag_rel),
        dy_to_rat(b.mag_abs),
        dy_to_rat(unnorm.mag_rel),
        dy_to_rat(unnorm.mag_abs),
        is_max,
    );
    lemma_err_minmax_exact_bound(
        a,
        b,
        unnorm,
        is_max,
        max_r_ex,
        max_a_ex,
        a_imax,
        b_imax,
        m_in,
        ha,
        xa,
        hb,
        xb,
    );
}

proof fn lemma_err_minmax_finalize(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    is_max: bool,
    max_r_ex: CoreDy,
    max_a_ex: CoreDy,
    a_imax: CoreDy,
    b_imax: CoreDy,
    m_in: CoreDy,
)
    requires
        a.exact_rel.m >= 0,
        a.exact_abs.m >= 0,
        b.exact_rel.m >= 0,
        b.exact_abs.m >= 0,
        a.mag_rel.m >= 0,
        b.mag_rel.m >= 0,
        rat_eq(dy_to_rat(max_r_ex), rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel))),
        rat_eq(dy_to_rat(max_a_ex), rat_max(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs))),
        rat_eq(
            dy_to_rat(a_imax),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
        ),
        rat_eq(
            dy_to_rat(b_imax),
            rat_max(rat_abs(dy_to_rat(b.ideal_lo)), rat_abs(dy_to_rat(b.ideal_hi))),
        ),
        rat_eq(dy_to_rat(m_in), rat_max(dy_to_rat(a_imax), dy_to_rat(b_imax))),
        is_max ==> (rat_eq(
            dy_to_rat(unnorm.ideal_lo),
            rat_max(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        ) && rat_eq(
            dy_to_rat(unnorm.ideal_hi),
            rat_max(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        )),
        !is_max ==> (rat_eq(
            dy_to_rat(unnorm.ideal_lo),
            rat_min(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        ) && rat_eq(
            dy_to_rat(unnorm.ideal_hi),
            rat_min(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        )),
        rat_le(rat_zero(), dy_to_rat(unnorm.exact_rel)),
        rat_le(dy_to_rat(unnorm.exact_rel), rat_one()),
        rat_le(rat_zero(), dy_to_rat(unnorm.exact_abs)),
        rat_le(dy_to_rat(max_r_ex), rat_one()) ==> (unnorm.exact_rel == max_r_ex && unnorm.exact_abs
            == max_a_ex),
        !rat_le(dy_to_rat(max_r_ex), rat_one()) ==> (rat_eq(dy_to_rat(unnorm.exact_rel), rat_one())
            && rat_le(
            rat_add(
                dy_to_rat(max_a_ex),
                rat_mul(rat_sub(dy_to_rat(max_r_ex), rat_one()), dy_to_rat(m_in)),
            ),
            dy_to_rat(unnorm.exact_abs),
        )),
        rat_eq(dy_to_rat(unnorm.mag_lo), rat_max(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo))),
        rat_eq(dy_to_rat(unnorm.mag_hi), rat_max(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi))),
        rat_eq(dy_to_rat(unnorm.mag_rel), rat_max(dy_to_rat(a.mag_rel), dy_to_rat(b.mag_rel))),
        rat_eq(dy_to_rat(unnorm.mag_abs), rat_max(dy_to_rat(a.mag_abs), dy_to_rat(b.mag_abs))),
        rat_eq(
            dy_to_rat(unnorm.max_abs_err),
            rat_max(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        ),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat|
         #[trigger]
            env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) ==> env_sound(
                out,
                if is_max {
                    rat_max(ha, hb)
                } else {
                    rat_min(ha, hb)
                },
                if is_max {
                    rat_max(xa, xb)
                } else {
                    rat_min(xa, xb)
                },
                rat_max(ma, mb),
            ),
{
    assert forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat|
     #[trigger]
        env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) implies env_sound(
        out,
        if is_max {
            rat_max(ha, hb)
        } else {
            rat_min(ha, hb)
        },
        if is_max {
            rat_max(xa, xb)
        } else {
            rat_min(xa, xb)
        },
        rat_max(ma, mb),
    ) by {
        lemma_err_minmax_sound_at(
            a,
            b,
            unnorm,
            is_max,
            max_r_ex,
            max_a_ex,
            a_imax,
            b_imax,
            m_in,
            ha,
            xa,
            ma,
            hb,
            xb,
            mb,
        );
    }
}

/// Idempotent `min`/`max` transfer using the pointwise relative nonexpansiveness theorem (`r <= 1`).
/// Fails closed to `None` when any input error coefficient is negative.
pub fn err_minmax(a: CoreErrorEnvelope, b: CoreErrorEnvelope, is_max: bool) -> (res: Option<
    CoreErrorEnvelope,
>)
    ensures
        match res {
            Some(out) => env_wf(out) && (forall|
                ha: SpecRat,
                xa: SpecRat,
                ma: SpecRat,
                hb: SpecRat,
                xb: SpecRat,
                mb: SpecRat,
            | #[trigger]
                env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) ==> env_sound(
                    out,
                    if is_max {
                        rat_max(ha, hb)
                    } else {
                        rat_min(ha, hb)
                    },
                    if is_max {
                        rat_max(xa, xb)
                    } else {
                        rat_min(xa, xb)
                    },
                    rat_max(ma, mb),
                )),
            None => true,
        },
{
    if a.exact_rel.m < 0 || a.exact_abs.m < 0 || b.exact_rel.m < 0 || b.exact_abs.m < 0
        || a.mag_rel.m < 0 || b.mag_rel.m < 0 {
        return None;
    }
    let one = core_dy_one();
    let ideal_lo = if is_max {
        dy_max(a.ideal_lo, b.ideal_lo)
    } else {
        dy_min(a.ideal_lo, b.ideal_lo)
    };
    let ideal_hi = if is_max {
        dy_max(a.ideal_hi, b.ideal_hi)
    } else {
        dy_min(a.ideal_hi, b.ideal_hi)
    };
    let max_r_ex = dy_max(a.exact_rel, b.exact_rel);
    let max_a_ex = dy_max(a.exact_abs, b.exact_abs);
    let a_imax = match dy_range_abs_max(a.ideal_lo, a.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let b_imax = match dy_range_abs_max(b.ideal_lo, b.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let m_in = dy_max(a_imax, b_imax);
    proof {
        lemma_dy_nonneg_iff(a.exact_rel);
        lemma_dy_nonneg_iff(a.exact_abs);
        lemma_dy_nonneg_iff(a_imax);
        lemma_rat_le_trans(rat_zero(), dy_to_rat(a.exact_rel), dy_to_rat(max_r_ex));
        lemma_rat_le_trans(rat_zero(), dy_to_rat(a.exact_abs), dy_to_rat(max_a_ex));
        lemma_rat_le_trans(rat_zero(), dy_to_rat(a_imax), dy_to_rat(m_in));
        lemma_rat_from_int_order(0, 1);
    }
    let exact_rel = if dy_le(max_r_ex, one) {
        max_r_ex
    } else {
        one
    };
    let exact_abs = if dy_le(max_r_ex, one) {
        max_a_ex
    } else {
        match minmax_compute_eff_abs(max_r_ex, max_a_ex, m_in) {
            Some(v) => v,
            None => return None,
        }
    };
    let mag_rel = dy_max(a.mag_rel, b.mag_rel);
    let mag_abs = dy_max(a.mag_abs, b.mag_abs);
    let max_abs_err = dy_max(a.max_abs_err, b.max_abs_err);
    let unnorm = CoreErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo: dy_max(a.mag_lo, b.mag_lo),
        mag_hi: dy_max(a.mag_hi, b.mag_hi),
        exact_rel,
        exact_abs,
        mag_rel,
        mag_abs,
        max_abs_err,
    };
    let out = match core_env_tighten(unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_err_minmax_finalize(
            a,
            b,
            unnorm,
            out,
            is_max,
            max_r_ex,
            max_a_ex,
            a_imax,
            b_imax,
            m_in,
        );
    }
    Some(out)
}

} // verus!
