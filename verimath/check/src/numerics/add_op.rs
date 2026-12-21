//! Unrounded addition combinator (`err_add_unrounded`) with bounded cancellation.
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

proof fn lemma_add_cancel_identity_le(ra: SpecRat, rb: SpecRat, axa: SpecRat, axb: SpecRat)
    requires
        rat_wf(ra),
        rat_wf(rb),
        rat_wf(axa),
        rat_wf(axb),
    ensures
        rat_eq(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_add(rat_mul(rb, rat_sub(axb, axa)), rat_mul(rat_add(ra, rb), axa)),
        ),
{
    let d_ba = rat_sub(axb, axa);
    lemma_rat_mul_distrib_sub_left(rb, axb, axa);
    lemma_rat_mul_distrib_add_right(ra, rb, axa);
    lemma_rat_add_comm(rat_mul(ra, axa), rat_mul(rb, axa));
    lemma_rat_eq_trans(
        rat_mul(rat_add(ra, rb), axa),
        rat_add(rat_mul(ra, axa), rat_mul(rb, axa)),
        rat_add(rat_mul(rb, axa), rat_mul(ra, axa)),
    );
    lemma_rat_add_congr(
        rat_mul(rb, d_ba),
        rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)),
        rat_mul(rat_add(ra, rb), axa),
        rat_add(rat_mul(rb, axa), rat_mul(ra, axa)),
    );
    lemma_rat_add_assoc(
        rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)),
        rat_mul(rb, axa),
        rat_mul(ra, axa),
    );
    lemma_rat_eq_sym(
        rat_add(
            rat_add(rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)), rat_mul(rb, axa)),
            rat_mul(ra, axa),
        ),
        rat_add(
            rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)),
            rat_add(rat_mul(rb, axa), rat_mul(ra, axa)),
        ),
    );
    lemma_rat_sub_add_cancel(rat_mul(rb, axb), rat_mul(rb, axa));
    lemma_rat_add_congr(
        rat_add(rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)), rat_mul(rb, axa)),
        rat_mul(rb, axb),
        rat_mul(ra, axa),
        rat_mul(ra, axa),
    );
    lemma_rat_add_comm(rat_mul(rb, axb), rat_mul(ra, axa));
    lemma_rat_eq_trans(
        rat_add(rat_mul(rb, d_ba), rat_mul(rat_add(ra, rb), axa)),
        rat_add(
            rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)),
            rat_add(rat_mul(rb, axa), rat_mul(ra, axa)),
        ),
        rat_add(
            rat_add(rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)), rat_mul(rb, axa)),
            rat_mul(ra, axa),
        ),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(rb, d_ba), rat_mul(rat_add(ra, rb), axa)),
        rat_add(
            rat_add(rat_sub(rat_mul(rb, axb), rat_mul(rb, axa)), rat_mul(rb, axa)),
            rat_mul(ra, axa),
        ),
        rat_add(rat_mul(rb, axb), rat_mul(ra, axa)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(rb, d_ba), rat_mul(rat_add(ra, rb), axa)),
        rat_add(rat_mul(rb, axb), rat_mul(ra, axa)),
        rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
    );
    lemma_rat_eq_sym(
        rat_add(rat_mul(rb, d_ba), rat_mul(rat_add(ra, rb), axa)),
        rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
    );
}

proof fn lemma_add_cancel_identity_ge(ra: SpecRat, rb: SpecRat, axa: SpecRat, axb: SpecRat)
    requires
        rat_wf(ra),
        rat_wf(rb),
        rat_wf(axa),
        rat_wf(axb),
    ensures
        rat_eq(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_add(rat_mul(ra, rat_sub(axa, axb)), rat_mul(rat_add(ra, rb), axb)),
        ),
{
    let d_ab = rat_sub(axa, axb);
    lemma_rat_mul_distrib_sub_left(ra, axa, axb);
    lemma_rat_mul_distrib_add_right(ra, rb, axb);
    lemma_rat_add_congr(
        rat_mul(ra, d_ab),
        rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)),
        rat_mul(rat_add(ra, rb), axb),
        rat_add(rat_mul(ra, axb), rat_mul(rb, axb)),
    );
    lemma_rat_add_assoc(
        rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)),
        rat_mul(ra, axb),
        rat_mul(rb, axb),
    );
    lemma_rat_eq_sym(
        rat_add(
            rat_add(rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)), rat_mul(ra, axb)),
            rat_mul(rb, axb),
        ),
        rat_add(
            rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)),
            rat_add(rat_mul(ra, axb), rat_mul(rb, axb)),
        ),
    );
    lemma_rat_sub_add_cancel(rat_mul(ra, axa), rat_mul(ra, axb));
    lemma_rat_add_congr(
        rat_add(rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)), rat_mul(ra, axb)),
        rat_mul(ra, axa),
        rat_mul(rb, axb),
        rat_mul(rb, axb),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(ra, d_ab), rat_mul(rat_add(ra, rb), axb)),
        rat_add(
            rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)),
            rat_add(rat_mul(ra, axb), rat_mul(rb, axb)),
        ),
        rat_add(
            rat_add(rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)), rat_mul(ra, axb)),
            rat_mul(rb, axb),
        ),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(ra, d_ab), rat_mul(rat_add(ra, rb), axb)),
        rat_add(
            rat_add(rat_sub(rat_mul(ra, axa), rat_mul(ra, axb)), rat_mul(ra, axb)),
            rat_mul(rb, axb),
        ),
        rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
    );
    lemma_rat_eq_sym(
        rat_add(rat_mul(ra, d_ab), rat_mul(rat_add(ra, rb), axb)),
        rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
    );
}

/// Bounded-cancellation theorem for unrounded addition `xa + xb`.
proof fn lemma_bounded_cancellation_add(
    xa: SpecRat,
    xb: SpecRat,
    ra: SpecRat,
    rb: SpecRat,
    a_pos: SpecRat,
    a_neg: SpecRat,
    b_pos: SpecRat,
    b_neg: SpecRat,
    c_cancel: SpecRat,
)
    requires
        rat_wf(xa),
        rat_wf(xb),
        rat_wf(ra),
        rat_wf(rb),
        rat_wf(a_pos),
        rat_wf(a_neg),
        rat_wf(b_pos),
        rat_wf(b_neg),
        rat_wf(c_cancel),
        rat_le(rat_zero(), ra),
        rat_le(rat_zero(), rb),
        rat_le(rat_zero(), a_pos),
        rat_le(rat_zero(), a_neg),
        rat_le(rat_zero(), b_pos),
        rat_le(rat_zero(), b_neg),
        rat_le(xa, a_pos),
        rat_le(rat_neg(xa), a_neg),
        rat_le(xb, b_pos),
        rat_le(rat_neg(xb), b_neg),
        rat_le(rat_min(a_pos, b_neg), c_cancel),
        rat_le(rat_min(a_neg, b_pos), c_cancel),
    ensures
        rat_le(
            rat_add(rat_mul(ra, rat_abs(xa)), rat_mul(rb, rat_abs(xb))),
            rat_add(
                rat_mul(rat_max(ra, rb), rat_abs(rat_add(xa, xb))),
                rat_mul(rat_add(ra, rb), c_cancel),
            ),
        ),
{
    let r = rat_max(ra, rb);
    let axa = rat_abs(xa);
    let axb = rat_abs(xb);
    let as_sum = rat_abs(rat_add(xa, xb));
    lemma_rat_max_min_props(ra, rb);
    lemma_rat_max_min_props(a_pos, b_neg);
    lemma_rat_max_min_props(a_neg, b_pos);
    lemma_rat_order_props(rat_zero(), xa);
    lemma_rat_order_props(rat_zero(), xb);
    lemma_rat_abs_props(xa, axa);
    lemma_rat_abs_props(xb, axb);
    lemma_rat_abs_props(rat_add(xa, xb), as_sum);
    lemma_rat_add_le_compat(rat_zero(), ra, rat_zero(), rb);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(ra, rb));
    if rat_le(a_pos, b_neg) {
        lemma_rat_le_trans(rat_zero(), a_pos, c_cancel);
    } else {
        lemma_rat_le_trans(rat_zero(), b_neg, c_cancel);
    }

    if (rat_le(rat_zero(), xa) && rat_le(rat_zero(), xb)) || (rat_le(xa, rat_zero()) && rat_le(
        xb,
        rat_zero(),
    )) {
        lemma_rat_abs_add_same_sign(xa, xb);
        lemma_rat_eq_sym(as_sum, rat_add(axa, axb));
        lemma_rat_mul_le_nonneg(axa, ra, r);
        lemma_rat_mul_le_nonneg(axb, rb, r);
        lemma_rat_add_le_compat(
            rat_mul(ra, axa),
            rat_mul(r, axa),
            rat_mul(rb, axb),
            rat_mul(r, axb),
        );
        lemma_rat_mul_distrib_add_left(r, axa, axb);
        lemma_rat_eq_sym(rat_mul(r, rat_add(axa, axb)), rat_add(rat_mul(r, axa), rat_mul(r, axb)));
        lemma_rat_le_trans(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_add(rat_mul(r, axa), rat_mul(r, axb)),
            rat_mul(r, rat_add(axa, axb)),
        );
        lemma_rat_mul_le_nonneg(r, rat_add(axa, axb), as_sum);
        lemma_rat_le_trans(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_mul(r, rat_add(axa, axb)),
            rat_mul(r, as_sum),
        );
        lemma_rat_mul_le_compat_nonneg(rat_zero(), rat_add(ra, rb), rat_zero(), c_cancel);
        lemma_rat_add_le_compat(
            rat_mul(r, as_sum),
            rat_mul(r, as_sum),
            rat_zero(),
            rat_mul(rat_add(ra, rb), c_cancel),
        );
        lemma_rat_add_zero(rat_mul(r, as_sum));
        lemma_rat_le_trans(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_mul(r, as_sum),
            rat_add(rat_mul(r, as_sum), rat_zero()),
        );
        lemma_rat_le_trans(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_add(rat_mul(r, as_sum), rat_zero()),
            rat_add(rat_mul(r, as_sum), rat_mul(rat_add(ra, rb), c_cancel)),
        );
    } else {
        let c_act = rat_min(axa, axb);
        lemma_rat_max_min_props(axa, axb);
        lemma_rat_abs_sign(xa);
        lemma_rat_abs_sign(xb);
        if rat_le(rat_zero(), xa) {
            lemma_rat_eq_le_congr(axa, xa, a_pos, a_pos);
            lemma_rat_eq_le_congr(axb, rat_neg(xb), b_neg, b_neg);
            if rat_le(a_pos, b_neg) {
                lemma_rat_le_trans(c_act, axa, a_pos);
                lemma_rat_le_trans(c_act, a_pos, c_cancel);
            } else {
                lemma_rat_le_trans(c_act, axb, b_neg);
                lemma_rat_le_trans(c_act, b_neg, c_cancel);
            }
        } else {
            lemma_rat_eq_le_congr(axa, rat_neg(xa), a_neg, a_neg);
            lemma_rat_eq_le_congr(axb, xb, b_pos, b_pos);
            if rat_le(a_neg, b_pos) {
                lemma_rat_le_trans(c_act, axa, a_neg);
                lemma_rat_le_trans(c_act, a_neg, c_cancel);
            } else {
                lemma_rat_le_trans(c_act, axb, b_pos);
                lemma_rat_le_trans(c_act, b_pos, c_cancel);
            }
        }
        lemma_rat_abs_add_opp_sign(xa, xb);
        lemma_rat_order_props(axa, axb);
        if rat_le(axa, axb) {
            let d_ba = rat_sub(axb, axa);
            lemma_rat_eq_sym(as_sum, d_ba);
            lemma_add_cancel_identity_le(ra, rb, axa, axb);
            lemma_rat_mul_congr(rb, rb, d_ba, as_sum);
            lemma_rat_mul_le_nonneg(as_sum, rb, r);
            lemma_rat_le_trans(rat_mul(rb, d_ba), rat_mul(rb, as_sum), rat_mul(r, as_sum));
            lemma_rat_add_le_compat(
                rat_mul(rb, d_ba),
                rat_mul(r, as_sum),
                rat_mul(rat_add(ra, rb), axa),
                rat_mul(rat_add(ra, rb), axa),
            );
            lemma_rat_le_trans(
                rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
                rat_add(rat_mul(rb, d_ba), rat_mul(rat_add(ra, rb), axa)),
                rat_add(rat_mul(r, as_sum), rat_mul(rat_add(ra, rb), c_act)),
            );
        } else {
            let d_ab = rat_sub(axa, axb);
            lemma_rat_eq_sym(as_sum, d_ab);
            lemma_add_cancel_identity_ge(ra, rb, axa, axb);
            lemma_rat_mul_congr(ra, ra, d_ab, as_sum);
            lemma_rat_mul_le_nonneg(as_sum, ra, r);
            lemma_rat_le_trans(rat_mul(ra, d_ab), rat_mul(ra, as_sum), rat_mul(r, as_sum));
            lemma_rat_add_le_compat(
                rat_mul(ra, d_ab),
                rat_mul(r, as_sum),
                rat_mul(rat_add(ra, rb), axb),
                rat_mul(rat_add(ra, rb), axb),
            );
            lemma_rat_le_trans(
                rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
                rat_add(rat_mul(ra, d_ab), rat_mul(rat_add(ra, rb), axb)),
                rat_add(rat_mul(r, as_sum), rat_mul(rat_add(ra, rb), c_act)),
            );
        }
        lemma_rat_mul_le_nonneg(rat_add(ra, rb), c_act, c_cancel);
        lemma_rat_add_le_compat(
            rat_mul(r, as_sum),
            rat_mul(r, as_sum),
            rat_mul(rat_add(ra, rb), c_act),
            rat_mul(rat_add(ra, rb), c_cancel),
        );
        lemma_rat_le_trans(
            rat_add(rat_mul(ra, axa), rat_mul(rb, axb)),
            rat_add(rat_mul(r, as_sum), rat_mul(rat_add(ra, rb), c_act)),
            rat_add(rat_mul(r, as_sum), rat_mul(rat_add(ra, rb), c_cancel)),
        );
    }
}

pub open spec fn add_cancel_bound_spec(a: CoreErrorEnvelope, b: CoreErrorEnvelope) -> SpecRat {
    let a_pos = rat_max(dy_to_rat(a.ideal_hi), rat_zero());
    let a_neg = rat_max(rat_neg(dy_to_rat(a.ideal_lo)), rat_zero());
    let b_pos = rat_max(dy_to_rat(b.ideal_hi), rat_zero());
    let b_neg = rat_max(rat_neg(dy_to_rat(b.ideal_lo)), rat_zero());
    rat_max(rat_min(a_pos, b_neg), rat_min(a_neg, b_pos))
}

fn add_compute_c_cancel(a: CoreErrorEnvelope, b: CoreErrorEnvelope) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(c) => rat_le(rat_zero(), dy_to_rat(c)) && rat_le(
                add_cancel_bound_spec(a, b),
                dy_to_rat(c),
            ),
            None => true,
        },
{
    let z = core_dy_zero();
    let a_pos = dy_max(a.ideal_hi, z);
    let a_lo_neg = match dy_neg(a.ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let a_neg = dy_max(a_lo_neg, z);
    let b_pos = dy_max(b.ideal_hi, z);
    let b_lo_neg = match dy_neg(b.ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let b_neg = dy_max(b_lo_neg, z);
    let c1 = dy_min(a_pos, b_neg);
    let c2 = dy_min(a_neg, b_pos);
    let c = dy_max(c1, c2);
    proof {
        let ap_s = rat_max(dy_to_rat(a.ideal_hi), rat_zero());
        let an_s = rat_max(rat_neg(dy_to_rat(a.ideal_lo)), rat_zero());
        let bp_s = rat_max(dy_to_rat(b.ideal_hi), rat_zero());
        let bn_s = rat_max(rat_neg(dy_to_rat(b.ideal_lo)), rat_zero());
        lemma_rat_max_min_props(dy_to_rat(a.ideal_hi), rat_zero());
        lemma_rat_max_min_props(rat_neg(dy_to_rat(a.ideal_lo)), rat_zero());
        lemma_rat_max_min_props(dy_to_rat(b.ideal_hi), rat_zero());
        lemma_rat_max_min_props(rat_neg(dy_to_rat(b.ideal_lo)), rat_zero());
        lemma_rat_eq_le_congr(
            dy_to_rat(a_lo_neg),
            rat_neg(dy_to_rat(a.ideal_lo)),
            dy_to_rat(a_neg),
            dy_to_rat(a_neg),
        );
        lemma_rat_eq_le_congr(
            dy_to_rat(b_lo_neg),
            rat_neg(dy_to_rat(b.ideal_lo)),
            dy_to_rat(b_neg),
            dy_to_rat(b_neg),
        );
        lemma_rat_max_min_props(ap_s, bn_s);
        lemma_rat_max_min_props(an_s, bp_s);
        lemma_rat_max_min_props(dy_to_rat(a_pos), dy_to_rat(b_neg));
        lemma_rat_max_min_props(dy_to_rat(a_neg), dy_to_rat(b_pos));
        // `ap_s <= a_pos`, `an_s <= a_neg`, `bp_s <= b_pos`, `bn_s <= b_neg`.
        lemma_rat_le_trans(rat_min(ap_s, bn_s), ap_s, dy_to_rat(a_pos));
        lemma_rat_le_trans(rat_min(ap_s, bn_s), bn_s, dy_to_rat(b_neg));
        lemma_rat_le_trans(rat_min(ap_s, bn_s), dy_to_rat(c1), dy_to_rat(c));
        lemma_rat_le_trans(rat_min(an_s, bp_s), an_s, dy_to_rat(a_neg));
        lemma_rat_le_trans(rat_min(an_s, bp_s), bp_s, dy_to_rat(b_pos));
        lemma_rat_le_trans(rat_min(an_s, bp_s), dy_to_rat(c2), dy_to_rat(c));
        if rat_le(dy_to_rat(a_pos), dy_to_rat(b_neg)) {
            lemma_rat_le_trans(rat_zero(), dy_to_rat(a_pos), dy_to_rat(c1));
        } else {
            lemma_rat_le_trans(rat_zero(), dy_to_rat(b_neg), dy_to_rat(c1));
        }
        lemma_rat_le_trans(rat_zero(), dy_to_rat(c1), dy_to_rat(c));
    }
    Some(c)
}

fn add_compute_exact_abs(a: CoreErrorEnvelope, b: CoreErrorEnvelope) -> (res: Option<CoreDy>)
    requires
        a.exact_rel.m >= 0,
        b.exact_rel.m >= 0,
    ensures
        match res {
            Some(exact_abs) => rat_le(
                rat_add(
                    rat_add(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
                    rat_mul(
                        rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
                        add_cancel_bound_spec(a, b),
                    ),
                ),
                dy_to_rat(exact_abs),
            ),
            None => true,
        },
{
    let c_cancel = match add_compute_c_cancel(a, b) {
        Some(v) => v,
        None => return None,
    };
    let er_sum = match dy_add_up(a.exact_rel, b.exact_rel) {
        Some(v) => v,
        None => return None,
    };
    let cancel_term = match dy_mul_up(er_sum, c_cancel) {
        Some(v) => v,
        None => return None,
    };
    let ea_sum = match dy_add_up(a.exact_abs, b.exact_abs) {
        Some(v) => v,
        None => return None,
    };
    let exact_abs = match dy_add_up(ea_sum, cancel_term) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(a.exact_rel);
        lemma_dy_nonneg_iff(b.exact_rel);
        let er_exact = rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel));
        let ea_exact = rat_add(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs));
        let cb = add_cancel_bound_spec(a, b);
        lemma_rat_add_le_compat(
            rat_zero(),
            dy_to_rat(a.exact_rel),
            rat_zero(),
            dy_to_rat(b.exact_rel),
        );
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), er_exact);
        lemma_rat_mul_le_nonneg(er_exact, cb, dy_to_rat(c_cancel));
        lemma_rat_mul_le_nonneg(dy_to_rat(c_cancel), er_exact, dy_to_rat(er_sum));
        lemma_rat_le_trans(
            rat_mul(er_exact, cb),
            rat_mul(er_exact, dy_to_rat(c_cancel)),
            rat_mul(dy_to_rat(er_sum), dy_to_rat(c_cancel)),
        );
        lemma_rat_le_trans(
            rat_mul(er_exact, cb),
            rat_mul(dy_to_rat(er_sum), dy_to_rat(c_cancel)),
            dy_to_rat(cancel_term),
        );
        lemma_rat_add_le_compat(
            ea_exact,
            dy_to_rat(ea_sum),
            rat_mul(er_exact, cb),
            dy_to_rat(cancel_term),
        );
        lemma_rat_le_trans(
            rat_add(ea_exact, rat_mul(er_exact, cb)),
            rat_add(dy_to_rat(ea_sum), dy_to_rat(cancel_term)),
            dy_to_rat(exact_abs),
        );
    }
    Some(exact_abs)
}

proof fn lemma_err_add_mag_bound(
    dsum: SpecRat,
    da: SpecRat,
    db: SpecRat,
    ma: SpecRat,
    mb: SpecRat,
    ra: SpecRat,
    aa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    r_out: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dsum),
        rat_wf(da),
        rat_wf(db),
        rat_wf(ma),
        rat_wf(mb),
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(r_out),
        rat_wf(a_out),
        rat_le(rat_zero(), ma),
        rat_le(rat_zero(), mb),
        rat_le(rat_zero(), ra),
        rat_le(rat_zero(), rb),
        rat_le(dsum, rat_add(da, db)),
        rat_le(da, rat_add(rat_mul(ra, ma), aa)),
        rat_le(db, rat_add(rat_mul(rb, mb), ab)),
        rat_eq(r_out, rat_max(ra, rb)),
        rat_le(rat_add(aa, ab), a_out),
    ensures
        rat_le(dsum, rat_add(rat_mul(r_out, rat_add(ma, mb)), a_out)),
{
    let rmag = rat_max(ra, rb);
    lemma_rat_max_min_props(ra, rb);
    lemma_rat_mul_le_nonneg(ma, ra, rmag);
    lemma_rat_mul_le_nonneg(mb, rb, rmag);
    lemma_rat_add_le_compat(rat_mul(ra, ma), rat_mul(rmag, ma), aa, aa);
    lemma_rat_add_le_compat(rat_mul(rb, mb), rat_mul(rmag, mb), ab, ab);
    lemma_rat_le_trans(da, rat_add(rat_mul(ra, ma), aa), rat_add(rat_mul(rmag, ma), aa));
    lemma_rat_le_trans(db, rat_add(rat_mul(rb, mb), ab), rat_add(rat_mul(rmag, mb), ab));
    lemma_rat_add_le_compat(da, rat_add(rat_mul(rmag, ma), aa), db, rat_add(rat_mul(rmag, mb), ab));
    lemma_rat_le_trans(
        dsum,
        rat_add(da, db),
        rat_add(rat_add(rat_mul(rmag, ma), aa), rat_add(rat_mul(rmag, mb), ab)),
    );
    lemma_rat_lin_combine_same_r(rmag, ma, aa, mb, ab);
    lemma_rat_le_trans(
        dsum,
        rat_add(rat_add(rat_mul(rmag, ma), aa), rat_add(rat_mul(rmag, mb), ab)),
        rat_add(rat_mul(rmag, rat_add(ma, mb)), rat_add(aa, ab)),
    );
    lemma_rat_add_le_compat(rat_zero(), ma, rat_zero(), mb);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(ma, mb));
    lemma_affine_err_monotone(dsum, rat_add(ma, mb), rmag, rat_add(aa, ab), r_out, a_out);
}

proof fn lemma_err_add_exact_bound(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    dsum: SpecRat,
    da: SpecRat,
    db: SpecRat,
    xa: SpecRat,
    xb: SpecRat,
)
    requires
        rat_wf(dsum),
        rat_wf(da),
        rat_wf(db),
        rat_wf(xa),
        rat_wf(xb),
        a.exact_rel.m >= 0,
        b.exact_rel.m >= 0,
        rat_le(dy_to_rat(a.ideal_lo), xa),
        rat_le(xa, dy_to_rat(a.ideal_hi)),
        rat_le(dy_to_rat(b.ideal_lo), xb),
        rat_le(xb, dy_to_rat(b.ideal_hi)),
        rat_le(dsum, rat_add(da, db)),
        rat_le(da, rat_add(rat_mul(dy_to_rat(a.exact_rel), rat_abs(xa)), dy_to_rat(a.exact_abs))),
        rat_le(db, rat_add(rat_mul(dy_to_rat(b.exact_rel), rat_abs(xb)), dy_to_rat(b.exact_abs))),
        rat_eq(
            dy_to_rat(unnorm.exact_rel),
            rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
        ),
        rat_le(
            rat_add(
                rat_add(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
                rat_mul(
                    rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
                    add_cancel_bound_spec(a, b),
                ),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
    ensures
        rat_le(
            dsum,
            rat_add(
                rat_mul(dy_to_rat(unnorm.exact_rel), rat_abs(rat_add(xa, xb))),
                dy_to_rat(unnorm.exact_abs),
            ),
        ),
{
    lemma_dy_nonneg_iff(a.exact_rel);
    lemma_dy_nonneg_iff(b.exact_rel);
    let a_pos = rat_max(dy_to_rat(a.ideal_hi), rat_zero());
    let a_neg = rat_max(rat_neg(dy_to_rat(a.ideal_lo)), rat_zero());
    let b_pos = rat_max(dy_to_rat(b.ideal_hi), rat_zero());
    let b_neg = rat_max(rat_neg(dy_to_rat(b.ideal_lo)), rat_zero());
    let cb = add_cancel_bound_spec(a, b);
    lemma_rat_max_min_props(dy_to_rat(a.ideal_hi), rat_zero());
    lemma_rat_max_min_props(rat_neg(dy_to_rat(a.ideal_lo)), rat_zero());
    lemma_rat_max_min_props(dy_to_rat(b.ideal_hi), rat_zero());
    lemma_rat_max_min_props(rat_neg(dy_to_rat(b.ideal_lo)), rat_zero());
    lemma_rat_max_min_props(rat_min(a_pos, b_neg), rat_min(a_neg, b_pos));
    lemma_rat_le_trans(xa, dy_to_rat(a.ideal_hi), a_pos);
    lemma_rat_neg_props(dy_to_rat(a.ideal_lo), xa);
    lemma_rat_le_trans(rat_neg(xa), rat_neg(dy_to_rat(a.ideal_lo)), a_neg);
    lemma_rat_le_trans(xb, dy_to_rat(b.ideal_hi), b_pos);
    lemma_rat_neg_props(dy_to_rat(b.ideal_lo), xb);
    lemma_rat_le_trans(rat_neg(xb), rat_neg(dy_to_rat(b.ideal_lo)), b_neg);
    lemma_bounded_cancellation_add(
        xa,
        xb,
        dy_to_rat(a.exact_rel),
        dy_to_rat(b.exact_rel),
        a_pos,
        a_neg,
        b_pos,
        b_neg,
        cb,
    );

    let rex = rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel));
    let ra_x = rat_mul(dy_to_rat(a.exact_rel), rat_abs(xa));
    let rb_x = rat_mul(dy_to_rat(b.exact_rel), rat_abs(xb));
    let ea_a = dy_to_rat(a.exact_abs);
    let ea_b = dy_to_rat(b.exact_abs);
    let can_exact = rat_mul(rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)), cb);
    lemma_rat_add_le_compat(da, rat_add(ra_x, ea_a), db, rat_add(rb_x, ea_b));
    lemma_rat_le_trans(dsum, rat_add(da, db), rat_add(rat_add(ra_x, ea_a), rat_add(rb_x, ea_b)));
    lemma_rat_add_shuffle4(ra_x, ea_a, rb_x, ea_b);
    lemma_rat_le_trans(
        dsum,
        rat_add(rat_add(ra_x, ea_a), rat_add(rb_x, ea_b)),
        rat_add(rat_add(ra_x, rb_x), rat_add(ea_a, ea_b)),
    );
    lemma_rat_add_le_compat(
        rat_add(ra_x, rb_x),
        rat_add(rat_mul(rex, rat_abs(rat_add(xa, xb))), can_exact),
        rat_add(ea_a, ea_b),
        rat_add(ea_a, ea_b),
    );
    lemma_rat_le_trans(
        dsum,
        rat_add(rat_add(ra_x, rb_x), rat_add(ea_a, ea_b)),
        rat_add(rat_add(rat_mul(rex, rat_abs(rat_add(xa, xb))), can_exact), rat_add(ea_a, ea_b)),
    );
    lemma_rat_add_assoc(rat_mul(rex, rat_abs(rat_add(xa, xb))), can_exact, rat_add(ea_a, ea_b));
    lemma_rat_add_comm(can_exact, rat_add(ea_a, ea_b));
    lemma_rat_le_trans(
        dsum,
        rat_add(rat_add(rat_mul(rex, rat_abs(rat_add(xa, xb))), can_exact), rat_add(ea_a, ea_b)),
        rat_add(rat_mul(rex, rat_abs(rat_add(xa, xb))), rat_add(can_exact, rat_add(ea_a, ea_b))),
    );
    lemma_rat_le_trans(
        rat_add(can_exact, rat_add(ea_a, ea_b)),
        rat_add(rat_add(ea_a, ea_b), can_exact),
        dy_to_rat(unnorm.exact_abs),
    );
    lemma_rat_abs_props(rat_add(xa, xb), rat_abs(rat_add(xa, xb)));
    lemma_affine_err_monotone(
        dsum,
        rat_abs(rat_add(xa, xb)),
        rex,
        rat_add(can_exact, rat_add(ea_a, ea_b)),
        dy_to_rat(unnorm.exact_rel),
        dy_to_rat(unnorm.exact_abs),
    );
}

proof fn lemma_err_add_sound_at(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    ha: SpecRat,
    xa: SpecRat,
    ma: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
)
    requires
        a.exact_rel.m >= 0,
        b.exact_rel.m >= 0,
        a.mag_rel.m >= 0,
        b.mag_rel.m >= 0,
        env_sound(a, ha, xa, ma),
        env_sound(b, hb, xb, mb),
        rat_eq(
            dy_to_rat(unnorm.exact_rel),
            rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
        ),
        rat_le(
            rat_add(
                rat_add(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
                rat_mul(
                    rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
                    add_cancel_bound_spec(a, b),
                ),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
        rat_eq(dy_to_rat(unnorm.mag_rel), rat_max(dy_to_rat(a.mag_rel), dy_to_rat(b.mag_rel))),
        rat_le(rat_add(dy_to_rat(a.mag_abs), dy_to_rat(b.mag_abs)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_add(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
            dy_to_rat(unnorm.max_abs_err),
        ),
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_add(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo))),
        rat_le(rat_add(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)), dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), rat_add(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo))),
        rat_le(rat_add(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)), dy_to_rat(unnorm.mag_hi)),
    ensures
        env_sound(unnorm, rat_add(ha, hb), rat_add(xa, xb), rat_add(ma, mb)),
{
    lemma_dy_nonneg_iff(a.mag_rel);
    lemma_dy_nonneg_iff(b.mag_rel);
    lemma_rat_add_le_compat(dy_to_rat(a.ideal_lo), xa, dy_to_rat(b.ideal_lo), xb);
    lemma_rat_le_trans(
        dy_to_rat(unnorm.ideal_lo),
        rat_add(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
        rat_add(xa, xb),
    );
    lemma_rat_add_le_compat(xa, dy_to_rat(a.ideal_hi), xb, dy_to_rat(b.ideal_hi));
    lemma_rat_le_trans(
        rat_add(xa, xb),
        rat_add(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
        dy_to_rat(unnorm.ideal_hi),
    );
    lemma_rat_add_le_compat(dy_to_rat(a.mag_lo), ma, dy_to_rat(b.mag_lo), mb);
    lemma_rat_le_trans(
        dy_to_rat(unnorm.mag_lo),
        rat_add(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo)),
        rat_add(ma, mb),
    );
    lemma_rat_add_le_compat(ma, dy_to_rat(a.mag_hi), mb, dy_to_rat(b.mag_hi));
    lemma_rat_le_trans(
        rat_add(ma, mb),
        rat_add(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)),
        dy_to_rat(unnorm.mag_hi),
    );
    lemma_rat_abs_triangle(xa, xb);
    lemma_rat_add_le_compat(rat_abs(xa), ma, rat_abs(xb), mb);
    lemma_rat_le_trans(
        rat_abs(rat_add(xa, xb)),
        rat_add(rat_abs(xa), rat_abs(xb)),
        rat_add(ma, mb),
    );

    let da = rat_abs(rat_sub(ha, xa));
    let db = rat_abs(rat_sub(hb, xb));
    let dsum = rat_abs(rat_sub(rat_add(ha, hb), rat_add(xa, xb)));
    let s1 = rat_sub(rat_add(ha, hb), rat_add(xa, xb));
    let s2 = rat_add(rat_sub(ha, xa), rat_sub(hb, xb));
    lemma_rat_sub_add_shuffle(ha, hb, xa, xb);
    lemma_rat_abs_congr(s1, s2);
    lemma_rat_abs_triangle(rat_sub(ha, xa), rat_sub(hb, xb));
    lemma_rat_eq_le_congr(dsum, rat_abs(s2), rat_add(da, db), rat_add(da, db));

    lemma_rat_add_le_compat(da, dy_to_rat(a.max_abs_err), db, dy_to_rat(b.max_abs_err));
    lemma_rat_le_trans(
        dsum,
        rat_add(da, db),
        rat_add(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
    );
    lemma_rat_le_trans(
        dsum,
        rat_add(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        dy_to_rat(unnorm.max_abs_err),
    );

    lemma_rat_abs_props(xa, ma);
    lemma_rat_abs_props(xb, mb);
    lemma_rat_le_trans(rat_zero(), rat_abs(xa), ma);
    lemma_rat_le_trans(rat_zero(), rat_abs(xb), mb);
    lemma_err_add_mag_bound(
        dsum,
        da,
        db,
        ma,
        mb,
        dy_to_rat(a.mag_rel),
        dy_to_rat(a.mag_abs),
        dy_to_rat(b.mag_rel),
        dy_to_rat(b.mag_abs),
        dy_to_rat(unnorm.mag_rel),
        dy_to_rat(unnorm.mag_abs),
    );
    lemma_err_add_exact_bound(a, b, unnorm, dsum, da, db, xa, xb);
}

proof fn lemma_err_add_finalize(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
)
    requires
        a.exact_rel.m >= 0,
        b.exact_rel.m >= 0,
        a.mag_rel.m >= 0,
        b.mag_rel.m >= 0,
        rat_eq(
            dy_to_rat(unnorm.exact_rel),
            rat_max(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
        ),
        rat_le(
            rat_add(
                rat_add(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
                rat_mul(
                    rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
                    add_cancel_bound_spec(a, b),
                ),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
        rat_eq(dy_to_rat(unnorm.mag_rel), rat_max(dy_to_rat(a.mag_rel), dy_to_rat(b.mag_rel))),
        rat_le(rat_add(dy_to_rat(a.mag_abs), dy_to_rat(b.mag_abs)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_add(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
            dy_to_rat(unnorm.max_abs_err),
        ),
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_add(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo))),
        rat_le(rat_add(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)), dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), rat_add(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo))),
        rat_le(rat_add(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)), dy_to_rat(unnorm.mag_hi)),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat|
         #[trigger]
            env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) ==> env_sound(
                out,
                rat_add(ha, hb),
                rat_add(xa, xb),
                rat_add(ma, mb),
            ),
{
    assert forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat|
     #[trigger]
        env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) implies env_sound(
        out,
        rat_add(ha, hb),
        rat_add(xa, xb),
        rat_add(ma, mb),
    ) by {
        lemma_err_add_sound_at(a, b, unnorm, ha, xa, ma, hb, xb, mb);
    }
}

/// Unrounded addition `a + b` using the bounded-cancellation theorem on `exact`
/// and cancellation-free magnitude accumulation `M(a + b) = M(a) + M(b)`.
/// Fails closed to `None` when any relative error coefficient is negative.
pub fn err_add_unrounded(a: CoreErrorEnvelope, b: CoreErrorEnvelope) -> (res: Option<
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
                    rat_add(ha, hb),
                    rat_add(xa, xb),
                    rat_add(ma, mb),
                )),
            None => true,
        },
{
    if a.exact_rel.m < 0 || b.exact_rel.m < 0 || a.mag_rel.m < 0 || b.mag_rel.m < 0 {
        return None;
    }
    let exact_rel = dy_max(a.exact_rel, b.exact_rel);
    let exact_abs = match add_compute_exact_abs(a, b) {
        Some(v) => v,
        None => return None,
    };
    let mag_rel = dy_max(a.mag_rel, b.mag_rel);
    let mag_abs = match dy_add_up(a.mag_abs, b.mag_abs) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match dy_add_up(a.max_abs_err, b.max_abs_err) {
        Some(v) => v,
        None => return None,
    };
    let ideal_lo = match dy_add_down(a.ideal_lo, b.ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let ideal_hi = match dy_add_up(a.ideal_hi, b.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let mag_lo = match dy_add_down(a.mag_lo, b.mag_lo) {
        Some(v) => v,
        None => return None,
    };
    let mag_hi = match dy_add_up(a.mag_hi, b.mag_hi) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo,
        mag_hi,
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
        lemma_err_add_finalize(a, b, unnorm, out);
    }
    Some(out)
}

} // verus!
