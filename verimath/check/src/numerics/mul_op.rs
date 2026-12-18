//! Unrounded multiplication combinator (`err_mul_unrounded`) with quadratic cross-terms.
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

/// Helper: interval product enclosure for `xa in [alo, ahi]`, `xb in [blo, bhi]`.
proof fn lemma_rat_interval_mul_bounds(
    alo: SpecRat,
    ahi: SpecRat,
    blo: SpecRat,
    bhi: SpecRat,
    xa: SpecRat,
    xb: SpecRat,
)
    requires
        rat_wf(alo),
        rat_wf(ahi),
        rat_wf(blo),
        rat_wf(bhi),
        rat_wf(xa),
        rat_wf(xb),
        rat_le(alo, xa),
        rat_le(xa, ahi),
        rat_le(blo, xb),
        rat_le(xb, bhi),
    ensures
        rat_le(
            rat_min(
                rat_min(rat_mul(alo, blo), rat_mul(alo, bhi)),
                rat_min(rat_mul(ahi, blo), rat_mul(ahi, bhi)),
            ),
            rat_mul(xa, xb),
        ),
        rat_le(
            rat_mul(xa, xb),
            rat_max(
                rat_max(rat_mul(alo, blo), rat_mul(alo, bhi)),
                rat_max(rat_mul(ahi, blo), rat_mul(ahi, bhi)),
            ),
        ),
{
    let p00 = rat_mul(alo, blo);
    let p01 = rat_mul(alo, bhi);
    let p10 = rat_mul(ahi, blo);
    let p11 = rat_mul(ahi, bhi);
    let prod = rat_mul(xa, xb);
    let m_lo = rat_min(rat_min(p00, p01), rat_min(p10, p11));
    let m_hi = rat_max(rat_max(p00, p01), rat_max(p10, p11));
    lemma_rat_max_min_props(p00, p01);
    lemma_rat_max_min_props(p10, p11);
    lemma_rat_max_min_props(rat_min(p00, p01), rat_min(p10, p11));
    lemma_rat_max_min_props(rat_max(p00, p01), rat_max(p10, p11));
    lemma_rat_order_props(rat_zero(), xb);
    lemma_rat_order_props(rat_zero(), alo);
    lemma_rat_order_props(rat_zero(), ahi);

    if rat_le(rat_zero(), xb) {
        lemma_rat_mul_le_nonneg(xb, alo, xa);
        lemma_rat_mul_le_nonneg(xb, xa, ahi);
    } else {
        lemma_rat_mul_le_nonpos(xb, alo, xa);
        lemma_rat_mul_le_nonpos(xb, xa, ahi);
    }
    if rat_le(rat_zero(), alo) {
        lemma_rat_mul_le_nonneg(alo, blo, xb);
        lemma_rat_mul_le_nonneg(alo, xb, bhi);
    } else {
        lemma_rat_mul_le_nonpos(alo, blo, xb);
        lemma_rat_mul_le_nonpos(alo, xb, bhi);
    }
    if rat_le(rat_zero(), ahi) {
        lemma_rat_mul_le_nonneg(ahi, blo, xb);
        lemma_rat_mul_le_nonneg(ahi, xb, bhi);
    } else {
        lemma_rat_mul_le_nonpos(ahi, blo, xb);
        lemma_rat_mul_le_nonpos(ahi, xb, bhi);
    }

    lemma_rat_le_trans(m_lo, rat_min(p00, p01), p00);
    lemma_rat_le_trans(m_lo, rat_min(p00, p01), p01);
    lemma_rat_le_trans(m_lo, rat_min(p10, p11), p10);
    lemma_rat_le_trans(m_lo, rat_min(p10, p11), p11);
    lemma_rat_le_trans(p00, rat_max(p00, p01), m_hi);
    lemma_rat_le_trans(p01, rat_max(p00, p01), m_hi);
    lemma_rat_le_trans(p10, rat_max(p10, p11), m_hi);
    lemma_rat_le_trans(p11, rat_max(p10, p11), m_hi);

    if rat_le(p00, rat_mul(alo, xb)) {
        lemma_rat_le_trans(m_lo, p00, rat_mul(alo, xb));
    } else {
        lemma_rat_le_trans(m_lo, p01, rat_mul(alo, xb));
    }
    if rat_le(p10, rat_mul(ahi, xb)) {
        lemma_rat_le_trans(m_lo, p10, rat_mul(ahi, xb));
    } else {
        lemma_rat_le_trans(m_lo, p11, rat_mul(ahi, xb));
    }
    if rat_le(rat_mul(alo, xb), p00) {
        lemma_rat_le_trans(rat_mul(alo, xb), p00, m_hi);
    } else {
        lemma_rat_le_trans(rat_mul(alo, xb), p01, m_hi);
    }
    if rat_le(rat_mul(ahi, xb), p10) {
        lemma_rat_le_trans(rat_mul(ahi, xb), p10, m_hi);
    } else {
        lemma_rat_le_trans(rat_mul(ahi, xb), p11, m_hi);
    }
    if rat_le(rat_mul(alo, xb), prod) {
        lemma_rat_le_trans(m_lo, rat_mul(alo, xb), prod);
    } else {
        lemma_rat_le_trans(m_lo, rat_mul(ahi, xb), prod);
    }
    if rat_le(prod, rat_mul(ahi, xb)) {
        lemma_rat_le_trans(prod, rat_mul(ahi, xb), m_hi);
    } else {
        lemma_rat_le_trans(prod, rat_mul(alo, xb), m_hi);
    }
}

/// Core quadratic product-error inequality:
/// `|(ha*hb) - (xa*xb)| <= (ra + rb + ra*rb) * (sa*sb) + aa*(1 + rb)*s_b_max + ab*(1 + ra)*s_a_max + aa*ab`.
proof fn lemma_mul_affine_err_step(
    dprod: SpecRat,
    da: SpecRat,
    db: SpecRat,
    sa: SpecRat,
    sb: SpecRat,
    sa_max: SpecRat,
    sb_max: SpecRat,
    ra: SpecRat,
    aa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    r_out: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dprod),
        rat_wf(da),
        rat_wf(db),
        rat_wf(sa),
        rat_wf(sb),
        rat_wf(sa_max),
        rat_wf(sb_max),
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(r_out),
        rat_wf(a_out),
        rat_le(rat_zero(), da),
        rat_le(rat_zero(), db),
        rat_le(rat_zero(), sa),
        rat_le(sa, sa_max),
        rat_le(rat_zero(), sb),
        rat_le(sb, sb_max),
        rat_le(rat_zero(), ra),
        rat_le(rat_zero(), aa),
        rat_le(rat_zero(), rb),
        rat_le(rat_zero(), ab),
        rat_le(dprod, rat_add(rat_add(rat_mul(da, sb), rat_mul(sa, db)), rat_mul(da, db))),
        rat_le(da, rat_add(rat_mul(ra, sa), aa)),
        rat_le(db, rat_add(rat_mul(rb, sb), ab)),
        rat_le(rat_add(rat_add(ra, rb), rat_mul(ra, rb)), r_out),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb_max),
                    rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa_max),
                ),
                rat_mul(aa, ab),
            ),
            a_out,
        ),
    ensures
        rat_le(dprod, rat_add(rat_mul(r_out, rat_mul(sa, sb)), a_out)),
{
    lemma_rat_from_int_order(0, 1);
    let ea_ub = rat_add(rat_mul(ra, sa), aa);
    let eb_ub = rat_add(rat_mul(rb, sb), ab);
    lemma_rat_mul_le_nonneg(sb, da, ea_ub);
    lemma_rat_mul_le_nonneg(sa, db, eb_ub);
    lemma_rat_mul_le_compat_nonneg(da, ea_ub, db, eb_ub);
    lemma_rat_add_le_compat(
        rat_mul(da, sb),
        rat_mul(ea_ub, sb),
        rat_mul(sa, db),
        rat_mul(sa, eb_ub),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_mul(da, sb), rat_mul(sa, db)),
        rat_add(rat_mul(ea_ub, sb), rat_mul(sa, eb_ub)),
        rat_mul(da, db),
        rat_mul(ea_ub, eb_ub),
    );
    let rhs_exp = rat_add(rat_add(rat_mul(ea_ub, sb), rat_mul(sa, eb_ub)), rat_mul(ea_ub, eb_ub));
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_add(rat_mul(da, sb), rat_mul(sa, db)), rat_mul(da, db)),
        rhs_exp,
    );

    let r_exact = rat_add(rat_add(ra, rb), rat_mul(ra, rb));
    let t1 = rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb);
    let t2 = rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa);
    let t1_m = rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb_max);
    let t2_m = rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa_max);
    let a_exact_pt = rat_add(rat_add(t1, t2), rat_mul(aa, ab));
    let a_exact_max = rat_add(rat_add(t1_m, t2_m), rat_mul(aa, ab));
    let grouped = rat_add(rat_mul(r_exact, rat_mul(sa, sb)), a_exact_pt);
    lemma_rat_mul_err_poly_group(ra, aa, sa, rb, ab, sb);
    lemma_rat_le_trans(dprod, rhs_exp, grouped);

    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), rb);
    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), ra);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(rat_one(), rb));
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(rat_one(), ra));
    lemma_rat_mul_le_compat_nonneg(rat_zero(), aa, rat_zero(), rat_add(rat_one(), rb));
    lemma_rat_mul_le_compat_nonneg(rat_zero(), ab, rat_zero(), rat_add(rat_one(), ra));
    lemma_rat_mul_le_nonneg(rat_mul(aa, rat_add(rat_one(), rb)), sb, sb_max);
    lemma_rat_mul_le_nonneg(rat_mul(ab, rat_add(rat_one(), ra)), sa, sa_max);
    lemma_rat_add_le_compat(t1, t1_m, t2, t2_m);
    lemma_rat_add_le_compat(rat_add(t1, t2), rat_add(t1_m, t2_m), rat_mul(aa, ab), rat_mul(aa, ab));
    lemma_rat_le_trans(a_exact_pt, a_exact_max, a_out);
    lemma_rat_mul_le_compat_nonneg(rat_zero(), sa, rat_zero(), sb);
    lemma_affine_err_monotone(dprod, rat_mul(sa, sb), r_exact, a_exact_pt, r_out, a_out);
}

proof fn lemma_mul_diff_prod_triangle(ha: SpecRat, hb: SpecRat, xa: SpecRat, xb: SpecRat)
    requires
        rat_wf(ha),
        rat_wf(hb),
        rat_wf(xa),
        rat_wf(xb),
    ensures
        rat_le(
            rat_abs(rat_sub(rat_mul(ha, hb), rat_mul(xa, xb))),
            rat_add(
                rat_add(
                    rat_mul(rat_abs(rat_sub(ha, xa)), rat_abs(xb)),
                    rat_mul(rat_abs(xa), rat_abs(rat_sub(hb, xb))),
                ),
                rat_mul(rat_abs(rat_sub(ha, xa)), rat_abs(rat_sub(hb, xb))),
            ),
        ),
{
    let da = rat_abs(rat_sub(ha, xa));
    let db = rat_abs(rat_sub(hb, xb));
    let dprod = rat_abs(rat_sub(rat_mul(ha, hb), rat_mul(xa, xb)));
    let diff = rat_sub(rat_mul(ha, hb), rat_mul(xa, xb));
    let t1 = rat_mul(rat_sub(ha, xa), xb);
    let t2 = rat_mul(xa, rat_sub(hb, xb));
    let t3 = rat_mul(rat_sub(ha, xa), rat_sub(hb, xb));
    let sum3 = rat_add(rat_add(t1, t2), t3);
    lemma_rat_diff_prod_expand(ha, hb, xa, xb);
    lemma_rat_abs_congr(diff, sum3);
    lemma_rat_abs_triangle(rat_add(t1, t2), t3);
    lemma_rat_abs_triangle(t1, t2);
    lemma_rat_add_le_compat(
        rat_abs(rat_add(t1, t2)),
        rat_add(rat_abs(t1), rat_abs(t2)),
        rat_abs(t3),
        rat_abs(t3),
    );
    lemma_rat_le_trans(dprod, rat_abs(sum3), rat_add(rat_abs(rat_add(t1, t2)), rat_abs(t3)));
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_abs(rat_add(t1, t2)), rat_abs(t3)),
        rat_add(rat_add(rat_abs(t1), rat_abs(t2)), rat_abs(t3)),
    );
    lemma_rat_abs_props(rat_sub(ha, xa), xb);
    lemma_rat_abs_props(xa, rat_sub(hb, xb));
    lemma_rat_abs_props(rat_sub(ha, xa), rat_sub(hb, xb));
    lemma_rat_add_le_compat(
        rat_abs(t1),
        rat_mul(da, rat_abs(xb)),
        rat_abs(t2),
        rat_mul(rat_abs(xa), db),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_abs(t1), rat_abs(t2)),
        rat_add(rat_mul(da, rat_abs(xb)), rat_mul(rat_abs(xa), db)),
        rat_abs(t3),
        rat_mul(da, db),
    );
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_add(rat_abs(t1), rat_abs(t2)), rat_abs(t3)),
        rat_add(rat_add(rat_mul(da, rat_abs(xb)), rat_mul(rat_abs(xa), db)), rat_mul(da, db)),
    );
}

fn mul_ideal_lo_square(a_ilo: CoreDy, a_ihi: CoreDy) -> (res: Option<CoreDy>)
    requires
        rat_le(dy_to_rat(a_ilo), dy_to_rat(a_ihi)),
    ensures
        match res {
            Some(lo) => forall|x: SpecRat| #[trigger]
                rat_wf(x) && rat_le(dy_to_rat(a_ilo), x) && rat_le(x, dy_to_rat(a_ihi)) ==> rat_le(
                    dy_to_rat(lo),
                    rat_mul(rat_abs(x), rat_abs(x)),
                ),
            None => true,
        },
{
    let mn = match dy_range_abs_min(a_ilo, a_ihi) {
        Some(v) => v,
        None => return None,
    };
    let lo = match dy_mul_down(mn, mn) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(mn);
        assert forall|x: SpecRat| #[trigger]
            rat_wf(x) && rat_le(dy_to_rat(a_ilo), x) && rat_le(x, dy_to_rat(a_ihi)) implies rat_le(
            dy_to_rat(lo),
            rat_mul(rat_abs(x), rat_abs(x)),
        ) by {
            lemma_rat_mul_le_compat_nonneg(dy_to_rat(mn), rat_abs(x), dy_to_rat(mn), rat_abs(x));
            lemma_rat_le_trans(
                dy_to_rat(lo),
                rat_mul(dy_to_rat(mn), dy_to_rat(mn)),
                rat_mul(rat_abs(x), rat_abs(x)),
            );
        }
    }
    Some(lo)
}

fn mul_ideal_lo_general(a_ilo: CoreDy, a_ihi: CoreDy, b_ilo: CoreDy, b_ihi: CoreDy) -> (res: Option<
    CoreDy,
>)
    ensures
        match res {
            Some(lo) => rat_le(
                dy_to_rat(lo),
                rat_min(
                    rat_min(
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ihi)),
                    ),
                    rat_min(
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ihi)),
                    ),
                ),
            ),
            None => true,
        },
{
    let l00 = match dy_mul_down(a_ilo, b_ilo) {
        Some(v) => v,
        None => return None,
    };
    let l01 = match dy_mul_down(a_ilo, b_ihi) {
        Some(v) => v,
        None => return None,
    };
    let l10 = match dy_mul_down(a_ihi, b_ilo) {
        Some(v) => v,
        None => return None,
    };
    let l11 = match dy_mul_down(a_ihi, b_ihi) {
        Some(v) => v,
        None => return None,
    };
    let lo01 = dy_min(l00, l01);
    let lo10 = dy_min(l10, l11);
    let lo = dy_min(lo01, lo10);
    proof {
        let p00 = rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ilo));
        let p01 = rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ihi));
        let p10 = rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ilo));
        let p11 = rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ihi));
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo01), dy_to_rat(l00));
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(l00), p00);
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo01), dy_to_rat(l01));
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(l01), p01);
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo10), dy_to_rat(l10));
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(l10), p10);
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo10), dy_to_rat(l11));
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(l11), p11);
    }
    Some(lo)
}

fn mul_ideal_hi_general(a_ilo: CoreDy, a_ihi: CoreDy, b_ilo: CoreDy, b_ihi: CoreDy) -> (res: Option<
    CoreDy,
>)
    ensures
        match res {
            Some(hi) => rat_le(
                rat_max(
                    rat_max(
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ihi)),
                    ),
                    rat_max(
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ihi)),
                    ),
                ),
                dy_to_rat(hi),
            ),
            None => true,
        },
{
    let h00 = match dy_mul_up(a_ilo, b_ilo) {
        Some(v) => v,
        None => return None,
    };
    let h01 = match dy_mul_up(a_ilo, b_ihi) {
        Some(v) => v,
        None => return None,
    };
    let h10 = match dy_mul_up(a_ihi, b_ilo) {
        Some(v) => v,
        None => return None,
    };
    let h11 = match dy_mul_up(a_ihi, b_ihi) {
        Some(v) => v,
        None => return None,
    };
    let hi01 = dy_max(h00, h01);
    let hi10 = dy_max(h10, h11);
    let hi = dy_max(hi01, hi10);
    proof {
        let p00 = rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ilo));
        let p01 = rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ihi));
        let p10 = rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ilo));
        let p11 = rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ihi));
        lemma_rat_le_trans(p00, dy_to_rat(h00), dy_to_rat(hi01));
        lemma_rat_le_trans(p00, dy_to_rat(hi01), dy_to_rat(hi));
        lemma_rat_le_trans(p01, dy_to_rat(h01), dy_to_rat(hi01));
        lemma_rat_le_trans(p01, dy_to_rat(hi01), dy_to_rat(hi));
        lemma_rat_le_trans(p10, dy_to_rat(h10), dy_to_rat(hi10));
        lemma_rat_le_trans(p10, dy_to_rat(hi10), dy_to_rat(hi));
        lemma_rat_le_trans(p11, dy_to_rat(h11), dy_to_rat(hi10));
        lemma_rat_le_trans(p11, dy_to_rat(hi10), dy_to_rat(hi));
    }
    Some(hi)
}

fn mul_quad_rel(ra: CoreDy, rb: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r_out) => rat_le(
                rat_add(
                    rat_add(dy_to_rat(ra), dy_to_rat(rb)),
                    rat_mul(dy_to_rat(ra), dy_to_rat(rb)),
                ),
                dy_to_rat(r_out),
            ),
            None => true,
        },
{
    let r_ab = match dy_mul_up(ra, rb) {
        Some(v) => v,
        None => return None,
    };
    let r_sum = match dy_add_up(ra, rb) {
        Some(v) => v,
        None => return None,
    };
    let r_out = match dy_add_up(r_sum, r_ab) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_add_le_compat(
            rat_add(dy_to_rat(ra), dy_to_rat(rb)),
            dy_to_rat(r_sum),
            rat_mul(dy_to_rat(ra), dy_to_rat(rb)),
            dy_to_rat(r_ab),
        );
        lemma_rat_le_trans(
            rat_add(rat_add(dy_to_rat(ra), dy_to_rat(rb)), rat_mul(dy_to_rat(ra), dy_to_rat(rb))),
            rat_add(dy_to_rat(r_sum), dy_to_rat(r_ab)),
            dy_to_rat(r_out),
        );
    }
    Some(r_out)
}

fn mul_quad_abs_term(aa: CoreDy, rb: CoreDy, sb_max: CoreDy) -> (res: Option<CoreDy>)
    requires
        aa.m >= 0,
        rb.m >= 0,
    ensures
        match res {
            Some(t) => rat_le(rat_zero(), dy_to_rat(sb_max)) ==> rat_le(
                rat_mul(
                    rat_mul(dy_to_rat(aa), rat_add(rat_one(), dy_to_rat(rb))),
                    dy_to_rat(sb_max),
                ),
                dy_to_rat(t),
            ),
            None => true,
        },
{
    let one = core_dy_one();
    let one_plus_rb = match dy_add_up(one, rb) {
        Some(v) => v,
        None => return None,
    };
    let t_a = match dy_mul_up(aa, one_plus_rb) {
        Some(v) => v,
        None => return None,
    };
    let t = match dy_mul_up(t_a, sb_max) {
        Some(v) => v,
        None => return None,
    };
    proof {
        if rat_le(rat_zero(), dy_to_rat(sb_max)) {
            lemma_dy_nonneg_iff(aa);
            lemma_dy_nonneg_iff(rb);
            lemma_rat_mul_le_nonneg(
                dy_to_rat(aa),
                rat_add(rat_one(), dy_to_rat(rb)),
                dy_to_rat(one_plus_rb),
            );
            lemma_rat_le_trans(
                rat_mul(dy_to_rat(aa), rat_add(rat_one(), dy_to_rat(rb))),
                rat_mul(dy_to_rat(aa), dy_to_rat(one_plus_rb)),
                dy_to_rat(t_a),
            );
            lemma_rat_mul_le_nonneg(
                dy_to_rat(sb_max),
                rat_mul(dy_to_rat(aa), rat_add(rat_one(), dy_to_rat(rb))),
                dy_to_rat(t_a),
            );
            lemma_rat_le_trans(
                rat_mul(
                    rat_mul(dy_to_rat(aa), rat_add(rat_one(), dy_to_rat(rb))),
                    dy_to_rat(sb_max),
                ),
                rat_mul(dy_to_rat(t_a), dy_to_rat(sb_max)),
                dy_to_rat(t),
            );
        }
    }
    Some(t)
}

fn mul_quad_abs(
    ra: CoreDy,
    aa: CoreDy,
    sa_max: CoreDy,
    rb: CoreDy,
    ab: CoreDy,
    sb_max: CoreDy,
) -> (res: Option<CoreDy>)
    requires
        ra.m >= 0,
        aa.m >= 0,
        rb.m >= 0,
        ab.m >= 0,
    ensures
        match res {
            Some(a_out) => (rat_le(rat_zero(), dy_to_rat(sa_max)) && rat_le(
                rat_zero(),
                dy_to_rat(sb_max),
            )) ==> rat_le(
                rat_add(
                    rat_add(
                        rat_mul(
                            rat_mul(dy_to_rat(aa), rat_add(rat_one(), dy_to_rat(rb))),
                            dy_to_rat(sb_max),
                        ),
                        rat_mul(
                            rat_mul(dy_to_rat(ab), rat_add(rat_one(), dy_to_rat(ra))),
                            dy_to_rat(sa_max),
                        ),
                    ),
                    rat_mul(dy_to_rat(aa), dy_to_rat(ab)),
                ),
                dy_to_rat(a_out),
            ),
            None => true,
        },
{
    let t1 = match mul_quad_abs_term(aa, rb, sb_max) {
        Some(v) => v,
        None => return None,
    };
    let t2 = match mul_quad_abs_term(ab, ra, sa_max) {
        Some(v) => v,
        None => return None,
    };
    let t3 = match dy_mul_up(aa, ab) {
        Some(v) => v,
        None => return None,
    };
    let t12 = match dy_add_up(t1, t2) {
        Some(v) => v,
        None => return None,
    };
    let a_out = match dy_add_up(t12, t3) {
        Some(v) => v,
        None => return None,
    };
    proof {
        if rat_le(rat_zero(), dy_to_rat(sa_max)) && rat_le(rat_zero(), dy_to_rat(sb_max)) {
            let e1 = rat_mul(
                rat_mul(dy_to_rat(aa), rat_add(rat_one(), dy_to_rat(rb))),
                dy_to_rat(sb_max),
            );
            let e2 = rat_mul(
                rat_mul(dy_to_rat(ab), rat_add(rat_one(), dy_to_rat(ra))),
                dy_to_rat(sa_max),
            );
            let e3 = rat_mul(dy_to_rat(aa), dy_to_rat(ab));
            lemma_rat_add_le_compat(e1, dy_to_rat(t1), e2, dy_to_rat(t2));
            lemma_rat_le_trans(
                rat_add(e1, e2),
                rat_add(dy_to_rat(t1), dy_to_rat(t2)),
                dy_to_rat(t12),
            );
            lemma_rat_add_le_compat(rat_add(e1, e2), dy_to_rat(t12), e3, dy_to_rat(t3));
            lemma_rat_le_trans(
                rat_add(rat_add(e1, e2), e3),
                rat_add(dy_to_rat(t12), dy_to_rat(t3)),
                dy_to_rat(a_out),
            );
        }
    }
    Some(a_out)
}

fn mul_quad_max_err(ema: CoreDy, a_imax: CoreDy, emb: CoreDy, b_imax: CoreDy) -> (res: Option<
    CoreDy,
>)
    ensures
        match res {
            Some(me) => rat_le(
                rat_add(
                    rat_add(
                        rat_mul(dy_to_rat(ema), dy_to_rat(b_imax)),
                        rat_mul(dy_to_rat(a_imax), dy_to_rat(emb)),
                    ),
                    rat_mul(dy_to_rat(ema), dy_to_rat(emb)),
                ),
                dy_to_rat(me),
            ),
            None => true,
        },
{
    let t1 = match dy_mul_up(ema, b_imax) {
        Some(v) => v,
        None => return None,
    };
    let t2 = match dy_mul_up(a_imax, emb) {
        Some(v) => v,
        None => return None,
    };
    let t3 = match dy_mul_up(ema, emb) {
        Some(v) => v,
        None => return None,
    };
    let t12 = match dy_add_up(t1, t2) {
        Some(v) => v,
        None => return None,
    };
    let me = match dy_add_up(t12, t3) {
        Some(v) => v,
        None => return None,
    };
    proof {
        let e1 = rat_mul(dy_to_rat(ema), dy_to_rat(b_imax));
        let e2 = rat_mul(dy_to_rat(a_imax), dy_to_rat(emb));
        let e3 = rat_mul(dy_to_rat(ema), dy_to_rat(emb));
        lemma_rat_add_le_compat(e1, dy_to_rat(t1), e2, dy_to_rat(t2));
        lemma_rat_le_trans(rat_add(e1, e2), rat_add(dy_to_rat(t1), dy_to_rat(t2)), dy_to_rat(t12));
        lemma_rat_add_le_compat(rat_add(e1, e2), dy_to_rat(t12), e3, dy_to_rat(t3));
        lemma_rat_le_trans(
            rat_add(rat_add(e1, e2), e3),
            rat_add(dy_to_rat(t12), dy_to_rat(t3)),
            dy_to_rat(me),
        );
    }
    Some(me)
}

proof fn lemma_mul_ideal_range_at(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    same_operand: bool,
    a_imax: CoreDy,
    xa: SpecRat,
    xb: SpecRat,
)
    requires
        rat_wf(xa),
        rat_wf(xb),
        rat_le(dy_to_rat(a.ideal_lo), xa),
        rat_le(xa, dy_to_rat(a.ideal_hi)),
        rat_le(dy_to_rat(b.ideal_lo), xb),
        rat_le(xb, dy_to_rat(b.ideal_hi)),
        same_operand ==> rat_eq(xa, xb),
        rat_eq(
            dy_to_rat(a_imax),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
        ),
        same_operand ==> (rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(rat_abs(xa), rat_abs(xa)))
            && rat_le(rat_mul(dy_to_rat(a_imax), dy_to_rat(a_imax)), dy_to_rat(unnorm.ideal_hi))),
        !same_operand ==> (rat_le(
            dy_to_rat(unnorm.ideal_lo),
            rat_min(
                rat_min(
                    rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
                    rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_hi)),
                ),
                rat_min(
                    rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_lo)),
                    rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
                ),
            ),
        ) && rat_le(
            rat_max(
                rat_max(
                    rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
                    rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_hi)),
                ),
                rat_max(
                    rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_lo)),
                    rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
                ),
            ),
            dy_to_rat(unnorm.ideal_hi),
        )),
    ensures
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(xa, xb)),
        rat_le(rat_mul(xa, xb), dy_to_rat(unnorm.ideal_hi)),
{
    if same_operand {
        lemma_range_abs_max_bounds_x(a.ideal_lo, a.ideal_hi, xa);
        lemma_rat_eq_le_congr(
            rat_abs(xa),
            rat_abs(xa),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
            dy_to_rat(a_imax),
        );
        lemma_rat_abs_props(xa, dy_to_rat(a_imax));
        lemma_rat_mul_congr(xa, xa, xb, xa);
        lemma_rat_abs_sq(xa);
        lemma_rat_eq_sym(rat_mul(rat_abs(xa), rat_abs(xa)), rat_mul(xa, xa));
        lemma_rat_eq_trans(rat_mul(xa, xb), rat_mul(xa, xa), rat_mul(rat_abs(xa), rat_abs(xa)));
        lemma_rat_eq_le_congr(
            dy_to_rat(unnorm.ideal_lo),
            dy_to_rat(unnorm.ideal_lo),
            rat_mul(rat_abs(xa), rat_abs(xa)),
            rat_mul(xa, xb),
        );
        lemma_rat_mul_le_compat_nonneg(
            rat_abs(xa),
            dy_to_rat(a_imax),
            rat_abs(xa),
            dy_to_rat(a_imax),
        );
        lemma_rat_le_trans(
            rat_mul(xa, xb),
            rat_mul(rat_abs(xa), rat_abs(xa)),
            rat_mul(dy_to_rat(a_imax), dy_to_rat(a_imax)),
        );
        lemma_rat_le_trans(
            rat_mul(xa, xb),
            rat_mul(dy_to_rat(a_imax), dy_to_rat(a_imax)),
            dy_to_rat(unnorm.ideal_hi),
        );
    } else {
        lemma_rat_interval_mul_bounds(
            dy_to_rat(a.ideal_lo),
            dy_to_rat(a.ideal_hi),
            dy_to_rat(b.ideal_lo),
            dy_to_rat(b.ideal_hi),
            xa,
            xb,
        );
        let mn4 = rat_min(
            rat_min(
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_hi)),
            ),
            rat_min(
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
            ),
        );
        let mx4 = rat_max(
            rat_max(
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_hi)),
            ),
            rat_max(
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
            ),
        );
        lemma_rat_le_trans(dy_to_rat(unnorm.ideal_lo), mn4, rat_mul(xa, xb));
        lemma_rat_le_trans(rat_mul(xa, xb), mx4, dy_to_rat(unnorm.ideal_hi));
    }
}

proof fn lemma_err_mul_max_err_bound(
    dprod: SpecRat,
    da: SpecRat,
    db: SpecRat,
    axa: SpecRat,
    axb: SpecRat,
    ema: SpecRat,
    emb: SpecRat,
    a_imax: SpecRat,
    b_imax: SpecRat,
    me_out: SpecRat,
)
    requires
        rat_wf(dprod),
        rat_wf(da),
        rat_wf(db),
        rat_wf(axa),
        rat_wf(axb),
        rat_wf(ema),
        rat_wf(emb),
        rat_wf(a_imax),
        rat_wf(b_imax),
        rat_wf(me_out),
        rat_le(rat_zero(), da),
        rat_le(rat_zero(), db),
        rat_le(rat_zero(), axa),
        rat_le(rat_zero(), axb),
        rat_le(da, ema),
        rat_le(db, emb),
        rat_le(axa, a_imax),
        rat_le(axb, b_imax),
        rat_le(dprod, rat_add(rat_add(rat_mul(da, axb), rat_mul(axa, db)), rat_mul(da, db))),
        rat_le(
            rat_add(rat_add(rat_mul(ema, b_imax), rat_mul(a_imax, emb)), rat_mul(ema, emb)),
            me_out,
        ),
    ensures
        rat_le(dprod, me_out),
{
    lemma_rat_mul_le_compat_nonneg(da, ema, axb, b_imax);
    lemma_rat_mul_le_compat_nonneg(axa, a_imax, db, emb);
    lemma_rat_mul_le_compat_nonneg(da, ema, db, emb);
    lemma_rat_add_le_compat(
        rat_mul(da, axb),
        rat_mul(ema, b_imax),
        rat_mul(axa, db),
        rat_mul(a_imax, emb),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_mul(da, axb), rat_mul(axa, db)),
        rat_add(rat_mul(ema, b_imax), rat_mul(a_imax, emb)),
        rat_mul(da, db),
        rat_mul(ema, emb),
    );
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_add(rat_mul(da, axb), rat_mul(axa, db)), rat_mul(da, db)),
        rat_add(rat_add(rat_mul(ema, b_imax), rat_mul(a_imax, emb)), rat_mul(ema, emb)),
    );
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_add(rat_mul(ema, b_imax), rat_mul(a_imax, emb)), rat_mul(ema, emb)),
        me_out,
    );
}

proof fn lemma_err_mul_exact_bound(
    dprod: SpecRat,
    da: SpecRat,
    db: SpecRat,
    xa: SpecRat,
    xb: SpecRat,
    a_imax: SpecRat,
    b_imax: SpecRat,
    ra: SpecRat,
    aa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    r_out: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dprod),
        rat_wf(da),
        rat_wf(db),
        rat_wf(xa),
        rat_wf(xb),
        rat_wf(a_imax),
        rat_wf(b_imax),
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(r_out),
        rat_wf(a_out),
        rat_le(rat_zero(), da),
        rat_le(rat_zero(), db),
        rat_le(rat_abs(xa), a_imax),
        rat_le(rat_abs(xb), b_imax),
        rat_le(rat_zero(), ra),
        rat_le(rat_zero(), aa),
        rat_le(rat_zero(), rb),
        rat_le(rat_zero(), ab),
        rat_le(
            dprod,
            rat_add(rat_add(rat_mul(da, rat_abs(xb)), rat_mul(rat_abs(xa), db)), rat_mul(da, db)),
        ),
        rat_le(da, rat_add(rat_mul(ra, rat_abs(xa)), aa)),
        rat_le(db, rat_add(rat_mul(rb, rat_abs(xb)), ab)),
        rat_le(rat_add(rat_add(ra, rb), rat_mul(ra, rb)), r_out),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), b_imax),
                    rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), a_imax),
                ),
                rat_mul(aa, ab),
            ),
            a_out,
        ),
    ensures
        rat_le(dprod, rat_add(rat_mul(r_out, rat_abs(rat_mul(xa, xb))), a_out)),
{
    lemma_rat_abs_props(xa, xb);
    lemma_rat_abs_props(xb, xa);
    lemma_mul_affine_err_step(
        dprod,
        da,
        db,
        rat_abs(xa),
        rat_abs(xb),
        a_imax,
        b_imax,
        ra,
        aa,
        rb,
        ab,
        r_out,
        a_out,
    );
    lemma_rat_eq_sym(rat_abs(rat_mul(xa, xb)), rat_mul(rat_abs(xa), rat_abs(xb)));
    lemma_rat_mul_congr(r_out, r_out, rat_mul(rat_abs(xa), rat_abs(xb)), rat_abs(rat_mul(xa, xb)));
    lemma_rat_add_le_compat(
        rat_mul(r_out, rat_mul(rat_abs(xa), rat_abs(xb))),
        rat_mul(r_out, rat_abs(rat_mul(xa, xb))),
        a_out,
        a_out,
    );
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_mul(r_out, rat_mul(rat_abs(xa), rat_abs(xb))), a_out),
        rat_add(rat_mul(r_out, rat_abs(rat_mul(xa, xb))), a_out),
    );
}

proof fn lemma_err_mul_mag_bound(
    dprod: SpecRat,
    da: SpecRat,
    db: SpecRat,
    xa: SpecRat,
    xb: SpecRat,
    ma: SpecRat,
    mb: SpecRat,
    a_mhi: SpecRat,
    b_mhi: SpecRat,
    ra: SpecRat,
    aa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    r_out: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dprod),
        rat_wf(da),
        rat_wf(db),
        rat_wf(xa),
        rat_wf(xb),
        rat_wf(ma),
        rat_wf(mb),
        rat_wf(a_mhi),
        rat_wf(b_mhi),
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(r_out),
        rat_wf(a_out),
        rat_le(rat_zero(), da),
        rat_le(rat_zero(), db),
        rat_le(rat_abs(xa), ma),
        rat_le(rat_abs(xb), mb),
        rat_le(ma, a_mhi),
        rat_le(mb, b_mhi),
        rat_le(rat_zero(), ra),
        rat_le(rat_zero(), aa),
        rat_le(rat_zero(), rb),
        rat_le(rat_zero(), ab),
        rat_le(
            dprod,
            rat_add(rat_add(rat_mul(da, rat_abs(xb)), rat_mul(rat_abs(xa), db)), rat_mul(da, db)),
        ),
        rat_le(da, rat_add(rat_mul(ra, ma), aa)),
        rat_le(db, rat_add(rat_mul(rb, mb), ab)),
        rat_le(rat_add(rat_add(ra, rb), rat_mul(ra, rb)), r_out),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), b_mhi),
                    rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), a_mhi),
                ),
                rat_mul(aa, ab),
            ),
            a_out,
        ),
    ensures
        rat_le(dprod, rat_add(rat_mul(r_out, rat_mul(ma, mb)), a_out)),
{
    lemma_rat_abs_props(xa, ma);
    lemma_rat_abs_props(xb, mb);
    lemma_rat_le_trans(rat_zero(), rat_abs(xa), ma);
    lemma_rat_le_trans(rat_zero(), rat_abs(xb), mb);
    lemma_rat_mul_le_nonneg(da, rat_abs(xb), mb);
    lemma_rat_mul_le_nonneg(db, rat_abs(xa), ma);
    lemma_rat_add_le_compat(
        rat_mul(da, rat_abs(xb)),
        rat_mul(da, mb),
        rat_mul(rat_abs(xa), db),
        rat_mul(ma, db),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_mul(da, rat_abs(xb)), rat_mul(rat_abs(xa), db)),
        rat_add(rat_mul(da, mb), rat_mul(ma, db)),
        rat_mul(da, db),
        rat_mul(da, db),
    );
    lemma_rat_le_trans(
        dprod,
        rat_add(rat_add(rat_mul(da, rat_abs(xb)), rat_mul(rat_abs(xa), db)), rat_mul(da, db)),
        rat_add(rat_add(rat_mul(da, mb), rat_mul(ma, db)), rat_mul(da, db)),
    );
    lemma_mul_affine_err_step(dprod, da, db, ma, mb, a_mhi, b_mhi, ra, aa, rb, ab, r_out, a_out);
}

spec fn mul_unnorm_valid(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    same_operand: bool,
    a_imax: CoreDy,
    b_imax: CoreDy,
) -> bool {
    (same_operand ==> ((forall|x: SpecRat| #[trigger]
        rat_wf(x) && rat_le(dy_to_rat(a.ideal_lo), x) && rat_le(x, dy_to_rat(a.ideal_hi))
            ==> rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(rat_abs(x), rat_abs(x)))) && rat_le(
        rat_mul(dy_to_rat(a_imax), dy_to_rat(a_imax)),
        dy_to_rat(unnorm.ideal_hi),
    ))) && (!same_operand ==> (rat_le(
        dy_to_rat(unnorm.ideal_lo),
        rat_min(
            rat_min(
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_hi)),
            ),
            rat_min(
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
            ),
        ),
    ) && rat_le(
        rat_max(
            rat_max(
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_lo), dy_to_rat(b.ideal_hi)),
            ),
            rat_max(
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_lo)),
                rat_mul(dy_to_rat(a.ideal_hi), dy_to_rat(b.ideal_hi)),
            ),
        ),
        dy_to_rat(unnorm.ideal_hi),
    ))) && rat_le(
        rat_add(
            rat_add(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
            rat_mul(dy_to_rat(a.exact_rel), dy_to_rat(b.exact_rel)),
        ),
        dy_to_rat(unnorm.exact_rel),
    ) && ((rat_le(rat_zero(), dy_to_rat(a_imax)) && rat_le(rat_zero(), dy_to_rat(b_imax)))
        ==> rat_le(
        rat_add(
            rat_add(
                rat_mul(
                    rat_mul(dy_to_rat(a.exact_abs), rat_add(rat_one(), dy_to_rat(b.exact_rel))),
                    dy_to_rat(b_imax),
                ),
                rat_mul(
                    rat_mul(dy_to_rat(b.exact_abs), rat_add(rat_one(), dy_to_rat(a.exact_rel))),
                    dy_to_rat(a_imax),
                ),
            ),
            rat_mul(dy_to_rat(a.exact_abs), dy_to_rat(b.exact_abs)),
        ),
        dy_to_rat(unnorm.exact_abs),
    )) && rat_le(
        rat_add(
            rat_add(dy_to_rat(a.mag_rel), dy_to_rat(b.mag_rel)),
            rat_mul(dy_to_rat(a.mag_rel), dy_to_rat(b.mag_rel)),
        ),
        dy_to_rat(unnorm.mag_rel),
    ) && ((rat_le(rat_zero(), dy_to_rat(a.mag_hi)) && rat_le(rat_zero(), dy_to_rat(b.mag_hi)))
        ==> rat_le(
        rat_add(
            rat_add(
                rat_mul(
                    rat_mul(dy_to_rat(a.mag_abs), rat_add(rat_one(), dy_to_rat(b.mag_rel))),
                    dy_to_rat(b.mag_hi),
                ),
                rat_mul(
                    rat_mul(dy_to_rat(b.mag_abs), rat_add(rat_one(), dy_to_rat(a.mag_rel))),
                    dy_to_rat(a.mag_hi),
                ),
            ),
            rat_mul(dy_to_rat(a.mag_abs), dy_to_rat(b.mag_abs)),
        ),
        dy_to_rat(unnorm.mag_abs),
    )) && rat_le(
        rat_add(
            rat_add(
                rat_mul(dy_to_rat(a.max_abs_err), dy_to_rat(b_imax)),
                rat_mul(dy_to_rat(a_imax), dy_to_rat(b.max_abs_err)),
            ),
            rat_mul(dy_to_rat(a.max_abs_err), dy_to_rat(b.max_abs_err)),
        ),
        dy_to_rat(unnorm.max_abs_err),
    ) && rat_le(dy_to_rat(unnorm.mag_lo), rat_mul(dy_to_rat(a.mag_lo), dy_to_rat(b.mag_lo)))
        && rat_le(rat_mul(dy_to_rat(a.mag_hi), dy_to_rat(b.mag_hi)), dy_to_rat(unnorm.mag_hi))
}

proof fn lemma_err_mul_mag_range(
    a_mlo: CoreDy,
    a_mhi: CoreDy,
    b_mlo: CoreDy,
    b_mhi: CoreDy,
    u_mlo: CoreDy,
    u_mhi: CoreDy,
    xa: SpecRat,
    ma: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
)
    requires
        rat_wf(xa),
        rat_wf(ma),
        rat_wf(xb),
        rat_wf(mb),
        a_mlo.m >= 0,
        b_mlo.m >= 0,
        rat_le(dy_to_rat(a_mlo), ma),
        rat_le(ma, dy_to_rat(a_mhi)),
        rat_le(dy_to_rat(b_mlo), mb),
        rat_le(mb, dy_to_rat(b_mhi)),
        rat_le(rat_abs(xa), ma),
        rat_le(rat_abs(xb), mb),
        rat_le(dy_to_rat(u_mlo), rat_mul(dy_to_rat(a_mlo), dy_to_rat(b_mlo))),
        rat_le(rat_mul(dy_to_rat(a_mhi), dy_to_rat(b_mhi)), dy_to_rat(u_mhi)),
    ensures
        rat_le(dy_to_rat(u_mlo), rat_mul(ma, mb)),
        rat_le(rat_mul(ma, mb), dy_to_rat(u_mhi)),
        rat_le(rat_abs(rat_mul(xa, xb)), rat_mul(ma, mb)),
        rat_le(rat_zero(), dy_to_rat(a_mhi)),
        rat_le(rat_zero(), dy_to_rat(b_mhi)),
{
    lemma_dy_nonneg_iff(a_mlo);
    lemma_dy_nonneg_iff(b_mlo);
    lemma_rat_abs_props(xa, ma);
    lemma_rat_abs_props(xb, mb);
    lemma_rat_le_trans(rat_zero(), rat_abs(xa), ma);
    lemma_rat_le_trans(rat_zero(), rat_abs(xb), mb);
    lemma_rat_le_trans(rat_zero(), ma, dy_to_rat(a_mhi));
    lemma_rat_le_trans(rat_zero(), mb, dy_to_rat(b_mhi));
    lemma_rat_mul_le_compat_nonneg(dy_to_rat(a_mlo), ma, dy_to_rat(b_mlo), mb);
    lemma_rat_le_trans(
        dy_to_rat(u_mlo),
        rat_mul(dy_to_rat(a_mlo), dy_to_rat(b_mlo)),
        rat_mul(ma, mb),
    );
    lemma_rat_mul_le_compat_nonneg(ma, dy_to_rat(a_mhi), mb, dy_to_rat(b_mhi));
    lemma_rat_le_trans(
        rat_mul(ma, mb),
        rat_mul(dy_to_rat(a_mhi), dy_to_rat(b_mhi)),
        dy_to_rat(u_mhi),
    );
    lemma_rat_mul_le_compat_nonneg(rat_abs(xa), ma, rat_abs(xb), mb);
    lemma_rat_abs_props(xa, xb);
    lemma_rat_eq_le_congr(
        rat_abs(rat_mul(xa, xb)),
        rat_mul(rat_abs(xa), rat_abs(xb)),
        rat_mul(ma, mb),
        rat_mul(ma, mb),
    );
}

proof fn lemma_err_mul_sound_at(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    same_operand: bool,
    a_imax: CoreDy,
    b_imax: CoreDy,
    ha: SpecRat,
    xa: SpecRat,
    ma: SpecRat,
    hb: SpecRat,
    xb: SpecRat,
    mb: SpecRat,
)
    requires
        a.mag_lo.m >= 0,
        b.mag_lo.m >= 0,
        a.exact_rel.m >= 0,
        a.exact_abs.m >= 0,
        b.exact_rel.m >= 0,
        b.exact_abs.m >= 0,
        a.mag_rel.m >= 0,
        a.mag_abs.m >= 0,
        b.mag_rel.m >= 0,
        b.mag_abs.m >= 0,
        a.max_abs_err.m >= 0,
        b.max_abs_err.m >= 0,
        env_sound(a, ha, xa, ma),
        env_sound(b, hb, xb, mb),
        same_operand ==> rat_eq(xa, xb),
        rat_eq(
            dy_to_rat(a_imax),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
        ),
        rat_eq(
            dy_to_rat(b_imax),
            rat_max(rat_abs(dy_to_rat(b.ideal_lo)), rat_abs(dy_to_rat(b.ideal_hi))),
        ),
        mul_unnorm_valid(a, b, unnorm, same_operand, a_imax, b_imax),
    ensures
        env_sound(unnorm, rat_mul(ha, hb), rat_mul(xa, xb), rat_mul(ma, mb)),
{
    lemma_dy_nonneg_iff(a.exact_rel);
    lemma_dy_nonneg_iff(a.exact_abs);
    lemma_dy_nonneg_iff(b.exact_rel);
    lemma_dy_nonneg_iff(b.exact_abs);
    lemma_dy_nonneg_iff(a.mag_rel);
    lemma_dy_nonneg_iff(a.mag_abs);
    lemma_dy_nonneg_iff(b.mag_rel);
    lemma_dy_nonneg_iff(b.mag_abs);
    lemma_rat_abs_props(xa, ma);
    lemma_rat_abs_props(xb, mb);

    lemma_mul_ideal_range_at(a, b, unnorm, same_operand, a_imax, xa, xb);
    lemma_range_abs_max_bounds_x(a.ideal_lo, a.ideal_hi, xa);
    lemma_range_abs_max_bounds_x(b.ideal_lo, b.ideal_hi, xb);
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
    lemma_rat_le_trans(rat_zero(), rat_abs(xa), dy_to_rat(a_imax));
    lemma_rat_le_trans(rat_zero(), rat_abs(xb), dy_to_rat(b_imax));
    lemma_err_mul_mag_range(
        a.mag_lo,
        a.mag_hi,
        b.mag_lo,
        b.mag_hi,
        unnorm.mag_lo,
        unnorm.mag_hi,
        xa,
        ma,
        xb,
        mb,
    );

    let da = rat_abs(rat_sub(ha, xa));
    let db = rat_abs(rat_sub(hb, xb));
    let dprod = rat_abs(rat_sub(rat_mul(ha, hb), rat_mul(xa, xb)));
    lemma_mul_diff_prod_triangle(ha, hb, xa, xb);
    lemma_rat_abs_props(rat_sub(ha, xa), da);
    lemma_rat_abs_props(rat_sub(hb, xb), db);

    lemma_err_mul_max_err_bound(
        dprod,
        da,
        db,
        rat_abs(xa),
        rat_abs(xb),
        dy_to_rat(a.max_abs_err),
        dy_to_rat(b.max_abs_err),
        dy_to_rat(a_imax),
        dy_to_rat(b_imax),
        dy_to_rat(unnorm.max_abs_err),
    );
    lemma_err_mul_exact_bound(
        dprod,
        da,
        db,
        xa,
        xb,
        dy_to_rat(a_imax),
        dy_to_rat(b_imax),
        dy_to_rat(a.exact_rel),
        dy_to_rat(a.exact_abs),
        dy_to_rat(b.exact_rel),
        dy_to_rat(b.exact_abs),
        dy_to_rat(unnorm.exact_rel),
        dy_to_rat(unnorm.exact_abs),
    );
    lemma_err_mul_mag_bound(
        dprod,
        da,
        db,
        xa,
        xb,
        ma,
        mb,
        dy_to_rat(a.mag_hi),
        dy_to_rat(b.mag_hi),
        dy_to_rat(a.mag_rel),
        dy_to_rat(a.mag_abs),
        dy_to_rat(b.mag_rel),
        dy_to_rat(b.mag_abs),
        dy_to_rat(unnorm.mag_rel),
        dy_to_rat(unnorm.mag_abs),
    );
}

proof fn lemma_err_mul_finalize(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    same_operand: bool,
    a_imax: CoreDy,
    b_imax: CoreDy,
)
    requires
        a.mag_lo.m >= 0,
        b.mag_lo.m >= 0,
        a.exact_rel.m >= 0,
        a.exact_abs.m >= 0,
        b.exact_rel.m >= 0,
        b.exact_abs.m >= 0,
        a.mag_rel.m >= 0,
        a.mag_abs.m >= 0,
        b.mag_rel.m >= 0,
        b.mag_abs.m >= 0,
        a.max_abs_err.m >= 0,
        b.max_abs_err.m >= 0,
        rat_eq(
            dy_to_rat(a_imax),
            rat_max(rat_abs(dy_to_rat(a.ideal_lo)), rat_abs(dy_to_rat(a.ideal_hi))),
        ),
        rat_eq(
            dy_to_rat(b_imax),
            rat_max(rat_abs(dy_to_rat(b.ideal_lo)), rat_abs(dy_to_rat(b.ideal_hi))),
        ),
        mul_unnorm_valid(a, b, unnorm, same_operand, a_imax, b_imax),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat|
         #[trigger]
            env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) && (same_operand
                ==> rat_eq(xa, xb)) ==> env_sound(
                out,
                rat_mul(ha, hb),
                rat_mul(xa, xb),
                rat_mul(ma, mb),
            ),
{
    assert forall|ha: SpecRat, xa: SpecRat, ma: SpecRat, hb: SpecRat, xb: SpecRat, mb: SpecRat|
     #[trigger]
        env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) && (same_operand ==> rat_eq(
            xa,
            xb,
        )) implies env_sound(out, rat_mul(ha, hb), rat_mul(xa, xb), rat_mul(ma, mb)) by {
        lemma_err_mul_sound_at(a, b, unnorm, same_operand, a_imax, b_imax, ha, xa, ma, hb, xb, mb);
    }
}

fn mul_compute_ideal_lo(
    a_ilo: CoreDy,
    a_ihi: CoreDy,
    b_ilo: CoreDy,
    b_ihi: CoreDy,
    same_operand: bool,
) -> (res: Option<CoreDy>)
    requires
        rat_le(dy_to_rat(a_ilo), dy_to_rat(a_ihi)),
    ensures
        match res {
            Some(lo) => (same_operand ==> forall|x: SpecRat| #[trigger]
                rat_wf(x) && rat_le(dy_to_rat(a_ilo), x) && rat_le(x, dy_to_rat(a_ihi)) ==> rat_le(
                    dy_to_rat(lo),
                    rat_mul(rat_abs(x), rat_abs(x)),
                )) && (!same_operand ==> rat_le(
                dy_to_rat(lo),
                rat_min(
                    rat_min(
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ihi)),
                    ),
                    rat_min(
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ihi)),
                    ),
                ),
            )),
            None => true,
        },
{
    if same_operand {
        mul_ideal_lo_square(a_ilo, a_ihi)
    } else {
        mul_ideal_lo_general(a_ilo, a_ihi, b_ilo, b_ihi)
    }
}

fn mul_compute_ideal_hi(
    a_ilo: CoreDy,
    a_ihi: CoreDy,
    b_ilo: CoreDy,
    b_ihi: CoreDy,
    a_imax: CoreDy,
    same_operand: bool,
) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(hi) => (same_operand ==> rat_le(
                rat_mul(dy_to_rat(a_imax), dy_to_rat(a_imax)),
                dy_to_rat(hi),
            )) && (!same_operand ==> rat_le(
                rat_max(
                    rat_max(
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ilo), dy_to_rat(b_ihi)),
                    ),
                    rat_max(
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ilo)),
                        rat_mul(dy_to_rat(a_ihi), dy_to_rat(b_ihi)),
                    ),
                ),
                dy_to_rat(hi),
            )),
            None => true,
        },
{
    if same_operand {
        dy_mul_up(a_imax, a_imax)
    } else {
        mul_ideal_hi_general(a_ilo, a_ihi, b_ilo, b_ihi)
    }
}

fn mul_build_unnorm(
    a: CoreErrorEnvelope,
    b: CoreErrorEnvelope,
    same_operand: bool,
    a_imax: CoreDy,
    b_imax: CoreDy,
) -> (res: Option<CoreErrorEnvelope>)
    requires
        rat_le(dy_to_rat(a.ideal_lo), dy_to_rat(a.ideal_hi)),
        a.exact_rel.m >= 0,
        a.exact_abs.m >= 0,
        b.exact_rel.m >= 0,
        b.exact_abs.m >= 0,
        a.mag_rel.m >= 0,
        a.mag_abs.m >= 0,
        b.mag_rel.m >= 0,
        b.mag_abs.m >= 0,
    ensures
        match res {
            Some(unnorm) => mul_unnorm_valid(a, b, unnorm, same_operand, a_imax, b_imax),
            None => true,
        },
{
    let ideal_lo = match mul_compute_ideal_lo(
        a.ideal_lo,
        a.ideal_hi,
        b.ideal_lo,
        b.ideal_hi,
        same_operand,
    ) {
        Some(v) => v,
        None => return None,
    };
    let ideal_hi = match mul_compute_ideal_hi(
        a.ideal_lo,
        a.ideal_hi,
        b.ideal_lo,
        b.ideal_hi,
        a_imax,
        same_operand,
    ) {
        Some(v) => v,
        None => return None,
    };
    let exact_rel = match mul_quad_rel(a.exact_rel, b.exact_rel) {
        Some(v) => v,
        None => return None,
    };
    let exact_abs = match mul_quad_abs(
        a.exact_rel,
        a.exact_abs,
        a_imax,
        b.exact_rel,
        b.exact_abs,
        b_imax,
    ) {
        Some(v) => v,
        None => return None,
    };
    let mag_rel = match mul_quad_rel(a.mag_rel, b.mag_rel) {
        Some(v) => v,
        None => return None,
    };
    let mag_abs = match mul_quad_abs(
        a.mag_rel,
        a.mag_abs,
        a.mag_hi,
        b.mag_rel,
        b.mag_abs,
        b.mag_hi,
    ) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match mul_quad_max_err(a.max_abs_err, a_imax, b.max_abs_err, b_imax) {
        Some(v) => v,
        None => return None,
    };
    let mag_lo = match dy_mul_down(a.mag_lo, b.mag_lo) {
        Some(v) => v,
        None => return None,
    };
    let mag_hi = match dy_mul_up(a.mag_hi, b.mag_hi) {
        Some(v) => v,
        None => return None,
    };
    Some(
        CoreErrorEnvelope {
            ideal_lo,
            ideal_hi,
            mag_lo,
            mag_hi,
            exact_rel,
            exact_abs,
            mag_rel,
            mag_abs,
            max_abs_err,
        },
    )
}

/// Unrounded multiplication `a * b` retaining all quadratic error cross-terms.
/// Fails closed to `None` when either envelope has an inverted ideal interval or negative bounds.
pub fn err_mul_unrounded(a: CoreErrorEnvelope, b: CoreErrorEnvelope, same_operand: bool) -> (res:
    Option<CoreErrorEnvelope>)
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
                env_sound(a, ha, xa, ma) && #[trigger] env_sound(b, hb, xb, mb) && (same_operand
                    ==> rat_eq(xa, xb)) ==> env_sound(
                    out,
                    rat_mul(ha, hb),
                    rat_mul(xa, xb),
                    rat_mul(ma, mb),
                )),
            None => true,
        },
{
    if !dy_le(a.ideal_lo, a.ideal_hi) || !dy_le(b.ideal_lo, b.ideal_hi) || a.mag_lo.m < 0
        || b.mag_lo.m < 0 || a.exact_rel.m < 0 || a.exact_abs.m < 0 || b.exact_rel.m < 0
        || b.exact_abs.m < 0 || a.mag_rel.m < 0 || a.mag_abs.m < 0 || b.mag_rel.m < 0 || b.mag_abs.m
        < 0 || a.max_abs_err.m < 0 || b.max_abs_err.m < 0 {
        return None;
    }
    let a_imax = match dy_range_abs_max(a.ideal_lo, a.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let b_imax = match dy_range_abs_max(b.ideal_lo, b.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = match mul_build_unnorm(a, b, same_operand, a_imax, b_imax) {
        Some(v) => v,
        None => return None,
    };
    let out = match core_env_tighten(unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_err_mul_finalize(a, b, unnorm, out, same_operand, a_imax, b_imax);
    }
    Some(out)
}

} // verus!
