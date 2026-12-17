//! Re-centering an envelope onto a rounded spec reference (`against_rounded_spec`).
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

proof fn lemma_ars_sub_assoc(x: SpecRat, u: SpecRat, eta: SpecRat)
    requires
        rat_wf(x),
        rat_wf(u),
        rat_wf(eta),
    ensures
        rat_eq(
            rat_sub(rat_sub(x, rat_mul(u, rat_abs(x))), eta),
            rat_sub(x, rat_add(rat_mul(u, rat_abs(x)), eta)),
        ),
{
    let t = rat_mul(u, rat_abs(x));
    lemma_rat_add_sub_comm(x, t, rat_neg(eta));
    lemma_rat_neg_props(eta, eta);
    lemma_rat_add_congr(t, t, rat_neg(rat_neg(eta)), eta);
    lemma_rat_sub_congr(x, x, rat_add(t, rat_neg(rat_neg(eta))), rat_add(t, eta));
    lemma_rat_sub_as_add_neg(rat_sub(x, t), eta);
    lemma_rat_eq_trans(
        rat_sub(rat_sub(x, t), eta),
        rat_add(rat_sub(x, t), rat_neg(eta)),
        rat_sub(x, rat_add(t, rat_neg(rat_neg(eta)))),
    );
    lemma_rat_eq_trans(
        rat_sub(rat_sub(x, t), eta),
        rat_sub(x, rat_add(t, rat_neg(rat_neg(eta)))),
        rat_sub(x, rat_add(t, eta)),
    );
}

proof fn lemma_rounded_spec_range_bounds(
    ilo: SpecRat,
    ihi: SpecRat,
    s_star: SpecRat,
    y_spec: SpecRat,
    u: SpecRat,
    eta: SpecRat,
)
    requires
        rat_wf(ilo),
        rat_wf(ihi),
        rat_wf(s_star),
        rat_wf(y_spec),
        rat_wf(u),
        rat_wf(eta),
        rat_le(rat_zero(), u),
        rat_lt(u, rat_one()),
        rat_le(rat_zero(), eta),
        rat_le(ilo, s_star),
        rat_le(s_star, ihi),
        rat_le(rat_abs(rat_sub(y_spec, s_star)), rat_add(rat_mul(u, rat_abs(s_star)), eta)),
    ensures
        rat_le(rat_sub(ilo, rat_add(rat_mul(rat_abs(ilo), u), eta)), y_spec),
        rat_le(y_spec, rat_add(ihi, rat_add(rat_mul(rat_abs(ihi), u), eta))),
{
    lemma_rat_order_props(u, rat_one());
    let band_s = rat_add(rat_mul(u, rat_abs(s_star)), eta);
    lemma_rat_abs_le_band_iff(y_spec, s_star, band_s);
    lemma_rat_f_lo_hi_monotone(u, ilo, s_star);
    lemma_rat_f_lo_hi_monotone(u, s_star, ihi);

    lemma_ars_sub_assoc(ilo, u, eta);
    lemma_ars_sub_assoc(s_star, u, eta);
    lemma_rat_mul_comm(rat_abs(ilo), u);
    lemma_rat_add_congr(rat_mul(rat_abs(ilo), u), rat_mul(u, rat_abs(ilo)), eta, eta);
    lemma_rat_sub_congr(
        ilo,
        ilo,
        rat_add(rat_mul(rat_abs(ilo), u), eta),
        rat_add(rat_mul(u, rat_abs(ilo)), eta),
    );
    lemma_rat_eq_sym(
        rat_sub(rat_sub(ilo, rat_mul(u, rat_abs(ilo))), eta),
        rat_sub(ilo, rat_add(rat_mul(u, rat_abs(ilo)), eta)),
    );
    lemma_rat_eq_trans(
        rat_sub(ilo, rat_add(rat_mul(rat_abs(ilo), u), eta)),
        rat_sub(ilo, rat_add(rat_mul(u, rat_abs(ilo)), eta)),
        rat_sub(rat_sub(ilo, rat_mul(u, rat_abs(ilo))), eta),
    );
    lemma_rat_sub_le_compat(
        rat_sub(ilo, rat_mul(u, rat_abs(ilo))),
        rat_sub(s_star, rat_mul(u, rat_abs(s_star))),
        eta,
        eta,
    );
    lemma_rat_eq_le_congr(
        rat_sub(rat_sub(ilo, rat_mul(u, rat_abs(ilo))), eta),
        rat_sub(ilo, rat_add(rat_mul(rat_abs(ilo), u), eta)),
        rat_sub(rat_sub(s_star, rat_mul(u, rat_abs(s_star))), eta),
        rat_sub(s_star, band_s),
    );
    lemma_rat_le_trans(
        rat_sub(ilo, rat_add(rat_mul(rat_abs(ilo), u), eta)),
        rat_sub(s_star, band_s),
        y_spec,
    );

    lemma_rat_add_assoc(s_star, rat_mul(u, rat_abs(s_star)), eta);
    lemma_rat_eq_sym(
        rat_add(rat_add(s_star, rat_mul(u, rat_abs(s_star))), eta),
        rat_add(s_star, band_s),
    );
    lemma_rat_add_le_compat(
        rat_add(s_star, rat_mul(u, rat_abs(s_star))),
        rat_add(ihi, rat_mul(u, rat_abs(ihi))),
        eta,
        eta,
    );
    lemma_rat_add_assoc(ihi, rat_mul(u, rat_abs(ihi)), eta);
    lemma_rat_mul_comm(u, rat_abs(ihi));
    lemma_rat_add_congr(rat_mul(u, rat_abs(ihi)), rat_mul(rat_abs(ihi), u), eta, eta);
    lemma_rat_add_congr(
        ihi,
        ihi,
        rat_add(rat_mul(u, rat_abs(ihi)), eta),
        rat_add(rat_mul(rat_abs(ihi), u), eta),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(ihi, rat_mul(u, rat_abs(ihi))), eta),
        rat_add(ihi, rat_add(rat_mul(u, rat_abs(ihi)), eta)),
        rat_add(ihi, rat_add(rat_mul(rat_abs(ihi), u), eta)),
    );
    lemma_rat_eq_le_congr(
        rat_add(rat_add(s_star, rat_mul(u, rat_abs(s_star))), eta),
        rat_add(s_star, band_s),
        rat_add(rat_add(ihi, rat_mul(u, rat_abs(ihi))), eta),
        rat_add(ihi, rat_add(rat_mul(rat_abs(ihi), u), eta)),
    );
    lemma_rat_le_trans(
        y_spec,
        rat_add(s_star, band_s),
        rat_add(ihi, rat_add(rat_mul(rat_abs(ihi), u), eta)),
    );
}

fn ars_compute_ideal_lo(ideal_lo: CoreDy, u_cast: CoreDy, eta_cast: CoreDy) -> (res: Option<CoreDy>)
    requires
        u_cast.m >= 0,
    ensures
        match res {
            Some(new_ilo) => {
                let raw = rat_sub(
                    dy_to_rat(ideal_lo),
                    rat_add(
                        rat_mul(rat_abs(dy_to_rat(ideal_lo)), dy_to_rat(u_cast)),
                        dy_to_rat(eta_cast),
                    ),
                );
                if rat_le(rat_zero(), dy_to_rat(ideal_lo)) {
                    rat_le(dy_to_rat(new_ilo), rat_max(raw, rat_zero()))
                } else {
                    rat_le(dy_to_rat(new_ilo), raw)
                }
            },
            None => true,
        },
{
    let z = CoreDy::zero();
    let abs_ilo = match dy_abs(ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let s_lo_mul = match dy_mul_up(abs_ilo, u_cast) {
        Some(v) => v,
        None => return None,
    };
    let s_lo = match dy_add_up(s_lo_mul, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let ilo_sub = match dy_sub_down(ideal_lo, s_lo) {
        Some(v) => v,
        None => return None,
    };
    let new_ilo = if dy_le(z, ideal_lo) {
        dy_max(ilo_sub, z)
    } else {
        ilo_sub
    };
    proof {
        lemma_dy_nonneg_iff(u_cast);
        let u = dy_to_rat(u_cast);
        let eta = dy_to_rat(eta_cast);
        let raw = rat_sub(
            dy_to_rat(ideal_lo),
            rat_add(rat_mul(rat_abs(dy_to_rat(ideal_lo)), u), eta),
        );
        lemma_rat_mul_le_nonneg(u, rat_abs(dy_to_rat(ideal_lo)), dy_to_rat(abs_ilo));
        lemma_rat_le_trans(
            rat_mul(rat_abs(dy_to_rat(ideal_lo)), u),
            rat_mul(dy_to_rat(abs_ilo), u),
            dy_to_rat(s_lo_mul),
        );
        lemma_rat_add_le_compat(
            rat_mul(rat_abs(dy_to_rat(ideal_lo)), u),
            dy_to_rat(s_lo_mul),
            eta,
            eta,
        );
        lemma_rat_le_trans(
            rat_add(rat_mul(rat_abs(dy_to_rat(ideal_lo)), u), eta),
            rat_add(dy_to_rat(s_lo_mul), eta),
            dy_to_rat(s_lo),
        );
        lemma_rat_sub_le_compat(
            dy_to_rat(ideal_lo),
            dy_to_rat(ideal_lo),
            dy_to_rat(s_lo),
            rat_add(rat_mul(rat_abs(dy_to_rat(ideal_lo)), u), eta),
        );
        lemma_rat_le_trans(dy_to_rat(ilo_sub), rat_sub(dy_to_rat(ideal_lo), dy_to_rat(s_lo)), raw);
        if rat_le(rat_zero(), dy_to_rat(ideal_lo)) {
            lemma_rat_max_min_props(raw, rat_zero());
            lemma_rat_le_trans(dy_to_rat(ilo_sub), raw, rat_max(raw, rat_zero()));
            lemma_rat_eq_le_congr(
                dy_to_rat(new_ilo),
                rat_max(dy_to_rat(ilo_sub), rat_zero()),
                rat_max(raw, rat_zero()),
                rat_max(raw, rat_zero()),
            );
        }
    }
    Some(new_ilo)
}

fn ars_compute_ideal_hi(ideal_hi: CoreDy, u_cast: CoreDy, eta_cast: CoreDy) -> (res: Option<CoreDy>)
    requires
        u_cast.m >= 0,
    ensures
        match res {
            Some(new_ihi) => {
                let raw = rat_add(
                    dy_to_rat(ideal_hi),
                    rat_add(
                        rat_mul(rat_abs(dy_to_rat(ideal_hi)), dy_to_rat(u_cast)),
                        dy_to_rat(eta_cast),
                    ),
                );
                if rat_le(dy_to_rat(ideal_hi), rat_zero()) {
                    rat_le(rat_min(raw, rat_zero()), dy_to_rat(new_ihi))
                } else {
                    rat_le(raw, dy_to_rat(new_ihi))
                }
            },
            None => true,
        },
{
    let z = CoreDy::zero();
    let abs_ihi = match dy_abs(ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let s_hi_mul = match dy_mul_up(abs_ihi, u_cast) {
        Some(v) => v,
        None => return None,
    };
    let s_hi = match dy_add_up(s_hi_mul, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let ihi_add = match dy_add_up(ideal_hi, s_hi) {
        Some(v) => v,
        None => return None,
    };
    let new_ihi = if dy_le(ideal_hi, z) {
        dy_min(ihi_add, z)
    } else {
        ihi_add
    };
    proof {
        lemma_dy_nonneg_iff(u_cast);
        let u = dy_to_rat(u_cast);
        let eta = dy_to_rat(eta_cast);
        let raw = rat_add(
            dy_to_rat(ideal_hi),
            rat_add(rat_mul(rat_abs(dy_to_rat(ideal_hi)), u), eta),
        );
        lemma_rat_mul_le_nonneg(u, rat_abs(dy_to_rat(ideal_hi)), dy_to_rat(abs_ihi));
        lemma_rat_le_trans(
            rat_mul(rat_abs(dy_to_rat(ideal_hi)), u),
            rat_mul(dy_to_rat(abs_ihi), u),
            dy_to_rat(s_hi_mul),
        );
        lemma_rat_add_le_compat(
            rat_mul(rat_abs(dy_to_rat(ideal_hi)), u),
            dy_to_rat(s_hi_mul),
            eta,
            eta,
        );
        lemma_rat_le_trans(
            rat_add(rat_mul(rat_abs(dy_to_rat(ideal_hi)), u), eta),
            rat_add(dy_to_rat(s_hi_mul), eta),
            dy_to_rat(s_hi),
        );
        lemma_rat_add_le_compat(
            dy_to_rat(ideal_hi),
            dy_to_rat(ideal_hi),
            rat_add(rat_mul(rat_abs(dy_to_rat(ideal_hi)), u), eta),
            dy_to_rat(s_hi),
        );
        lemma_rat_le_trans(raw, rat_add(dy_to_rat(ideal_hi), dy_to_rat(s_hi)), dy_to_rat(ihi_add));
        if rat_le(dy_to_rat(ideal_hi), rat_zero()) {
            lemma_rat_max_min_props(raw, rat_zero());
            lemma_rat_le_trans(rat_min(raw, rat_zero()), raw, dy_to_rat(ihi_add));
            lemma_rat_eq_le_congr(
                rat_min(raw, rat_zero()),
                rat_min(raw, rat_zero()),
                dy_to_rat(new_ihi),
                rat_min(dy_to_rat(ihi_add), rat_zero()),
            );
        }
    }
    Some(new_ihi)
}

fn ars_compute_new_mag_hi(mag_hi: CoreDy, u_cast: CoreDy, eta_cast: CoreDy) -> (res: Option<CoreDy>)
    requires
        u_cast.m >= 0,
    ensures
        match res {
            Some(new_mag_hi) => rat_le(rat_zero(), dy_to_rat(mag_hi)) ==> rat_le(
                rat_add(
                    rat_mul(dy_to_rat(mag_hi), rat_add(rat_one(), dy_to_rat(u_cast))),
                    dy_to_rat(eta_cast),
                ),
                dy_to_rat(new_mag_hi),
            ),
            None => true,
        },
{
    let one = CoreDy::one();
    let one_plus_u = match dy_add_up(one, u_cast) {
        Some(v) => v,
        None => return None,
    };
    let mh_mul = match dy_mul_up(mag_hi, one_plus_u) {
        Some(v) => v,
        None => return None,
    };
    let new_mag_hi = match dy_add_up(mh_mul, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    proof {
        if rat_le(rat_zero(), dy_to_rat(mag_hi)) {
            lemma_rat_mul_le_nonneg(
                dy_to_rat(mag_hi),
                rat_add(rat_one(), dy_to_rat(u_cast)),
                dy_to_rat(one_plus_u),
            );
            lemma_rat_le_trans(
                rat_mul(dy_to_rat(mag_hi), rat_add(rat_one(), dy_to_rat(u_cast))),
                rat_mul(dy_to_rat(mag_hi), dy_to_rat(one_plus_u)),
                dy_to_rat(mh_mul),
            );
            lemma_rat_add_le_compat(
                rat_mul(dy_to_rat(mag_hi), rat_add(rat_one(), dy_to_rat(u_cast))),
                dy_to_rat(mh_mul),
                dy_to_rat(eta_cast),
                dy_to_rat(eta_cast),
            );
            lemma_rat_le_trans(
                rat_add(
                    rat_mul(dy_to_rat(mag_hi), rat_add(rat_one(), dy_to_rat(u_cast))),
                    dy_to_rat(eta_cast),
                ),
                rat_add(dy_to_rat(mh_mul), dy_to_rat(eta_cast)),
                dy_to_rat(new_mag_hi),
            );
        }
    }
    Some(new_mag_hi)
}

fn ars_compute_r_ex(exact_rel: CoreDy, u_cast: CoreDy) -> (res: Option<CoreDy>)
    requires
        u_cast.m >= 0,
        rat_lt(dy_to_rat(u_cast), rat_one()),
    ensures
        match res {
            Some(r_ex) => r_ex.m >= 0 && rat_le(
                rat_add(dy_to_rat(exact_rel), dy_to_rat(u_cast)),
                rat_mul(dy_to_rat(r_ex), rat_sub(rat_one(), dy_to_rat(u_cast))),
            ),
            None => true,
        },
{
    let one = CoreDy::one();
    let one_minus_u = match dy_sub_down(one, u_cast) {
        Some(v) => v,
        None => return None,
    };
    if one_minus_u.m <= 0 {
        return None;
    }
    let r_ex_num = match dy_add_up(exact_rel, u_cast) {
        Some(v) => v,
        None => return None,
    };
    if r_ex_num.m < 0 {
        return None;
    }
    let r_ex = match dy_div_up(r_ex_num, one_minus_u) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(r_ex);
        lemma_rat_mul_le_nonneg(
            dy_to_rat(r_ex),
            dy_to_rat(one_minus_u),
            rat_sub(rat_one(), dy_to_rat(u_cast)),
        );
        lemma_rat_le_trans(
            rat_add(dy_to_rat(exact_rel), dy_to_rat(u_cast)),
            dy_to_rat(r_ex_num),
            rat_mul(dy_to_rat(r_ex), dy_to_rat(one_minus_u)),
        );
        lemma_rat_le_trans(
            rat_add(dy_to_rat(exact_rel), dy_to_rat(u_cast)),
            rat_mul(dy_to_rat(r_ex), dy_to_rat(one_minus_u)),
            rat_mul(dy_to_rat(r_ex), rat_sub(rat_one(), dy_to_rat(u_cast))),
        );
    }
    Some(r_ex)
}

fn ars_compute_a_ex(exact_abs: CoreDy, r_ex: CoreDy, eta_cast: CoreDy) -> (res: Option<CoreDy>)
    requires
        eta_cast.m >= 0,
    ensures
        match res {
            Some(a_ex) => rat_le(
                rat_add(
                    dy_to_rat(exact_abs),
                    rat_mul(rat_add(rat_one(), dy_to_rat(r_ex)), dy_to_rat(eta_cast)),
                ),
                dy_to_rat(a_ex),
            ),
            None => true,
        },
{
    let one = CoreDy::one();
    let one_plus_rex = match dy_add_up(one, r_ex) {
        Some(v) => v,
        None => return None,
    };
    let eta_scaled = match dy_mul_up(one_plus_rex, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let a_ex = match dy_add_up(exact_abs, eta_scaled) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(eta_cast);
        lemma_rat_mul_le_nonneg(
            dy_to_rat(eta_cast),
            rat_add(rat_one(), dy_to_rat(r_ex)),
            dy_to_rat(one_plus_rex),
        );
        lemma_rat_le_trans(
            rat_mul(rat_add(rat_one(), dy_to_rat(r_ex)), dy_to_rat(eta_cast)),
            rat_mul(dy_to_rat(one_plus_rex), dy_to_rat(eta_cast)),
            dy_to_rat(eta_scaled),
        );
        lemma_rat_add_le_compat(
            dy_to_rat(exact_abs),
            dy_to_rat(exact_abs),
            rat_mul(rat_add(rat_one(), dy_to_rat(r_ex)), dy_to_rat(eta_cast)),
            dy_to_rat(eta_scaled),
        );
        lemma_rat_le_trans(
            rat_add(
                dy_to_rat(exact_abs),
                rat_mul(rat_add(rat_one(), dy_to_rat(r_ex)), dy_to_rat(eta_cast)),
            ),
            rat_add(dy_to_rat(exact_abs), dy_to_rat(eta_scaled)),
            dy_to_rat(a_ex),
        );
    }
    Some(a_ex)
}

fn ars_compute_max_e(e: CoreErrorEnvelope, u_cast: CoreDy, eta_cast: CoreDy) -> (res: Option<
    CoreDy,
>)
    ensures
        match res {
            Some(max_e) => rat_le(
                rat_add(
                    rat_add(
                        dy_to_rat(e.max_abs_err),
                        rat_mul(
                            dy_to_rat(u_cast),
                            rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
                        ),
                    ),
                    dy_to_rat(eta_cast),
                ),
                dy_to_rat(max_e),
            ),
            None => true,
        },
{
    let i_max = match dy_range_abs_max(e.ideal_lo, e.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let u_imax = match dy_mul_up(u_cast, i_max) {
        Some(v) => v,
        None => return None,
    };
    let me1 = match dy_add_up(e.max_abs_err, u_imax) {
        Some(v) => v,
        None => return None,
    };
    let max_e = match dy_add_up(me1, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    proof {
        let im = rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi)));
        lemma_rat_mul_congr(dy_to_rat(u_cast), dy_to_rat(u_cast), dy_to_rat(i_max), im);
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(u_cast), im),
            rat_mul(dy_to_rat(u_cast), dy_to_rat(i_max)),
            dy_to_rat(u_imax),
        );
        lemma_rat_add_le_compat(
            dy_to_rat(e.max_abs_err),
            dy_to_rat(e.max_abs_err),
            rat_mul(dy_to_rat(u_cast), im),
            dy_to_rat(u_imax),
        );
        lemma_rat_le_trans(
            rat_add(dy_to_rat(e.max_abs_err), rat_mul(dy_to_rat(u_cast), im)),
            rat_add(dy_to_rat(e.max_abs_err), dy_to_rat(u_imax)),
            dy_to_rat(me1),
        );
        lemma_rat_add_le_compat(
            rat_add(dy_to_rat(e.max_abs_err), rat_mul(dy_to_rat(u_cast), im)),
            dy_to_rat(me1),
            dy_to_rat(eta_cast),
            dy_to_rat(eta_cast),
        );
        lemma_rat_le_trans(
            rat_add(
                rat_add(dy_to_rat(e.max_abs_err), rat_mul(dy_to_rat(u_cast), im)),
                dy_to_rat(eta_cast),
            ),
            rat_add(dy_to_rat(me1), dy_to_rat(eta_cast)),
            dy_to_rat(max_e),
        );
    }
    Some(max_e)
}

proof fn lemma_ars_ay_regroup(u: SpecRat, as_s: SpecRat, eta: SpecRat)
    requires
        rat_wf(u),
        rat_wf(as_s),
        rat_wf(eta),
    ensures
        rat_eq(
            rat_add(rat_add(rat_mul(u, as_s), eta), as_s),
            rat_add(rat_mul(as_s, rat_add(rat_one(), u)), eta),
        ),
{
    lemma_rat_add_rot3(rat_mul(u, as_s), eta, as_s);
    lemma_rat_add_comm(rat_mul(u, as_s), as_s);
    lemma_rat_mul_comm(u, as_s);
    lemma_rat_mul_one_zero(as_s);
    lemma_rat_add_congr(as_s, rat_mul(as_s, rat_one()), rat_mul(u, as_s), rat_mul(as_s, u));
    lemma_rat_mul_distrib_add_left(as_s, rat_one(), u);
    lemma_rat_eq_sym(
        rat_mul(as_s, rat_add(rat_one(), u)),
        rat_add(rat_mul(as_s, rat_one()), rat_mul(as_s, u)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(u, as_s), as_s),
        rat_add(as_s, rat_mul(u, as_s)),
        rat_add(rat_mul(as_s, rat_one()), rat_mul(as_s, u)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(u, as_s), as_s),
        rat_add(rat_mul(as_s, rat_one()), rat_mul(as_s, u)),
        rat_mul(as_s, rat_add(rat_one(), u)),
    );
    lemma_rat_add_congr(
        rat_add(rat_mul(u, as_s), as_s),
        rat_mul(as_s, rat_add(rat_one(), u)),
        eta,
        eta,
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(u, as_s), eta), as_s),
        rat_add(rat_add(rat_mul(u, as_s), as_s), eta),
        rat_add(rat_mul(as_s, rat_add(rat_one(), u)), eta),
    );
}

proof fn lemma_ars_mag_range(
    e: CoreErrorEnvelope,
    new_mag_hi: CoreDy,
    u: SpecRat,
    eta: SpecRat,
    s_star: SpecRat,
    y_spec: SpecRat,
    m_star: SpecRat,
)
    requires
        rat_wf(u),
        rat_wf(eta),
        rat_wf(s_star),
        rat_wf(y_spec),
        rat_wf(m_star),
        rat_le(rat_zero(), u),
        rat_le(rat_zero(), eta),
        rat_le(rat_abs(s_star), m_star),
        rat_le(dy_to_rat(e.mag_lo), m_star),
        rat_le(m_star, dy_to_rat(e.mag_hi)),
        rat_le(rat_abs(rat_sub(y_spec, s_star)), rat_add(rat_mul(u, rat_abs(s_star)), eta)),
        rat_le(rat_zero(), dy_to_rat(e.mag_hi)) ==> rat_le(
            rat_add(rat_mul(dy_to_rat(e.mag_hi), rat_add(rat_one(), u)), eta),
            dy_to_rat(new_mag_hi),
        ),
    ensures
        rat_le(dy_to_rat(e.mag_lo), rat_max(m_star, rat_abs(y_spec))),
        rat_le(rat_max(m_star, rat_abs(y_spec)), dy_to_rat(new_mag_hi)),
{
    let ay = rat_abs(y_spec);
    let as_s = rat_abs(s_star);
    let err_ys = rat_abs(rat_sub(y_spec, s_star));
    lemma_rat_abs_props(s_star, m_star);
    lemma_rat_max_min_props(m_star, ay);
    lemma_rat_le_trans(rat_zero(), as_s, m_star);
    lemma_rat_le_trans(rat_zero(), m_star, dy_to_rat(e.mag_hi));
    lemma_rat_le_trans(dy_to_rat(e.mag_lo), m_star, rat_max(m_star, ay));

    lemma_rat_from_int_order(0, 1);
    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), u);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(rat_one(), u));
    lemma_rat_add_le_compat(rat_one(), rat_one(), rat_zero(), u);
    lemma_rat_add_zero(rat_one());
    lemma_rat_le_trans(rat_one(), rat_add(rat_one(), rat_zero()), rat_add(rat_one(), u));
    lemma_rat_mul_le_nonneg(dy_to_rat(e.mag_hi), rat_one(), rat_add(rat_one(), u));
    lemma_rat_mul_one_zero(dy_to_rat(e.mag_hi));
    let mh_1u = rat_mul(dy_to_rat(e.mag_hi), rat_add(rat_one(), u));
    lemma_rat_le_trans(m_star, dy_to_rat(e.mag_hi), rat_mul(dy_to_rat(e.mag_hi), rat_one()));
    lemma_rat_le_trans(m_star, rat_mul(dy_to_rat(e.mag_hi), rat_one()), mh_1u);
    lemma_rat_add_le_compat(mh_1u, mh_1u, rat_zero(), eta);
    lemma_rat_add_zero(mh_1u);
    lemma_rat_le_trans(m_star, mh_1u, rat_add(mh_1u, rat_zero()));
    lemma_rat_le_trans(m_star, rat_add(mh_1u, rat_zero()), rat_add(mh_1u, eta));
    lemma_rat_le_trans(m_star, rat_add(mh_1u, eta), dy_to_rat(new_mag_hi));

    lemma_rat_sub_add_cancel(y_spec, s_star);
    lemma_rat_abs_triangle(rat_sub(y_spec, s_star), s_star);
    let y2 = rat_add(rat_sub(y_spec, s_star), s_star);
    lemma_rat_eq_sym(y2, y_spec);
    lemma_rat_abs_congr(y_spec, y2);
    lemma_rat_eq_le_congr(ay, rat_abs(y2), rat_add(err_ys, as_s), rat_add(err_ys, as_s));
    lemma_rat_add_le_compat(err_ys, rat_add(rat_mul(u, as_s), eta), as_s, as_s);
    lemma_rat_le_trans(ay, rat_add(err_ys, as_s), rat_add(rat_add(rat_mul(u, as_s), eta), as_s));
    lemma_rat_le_trans(as_s, m_star, dy_to_rat(e.mag_hi));
    lemma_ars_ay_regroup(u, as_s, eta);
    lemma_rat_mul_le_nonneg(rat_add(rat_one(), u), as_s, dy_to_rat(e.mag_hi));
    lemma_rat_add_le_compat(rat_mul(as_s, rat_add(rat_one(), u)), mh_1u, eta, eta);
    lemma_rat_le_trans(
        ay,
        rat_add(rat_add(rat_mul(u, as_s), eta), as_s),
        rat_add(rat_mul(as_s, rat_add(rat_one(), u)), eta),
    );
    lemma_rat_le_trans(ay, rat_add(rat_mul(as_s, rat_add(rat_one(), u)), eta), rat_add(mh_1u, eta));
    lemma_rat_le_trans(ay, rat_add(mh_1u, eta), dy_to_rat(new_mag_hi));
}

proof fn lemma_ars_one_minus_u_s_bound(s_star: SpecRat, y_spec: SpecRat, u: SpecRat, eta: SpecRat)
    requires
        rat_wf(s_star),
        rat_wf(y_spec),
        rat_wf(u),
        rat_wf(eta),
        rat_le(rat_abs(rat_sub(s_star, y_spec)), rat_add(rat_mul(u, rat_abs(s_star)), eta)),
    ensures
        rat_le(rat_mul(rat_sub(rat_one(), u), rat_abs(s_star)), rat_add(rat_abs(y_spec), eta)),
{
    let as_s = rat_abs(s_star);
    let ay = rat_abs(y_spec);
    let err_sy = rat_abs(rat_sub(s_star, y_spec));
    lemma_rat_sub_add_cancel(s_star, y_spec);
    lemma_rat_abs_triangle(rat_sub(s_star, y_spec), y_spec);
    let s2 = rat_add(rat_sub(s_star, y_spec), y_spec);
    lemma_rat_eq_sym(s2, s_star);
    lemma_rat_abs_congr(s_star, s2);
    lemma_rat_eq_le_congr(as_s, rat_abs(s2), rat_add(err_sy, ay), rat_add(err_sy, ay));
    lemma_rat_add_le_compat(err_sy, rat_add(rat_mul(u, as_s), eta), ay, ay);
    lemma_rat_le_trans(as_s, rat_add(err_sy, ay), rat_add(rat_add(rat_mul(u, as_s), eta), ay));
    lemma_rat_add_assoc(rat_mul(u, as_s), eta, ay);
    lemma_rat_add_comm(eta, ay);
    lemma_rat_add_congr(rat_mul(u, as_s), rat_mul(u, as_s), rat_add(eta, ay), rat_add(ay, eta));
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(u, as_s), eta), ay),
        rat_add(rat_mul(u, as_s), rat_add(eta, ay)),
        rat_add(rat_mul(u, as_s), rat_add(ay, eta)),
    );
    lemma_rat_le_trans(
        as_s,
        rat_add(rat_add(rat_mul(u, as_s), eta), ay),
        rat_add(rat_mul(u, as_s), rat_add(ay, eta)),
    );
    lemma_rat_le_add_shift(as_s, rat_mul(u, as_s), rat_add(ay, eta));
    lemma_rat_mul_one_zero(as_s);
    lemma_rat_mul_distrib_sub_right(rat_one(), u, as_s);
    lemma_rat_sub_congr(rat_mul(rat_one(), as_s), as_s, rat_mul(u, as_s), rat_mul(u, as_s));
    lemma_rat_eq_trans(
        rat_mul(rat_sub(rat_one(), u), as_s),
        rat_sub(rat_mul(rat_one(), as_s), rat_mul(u, as_s)),
        rat_sub(as_s, rat_mul(u, as_s)),
    );
    lemma_rat_eq_le_congr(
        rat_sub(as_s, rat_mul(u, as_s)),
        rat_mul(rat_sub(rat_one(), u), as_s),
        rat_add(ay, eta),
        rat_add(ay, eta),
    );
}

proof fn lemma_ars_exact_regroup(rex: SpecRat, ay: SpecRat, ea: SpecRat, eta: SpecRat)
    requires
        rat_wf(rex),
        rat_wf(ay),
        rat_wf(ea),
        rat_wf(eta),
    ensures
        rat_eq(
            rat_add(rat_add(rat_mul(rex, ay), rat_mul(rex, eta)), rat_add(ea, eta)),
            rat_add(rat_mul(rex, ay), rat_add(ea, rat_mul(rat_add(rat_one(), rex), eta))),
        ),
{
    let ray = rat_mul(rex, ay);
    let reta = rat_mul(rex, eta);
    lemma_rat_add_assoc(ray, reta, rat_add(ea, eta));
    lemma_rat_add_comm(reta, rat_add(ea, eta));
    lemma_rat_add_assoc(ea, eta, reta);
    lemma_rat_mul_one_zero(eta);
    lemma_rat_add_congr(eta, rat_mul(rat_one(), eta), reta, reta);
    lemma_rat_mul_distrib_add_right(rat_one(), rex, eta);
    lemma_rat_eq_sym(rat_mul(rat_add(rat_one(), rex), eta), rat_add(rat_mul(rat_one(), eta), reta));
    lemma_rat_eq_trans(
        rat_add(eta, reta),
        rat_add(rat_mul(rat_one(), eta), reta),
        rat_mul(rat_add(rat_one(), rex), eta),
    );
    lemma_rat_add_congr(ea, ea, rat_add(eta, reta), rat_mul(rat_add(rat_one(), rex), eta));
    lemma_rat_eq_trans(
        rat_add(reta, rat_add(ea, eta)),
        rat_add(rat_add(ea, eta), reta),
        rat_add(ea, rat_add(eta, reta)),
    );
    lemma_rat_eq_trans(
        rat_add(reta, rat_add(ea, eta)),
        rat_add(ea, rat_add(eta, reta)),
        rat_add(ea, rat_mul(rat_add(rat_one(), rex), eta)),
    );
    lemma_rat_add_congr(
        ray,
        ray,
        rat_add(reta, rat_add(ea, eta)),
        rat_add(ea, rat_mul(rat_add(rat_one(), rex), eta)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(ray, reta), rat_add(ea, eta)),
        rat_add(ray, rat_add(reta, rat_add(ea, eta))),
        rat_add(ray, rat_add(ea, rat_mul(rat_add(rat_one(), rex), eta))),
    );
}

proof fn lemma_ars_max_and_mag_err(
    e: CoreErrorEnvelope,
    r_mag: CoreDy,
    a_mag: CoreDy,
    max_e: CoreDy,
    u: SpecRat,
    eta: SpecRat,
    h: SpecRat,
    s_star: SpecRat,
    y_spec: SpecRat,
    m_star: SpecRat,
)
    requires
        r_mag.m >= 0,
        rat_wf(u),
        rat_wf(eta),
        rat_wf(h),
        rat_wf(s_star),
        rat_wf(y_spec),
        rat_wf(m_star),
        rat_le(rat_zero(), u),
        rat_le(rat_zero(), eta),
        env_sound(e, h, s_star, m_star),
        rat_le(rat_abs(rat_sub(y_spec, s_star)), rat_add(rat_mul(u, rat_abs(s_star)), eta)),
        rat_le(rat_add(dy_to_rat(e.mag_rel), u), dy_to_rat(r_mag)),
        rat_le(rat_add(dy_to_rat(e.mag_abs), eta), dy_to_rat(a_mag)),
        rat_le(
            rat_add(
                rat_add(
                    dy_to_rat(e.max_abs_err),
                    rat_mul(
                        u,
                        rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
                    ),
                ),
                eta,
            ),
            dy_to_rat(max_e),
        ),
    ensures
        rat_le(rat_abs(rat_sub(h, y_spec)), dy_to_rat(max_e)),
        rat_le(
            rat_abs(rat_sub(h, y_spec)),
            rat_add(rat_mul(dy_to_rat(r_mag), rat_max(m_star, rat_abs(y_spec))), dy_to_rat(a_mag)),
        ),
{
    lemma_dy_nonneg_iff(r_mag);
    let as_s = rat_abs(s_star);
    let m_spec = rat_max(m_star, rat_abs(y_spec));
    let err_hy = rat_abs(rat_sub(h, y_spec));
    let err_hs = rat_abs(rat_sub(h, s_star));
    let err_sy = rat_abs(rat_sub(s_star, y_spec));
    let err_ys = rat_abs(rat_sub(y_spec, s_star));
    let im = rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi)));
    lemma_rat_abs_props(s_star, m_star);
    lemma_rat_abs_props(s_star, y_spec);
    lemma_rat_max_min_props(m_star, rat_abs(y_spec));
    lemma_rat_le_trans(rat_zero(), as_s, m_star);
    lemma_rat_abs_sub_triangle(h, s_star, y_spec);
    lemma_rat_eq_le_congr(
        err_sy,
        err_ys,
        rat_add(rat_mul(u, as_s), eta),
        rat_add(rat_mul(u, as_s), eta),
    );

    lemma_range_abs_max_bounds_x(e.ideal_lo, e.ideal_hi, s_star);
    lemma_rat_mul_le_nonneg(u, as_s, im);
    lemma_rat_add_le_compat(rat_mul(u, as_s), rat_mul(u, im), eta, eta);
    lemma_rat_le_trans(err_sy, rat_add(rat_mul(u, as_s), eta), rat_add(rat_mul(u, im), eta));
    lemma_rat_add_le_compat(err_hs, dy_to_rat(e.max_abs_err), err_sy, rat_add(rat_mul(u, im), eta));
    lemma_rat_add_assoc(dy_to_rat(e.max_abs_err), rat_mul(u, im), eta);
    lemma_rat_eq_sym(
        rat_add(rat_add(dy_to_rat(e.max_abs_err), rat_mul(u, im)), eta),
        rat_add(dy_to_rat(e.max_abs_err), rat_add(rat_mul(u, im), eta)),
    );
    lemma_rat_le_trans(
        err_hy,
        rat_add(err_hs, err_sy),
        rat_add(dy_to_rat(e.max_abs_err), rat_add(rat_mul(u, im), eta)),
    );
    lemma_rat_le_trans(
        err_hy,
        rat_add(dy_to_rat(e.max_abs_err), rat_add(rat_mul(u, im), eta)),
        rat_add(rat_add(dy_to_rat(e.max_abs_err), rat_mul(u, im)), eta),
    );
    lemma_rat_le_trans(
        err_hy,
        rat_add(rat_add(dy_to_rat(e.max_abs_err), rat_mul(u, im)), eta),
        dy_to_rat(max_e),
    );

    let mr = dy_to_rat(e.mag_rel);
    let ma = dy_to_rat(e.mag_abs);
    lemma_rat_mul_le_nonneg(u, as_s, m_star);
    lemma_rat_add_le_compat(rat_mul(u, as_s), rat_mul(u, m_star), eta, eta);
    lemma_rat_le_trans(err_sy, rat_add(rat_mul(u, as_s), eta), rat_add(rat_mul(u, m_star), eta));
    lemma_rat_add_le_compat(
        err_hs,
        rat_add(rat_mul(mr, m_star), ma),
        err_sy,
        rat_add(rat_mul(u, m_star), eta),
    );
    lemma_rat_le_trans(
        err_hy,
        rat_add(err_hs, err_sy),
        rat_add(rat_add(rat_mul(mr, m_star), ma), rat_add(rat_mul(u, m_star), eta)),
    );
    lemma_rat_lin_combine_same_x(mr, u, m_star, ma, eta);
    lemma_rat_mul_le_nonneg(m_star, rat_add(mr, u), dy_to_rat(r_mag));
    lemma_rat_mul_le_nonneg(dy_to_rat(r_mag), m_star, m_spec);
    lemma_rat_le_trans(
        rat_mul(rat_add(mr, u), m_star),
        rat_mul(dy_to_rat(r_mag), m_star),
        rat_mul(dy_to_rat(r_mag), m_spec),
    );
    lemma_rat_add_le_compat(
        rat_mul(rat_add(mr, u), m_star),
        rat_mul(dy_to_rat(r_mag), m_spec),
        rat_add(ma, eta),
        dy_to_rat(a_mag),
    );
    lemma_rat_le_trans(
        err_hy,
        rat_add(rat_add(rat_mul(mr, m_star), ma), rat_add(rat_mul(u, m_star), eta)),
        rat_add(rat_mul(rat_add(mr, u), m_star), rat_add(ma, eta)),
    );
    lemma_rat_le_trans(
        err_hy,
        rat_add(rat_mul(rat_add(mr, u), m_star), rat_add(ma, eta)),
        rat_add(rat_mul(dy_to_rat(r_mag), m_spec), dy_to_rat(a_mag)),
    );
}

proof fn lemma_ars_exact_err(
    e: CoreErrorEnvelope,
    r_ex: CoreDy,
    a_ex: CoreDy,
    u: SpecRat,
    eta: SpecRat,
    h: SpecRat,
    s_star: SpecRat,
    y_spec: SpecRat,
    m_star: SpecRat,
)
    requires
        r_ex.m >= 0,
        rat_wf(u),
        rat_wf(eta),
        rat_wf(h),
        rat_wf(s_star),
        rat_wf(y_spec),
        rat_wf(m_star),
        rat_le(rat_zero(), eta),
        env_sound(e, h, s_star, m_star),
        rat_le(rat_abs(rat_sub(y_spec, s_star)), rat_add(rat_mul(u, rat_abs(s_star)), eta)),
        rat_le(rat_add(dy_to_rat(e.exact_rel), u), rat_mul(dy_to_rat(r_ex), rat_sub(rat_one(), u))),
        rat_le(
            rat_add(dy_to_rat(e.exact_abs), rat_mul(rat_add(rat_one(), dy_to_rat(r_ex)), eta)),
            dy_to_rat(a_ex),
        ),
    ensures
        rat_le(
            rat_abs(rat_sub(h, y_spec)),
            rat_add(rat_mul(dy_to_rat(r_ex), rat_abs(y_spec)), dy_to_rat(a_ex)),
        ),
{
    lemma_dy_nonneg_iff(r_ex);
    let as_s = rat_abs(s_star);
    let ay = rat_abs(y_spec);
    let err_hy = rat_abs(rat_sub(h, y_spec));
    let err_hs = rat_abs(rat_sub(h, s_star));
    let err_sy = rat_abs(rat_sub(s_star, y_spec));
    let err_ys = rat_abs(rat_sub(y_spec, s_star));
    let rex = dy_to_rat(r_ex);
    let er = dy_to_rat(e.exact_rel);
    let ea = dy_to_rat(e.exact_abs);
    lemma_rat_abs_props(s_star, y_spec);
    lemma_rat_abs_sub_triangle(h, s_star, y_spec);
    lemma_rat_eq_le_congr(
        err_sy,
        err_ys,
        rat_add(rat_mul(u, as_s), eta),
        rat_add(rat_mul(u, as_s), eta),
    );
    lemma_ars_one_minus_u_s_bound(s_star, y_spec, u, eta);

    lemma_rat_mul_le_nonneg(as_s, rat_add(er, u), rat_mul(rex, rat_sub(rat_one(), u)));
    lemma_rat_mul_assoc(rex, rat_sub(rat_one(), u), as_s);
    lemma_rat_mul_le_nonneg(rex, rat_mul(rat_sub(rat_one(), u), as_s), rat_add(ay, eta));
    lemma_rat_mul_distrib_add_left(rex, ay, eta);
    lemma_rat_le_trans(
        rat_mul(rat_add(er, u), as_s),
        rat_mul(rat_mul(rex, rat_sub(rat_one(), u)), as_s),
        rat_mul(rex, rat_mul(rat_sub(rat_one(), u), as_s)),
    );
    lemma_rat_le_trans(
        rat_mul(rat_add(er, u), as_s),
        rat_mul(rex, rat_mul(rat_sub(rat_one(), u), as_s)),
        rat_mul(rex, rat_add(ay, eta)),
    );
    lemma_rat_le_trans(
        rat_mul(rat_add(er, u), as_s),
        rat_mul(rex, rat_add(ay, eta)),
        rat_add(rat_mul(rex, ay), rat_mul(rex, eta)),
    );

    lemma_rat_add_le_compat(
        err_hs,
        rat_add(rat_mul(er, as_s), ea),
        err_sy,
        rat_add(rat_mul(u, as_s), eta),
    );
    let s1 = rat_add(rat_add(rat_mul(er, as_s), ea), rat_add(rat_mul(u, as_s), eta));
    let s2 = rat_add(rat_mul(rat_add(er, u), as_s), rat_add(ea, eta));
    let s3 = rat_add(rat_add(rat_mul(rex, ay), rat_mul(rex, eta)), rat_add(ea, eta));
    let s4 = rat_add(rat_mul(rex, ay), rat_add(ea, rat_mul(rat_add(rat_one(), rex), eta)));
    lemma_rat_le_trans(err_hy, rat_add(err_hs, err_sy), s1);
    lemma_rat_lin_combine_same_x(er, u, as_s, ea, eta);
    lemma_rat_add_le_compat(
        rat_mul(rat_add(er, u), as_s),
        rat_add(rat_mul(rex, ay), rat_mul(rex, eta)),
        rat_add(ea, eta),
        rat_add(ea, eta),
    );
    lemma_ars_exact_regroup(rex, ay, ea, eta);
    lemma_rat_add_le_compat(
        rat_mul(rex, ay),
        rat_mul(rex, ay),
        rat_add(ea, rat_mul(rat_add(rat_one(), rex), eta)),
        dy_to_rat(a_ex),
    );
    lemma_rat_le_trans(err_hy, s1, s2);
    lemma_rat_le_trans(err_hy, s2, s3);
    lemma_rat_le_trans(err_hy, s3, s4);
    lemma_rat_le_trans(err_hy, s4, rat_add(rat_mul(rex, ay), dy_to_rat(a_ex)));
}

proof fn lemma_ars_sound_at(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    u_cast: CoreDy,
    eta_cast: CoreDy,
    h: SpecRat,
    s_star: SpecRat,
    y_spec: SpecRat,
    m_star: SpecRat,
)
    requires
        u_cast.m >= 0,
        eta_cast.m >= 0,
        rat_lt(dy_to_rat(u_cast), rat_one()),
        unnorm.exact_rel.m >= 0,
        unnorm.mag_rel.m >= 0,
        unnorm.mag_lo == e.mag_lo,
        env_sound(e, h, s_star, m_star),
        rat_wf(y_spec),
        rat_le(
            rat_abs(rat_sub(y_spec, s_star)),
            rat_add(rat_mul(dy_to_rat(u_cast), rat_abs(s_star)), dy_to_rat(eta_cast)),
        ),
        rat_le(rat_zero(), s_star) ==> rat_le(rat_zero(), y_spec),
        rat_le(s_star, rat_zero()) ==> rat_le(y_spec, rat_zero()),
        ({
            let raw_lo = rat_sub(
                dy_to_rat(e.ideal_lo),
                rat_add(
                    rat_mul(rat_abs(dy_to_rat(e.ideal_lo)), dy_to_rat(u_cast)),
                    dy_to_rat(eta_cast),
                ),
            );
            if rat_le(rat_zero(), dy_to_rat(e.ideal_lo)) {
                rat_le(dy_to_rat(unnorm.ideal_lo), rat_max(raw_lo, rat_zero()))
            } else {
                rat_le(dy_to_rat(unnorm.ideal_lo), raw_lo)
            }
        }),
        ({
            let raw_hi = rat_add(
                dy_to_rat(e.ideal_hi),
                rat_add(
                    rat_mul(rat_abs(dy_to_rat(e.ideal_hi)), dy_to_rat(u_cast)),
                    dy_to_rat(eta_cast),
                ),
            );
            if rat_le(dy_to_rat(e.ideal_hi), rat_zero()) {
                rat_le(rat_min(raw_hi, rat_zero()), dy_to_rat(unnorm.ideal_hi))
            } else {
                rat_le(raw_hi, dy_to_rat(unnorm.ideal_hi))
            }
        }),
        rat_le(rat_zero(), dy_to_rat(e.mag_hi)) ==> rat_le(
            rat_add(
                rat_mul(dy_to_rat(e.mag_hi), rat_add(rat_one(), dy_to_rat(u_cast))),
                dy_to_rat(eta_cast),
            ),
            dy_to_rat(unnorm.mag_hi),
        ),
        rat_le(
            rat_add(dy_to_rat(e.exact_rel), dy_to_rat(u_cast)),
            rat_mul(dy_to_rat(unnorm.exact_rel), rat_sub(rat_one(), dy_to_rat(u_cast))),
        ),
        rat_le(
            rat_add(
                dy_to_rat(e.exact_abs),
                rat_mul(rat_add(rat_one(), dy_to_rat(unnorm.exact_rel)), dy_to_rat(eta_cast)),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
        rat_le(rat_add(dy_to_rat(e.mag_rel), dy_to_rat(u_cast)), dy_to_rat(unnorm.mag_rel)),
        rat_le(rat_add(dy_to_rat(e.mag_abs), dy_to_rat(eta_cast)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_add(
                rat_add(
                    dy_to_rat(e.max_abs_err),
                    rat_mul(
                        dy_to_rat(u_cast),
                        rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
                    ),
                ),
                dy_to_rat(eta_cast),
            ),
            dy_to_rat(unnorm.max_abs_err),
        ),
    ensures
        env_sound(unnorm, h, y_spec, rat_max(m_star, rat_abs(y_spec))),
{
    lemma_dy_nonneg_iff(u_cast);
    lemma_dy_nonneg_iff(eta_cast);
    let u = dy_to_rat(u_cast);
    let eta = dy_to_rat(eta_cast);
    lemma_rounded_spec_range_bounds(
        dy_to_rat(e.ideal_lo),
        dy_to_rat(e.ideal_hi),
        s_star,
        y_spec,
        u,
        eta,
    );
    let raw_lo = rat_sub(
        dy_to_rat(e.ideal_lo),
        rat_add(rat_mul(rat_abs(dy_to_rat(e.ideal_lo)), u), eta),
    );
    let raw_hi = rat_add(
        dy_to_rat(e.ideal_hi),
        rat_add(rat_mul(rat_abs(dy_to_rat(e.ideal_hi)), u), eta),
    );
    if rat_le(rat_zero(), dy_to_rat(e.ideal_lo)) {
        lemma_rat_le_trans(rat_zero(), dy_to_rat(e.ideal_lo), s_star);
        lemma_rat_le_trans(dy_to_rat(unnorm.ideal_lo), rat_max(raw_lo, rat_zero()), y_spec);
    } else {
        lemma_rat_le_trans(dy_to_rat(unnorm.ideal_lo), raw_lo, y_spec);
    }
    if rat_le(dy_to_rat(e.ideal_hi), rat_zero()) {
        lemma_rat_le_trans(s_star, dy_to_rat(e.ideal_hi), rat_zero());
        lemma_rat_le_trans(y_spec, rat_min(raw_hi, rat_zero()), dy_to_rat(unnorm.ideal_hi));
    } else {
        lemma_rat_le_trans(y_spec, raw_hi, dy_to_rat(unnorm.ideal_hi));
    }
    lemma_rat_max_min_props(m_star, rat_abs(y_spec));
    lemma_ars_mag_range(e, unnorm.mag_hi, u, eta, s_star, y_spec, m_star);
    lemma_ars_max_and_mag_err(
        e,
        unnorm.mag_rel,
        unnorm.mag_abs,
        unnorm.max_abs_err,
        u,
        eta,
        h,
        s_star,
        y_spec,
        m_star,
    );
    lemma_ars_exact_err(e, unnorm.exact_rel, unnorm.exact_abs, u, eta, h, s_star, y_spec, m_star);
}

proof fn lemma_ars_finalize(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    u_cast: CoreDy,
    eta_cast: CoreDy,
)
    requires
        u_cast.m >= 0,
        eta_cast.m >= 0,
        rat_lt(dy_to_rat(u_cast), rat_one()),
        unnorm.exact_rel.m >= 0,
        unnorm.mag_rel.m >= 0,
        unnorm.mag_lo == e.mag_lo,
        ({
            let raw_lo = rat_sub(
                dy_to_rat(e.ideal_lo),
                rat_add(
                    rat_mul(rat_abs(dy_to_rat(e.ideal_lo)), dy_to_rat(u_cast)),
                    dy_to_rat(eta_cast),
                ),
            );
            if rat_le(rat_zero(), dy_to_rat(e.ideal_lo)) {
                rat_le(dy_to_rat(unnorm.ideal_lo), rat_max(raw_lo, rat_zero()))
            } else {
                rat_le(dy_to_rat(unnorm.ideal_lo), raw_lo)
            }
        }),
        ({
            let raw_hi = rat_add(
                dy_to_rat(e.ideal_hi),
                rat_add(
                    rat_mul(rat_abs(dy_to_rat(e.ideal_hi)), dy_to_rat(u_cast)),
                    dy_to_rat(eta_cast),
                ),
            );
            if rat_le(dy_to_rat(e.ideal_hi), rat_zero()) {
                rat_le(rat_min(raw_hi, rat_zero()), dy_to_rat(unnorm.ideal_hi))
            } else {
                rat_le(raw_hi, dy_to_rat(unnorm.ideal_hi))
            }
        }),
        rat_le(rat_zero(), dy_to_rat(e.mag_hi)) ==> rat_le(
            rat_add(
                rat_mul(dy_to_rat(e.mag_hi), rat_add(rat_one(), dy_to_rat(u_cast))),
                dy_to_rat(eta_cast),
            ),
            dy_to_rat(unnorm.mag_hi),
        ),
        rat_le(
            rat_add(dy_to_rat(e.exact_rel), dy_to_rat(u_cast)),
            rat_mul(dy_to_rat(unnorm.exact_rel), rat_sub(rat_one(), dy_to_rat(u_cast))),
        ),
        rat_le(
            rat_add(
                dy_to_rat(e.exact_abs),
                rat_mul(rat_add(rat_one(), dy_to_rat(unnorm.exact_rel)), dy_to_rat(eta_cast)),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
        rat_le(rat_add(dy_to_rat(e.mag_rel), dy_to_rat(u_cast)), dy_to_rat(unnorm.mag_rel)),
        rat_le(rat_add(dy_to_rat(e.mag_abs), dy_to_rat(eta_cast)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_add(
                rat_add(
                    dy_to_rat(e.max_abs_err),
                    rat_mul(
                        dy_to_rat(u_cast),
                        rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
                    ),
                ),
                dy_to_rat(eta_cast),
            ),
            dy_to_rat(unnorm.max_abs_err),
        ),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|h: SpecRat, s_star: SpecRat, y_spec: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(e, h, s_star, m_star) && #[trigger] rat_wf(y_spec) && rat_le(
                rat_abs(rat_sub(y_spec, s_star)),
                rat_add(rat_mul(dy_to_rat(u_cast), rat_abs(s_star)), dy_to_rat(eta_cast)),
            ) && (rat_le(rat_zero(), s_star) ==> rat_le(rat_zero(), y_spec)) && (rat_le(
                s_star,
                rat_zero(),
            ) ==> rat_le(y_spec, rat_zero())) ==> env_sound(
                out,
                h,
                y_spec,
                rat_max(m_star, rat_abs(y_spec)),
            ),
{
    assert forall|h: SpecRat, s_star: SpecRat, y_spec: SpecRat, m_star: SpecRat| #[trigger]
        env_sound(e, h, s_star, m_star) && #[trigger] rat_wf(y_spec) && rat_le(
            rat_abs(rat_sub(y_spec, s_star)),
            rat_add(rat_mul(dy_to_rat(u_cast), rat_abs(s_star)), dy_to_rat(eta_cast)),
        ) && (rat_le(rat_zero(), s_star) ==> rat_le(rat_zero(), y_spec)) && (rat_le(
            s_star,
            rat_zero(),
        ) ==> rat_le(y_spec, rat_zero())) implies env_sound(
        out,
        h,
        y_spec,
        rat_max(m_star, rat_abs(y_spec)),
    ) by {
        lemma_ars_sound_at(e, unnorm, u_cast, eta_cast, h, s_star, y_spec, m_star);
    }
}

/// Re-centers an envelope measured against exact real `s_star` onto rounded spec
/// reference `y_spec` satisfying `|y_spec - s_star| <= u_cast * |s_star| + eta_cast` and sign
/// preservation (`s_star >= 0 ==> y_spec >= 0`, `s_star <= 0 ==> y_spec <= 0`).
/// Fails closed to `None` when `u_cast < 0` or `eta_cast < 0`.
pub fn against_rounded_spec(e: CoreErrorEnvelope, u_cast: CoreDy, eta_cast: CoreDy) -> (res: Option<
    CoreErrorEnvelope,
>)
    ensures
        match res {
            Some(out) => env_wf(out) && (forall|
                h: SpecRat,
                s_star: SpecRat,
                y_spec: SpecRat,
                m_star: SpecRat,
            | #[trigger]
                env_sound(e, h, s_star, m_star) && #[trigger] rat_wf(y_spec) && rat_le(
                    rat_abs(rat_sub(y_spec, s_star)),
                    rat_add(rat_mul(dy_to_rat(u_cast), rat_abs(s_star)), dy_to_rat(eta_cast)),
                ) && (rat_le(rat_zero(), s_star) ==> rat_le(rat_zero(), y_spec)) && (rat_le(
                    s_star,
                    rat_zero(),
                ) ==> rat_le(y_spec, rat_zero())) ==> env_sound(
                    out,
                    h,
                    y_spec,
                    rat_max(m_star, rat_abs(y_spec)),
                )),
            None => true,
        },
{
    if u_cast.m < 0 || eta_cast.m < 0 {
        return None;
    }
    let one = CoreDy::one();
    if !dy_lt(u_cast, one) {
        return None;
    }
    let new_ilo = match ars_compute_ideal_lo(e.ideal_lo, u_cast, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let new_ihi = match ars_compute_ideal_hi(e.ideal_hi, u_cast, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let new_mag_hi = match ars_compute_new_mag_hi(e.mag_hi, u_cast, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let r_ex = match ars_compute_r_ex(e.exact_rel, u_cast) {
        Some(v) => v,
        None => return None,
    };
    let a_ex = match ars_compute_a_ex(e.exact_abs, r_ex, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let r_mag = match dy_add_up(e.mag_rel, u_cast) {
        Some(v) => v,
        None => return None,
    };
    if r_mag.m < 0 {
        return None;
    }
    let a_mag = match dy_add_up(e.mag_abs, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let max_e = match ars_compute_max_e(e, u_cast, eta_cast) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo: new_ilo,
        ideal_hi: new_ihi,
        mag_lo: e.mag_lo,
        mag_hi: new_mag_hi,
        exact_rel: r_ex,
        exact_abs: a_ex,
        mag_rel: r_mag,
        mag_abs: a_mag,
        max_abs_err: max_e,
    };
    let out = match core_env_tighten(unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_ars_finalize(e, unnorm, out, u_cast, eta_cast);
    }
    Some(out)
}

} // verus!
