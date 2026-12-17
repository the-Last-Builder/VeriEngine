//! MMA BFMA step truncation & output rounding combinator (`err_mma_step`).
use super::compose::*;
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

fn mma_fma_up(a: CoreDy, b: CoreDy, c: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_le(
                rat_add(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(c)),
                dy_to_rat(r),
            ) && rat_le(rat_add(dy_to_rat(c), rat_mul(dy_to_rat(a), dy_to_rat(b))), dy_to_rat(r)),
            None => true,
        },
{
    let prod = match dy_mul_up(a, b) {
        Some(v) => v,
        None => return None,
    };
    let sum = match dy_add_up(prod, c) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_add_le_compat(
            rat_mul(dy_to_rat(a), dy_to_rat(b)),
            dy_to_rat(prod),
            dy_to_rat(c),
            dy_to_rat(c),
        );
        lemma_rat_le_trans(
            rat_add(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(c)),
            rat_add(dy_to_rat(prod), dy_to_rat(c)),
            dy_to_rat(sum),
        );
        lemma_rat_add_comm(dy_to_rat(c), rat_mul(dy_to_rat(a), dy_to_rat(b)));
        lemma_rat_le_trans(
            rat_add(dy_to_rat(c), rat_mul(dy_to_rat(a), dy_to_rat(b))),
            rat_add(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(c)),
            dy_to_rat(sum),
        );
    }
    Some(sum)
}

fn mma_step_max_err(
    q: CoreDy,
    step_rel: CoreDy,
    step_abs_eff: CoreDy,
    mag_hi: CoreDy,
    e_max: CoreDy,
) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(max_abs_err) => rat_le(
                rat_add(
                    rat_add(
                        rat_mul(dy_to_rat(step_rel), dy_to_rat(mag_hi)),
                        rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
                    ),
                    dy_to_rat(step_abs_eff),
                ),
                dy_to_rat(max_abs_err),
            ),
            None => true,
        },
{
    let sr_mh = match dy_mul_up(step_rel, mag_hi) {
        Some(v) => v,
        None => return None,
    };
    let q_me = match dy_mul_up(q, e_max) {
        Some(v) => v,
        None => return None,
    };
    let me1 = match dy_add_up(sr_mh, q_me) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match dy_add_up(me1, step_abs_eff) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_add_le_compat(
            rat_mul(dy_to_rat(step_rel), dy_to_rat(mag_hi)),
            dy_to_rat(sr_mh),
            rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
            dy_to_rat(q_me),
        );
        lemma_rat_le_trans(
            rat_add(
                rat_mul(dy_to_rat(step_rel), dy_to_rat(mag_hi)),
                rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
            ),
            rat_add(dy_to_rat(sr_mh), dy_to_rat(q_me)),
            dy_to_rat(me1),
        );
        lemma_rat_add_le_compat(
            rat_add(
                rat_mul(dy_to_rat(step_rel), dy_to_rat(mag_hi)),
                rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
            ),
            dy_to_rat(me1),
            dy_to_rat(step_abs_eff),
            dy_to_rat(step_abs_eff),
        );
        lemma_rat_le_trans(
            rat_add(
                rat_add(
                    rat_mul(dy_to_rat(step_rel), dy_to_rat(mag_hi)),
                    rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
                ),
                dy_to_rat(step_abs_eff),
            ),
            rat_add(dy_to_rat(me1), dy_to_rat(step_abs_eff)),
            dy_to_rat(max_abs_err),
        );
    }
    Some(max_abs_err)
}

proof fn lemma_mma_step_dh_bound(
    h: SpecRat,
    z: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
    sr: SpecRat,
    sa: SpecRat,
    rq: SpecRat,
)
    requires
        rat_wf(h),
        rat_wf(z),
        rat_wf(x_star),
        rat_wf(m_star),
        rat_wf(sr),
        rat_wf(sa),
        rat_wf(rq),
        rat_le(rat_zero(), sr),
        rat_le(rat_add(rat_one(), sr), rq),
        rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(rat_mul(sr, rat_add(m_star, rat_abs(rat_sub(z, x_star)))), sa),
        ),
    ensures
        rat_le(
            rat_abs(rat_sub(h, x_star)),
            rat_add(rat_add(rat_mul(sr, m_star), rat_mul(rq, rat_abs(rat_sub(z, x_star)))), sa),
        ),
{
    let dhz = rat_abs(rat_sub(h, z));
    let dz = rat_abs(rat_sub(z, x_star));
    let dh = rat_abs(rat_sub(h, x_star));
    lemma_rat_abs_props(rat_sub(z, x_star), dz);
    lemma_rat_abs_sub_triangle(h, z, x_star);
    lemma_rat_mul_distrib_add_left(sr, m_star, dz);
    lemma_rat_add_le_compat(
        rat_mul(sr, rat_add(m_star, dz)),
        rat_add(rat_mul(sr, m_star), rat_mul(sr, dz)),
        sa,
        sa,
    );
    lemma_rat_le_trans(
        dhz,
        rat_add(rat_mul(sr, rat_add(m_star, dz)), sa),
        rat_add(rat_add(rat_mul(sr, m_star), rat_mul(sr, dz)), sa),
    );
    lemma_rat_add_le_compat(
        dhz,
        rat_add(rat_add(rat_mul(sr, m_star), rat_mul(sr, dz)), sa),
        dz,
        dz,
    );
    lemma_rat_le_trans(
        dh,
        rat_add(dhz, dz),
        rat_add(rat_add(rat_add(rat_mul(sr, m_star), rat_mul(sr, dz)), sa), dz),
    );
    // Collect `dz + sr * dz <= rq * dz`.
    let a_t = rat_mul(sr, m_star);
    let b_t = rat_mul(sr, dz);
    lemma_rat_mul_le_nonneg(dz, rat_add(rat_one(), sr), rq);
    lemma_rat_mul_comm(rat_add(rat_one(), sr), dz);
    lemma_rat_mul_distrib_add_left(dz, rat_one(), sr);
    lemma_rat_mul_one_zero(dz);
    lemma_rat_mul_comm(dz, sr);
    lemma_rat_add_le_compat(dz, rat_mul(dz, rat_one()), b_t, rat_mul(dz, sr));
    lemma_rat_le_trans(
        rat_add(dz, b_t),
        rat_add(rat_mul(dz, rat_one()), rat_mul(dz, sr)),
        rat_mul(dz, rat_add(rat_one(), sr)),
    );
    lemma_rat_le_trans(
        rat_add(dz, b_t),
        rat_mul(dz, rat_add(rat_one(), sr)),
        rat_mul(rat_add(rat_one(), sr), dz),
    );
    lemma_rat_le_trans(rat_add(dz, b_t), rat_mul(rat_add(rat_one(), sr), dz), rat_mul(rq, dz));
    let lhs_r = rat_add(rat_add(rat_add(a_t, b_t), sa), dz);
    let mid_r = rat_add(rat_add(a_t, rat_add(dz, b_t)), sa);
    lemma_rat_add_rot3(rat_add(a_t, b_t), sa, dz);
    lemma_rat_add_assoc(a_t, b_t, dz);
    lemma_rat_add_comm(b_t, dz);
    lemma_rat_add_congr(a_t, a_t, rat_add(b_t, dz), rat_add(dz, b_t));
    lemma_rat_eq_trans(
        rat_add(rat_add(a_t, b_t), dz),
        rat_add(a_t, rat_add(b_t, dz)),
        rat_add(a_t, rat_add(dz, b_t)),
    );
    lemma_rat_add_congr(rat_add(rat_add(a_t, b_t), dz), rat_add(a_t, rat_add(dz, b_t)), sa, sa);
    lemma_rat_eq_trans(lhs_r, rat_add(rat_add(rat_add(a_t, b_t), dz), sa), mid_r);
    lemma_rat_add_le_compat(a_t, a_t, rat_add(dz, b_t), rat_mul(rq, dz));
    lemma_rat_add_le_compat(rat_add(a_t, rat_add(dz, b_t)), rat_add(a_t, rat_mul(rq, dz)), sa, sa);
    lemma_rat_le_trans(lhs_r, mid_r, rat_add(rat_add(a_t, rat_mul(rq, dz)), sa));
    lemma_rat_le_trans(dh, lhs_r, rat_add(rat_add(a_t, rat_mul(rq, dz)), sa));
}

proof fn lemma_err_mma_step_maxe_and_exact(
    dh: SpecRat,
    dz: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
    sr: SpecRat,
    sa: SpecRat,
    rq: SpecRat,
    mag_hi: SpecRat,
    in_maxe: SpecRat,
    out_mag_rel: SpecRat,
    out_mag_abs: SpecRat,
    out_exact_rel: SpecRat,
    out_exact_abs: SpecRat,
    out_maxe: SpecRat,
    same_sign_terms: bool,
)
    requires
        rat_wf(dh),
        rat_wf(dz),
        rat_wf(x_star),
        rat_wf(m_star),
        rat_wf(sr),
        rat_wf(sa),
        rat_wf(rq),
        rat_wf(mag_hi),
        rat_wf(in_maxe),
        rat_wf(out_mag_rel),
        rat_wf(out_mag_abs),
        rat_wf(out_exact_rel),
        rat_wf(out_exact_abs),
        rat_wf(out_maxe),
        rat_le(rat_zero(), sr),
        rat_le(rat_add(rat_one(), sr), rq),
        rat_le(m_star, mag_hi),
        rat_le(dz, in_maxe),
        rat_le(dh, rat_add(rat_add(rat_mul(sr, m_star), rat_mul(rq, dz)), sa)),
        rat_le(dh, rat_add(rat_mul(out_mag_rel, m_star), out_mag_abs)),
        rat_le(rat_add(rat_add(rat_mul(sr, mag_hi), rat_mul(rq, in_maxe)), sa), out_maxe),
        same_sign_terms ==> (rat_eq(m_star, rat_abs(x_star)) && out_exact_rel == out_mag_rel
            && out_exact_abs == out_mag_abs),
        !same_sign_terms ==> (rat_eq(out_exact_rel, rat_zero()) && out_exact_abs == out_maxe),
    ensures
        rat_le(dh, out_maxe),
        rat_le(dh, rat_add(rat_mul(out_exact_rel, rat_abs(x_star)), out_exact_abs)),
{
    lemma_rat_from_int_order(0, 1);
    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), sr);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(rat_one(), sr));
    lemma_rat_le_trans(rat_zero(), rat_add(rat_one(), sr), rq);
    lemma_rat_mul_le_nonneg(sr, m_star, mag_hi);
    lemma_rat_mul_le_nonneg(rq, dz, in_maxe);
    lemma_rat_add_le_compat(
        rat_mul(sr, m_star),
        rat_mul(sr, mag_hi),
        rat_mul(rq, dz),
        rat_mul(rq, in_maxe),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_mul(sr, m_star), rat_mul(rq, dz)),
        rat_add(rat_mul(sr, mag_hi), rat_mul(rq, in_maxe)),
        sa,
        sa,
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(sr, m_star), rat_mul(rq, dz)), sa),
        rat_add(rat_add(rat_mul(sr, mag_hi), rat_mul(rq, in_maxe)), sa),
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(sr, mag_hi), rat_mul(rq, in_maxe)), sa),
        out_maxe,
    );

    if same_sign_terms {
        lemma_rat_mul_congr(out_mag_rel, out_mag_rel, m_star, rat_abs(x_star));
        lemma_rat_add_le_compat(
            rat_mul(out_mag_rel, m_star),
            rat_mul(out_mag_rel, rat_abs(x_star)),
            out_mag_abs,
            out_mag_abs,
        );
        lemma_rat_le_trans(
            dh,
            rat_add(rat_mul(out_mag_rel, m_star), out_mag_abs),
            rat_add(rat_mul(out_mag_rel, rat_abs(x_star)), out_mag_abs),
        );
    } else {
        lemma_rat_mul_congr(out_exact_rel, rat_zero(), rat_abs(x_star), rat_abs(x_star));
        lemma_rat_mul_one_zero(rat_abs(x_star));
        lemma_rat_eq_trans(
            rat_mul(out_exact_rel, rat_abs(x_star)),
            rat_mul(rat_zero(), rat_abs(x_star)),
            rat_zero(),
        );
        lemma_rat_add_zero(out_maxe);
        lemma_rat_add_le_compat(
            rat_zero(),
            rat_mul(out_exact_rel, rat_abs(x_star)),
            out_maxe,
            out_maxe,
        );
        lemma_rat_le_trans(dh, out_maxe, rat_add(rat_zero(), out_maxe));
        lemma_rat_le_trans(
            dh,
            rat_add(rat_zero(), out_maxe),
            rat_add(rat_mul(out_exact_rel, rat_abs(x_star)), out_maxe),
        );
    }
}

proof fn lemma_err_mma_step_sound_at(
    sum: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    step_rel: CoreDy,
    step_abs_eff: CoreDy,
    same_sign_terms: bool,
    q: CoreDy,
    h: SpecRat,
    z: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
)
    requires
        step_rel.m >= 0,
        step_abs_eff.m >= 0,
        env_sound(sum, z, x_star, m_star),
        rat_wf(h),
        rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(
                rat_mul(dy_to_rat(step_rel), rat_add(m_star, rat_abs(rat_sub(z, x_star)))),
                dy_to_rat(step_abs_eff),
            ),
        ),
        same_sign_terms ==> rat_eq(m_star, rat_abs(x_star)),
        unnorm.ideal_lo == sum.ideal_lo,
        unnorm.ideal_hi == sum.ideal_hi,
        unnorm.mag_lo == sum.mag_lo,
        unnorm.mag_hi == sum.mag_hi,
        rat_le(rat_add(rat_one(), dy_to_rat(step_rel)), dy_to_rat(q)),
        rat_le(
            rat_add(dy_to_rat(step_rel), rat_mul(dy_to_rat(q), dy_to_rat(sum.mag_rel))),
            dy_to_rat(unnorm.mag_rel),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(q), dy_to_rat(sum.mag_abs)), dy_to_rat(step_abs_eff)),
            dy_to_rat(unnorm.mag_abs),
        ),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(dy_to_rat(step_rel), dy_to_rat(sum.mag_hi)),
                    rat_mul(dy_to_rat(q), dy_to_rat(sum.max_abs_err)),
                ),
                dy_to_rat(step_abs_eff),
            ),
            dy_to_rat(unnorm.max_abs_err),
        ),
        same_sign_terms ==> (unnorm.exact_rel == unnorm.mag_rel && unnorm.exact_abs
            == unnorm.mag_abs),
        !same_sign_terms ==> (rat_eq(dy_to_rat(unnorm.exact_rel), rat_zero()) && unnorm.exact_abs
            == unnorm.max_abs_err),
    ensures
        env_sound(unnorm, h, x_star, m_star),
{
    lemma_dy_nonneg_iff(step_rel);
    lemma_dy_nonneg_iff(step_abs_eff);
    let sr = dy_to_rat(step_rel);
    let sa = dy_to_rat(step_abs_eff);
    let rq = dy_to_rat(q);
    let dz = rat_abs(rat_sub(z, x_star));
    let dh = rat_abs(rat_sub(h, x_star));
    lemma_rat_abs_props(x_star, m_star);
    lemma_rat_le_trans(rat_zero(), rat_abs(x_star), m_star);
    lemma_mma_step_dh_bound(h, z, x_star, m_star, sr, sa, rq);
    lemma_compose_local_step(
        dh,
        dz,
        m_star,
        sr,
        sa,
        rq,
        dy_to_rat(sum.mag_rel),
        dy_to_rat(sum.mag_abs),
        rat_mul(rq, dy_to_rat(sum.mag_rel)),
        dy_to_rat(unnorm.mag_rel),
        rat_mul(rq, dy_to_rat(sum.mag_abs)),
        dy_to_rat(unnorm.mag_abs),
    );
    lemma_err_mma_step_maxe_and_exact(
        dh,
        dz,
        x_star,
        m_star,
        sr,
        sa,
        rq,
        dy_to_rat(sum.mag_hi),
        dy_to_rat(sum.max_abs_err),
        dy_to_rat(unnorm.mag_rel),
        dy_to_rat(unnorm.mag_abs),
        dy_to_rat(unnorm.exact_rel),
        dy_to_rat(unnorm.exact_abs),
        dy_to_rat(unnorm.max_abs_err),
        same_sign_terms,
    );
}

proof fn lemma_err_mma_step_finalize(
    sum: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    step_rel: CoreDy,
    step_abs_eff: CoreDy,
    same_sign_terms: bool,
    q: CoreDy,
)
    requires
        step_rel.m >= 0,
        step_abs_eff.m >= 0,
        unnorm.ideal_lo == sum.ideal_lo,
        unnorm.ideal_hi == sum.ideal_hi,
        unnorm.mag_lo == sum.mag_lo,
        unnorm.mag_hi == sum.mag_hi,
        rat_le(rat_add(rat_one(), dy_to_rat(step_rel)), dy_to_rat(q)),
        rat_le(
            rat_add(dy_to_rat(step_rel), rat_mul(dy_to_rat(q), dy_to_rat(sum.mag_rel))),
            dy_to_rat(unnorm.mag_rel),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(q), dy_to_rat(sum.mag_abs)), dy_to_rat(step_abs_eff)),
            dy_to_rat(unnorm.mag_abs),
        ),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(dy_to_rat(step_rel), dy_to_rat(sum.mag_hi)),
                    rat_mul(dy_to_rat(q), dy_to_rat(sum.max_abs_err)),
                ),
                dy_to_rat(step_abs_eff),
            ),
            dy_to_rat(unnorm.max_abs_err),
        ),
        same_sign_terms ==> (unnorm.exact_rel == unnorm.mag_rel && unnorm.exact_abs
            == unnorm.mag_abs),
        !same_sign_terms ==> (rat_eq(dy_to_rat(unnorm.exact_rel), rat_zero()) && unnorm.exact_abs
            == unnorm.max_abs_err),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|h: SpecRat, z: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(sum, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
                rat_abs(rat_sub(h, z)),
                rat_add(
                    rat_mul(dy_to_rat(step_rel), rat_add(m_star, rat_abs(rat_sub(z, x_star)))),
                    dy_to_rat(step_abs_eff),
                ),
            ) && (same_sign_terms ==> rat_eq(m_star, rat_abs(x_star))) ==> env_sound(
                out,
                h,
                x_star,
                m_star,
            ),
{
    assert forall|h: SpecRat, z: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
        env_sound(sum, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(
                rat_mul(dy_to_rat(step_rel), rat_add(m_star, rat_abs(rat_sub(z, x_star)))),
                dy_to_rat(step_abs_eff),
            ),
        ) && (same_sign_terms ==> rat_eq(m_star, rat_abs(x_star))) implies env_sound(
        out,
        h,
        x_star,
        m_star,
    ) by {
        lemma_err_mma_step_sound_at(
            sum,
            unnorm,
            step_rel,
            step_abs_eff,
            same_sign_terms,
            q,
            h,
            z,
            x_star,
            m_star,
        );
    }
}

/// Applies one `mma.sync` BFMA step's pre-cancellation truncation and output rounding
/// error `|h - z| <= step_rel * (m_star + |z - x_star|) + step_abs_eff` to unrounded `sum`.
/// This is conditional arithmetic: the coefficients do not establish a hardware bound.
/// A physical step must independently justify both terms, including subnormal error.
/// Fails closed to `None` when `step_rel < 0` or `step_abs_eff < 0`.
pub fn err_mma_step(
    sum: CoreErrorEnvelope,
    step_rel: CoreDy,
    step_abs_eff: CoreDy,
    same_sign_terms: bool,
) -> (res: Option<CoreErrorEnvelope>)
    ensures
        match res {
            Some(out) => env_wf(out) && (forall|
                h: SpecRat,
                z: SpecRat,
                x_star: SpecRat,
                m_star: SpecRat,
            | #[trigger]
                env_sound(sum, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
                    rat_abs(rat_sub(h, z)),
                    rat_add(
                        rat_mul(dy_to_rat(step_rel), rat_add(m_star, rat_abs(rat_sub(z, x_star)))),
                        dy_to_rat(step_abs_eff),
                    ),
                ) && (same_sign_terms ==> rat_eq(m_star, rat_abs(x_star))) ==> env_sound(
                    out,
                    h,
                    x_star,
                    m_star,
                )),
            None => true,
        },
{
    if step_rel.m < 0 || step_abs_eff.m < 0 {
        return None;
    }
    let one = core_dy_one();
    let z = core_dy_zero();
    let q = match dy_add_up(one, step_rel) {
        Some(v) => v,
        None => return None,
    };
    let mag_rel = match mma_fma_up(q, sum.mag_rel, step_rel) {
        Some(v) => v,
        None => return None,
    };
    let mag_abs = match mma_fma_up(q, sum.mag_abs, step_abs_eff) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match mma_step_max_err(
        q,
        step_rel,
        step_abs_eff,
        sum.mag_hi,
        sum.max_abs_err,
    ) {
        Some(v) => v,
        None => return None,
    };
    let exact_rel = if same_sign_terms {
        mag_rel
    } else {
        z
    };
    let exact_abs = if same_sign_terms {
        mag_abs
    } else {
        max_abs_err
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo: sum.ideal_lo,
        ideal_hi: sum.ideal_hi,
        mag_lo: sum.mag_lo,
        mag_hi: sum.mag_hi,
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
        lemma_err_mma_step_finalize(sum, unnorm, out, step_rel, step_abs_eff, same_sign_terms, q);
    }
    Some(out)
}

} // verus!
