//! Local hardware rounding/SFU error composition (`compose_local_error`).
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

/// Helper proving `(dr * scale + q * dz) + da <= r_out * scale + a_out`.
pub(super) proof fn lemma_compose_local_step(
    dh: SpecRat,
    dz: SpecRat,
    scale: SpecRat,
    dr: SpecRat,
    da: SpecRat,
    q: SpecRat,
    r_in: SpecRat,
    a_in: SpecRat,
    q_r: SpecRat,
    r_out: SpecRat,
    q_a: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dh),
        rat_wf(dz),
        rat_wf(scale),
        rat_wf(dr),
        rat_wf(da),
        rat_wf(q),
        rat_wf(r_in),
        rat_wf(a_in),
        rat_wf(q_r),
        rat_wf(r_out),
        rat_wf(q_a),
        rat_wf(a_out),
        rat_le(rat_zero(), scale),
        rat_le(rat_zero(), dr),
        rat_le(rat_add(rat_one(), dr), q),
        rat_le(dh, rat_add(rat_add(rat_mul(dr, scale), rat_mul(q, dz)), da)),
        rat_le(dz, rat_add(rat_mul(r_in, scale), a_in)),
        rat_le(rat_mul(q, r_in), q_r),
        rat_le(rat_add(dr, q_r), r_out),
        rat_le(rat_mul(q, a_in), q_a),
        rat_le(rat_add(q_a, da), a_out),
    ensures
        rat_le(dh, rat_add(rat_mul(r_out, scale), a_out)),
{
    lemma_rat_from_int_order(0, 1);
    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), dr);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(rat_one(), dr));
    lemma_rat_le_trans(rat_zero(), rat_add(rat_one(), dr), q);

    lemma_rat_mul_le_nonneg(q, dz, rat_add(rat_mul(r_in, scale), a_in));
    lemma_rat_mul_distrib_add_left(q, rat_mul(r_in, scale), a_in);
    lemma_rat_mul_assoc(q, r_in, scale);
    lemma_rat_eq_sym(rat_mul(rat_mul(q, r_in), scale), rat_mul(q, rat_mul(r_in, scale)));
    lemma_rat_mul_le_nonneg(scale, rat_mul(q, r_in), q_r);
    lemma_rat_le_trans(
        rat_mul(q, rat_mul(r_in, scale)),
        rat_mul(rat_mul(q, r_in), scale),
        rat_mul(q_r, scale),
    );
    lemma_rat_add_le_compat(
        rat_mul(q, rat_mul(r_in, scale)),
        rat_mul(q_r, scale),
        rat_mul(q, a_in),
        q_a,
    );
    lemma_rat_le_trans(
        rat_mul(q, dz),
        rat_mul(q, rat_add(rat_mul(r_in, scale), a_in)),
        rat_add(rat_mul(q, rat_mul(r_in, scale)), rat_mul(q, a_in)),
    );
    lemma_rat_le_trans(
        rat_mul(q, dz),
        rat_add(rat_mul(q, rat_mul(r_in, scale)), rat_mul(q, a_in)),
        rat_add(rat_mul(q_r, scale), q_a),
    );
    lemma_rat_add_le_compat(
        rat_mul(dr, scale),
        rat_mul(dr, scale),
        rat_mul(q, dz),
        rat_add(rat_mul(q_r, scale), q_a),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_mul(dr, scale), rat_mul(q, dz)),
        rat_add(rat_mul(dr, scale), rat_add(rat_mul(q_r, scale), q_a)),
        da,
        da,
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(dr, scale), rat_mul(q, dz)), da),
        rat_add(rat_add(rat_mul(dr, scale), rat_add(rat_mul(q_r, scale), q_a)), da),
    );
    lemma_compose_regroup_eq(dr, q_r, scale, q_a, da);
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(dr, scale), rat_add(rat_mul(q_r, scale), q_a)), da),
        rat_add(rat_mul(rat_add(dr, q_r), scale), rat_add(q_a, da)),
    );
    lemma_affine_err_monotone(dh, scale, rat_add(dr, q_r), rat_add(q_a, da), r_out, a_out);
}

proof fn lemma_compose_regroup_eq(
    dr: SpecRat,
    q_r: SpecRat,
    scale: SpecRat,
    q_a: SpecRat,
    da: SpecRat,
)
    requires
        rat_wf(dr),
        rat_wf(q_r),
        rat_wf(scale),
        rat_wf(q_a),
        rat_wf(da),
    ensures
        rat_eq(
            rat_add(rat_add(rat_mul(dr, scale), rat_add(rat_mul(q_r, scale), q_a)), da),
            rat_add(rat_mul(rat_add(dr, q_r), scale), rat_add(q_a, da)),
        ),
{
    let t_dr = rat_mul(dr, scale);
    let t_qr = rat_mul(q_r, scale);
    lemma_rat_add_assoc(t_dr, t_qr, q_a);
    lemma_rat_eq_sym(rat_add(rat_add(t_dr, t_qr), q_a), rat_add(t_dr, rat_add(t_qr, q_a)));
    lemma_rat_add_congr(
        rat_add(t_dr, rat_add(t_qr, q_a)),
        rat_add(rat_add(t_dr, t_qr), q_a),
        da,
        da,
    );
    lemma_rat_add_assoc(rat_add(t_dr, t_qr), q_a, da);
    lemma_rat_mul_distrib_add_right(dr, q_r, scale);
    lemma_rat_eq_sym(rat_mul(rat_add(dr, q_r), scale), rat_add(t_dr, t_qr));
    lemma_rat_add_congr(
        rat_add(t_dr, t_qr),
        rat_mul(rat_add(dr, q_r), scale),
        rat_add(q_a, da),
        rat_add(q_a, da),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(t_dr, rat_add(t_qr, q_a)), da),
        rat_add(rat_add(rat_add(t_dr, t_qr), q_a), da),
        rat_add(rat_add(t_dr, t_qr), rat_add(q_a, da)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(t_dr, rat_add(t_qr, q_a)), da),
        rat_add(rat_add(t_dr, t_qr), rat_add(q_a, da)),
        rat_add(rat_mul(rat_add(dr, q_r), scale), rat_add(q_a, da)),
    );
}

fn dy_fma_up(a: CoreDy, b: CoreDy, c: CoreDy) -> (res: Option<CoreDy>)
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

fn compose_local_max_err(
    q: CoreDy,
    delta_rel: CoreDy,
    delta_abs: CoreDy,
    i_max: CoreDy,
    e_max: CoreDy,
) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(max_abs_err) => rat_le(
                rat_add(
                    rat_add(
                        rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
                        rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
                    ),
                    dy_to_rat(delta_abs),
                ),
                dy_to_rat(max_abs_err),
            ),
            None => true,
        },
{
    let dr_im = match dy_mul_up(delta_rel, i_max) {
        Some(v) => v,
        None => return None,
    };
    let q_me = match dy_mul_up(q, e_max) {
        Some(v) => v,
        None => return None,
    };
    let me1 = match dy_add_up(dr_im, q_me) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match dy_add_up(me1, delta_abs) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_add_le_compat(
            rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
            dy_to_rat(dr_im),
            rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
            dy_to_rat(q_me),
        );
        lemma_rat_le_trans(
            rat_add(
                rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
                rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
            ),
            rat_add(dy_to_rat(dr_im), dy_to_rat(q_me)),
            dy_to_rat(me1),
        );
        lemma_rat_add_le_compat(
            rat_add(
                rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
                rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
            ),
            dy_to_rat(me1),
            dy_to_rat(delta_abs),
            dy_to_rat(delta_abs),
        );
        lemma_rat_le_trans(
            rat_add(
                rat_add(
                    rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
                    rat_mul(dy_to_rat(q), dy_to_rat(e_max)),
                ),
                dy_to_rat(delta_abs),
            ),
            rat_add(dy_to_rat(me1), dy_to_rat(delta_abs)),
            dy_to_rat(max_abs_err),
        );
    }
    Some(max_abs_err)
}

proof fn lemma_compose_dh_collect_dz(
    a_t: SpecRat,
    dr: SpecRat,
    da: SpecRat,
    rq: SpecRat,
    dz: SpecRat,
)
    requires
        rat_wf(a_t),
        rat_wf(dr),
        rat_wf(da),
        rat_wf(rq),
        rat_wf(dz),
        rat_le(rat_zero(), dz),
        rat_le(rat_add(rat_one(), dr), rq),
    ensures
        rat_le(
            rat_add(rat_add(rat_add(a_t, rat_mul(dr, dz)), da), dz),
            rat_add(rat_add(a_t, rat_mul(rq, dz)), da),
        ),
{
    let b_t = rat_mul(dr, dz);
    lemma_rat_mul_le_nonneg(dz, rat_add(rat_one(), dr), rq);
    lemma_rat_mul_comm(rat_add(rat_one(), dr), dz);
    lemma_rat_mul_distrib_add_left(dz, rat_one(), dr);
    lemma_rat_mul_one_zero(dz);
    lemma_rat_mul_comm(dz, dr);
    lemma_rat_add_le_compat(dz, rat_mul(dz, rat_one()), b_t, rat_mul(dz, dr));
    lemma_rat_le_trans(
        rat_add(dz, b_t),
        rat_add(rat_mul(dz, rat_one()), rat_mul(dz, dr)),
        rat_mul(dz, rat_add(rat_one(), dr)),
    );
    lemma_rat_le_trans(
        rat_add(dz, b_t),
        rat_mul(dz, rat_add(rat_one(), dr)),
        rat_mul(rat_add(rat_one(), dr), dz),
    );
    lemma_rat_le_trans(rat_add(dz, b_t), rat_mul(rat_add(rat_one(), dr), dz), rat_mul(rq, dz));
    let lhs_r = rat_add(rat_add(rat_add(a_t, b_t), da), dz);
    let mid_r = rat_add(rat_add(a_t, rat_add(dz, b_t)), da);
    lemma_rat_add_rot3(rat_add(a_t, b_t), da, dz);
    lemma_rat_add_assoc(a_t, b_t, dz);
    lemma_rat_add_comm(b_t, dz);
    lemma_rat_add_congr(a_t, a_t, rat_add(b_t, dz), rat_add(dz, b_t));
    lemma_rat_eq_trans(
        rat_add(rat_add(a_t, b_t), dz),
        rat_add(a_t, rat_add(b_t, dz)),
        rat_add(a_t, rat_add(dz, b_t)),
    );
    lemma_rat_add_congr(rat_add(rat_add(a_t, b_t), dz), rat_add(a_t, rat_add(dz, b_t)), da, da);
    lemma_rat_eq_trans(lhs_r, rat_add(rat_add(rat_add(a_t, b_t), dz), da), mid_r);
    lemma_rat_add_le_compat(a_t, a_t, rat_add(dz, b_t), rat_mul(rq, dz));
    lemma_rat_add_le_compat(rat_add(a_t, rat_add(dz, b_t)), rat_add(a_t, rat_mul(rq, dz)), da, da);
    lemma_rat_le_trans(lhs_r, mid_r, rat_add(rat_add(a_t, rat_mul(rq, dz)), da));
}

proof fn lemma_compose_local_dh_bound(
    h: SpecRat,
    z: SpecRat,
    x_star: SpecRat,
    dr: SpecRat,
    da: SpecRat,
    rq: SpecRat,
)
    requires
        rat_wf(h),
        rat_wf(z),
        rat_wf(x_star),
        rat_wf(dr),
        rat_wf(da),
        rat_wf(rq),
        rat_le(rat_zero(), dr),
        rat_le(rat_add(rat_one(), dr), rq),
        rat_le(rat_abs(rat_sub(h, z)), rat_add(rat_mul(dr, rat_abs(z)), da)),
    ensures
        rat_le(
            rat_abs(rat_sub(h, x_star)),
            rat_add(
                rat_add(rat_mul(dr, rat_abs(x_star)), rat_mul(rq, rat_abs(rat_sub(z, x_star)))),
                da,
            ),
        ),
{
    let dz = rat_abs(rat_sub(z, x_star));
    let dh = rat_abs(rat_sub(h, x_star));
    let dhz = rat_abs(rat_sub(h, z));
    let ax = rat_abs(x_star);
    lemma_rat_abs_props(z, ax);
    lemma_rat_abs_props(rat_sub(z, x_star), dz);
    lemma_rat_abs_sub_triangle(h, z, x_star);
    lemma_rat_sub_add_cancel(z, x_star);
    lemma_rat_abs_triangle(rat_sub(z, x_star), x_star);
    lemma_rat_add_comm(dz, ax);
    let z2 = rat_add(rat_sub(z, x_star), x_star);
    lemma_rat_eq_sym(z2, z);
    lemma_rat_abs_congr(z, z2);
    lemma_rat_eq_le_congr(rat_abs(z), rat_abs(z2), rat_add(dz, ax), rat_add(dz, ax));
    lemma_rat_le_trans(rat_abs(z), rat_add(dz, ax), rat_add(ax, dz));

    lemma_rat_mul_le_nonneg(dr, rat_abs(z), rat_add(ax, dz));
    lemma_rat_mul_distrib_add_left(dr, ax, dz);
    lemma_rat_le_trans(
        rat_mul(dr, rat_abs(z)),
        rat_mul(dr, rat_add(ax, dz)),
        rat_add(rat_mul(dr, ax), rat_mul(dr, dz)),
    );
    lemma_rat_add_le_compat(
        rat_mul(dr, rat_abs(z)),
        rat_add(rat_mul(dr, ax), rat_mul(dr, dz)),
        da,
        da,
    );
    lemma_rat_le_trans(
        dhz,
        rat_add(rat_mul(dr, rat_abs(z)), da),
        rat_add(rat_add(rat_mul(dr, ax), rat_mul(dr, dz)), da),
    );
    lemma_rat_add_le_compat(dhz, rat_add(rat_add(rat_mul(dr, ax), rat_mul(dr, dz)), da), dz, dz);
    lemma_rat_le_trans(
        dh,
        rat_add(dhz, dz),
        rat_add(rat_add(rat_add(rat_mul(dr, ax), rat_mul(dr, dz)), da), dz),
    );
    lemma_compose_dh_collect_dz(rat_mul(dr, ax), dr, da, rq, dz);
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_add(rat_mul(dr, ax), rat_mul(dr, dz)), da), dz),
        rat_add(rat_add(rat_mul(dr, ax), rat_mul(rq, dz)), da),
    );
}

proof fn lemma_compose_local_sound_at(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    delta_rel: CoreDy,
    delta_abs: CoreDy,
    q: CoreDy,
    i_max: CoreDy,
    h: SpecRat,
    z: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
)
    requires
        delta_rel.m >= 0,
        delta_abs.m >= 0,
        env_sound(e, z, x_star, m_star),
        rat_wf(h),
        rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(rat_mul(dy_to_rat(delta_rel), rat_abs(z)), dy_to_rat(delta_abs)),
        ),
        unnorm.ideal_lo == e.ideal_lo,
        unnorm.ideal_hi == e.ideal_hi,
        unnorm.mag_lo == e.mag_lo,
        unnorm.mag_hi == e.mag_hi,
        rat_le(rat_add(rat_one(), dy_to_rat(delta_rel)), dy_to_rat(q)),
        rat_eq(
            dy_to_rat(i_max),
            rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
        ),
        rat_le(
            rat_add(dy_to_rat(delta_rel), rat_mul(dy_to_rat(q), dy_to_rat(e.exact_rel))),
            dy_to_rat(unnorm.exact_rel),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(q), dy_to_rat(e.exact_abs)), dy_to_rat(delta_abs)),
            dy_to_rat(unnorm.exact_abs),
        ),
        rat_le(
            rat_add(dy_to_rat(delta_rel), rat_mul(dy_to_rat(q), dy_to_rat(e.mag_rel))),
            dy_to_rat(unnorm.mag_rel),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(q), dy_to_rat(e.mag_abs)), dy_to_rat(delta_abs)),
            dy_to_rat(unnorm.mag_abs),
        ),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
                    rat_mul(dy_to_rat(q), dy_to_rat(e.max_abs_err)),
                ),
                dy_to_rat(delta_abs),
            ),
            dy_to_rat(unnorm.max_abs_err),
        ),
    ensures
        env_sound(unnorm, h, x_star, m_star),
{
    lemma_dy_nonneg_iff(delta_rel);
    lemma_dy_nonneg_iff(delta_abs);
    let dr = dy_to_rat(delta_rel);
    let da = dy_to_rat(delta_abs);
    let rq = dy_to_rat(q);
    let dz = rat_abs(rat_sub(z, x_star));
    let dh = rat_abs(rat_sub(h, x_star));
    let ax = rat_abs(x_star);
    lemma_rat_abs_props(x_star, m_star);
    lemma_compose_local_dh_bound(h, z, x_star, dr, da, rq);
    lemma_compose_local_step(
        dh,
        dz,
        ax,
        dr,
        da,
        rq,
        dy_to_rat(e.exact_rel),
        dy_to_rat(e.exact_abs),
        rat_mul(rq, dy_to_rat(e.exact_rel)),
        dy_to_rat(unnorm.exact_rel),
        rat_mul(rq, dy_to_rat(e.exact_abs)),
        dy_to_rat(unnorm.exact_abs),
    );
    lemma_rat_mul_le_nonneg(dr, ax, m_star);
    lemma_rat_add_le_compat(rat_mul(dr, ax), rat_mul(dr, m_star), rat_mul(rq, dz), rat_mul(rq, dz));
    lemma_rat_add_le_compat(
        rat_add(rat_mul(dr, ax), rat_mul(rq, dz)),
        rat_add(rat_mul(dr, m_star), rat_mul(rq, dz)),
        da,
        da,
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(dr, ax), rat_mul(rq, dz)), da),
        rat_add(rat_add(rat_mul(dr, m_star), rat_mul(rq, dz)), da),
    );
    lemma_rat_le_trans(rat_zero(), ax, m_star);
    lemma_compose_local_step(
        dh,
        dz,
        m_star,
        dr,
        da,
        rq,
        dy_to_rat(e.mag_rel),
        dy_to_rat(e.mag_abs),
        rat_mul(rq, dy_to_rat(e.mag_rel)),
        dy_to_rat(unnorm.mag_rel),
        rat_mul(rq, dy_to_rat(e.mag_abs)),
        dy_to_rat(unnorm.mag_abs),
    );
    lemma_range_abs_max_bounds_x(e.ideal_lo, e.ideal_hi, x_star);
    lemma_rat_eq_le_congr(
        ax,
        ax,
        rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
        dy_to_rat(i_max),
    );
    lemma_rat_mul_le_nonneg(dr, ax, dy_to_rat(i_max));
    lemma_rat_from_int_order(0, 1);
    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), dr);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(rat_one(), dr));
    lemma_rat_le_trans(rat_zero(), rat_add(rat_one(), dr), rq);
    lemma_rat_mul_le_nonneg(rq, dz, dy_to_rat(e.max_abs_err));
    lemma_rat_add_le_compat(
        rat_mul(dr, ax),
        rat_mul(dr, dy_to_rat(i_max)),
        rat_mul(rq, dz),
        rat_mul(rq, dy_to_rat(e.max_abs_err)),
    );
    lemma_rat_add_le_compat(
        rat_add(rat_mul(dr, ax), rat_mul(rq, dz)),
        rat_add(rat_mul(dr, dy_to_rat(i_max)), rat_mul(rq, dy_to_rat(e.max_abs_err))),
        da,
        da,
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(dr, ax), rat_mul(rq, dz)), da),
        rat_add(rat_add(rat_mul(dr, dy_to_rat(i_max)), rat_mul(rq, dy_to_rat(e.max_abs_err))), da),
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(dr, dy_to_rat(i_max)), rat_mul(rq, dy_to_rat(e.max_abs_err))), da),
        dy_to_rat(unnorm.max_abs_err),
    );
}

proof fn lemma_compose_local_finalize(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    delta_rel: CoreDy,
    delta_abs: CoreDy,
    q: CoreDy,
    i_max: CoreDy,
)
    requires
        delta_rel.m >= 0,
        delta_abs.m >= 0,
        unnorm.ideal_lo == e.ideal_lo,
        unnorm.ideal_hi == e.ideal_hi,
        unnorm.mag_lo == e.mag_lo,
        unnorm.mag_hi == e.mag_hi,
        rat_le(rat_add(rat_one(), dy_to_rat(delta_rel)), dy_to_rat(q)),
        rat_eq(
            dy_to_rat(i_max),
            rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
        ),
        rat_le(
            rat_add(dy_to_rat(delta_rel), rat_mul(dy_to_rat(q), dy_to_rat(e.exact_rel))),
            dy_to_rat(unnorm.exact_rel),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(q), dy_to_rat(e.exact_abs)), dy_to_rat(delta_abs)),
            dy_to_rat(unnorm.exact_abs),
        ),
        rat_le(
            rat_add(dy_to_rat(delta_rel), rat_mul(dy_to_rat(q), dy_to_rat(e.mag_rel))),
            dy_to_rat(unnorm.mag_rel),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(q), dy_to_rat(e.mag_abs)), dy_to_rat(delta_abs)),
            dy_to_rat(unnorm.mag_abs),
        ),
        rat_le(
            rat_add(
                rat_add(
                    rat_mul(dy_to_rat(delta_rel), dy_to_rat(i_max)),
                    rat_mul(dy_to_rat(q), dy_to_rat(e.max_abs_err)),
                ),
                dy_to_rat(delta_abs),
            ),
            dy_to_rat(unnorm.max_abs_err),
        ),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|h: SpecRat, z: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(e, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
                rat_abs(rat_sub(h, z)),
                rat_add(rat_mul(dy_to_rat(delta_rel), rat_abs(z)), dy_to_rat(delta_abs)),
            ) ==> env_sound(out, h, x_star, m_star),
{
    assert forall|h: SpecRat, z: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
        env_sound(e, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
            rat_abs(rat_sub(h, z)),
            rat_add(rat_mul(dy_to_rat(delta_rel), rat_abs(z)), dy_to_rat(delta_abs)),
        ) implies env_sound(out, h, x_star, m_star) by {
        lemma_compose_local_sound_at(
            e,
            unnorm,
            delta_rel,
            delta_abs,
            q,
            i_max,
            h,
            z,
            x_star,
            m_star,
        );
    }
}

/// Composes a local hardware rounding/SFU error `|h - z| <= delta_rel * |z| + delta_abs`.
/// Fails closed to `None` when `delta_rel < 0` or `delta_abs < 0`.
pub fn compose_local_error(e: CoreErrorEnvelope, delta_rel: CoreDy, delta_abs: CoreDy) -> (res:
    Option<CoreErrorEnvelope>)
    ensures
        match res {
            Some(out) => env_wf(out) && (forall|
                h: SpecRat,
                z: SpecRat,
                x_star: SpecRat,
                m_star: SpecRat,
            | #[trigger]
                env_sound(e, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
                    rat_abs(rat_sub(h, z)),
                    rat_add(rat_mul(dy_to_rat(delta_rel), rat_abs(z)), dy_to_rat(delta_abs)),
                ) ==> env_sound(out, h, x_star, m_star)),
            None => true,
        },
{
    if delta_rel.m < 0 || delta_abs.m < 0 {
        return None;
    }
    let one = CoreDy::one();
    let q = match dy_add_up(one, delta_rel) {
        Some(v) => v,
        None => return None,
    };
    let i_max = match dy_range_abs_max(e.ideal_lo, e.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let exact_rel = match dy_fma_up(q, e.exact_rel, delta_rel) {
        Some(v) => v,
        None => return None,
    };
    let exact_abs = match dy_fma_up(q, e.exact_abs, delta_abs) {
        Some(v) => v,
        None => return None,
    };
    let mag_rel = match dy_fma_up(q, e.mag_rel, delta_rel) {
        Some(v) => v,
        None => return None,
    };
    let mag_abs = match dy_fma_up(q, e.mag_abs, delta_abs) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match compose_local_max_err(q, delta_rel, delta_abs, i_max, e.max_abs_err) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo: e.ideal_lo,
        ideal_hi: e.ideal_hi,
        mag_lo: e.mag_lo,
        mag_hi: e.mag_hi,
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
        lemma_compose_local_finalize(e, unnorm, out, delta_rel, delta_abs, q, i_max);
    }
    Some(out)
}

} // verus!
