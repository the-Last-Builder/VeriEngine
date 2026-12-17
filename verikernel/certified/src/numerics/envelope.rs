//! Pointwise dual-scale `CoreErrorEnvelope`, normalization (`core_env_tighten`),
//! and scaling/shift combinators (`scale_const_nonneg`, `shift_abs_nonneg`).
use super::dyadic::*;
use super::rat::*;
pub use verikernel_spec_model::number::CoreErrorEnvelope;
#[cfg(verus_only)]
pub use verikernel_spec_model::number::{env_sound, env_wf};
#[cfg(verus_only)]
use verikernel_spec_model::opspec::ToleranceScale;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

/// Helper lifting an error bound `err <= r * scale + a` through outward-rounded `r <= r'`, `a <= a'`.
pub(super) proof fn lemma_affine_err_monotone(
    err: SpecRat,
    scale: SpecRat,
    r1: SpecRat,
    a1: SpecRat,
    r2: SpecRat,
    a2: SpecRat,
)
    requires
        rat_wf(err),
        rat_wf(scale),
        rat_wf(r1),
        rat_wf(a1),
        rat_wf(r2),
        rat_wf(a2),
        rat_le(rat_zero(), scale),
        rat_le(r1, r2),
        rat_le(a1, a2),
        rat_le(err, rat_add(rat_mul(r1, scale), a1)),
    ensures
        rat_le(err, rat_add(rat_mul(r2, scale), a2)),
{
    lemma_rat_mul_le_nonneg(scale, r1, r2);
    lemma_rat_add_le_compat(rat_mul(r1, scale), rat_mul(r2, scale), a1, a2);
    lemma_rat_le_trans(err, rat_add(rat_mul(r1, scale), a1), rat_add(rat_mul(r2, scale), a2));
}

fn tighten_nonneg_cap_up(x: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => r.m >= 0 && rat_le(dy_to_rat(x), dy_to_rat(r)),
            None => true,
        },
{
    let z = core_dy_zero();
    let x0 = dy_max(x, z);
    let r = match dy_cap_up(x0, CORE_DY_MAX_MANTISSA_BITS) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(r);
        lemma_rat_le_trans(rat_zero(), dy_to_rat(x0), dy_to_rat(r));
        lemma_rat_le_trans(dy_to_rat(x), dy_to_rat(x0), dy_to_rat(r));
    }
    Some(r)
}

fn tighten_affine_upper(rel: CoreDy, scale_ub: CoreDy, abs_t: CoreDy) -> (res: Option<CoreDy>)
    requires
        rel.m >= 0,
        scale_ub.m >= 0,
        abs_t.m >= 0,
    ensures
        match res {
            Some(bound) => bound.m >= 0 && rat_le(
                rat_add(rat_mul(dy_to_rat(rel), dy_to_rat(scale_ub)), dy_to_rat(abs_t)),
                dy_to_rat(bound),
            ),
            None => true,
        },
{
    let mul_ub = match dy_mul_up(rel, scale_ub) {
        Some(v) => v,
        None => return None,
    };
    let bound = match dy_add_up(mul_ub, abs_t) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(rel);
        lemma_dy_nonneg_iff(scale_ub);
        lemma_dy_nonneg_iff(abs_t);
        lemma_dy_nonneg_iff(bound);
        lemma_rat_mul_le_compat_nonneg(rat_zero(), dy_to_rat(rel), rat_zero(), dy_to_rat(scale_ub));
        lemma_rat_le_trans(
            rat_zero(),
            rat_mul(dy_to_rat(rel), dy_to_rat(scale_ub)),
            dy_to_rat(mul_ub),
        );
        lemma_rat_add_le_compat(rat_zero(), dy_to_rat(mul_ub), rat_zero(), dy_to_rat(abs_t));
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(
            rat_zero(),
            rat_add(rat_zero(), rat_zero()),
            rat_add(dy_to_rat(mul_ub), dy_to_rat(abs_t)),
        );
        lemma_rat_le_trans(
            rat_zero(),
            rat_add(dy_to_rat(mul_ub), dy_to_rat(abs_t)),
            dy_to_rat(bound),
        );
        lemma_rat_add_le_compat(
            rat_mul(dy_to_rat(rel), dy_to_rat(scale_ub)),
            dy_to_rat(mul_ub),
            dy_to_rat(abs_t),
            dy_to_rat(abs_t),
        );
        lemma_rat_le_trans(
            rat_add(rat_mul(dy_to_rat(rel), dy_to_rat(scale_ub)), dy_to_rat(abs_t)),
            rat_add(dy_to_rat(mul_ub), dy_to_rat(abs_t)),
            dy_to_rat(bound),
        );
    }
    Some(bound)
}

fn tighten_max_cap(e_max: CoreDy, from_ex: CoreDy, from_mag: CoreDy) -> (res: Option<CoreDy>)
    requires
        from_ex.m >= 0,
        from_mag.m >= 0,
    ensures
        match res {
            Some(max_abs_err) => max_abs_err.m >= 0 && rat_le(
                rat_min(rat_min(dy_to_rat(e_max), dy_to_rat(from_ex)), dy_to_rat(from_mag)),
                dy_to_rat(max_abs_err),
            ),
            None => true,
        },
{
    let z = core_dy_zero();
    let me_z = dy_max(e_max, z);
    let me0 = dy_min(me_z, from_ex);
    let max_e0 = dy_min(me0, from_mag);
    let max_abs_err = match dy_cap_up(max_e0, CORE_DY_MAX_MANTISSA_BITS) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(from_ex);
        lemma_dy_nonneg_iff(from_mag);
        lemma_dy_nonneg_iff(max_abs_err);
        lemma_rat_le_trans(rat_zero(), dy_to_rat(max_e0), dy_to_rat(max_abs_err));
        let m1 = rat_min(dy_to_rat(e_max), dy_to_rat(from_ex));
        let m2 = rat_min(m1, dy_to_rat(from_mag));
        lemma_rat_max_min_props(dy_to_rat(e_max), dy_to_rat(from_ex));
        lemma_rat_max_min_props(m1, dy_to_rat(from_mag));
        lemma_rat_le_trans(m2, m1, dy_to_rat(e_max));
        lemma_rat_le_trans(m2, dy_to_rat(e_max), dy_to_rat(me_z));
        lemma_rat_le_trans(m2, m1, dy_to_rat(from_ex));
        lemma_rat_le_trans(m2, dy_to_rat(max_e0), dy_to_rat(max_abs_err));
    }
    Some(max_abs_err)
}

proof fn lemma_core_env_tighten_sound_at(
    e: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    i_min: CoreDy,
    i_max: CoreDy,
    from_ex: CoreDy,
    from_mag: CoreDy,
    used_exact: bool,
    h: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
)
    requires
        env_wf(out),
        env_sound(e, h, x_star, m_star),
        rat_eq(
            dy_to_rat(i_max),
            rat_max(rat_abs(dy_to_rat(out.ideal_lo)), rat_abs(dy_to_rat(out.ideal_hi))),
        ),
        forall|x: SpecRat| #[trigger]
            rat_wf(x) && rat_le(dy_to_rat(out.ideal_lo), x) && rat_le(x, dy_to_rat(out.ideal_hi))
                ==> rat_le(dy_to_rat(i_min), rat_abs(x)),
        rat_le(dy_to_rat(e.ideal_lo), dy_to_rat(e.ideal_hi)) ==> (rat_le(
            dy_to_rat(out.ideal_lo),
            dy_to_rat(e.ideal_lo),
        ) && rat_le(dy_to_rat(e.ideal_hi), dy_to_rat(out.ideal_hi))),
        rat_le(
            dy_to_rat(out.mag_lo),
            rat_max(rat_max(dy_to_rat(e.mag_lo), rat_zero()), dy_to_rat(i_min)),
        ),
        rat_le(dy_to_rat(e.mag_hi), dy_to_rat(out.mag_hi)),
        rat_le(dy_to_rat(e.exact_rel), dy_to_rat(out.exact_rel)),
        rat_le(dy_to_rat(e.exact_abs), dy_to_rat(out.exact_abs)),
        if used_exact {
            out.mag_rel == out.exact_rel && out.mag_abs == out.exact_abs
        } else {
            rat_le(dy_to_rat(e.mag_rel), dy_to_rat(out.mag_rel)) && rat_le(
                dy_to_rat(e.mag_abs),
                dy_to_rat(out.mag_abs),
            )
        },
        rat_le(
            rat_add(rat_mul(dy_to_rat(out.exact_rel), dy_to_rat(i_max)), dy_to_rat(out.exact_abs)),
            dy_to_rat(from_ex),
        ),
        rat_le(
            rat_add(rat_mul(dy_to_rat(out.mag_rel), dy_to_rat(out.mag_hi)), dy_to_rat(out.mag_abs)),
            dy_to_rat(from_mag),
        ),
        rat_le(
            rat_min(rat_min(dy_to_rat(e.max_abs_err), dy_to_rat(from_ex)), dy_to_rat(from_mag)),
            dy_to_rat(out.max_abs_err),
        ),
    ensures
        env_sound(out, h, x_star, m_star),
{
    lemma_dy_nonneg_iff(out.exact_rel);
    lemma_dy_nonneg_iff(out.mag_rel);
    let err = rat_abs(rat_sub(h, x_star));
    lemma_rat_abs_props(x_star, m_star);
    lemma_rat_le_trans(dy_to_rat(e.ideal_lo), x_star, dy_to_rat(e.ideal_hi));
    lemma_rat_le_trans(dy_to_rat(out.ideal_lo), dy_to_rat(e.ideal_lo), x_star);
    lemma_rat_le_trans(x_star, dy_to_rat(e.ideal_hi), dy_to_rat(out.ideal_hi));
    lemma_rat_le_trans(dy_to_rat(i_min), rat_abs(x_star), m_star);
    lemma_rat_le_trans(rat_zero(), rat_abs(x_star), m_star);
    lemma_rat_le_trans(
        dy_to_rat(out.mag_lo),
        rat_max(rat_max(dy_to_rat(e.mag_lo), rat_zero()), dy_to_rat(i_min)),
        m_star,
    );
    lemma_rat_le_trans(m_star, dy_to_rat(e.mag_hi), dy_to_rat(out.mag_hi));
    lemma_affine_err_monotone(
        err,
        rat_abs(x_star),
        dy_to_rat(e.exact_rel),
        dy_to_rat(e.exact_abs),
        dy_to_rat(out.exact_rel),
        dy_to_rat(out.exact_abs),
    );
    if used_exact {
        lemma_rat_mul_le_nonneg(dy_to_rat(out.exact_rel), rat_abs(x_star), m_star);
        lemma_rat_add_le_compat(
            rat_mul(dy_to_rat(out.exact_rel), rat_abs(x_star)),
            rat_mul(dy_to_rat(out.exact_rel), m_star),
            dy_to_rat(out.exact_abs),
            dy_to_rat(out.exact_abs),
        );
        lemma_rat_le_trans(
            err,
            rat_add(rat_mul(dy_to_rat(out.exact_rel), rat_abs(x_star)), dy_to_rat(out.exact_abs)),
            rat_add(rat_mul(dy_to_rat(out.exact_rel), m_star), dy_to_rat(out.exact_abs)),
        );
    } else {
        lemma_affine_err_monotone(
            err,
            m_star,
            dy_to_rat(e.mag_rel),
            dy_to_rat(e.mag_abs),
            dy_to_rat(out.mag_rel),
            dy_to_rat(out.mag_abs),
        );
    }
    lemma_range_abs_max_bounds_x(out.ideal_lo, out.ideal_hi, x_star);
    lemma_rat_eq_le_congr(
        rat_abs(x_star),
        rat_abs(x_star),
        rat_max(rat_abs(dy_to_rat(out.ideal_lo)), rat_abs(dy_to_rat(out.ideal_hi))),
        dy_to_rat(i_max),
    );
    lemma_rat_mul_le_nonneg(dy_to_rat(out.exact_rel), rat_abs(x_star), dy_to_rat(i_max));
    lemma_rat_add_le_compat(
        rat_mul(dy_to_rat(out.exact_rel), rat_abs(x_star)),
        rat_mul(dy_to_rat(out.exact_rel), dy_to_rat(i_max)),
        dy_to_rat(out.exact_abs),
        dy_to_rat(out.exact_abs),
    );
    lemma_rat_le_trans(
        err,
        rat_add(rat_mul(dy_to_rat(out.exact_rel), rat_abs(x_star)), dy_to_rat(out.exact_abs)),
        rat_add(rat_mul(dy_to_rat(out.exact_rel), dy_to_rat(i_max)), dy_to_rat(out.exact_abs)),
    );
    lemma_rat_le_trans(
        err,
        rat_add(rat_mul(dy_to_rat(out.exact_rel), dy_to_rat(i_max)), dy_to_rat(out.exact_abs)),
        dy_to_rat(from_ex),
    );
    lemma_rat_mul_le_nonneg(dy_to_rat(out.mag_rel), m_star, dy_to_rat(out.mag_hi));
    lemma_rat_add_le_compat(
        rat_mul(dy_to_rat(out.mag_rel), m_star),
        rat_mul(dy_to_rat(out.mag_rel), dy_to_rat(out.mag_hi)),
        dy_to_rat(out.mag_abs),
        dy_to_rat(out.mag_abs),
    );
    lemma_rat_le_trans(
        err,
        rat_add(rat_mul(dy_to_rat(out.mag_rel), m_star), dy_to_rat(out.mag_abs)),
        rat_add(rat_mul(dy_to_rat(out.mag_rel), dy_to_rat(out.mag_hi)), dy_to_rat(out.mag_abs)),
    );
    lemma_rat_le_trans(
        err,
        rat_add(rat_mul(dy_to_rat(out.mag_rel), dy_to_rat(out.mag_hi)), dy_to_rat(out.mag_abs)),
        dy_to_rat(from_mag),
    );
    lemma_rat_le_trans(
        err,
        rat_min(rat_min(dy_to_rat(e.max_abs_err), dy_to_rat(from_ex)), dy_to_rat(from_mag)),
        dy_to_rat(out.max_abs_err),
    );
}

/// Normalizes, caps mantissas outward to `CORE_DY_MAX_MANTISSA_BITS`, and tightens cross-field bounds
/// while preserving `env_sound` for all concrete `(h, x_star, m_star)`.
pub fn core_env_tighten(e: CoreErrorEnvelope) -> (res: Option<CoreErrorEnvelope>)
    ensures
        match res {
            Some(out) => env_wf(out) && (forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat|
             #[trigger]
                env_sound(e, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star)),
            None => true,
        },
{
    let z = core_dy_zero();
    proof {
        lemma_rat_order_props(dy_to_rat(e.ideal_lo), dy_to_rat(e.ideal_hi));
    }
    let (ilo0, ihi0) = if dy_le(e.ideal_lo, e.ideal_hi) {
        (e.ideal_lo, e.ideal_hi)
    } else {
        (e.ideal_hi, e.ideal_lo)
    };
    let ideal_lo = match dy_cap_down(ilo0, CORE_DY_MAX_MANTISSA_BITS) {
        Some(v) => v,
        None => return None,
    };
    let ideal_hi = match dy_cap_up(ihi0, CORE_DY_MAX_MANTISSA_BITS) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_le_trans(dy_to_rat(ideal_lo), dy_to_rat(ilo0), dy_to_rat(ihi0));
        lemma_rat_le_trans(dy_to_rat(ideal_lo), dy_to_rat(ihi0), dy_to_rat(ideal_hi));
    }
    let i_min = match dy_range_abs_min(ideal_lo, ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let i_max = match dy_range_abs_max(ideal_lo, ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let mag_lo_z = dy_max(e.mag_lo, z);
    let mag_lo0 = dy_max(mag_lo_z, i_min);
    proof {
        lemma_rat_le_trans(rat_zero(), dy_to_rat(mag_lo_z), dy_to_rat(mag_lo0));
        lemma_dy_nonneg_iff(mag_lo0);
    }
    let mag_lo = match dy_cap_down(mag_lo0, CORE_DY_MAX_MANTISSA_BITS) {
        Some(v) => v,
        None => return None,
    };
    proof {
        let m_ez = rat_max(dy_to_rat(e.mag_lo), rat_zero());
        lemma_rat_max_min_props(dy_to_rat(e.mag_lo), rat_zero());
        lemma_rat_max_min_props(m_ez, dy_to_rat(i_min));
        lemma_rat_le_trans(dy_to_rat(e.mag_lo), m_ez, rat_max(m_ez, dy_to_rat(i_min)));
        lemma_rat_le_trans(rat_zero(), m_ez, rat_max(m_ez, dy_to_rat(i_min)));
        lemma_rat_le_trans(dy_to_rat(mag_lo_z), m_ez, rat_max(m_ez, dy_to_rat(i_min)));
        lemma_rat_le_trans(dy_to_rat(mag_lo), dy_to_rat(mag_lo0), rat_max(m_ez, dy_to_rat(i_min)));
    }
    let mag_hi_im = dy_max(e.mag_hi, i_max);
    let mag_hi0 = dy_max(mag_hi_im, mag_lo);
    let mag_hi = match dy_cap_up(mag_hi0, CORE_DY_MAX_MANTISSA_BITS) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(mag_lo);
        lemma_dy_nonneg_iff(mag_hi);
        lemma_rat_le_trans(dy_to_rat(e.mag_hi), dy_to_rat(mag_hi_im), dy_to_rat(mag_hi0));
        lemma_rat_le_trans(dy_to_rat(e.mag_hi), dy_to_rat(mag_hi0), dy_to_rat(mag_hi));
        lemma_rat_le_trans(dy_to_rat(mag_lo), dy_to_rat(mag_hi0), dy_to_rat(mag_hi));
        lemma_rat_le_trans(rat_zero(), dy_to_rat(mag_lo), dy_to_rat(mag_hi));
    }
    let exact_rel = match tighten_nonneg_cap_up(e.exact_rel) {
        Some(v) => v,
        None => return None,
    };
    let exact_abs = match tighten_nonneg_cap_up(e.exact_abs) {
        Some(v) => v,
        None => return None,
    };
    let mut mag_rel = match tighten_nonneg_cap_up(e.mag_rel) {
        Some(v) => v,
        None => return None,
    };
    let mut mag_abs = match tighten_nonneg_cap_up(e.mag_abs) {
        Some(v) => v,
        None => return None,
    };
    let used_exact = dy_le(exact_rel, mag_rel) && dy_le(exact_abs, mag_abs);
    if used_exact {
        mag_rel = exact_rel;
        mag_abs = exact_abs;
    }
    let from_ex = match tighten_affine_upper(exact_rel, i_max, exact_abs) {
        Some(v) => v,
        None => return None,
    };
    let from_mag = match tighten_affine_upper(mag_rel, mag_hi, mag_abs) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match tighten_max_cap(e.max_abs_err, from_ex, from_mag) {
        Some(v) => v,
        None => return None,
    };
    let out = CoreErrorEnvelope {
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
    proof {
        assert forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(e, h, x_star, m_star) implies env_sound(out, h, x_star, m_star) by {
            lemma_core_env_tighten_sound_at(
                e,
                out,
                i_min,
                i_max,
                from_ex,
                from_mag,
                used_exact,
                h,
                x_star,
                m_star,
            );
        }
    }
    Some(out)
}

proof fn lemma_scale_affine_bound(
    dch: SpecRat,
    dz: SpecRat,
    rc: SpecRat,
    s_in: SpecRat,
    s_out: SpecRat,
    r: SpecRat,
    a_in: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dch),
        rat_wf(dz),
        rat_wf(rc),
        rat_wf(s_in),
        rat_wf(s_out),
        rat_wf(r),
        rat_wf(a_in),
        rat_wf(a_out),
        rat_le(rat_zero(), rc),
        rat_eq(dch, rat_mul(rc, dz)),
        rat_eq(s_out, rat_mul(rc, s_in)),
        rat_le(dz, rat_add(rat_mul(r, s_in), a_in)),
        rat_le(rat_mul(rc, a_in), a_out),
    ensures
        rat_le(dch, rat_add(rat_mul(r, s_out), a_out)),
{
    lemma_rat_mul_le_nonneg(rc, dz, rat_add(rat_mul(r, s_in), a_in));
    lemma_rat_mul_distrib_add_left(rc, rat_mul(r, s_in), a_in);
    lemma_rat_mul_swap_left(rc, r, s_in);
    lemma_rat_eq_sym(s_out, rat_mul(rc, s_in));
    lemma_rat_mul_congr(r, r, rat_mul(rc, s_in), s_out);
    lemma_rat_eq_trans(
        rat_mul(rc, rat_mul(r, s_in)),
        rat_mul(r, rat_mul(rc, s_in)),
        rat_mul(r, s_out),
    );
    lemma_rat_add_le_compat(
        rat_mul(rc, rat_mul(r, s_in)),
        rat_mul(r, s_out),
        rat_mul(rc, a_in),
        a_out,
    );
    lemma_rat_le_trans(dch, rat_mul(rc, dz), rat_mul(rc, rat_add(rat_mul(r, s_in), a_in)));
    lemma_rat_le_trans(
        dch,
        rat_mul(rc, rat_add(rat_mul(r, s_in), a_in)),
        rat_add(rat_mul(rc, rat_mul(r, s_in)), rat_mul(rc, a_in)),
    );
    lemma_rat_le_trans(
        dch,
        rat_add(rat_mul(rc, rat_mul(r, s_in)), rat_mul(rc, a_in)),
        rat_add(rat_mul(r, s_out), a_out),
    );
}

proof fn lemma_scale_const_sound_at(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    c: CoreDy,
    h: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
)
    requires
        c.m >= 0,
        env_sound(e, h, x_star, m_star),
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(dy_to_rat(c), dy_to_rat(e.ideal_lo))),
        rat_le(rat_mul(dy_to_rat(c), dy_to_rat(e.ideal_hi)), dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), rat_mul(dy_to_rat(c), dy_to_rat(e.mag_lo))),
        rat_le(rat_mul(dy_to_rat(c), dy_to_rat(e.mag_hi)), dy_to_rat(unnorm.mag_hi)),
        unnorm.exact_rel == e.exact_rel,
        rat_le(rat_mul(dy_to_rat(c), dy_to_rat(e.exact_abs)), dy_to_rat(unnorm.exact_abs)),
        unnorm.mag_rel == e.mag_rel,
        rat_le(rat_mul(dy_to_rat(c), dy_to_rat(e.mag_abs)), dy_to_rat(unnorm.mag_abs)),
        rat_le(rat_mul(dy_to_rat(c), dy_to_rat(e.max_abs_err)), dy_to_rat(unnorm.max_abs_err)),
    ensures
        env_sound(
            unnorm,
            rat_mul(dy_to_rat(c), h),
            rat_mul(dy_to_rat(c), x_star),
            rat_mul(dy_to_rat(c), m_star),
        ),
{
    lemma_dy_nonneg_iff(c);
    let rc = dy_to_rat(c);
    let ch = rat_mul(rc, h);
    let cx = rat_mul(rc, x_star);
    let cm = rat_mul(rc, m_star);
    let dz = rat_abs(rat_sub(h, x_star));
    let dch = rat_abs(rat_sub(ch, cx));

    lemma_rat_mul_le_nonneg(rc, dy_to_rat(e.ideal_lo), x_star);
    lemma_rat_mul_le_nonneg(rc, x_star, dy_to_rat(e.ideal_hi));
    lemma_rat_le_trans(dy_to_rat(unnorm.ideal_lo), rat_mul(rc, dy_to_rat(e.ideal_lo)), cx);
    lemma_rat_le_trans(cx, rat_mul(rc, dy_to_rat(e.ideal_hi)), dy_to_rat(unnorm.ideal_hi));
    lemma_rat_mul_le_nonneg(rc, dy_to_rat(e.mag_lo), m_star);
    lemma_rat_mul_le_nonneg(rc, m_star, dy_to_rat(e.mag_hi));
    lemma_rat_le_trans(dy_to_rat(unnorm.mag_lo), rat_mul(rc, dy_to_rat(e.mag_lo)), cm);
    lemma_rat_le_trans(cm, rat_mul(rc, dy_to_rat(e.mag_hi)), dy_to_rat(unnorm.mag_hi));

    lemma_rat_abs_props(rc, x_star);
    lemma_rat_abs_props(x_star, m_star);
    lemma_rat_abs_sign(rc);
    lemma_rat_mul_congr(rat_abs(rc), rc, rat_abs(x_star), rat_abs(x_star));
    lemma_rat_eq_trans(
        rat_abs(cx),
        rat_mul(rat_abs(rc), rat_abs(x_star)),
        rat_mul(rc, rat_abs(x_star)),
    );
    lemma_rat_mul_le_nonneg(rc, rat_abs(x_star), m_star);
    lemma_rat_le_trans(rat_abs(cx), rat_mul(rc, rat_abs(x_star)), cm);

    lemma_rat_mul_distrib_sub_left(rc, h, x_star);
    lemma_rat_abs_props(rc, rat_sub(h, x_star));
    lemma_rat_eq_sym(rat_mul(rc, rat_sub(h, x_star)), rat_sub(ch, cx));
    lemma_rat_abs_congr(rat_sub(ch, cx), rat_mul(rc, rat_sub(h, x_star)));
    lemma_rat_mul_congr(rat_abs(rc), rc, dz, dz);
    lemma_rat_eq_trans(dch, rat_abs(rat_mul(rc, rat_sub(h, x_star))), rat_mul(rat_abs(rc), dz));
    lemma_rat_eq_trans(dch, rat_mul(rat_abs(rc), dz), rat_mul(rc, dz));

    lemma_rat_mul_le_nonneg(rc, dz, dy_to_rat(e.max_abs_err));
    lemma_rat_le_trans(dch, rat_mul(rc, dz), rat_mul(rc, dy_to_rat(e.max_abs_err)));
    lemma_rat_le_trans(dch, rat_mul(rc, dy_to_rat(e.max_abs_err)), dy_to_rat(unnorm.max_abs_err));

    lemma_scale_affine_bound(
        dch,
        dz,
        rc,
        rat_abs(x_star),
        rat_abs(cx),
        dy_to_rat(e.exact_rel),
        dy_to_rat(e.exact_abs),
        dy_to_rat(unnorm.exact_abs),
    );
    lemma_scale_affine_bound(
        dch,
        dz,
        rc,
        m_star,
        cm,
        dy_to_rat(e.mag_rel),
        dy_to_rat(e.mag_abs),
        dy_to_rat(unnorm.mag_abs),
    );
}

/// Exact nonnegative constant scaling `c * e` (`c >= 0`; fails closed to `None` when `c < 0`).
pub fn scale_const_nonneg(e: CoreErrorEnvelope, c: CoreDy) -> (res: Option<CoreErrorEnvelope>)
    ensures
        match res {
            Some(out) => env_wf(out) && (forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat|
             #[trigger]
                env_sound(e, h, x_star, m_star) ==> env_sound(
                    out,
                    rat_mul(dy_to_rat(c), h),
                    rat_mul(dy_to_rat(c), x_star),
                    rat_mul(dy_to_rat(c), m_star),
                )),
            None => true,
        },
{
    if c.m < 0 {
        return None;
    }
    let ideal_lo = match dy_mul_down(c, e.ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let ideal_hi = match dy_mul_up(c, e.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let mag_lo = match dy_mul_down(c, e.mag_lo) {
        Some(v) => v,
        None => return None,
    };
    let mag_hi = match dy_mul_up(c, e.mag_hi) {
        Some(v) => v,
        None => return None,
    };
    let exact_abs = match dy_mul_up(c, e.exact_abs) {
        Some(v) => v,
        None => return None,
    };
    let mag_abs = match dy_mul_up(c, e.mag_abs) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match dy_mul_up(c, e.max_abs_err) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo,
        mag_hi,
        exact_rel: e.exact_rel,
        exact_abs,
        mag_rel: e.mag_rel,
        mag_abs,
        max_abs_err,
    };
    let out = match core_env_tighten(unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(e, h, x_star, m_star) implies env_sound(
            out,
            rat_mul(dy_to_rat(c), h),
            rat_mul(dy_to_rat(c), x_star),
            rat_mul(dy_to_rat(c), m_star),
        ) by {
            lemma_scale_const_sound_at(e, unnorm, c, h, x_star, m_star);
        }
    }
    Some(out)
}

proof fn lemma_shift_affine_add(
    dh: SpecRat,
    dz: SpecRat,
    dhz: SpecRat,
    rd: SpecRat,
    lin: SpecRat,
    a_in: SpecRat,
    a_out: SpecRat,
)
    requires
        rat_wf(dh),
        rat_wf(dz),
        rat_wf(dhz),
        rat_wf(rd),
        rat_wf(lin),
        rat_wf(a_in),
        rat_wf(a_out),
        rat_le(dh, rat_add(dz, dhz)),
        rat_le(dhz, rd),
        rat_le(dz, rat_add(lin, a_in)),
        rat_le(rat_add(a_in, rd), a_out),
    ensures
        rat_le(dh, rat_add(lin, a_out)),
{
    lemma_rat_add_le_compat(dz, rat_add(lin, a_in), dhz, rd);
    lemma_rat_add_assoc(lin, a_in, rd);
    lemma_rat_add_le_compat(lin, lin, rat_add(a_in, rd), a_out);
    lemma_rat_le_trans(dh, rat_add(dz, dhz), rat_add(rat_add(lin, a_in), rd));
    lemma_rat_le_trans(dh, rat_add(rat_add(lin, a_in), rd), rat_add(lin, rat_add(a_in, rd)));
    lemma_rat_le_trans(dh, rat_add(lin, rat_add(a_in, rd)), rat_add(lin, a_out));
}

proof fn lemma_shift_abs_sound_at(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    rd: SpecRat,
    h: SpecRat,
    z: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
)
    requires
        rat_wf(rd),
        rat_wf(h),
        env_sound(e, z, x_star, m_star),
        rat_le(rat_abs(rat_sub(h, z)), rd),
        unnorm.ideal_lo == e.ideal_lo,
        unnorm.ideal_hi == e.ideal_hi,
        unnorm.mag_lo == e.mag_lo,
        unnorm.mag_hi == e.mag_hi,
        unnorm.exact_rel == e.exact_rel,
        unnorm.mag_rel == e.mag_rel,
        rat_le(rat_add(dy_to_rat(e.exact_abs), rd), dy_to_rat(unnorm.exact_abs)),
        rat_le(rat_add(dy_to_rat(e.mag_abs), rd), dy_to_rat(unnorm.mag_abs)),
        rat_le(rat_add(dy_to_rat(e.max_abs_err), rd), dy_to_rat(unnorm.max_abs_err)),
    ensures
        env_sound(unnorm, h, x_star, m_star),
{
    lemma_rat_abs_sub_triangle(h, z, x_star);
    let dhz = rat_abs(rat_sub(h, z));
    let dz = rat_abs(rat_sub(z, x_star));
    let dh = rat_abs(rat_sub(h, x_star));
    lemma_rat_add_comm(dhz, dz);
    lemma_rat_le_trans(dh, rat_add(dhz, dz), rat_add(dz, dhz));
    lemma_rat_add_le_compat(dz, dy_to_rat(e.max_abs_err), dhz, rd);
    lemma_rat_le_trans(dh, rat_add(dz, dhz), rat_add(dy_to_rat(e.max_abs_err), rd));
    lemma_rat_le_trans(dh, rat_add(dy_to_rat(e.max_abs_err), rd), dy_to_rat(unnorm.max_abs_err));
    lemma_shift_affine_add(
        dh,
        dz,
        dhz,
        rd,
        rat_mul(dy_to_rat(e.exact_rel), rat_abs(x_star)),
        dy_to_rat(e.exact_abs),
        dy_to_rat(unnorm.exact_abs),
    );
    lemma_shift_affine_add(
        dh,
        dz,
        dhz,
        rd,
        rat_mul(dy_to_rat(e.mag_rel), m_star),
        dy_to_rat(e.mag_abs),
        dy_to_rat(unnorm.mag_abs),
    );
}

proof fn lemma_shift_abs_finalize(
    e: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    delta: CoreDy,
)
    requires
        unnorm.ideal_lo == e.ideal_lo,
        unnorm.ideal_hi == e.ideal_hi,
        unnorm.mag_lo == e.mag_lo,
        unnorm.mag_hi == e.mag_hi,
        unnorm.exact_rel == e.exact_rel,
        unnorm.mag_rel == e.mag_rel,
        rat_le(rat_add(dy_to_rat(e.exact_abs), dy_to_rat(delta)), dy_to_rat(unnorm.exact_abs)),
        rat_le(rat_add(dy_to_rat(e.mag_abs), dy_to_rat(delta)), dy_to_rat(unnorm.mag_abs)),
        rat_le(rat_add(dy_to_rat(e.max_abs_err), dy_to_rat(delta)), dy_to_rat(unnorm.max_abs_err)),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|h: SpecRat, z: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(e, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
                rat_abs(rat_sub(h, z)),
                dy_to_rat(delta),
            ) ==> env_sound(out, h, x_star, m_star),
{
    assert forall|h: SpecRat, z: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
        env_sound(e, z, x_star, m_star) && #[trigger] rat_wf(h) && rat_le(
            rat_abs(rat_sub(h, z)),
            dy_to_rat(delta),
        ) implies env_sound(out, h, x_star, m_star) by {
        lemma_shift_abs_sound_at(e, unnorm, dy_to_rat(delta), h, z, x_star, m_star);
    }
}

/// Adds a nonnegative absolute perturbation `|h - z| <= delta` to all error channels.
/// Fails closed to `None` when `delta < 0`.
pub fn shift_abs_nonneg(e: CoreErrorEnvelope, delta: CoreDy) -> (res: Option<CoreErrorEnvelope>)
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
                    dy_to_rat(delta),
                ) ==> env_sound(out, h, x_star, m_star)),
            None => true,
        },
{
    if delta.m < 0 {
        return None;
    }
    let exact_abs = match dy_add_up(e.exact_abs, delta) {
        Some(v) => v,
        None => return None,
    };
    let mag_abs = match dy_add_up(e.mag_abs, delta) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match dy_add_up(e.max_abs_err, delta) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo: e.ideal_lo,
        ideal_hi: e.ideal_hi,
        mag_lo: e.mag_lo,
        mag_hi: e.mag_hi,
        exact_rel: e.exact_rel,
        exact_abs,
        mag_rel: e.mag_rel,
        mag_abs,
        max_abs_err,
    };
    let out = match core_env_tighten(unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_shift_abs_finalize(e, unnorm, out, delta);
    }
    Some(out)
}

/// Lift a uniform affine budget to each rational value enclosed by this envelope.
/// This does not establish that a physical execution is enclosed, or compare storage bits.
pub proof fn lemma_pointwise_tolerance(
    e: CoreErrorEnvelope,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
)
    requires
        ({
            let (rel, abs) = match scale {
                ToleranceScale::Magnitude => (e.mag_rel, e.mag_abs),
                ToleranceScale::Exact => (e.exact_rel, e.exact_abs),
            };
            forall|s: SpecRat| #[trigger]
                rat_wf(s) && rat_le(rat_zero(), s) && rat_le(s, dy_to_rat(e.mag_hi)) ==> rat_le(
                    rat_min(
                        dy_to_rat(e.max_abs_err),
                        rat_add(rat_mul(dy_to_rat(rel), s), dy_to_rat(abs)),
                    ),
                    rat_add(dy_to_rat(abs_tol), rat_mul(dy_to_rat(rel_tol), s)),
                )
        }),
    ensures
        forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
            env_sound(e, h, x, m) ==> rat_le(
                rat_abs(rat_sub(h, x)),
                rat_add(
                    dy_to_rat(abs_tol),
                    rat_mul(
                        dy_to_rat(rel_tol),
                        if scale is Magnitude {
                            m
                        } else {
                            rat_abs(x)
                        },
                    ),
                ),
            ),
{
    let (rel, abs) = match scale {
        ToleranceScale::Magnitude => (e.mag_rel, e.mag_abs),
        ToleranceScale::Exact => (e.exact_rel, e.exact_abs),
    };
    assert forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(e, h, x, m) implies rat_le(
        rat_abs(rat_sub(h, x)),
        rat_add(
            dy_to_rat(abs_tol),
            rat_mul(
                dy_to_rat(rel_tol),
                if scale is Magnitude {
                    m
                } else {
                    rat_abs(x)
                },
            ),
        ),
    ) by {
        let s = if scale is Magnitude {
            m
        } else {
            rat_abs(x)
        };
        lemma_rat_abs_props(x, m);
        lemma_rat_le_trans(rat_zero(), rat_abs(x), m);
        lemma_rat_le_trans(rat_abs(x), m, dy_to_rat(e.mag_hi));
        let bound = rat_min(
            dy_to_rat(e.max_abs_err),
            rat_add(rat_mul(dy_to_rat(rel), s), dy_to_rat(abs)),
        );
        let limit = rat_add(dy_to_rat(abs_tol), rat_mul(dy_to_rat(rel_tol), s));
        assert(rat_le(bound, limit));
        lemma_rat_le_trans(rat_abs(rat_sub(h, x)), bound, limit);
    }
}

/// Check the sum of the ideal magnitude bound and worst-case error against a given limit.
/// A negative answer is not evidence that any enclosed value exceeds the limit.
pub fn envelope_within_limit(e: CoreErrorEnvelope, limit: CoreDy) -> (ok: bool)
    ensures
        ok ==> env_wf(e),
        ok ==> rat_le(
            rat_add(
                rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi))),
                dy_to_rat(e.max_abs_err),
            ),
            dy_to_rat(limit),
        ),
{
    if !dy_le(e.ideal_lo, e.ideal_hi) || e.mag_lo.m < 0 || !dy_le(e.mag_lo, e.mag_hi)
        || e.exact_rel.m < 0 || e.exact_abs.m < 0 || e.mag_rel.m < 0 || e.mag_abs.m < 0
        || e.max_abs_err.m < 0 {
        return false;
    }
    let Some(b) = dy_range_abs_max(e.ideal_lo, e.ideal_hi) else {
        return false;
    };
    let Some(upper) = dy_add_up(b, e.max_abs_err) else {
        return false;
    };
    if !dy_le(upper, limit) {
        return false;
    }
    proof {
        let ideal = rat_max(rat_abs(dy_to_rat(e.ideal_lo)), rat_abs(dy_to_rat(e.ideal_hi)));
        let err = dy_to_rat(e.max_abs_err);
        let cap = dy_to_rat(limit);
        lemma_rat_le_trans(rat_add(dy_to_rat(b), err), dy_to_rat(upper), cap);
        lemma_rat_eq_refl(err);
        lemma_rat_eq_refl(cap);
        lemma_rat_add_congr(dy_to_rat(b), ideal, err, err);
        lemma_rat_eq_le_congr(rat_add(dy_to_rat(b), err), rat_add(ideal, err), cap, cap);
    }
    true
}

} // verus!
