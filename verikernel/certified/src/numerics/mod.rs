//! Verified exact integer-polynomial rationals (`SpecRat`), outward-rounded dyadic arithmetic
//! (`CoreDy`), concave 3-point affine tolerance certification (`certify_affine_bound`), and
//! pointwise dual-scale error envelopes (`CoreErrorEnvelope`).
mod add_op;
mod certify;
mod compose;
mod dyadic;
mod envelope;
mod minmax_op;
mod mma_dot;
mod mma_step;
mod mul_op;
pub(crate) mod rat;
mod rounded_spec;

pub use add_op::err_add_unrounded;
pub use certify::certify_affine_bound;
pub use compose::compose_local_error;
pub use dyadic::{
    core_dy_from_int, core_dy_one, core_dy_zero, dy_abs, dy_add_down, dy_add_up, dy_cap_down,
    dy_cap_up, dy_cmp, dy_div_up, dy_le, dy_lt, dy_max, dy_min, dy_mul_down, dy_mul_up, dy_neg,
    dy_range_abs_max, dy_range_abs_min, dy_sub_down, dy_sub_up, CoreDy, CORE_DY_MAX_EXP,
    CORE_DY_MAX_MANTISSA_BITS, CORE_DY_MIN_EXP,
};
pub use envelope::{
    core_env_tighten, envelope_within_limit, scale_const_nonneg, shift_abs_nonneg,
    CoreErrorEnvelope,
};
pub use minmax_op::err_minmax;
pub use mma_dot::err_mma_dot_scale;
pub use mma_step::err_mma_step;
pub use mul_op::err_mul_unrounded;
pub use rounded_spec::against_rounded_spec;

#[cfg(verus_only)]
pub use dyadic::{
    dy_int_to_rat, dy_to_rat, group_dy_wf, lemma_dy_int_wf, lemma_dy_nonneg_iff,
    lemma_dy_to_rat_wf, lemma_dy_zero_one_rat,
};
#[cfg(verus_only)]
pub use envelope::{env_sound, env_wf, lemma_pointwise_tolerance};
#[cfg(verus_only)]
pub use mma_dot::{rat_sum, seq_env_sound};
#[cfg(verus_only)]
pub use rat::{
    group_rat_wf, lemma_rat_abs_add_opp_sign, lemma_rat_abs_add_same_sign, lemma_rat_abs_congr,
    lemma_rat_abs_le_band_iff, lemma_rat_abs_props, lemma_rat_abs_sign, lemma_rat_abs_sq,
    lemma_rat_abs_sub_ordered, lemma_rat_abs_sub_triangle, lemma_rat_abs_triangle,
    lemma_rat_add_assoc, lemma_rat_add_comm, lemma_rat_add_congr, lemma_rat_add_le_compat,
    lemma_rat_add_rot3, lemma_rat_add_shuffle4, lemma_rat_add_sub_comm, lemma_rat_add_zero,
    lemma_rat_diff_prod_expand, lemma_rat_eq_le_congr, lemma_rat_eq_refl, lemma_rat_eq_sym,
    lemma_rat_eq_trans, lemma_rat_f_lo_hi_monotone, lemma_rat_from_int_add,
    lemma_rat_from_int_order, lemma_rat_le_add_shift, lemma_rat_le_antisym, lemma_rat_le_refl,
    lemma_rat_le_trans, lemma_rat_lin_combine_same_r, lemma_rat_lin_combine_same_x,
    lemma_rat_max_min_props, lemma_rat_mul_assoc, lemma_rat_mul_cancel_pos, lemma_rat_mul_comm,
    lemma_rat_mul_congr, lemma_rat_mul_distrib_add_left, lemma_rat_mul_distrib_add_right,
    lemma_rat_mul_distrib_sub_left, lemma_rat_mul_distrib_sub_right, lemma_rat_mul_err_poly_group,
    lemma_rat_mul_le_compat_nonneg, lemma_rat_mul_le_nonneg, lemma_rat_mul_le_nonpos,
    lemma_rat_mul_one_zero, lemma_rat_mul_swap_left, lemma_rat_neg_add, lemma_rat_neg_props,
    lemma_rat_order_props, lemma_rat_sub_add_cancel, lemma_rat_sub_add_shuffle,
    lemma_rat_sub_as_add_neg, lemma_rat_sub_congr, lemma_rat_sub_le_compat,
    lemma_rat_sub_self_zero, lemma_rat_wf_ops, rat_abs, rat_add, rat_eq, rat_from_int, rat_le,
    rat_lt, rat_max, rat_min, rat_mul, rat_neg, rat_one, rat_sub, rat_wf, rat_zero, SpecRat,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    #[test]
    fn core_dy_constructors_match_declarative_zero_one_and_integers() {
        assert_eq!(core_dy_zero(), dy(0, 0));
        assert_eq!(core_dy_one(), dy(1, 0));
        assert_eq!(core_dy_one(), core_dy_from_int(1));
        assert_eq!(core_dy_zero(), core_dy_from_int(0));
        for value in [i64::MIN, -1, 0, 1, 65504, i64::MAX] {
            assert_eq!(core_dy_from_int(value), dy(i128::from(value), 0));
        }
    }

    #[test]
    fn core_dy_arithmetic_and_ordering_outward_sound() {
        assert_eq!(dy_cmp(dy(8, -3), core_dy_one()), 0);
        assert_eq!(dy_cmp(dy(0, 42), core_dy_zero()), 0);
        assert!(dy_lt(core_dy_from_int(-3), core_dy_zero()));
        assert!(dy_lt(dy(1, -500), dy(1, -499)));

        // Huge exponent gap addition preserves strict outward enclosure.
        let one = core_dy_one();
        let tiny = dy(1, -1000);
        let sum_lo = dy_add_down(one, tiny).expect("add_down");
        let sum_hi = dy_add_up(one, tiny).expect("add_up");
        assert_eq!(dy_cmp(sum_lo, one), 0);
        assert!(dy_lt(one, sum_hi));

        // Outward division 1/3: `3 * div_up >= 1` and tight within 2^-94.
        let three = core_dy_from_int(3);
        let q_up = dy_div_up(one, three).expect("div_up");
        let prod_dn = dy_mul_down(q_up, three).expect("mul_down");
        assert!(dy_le(one, prod_dn));
        let err = dy_sub_up(dy_mul_up(q_up, three).expect("mul_up"), one).expect("sub_up");
        assert!(dy_lt(err, dy(1, -92)));

        // Non-positive divisors or negative numerators return None on `dy_div_up`.
        assert!(dy_div_up(one, core_dy_zero()).is_none());
        assert!(dy_div_up(one, core_dy_from_int(-2)).is_none());
        assert!(dy_div_up(core_dy_from_int(-1), three).is_none());

        // `dy_sub_down` / `dy_sub_up` outward enclosure across wide exponent gaps.
        let sub_lo = dy_sub_down(one, tiny).expect("sub_down");
        let sub_hi = dy_sub_up(one, tiny).expect("sub_up");
        assert!(dy_lt(sub_lo, one));
        assert_eq!(dy_cmp(sub_hi, one), 0);
    }

    #[test]
    fn certify_affine_bound_handles_endpoints_and_interior_kink() {
        // Kink at s = (10 - 2) / 4 = 2 in [0, 10]: min(10, 4*s + 2) <= 6 + 2*s (at s=2: 10 <= 10).
        assert!(certify_affine_bound(
            core_dy_from_int(0),
            core_dy_from_int(10),
            core_dy_from_int(4),
            core_dy_from_int(2),
            core_dy_from_int(10),
            core_dy_from_int(6),
            core_dy_from_int(2),
        ));
        // Violated strictly at the interior kink s = 2 (10 > 5 + 4 = 9) even though endpoints pass!
        // At s=0: min(10, 2) = 2 <= 5. At s=10: min(10, 42) = 10 <= 25. At s=2: 10 > 9!
        assert!(!certify_affine_bound(
            core_dy_from_int(0),
            core_dy_from_int(10),
            core_dy_from_int(4),
            core_dy_from_int(2),
            core_dy_from_int(10),
            core_dy_from_int(5),
            core_dy_from_int(2),
        ));
        // Monotone branch (`e_rel <= rel_tol`): endpoints suffice.
        assert!(certify_affine_bound(
            core_dy_from_int(1),
            core_dy_from_int(100),
            core_dy_from_int(2),
            core_dy_from_int(3),
            core_dy_from_int(1000),
            core_dy_from_int(3),
            core_dy_from_int(2),
        ));
    }

    #[test]
    fn core_error_envelope_combinators_preserve_tightness() {
        let base = CoreErrorEnvelope {
            ideal_lo: core_dy_from_int(-4),
            ideal_hi: core_dy_from_int(4),
            mag_lo: core_dy_zero(),
            mag_hi: core_dy_from_int(4),
            exact_rel: dy(1, -24),
            exact_abs: core_dy_zero(),
            mag_rel: dy(1, -24),
            mag_abs: core_dy_zero(),
            max_abs_err: dy(1, -22),
        };
        let pos = CoreErrorEnvelope {
            ideal_lo: core_dy_from_int(1),
            ideal_hi: core_dy_from_int(4),
            mag_lo: core_dy_from_int(1),
            mag_hi: core_dy_from_int(4),
            exact_rel: dy(1, -24),
            exact_abs: core_dy_zero(),
            mag_rel: dy(1, -24),
            mag_abs: core_dy_zero(),
            max_abs_err: dy(1, -22),
        };
        assert!(envelope_within_limit(base, core_dy_from_int(5)));
        assert!(!envelope_within_limit(base, core_dy_from_int(4)));
        assert!(!envelope_within_limit(
            CoreErrorEnvelope {
                max_abs_err: core_dy_from_int(-1),
                ..base
            },
            core_dy_from_int(5)
        ));
        let composed = compose_local_error(base, dy(1, -24), dy(1, -150)).expect("compose");
        assert!(dy_le(composed.exact_rel, dy(3, -24)));

        let shifted = shift_abs_nonneg(base, dy(1, -20)).expect("shift");
        assert!(dy_le(dy(1, -20), shifted.exact_abs));

        let scaled = scale_const_nonneg(base, core_dy_from_int(2)).expect("scale");
        assert_eq!(dy_cmp(scaled.ideal_hi, core_dy_from_int(8)), 0);

        let sum = err_add_unrounded(base, base).expect("add");
        assert_eq!(dy_cmp(sum.ideal_hi, core_dy_from_int(8)), 0);
        // Same-sign addition has zero cancellation overhead in `exact_abs`.
        let sum_pos = err_add_unrounded(pos, pos).expect("add pos");
        assert_eq!(dy_cmp(sum_pos.exact_abs, core_dy_zero()), 0);

        let prod_sq = err_mul_unrounded(base, base, true).expect("mul sq");
        assert_eq!(dy_cmp(prod_sq.ideal_lo, core_dy_zero()), 0);
        assert_eq!(dy_cmp(prod_sq.ideal_hi, core_dy_from_int(16)), 0);
        let prod_gen = err_mul_unrounded(base, pos, false).expect("mul gen");
        assert_eq!(dy_cmp(prod_gen.ideal_lo, core_dy_from_int(-16)), 0);
        assert_eq!(dy_cmp(prod_gen.ideal_hi, core_dy_from_int(16)), 0);

        let mm_max = err_minmax(base, pos, true).expect("minmax max");
        assert_eq!(dy_cmp(mm_max.ideal_lo, core_dy_from_int(1)), 0);
        let mm_min = err_minmax(base, pos, false).expect("minmax min");
        assert_eq!(dy_cmp(mm_min.ideal_lo, core_dy_from_int(-4)), 0);
        // `exact_rel > 1` clamps to `1` and folds excess into `exact_abs`.
        let large_rel = CoreErrorEnvelope {
            exact_rel: core_dy_from_int(2),
            ..base
        };
        let mm_clamped = err_minmax(large_rel, base, true).expect("minmax clamp");
        assert_eq!(dy_cmp(mm_clamped.exact_rel, core_dy_one()), 0);
        assert!(dy_le(core_dy_from_int(4), mm_clamped.exact_abs));

        let dot_mixed = err_mma_dot_scale(base, 16).expect("dot_scale mixed");
        assert_eq!(dy_cmp(dot_mixed.ideal_hi, core_dy_from_int(64)), 0);
        let dot_same = err_mma_dot_scale(pos, 16).expect("dot_scale same");
        assert_eq!(dy_cmp(dot_same.exact_abs, core_dy_zero()), 0);

        let step_mixed = err_mma_step(dot_mixed, dy(1, -23), dy(1, -149), false).expect("mma_step");
        assert!(dy_le(dy(1, -20), step_mixed.max_abs_err));
        let step_same =
            err_mma_step(dot_same, dy(1, -23), dy(1, -149), true).expect("mma_step same");
        assert!(dy_le(step_same.exact_rel, dy(1, -21)));

        let rounded = against_rounded_spec(base, dy(1, -11), dy(1, -15)).expect("rounded_spec");
        assert!(dy_lt(base.exact_rel, rounded.exact_rel));
        // `u_cast >= 1` fails closed to `None`.
        assert!(against_rounded_spec(base, core_dy_one(), core_dy_zero()).is_none());
    }

    #[test]
    fn public_numerics_apis_fail_closed_on_negative_or_inverted_inputs() {
        let neg = core_dy_from_int(-1);
        let z = core_dy_zero();
        let one = core_dy_one();
        let two = core_dy_from_int(2);

        // `dy_cap_down` / `dy_cap_up` reject out-of-range `max_bits`; `dy_range_abs_min` rejects inverted range.
        assert!(dy_cap_down(one, 0).is_none());
        assert!(dy_cap_down(one, 126).is_none());
        assert!(dy_cap_up(one, 0).is_none());
        assert!(dy_cap_up(one, 126).is_none());
        assert!(dy_range_abs_min(two, one).is_none());

        // `certify_affine_bound` rejects inverted `[s_min, s_max]` and any negative parameter.
        assert!(!certify_affine_bound(two, one, z, z, z, one, one));
        assert!(!certify_affine_bound(neg, one, z, z, z, one, one));
        assert!(!certify_affine_bound(z, neg, z, z, z, one, one));
        assert!(!certify_affine_bound(z, one, neg, z, z, one, one));
        assert!(!certify_affine_bound(z, one, z, neg, z, one, one));
        assert!(!certify_affine_bound(z, one, z, z, neg, one, one));
        assert!(!certify_affine_bound(z, one, z, z, z, neg, one));
        assert!(!certify_affine_bound(z, one, z, z, z, one, neg));

        let base = CoreErrorEnvelope {
            ideal_lo: core_dy_from_int(-2),
            ideal_hi: core_dy_from_int(2),
            mag_lo: z,
            mag_hi: core_dy_from_int(2),
            exact_rel: dy(1, -24),
            exact_abs: z,
            mag_rel: dy(1, -24),
            mag_abs: z,
            max_abs_err: dy(1, -22),
        };
        let bad_rel = CoreErrorEnvelope {
            exact_rel: neg,
            ..base
        };
        let inverted_ideal = CoreErrorEnvelope {
            ideal_lo: two,
            ideal_hi: one,
            ..base
        };

        assert!(scale_const_nonneg(base, neg).is_none());
        assert!(shift_abs_nonneg(base, neg).is_none());
        assert!(compose_local_error(base, neg, z).is_none());
        assert!(compose_local_error(base, z, neg).is_none());
        assert!(against_rounded_spec(base, neg, z).is_none());
        assert!(against_rounded_spec(base, z, neg).is_none());
        assert!(err_add_unrounded(bad_rel, base).is_none());
        assert!(err_add_unrounded(base, bad_rel).is_none());
        assert!(err_mul_unrounded(inverted_ideal, base, false).is_none());
        assert!(err_mul_unrounded(base, bad_rel, false).is_none());
        assert!(err_minmax(bad_rel, base, true).is_none());
        assert!(err_minmax(base, bad_rel, false).is_none());
        assert!(err_mma_dot_scale(base, -1).is_none());
        assert!(err_mma_dot_scale(bad_rel, 4).is_none());
        assert!(err_mma_step(base, neg, z, false).is_none());
        assert!(err_mma_step(base, z, neg, true).is_none());
    }
}
