//! MMA dot-product scaling combinator (`err_mma_dot_scale`).
use super::dyadic::*;
use super::envelope::*;
use super::rat::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf};

/// Finite rational sequence sum.
pub open spec fn rat_sum(s: Seq<SpecRat>) -> SpecRat
    decreases s.len(),
{
    if s.len() == 0 {
        rat_zero()
    } else {
        rat_add(rat_sum(s.subrange(0, s.len() - 1)), s[s.len() - 1])
    }
}

spec fn rat_abs_sum(s: Seq<SpecRat>) -> SpecRat
    decreases s.len(),
{
    if s.len() == 0 {
        rat_zero()
    } else {
        rat_add(rat_abs_sum(s.subrange(0, s.len() - 1)), rat_abs(s[s.len() - 1]))
    }
}

spec fn rat_pos_sum(s: Seq<SpecRat>) -> SpecRat
    decreases s.len(),
{
    if s.len() == 0 {
        rat_zero()
    } else {
        let prev = rat_pos_sum(s.subrange(0, s.len() - 1));
        let last = s[s.len() - 1];
        if rat_le(rat_zero(), last) {
            rat_add(prev, last)
        } else {
            prev
        }
    }
}

spec fn rat_neg_sum(s: Seq<SpecRat>) -> SpecRat
    decreases s.len(),
{
    if s.len() == 0 {
        rat_zero()
    } else {
        let prev = rat_neg_sum(s.subrange(0, s.len() - 1));
        let last = s[s.len() - 1];
        if rat_le(rat_zero(), last) {
            prev
        } else {
            rat_add(prev, rat_neg(last))
        }
    }
}

spec fn rat_diff_abs_sum(hs: Seq<SpecRat>, xs: Seq<SpecRat>) -> SpecRat
    decreases hs.len(),
{
    if hs.len() == 0 {
        rat_zero()
    } else {
        rat_add(
            rat_diff_abs_sum(hs.subrange(0, hs.len() - 1), xs.subrange(0, hs.len() - 1)),
            rat_abs(rat_sub(hs[hs.len() - 1], xs[hs.len() - 1])),
        )
    }
}

/// Elementwise `env_sound` over a `k_len`-term dot product.
pub open spec fn seq_env_sound(
    prod: CoreErrorEnvelope,
    hs: Seq<SpecRat>,
    xs: Seq<SpecRat>,
    ms: Seq<SpecRat>,
) -> bool {
    hs.len() == xs.len() && xs.len() == ms.len() && (forall|i: int|
        0 <= i < hs.len() ==> #[trigger] env_sound(prod, hs[i], xs[i], ms[i]))
}

proof fn lemma_rat_mul_succ_int(n: int, v: SpecRat)
    requires
        rat_wf(v),
    ensures
        rat_eq(rat_add(rat_mul(rat_from_int(n), v), v), rat_mul(rat_from_int(n + 1), v)),
{
    let k_prev = rat_from_int(n);
    let k_cur = rat_from_int(n + 1);
    lemma_rat_mul_one_zero(v);
    lemma_rat_add_congr(rat_mul(k_prev, v), rat_mul(k_prev, v), v, rat_mul(rat_one(), v));
    lemma_rat_mul_distrib_add_right(k_prev, rat_one(), v);
    lemma_rat_eq_sym(
        rat_mul(rat_add(k_prev, rat_one()), v),
        rat_add(rat_mul(k_prev, v), rat_mul(rat_one(), v)),
    );
    lemma_rat_from_int_add(n, 1);
    lemma_rat_mul_congr(rat_add(k_prev, rat_one()), k_cur, v, v);
    lemma_rat_eq_trans(
        rat_add(rat_mul(k_prev, v), v),
        rat_add(rat_mul(k_prev, v), rat_mul(rat_one(), v)),
        rat_mul(rat_add(k_prev, rat_one()), v),
    );
    lemma_rat_eq_trans(
        rat_add(rat_mul(k_prev, v), v),
        rat_mul(rat_add(k_prev, rat_one()), v),
        rat_mul(k_cur, v),
    );
}

proof fn lemma_seq_diff_step(
    h_p: SpecRat,
    h_l: SpecRat,
    x_p: SpecRat,
    x_l: SpecRat,
    diff_p: SpecRat,
)
    requires
        rat_wf(h_p),
        rat_wf(h_l),
        rat_wf(x_p),
        rat_wf(x_l),
        rat_wf(diff_p),
        rat_le(rat_abs(rat_sub(h_p, x_p)), diff_p),
    ensures
        rat_le(
            rat_abs(rat_sub(rat_add(h_p, h_l), rat_add(x_p, x_l))),
            rat_add(diff_p, rat_abs(rat_sub(h_l, x_l))),
        ),
{
    let s1 = rat_sub(rat_add(h_p, h_l), rat_add(x_p, x_l));
    let s2 = rat_add(rat_sub(h_p, x_p), rat_sub(h_l, x_l));
    lemma_rat_sub_add_shuffle(h_p, h_l, x_p, x_l);
    lemma_rat_abs_congr(s1, s2);
    lemma_rat_abs_triangle(rat_sub(h_p, x_p), rat_sub(h_l, x_l));
    lemma_rat_eq_le_congr(
        rat_abs(s1),
        rat_abs(s2),
        rat_add(rat_abs(rat_sub(h_p, x_p)), rat_abs(rat_sub(h_l, x_l))),
        rat_add(rat_abs(rat_sub(h_p, x_p)), rat_abs(rat_sub(h_l, x_l))),
    );
    lemma_rat_add_le_compat(
        rat_abs(rat_sub(h_p, x_p)),
        diff_p,
        rat_abs(rat_sub(h_l, x_l)),
        rat_abs(rat_sub(h_l, x_l)),
    );
    lemma_rat_le_trans(
        rat_abs(s1),
        rat_add(rat_abs(rat_sub(h_p, x_p)), rat_abs(rat_sub(h_l, x_l))),
        rat_add(diff_p, rat_abs(rat_sub(h_l, x_l))),
    );
}

proof fn lemma_seq_affine_step(
    n: int,
    r: SpecRat,
    a: SpecRat,
    diff_p: SpecRat,
    diff_l: SpecRat,
    s_p: SpecRat,
    s_l: SpecRat,
)
    requires
        rat_wf(r),
        rat_wf(a),
        rat_wf(diff_p),
        rat_wf(diff_l),
        rat_wf(s_p),
        rat_wf(s_l),
        rat_le(diff_p, rat_add(rat_mul(r, s_p), rat_mul(rat_from_int(n), a))),
        rat_le(diff_l, rat_add(rat_mul(r, s_l), a)),
    ensures
        rat_le(
            rat_add(diff_p, diff_l),
            rat_add(rat_mul(r, rat_add(s_p, s_l)), rat_mul(rat_from_int(n + 1), a)),
        ),
{
    let k_prev = rat_from_int(n);
    let k_cur = rat_from_int(n + 1);
    lemma_rat_mul_succ_int(n, a);
    lemma_rat_add_le_compat(
        diff_p,
        rat_add(rat_mul(r, s_p), rat_mul(k_prev, a)),
        diff_l,
        rat_add(rat_mul(r, s_l), a),
    );
    lemma_rat_lin_combine_same_r(r, s_p, rat_mul(k_prev, a), s_l, a);
    lemma_rat_add_congr(
        rat_mul(r, rat_add(s_p, s_l)),
        rat_mul(r, rat_add(s_p, s_l)),
        rat_add(rat_mul(k_prev, a), a),
        rat_mul(k_cur, a),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(r, s_p), rat_mul(k_prev, a)), rat_add(rat_mul(r, s_l), a)),
        rat_add(rat_mul(r, rat_add(s_p, s_l)), rat_add(rat_mul(k_prev, a), a)),
        rat_add(rat_mul(r, rat_add(s_p, s_l)), rat_mul(k_cur, a)),
    );
    lemma_rat_le_trans(
        rat_add(diff_p, diff_l),
        rat_add(rat_add(rat_mul(r, s_p), rat_mul(k_prev, a)), rat_add(rat_mul(r, s_l), a)),
        rat_add(rat_mul(r, rat_add(s_p, s_l)), rat_mul(k_cur, a)),
    );
}

proof fn lemma_rat_neg_zero()
    ensures
        rat_eq(rat_neg(rat_zero()), rat_zero()),
        rat_eq(rat_zero(), rat_neg(rat_zero())),
{
    lemma_rat_sub_self_zero(rat_zero());
    lemma_rat_sub_as_add_neg(rat_zero(), rat_zero());
    lemma_rat_add_zero(rat_neg(rat_zero()));
    lemma_rat_eq_sym(rat_sub(rat_zero(), rat_zero()), rat_add(rat_zero(), rat_neg(rat_zero())));
    lemma_rat_eq_sym(rat_add(rat_zero(), rat_neg(rat_zero())), rat_neg(rat_zero()));
    lemma_rat_eq_trans(
        rat_neg(rat_zero()),
        rat_add(rat_zero(), rat_neg(rat_zero())),
        rat_sub(rat_zero(), rat_zero()),
    );
    lemma_rat_eq_trans(rat_neg(rat_zero()), rat_sub(rat_zero(), rat_zero()), rat_zero());
    lemma_rat_eq_sym(rat_neg(rat_zero()), rat_zero());
}

proof fn lemma_seq_pn_step(
    n: int,
    ilo: SpecRat,
    ihi: SpecRat,
    p_pos: SpecRat,
    p_neg: SpecRat,
    sum_p: SpecRat,
    abs_p: SpecRat,
    pp: SpecRat,
    nn: SpecRat,
    x_last: SpecRat,
)
    requires
        rat_wf(ilo),
        rat_wf(ihi),
        rat_wf(p_pos),
        rat_wf(p_neg),
        rat_wf(sum_p),
        rat_wf(abs_p),
        rat_wf(pp),
        rat_wf(nn),
        rat_wf(x_last),
        rat_le(rat_zero(), p_pos),
        rat_le(ihi, p_pos),
        rat_le(rat_zero(), p_neg),
        rat_le(rat_neg(ilo), p_neg),
        rat_le(ilo, x_last),
        rat_le(x_last, ihi),
        rat_le(rat_zero(), pp),
        rat_le(pp, rat_mul(rat_from_int(n), p_pos)),
        rat_le(rat_zero(), nn),
        rat_le(nn, rat_mul(rat_from_int(n), p_neg)),
        rat_eq(sum_p, rat_sub(pp, nn)),
        rat_eq(abs_p, rat_add(pp, nn)),
        rat_le(rat_zero(), ilo) ==> rat_eq(nn, rat_zero()),
        rat_le(ihi, rat_zero()) ==> rat_eq(pp, rat_zero()),
    ensures
        ({
            let pp2 = if rat_le(rat_zero(), x_last) {
                rat_add(pp, x_last)
            } else {
                pp
            };
            let nn2 = if rat_le(rat_zero(), x_last) {
                nn
            } else {
                rat_add(nn, rat_neg(x_last))
            };
            rat_le(rat_zero(), pp2) && rat_le(pp2, rat_mul(rat_from_int(n + 1), p_pos)) && rat_le(
                rat_zero(),
                nn2,
            ) && rat_le(nn2, rat_mul(rat_from_int(n + 1), p_neg)) && rat_eq(
                rat_add(sum_p, x_last),
                rat_sub(pp2, nn2),
            ) && rat_eq(rat_add(abs_p, rat_abs(x_last)), rat_add(pp2, nn2)) && (rat_le(
                rat_zero(),
                ilo,
            ) ==> rat_eq(nn2, rat_zero())) && (rat_le(ihi, rat_zero()) ==> rat_eq(pp2, rat_zero()))
        }),
{
    let k_prev = rat_from_int(n);
    let k_cur = rat_from_int(n + 1);
    lemma_rat_mul_succ_int(n, p_pos);
    lemma_rat_mul_succ_int(n, p_neg);
    lemma_rat_le_trans(x_last, ihi, p_pos);
    lemma_rat_neg_props(ilo, x_last);
    lemma_rat_le_trans(rat_neg(x_last), rat_neg(ilo), p_neg);
    lemma_rat_order_props(rat_zero(), x_last);
    lemma_rat_abs_sign(x_last);

    if rat_le(rat_zero(), x_last) {
        lemma_rat_add_le_compat(rat_zero(), pp, rat_zero(), x_last);
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(pp, x_last));
        lemma_rat_add_le_compat(pp, rat_mul(k_prev, p_pos), x_last, p_pos);
        lemma_rat_le_trans(
            rat_add(pp, x_last),
            rat_add(rat_mul(k_prev, p_pos), p_pos),
            rat_mul(k_cur, p_pos),
        );
        lemma_rat_add_le_compat(nn, rat_mul(k_prev, p_neg), rat_zero(), p_neg);
        lemma_rat_add_zero(nn);
        lemma_rat_le_trans(nn, rat_add(nn, rat_zero()), rat_add(rat_mul(k_prev, p_neg), p_neg));
        lemma_rat_le_trans(nn, rat_add(rat_mul(k_prev, p_neg), p_neg), rat_mul(k_cur, p_neg));

        lemma_rat_add_congr(sum_p, rat_sub(pp, nn), x_last, x_last);
        lemma_rat_add_sub_comm(pp, nn, x_last);
        lemma_rat_eq_trans(
            rat_add(sum_p, x_last),
            rat_add(rat_sub(pp, nn), x_last),
            rat_sub(rat_add(pp, x_last), nn),
        );

        lemma_rat_add_congr(abs_p, rat_add(pp, nn), rat_abs(x_last), x_last);
        lemma_rat_add_rot3(pp, nn, x_last);
        lemma_rat_eq_trans(
            rat_add(abs_p, rat_abs(x_last)),
            rat_add(rat_add(pp, nn), x_last),
            rat_add(rat_add(pp, x_last), nn),
        );

        if rat_le(ihi, rat_zero()) {
            lemma_rat_le_trans(x_last, ihi, rat_zero());
            lemma_rat_le_antisym(x_last, rat_zero());
            lemma_rat_add_congr(pp, rat_zero(), x_last, rat_zero());
            lemma_rat_eq_trans(rat_add(pp, x_last), rat_add(rat_zero(), rat_zero()), rat_zero());
        }
    } else {
        let nx = rat_neg(x_last);
        lemma_rat_neg_zero();
        lemma_rat_neg_props(x_last, rat_zero());
        lemma_rat_eq_le_congr(rat_neg(rat_zero()), rat_zero(), nx, nx);
        lemma_rat_add_le_compat(rat_zero(), nn, rat_zero(), nx);
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), rat_add(nn, nx));
        lemma_rat_add_le_compat(nn, rat_mul(k_prev, p_neg), nx, p_neg);
        lemma_rat_le_trans(
            rat_add(nn, nx),
            rat_add(rat_mul(k_prev, p_neg), p_neg),
            rat_mul(k_cur, p_neg),
        );
        lemma_rat_add_le_compat(pp, rat_mul(k_prev, p_pos), rat_zero(), p_pos);
        lemma_rat_add_zero(pp);
        lemma_rat_le_trans(pp, rat_add(pp, rat_zero()), rat_add(rat_mul(k_prev, p_pos), p_pos));
        lemma_rat_le_trans(pp, rat_add(rat_mul(k_prev, p_pos), p_pos), rat_mul(k_cur, p_pos));

        lemma_rat_add_congr(sum_p, rat_sub(pp, nn), x_last, x_last);
        lemma_rat_add_sub_comm(pp, nn, x_last);
        lemma_rat_eq_trans(
            rat_add(sum_p, x_last),
            rat_add(rat_sub(pp, nn), x_last),
            rat_sub(pp, rat_add(nn, nx)),
        );

        lemma_rat_add_congr(abs_p, rat_add(pp, nn), rat_abs(x_last), nx);
        lemma_rat_add_assoc(pp, nn, nx);
        lemma_rat_eq_trans(
            rat_add(abs_p, rat_abs(x_last)),
            rat_add(rat_add(pp, nn), nx),
            rat_add(pp, rat_add(nn, nx)),
        );

        if rat_le(rat_zero(), ilo) {
            lemma_rat_le_trans(rat_zero(), ilo, x_last);
            assert(false);
        }
    }
}

proof fn lemma_seq_sums_inductive(
    prod: CoreErrorEnvelope,
    hs: Seq<SpecRat>,
    xs: Seq<SpecRat>,
    ms: Seq<SpecRat>,
    p_pos: SpecRat,
    p_neg: SpecRat,
)
    requires
        prod.exact_rel.m >= 0,
        prod.mag_rel.m >= 0,
        rat_wf(p_pos),
        rat_wf(p_neg),
        rat_le(rat_zero(), p_pos),
        rat_le(dy_to_rat(prod.ideal_hi), p_pos),
        rat_le(rat_zero(), p_neg),
        rat_le(rat_neg(dy_to_rat(prod.ideal_lo)), p_neg),
        seq_env_sound(prod, hs, xs, ms),
    ensures
        rat_wf(rat_sum(hs)),
        rat_wf(rat_sum(xs)),
        rat_wf(rat_sum(ms)),
        rat_wf(rat_abs_sum(xs)),
        rat_wf(rat_pos_sum(xs)),
        rat_wf(rat_neg_sum(xs)),
        rat_wf(rat_diff_abs_sum(hs, xs)),
        rat_le(rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.ideal_lo)), rat_sum(xs)),
        rat_le(rat_sum(xs), rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.ideal_hi))),
        rat_le(rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.mag_lo)), rat_sum(ms)),
        rat_le(rat_sum(ms), rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.mag_hi))),
        rat_le(rat_abs_sum(xs), rat_sum(ms)),
        rat_le(rat_abs(rat_sum(xs)), rat_abs_sum(xs)),
        rat_le(rat_abs(rat_sub(rat_sum(hs), rat_sum(xs))), rat_diff_abs_sum(hs, xs)),
        rat_le(
            rat_diff_abs_sum(hs, xs),
            rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.max_abs_err)),
        ),
        rat_le(
            rat_diff_abs_sum(hs, xs),
            rat_add(
                rat_mul(dy_to_rat(prod.exact_rel), rat_abs_sum(xs)),
                rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.exact_abs)),
            ),
        ),
        rat_le(
            rat_diff_abs_sum(hs, xs),
            rat_add(
                rat_mul(dy_to_rat(prod.mag_rel), rat_sum(ms)),
                rat_mul(rat_from_int(hs.len() as int), dy_to_rat(prod.mag_abs)),
            ),
        ),
        rat_le(rat_zero(), rat_pos_sum(xs)),
        rat_le(rat_pos_sum(xs), rat_mul(rat_from_int(hs.len() as int), p_pos)),
        rat_le(rat_zero(), rat_neg_sum(xs)),
        rat_le(rat_neg_sum(xs), rat_mul(rat_from_int(hs.len() as int), p_neg)),
        rat_eq(rat_sum(xs), rat_sub(rat_pos_sum(xs), rat_neg_sum(xs))),
        rat_eq(rat_abs_sum(xs), rat_add(rat_pos_sum(xs), rat_neg_sum(xs))),
        rat_le(rat_zero(), dy_to_rat(prod.ideal_lo)) ==> rat_eq(rat_neg_sum(xs), rat_zero()),
        rat_le(dy_to_rat(prod.ideal_hi), rat_zero()) ==> rat_eq(rat_pos_sum(xs), rat_zero()),
    decreases hs.len(),
{
    lemma_dy_nonneg_iff(prod.exact_rel);
    lemma_dy_nonneg_iff(prod.mag_rel);

    if hs.len() == 0 {
        lemma_rat_mul_one_zero(dy_to_rat(prod.ideal_lo));
        lemma_rat_mul_one_zero(dy_to_rat(prod.ideal_hi));
        lemma_rat_mul_one_zero(dy_to_rat(prod.mag_lo));
        lemma_rat_mul_one_zero(dy_to_rat(prod.mag_hi));
        lemma_rat_mul_one_zero(dy_to_rat(prod.max_abs_err));
        lemma_rat_mul_one_zero(dy_to_rat(prod.exact_rel));
        lemma_rat_mul_one_zero(dy_to_rat(prod.exact_abs));
        lemma_rat_mul_one_zero(dy_to_rat(prod.mag_rel));
        lemma_rat_mul_one_zero(dy_to_rat(prod.mag_abs));
        lemma_rat_mul_one_zero(p_pos);
        lemma_rat_mul_one_zero(p_neg);
        lemma_rat_add_zero(rat_zero());
        lemma_rat_sub_self_zero(rat_zero());
        lemma_rat_abs_sign(rat_zero());
        lemma_rat_abs_congr(rat_sub(rat_zero(), rat_zero()), rat_zero());
        lemma_rat_eq_trans(
            rat_abs(rat_sub(rat_zero(), rat_zero())),
            rat_abs(rat_zero()),
            rat_zero(),
        );
        lemma_rat_add_le_compat(
            rat_zero(),
            rat_mul(dy_to_rat(prod.exact_rel), rat_zero()),
            rat_zero(),
            rat_mul(rat_zero(), dy_to_rat(prod.exact_abs)),
        );
        lemma_rat_le_trans(
            rat_zero(),
            rat_add(rat_zero(), rat_zero()),
            rat_add(
                rat_mul(dy_to_rat(prod.exact_rel), rat_zero()),
                rat_mul(rat_zero(), dy_to_rat(prod.exact_abs)),
            ),
        );
        lemma_rat_add_le_compat(
            rat_zero(),
            rat_mul(dy_to_rat(prod.mag_rel), rat_zero()),
            rat_zero(),
            rat_mul(rat_zero(), dy_to_rat(prod.mag_abs)),
        );
        lemma_rat_le_trans(
            rat_zero(),
            rat_add(rat_zero(), rat_zero()),
            rat_add(
                rat_mul(dy_to_rat(prod.mag_rel), rat_zero()),
                rat_mul(rat_zero(), dy_to_rat(prod.mag_abs)),
            ),
        );
    } else {
        let n: int = hs.len() - 1;
        let hp = hs.subrange(0, n);
        let xp = xs.subrange(0, n);
        let mp = ms.subrange(0, n);
        assert forall|i: int| 0 <= i < hp.len() implies #[trigger] env_sound(
            prod,
            hp[i],
            xp[i],
            mp[i],
        ) by {
            assert(hp[i] == hs[i] && xp[i] == xs[i] && mp[i] == ms[i]);
        }
        lemma_seq_sums_inductive(prod, hp, xp, mp, p_pos, p_neg);
        let h_last = hs[n];
        let x_last = xs[n];
        let m_last = ms[n];
        assert(env_sound(prod, h_last, x_last, m_last));
        let k_prev = rat_from_int(n);
        let k_cur = rat_from_int(n + 1);

        lemma_rat_mul_succ_int(n, dy_to_rat(prod.ideal_lo));
        lemma_rat_mul_succ_int(n, dy_to_rat(prod.ideal_hi));
        lemma_rat_mul_succ_int(n, dy_to_rat(prod.mag_lo));
        lemma_rat_mul_succ_int(n, dy_to_rat(prod.mag_hi));
        lemma_rat_mul_succ_int(n, dy_to_rat(prod.max_abs_err));

        lemma_rat_add_le_compat(
            rat_mul(k_prev, dy_to_rat(prod.ideal_lo)),
            rat_sum(xp),
            dy_to_rat(prod.ideal_lo),
            x_last,
        );
        lemma_rat_le_trans(
            rat_mul(k_cur, dy_to_rat(prod.ideal_lo)),
            rat_add(rat_mul(k_prev, dy_to_rat(prod.ideal_lo)), dy_to_rat(prod.ideal_lo)),
            rat_sum(xs),
        );
        lemma_rat_add_le_compat(
            rat_sum(xp),
            rat_mul(k_prev, dy_to_rat(prod.ideal_hi)),
            x_last,
            dy_to_rat(prod.ideal_hi),
        );
        lemma_rat_le_trans(
            rat_sum(xs),
            rat_add(rat_mul(k_prev, dy_to_rat(prod.ideal_hi)), dy_to_rat(prod.ideal_hi)),
            rat_mul(k_cur, dy_to_rat(prod.ideal_hi)),
        );
        lemma_rat_add_le_compat(
            rat_mul(k_prev, dy_to_rat(prod.mag_lo)),
            rat_sum(mp),
            dy_to_rat(prod.mag_lo),
            m_last,
        );
        lemma_rat_le_trans(
            rat_mul(k_cur, dy_to_rat(prod.mag_lo)),
            rat_add(rat_mul(k_prev, dy_to_rat(prod.mag_lo)), dy_to_rat(prod.mag_lo)),
            rat_sum(ms),
        );
        lemma_rat_add_le_compat(
            rat_sum(mp),
            rat_mul(k_prev, dy_to_rat(prod.mag_hi)),
            m_last,
            dy_to_rat(prod.mag_hi),
        );
        lemma_rat_le_trans(
            rat_sum(ms),
            rat_add(rat_mul(k_prev, dy_to_rat(prod.mag_hi)), dy_to_rat(prod.mag_hi)),
            rat_mul(k_cur, dy_to_rat(prod.mag_hi)),
        );
        lemma_rat_add_le_compat(rat_abs_sum(xp), rat_sum(mp), rat_abs(x_last), m_last);
        lemma_rat_abs_triangle(rat_sum(xp), x_last);
        lemma_rat_add_le_compat(
            rat_abs(rat_sum(xp)),
            rat_abs_sum(xp),
            rat_abs(x_last),
            rat_abs(x_last),
        );
        lemma_rat_le_trans(
            rat_abs(rat_sum(xs)),
            rat_add(rat_abs(rat_sum(xp)), rat_abs(x_last)),
            rat_abs_sum(xs),
        );

        lemma_seq_diff_step(rat_sum(hp), h_last, rat_sum(xp), x_last, rat_diff_abs_sum(hp, xp));

        lemma_rat_add_le_compat(
            rat_diff_abs_sum(hp, xp),
            rat_mul(k_prev, dy_to_rat(prod.max_abs_err)),
            rat_abs(rat_sub(h_last, x_last)),
            dy_to_rat(prod.max_abs_err),
        );
        lemma_rat_le_trans(
            rat_diff_abs_sum(hs, xs),
            rat_add(rat_mul(k_prev, dy_to_rat(prod.max_abs_err)), dy_to_rat(prod.max_abs_err)),
            rat_mul(k_cur, dy_to_rat(prod.max_abs_err)),
        );

        lemma_seq_affine_step(
            n,
            dy_to_rat(prod.exact_rel),
            dy_to_rat(prod.exact_abs),
            rat_diff_abs_sum(hp, xp),
            rat_abs(rat_sub(h_last, x_last)),
            rat_abs_sum(xp),
            rat_abs(x_last),
        );
        lemma_seq_affine_step(
            n,
            dy_to_rat(prod.mag_rel),
            dy_to_rat(prod.mag_abs),
            rat_diff_abs_sum(hp, xp),
            rat_abs(rat_sub(h_last, x_last)),
            rat_sum(mp),
            m_last,
        );
        lemma_seq_pn_step(
            n,
            dy_to_rat(prod.ideal_lo),
            dy_to_rat(prod.ideal_hi),
            p_pos,
            p_neg,
            rat_sum(xp),
            rat_abs_sum(xp),
            rat_pos_sum(xp),
            rat_neg_sum(xp),
            x_last,
        );
    }
}

proof fn lemma_mma_dot_same_sign_abs_eq(
    pp: SpecRat,
    nn: SpecRat,
    x_s: SpecRat,
    abs_s: SpecRat,
    nonneg_only: bool,
)
    requires
        rat_wf(pp),
        rat_wf(nn),
        rat_wf(x_s),
        rat_wf(abs_s),
        rat_le(rat_zero(), pp),
        rat_le(rat_zero(), nn),
        rat_eq(x_s, rat_sub(pp, nn)),
        rat_eq(abs_s, rat_add(pp, nn)),
        nonneg_only ==> rat_eq(nn, rat_zero()),
        !nonneg_only ==> rat_eq(pp, rat_zero()),
    ensures
        rat_eq(abs_s, rat_abs(x_s)),
{
    let p_sub_n = rat_sub(pp, nn);
    let p_add_n = rat_add(pp, nn);
    lemma_rat_neg_zero();
    lemma_rat_abs_congr(x_s, p_sub_n);
    if nonneg_only {
        lemma_rat_sub_congr(pp, pp, nn, rat_zero());
        lemma_rat_sub_as_add_neg(pp, rat_zero());
        lemma_rat_add_congr(pp, pp, rat_neg(rat_zero()), rat_zero());
        lemma_rat_add_zero(pp);
        lemma_rat_eq_trans(p_sub_n, rat_sub(pp, rat_zero()), rat_add(pp, rat_neg(rat_zero())));
        lemma_rat_eq_trans(p_sub_n, rat_add(pp, rat_neg(rat_zero())), rat_add(pp, rat_zero()));
        lemma_rat_eq_trans(p_sub_n, rat_add(pp, rat_zero()), pp);
        lemma_rat_abs_congr(p_sub_n, pp);
        lemma_rat_abs_sign(pp);
        lemma_rat_add_congr(pp, pp, nn, rat_zero());
        lemma_rat_eq_trans(p_add_n, rat_add(pp, rat_zero()), pp);
        lemma_rat_eq_trans(rat_abs(p_sub_n), rat_abs(pp), pp);
        lemma_rat_eq_sym(rat_abs(p_sub_n), pp);
        lemma_rat_eq_trans(p_add_n, pp, rat_abs(p_sub_n));
    } else {
        lemma_rat_sub_congr(pp, rat_zero(), nn, nn);
        lemma_rat_sub_as_add_neg(rat_zero(), nn);
        lemma_rat_add_zero(rat_neg(nn));
        lemma_rat_eq_trans(p_sub_n, rat_sub(rat_zero(), nn), rat_add(rat_zero(), rat_neg(nn)));
        lemma_rat_eq_trans(p_sub_n, rat_add(rat_zero(), rat_neg(nn)), rat_neg(nn));
        lemma_rat_abs_congr(p_sub_n, rat_neg(nn));
        lemma_rat_neg_props(rat_zero(), nn);
        lemma_rat_eq_le_congr(rat_neg(nn), rat_neg(nn), rat_neg(rat_zero()), rat_zero());
        lemma_rat_abs_sign(rat_neg(nn));
        lemma_rat_neg_props(nn, nn);
        lemma_rat_eq_trans(rat_abs(p_sub_n), rat_abs(rat_neg(nn)), rat_neg(rat_neg(nn)));
        lemma_rat_eq_trans(rat_abs(p_sub_n), rat_neg(rat_neg(nn)), nn);
        lemma_rat_add_congr(pp, rat_zero(), nn, nn);
        lemma_rat_add_zero(nn);
        lemma_rat_eq_trans(p_add_n, rat_add(rat_zero(), nn), nn);
        lemma_rat_eq_sym(rat_abs(p_sub_n), nn);
        lemma_rat_eq_trans(p_add_n, nn, rat_abs(p_sub_n));
    }
    lemma_rat_eq_sym(rat_abs(x_s), rat_abs(p_sub_n));
    lemma_rat_eq_trans(abs_s, p_add_n, rat_abs(p_sub_n));
    lemma_rat_eq_trans(abs_s, rat_abs(p_sub_n), rat_abs(x_s));
}

proof fn lemma_mma_dot_mixed_pn_eq(pp: SpecRat, nn: SpecRat, x_s: SpecRat, abs_s: SpecRat)
    requires
        rat_wf(pp),
        rat_wf(nn),
        rat_wf(x_s),
        rat_wf(abs_s),
        rat_eq(x_s, rat_sub(pp, nn)),
        rat_eq(abs_s, rat_add(pp, nn)),
    ensures
        rat_eq(abs_s, rat_add(rat_abs(x_s), rat_mul(rat_from_int(2), rat_min(pp, nn)))),
{
    let p_sub_n = rat_sub(pp, nn);
    let p_add_n = rat_add(pp, nn);
    let mn_pn = rat_min(pp, nn);
    let two_r = rat_from_int(2);
    let rhs_p = rat_add(rat_abs(p_sub_n), rat_mul(two_r, mn_pn));
    lemma_rat_abs_congr(x_s, p_sub_n);
    lemma_rat_mul_one_zero(mn_pn);
    lemma_rat_from_int_add(1, 1);
    lemma_rat_eq_sym(rat_add(rat_one(), rat_one()), two_r);
    lemma_rat_mul_congr(two_r, rat_add(rat_one(), rat_one()), mn_pn, mn_pn);
    lemma_rat_mul_distrib_add_right(rat_one(), rat_one(), mn_pn);
    lemma_rat_add_congr(rat_mul(rat_one(), mn_pn), mn_pn, rat_mul(rat_one(), mn_pn), mn_pn);
    lemma_rat_eq_trans(
        rat_mul(two_r, mn_pn),
        rat_mul(rat_add(rat_one(), rat_one()), mn_pn),
        rat_add(rat_mul(rat_one(), mn_pn), rat_mul(rat_one(), mn_pn)),
    );
    lemma_rat_eq_trans(
        rat_mul(two_r, mn_pn),
        rat_add(rat_mul(rat_one(), mn_pn), rat_mul(rat_one(), mn_pn)),
        rat_add(mn_pn, mn_pn),
    );
    lemma_rat_order_props(pp, nn);
    lemma_rat_abs_sub_ordered(pp, nn);
    if rat_le(pp, nn) {
        lemma_rat_add_congr(rat_abs(p_sub_n), rat_sub(nn, pp), rat_mul(two_r, pp), rat_add(pp, pp));
        lemma_rat_add_assoc(rat_sub(nn, pp), pp, pp);
        lemma_rat_eq_sym(
            rat_add(rat_add(rat_sub(nn, pp), pp), pp),
            rat_add(rat_sub(nn, pp), rat_add(pp, pp)),
        );
        lemma_rat_sub_add_cancel(nn, pp);
        lemma_rat_add_congr(rat_add(rat_sub(nn, pp), pp), nn, pp, pp);
        lemma_rat_add_comm(nn, pp);
        lemma_rat_eq_trans(
            rhs_p,
            rat_add(rat_sub(nn, pp), rat_add(pp, pp)),
            rat_add(rat_add(rat_sub(nn, pp), pp), pp),
        );
        lemma_rat_eq_trans(rhs_p, rat_add(rat_add(rat_sub(nn, pp), pp), pp), rat_add(nn, pp));
        lemma_rat_eq_trans(rhs_p, rat_add(nn, pp), p_add_n);
        lemma_rat_eq_sym(rhs_p, p_add_n);
    } else {
        lemma_rat_add_congr(rat_abs(p_sub_n), p_sub_n, rat_mul(two_r, nn), rat_add(nn, nn));
        lemma_rat_add_assoc(p_sub_n, nn, nn);
        lemma_rat_eq_sym(rat_add(rat_add(p_sub_n, nn), nn), rat_add(p_sub_n, rat_add(nn, nn)));
        lemma_rat_sub_add_cancel(pp, nn);
        lemma_rat_add_congr(rat_add(p_sub_n, nn), pp, nn, nn);
        lemma_rat_eq_trans(
            rhs_p,
            rat_add(p_sub_n, rat_add(nn, nn)),
            rat_add(rat_add(p_sub_n, nn), nn),
        );
        lemma_rat_eq_trans(rhs_p, rat_add(rat_add(p_sub_n, nn), nn), p_add_n);
        lemma_rat_eq_sym(rhs_p, p_add_n);
    }
    lemma_rat_eq_sym(rat_abs(x_s), rat_abs(p_sub_n));
    lemma_rat_add_congr(
        rat_abs(p_sub_n),
        rat_abs(x_s),
        rat_mul(two_r, mn_pn),
        rat_mul(two_r, mn_pn),
    );
    lemma_rat_eq_trans(abs_s, p_add_n, rhs_p);
    lemma_rat_eq_trans(abs_s, rhs_p, rat_add(rat_abs(x_s), rat_mul(two_r, mn_pn)));
}

proof fn lemma_mma_dot_extra_eq(er: SpecRat, ea: SpecRat, k_r: SpecRat, c: SpecRat)
    requires
        rat_wf(er),
        rat_wf(ea),
        rat_wf(k_r),
        rat_wf(c),
    ensures
        rat_eq(
            rat_add(rat_mul(er, rat_mul(rat_from_int(2), rat_mul(k_r, c))), rat_mul(k_r, ea)),
            rat_mul(k_r, rat_add(ea, rat_mul(rat_mul(rat_from_int(2), er), c))),
        ),
{
    let two_r = rat_from_int(2);
    let k_can = rat_mul(k_r, c);
    let extra = rat_mul(er, rat_mul(two_r, k_can));
    let t2ec = rat_mul(rat_mul(two_r, er), c);
    let k_full = rat_mul(k_r, rat_add(ea, t2ec));
    lemma_rat_mul_assoc(er, two_r, k_can);
    lemma_rat_eq_sym(rat_mul(rat_mul(er, two_r), k_can), extra);
    lemma_rat_mul_comm(er, two_r);
    lemma_rat_mul_congr(rat_mul(er, two_r), rat_mul(two_r, er), k_can, k_can);
    lemma_rat_mul_swap_left(rat_mul(two_r, er), k_r, c);
    lemma_rat_eq_trans(
        extra,
        rat_mul(rat_mul(er, two_r), k_can),
        rat_mul(rat_mul(two_r, er), k_can),
    );
    lemma_rat_eq_trans(extra, rat_mul(rat_mul(two_r, er), k_can), rat_mul(k_r, t2ec));
    lemma_rat_add_comm(extra, rat_mul(k_r, ea));
    lemma_rat_add_congr(rat_mul(k_r, ea), rat_mul(k_r, ea), extra, rat_mul(k_r, t2ec));
    lemma_rat_mul_distrib_add_left(k_r, ea, t2ec);
    lemma_rat_eq_sym(k_full, rat_add(rat_mul(k_r, ea), rat_mul(k_r, t2ec)));
    lemma_rat_eq_trans(
        rat_add(extra, rat_mul(k_r, ea)),
        rat_add(rat_mul(k_r, ea), extra),
        rat_add(rat_mul(k_r, ea), rat_mul(k_r, t2ec)),
    );
    lemma_rat_eq_trans(
        rat_add(extra, rat_mul(k_r, ea)),
        rat_add(rat_mul(k_r, ea), rat_mul(k_r, t2ec)),
        k_full,
    );
}

fn mma_dot_mixed_exact_abs(
    k_dy: CoreDy,
    exact_rel: CoreDy,
    exact_abs: CoreDy,
    cancel: CoreDy,
) -> (res: Option<CoreDy>)
    requires
        k_dy.m >= 0,
        rat_le(rat_zero(), dy_to_rat(cancel)),
    ensures
        match res {
            Some(out_ea) => rat_le(
                rat_mul(
                    dy_to_rat(k_dy),
                    rat_add(
                        dy_to_rat(exact_abs),
                        rat_mul(rat_mul(rat_from_int(2), dy_to_rat(exact_rel)), dy_to_rat(cancel)),
                    ),
                ),
                dy_to_rat(out_ea),
            ),
            None => true,
        },
{
    let two = CoreDy::from_int(2);
    let two_er = match dy_mul_up(two, exact_rel) {
        Some(v) => v,
        None => return None,
    };
    let two_er_c = match dy_mul_up(two_er, cancel) {
        Some(v) => v,
        None => return None,
    };
    let per_term = match dy_add_up(exact_abs, two_er_c) {
        Some(v) => v,
        None => return None,
    };
    let out_ea = match dy_mul_up(k_dy, per_term) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_nonneg_iff(k_dy);
        let t2e = rat_mul(rat_from_int(2), dy_to_rat(exact_rel));
        let t2ec = rat_mul(t2e, dy_to_rat(cancel));
        lemma_rat_mul_congr(
            dy_to_rat(two),
            rat_from_int(2),
            dy_to_rat(exact_rel),
            dy_to_rat(exact_rel),
        );
        lemma_rat_eq_le_congr(
            t2e,
            rat_mul(dy_to_rat(two), dy_to_rat(exact_rel)),
            dy_to_rat(two_er),
            dy_to_rat(two_er),
        );
        lemma_rat_mul_le_nonneg(dy_to_rat(cancel), t2e, dy_to_rat(two_er));
        lemma_rat_le_trans(
            t2ec,
            rat_mul(dy_to_rat(two_er), dy_to_rat(cancel)),
            dy_to_rat(two_er_c),
        );
        lemma_rat_add_le_compat(
            dy_to_rat(exact_abs),
            dy_to_rat(exact_abs),
            t2ec,
            dy_to_rat(two_er_c),
        );
        lemma_rat_le_trans(
            rat_add(dy_to_rat(exact_abs), t2ec),
            rat_add(dy_to_rat(exact_abs), dy_to_rat(two_er_c)),
            dy_to_rat(per_term),
        );
        lemma_rat_mul_le_nonneg(
            dy_to_rat(k_dy),
            rat_add(dy_to_rat(exact_abs), t2ec),
            dy_to_rat(per_term),
        );
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(k_dy), rat_add(dy_to_rat(exact_abs), t2ec)),
            rat_mul(dy_to_rat(k_dy), dy_to_rat(per_term)),
            dy_to_rat(out_ea),
        );
    }
    Some(out_ea)
}

proof fn lemma_err_mma_dot_exact_mixed(
    dh: SpecRat,
    diff_s: SpecRat,
    x_s: SpecRat,
    abs_s: SpecRat,
    pp: SpecRat,
    nn: SpecRat,
    p_pos: SpecRat,
    p_neg: SpecRat,
    cancel: SpecRat,
    er: SpecRat,
    ea: SpecRat,
    k_r: SpecRat,
    rk: SpecRat,
    exact_abs_out: SpecRat,
)
    requires
        rat_wf(dh),
        rat_wf(diff_s),
        rat_wf(x_s),
        rat_wf(abs_s),
        rat_wf(pp),
        rat_wf(nn),
        rat_wf(p_pos),
        rat_wf(p_neg),
        rat_wf(cancel),
        rat_wf(er),
        rat_wf(ea),
        rat_wf(k_r),
        rat_wf(rk),
        rat_wf(exact_abs_out),
        rat_le(rat_zero(), er),
        rat_le(rat_zero(), k_r),
        rat_eq(rk, k_r),
        rat_le(dh, diff_s),
        rat_le(diff_s, rat_add(rat_mul(er, abs_s), rat_mul(k_r, ea))),
        rat_eq(x_s, rat_sub(pp, nn)),
        rat_eq(abs_s, rat_add(pp, nn)),
        rat_le(pp, rat_mul(k_r, p_pos)),
        rat_le(nn, rat_mul(k_r, p_neg)),
        rat_eq(cancel, rat_min(p_pos, p_neg)),
        rat_le(
            rat_mul(rk, rat_add(ea, rat_mul(rat_mul(rat_from_int(2), er), cancel))),
            exact_abs_out,
        ),
    ensures
        rat_le(dh, rat_add(rat_mul(er, rat_abs(x_s)), exact_abs_out)),
{
    lemma_rat_from_int_order(0, 2);
    let mn_pn = rat_min(pp, nn);
    let two_r = rat_from_int(2);
    let k_can = rat_mul(k_r, cancel);
    lemma_mma_dot_mixed_pn_eq(pp, nn, x_s, abs_s);
    lemma_rat_max_min_props(pp, nn);
    if rat_le(p_pos, p_neg) {
        lemma_rat_mul_le_nonneg(k_r, p_pos, cancel);
        lemma_rat_le_trans(mn_pn, pp, rat_mul(k_r, p_pos));
        lemma_rat_le_trans(mn_pn, rat_mul(k_r, p_pos), k_can);
    } else {
        lemma_rat_mul_le_nonneg(k_r, p_neg, cancel);
        lemma_rat_le_trans(mn_pn, nn, rat_mul(k_r, p_neg));
        lemma_rat_le_trans(mn_pn, rat_mul(k_r, p_neg), k_can);
    }
    let extra = rat_mul(er, rat_mul(two_r, k_can));
    let k_full = rat_mul(k_r, rat_add(ea, rat_mul(rat_mul(two_r, er), cancel)));
    lemma_rat_mul_congr(
        rk,
        k_r,
        rat_add(ea, rat_mul(rat_mul(two_r, er), cancel)),
        rat_add(ea, rat_mul(rat_mul(two_r, er), cancel)),
    );
    lemma_rat_mul_le_nonneg(two_r, mn_pn, k_can);
    lemma_rat_add_le_compat(
        rat_abs(x_s),
        rat_abs(x_s),
        rat_mul(two_r, mn_pn),
        rat_mul(two_r, k_can),
    );
    lemma_rat_le_trans(
        abs_s,
        rat_add(rat_abs(x_s), rat_mul(two_r, mn_pn)),
        rat_add(rat_abs(x_s), rat_mul(two_r, k_can)),
    );
    lemma_rat_mul_le_nonneg(er, abs_s, rat_add(rat_abs(x_s), rat_mul(two_r, k_can)));
    lemma_rat_mul_distrib_add_left(er, rat_abs(x_s), rat_mul(two_r, k_can));
    lemma_rat_le_trans(
        rat_mul(er, abs_s),
        rat_mul(er, rat_add(rat_abs(x_s), rat_mul(two_r, k_can))),
        rat_add(rat_mul(er, rat_abs(x_s)), extra),
    );
    lemma_rat_add_le_compat(
        rat_mul(er, abs_s),
        rat_add(rat_mul(er, rat_abs(x_s)), extra),
        rat_mul(k_r, ea),
        rat_mul(k_r, ea),
    );
    lemma_rat_le_trans(dh, diff_s, rat_add(rat_mul(er, abs_s), rat_mul(k_r, ea)));
    lemma_rat_le_trans(
        dh,
        rat_add(rat_mul(er, abs_s), rat_mul(k_r, ea)),
        rat_add(rat_add(rat_mul(er, rat_abs(x_s)), extra), rat_mul(k_r, ea)),
    );
    lemma_rat_add_assoc(rat_mul(er, rat_abs(x_s)), extra, rat_mul(k_r, ea));
    lemma_rat_le_trans(
        dh,
        rat_add(rat_add(rat_mul(er, rat_abs(x_s)), extra), rat_mul(k_r, ea)),
        rat_add(rat_mul(er, rat_abs(x_s)), rat_add(extra, rat_mul(k_r, ea))),
    );
    lemma_mma_dot_extra_eq(er, ea, k_r, cancel);
    lemma_rat_le_trans(
        rat_add(extra, rat_mul(k_r, ea)),
        k_full,
        rat_mul(rk, rat_add(ea, rat_mul(rat_mul(two_r, er), cancel))),
    );
    lemma_rat_le_trans(
        rat_add(extra, rat_mul(k_r, ea)),
        rat_mul(rk, rat_add(ea, rat_mul(rat_mul(two_r, er), cancel))),
        exact_abs_out,
    );
    lemma_rat_add_le_compat(
        rat_mul(er, rat_abs(x_s)),
        rat_mul(er, rat_abs(x_s)),
        rat_add(extra, rat_mul(k_r, ea)),
        exact_abs_out,
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_mul(er, rat_abs(x_s)), rat_add(extra, rat_mul(k_r, ea))),
        rat_add(rat_mul(er, rat_abs(x_s)), exact_abs_out),
    );
}

proof fn lemma_err_mma_dot_range_mag_maxe(
    prod: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    k_dy: CoreDy,
    k_len: i64,
    h_s: SpecRat,
    x_s: SpecRat,
    m_s: SpecRat,
    abs_s: SpecRat,
    diff_s: SpecRat,
)
    requires
        rat_wf(h_s),
        rat_wf(x_s),
        rat_wf(m_s),
        rat_wf(abs_s),
        rat_wf(diff_s),
        rat_eq(dy_to_rat(k_dy), rat_from_int(k_len as int)),
        rat_le(rat_mul(rat_from_int(k_len as int), dy_to_rat(prod.ideal_lo)), x_s),
        rat_le(x_s, rat_mul(rat_from_int(k_len as int), dy_to_rat(prod.ideal_hi))),
        rat_le(rat_mul(rat_from_int(k_len as int), dy_to_rat(prod.mag_lo)), m_s),
        rat_le(m_s, rat_mul(rat_from_int(k_len as int), dy_to_rat(prod.mag_hi))),
        rat_le(abs_s, m_s),
        rat_le(rat_abs(x_s), abs_s),
        rat_le(rat_abs(rat_sub(h_s, x_s)), diff_s),
        rat_le(diff_s, rat_mul(rat_from_int(k_len as int), dy_to_rat(prod.max_abs_err))),
        rat_le(
            diff_s,
            rat_add(
                rat_mul(dy_to_rat(prod.mag_rel), m_s),
                rat_mul(rat_from_int(k_len as int), dy_to_rat(prod.mag_abs)),
            ),
        ),
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.ideal_lo))),
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.ideal_hi)), dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_lo))),
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_hi)), dy_to_rat(unnorm.mag_hi)),
        unnorm.mag_rel == prod.mag_rel,
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_abs)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.max_abs_err)),
            dy_to_rat(unnorm.max_abs_err),
        ),
    ensures
        rat_le(dy_to_rat(unnorm.ideal_lo), x_s),
        rat_le(x_s, dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), m_s),
        rat_le(m_s, dy_to_rat(unnorm.mag_hi)),
        rat_le(rat_abs(x_s), m_s),
        rat_le(rat_abs(rat_sub(h_s, x_s)), dy_to_rat(unnorm.max_abs_err)),
        rat_le(
            rat_abs(rat_sub(h_s, x_s)),
            rat_add(rat_mul(dy_to_rat(unnorm.mag_rel), m_s), dy_to_rat(unnorm.mag_abs)),
        ),
{
    let k_r = rat_from_int(k_len as int);
    let rk = dy_to_rat(k_dy);
    let dh = rat_abs(rat_sub(h_s, x_s));
    lemma_rat_mul_congr(rk, k_r, dy_to_rat(prod.ideal_lo), dy_to_rat(prod.ideal_lo));
    lemma_rat_mul_congr(rk, k_r, dy_to_rat(prod.ideal_hi), dy_to_rat(prod.ideal_hi));
    lemma_rat_mul_congr(rk, k_r, dy_to_rat(prod.mag_lo), dy_to_rat(prod.mag_lo));
    lemma_rat_mul_congr(rk, k_r, dy_to_rat(prod.mag_hi), dy_to_rat(prod.mag_hi));
    lemma_rat_mul_congr(rk, k_r, dy_to_rat(prod.max_abs_err), dy_to_rat(prod.max_abs_err));
    lemma_rat_mul_congr(rk, k_r, dy_to_rat(prod.mag_abs), dy_to_rat(prod.mag_abs));

    lemma_rat_le_trans(
        dy_to_rat(unnorm.ideal_lo),
        rat_mul(rk, dy_to_rat(prod.ideal_lo)),
        rat_mul(k_r, dy_to_rat(prod.ideal_lo)),
    );
    lemma_rat_le_trans(dy_to_rat(unnorm.ideal_lo), rat_mul(k_r, dy_to_rat(prod.ideal_lo)), x_s);
    lemma_rat_le_trans(
        x_s,
        rat_mul(k_r, dy_to_rat(prod.ideal_hi)),
        rat_mul(rk, dy_to_rat(prod.ideal_hi)),
    );
    lemma_rat_le_trans(x_s, rat_mul(rk, dy_to_rat(prod.ideal_hi)), dy_to_rat(unnorm.ideal_hi));
    lemma_rat_le_trans(
        dy_to_rat(unnorm.mag_lo),
        rat_mul(rk, dy_to_rat(prod.mag_lo)),
        rat_mul(k_r, dy_to_rat(prod.mag_lo)),
    );
    lemma_rat_le_trans(dy_to_rat(unnorm.mag_lo), rat_mul(k_r, dy_to_rat(prod.mag_lo)), m_s);
    lemma_rat_le_trans(
        m_s,
        rat_mul(k_r, dy_to_rat(prod.mag_hi)),
        rat_mul(rk, dy_to_rat(prod.mag_hi)),
    );
    lemma_rat_le_trans(m_s, rat_mul(rk, dy_to_rat(prod.mag_hi)), dy_to_rat(unnorm.mag_hi));
    lemma_rat_le_trans(rat_abs(x_s), abs_s, m_s);
    lemma_rat_le_trans(dh, diff_s, rat_mul(k_r, dy_to_rat(prod.max_abs_err)));
    lemma_rat_le_trans(
        dh,
        rat_mul(k_r, dy_to_rat(prod.max_abs_err)),
        rat_mul(rk, dy_to_rat(prod.max_abs_err)),
    );
    lemma_rat_le_trans(dh, rat_mul(rk, dy_to_rat(prod.max_abs_err)), dy_to_rat(unnorm.max_abs_err));

    lemma_rat_le_trans(
        rat_mul(k_r, dy_to_rat(prod.mag_abs)),
        rat_mul(rk, dy_to_rat(prod.mag_abs)),
        dy_to_rat(unnorm.mag_abs),
    );
    lemma_rat_add_le_compat(
        rat_mul(dy_to_rat(prod.mag_rel), m_s),
        rat_mul(dy_to_rat(prod.mag_rel), m_s),
        rat_mul(k_r, dy_to_rat(prod.mag_abs)),
        dy_to_rat(unnorm.mag_abs),
    );
    lemma_rat_le_trans(
        dh,
        diff_s,
        rat_add(rat_mul(dy_to_rat(prod.mag_rel), m_s), rat_mul(k_r, dy_to_rat(prod.mag_abs))),
    );
    lemma_rat_le_trans(
        dh,
        rat_add(rat_mul(dy_to_rat(prod.mag_rel), m_s), rat_mul(k_r, dy_to_rat(prod.mag_abs))),
        rat_add(rat_mul(dy_to_rat(prod.mag_rel), m_s), dy_to_rat(unnorm.mag_abs)),
    );
}

proof fn lemma_err_mma_dot_scale_sound_at(
    prod: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    k_dy: CoreDy,
    k_len: i64,
    same_sign: bool,
    p_pos: CoreDy,
    p_neg: CoreDy,
    cancel: CoreDy,
    hs: Seq<SpecRat>,
    xs: Seq<SpecRat>,
    ms: Seq<SpecRat>,
)
    requires
        k_len >= 0,
        prod.exact_rel.m >= 0,
        prod.mag_rel.m >= 0,
        hs.len() == k_len as nat,
        seq_env_sound(prod, hs, xs, ms),
        rat_eq(dy_to_rat(k_dy), rat_from_int(k_len as int)),
        same_sign == (rat_le(rat_zero(), dy_to_rat(prod.ideal_lo)) || rat_le(
            dy_to_rat(prod.ideal_hi),
            rat_zero(),
        )),
        rat_le(rat_zero(), dy_to_rat(p_pos)),
        rat_le(dy_to_rat(prod.ideal_hi), dy_to_rat(p_pos)),
        rat_le(rat_zero(), dy_to_rat(p_neg)),
        rat_le(rat_neg(dy_to_rat(prod.ideal_lo)), dy_to_rat(p_neg)),
        rat_eq(dy_to_rat(cancel), rat_min(dy_to_rat(p_pos), dy_to_rat(p_neg))),
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.ideal_lo))),
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.ideal_hi)), dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_lo))),
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_hi)), dy_to_rat(unnorm.mag_hi)),
        unnorm.exact_rel == prod.exact_rel,
        unnorm.mag_rel == prod.mag_rel,
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_abs)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.max_abs_err)),
            dy_to_rat(unnorm.max_abs_err),
        ),
        same_sign ==> rat_le(
            rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.exact_abs)),
            dy_to_rat(unnorm.exact_abs),
        ),
        !same_sign ==> rat_le(
            rat_mul(
                dy_to_rat(k_dy),
                rat_add(
                    dy_to_rat(prod.exact_abs),
                    rat_mul(rat_mul(rat_from_int(2), dy_to_rat(prod.exact_rel)), dy_to_rat(cancel)),
                ),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
    ensures
        env_sound(unnorm, rat_sum(hs), rat_sum(xs), rat_sum(ms)),
{
    lemma_dy_nonneg_iff(prod.exact_rel);
    lemma_rat_from_int_order(0, k_len as int);
    lemma_seq_sums_inductive(prod, hs, xs, ms, dy_to_rat(p_pos), dy_to_rat(p_neg));

    let k_r = rat_from_int(k_len as int);
    let rk = dy_to_rat(k_dy);
    let h_s = rat_sum(hs);
    let x_s = rat_sum(xs);
    let m_s = rat_sum(ms);
    let dh = rat_abs(rat_sub(h_s, x_s));
    let diff_s = rat_diff_abs_sum(hs, xs);
    lemma_err_mma_dot_range_mag_maxe(
        prod,
        unnorm,
        k_dy,
        k_len,
        h_s,
        x_s,
        m_s,
        rat_abs_sum(xs),
        diff_s,
    );

    let er = dy_to_rat(prod.exact_rel);
    let ea = dy_to_rat(prod.exact_abs);
    let pp = rat_pos_sum(xs);
    let nn = rat_neg_sum(xs);
    if same_sign {
        lemma_rat_mul_congr(rk, k_r, ea, ea);
        lemma_mma_dot_same_sign_abs_eq(
            pp,
            nn,
            x_s,
            rat_abs_sum(xs),
            rat_le(rat_zero(), dy_to_rat(prod.ideal_lo)),
        );
        lemma_rat_mul_le_nonneg(er, rat_abs_sum(xs), rat_abs(x_s));
        lemma_rat_le_trans(rat_mul(k_r, ea), rat_mul(rk, ea), dy_to_rat(unnorm.exact_abs));
        lemma_rat_add_le_compat(
            rat_mul(er, rat_abs_sum(xs)),
            rat_mul(er, rat_abs(x_s)),
            rat_mul(k_r, ea),
            dy_to_rat(unnorm.exact_abs),
        );
        lemma_rat_le_trans(dh, diff_s, rat_add(rat_mul(er, rat_abs_sum(xs)), rat_mul(k_r, ea)));
        lemma_rat_le_trans(
            dh,
            rat_add(rat_mul(er, rat_abs_sum(xs)), rat_mul(k_r, ea)),
            rat_add(rat_mul(er, rat_abs(x_s)), dy_to_rat(unnorm.exact_abs)),
        );
    } else {
        lemma_err_mma_dot_exact_mixed(
            dh,
            diff_s,
            x_s,
            rat_abs_sum(xs),
            pp,
            nn,
            dy_to_rat(p_pos),
            dy_to_rat(p_neg),
            dy_to_rat(cancel),
            er,
            ea,
            k_r,
            rk,
            dy_to_rat(unnorm.exact_abs),
        );
    }
}

proof fn lemma_err_mma_dot_scale_finalize(
    prod: CoreErrorEnvelope,
    unnorm: CoreErrorEnvelope,
    out: CoreErrorEnvelope,
    k_dy: CoreDy,
    k_len: i64,
    same_sign: bool,
    p_pos: CoreDy,
    p_neg: CoreDy,
    cancel: CoreDy,
)
    requires
        k_len >= 0,
        prod.exact_rel.m >= 0,
        prod.mag_rel.m >= 0,
        rat_eq(dy_to_rat(k_dy), rat_from_int(k_len as int)),
        same_sign == (rat_le(rat_zero(), dy_to_rat(prod.ideal_lo)) || rat_le(
            dy_to_rat(prod.ideal_hi),
            rat_zero(),
        )),
        rat_le(rat_zero(), dy_to_rat(p_pos)),
        rat_le(dy_to_rat(prod.ideal_hi), dy_to_rat(p_pos)),
        rat_le(rat_zero(), dy_to_rat(p_neg)),
        rat_le(rat_neg(dy_to_rat(prod.ideal_lo)), dy_to_rat(p_neg)),
        rat_eq(dy_to_rat(cancel), rat_min(dy_to_rat(p_pos), dy_to_rat(p_neg))),
        rat_le(dy_to_rat(unnorm.ideal_lo), rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.ideal_lo))),
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.ideal_hi)), dy_to_rat(unnorm.ideal_hi)),
        rat_le(dy_to_rat(unnorm.mag_lo), rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_lo))),
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_hi)), dy_to_rat(unnorm.mag_hi)),
        unnorm.exact_rel == prod.exact_rel,
        unnorm.mag_rel == prod.mag_rel,
        rat_le(rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.mag_abs)), dy_to_rat(unnorm.mag_abs)),
        rat_le(
            rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.max_abs_err)),
            dy_to_rat(unnorm.max_abs_err),
        ),
        same_sign ==> rat_le(
            rat_mul(dy_to_rat(k_dy), dy_to_rat(prod.exact_abs)),
            dy_to_rat(unnorm.exact_abs),
        ),
        !same_sign ==> rat_le(
            rat_mul(
                dy_to_rat(k_dy),
                rat_add(
                    dy_to_rat(prod.exact_abs),
                    rat_mul(rat_mul(rat_from_int(2), dy_to_rat(prod.exact_rel)), dy_to_rat(cancel)),
                ),
            ),
            dy_to_rat(unnorm.exact_abs),
        ),
        forall|h: SpecRat, x_star: SpecRat, m_star: SpecRat| #[trigger]
            env_sound(unnorm, h, x_star, m_star) ==> env_sound(out, h, x_star, m_star),
    ensures
        forall|hs: Seq<SpecRat>, xs: Seq<SpecRat>, ms: Seq<SpecRat>|
            hs.len() == k_len as nat && #[trigger] seq_env_sound(prod, hs, xs, ms) ==> env_sound(
                out,
                rat_sum(hs),
                rat_sum(xs),
                rat_sum(ms),
            ),
{
    assert forall|hs: Seq<SpecRat>, xs: Seq<SpecRat>, ms: Seq<SpecRat>|
        hs.len() == k_len as nat && #[trigger] seq_env_sound(prod, hs, xs, ms) implies env_sound(
        out,
        rat_sum(hs),
        rat_sum(xs),
        rat_sum(ms),
    ) by {
        lemma_err_mma_dot_scale_sound_at(
            prod,
            unnorm,
            k_dy,
            k_len,
            same_sign,
            p_pos,
            p_neg,
            cancel,
            hs,
            xs,
            ms,
        );
    }
}

/// Scales a per-product `CoreErrorEnvelope` across `k_len >= 0` terms of an `mma.sync` dot product.
/// Fails closed to `None` when `k_len < 0` or relative error coefficients are negative.
pub fn err_mma_dot_scale(prod: CoreErrorEnvelope, k_len: i64) -> (res: Option<CoreErrorEnvelope>)
    ensures
        match res {
            Some(out) => k_len >= 0 && env_wf(out) && (forall|
                hs: Seq<SpecRat>,
                xs: Seq<SpecRat>,
                ms: Seq<SpecRat>,
            |
                hs.len() == k_len as nat && #[trigger] seq_env_sound(prod, hs, xs, ms)
                    ==> env_sound(out, rat_sum(hs), rat_sum(xs), rat_sum(ms))),
            None => true,
        },
{
    if k_len < 0 || prod.exact_rel.m < 0 || prod.mag_rel.m < 0 {
        return None;
    }
    let z = CoreDy::zero();
    let k_dy = CoreDy::from_int(k_len);
    let same_sign = dy_le(z, prod.ideal_lo) || dy_le(prod.ideal_hi, z);
    let p_pos = dy_max(prod.ideal_hi, z);
    let ilo_neg = match dy_neg(prod.ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let p_neg = dy_max(ilo_neg, z);
    let cancel = dy_min(p_pos, p_neg);
    proof {
        if rat_le(dy_to_rat(p_pos), dy_to_rat(p_neg)) {
            lemma_rat_eq_le_congr(rat_zero(), rat_zero(), dy_to_rat(p_pos), dy_to_rat(cancel));
        } else {
            lemma_rat_eq_le_congr(rat_zero(), rat_zero(), dy_to_rat(p_neg), dy_to_rat(cancel));
        }
        lemma_rat_eq_le_congr(
            dy_to_rat(ilo_neg),
            rat_neg(dy_to_rat(prod.ideal_lo)),
            dy_to_rat(p_neg),
            dy_to_rat(p_neg),
        );
    }
    let exact_abs = if same_sign {
        match dy_mul_up(k_dy, prod.exact_abs) {
            Some(v) => v,
            None => return None,
        }
    } else {
        match mma_dot_mixed_exact_abs(k_dy, prod.exact_rel, prod.exact_abs, cancel) {
            Some(v) => v,
            None => return None,
        }
    };
    let ideal_lo = match dy_mul_down(k_dy, prod.ideal_lo) {
        Some(v) => v,
        None => return None,
    };
    let ideal_hi = match dy_mul_up(k_dy, prod.ideal_hi) {
        Some(v) => v,
        None => return None,
    };
    let mag_lo = match dy_mul_down(k_dy, prod.mag_lo) {
        Some(v) => v,
        None => return None,
    };
    let mag_hi = match dy_mul_up(k_dy, prod.mag_hi) {
        Some(v) => v,
        None => return None,
    };
    let mag_abs = match dy_mul_up(k_dy, prod.mag_abs) {
        Some(v) => v,
        None => return None,
    };
    let max_abs_err = match dy_mul_up(k_dy, prod.max_abs_err) {
        Some(v) => v,
        None => return None,
    };
    let unnorm = CoreErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo,
        mag_hi,
        exact_rel: prod.exact_rel,
        exact_abs,
        mag_rel: prod.mag_rel,
        mag_abs,
        max_abs_err,
    };
    let out = match core_env_tighten(unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_err_mma_dot_scale_finalize(
            prod,
            unnorm,
            out,
            k_dy,
            k_len,
            same_sign,
            p_pos,
            p_neg,
            cancel,
        );
    }
    Some(out)
}

} // verus!
