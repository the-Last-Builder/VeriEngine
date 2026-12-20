//! Tight `ex2.approx.ftz` rescale factor, per-key shifted weight, and BF16
//! epilogue rounding bounds for online and two-pass rescaled-monoid reductions.
use super::err::*;
use crate::model_proofs::hardware_envelope::drift;
use crate::model_proofs::hardware_envelope::envelope::*;
use crate::model_proofs::hardware_envelope::weight_precision::*;
use verikernel_model::hardware::scalar::envelope::shift::drift as shift_drift;
use verikernel_model::hardware::scalar::envelope::*;
use verikernel_model::hardware::scalar::ex2;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::analysis::variation::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Tight exponential relative variation: `|x - y| <= 2^-16 ==> |exp(x) - exp(y)| <= exp(x) * 2^-15`.
proof fn lemma_exp_variation_tight(x: Cut, y: Cut)
    requires
        x.wf() && y.wf(),
        x.sub(y).abs().le(Cut::point(1real / 65536real)),
    ensures
        x.exp().wf() && x.exp().above(0real),
        y.exp().wf() && y.exp().above(0real),
        x.exp().sub(y.exp()).abs().le(x.exp().mul(Cut::point(1real / 32768real))),
{
    let h = 1real / 65536real;
    let r = 1real / 32768real;
    let d = y.sub(x);
    addition::lemma_sub(y, x);
    lemma_cut_abs_symmetric(y, x);
    let zero = Cut::point(0real);
    lemma_point(0real);
    ring::quotient::lemma_abs(d);
    addition::lemma_neg(d);
    lemma_order(d, zero);
    lemma_order(d.neg(), zero);
    limits::lemma_endpoints(d.abs(), h);
    verimath_check::model_proofs::analysis::exponential::lemma_exp(d.abs());
    series::lemma_series_upper(d.abs(), h, 0);
    series::lemma_linear_terms(h);
    assert(verimath_model::analysis::series::upper(h, 0) == 1real + r);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(d, d.abs());
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(d.neg(), d.abs());
    let e = d.neg().exp();
    verimath_check::model_proofs::analysis::exponential::lemma_exp(d.neg());
    limits::lemma_endpoints(e, 1real + r);
    assert(!e.above(1real + r));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_neg(d.neg());
    positive::lemma_inverse_order(e, 1real + r);
    verimath_check::model_proofs::analysis::exponential::lemma_exp(d);
    limits::lemma_endpoints(d.exp(), 1real / (1real + r));
    limits::lemma_point_order(1real - r, 1real / (1real + r));

    let a = x.exp();
    let b = y.exp();
    verimath_check::model_proofs::analysis::exponential::lemma_exp(x);
    verimath_check::model_proofs::analysis::exponential::lemma_exp(y);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_sub(y, x);
    ring::lemma_mul(d.exp(), a);
    let lo = Cut::point(1real - r);
    let hi = Cut::point(1real + r);
    let one = Cut::point(1real);
    let t = Cut::point(r);
    lemma_point(1real - r);
    lemma_point(1real + r);
    lemma_point(1real);
    lemma_point(r);
    ring::lemma_mul(lo, a);
    ring::lemma_mul(hi, a);
    ring::lemma_mul_order(lo, d.exp(), a);
    ring::lemma_mul_order(d.exp(), hi, a);
    let c = a.mul(t);
    addition::lemma_neg(t);
    addition::lemma_add_points(r, 0real);
    addition::lemma_add_points(1real, r);
    addition::lemma_add_points(1real, -r);
    ring::lemma_mul_one(a);
    ring::lemma_mul(a, t);
    ring::lemma_mul_neg(a, t);
    ring::lemma_distributive(a, one, t);
    ring::lemma_distributive(a, one, t.neg());
    assert(a.sub(c).le(b) && b.le(a.add(c)));
    addition::lemma_sub(a, c);
    addition::lemma_neg(a);
    addition::lemma_neg(b);
    addition::lemma_add(b, c);
    addition::lemma_add(a, c);
    addition::lemma_add_order(a.sub(c), b, c);
    addition::lemma_add_order(a, b.add(c), b.neg());
    addition::lemma_add_assoc(c, b, b.neg());
    addition::lemma_add(c, b);
    addition::lemma_add(b, b.neg());
    addition::lemma_add_zero(c);
    addition::lemma_sub(a, b);
    assert(a.sub(b).le(c));
    addition::lemma_add_order(b, a.add(c), a.neg());
    addition::lemma_add_assoc(c, a, a.neg());
    addition::lemma_add(c, a);
    addition::lemma_add(a, a.neg());
    addition::lemma_sub(b, a);
    assert(b.sub(a).le(c));
    addition::lemma_neg_add(a, b.neg());
    addition::lemma_add(a.neg(), b);
    assert(a.sub(b).neg() == b.sub(a));
    ring::quotient::lemma_abs(a.sub(b));
    lemma_order(a.sub(b), zero);
}

proof fn lemma_rescale_factor_one_alpha(
    arch: TargetArch,
    m_prev: int,
    m_new: int,
    a: int,
    alpha: int,
    z: Cut,
    e_scale: Cut,
)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) <= 0real,
        rat_wf(flushed(a)),
        flushed(a).num <= 0,
        Storage::F32.decode(m_prev) == Storage::F32.decode(m_new) ==> flushed(a) == rat_zero(),
        ex2_approx_ftz_f32(arch, a).allows(alpha),
        z == Cut::point(rat_real(flushed(a))).mul(Cut::point(2real).log()),
        z.wf() && e_scale.wf() && z.exp().wf() && z.exp().above(0real) && z.exp().le(
            Cut::point(1real),
        ),
        z.exp().sub(e_scale).abs().le(z.exp().mul(Cut::point(1real / 32768real))),
    ensures
        ({
            let t = Storage::F32;
            let av = t.decode(alpha);
            &&& t.finite(alpha)
            &&& 0real <= av <= 1real + 1real / 1048576real
            &&& (t.decode(m_prev) == t.decode(m_new) ==> alpha == 0x3f80_0000 && av == 1real)
            &&& Cut::point(av).sub(e_scale).abs().le(Cut::point(av / 16384real + two(-123)))
        }),
{
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    let t = Storage::F32;
    lemma_f32_overflow_margin();
    drift::flush_error(a);
    let fl = flushed(a);
    lemma_point(1real);
    lemma_hw_bounds(arch);
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(fl);
    unit_interval(fl);
    lemma_ex2_bin(arch, a, alpha);
    lemma_binary_value(t, a);
    lemma_binary_value(t, alpha);
    let p_hw = spec_hw_profile(arch);
    let y_rat = binary_value(t, alpha);
    if fl.num % (fl.den as int) == 0 {
        crate::model_proofs::hardware_envelope::bin::integral(fl);
        crate::model_proofs::hardware_ex2::ex2::lemma_enclosure_point(
            p_hw,
            fl,
            dy_int_to_rat(1, fl.num / (fl.den as int)),
            y_rat,
        );
    }
    assert(ex2::enclosure(p_hw, fl, ex2::ideal(fl), y_rat));
    lemma_rat_compare(rat_zero(), y_rat);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    let av = t.decode(alpha);
    let r_hw = real_dy(p_hw.ex2_approx_rel);
    let a_hw = real_dy(p_hw.ex2_approx_abs);
    let ze = z.exp();
    assert(ze == ex2::ideal(fl));
    let dh = av / 1048576real + 2real * two(-125);
    assert(av <= 1real + 1real / 1048576real) by {
        let p1 = 1real + r_hw;
        lemma_point(p1);
        limits::lemma_point_order(0real, p1);
        ring::lemma_mul_order(ze, Cut::point(1real), Cut::point(p1));
        ring::lemma_mul_points(1real, p1);
        limits::lemma_point_order(av - a_hw, p1);
    }
    assert(ze.sub(Cut::point(av)).abs().le(Cut::point(dh))) by {
        let lo = av - dh;
        let hi = av + dh;
        let m1 = 1real - r_hw;
        let p1 = 1real + r_hw;
        assert(av + a_hw <= hi * m1 && lo * p1 <= av - a_hw) by (nonlinear_arith)
            requires
                av >= 0real,
                0real <= r_hw <= 1real / 2097152real,
                0real <= a_hw <= two(-125),
                two(-125) > 0real,
                dh == av / 1048576real + 2real * two(-125),
                lo == av - dh,
                hi == av + dh,
                m1 == 1real - r_hw,
                p1 == 1real + r_hw,
        ;
        lemma_point(m1);
        lemma_point(p1);
        lemma_point(lo);
        lemma_point(hi);
        limits::lemma_point_order(0real, m1);
        limits::lemma_point_order(0real, p1);
        limits::lemma_point_order(lo * p1, av - a_hw);
        limits::lemma_point_order(av + a_hw, hi * m1);
        ring::lemma_mul_points(lo, p1);
        ring::lemma_mul_points(hi, m1);
        ring::lemma_mul_order(Cut::point(lo), ze, Cut::point(p1));
        ring::lemma_mul_order(ze, Cut::point(hi), Cut::point(m1));
        let err = ze.sub(Cut::point(av));
        lemma_point(av);
        lemma_point(dh);
        lemma_point(-dh);
        addition::lemma_sub(ze, Cut::point(av));
        addition::lemma_add_points(-dh, av);
        addition::lemma_add_points(dh, av);
        addition::lemma_add_order(Cut::point(-dh), err, Cut::point(av));
        addition::lemma_add_order(err, Cut::point(dh), Cut::point(av));
        addition::lemma_neg(err);
        addition::lemma_neg_order(err, dh);
        limits::lemma_endpoints(err, -dh);
        limits::lemma_endpoints(err.neg(), dh);
    }
    lemma_point(av);
    lemma_point(dh);
    lemma_point(av + dh);
    lemma_point(1real / 32768real);
    lemma_point((av + dh) / 32768real);
    addition::lemma_sub(ze, Cut::point(av));
    ring::quotient::lemma_abs(ze.sub(Cut::point(av)));
    lemma_point(0real);
    lemma_order(ze.sub(Cut::point(av)), Cut::point(0real));
    addition::lemma_add_order(ze.sub(Cut::point(av)), Cut::point(dh), Cut::point(av));
    addition::lemma_add_points(dh, av);
    limits::lemma_point_order(0real, 1real / 32768real);
    ring::lemma_mul_order(ze, Cut::point(av + dh), Cut::point(1real / 32768real));
    ring::lemma_mul_points(av + dh, 1real / 32768real);
    lemma_cut_abs_symmetric(ze, Cut::point(av));
    lemma_cut_triangle(
        Cut::point(av),
        ze,
        e_scale,
        Cut::point(dh),
        Cut::point((av + dh) / 32768real),
    );
    addition::lemma_add_points(dh, (av + dh) / 32768real);
    let tot = av / 16384real + two(-123);
    lemma_point(tot);
    limits::lemma_point_order(dh + (av + dh) / 32768real, tot);
}

/// Tight error bound on a single once-per-tile rescale factor
/// `alpha = ex2.approx.ftz(mul.rn(sub.rn(m_prev, m_new), log2_e))`
/// relative to exact `exp(m_prev - m_new)`.
pub proof fn lemma_rescale_factor_error(arch: TargetArch, m_prev: int, m_new: int) -> (out: (
    int,
    int,
))
    requires
        Storage::F32.finite(m_prev) && Storage::F32.finite(m_new),
        -16real <= Storage::F32.decode(m_prev) <= Storage::F32.decode(m_new) <= 16real,
    ensures
        ({
            let (d, a) = out;
            let t = Storage::F32;
            let exact = t.decode(m_prev) - t.decode(m_new);
            let e_scale = Cut::point(exact).exp();
            &&& t.finite(d) && t.finite(a)
            &&& sub_rn_f32(arch, m_prev, m_new) == ScalarResult::Finite(set![d])
            &&& mul_rn_f32(arch, d, shift_drift::log2_e_word()) == ScalarResult::Finite(set![a])
            &&& exists|alpha: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(alpha)
            &&& e_scale.wf() && e_scale.above(0real) && e_scale.le(Cut::point(1real))
            &&& forall|alpha: int| #[trigger]
                ex2_approx_ftz_f32(arch, a).allows(alpha) ==> {
                    let av = t.decode(alpha);
                    &&& t.finite(alpha)
                    &&& 0real <= av <= 1real + 1real / 1048576real
                    &&& (t.decode(m_prev) == t.decode(m_new) ==> alpha == 0x3f80_0000 && av
                        == 1real)
                    &&& Cut::point(av).sub(e_scale).abs().le(Cut::point(av / 16384real + two(-123)))
                }
        }),
{
    let t = Storage::F32;
    let sc = shift_drift::log2_e_word();
    lemma_f32_overflow_margin();
    lemma_hw_bounds(arch);
    let exact = t.decode(m_prev) - t.decode(m_new);
    assert(-32real <= exact <= 0real);
    let d = crate::model_proofs::hardware_rounding::binary::lemma_sub_singleton(
        arch,
        m_prev,
        m_new,
    );
    lemma_zero(false);
    lemma_layout(d);
    assert(abs(t.decode(d) - exact) <= abs(t.decode(0) - exact));
    drift::rounded(
        d,
        rat_sub(binary_value(t, m_prev), binary_value(t, m_new)),
        m_prev >= t.sign_bit() && m_new < t.sign_bit(),
    );
    assert(-33real <= t.decode(d) <= 0real);
    let a = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(arch, d, sc);
    lemma_layout(a);
    let prod = t.decode(d) * t.decode(sc);
    assert(abs(t.decode(a) - prod) <= abs(t.decode(0) - prod));
    assert(-64real <= prod <= 0real) by (nonlinear_arith)
        requires
            prod == t.decode(d) * t.decode(sc),
            -33real <= t.decode(d) <= 0real,
            t.decode(sc) == 12102203real / 8388608real,
    ;
    drift::rounded(
        a,
        rat_mul(binary_value(t, d), binary_value(t, sc)),
        (d >= t.sign_bit()) != (sc >= t.sign_bit()),
    );
    drift::flush_error(a);
    let fl = flushed(a);
    let f = rat_real(fl);
    assert(fl.num <= 0) by {
        lemma_layout(a);
        if a % t.sign_bit() >= 0x0080_0000 {
            lemma_binary_value(t, a);
            assert(fl.num <= 0) by (nonlinear_arith)
                requires
                    (fl.num as real) / (fl.den as real) <= 0real,
                    fl.den > 0,
            ;
        }
    }
    if exact == 0real {
        lemma_significand(sc);
        assert(prod == 0real && (a == 0 || a == t.sign_bit()) && fl == rat_zero());
    }
    crate::model_proofs::hardware_ex2::existence::lemma_nonpositive(arch, a);
    drift::composed_error(exact, t.decode(d), t.decode(a), f);

    let l = Cut::point(2real).log();
    let z = Cut::point(f).mul(l);
    let e_scale = Cut::point(exact).exp();
    drift::log_bounds();
    lemma_point(exact);
    lemma_point(0real);
    lemma_point(1real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp(Cut::point(exact));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    limits::lemma_point_order(exact, 0real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(
        Cut::point(exact),
        Cut::point(0real),
    );
    assert(z.wf() && z.sub(Cut::point(exact)).abs().le(Cut::point(1real / 65536real))) by {
        let mf = Cut::point(-f);
        let p = mf.mul(l);
        lemma_point(-f);
        lemma_point(drift::lo());
        lemma_point(drift::hi());
        limits::lemma_point_order(0real, -f);
        ring::lemma_mul_order(Cut::point(drift::lo()), l, mf);
        ring::lemma_mul_order(l, Cut::point(drift::hi()), mf);
        ring::lemma_mul_points(drift::lo(), -f);
        ring::lemma_mul_points(drift::hi(), -f);
        ring::lemma_mul(mf, l);
        assert(-exact - 1real / 65536real < (16777216real / 24204407real) * (-f));
        assert((16777216real / 24204405real) * (-f) < -exact + 1real / 65536real);
        lemma_point(drift::lo() * (-f));
        lemma_point(drift::hi() * (-f));
        assert(p.above(-exact - 1real / 65536real));
        assert(!p.above(drift::hi() * (-f)));
        assert(p.below(-exact + 1real / 65536real));
        addition::lemma_neg_order(p, exact - 1real / 65536real);
        addition::lemma_neg_order(p, exact + 1real / 65536real);
        addition::lemma_neg(p);
        addition::lemma_add_points(-f, 0real);
        ring::lemma_mul_neg(mf, l);
        let gap = 1real / 65536real;
        lemma_point(exact - gap);
        lemma_point(exact + gap);
        lemma_point(gap);
        lemma_point(-gap);
        limits::lemma_endpoints(z, exact - gap);
        limits::lemma_endpoints(z, exact + gap);
        addition::lemma_sub(z, Cut::point(exact));
        addition::lemma_add_points(-gap, exact);
        addition::lemma_add_points(gap, exact);
        addition::lemma_add_order(Cut::point(-gap), z.sub(Cut::point(exact)), Cut::point(exact));
        addition::lemma_add_order(z.sub(Cut::point(exact)), Cut::point(gap), Cut::point(exact));
        addition::lemma_neg(z.sub(Cut::point(exact)));
        addition::lemma_neg_order(z.sub(Cut::point(exact)), gap);
        limits::lemma_endpoints(z.sub(Cut::point(exact)), -gap);
        limits::lemma_endpoints(z.sub(Cut::point(exact)).neg(), gap);
    }
    lemma_exp_variation_tight(z, Cut::point(exact));
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(fl);
    unit_interval(fl);

    assert forall|alpha: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(alpha) implies {
        let av = t.decode(alpha);
        &&& t.finite(alpha)
        &&& 0real <= av <= 1real + 1real / 1048576real
        &&& (t.decode(m_prev) == t.decode(m_new) ==> alpha == 0x3f80_0000 && av == 1real)
        &&& Cut::point(av).sub(e_scale).abs().le(Cut::point(av / 16384real + two(-123)))
    } by {
        lemma_rescale_factor_one_alpha(arch, m_prev, m_new, a, alpha, z, e_scale);
    }
    (d, a)
}

/// Bound the distance between an issued active weight `w = ex2((score - m) * log2_e)`
/// and exact `exp(ideal(dot) - m)` for ANY running/global finite F32 maximum `m`.
pub proof fn lemma_weight_error_at_max(
    arch: TargetArch,
    m_word: int,
    dot: real,
    score_word: int,
) -> (out: (int, int))
    requires
        Storage::F32.finite(m_word),
        -16real <= Storage::F32.decode(m_word) <= 16real,
        scale::scaled(dot, score_word),
        Storage::F32.decode(score_word) <= Storage::F32.decode(m_word),
    ensures
        ({
            let (d, a) = out;
            let t = Storage::F32;
            let e = scale::ideal(dot).sub(Cut::point(t.decode(m_word))).exp();
            &&& t.finite(d) && t.finite(a)
            &&& sub_rn_f32(arch, score_word, m_word) == ScalarResult::Finite(set![d])
            &&& mul_rn_f32(arch, d, shift_drift::log2_e_word()) == ScalarResult::Finite(set![a])
            &&& exists|w: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(w)
            &&& e.wf() && e.above(0real)
            &&& forall|w: int| #[trigger]
                ex2_approx_ftz_f32(arch, a).allows(w) ==> {
                    let wv = t.decode(w);
                    &&& t.finite(w)
                    &&& 0real <= wv <= 129real / 128real
                    &&& (t.decode(score_word) == t.decode(m_word) ==> w == 0x3f80_0000 && wv
                        == 1real)
                    &&& Cut::point(wv).sub(e).abs().le(
                        Cut::point((3real / 1024real) * wv + 1real / 4194304real),
                    )
                }
        }),
{
    let t = Storage::F32;
    let sc = shift_drift::log2_e_word();
    lemma_f32_overflow_margin();
    let mv = t.decode(m_word);
    let sv = t.decode(score_word);
    let exact = sv - mv;
    assert(-32real <= exact <= 0real);
    let d = crate::model_proofs::hardware_rounding::binary::lemma_sub_singleton(
        arch,
        score_word,
        m_word,
    );
    lemma_zero(false);
    lemma_layout(d);
    assert(abs(t.decode(d) - exact) <= abs(t.decode(0) - exact));
    drift::rounded(
        d,
        rat_sub(binary_value(t, score_word), binary_value(t, m_word)),
        score_word >= t.sign_bit() && m_word < t.sign_bit(),
    );
    assert(-33real <= t.decode(d) <= 0real);
    let a = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(arch, d, sc);
    lemma_layout(a);
    let prod = t.decode(d) * t.decode(sc);
    assert(abs(t.decode(a) - prod) <= abs(t.decode(0) - prod));
    assert(-64real <= prod <= 0real) by (nonlinear_arith)
        requires
            prod == t.decode(d) * t.decode(sc),
            -33real <= t.decode(d) <= 0real,
            t.decode(sc) == 12102203real / 8388608real,
    ;
    drift::rounded(
        a,
        rat_mul(binary_value(t, d), binary_value(t, sc)),
        (d >= t.sign_bit()) != (sc >= t.sign_bit()),
    );
    drift::flush_error(a);
    let fl = flushed(a);
    let f = rat_real(fl);
    assert(fl.num <= 0) by {
        lemma_layout(a);
        if a % t.sign_bit() >= 0x0080_0000 {
            lemma_binary_value(t, a);
            assert(fl.num <= 0) by (nonlinear_arith)
                requires
                    (fl.num as real) / (fl.den as real) <= 0real,
                    fl.den > 0,
            ;
        }
    }
    if exact == 0real {
        lemma_significand(sc);
        assert(prod == 0real && (a == 0 || a == t.sign_bit()) && fl == rat_zero());
    }
    crate::model_proofs::hardware_ex2::existence::lemma_nonpositive(arch, a);
    drift::composed_error(exact, t.decode(d), t.decode(a), f);
    drift::change_base(f, exact);
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(fl);

    let m_cut = Cut::point(mv);
    let s_ideal = scale::ideal(dot);
    let x_exact = s_ideal.sub(m_cut);
    let z = Cut::point(f).mul(Cut::point(2real).log());

    lemma_point(mv);
    lemma_point(sv);
    lemma_point(exact);
    lemma_point(-exact);
    lemma_point(1real / 4096real);
    lemma_point(1real / 2048real);
    addition::lemma_sub(s_ideal, m_cut);
    addition::lemma_sub(s_ideal, Cut::point(sv));
    addition::lemma_sub(x_exact, Cut::point(exact));
    addition::lemma_add_points(mv, 0real);
    addition::lemma_add_points(sv, 0real);
    addition::lemma_add_points(exact, 0real);
    addition::lemma_neg(Cut::point(sv));
    addition::lemma_neg(m_cut);
    addition::lemma_neg(Cut::point(exact));
    addition::lemma_add_assoc(s_ideal, m_cut.neg(), Cut::point(exact).neg());
    addition::lemma_add_points(-mv, -exact);
    assert(x_exact.sub(Cut::point(exact)) == s_ideal.sub(Cut::point(sv)));

    limits::lemma_endpoints(s_ideal, sv - 1real / 4096real);
    limits::lemma_endpoints(s_ideal, sv + 1real / 4096real);
    lemma_point(sv - 1real / 4096real);
    lemma_point(sv + 1real / 4096real);
    lemma_point(-1real / 4096real);
    addition::lemma_add_points(-1real / 4096real, sv);
    addition::lemma_add_points(1real / 4096real, sv);
    addition::lemma_add_order(
        Cut::point(-1real / 4096real),
        s_ideal.sub(Cut::point(sv)),
        Cut::point(sv),
    );
    addition::lemma_add_order(
        s_ideal.sub(Cut::point(sv)),
        Cut::point(1real / 4096real),
        Cut::point(sv),
    );
    addition::lemma_neg(s_ideal.sub(Cut::point(sv)));
    addition::lemma_neg_order(s_ideal.sub(Cut::point(sv)), 1real / 4096real);
    limits::lemma_endpoints(s_ideal.sub(Cut::point(sv)), -1real / 4096real);
    limits::lemma_endpoints(s_ideal.sub(Cut::point(sv)).neg(), 1real / 4096real);

    limits::lemma_endpoints(z, exact - 1real / 4096real);
    limits::lemma_endpoints(z, exact + 1real / 4096real);
    lemma_point(exact - 1real / 4096real);
    lemma_point(exact + 1real / 4096real);
    addition::lemma_sub(z, Cut::point(exact));
    addition::lemma_add_points(-1real / 4096real, exact);
    addition::lemma_add_points(1real / 4096real, exact);
    addition::lemma_add_order(
        Cut::point(-1real / 4096real),
        z.sub(Cut::point(exact)),
        Cut::point(exact),
    );
    addition::lemma_add_order(
        z.sub(Cut::point(exact)),
        Cut::point(1real / 4096real),
        Cut::point(exact),
    );
    addition::lemma_neg(z.sub(Cut::point(exact)));
    addition::lemma_neg_order(z.sub(Cut::point(exact)), 1real / 4096real);
    limits::lemma_endpoints(z.sub(Cut::point(exact)), -1real / 4096real);
    limits::lemma_endpoints(z.sub(Cut::point(exact)).neg(), 1real / 4096real);

    lemma_cut_abs_symmetric(x_exact, Cut::point(exact));
    lemma_cut_triangle(
        z,
        Cut::point(exact),
        x_exact,
        Cut::point(1real / 4096real),
        Cut::point(1real / 4096real),
    );
    addition::lemma_add_points(1real / 4096real, 1real / 4096real);
    lemma_exp_variation(z, x_exact);

    assert forall|w: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(w) implies {
        let wv = t.decode(w);
        &&& t.finite(w)
        &&& 0real <= wv <= 129real / 128real
        &&& (t.decode(score_word) == t.decode(m_word) ==> w == 0x3f80_0000 && wv == 1real)
        &&& Cut::point(wv).sub(x_exact.exp()).abs().le(
            Cut::point((3real / 1024real) * wv + 1real / 4194304real),
        )
    } by {
        lemma_precision(arch, a, w);
        let wv = t.decode(w);
        let p_err = wv / 1024real + 1real / 8388608real;
        let ze = z.exp();
        assert(ze == ex2::ideal(fl));
        lemma_point(0real);
        lemma_point(wv);
        lemma_point(p_err);
        lemma_point(wv + p_err);
        lemma_point(1real / 1024real);
        addition::lemma_sub(ze, Cut::point(wv));
        ring::quotient::lemma_abs(ze.sub(Cut::point(wv)));
        lemma_order(ze.sub(Cut::point(wv)), Cut::point(0real));
        addition::lemma_add_order(ze.sub(Cut::point(wv)), Cut::point(p_err), Cut::point(wv));
        addition::lemma_add_points(p_err, wv);
        limits::lemma_point_order(0real, 1real / 1024real);
        ring::lemma_mul_order(ze, Cut::point(wv + p_err), Cut::point(1real / 1024real));
        ring::lemma_mul_points(wv + p_err, 1real / 1024real);
        lemma_cut_abs_symmetric(ze, Cut::point(wv));
        lemma_point((wv + p_err) * (1real / 1024real));
        lemma_cut_triangle(
            Cut::point(wv),
            ze,
            x_exact.exp(),
            Cut::point(p_err),
            Cut::point((wv + p_err) * (1real / 1024real)),
        );
        addition::lemma_add_points(p_err, (wv + p_err) * (1real / 1024real));
        let total = (3real / 1024real) * wv + 1real / 4194304real;
        lemma_point(total);
        limits::lemma_point_order(p_err + (wv + p_err) * (1real / 1024real), total);
    }
    (d, a)
}

pub(super) proof fn lemma_epilogue_bf16_step(
    arch: TargetArch,
    s_max: u32,
    t_max: u32,
    y: Cut,
    q: int,
    abs_tol: CoreDy,
)
    requires
        0 < s_max <= 65536,
        t_max <= 64,
        real_dy(online_budget_dy(s_max, t_max, Storage::Bf16)) <= real_dy(abs_tol),
        y.wf() && y.abs().le(Cut::point(1real)),
        Storage::F32.finite(q),
        Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
            Cut::point(f32_budget_real(s_max, t_max)),
        ),
    ensures
        hw_packed::castable(q),
        exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b),
        forall|b: int| #[trigger]
            cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                &&& Storage::Bf16.finite(b)
                &&& 0 <= b < 65536
                &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                    Cut::point(real_dy(abs_tol)),
                )
            },
{
    let t = Storage::F32;
    let qv = t.decode(q);
    let f32_tol = f32_budget_real(s_max, t_max);
    lemma_hw_bounds(arch);
    lemma_budget_decompose(s_max, t_max, Storage::Bf16);
    lemma_point(qv);
    lemma_point(f32_tol);
    lemma_point(1real);
    lemma_point(0real);
    addition::lemma_add_points(0real, 0real);
    addition::lemma_neg(Cut::point(0real));
    addition::lemma_add_zero(y);
    addition::lemma_sub(y, Cut::point(0real));
    lemma_cut_triangle(
        Cut::point(qv),
        y,
        Cut::point(0real),
        Cut::point(f32_tol),
        Cut::point(1real),
    );
    addition::lemma_add_points(f32_tol, 1real);
    ring::quotient::lemma_abs_point(qv);
    addition::lemma_add_points(qv, -0real);
    limits::lemma_point_order(abs(qv), f32_tol + 1real);
    assert(abs(qv) <= 2real);
    assert(Storage::Bf16.castable(qv)) by {
        lemma2_to64();
        lemma_scale(119);
        lemma_scale(128);
        lemma_pow2_adds(9, 119);
        lemma_pow2_unfold(9);
        lemma_pow2_strictly_increases(10, 119);
        assert(pow2(9) == 512 && pow2(10) == 1024);
        assert(two(128) == (pow2(9) as real) * (pow2(119) as real)) by (nonlinear_arith)
            requires
                two(128) == pow2(128) as real,
                pow2(128) == pow2(9) * pow2(119),
        ;
        assert(two(128) - two(119) == 511real * (pow2(119) as real)) by (nonlinear_arith)
            requires
                two(128) == (pow2(9) as real) * (pow2(119) as real),
                two(119) == pow2(119) as real,
                pow2(9) == 512,
        ;
    }
    let pair = crate::model_proofs::hardware_packed::lemma_packed_exists(arch, q, q);
    assert(cvt_rn_bf16_f32(arch, q).allows(pair % 65536));
    vstd::set_lib::lemma_int_range(0, 65536);
    assert forall|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b) implies {
        &&& Storage::Bf16.finite(b)
        &&& 0 <= b < 65536
        &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(Cut::point(real_dy(abs_tol)))
    } by {
        assert(hw_packed::rounded(arch, q, b));
        let bv = Storage::Bf16.decode(b);
        let h = spec_hw_profile(arch);
        let x_rat = binary_value(t, q);
        let y_rat = binary_value(Storage::Bf16, b);
        lemma_binary_value(t, q);
        lemma_binary_value(Storage::Bf16, b);
        lemma_dy_to_rat_wf(h.bf16_cast_rel);
        lemma_dy_to_rat_wf(h.bf16_cast_abs);
        lemma_dy_to_rat_def(h.bf16_cast_rel);
        lemma_dy_to_rat_def(h.bf16_cast_abs);
        lemma_rat_sub(y_rat, x_rat);
        lemma_rat_abs(rat_sub(y_rat, x_rat));
        lemma_rat_abs(x_rat);
        lemma_rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat));
        lemma_rat_add(
            rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat)),
            dy_to_rat(h.bf16_cast_abs),
        );
        lemma_rat_compare(
            rat_abs(rat_sub(y_rat, x_rat)),
            rat_add(
                rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat)),
                dy_to_rat(h.bf16_cast_abs),
            ),
        );
        assert(abs(bv - qv) <= 1real / 128real + 1real / 1048576real) by (nonlinear_arith)
            requires
                abs(bv - qv) <= real_dy(h.bf16_cast_rel) * abs(qv) + real_dy(h.bf16_cast_abs),
                real_dy(h.bf16_cast_rel) == 1real / 256real,
                real_dy(h.bf16_cast_abs) == two(-134),
                two(-134) < 1real / 1048576real,
                abs(qv) <= 2real,
        ;
        lemma_point(bv);
        lemma_point(1real / 128real + 1real / 1048576real);
        lemma_point(real_dy(online_budget_dy(s_max, t_max, Storage::Bf16)));
        lemma_point(real_dy(abs_tol));
        addition::lemma_add_points(bv, -qv);
        ring::quotient::lemma_abs_point(bv - qv);
        limits::lemma_point_order(abs(bv - qv), 1real / 128real + 1real / 1048576real);
        lemma_cut_triangle(
            Cut::point(bv),
            Cut::point(qv),
            y,
            Cut::point(1real / 128real + 1real / 1048576real),
            Cut::point(f32_tol),
        );
        addition::lemma_add_points(1real / 128real + 1real / 1048576real, f32_tol);
        limits::lemma_point_order(
            real_dy(online_budget_dy(s_max, t_max, Storage::Bf16)),
            real_dy(abs_tol),
        );
    }
}

} // verus!
