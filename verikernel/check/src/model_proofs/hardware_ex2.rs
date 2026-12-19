//! Verified proof lemmas for `hardware_ex2` declarative specifications.
pub mod ex2 {
    use verikernel_model::hardware::scalar::ex2::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::positive;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::root;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_ideal(x: SpecRat)
    requires
        rat_wf(x),
    ensures
        ideal(x).wf(),
        ideal(x).above(0real),
        ideal(x).nonnegative(),
{
    verimath_check::model_proofs::analysis::lemma_point(rat_real(x));
    crate::model_proofs::hardware_ex2::base::lemma_exp2(Cut::point(rat_real(x)));
}

pub proof fn lemma_enclosure_point(p: HwNumericProfile, x: SpecRat, z: SpecRat, y: SpecRat)
    requires
        rat_wf(x),
        rat_wf(z),
        rat_wf(y),
    ensures
        enclosure(p, x, Cut::point(rat_real(z)), y) == spec_hw_ex2_ftz_axiom(p, x, z, y),
{
    crate::model_proofs::hardware_envelope::envelope::lemma_budget_point(
        z,
        y,
        p.ex2_approx_rel,
        p.ex2_approx_abs,
    );
}

pub(crate) proof fn scale_bracket(z: Cut, lo: real, hi: real, k: real, q: real)
    requires
        z.wf(),
        z.above(lo),
        !z.above(hi),
        k > 0real,
    ensures
        hi * k <= q ==> z.mul(Cut::point(k)).le(Cut::point(q)),
        q <= lo * k ==> Cut::point(q).le(z.mul(Cut::point(k))),
        hi * k < q ==> !Cut::point(q).le(z.mul(Cut::point(k))),
        q < lo * k ==> !z.mul(Cut::point(k)).le(Cut::point(q)),
{
    verimath_check::model_proofs::analysis::lemma_point(lo);
    verimath_check::model_proofs::analysis::lemma_point(hi);
    verimath_check::model_proofs::analysis::lemma_point(k);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, k);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(z, lo);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(z, hi);
    let c = Cut::point(k);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(Cut::point(lo), z, c);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(z, Cut::point(hi), c);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(lo, k);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(hi, k);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(hi * k, q);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(q, lo * k);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(q, hi * k);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(lo * k, q);
}

} // verus!
}

pub mod base {
    use verikernel_model::hardware::scalar::ex2::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::positive;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::root;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_exp2(x: Cut)
    requires
        x.wf(),
    ensures
        x.mul(Cut::point(2real).log()).wf(),
        exp2(x).wf(),
        exp2(x).above(0real),
        exp2(x).nonnegative(),
{
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::logarithm::lemma_log_wf(Cut::point(2real));
    verimath_check::model_proofs::analysis::ring::lemma_mul(x, Cut::point(2real).log());
    verimath_check::model_proofs::analysis::exponential::lemma_exp(x.mul(Cut::point(2real).log()));
}

pub proof fn lemma_change_base(x: Cut)
    requires
        x.wf(),
    ensures
        ({
            let l = Cut::point(2real).log();
            let argument = x.mul(l.reciprocal());
            &&& l.wf()
            &&& l.above(0real)
            &&& l.reciprocal().wf()
            &&& l.reciprocal().above(0real)
            &&& argument.wf()
            &&& argument.mul(l) == x
            &&& exp2(argument) == x.exp()
            &&& x.exp().wf()
            &&& x.exp().above(0real)
            &&& x.exp().nonnegative()
        }),
{
    let two = Cut::point(2real);
    let l = two.log();
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::logarithm::lemma_log_wf(two);
    verimath_check::model_proofs::analysis::logarithm::lemma_log_above(two, 0real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    verimath_check::model_proofs::analysis::limits::lemma_point_order(2real, 1real);
    verimath_check::model_proofs::analysis::positive::lemma_reciprocal(l);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(l, 0real);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(l.reciprocal(), 0real);
    verimath_check::model_proofs::analysis::ring::lemma_mul(l, l.reciprocal());
    verimath_check::model_proofs::analysis::ring::lemma_mul(x, l.reciprocal());
    verimath_check::model_proofs::analysis::ring::lemma_mul_assoc(x, l.reciprocal(), l);
    verimath_check::model_proofs::analysis::ring::lemma_mul_one(x);
    verimath_check::model_proofs::analysis::exponential::lemma_exp(x);
}

pub proof fn lemma_scaled_difference(score: Cut, shift: Cut)
    requires
        score.wf(),
        shift.wf(),
    ensures
        ({
            let d = score.sub(shift);
            let scale = Cut::point(2real).log().reciprocal();
            &&& d.wf()
            &&& scale.wf()
            &&& scale.above(0real)
            &&& d.mul(scale).wf()
            &&& exp2(d.mul(scale)) == d.exp()
            &&& d.exp().wf()
            &&& d.exp().above(0real)
            &&& d.exp().nonnegative()
        }),
{
    verimath_check::model_proofs::analysis::addition::lemma_sub(score, shift);
    lemma_change_base(score.sub(shift));
}

} // verus!
}

pub mod existence {
    use crate::model_proofs::hardware_ex2::ex2::*;
    use verikernel_model::hardware::scalar::envelope::bin;
    use verikernel_model::hardware::scalar::envelope::weight;
    use verikernel_model::hardware::scalar::envelope::RationalRange;
    use verikernel_model::hardware::scalar::ex2::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::FlatPtxLine;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::positive;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::root;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn budget(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& 1real / 4194304real <= real_dy(p.ex2_approx_rel) < 1real
            &&& two(-126) <= real_dy(p.ex2_approx_abs)
            &&& two(-126) > 0real
            &&& rat_real(rat_zero()) == 0real
            &&& rat_real(rat_one()) == 1real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90);
        &&& 1real / 4194304real <= real_dy(p.ex2_approx_rel) < 1real
        &&& two(-126) <= real_dy(p.ex2_approx_abs)
        &&& two(-126) > 0real
        &&& rat_real(rat_zero()) == 0real
        &&& rat_real(rat_one()) == 1real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

// A normal exponent and its integer significand determine an actual word.
pub(crate) proof fn encode(e: int, j: int) -> (word: int)
    requires
        -126 <= e <= 0,
        8388608 <= j < 16777216,
    ensures
        ftz_outputs().contains(word),
        Storage::F32.finite(word),
        Storage::F32.decode(word) == j as real * two(e - 23),
        e == 0 && j == 8388608 ==> word == 0x3f800000,
{
    let t = Storage::F32;
    let word = (e + 127) * 8388608 + j - 8388608;
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    lemma_layout(word);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(Storage::F32.fraction_bits()) == 8388608 && pow2(23) == 8388608) by (compute);
    assert(word / 8388608 == e + 127 && word % 8388608 == j - 8388608);
    assert(Storage::F32.sign_bit() / (2 * pow2(Storage::F32.fraction_bits()) as int) == 128)
        by (compute);
    let m = j as real;
    let b = two(e);
    let d = two(e - 23);
    lemma_two_shift(e - 23, 23);
    assert(t.decode(word) == (1real + (m - 8388608real) / 8388608real) * b);
    assert((1real + (m - 8388608real) / 8388608real) * b == m * d) by (nonlinear_arith)
        requires
            b == 8388608real * d,
    ;
    word
}

// The completed grid has cells (lo, lo + d]. At the exact left bin
// boundary the preceding grid point is outside this bin. Use the boundary
// itself then, including at the smallest normal and at exactly one.
pub(crate) proof fn normal(z: Cut, e: int) -> (word: int)
    requires
        z.wf(),
        -126 <= e <= 0,
        Cut::point(two(e)).le(z),
        z.le(Cut::point(two(e + 1))),
    ensures
        ftz_outputs().contains(word),
        Storage::F32.finite(word),
        e == 0 && z.le(Cut::point(two(e))) ==> word == 0x3f800000,
        ({
            let n = (23 - e) as nat;
            let lo = limits::approximation(z, n);
            let d = two(e - 23);
            &&& z.above(lo) && !z.above(lo + d)
            &&& 0real < d && 4194304real * d <= lo
            &&& lo <= Storage::F32.decode(word) <= lo + d
        }),
{
    let n = (23 - e) as nat;
    let d = two(e - 23);
    let k = limits::grid_index(z, n);
    let lo = limits::approximation(z, n);
    verimath_check::model_proofs::analysis::limits::lemma_approximation(z, n);
    lemma_two_shift(e - 23, 23);
    lemma_scale(e);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(23) == 8388608) by (compute);
    assert(two(e) == 8388608real * d && two(e + 1) == 16777216real * d);
    assert(lo == k as real * d);
    assert(two(e) <= lo + d && lo < two(e + 1));
    assert(8388607real <= (k as real) < 16777216real && 4194304real * d <= lo) by (nonlinear_arith)
        requires
            d > 0real,
            lo == k as real * d,
            8388608real * d <= lo + d,
            lo < 16777216real * d,
    ;
    let j = if k < 8388608 {
        8388608int
    } else {
        k
    };
    let word = encode(e, j);
    if k < 8388608 {
        assert(k == 8388607);
        assert(lo == 8388607real * d);
    } else {
        assert(lo >= 8388608real * d) by (nonlinear_arith)
            requires
                k >= 8388608,
                d > 0real,
                lo == k as real * d,
        ;
    }
    word
}

// The same two inequalities cover the whole tail and every normal grid
// cell. No lower bound on z is needed to absorb the tail in the absolute term.
pub(crate) proof fn enclose(arch: TargetArch, x: SpecRat, z: Cut, word: int, lo: real, hi: real)
    requires
        rat_wf(x),
        z.wf(),
        z.above(lo),
        !z.above(hi),
        Storage::F32.finite(word),
        0real <= lo <= Storage::F32.decode(word) <= hi,
        hi <= two(-126) || 4194304real * (hi - lo) <= lo,
        rat_real(x) >= 0real ==> word == 0x3f800000,
    ensures
        enclosure(spec_hw_profile(arch), x, z, binary_value(Storage::F32, word)),
{
    let p = spec_hw_profile(arch);
    let y = binary_value(Storage::F32, word);
    let v = rat_real(y);
    let r = real_dy(p.ex2_approx_rel);
    let a = real_dy(p.ex2_approx_abs);
    budget(arch);
    lemma_binary_value(Storage::F32, word);
    lemma_rat_compare(rat_zero(), y);
    lemma_rat_compare(rat_zero(), x);
    if rat_real(x) >= 0real {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0x3f800000) == 1real) by (compute);
        let rel = dy_to_rat(p.ex2_approx_rel);
        let add = dy_to_rat(p.ex2_approx_abs);
        lemma_dy_to_rat_def(p.ex2_approx_rel);
        lemma_dy_to_rat_def(p.ex2_approx_abs);
        lemma_rat_add(rel, add);
        lemma_rat_sub(rat_one(), rat_add(rel, add));
        lemma_rat_compare(rat_sub(rat_one(), rat_add(rel, add)), y);
    }
    assert(hi * (1real - r) <= v + a && v - a <= lo * (1real + r)) by (nonlinear_arith)
        requires
            0real <= lo <= v <= hi,
            hi <= a || 4194304real * (hi - lo) <= lo,
            1real / 4194304real <= r < 1real,
            a >= 0real,
    ;
    scale_bracket(z, lo, hi, 1real - r, v + a);
    scale_bracket(z, lo, hi, 1real + r, v - a);
}

// The integral filter uses a rational point, not a completed exponential.
// Relate that point directly to the same power-of-two bin, even when the
// input exponent is too negative to fit in the bounded CoreDy format.
pub proof fn integral(e: int)
    requires
        e <= 0,
    ensures
        rat_wf(dy_int_to_rat(1, e)),
        rat_real(dy_int_to_rat(1, e)) == two(e),
        0real < two(e) < two(e + 1),
        e < -126 ==> two(e) <= two(-126),
{
    lemma_dy_int_to_rat_def(1, e);
    lemma_scale(e);
    if e == 0 {
        reveal(vstd::arithmetic::power::pow);
        reveal(dy_int_to_rat);
        assert(rat_real(dy_int_to_rat(1, 0)) == two(0)) by (compute);
    } else {
        let z = dy_int_to_rat(1, e);
        let d = pow2((-e) as nat);
        assert(z.num as real / z.den as real == 1real / d as real) by (nonlinear_arith)
            requires
                z.num == 1,
                z.den == d,
                d > 0,
        ;
    }
    if e < -126 {
        let n = (-126 - e) as nat;
        lemma_two_shift(e, n);
        lemma_pow2_pos(n);
        let b = two(e);
        let k = pow2(n) as real;
        assert(b <= k * b) by (nonlinear_arith)
            requires
                b > 0real,
                k >= 1real,
        ;
    }
}

pub(crate) proof fn endpoint(d: CoreDy)
    requires
        d.m == 1,
    ensures
        real_dy(d) == two(d.e as int),
{
    lemma_dy_scale(d);
    let m = d.m as real;
    let b = two(d.e as int);
    assert(m * b == b) by (nonlinear_arith)
        requires
            m == 1real,
    ;
}

pub(crate) proof fn fractional(x: SpecRat)
    requires
        rat_wf(x),
        x.num % (x.den as int) != 0,
        x.num / (x.den as int) < 0,
    ensures
        ({
            let z = ideal(x);
            let e = x.num / (x.den as int);
            &&& z.wf() && z.above(0real)
            &&& e < -126 ==> z.le(Cut::point(two(-126)))
            &&& e >= -126 ==> Cut::point(two(e)).le(z) && z.le(Cut::point(two(e + 1)))
        }),
{
    lemma_ideal(x);
    crate::model_proofs::hardware_envelope::bin::lemma_ideal_bin(x);
    let b = bin::ideal_bin(x);
    endpoint(b.hi);
    if x.num / (x.den as int) >= -126 {
        endpoint(b.lo);
    }
}

/// Includes both zero signs and all flushed inputs. The existential is the
/// exact premise of `weight::lemma_execute` and `weight::lemma_bracket`.
pub proof fn lemma_nonpositive(arch: TargetArch, a: int) -> (word: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) <= 0real || a % Storage::F32.sign_bit() < 0x00800000,
    ensures
        ex2_approx_ftz_f32(arch, a).allows(word),
        exists|y: int| ex2_approx_ftz_f32(arch, a).allows(y),
        Storage::F32.finite(word),
        ftz_outputs().contains(word),
        envelope::flushed(a).num == 0 ==> word == 0x3f800000,
{
    let t = Storage::F32;
    let x = envelope::flushed(a);
    lemma_binary_value(t, a);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    lemma_rat_abs(x);
    assert(x.num <= 0);
    let e = x.num / (x.den as int);
    let rem = x.num % (x.den as int);
    if x.num == 0 {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, x.den as int, 0, 0);
    } else {
        let d = x.den as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x.num, d);
        vstd::arithmetic::div_mod::lemma_mod_bound(x.num, d);
        assert(e < 0) by (nonlinear_arith)
            requires
                x.num < 0,
                d > 0,
                rem >= 0,
                x.num == d * e + rem,
        ;
    }
    let point = dy_int_to_rat(1, e);
    let z = if rem == 0 {
        Cut::point(rat_real(point))
    } else {
        ideal(x)
    };
    if rem == 0 {
        integral(e);
        verimath_check::model_proofs::analysis::lemma_point(two(e));
        verimath_check::model_proofs::analysis::limits::lemma_point_order(two(e), two(e + 1));
        verimath_check::model_proofs::analysis::limits::lemma_point_order(two(e), two(-126));
    } else {
        fractional(x);
    }
    let word = if e < -126 {
        lemma_layout(0);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0) == 0real) by (compute);
        enclose(arch, x, z, 0, 0real, two(-126));
        0int
    } else {
        let w = normal(z, e);
        let lo = limits::approximation(z, (23 - e) as nat);
        enclose(arch, x, z, w, lo, lo + two(e - 23));
        w
    };
    if rem == 0 {
        lemma_binary_value(t, word);
        lemma_enclosure_point(spec_hw_profile(arch), x, point, binary_value(t, word));
    }
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    assert(ex2_approx_ftz_f32(arch, a).allows(word));
    word
}

} // verus!
}

pub mod integer {
    use verikernel_model::hardware::scalar::ex2::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::positive;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::root;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

// Move one step toward zero and cancel the positive factor exp(log(2)).
pub(crate) proof fn exact_power(e: int)
    requires
        e <= 0,
    ensures
        exp2(Cut::point(e as real)) == Cut::point(two(e)),
    decreases -e,
{
    let t = Cut::point(2real);
    let l = t.log();
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::logarithm::lemma_exp_log(t);
    if e == 0 {
        verimath_check::model_proofs::analysis::ring::lemma_mul_zero(l);
        verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
    } else {
        exact_power(e + 1);
        let x = Cut::point(e as real);
        let one = Cut::point(1real);
        verimath_check::model_proofs::analysis::lemma_point(e as real);
        verimath_check::model_proofs::analysis::lemma_point(1real);
        verimath_check::model_proofs::analysis::addition::lemma_add_points(e as real, 1real);
        verimath_check::model_proofs::analysis::lemma_point(e as real + 1real);
        verimath_check::model_proofs::analysis::ring::lemma_mul(x.add(one), l);
        verimath_check::model_proofs::analysis::ring::lemma_mul(x, l);
        verimath_check::model_proofs::analysis::ring::lemma_distributive(l, x, one);
        verimath_check::model_proofs::analysis::ring::lemma_mul_one(l);
        verimath_check::model_proofs::analysis::exponential::lemma_exp(x.mul(l));
        verimath_check::model_proofs::analysis::exponential::lemma_exp_add(x.mul(l), l);
        assert(exp2(x).product(t) == Cut::point(two(e + 1)));
        lemma_scale(e);
        verimath_check::model_proofs::analysis::lemma_point(two(e));
        verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, two(e));
        verimath_check::model_proofs::analysis::multiplication::lemma_product_points(two(e), 2real);
        verimath_check::model_proofs::analysis::multiplication::lemma_product_cancel(
            exp2(x),
            Cut::point(two(e)),
            t,
        );
    }
}

// No nonzero integer lies in the input flush region. The rational need
// not be reduced, so establish both the quotient and the remainder.
pub(crate) proof fn flushed_integer(a: int, e: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) == e as real,
    ensures
        ({
            let x = envelope::flushed(a);
            &&& rat_wf(x)
            &&& rat_real(x) == e as real
            &&& x.num / (x.den as int) == e
            &&& x.num % (x.den as int) == 0
        }),
{
    let t = Storage::F32;
    let x = envelope::flushed(a);
    lemma_layout(a);
    if a % t.sign_bit() < 0x00800000 {
        reveal(vstd::arithmetic::power::pow);
        assert({
            let t = Storage::F32;
            &&& rat_real(rat_zero()) == 0real
            &&& t.finite(0x3f800000) && t.finite(0xbf800000)
            &&& t.decode(0x3f800000) == 1real && t.decode(0xbf800000) == -1real
        }) by (compute);
        if a >= t.sign_bit() {
            lemma_f32_magnitude_order(a, 0xbf800000);
        } else {
            lemma_f32_magnitude_order(a, 0x3f800000);
        }
        assert(e == 0);
    } else {
        lemma_binary_value(t, a);
    }
    let d = x.den as int;
    assert(x.num == d * e) by (nonlinear_arith)
        requires
            d > 0,
            x.num as real / d as real == e as real,
    ;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(x.num, d, e, 0);
}

/// Every admissible result obeys the target budget relative to the exact
/// power. At either signed zero the filter requires exactly positive one.
pub proof fn lemma_integer(arch: TargetArch, a: int, e: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) == e as real,
        e <= 0,
    ensures
        exp2(Cut::point(e as real)) == Cut::point(two(e)),
        exists|y: int| ex2_approx_ftz_f32(arch, a).allows(y),
        forall|y: int| #[trigger]
            ex2_approx_ftz_f32(arch, a).allows(y) ==> {
                let p = spec_hw_profile(arch);
                &&& Storage::F32.finite(y)
                &&& abs(Storage::F32.decode(y) - two(e)) <= real_dy(p.ex2_approx_rel) * two(e)
                    + real_dy(p.ex2_approx_abs)
                &&& e == 0 ==> Storage::F32.decode(y) == 1real
            },
{
    exact_power(e);
    crate::model_proofs::hardware_ex2::existence::lemma_nonpositive(arch, a);
    flushed_integer(a, e);
    crate::model_proofs::hardware_ex2::existence::integral(e);
    let p = spec_hw_profile(arch);
    let z = dy_int_to_rat(1, e);
    let r = dy_to_rat(p.ex2_approx_rel);
    let s = dy_to_rat(p.ex2_approx_abs);
    lemma_dy_to_rat_def(p.ex2_approx_rel);
    lemma_dy_to_rat_def(p.ex2_approx_abs);
    lemma_rat_mul(r, z);
    lemma_rat_add(rat_mul(r, z), s);
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    assert forall|y: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(y) implies {
        &&& Storage::F32.finite(y)
        &&& abs(Storage::F32.decode(y) - two(e)) <= real_dy(p.ex2_approx_rel) * two(e) + real_dy(
            p.ex2_approx_abs,
        )
        &&& e == 0 ==> Storage::F32.decode(y) == 1real
    } by {
        broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

        let v = binary_value(Storage::F32, y);
        assert(ftz_outputs().contains(y));
        assert(spec_hw_ex2_ftz_axiom(p, envelope::flushed(a), z, v));
        lemma_layout(y);
        lemma_distance(y, z);
        lemma_rat_compare(rat_abs(rat_sub(v, z)), rat_add(rat_mul(r, z), s));
        if e == 0 {
            assert(y == 0x3f800000);
            reveal(vstd::arithmetic::power::pow);
            assert(Storage::F32.decode(0x3f800000) == 1real) by (compute);
        }
    }
}

} // verus!
}
