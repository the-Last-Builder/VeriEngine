//! Completed interpretation of the target's ex2 error bound. Only the ideal
//! needs completion: the operand, output, floor and coefficients are rational.
use super::*;
use verimath_model::analysis::{self, addition, exponential, limits, positive, ring, root};

verus! {

pub open spec fn ideal(x: SpecRat) -> Cut {
    Cut::point(rat_real(x)).mul(Cut::point(2real).log()).exp()
}

pub proof fn lemma_ideal(x: SpecRat)
    requires
        rat_wf(x),
    ensures
        ideal(x).wf(),
        ideal(x).above(0real),
        ideal(x).nonnegative(),
{
    let a = Cut::point(rat_real(x));
    let b = Cut::point(2real);
    analysis::lemma_point(rat_real(x));
    analysis::lemma_point(2real);
    logarithm::lemma_exp_log(b);
    ring::lemma_mul(a, b.log());
    exponential::lemma_exp(a.mul(b.log()));
}

/// Split |y - z| <= rel*z + abs into two closed inequalities. The scale
/// remains z itself, not its magnitude, just as in the rational predicate.
pub open spec fn enclosure(p: HwNumericProfile, x: SpecRat, z: Cut, y: SpecRat) -> bool {
    let r = real_dy(p.ex2_approx_rel);
    let a = real_dy(p.ex2_approx_abs);
    &&& z.wf()
    &&& rat_wf(y)
    &&& rat_le(rat_zero(), y)
    &&& (rat_le(rat_zero(), x) ==> rat_le(
        rat_sub(rat_one(), rat_add(dy_to_rat(p.ex2_approx_rel), dy_to_rat(p.ex2_approx_abs))),
        y,
    ))
    &&& z.mul(Cut::point(1real - r)).le(Cut::point(rat_real(y) + a))
    &&& Cut::point(rat_real(y) - a).le(z.mul(Cut::point(1real + r)))
}

pub proof fn lemma_enclosure_point(p: HwNumericProfile, x: SpecRat, z: SpecRat, y: SpecRat)
    requires
        rat_wf(x),
        rat_wf(z),
        rat_wf(y),
    ensures
        enclosure(p, x, Cut::point(rat_real(z)), y) == spec_hw_ex2_ftz_axiom(p, x, z, y),
{
    let r = dy_to_rat(p.ex2_approx_rel);
    let a = dy_to_rat(p.ex2_approx_abs);
    lemma_dy_to_rat_def(p.ex2_approx_rel);
    lemma_dy_to_rat_def(p.ex2_approx_abs);
    lemma_rat_sub(y, z);
    lemma_rat_abs(rat_sub(y, z));
    lemma_rat_mul(r, z);
    lemma_rat_add(rat_mul(r, z), a);
    lemma_rat_compare(rat_abs(rat_sub(y, z)), rat_add(rat_mul(r, z), a));
    let v = rat_real(z);
    let w = rat_real(y);
    let c = rat_real(r);
    let d = rat_real(a);
    analysis::lemma_point(v);
    ring::lemma_mul_points(v, 1real - c);
    ring::lemma_mul_points(v, 1real + c);
    limits::lemma_point_order(v * (1real - c), w + d);
    limits::lemma_point_order(w - d, v * (1real + c));
    assert(v * (1real - c) == v - c * v && v * (1real + c) == v + c * v) by (nonlinear_arith);
}

// Squaring exp(log(2)/2) gives 2. Use the same bracket, inverted, for
// exp(-log(2)/2). Neither value is assumed to be a native field point.
proof fn halves_bracket(x: SpecRat, n: SpecRat)
    requires
        rat_wf(x),
        rat_wf(n),
        rat_real(x) == 1real / 2real,
        rat_real(n) == -1real / 2real,
    ensures
        ideal(x).above(14142135real / 10000000real),
        !ideal(x).above(14142136real / 10000000real),
        ideal(n).above(10000000real / 14142136real),
        !ideal(n).above(10000000real / 14142135real),
{
    let t = Cut::point(2real);
    let h = Cut::point(1real / 2real);
    let u = h.mul(t.log());
    analysis::lemma_point(2real);
    logarithm::lemma_exp_log(t);
    analysis::lemma_point(1real / 2real);
    addition::lemma_add_points(1real / 2real, 1real / 2real);
    ring::lemma_mul(h, t.log());
    ring::lemma_distributive(t.log(), h, h);
    ring::lemma_mul_one(t.log());
    assert(u.add(u) == t.log());
    exponential::lemma_exp_add(u, u);
    lemma_ideal(x);
    let s = ideal(x);
    assert(s.product(s) == t);
    let lo = 14142135real / 10000000real;
    let hi = 14142136real / 10000000real;
    root::lemma_square_order(s, lo);
    root::lemma_square_order(s, hi);
    root::lemma_square_order(s, 141421359real / 100000000real);
    assert(s.below(hi)) by {
        assert(!s.above(141421359real / 100000000real));
    }
    ring::lemma_mul_neg(h, t.log());
    exponential::lemma_exp_neg(u);
    positive::lemma_inverse_order(s, hi);
    positive::lemma_inverse_order(s, lo);
    assert(ideal(n) == s.reciprocal());
    lemma_ideal(n);
    limits::lemma_endpoints(ideal(n), 1real / lo);
}

proof fn scale_bracket(z: Cut, lo: real, hi: real, k: real, q: real)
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
    analysis::lemma_point(lo);
    analysis::lemma_point(hi);
    analysis::lemma_point(k);
    limits::lemma_point_order(0real, k);
    limits::lemma_endpoints(z, lo);
    limits::lemma_endpoints(z, hi);
    let c = Cut::point(k);
    ring::lemma_mul_order(Cut::point(lo), z, c);
    ring::lemma_mul_order(z, Cut::point(hi), c);
    ring::lemma_mul_points(lo, k);
    ring::lemma_mul_points(hi, k);
    limits::lemma_point_order(hi * k, q);
    limits::lemma_point_order(q, lo * k);
    limits::lemma_point_order(q, hi * k);
    limits::lemma_point_order(lo * k, q);
}

pub(super) proof fn lemma_halves()
    ensures
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x3f000000).allows(0x3fb504f3),
        !ex2_approx_ftz_f32(TargetArch::Sm120, 0x3f000000).allows(0x3f800000),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0xbf000000).allows(0x3f3504f3),
        !ex2_approx_ftz_f32(TargetArch::Sm120, 0xbf000000).allows(0x3f800000),
        !ex2_approx_ftz_f32(TargetArch::Sm120, 0xbf000000).allows(1),
{
    let t = Storage::F32;
    let p = spec_hw_profile(TargetArch::Sm120);
    let x = binary_value(t, 0x3f000000);
    let n = binary_value(t, 0xbf000000);
    let y = binary_value(t, 0x3fb504f3);
    let w = binary_value(t, 0x3f3504f3);
    let one = binary_value(t, 0x3f800000);
    let r = real_dy(p.ex2_approx_rel);
    let a = real_dy(p.ex2_approx_abs);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_le);
    assert({
        let t = Storage::F32;
        let p = spec_hw_profile(TargetArch::Sm120);
        let x = binary_value(t, 0x3f000000);
        let n = binary_value(t, 0xbf000000);
        let y = binary_value(t, 0x3fb504f3);
        let w = binary_value(t, 0x3f3504f3);
        let one = binary_value(t, 0x3f800000);
        let r = real_dy(p.ex2_approx_rel);
        let a = real_dy(p.ex2_approx_abs);
        let l = 14142135real / 10000000real;
        let h = 14142136real / 10000000real;
        &&& t.sign_bit() == 0x80000000 && t.finite(0x3f000000) && t.finite(0xbf000000)
        &&& rat_wf(x) && rat_wf(n) && rat_wf(y) && rat_wf(w)
        &&& x.num / (x.den as int) == 0 && x.num % (x.den as int) != 0
        &&& n.num / (n.den as int) == -1 && n.num % (n.den as int) != 0
        &&& rat_le(rat_zero(), y) && rat_le(rat_zero(), w) && !rat_le(rat_zero(), n)
        &&& rat_le(
            rat_sub(rat_one(), rat_add(dy_to_rat(p.ex2_approx_rel), dy_to_rat(p.ex2_approx_abs))),
            y,
        )
        &&& rat_real(x) == 1real / 2real && rat_real(n) == -1real / 2real
        &&& 0real < r < 1real
        &&& h * (1real - r) <= rat_real(y) + a
        &&& rat_real(y) - a <= l * (1real + r)
        &&& rat_real(one) + a < l * (1real - r)
        &&& (1real / l) * (1real - r) <= rat_real(w) + a
        &&& rat_real(w) - a <= (1real / h) * (1real + r)
        &&& (1real / l) * (1real + r) < rat_real(one) - a
    }) by (compute);
    halves_bracket(x, n);
    lemma_ideal(x);
    lemma_ideal(n);
    let l = 14142135real / 10000000real;
    let h = 14142136real / 10000000real;
    scale_bracket(ideal(x), l, h, 1real - r, rat_real(y) + a);
    scale_bracket(ideal(x), l, h, 1real + r, rat_real(y) - a);
    scale_bracket(ideal(x), l, h, 1real - r, rat_real(one) + a);
    scale_bracket(ideal(n), 1real / h, 1real / l, 1real - r, rat_real(w) + a);
    scale_bracket(ideal(n), 1real / h, 1real / l, 1real + r, rat_real(w) - a);
    scale_bracket(ideal(n), 1real / h, 1real / l, 1real + r, rat_real(one) - a);
    assert(enclosure(p, x, ideal(x), y));
    assert(enclosure(p, n, ideal(n), w));
    assert(!enclosure(p, x, ideal(x), one));
    assert(!enclosure(p, n, ideal(n), one));
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use ScalarResult::lemma_from_codes;

}

} // verus!
