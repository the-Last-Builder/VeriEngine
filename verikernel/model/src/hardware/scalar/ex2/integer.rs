//! Relate the completed exponential to the integral FTZ filter, including
//! powers too small to represent as a normal F32 or a bounded dyadic.
use super::*;
use verimath_model::analysis::multiplication;

verus! {

// Move one step toward zero and cancel the positive factor exp(log(2)).
proof fn exact_power(e: int)
    requires
        e <= 0,
    ensures
        exp2(Cut::point(e as real)) == Cut::point(two(e)),
    decreases -e,
{
    let t = Cut::point(2real);
    let l = t.log();
    analysis::lemma_point(2real);
    logarithm::lemma_exp_log(t);
    if e == 0 {
        ring::lemma_mul_zero(l);
        exponential::lemma_exp_zero();
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
    } else {
        exact_power(e + 1);
        let x = Cut::point(e as real);
        let one = Cut::point(1real);
        analysis::lemma_point(e as real);
        analysis::lemma_point(1real);
        addition::lemma_add_points(e as real, 1real);
        analysis::lemma_point(e as real + 1real);
        ring::lemma_mul(x.add(one), l);
        ring::lemma_mul(x, l);
        ring::lemma_distributive(l, x, one);
        ring::lemma_mul_one(l);
        exponential::lemma_exp(x.mul(l));
        exponential::lemma_exp_add(x.mul(l), l);
        assert(exp2(x).product(t) == Cut::point(two(e + 1)));
        lemma_scale(e);
        analysis::lemma_point(two(e));
        limits::lemma_point_order(0real, two(e));
        multiplication::lemma_product_points(two(e), 2real);
        multiplication::lemma_product_cancel(exp2(x), Cut::point(two(e)), t);
    }
}

// No nonzero integer lies in the input flush region. The rational need
// not be reduced, so establish both the quotient and the remainder.
proof fn flushed_integer(a: int, e: int)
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
    existence::lemma_nonpositive(arch, a);
    flushed_integer(a, e);
    existence::integral(e);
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
        broadcast use ScalarResult::lemma_from_codes;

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
