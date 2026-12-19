//! Reciprocal of a decoded normal power of two. The inverse is an ideal
//! point even when it is subnormal and the hardware may flush it to zero.
use super::*;

verus! {

proof fn normal_input(a: int, e: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) == two(e),
        -126 <= e,
    ensures
        0real < two(e),
        0x00800000 <= a <= 0x7f7fffff,
{
    let n = (e + 126) as nat;
    lemma_two_shift(-126, n);
    lemma_pow2_pos(n);
    let k = pow2(n) as real;
    assert(two(-126) <= two(e)) by (nonlinear_arith)
        requires
            k >= 1real,
            two(-126) > 0real,
            two(e) == k * two(-126),
    ;
    lemma_layout(a);
    lemma_significand(a);
    if a < 0x00800000 {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x00800000) && Storage::F32.decode(0x00800000) == two(-126))
            by (compute);
        lemma_f32_magnitude_order(a, 0x00800000);
    }
}

pub proof fn lemma_power(arch: TargetArch, a: int, e: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) == two(e),
        -126 <= e <= 127,
    ensures
        Cut::point(two(e)).wf(),
        Cut::point(two(e)) != Cut::point(0real),
        Cut::point(1real).div(Cut::point(two(e))) == Cut::point(two(-e)),
        exists|y: int| #[trigger] rcp_approx_ftz_f32(arch, a).allows(y),
        forall|y: int| #[trigger]
            rcp_approx_ftz_f32(arch, a).allows(y) ==> Storage::F32.finite(y) && abs(
                Storage::F32.decode(y) - two(-e),
            ) <= real_dy(spec_hw_profile(arch).rcp_approx_rel) * two(-e) + real_dy(
                spec_hw_profile(arch).rcp_approx_abs,
            ),
{
    normal_input(a, e);
    assert(1real / two(e) == two(-e)) by {
        if e <= 0 {
            lemma_two_shift(e, (-e) as nat);
            reveal(vstd::arithmetic::power::pow);
            assert(two(0) == 1real) by (compute);
            assert(1real / two(e) == two(-e)) by (nonlinear_arith)
                requires
                    two(e) > 0real,
                    two(-e) * two(e) == 1real,
            ;
        }
    }
    analysis::lemma_point(two(e));
    analysis::lemma_point(0real);
    assert(Cut::point(two(e)).above(0real));
    ring::quotient::lemma_div_points(1real, two(e));

    let r = reciprocal_witness(arch, a);
    let t = Storage::F32;
    let h = spec_hw_profile(arch);
    let x = binary_value(t, a);
    lemma_binary_value(t, a);
    reciprocal(x);
    let z = rat_div(rat_one(), x);
    assert forall|y: int| #[trigger] rcp_approx_ftz_f32(arch, a).allows(y) implies t.finite(y)
        && abs(t.decode(y) - two(-e)) <= real_dy(h.rcp_approx_rel) * two(-e) + real_dy(
        h.rcp_approx_abs,
    ) by {
        broadcast use ScalarResult::lemma_from_codes;

        vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
        lemma_layout(y);
        distance_budget(y, z, z, h.rcp_approx_rel, h.rcp_approx_abs);
    }
}

} // verus!
