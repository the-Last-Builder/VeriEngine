//! Verified proof lemmas for `hardware::scalar::envelope::normalization`.
pub mod normalization {
    use crate::model_proofs::hardware_envelope::envelope::*;
    use verikernel_model::hardware::scalar::envelope::normalization::*;
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::ring;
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

// Use the same rational filter in both directions: unpack every permitted
// output, or show that a constructed reciprocal passes its numerical test.
pub(crate) proof fn distance_budget(
    word: int,
    exact: SpecRat,
    scale: SpecRat,
    rel: CoreDy,
    add: CoreDy,
)
    requires
        Storage::F32.finite(word),
        rat_wf(exact),
        rat_wf(scale),
    ensures
        rat_le(
            rat_abs(rat_sub(binary_value(Storage::F32, word), exact)),
            rat_add(rat_mul(dy_to_rat(rel), scale), dy_to_rat(add)),
        ) == (distance(word, exact) <= real_dy(rel) * rat_real(scale) + real_dy(add)),
{
    lemma_distance(word, exact);
    lemma_dy_to_rat_def(rel);
    lemma_dy_to_rat_def(add);
    let part = rat_mul(dy_to_rat(rel), scale);
    lemma_rat_mul(dy_to_rat(rel), scale);
    lemma_rat_add(part, dy_to_rat(add));
    lemma_rat_compare(
        rat_abs(rat_sub(binary_value(Storage::F32, word), exact)),
        rat_add(part, dy_to_rat(add)),
    );
}

pub(crate) proof fn product(arch: TargetArch, n: int, d: int, r: int)
    requires
        Storage::F32.finite(n),
        rcp_approx_ftz_f32(arch, d).allows(r),
    ensures
        Storage::F32.finite(d),
        Storage::F32.finite(r),
        ({
            let t = Storage::F32;
            let x = t.decode(n);
            let m = t.decode(d);
            let p = x * t.decode(r);
            let c = reciprocal_charge(arch, n, d);
            &&& m > 0real
            &&& abs(p * m - x) <= c
            &&& abs(p) * m <= abs(x) + c
        }),
{
    let t = Storage::F32;
    let h = spec_hw_profile(arch);
    let z = rat_div(rat_one(), binary_value(t, d));
    denominator(arch, d, r);
    reciprocal(binary_value(t, d));
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    lemma_layout(r);
    distance_budget(r, z, z, h.rcp_approx_rel, h.rcp_approx_abs);
    let x = t.decode(n);
    let m = t.decode(d);
    let y = t.decode(r);
    let rel = real_dy(h.rcp_approx_rel);
    let add = real_dy(h.rcp_approx_abs);
    let b = rel + m * add;
    assert(-b <= y * m - 1real <= b) by (nonlinear_arith)
        requires
            m > 0real,
            -(rel * (1real / m) + add) <= y - 1real / m <= rel * (1real / m) + add,
            b == rel + m * add,
    ;
    let p = x * y;
    let c = reciprocal_charge(arch, n, d);
    assert(-c <= p * m - x <= c) by (nonlinear_arith)
        requires
            -b <= y * m - 1real <= b,
            p == x * y,
            c == (if x < 0real {
                -x
            } else {
                x
            }) * b,
    ;
    assert(abs(p) * m == abs(p * m)) by (nonlinear_arith)
        requires
            m > 0real,
            abs(p) == if p < 0real {
                -p
            } else {
                p
            },
            abs(p * m) == if p * m < 0real {
                -(p * m)
            } else {
                p * m
            },
    ;
}

/// No extra range hypothesis: membership already excludes exceptional and
/// unsupported outcomes. This theorem alone does not establish existence.
pub proof fn lemma_radius(arch: TargetArch, n: int, d: int, r: int, q: int)
    requires
        rcp_approx_ftz_f32(arch, d).allows(r),
        mul_rn_f32(arch, n, r).allows(q),
    ensures
        ({
            let t = Storage::F32;
            &&& t.finite(n) && t.finite(d) && t.finite(r) && t.finite(q)
            &&& t.decode(d) > 0real
            &&& abs(t.decode(q) * t.decode(d) - t.decode(n)) <= radius(arch, n, d)
        }),
{
    let t = Storage::F32;
    let h = spec_hw_profile(arch);
    product(arch, n, d, r);
    lemma_binary_value(t, n);
    lemma_binary_value(t, r);
    lemma_rat_mul(binary_value(t, n), binary_value(t, r));
    let exact = rat_mul(binary_value(t, n), binary_value(t, r));
    lemma_rat_abs(exact);
    distance_budget(q, exact, rat_abs(exact), h.f32_mul_rel, h.f32_subnormal_abs);
    let u = real_dy(h.f32_mul_rel);
    let a = real_dy(h.f32_subnormal_abs);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(u >= 0real) by {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(real_dy(spec_hw_profile(TargetArch::Sm90).f32_mul_rel) >= 0real && real_dy(
            spec_hw_profile(TargetArch::Sm120).f32_mul_rel,
        ) >= 0real) by (compute);
    }
    let x = t.decode(n);
    let m = t.decode(d);
    let p = x * t.decode(r);
    let y = t.decode(q);
    let c = reciprocal_charge(arch, n, d);
    let b = radius(arch, n, d) - c;
    assert(-b <= y * m - p * m <= b) by (nonlinear_arith)
        requires
            m > 0real,
            u >= 0real,
            abs(p) * m <= abs(x) + c,
            -(u * abs(p) + a) <= y - p <= u * abs(p) + a,
            b == u * (abs(x) + c) + m * a,
    ;
}

// A nearest-even witness suffices above the normal threshold. Below it,
// use +0 and charge the absolute FTZ term. Neither choice narrows allows.
pub(crate) proof fn reciprocal_witness(arch: TargetArch, d: int) -> (r: int)
    requires
        0x00800000 <= d <= 0x7f7fffff,
    ensures
        rcp_approx_ftz_f32(arch, d).allows(r),
{
    let t = Storage::F32;
    let h = spec_hw_profile(arch);
    let low = 0x00800000int;
    let x = binary_value(t, d);
    let z = rat_div(rat_one(), x);
    let m = t.decode(d);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x00800000) && t.decode(0x00800000) == two(-126)
        &&& 0real < two(-149) < two(-126)
        &&& 1real / two(-126) < two(128) - two(103)
        &&& rat_real(rat_zero()) == 0real
    }) by (compute);
    lemma_layout(d);
    lemma_significand(d);
    if d > low {
        lemma_f32_magnitude_order(low, d);
    }
    lemma_binary_value(t, d);
    lemma_rat_compare(rat_zero(), x);
    reciprocal(x);
    assert(0real < 1real / m <= 1real / two(-126)) by (nonlinear_arith)
        requires
            0real < two(-126) <= m,
    ;
    let v = rat_real(z);
    let r = if v < two(-126) {
        lemma_zero(false);
        0int
    } else {
        let b = lemma_rn_cell_exists(z, false);
        lemma_rat_abs(z);
        lemma_layout(b);
        if b < low {
            lemma_f32_magnitude_order(b, low);
            lemma_rn_cell_nearest(b, low, z, false);
            assert(false);
        }
        lemma_cell_error(b, z, false);
        b
    };
    lemma_significand(r);
    lemma_binary_value(t, r);
    lemma_rat_compare(rat_zero(), binary_value(t, r));
    distance_budget(r, z, z, h.rcp_approx_rel, h.rcp_approx_abs);
    let rel = real_dy(h.rcp_approx_rel);
    let add = real_dy(h.rcp_approx_abs);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90);
        let q = spec_hw_profile(TargetArch::Sm120);
        &&& 1real / 16777216real <= real_dy(p.rcp_approx_rel)
        &&& 1real / 16777216real <= real_dy(q.rcp_approx_rel)
        &&& two(-126) <= real_dy(p.rcp_approx_abs)
        &&& two(-126) <= real_dy(q.rcp_approx_abs)
    }) by (compute);
    let err = distance(r, z);
    assert(err <= rel * v + add) by (nonlinear_arith)
        requires
            v > 0real,
            rel >= 1real / 16777216real,
            add > 0real,
            err <= add || 16777216real * err <= v,
    ;
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    r
}

/// Sufficient, choice-independent range check at the excluded F32 overflow
/// midpoint. Positive subnormal masses do not pass the normal-input guard.
pub proof fn lemma_nonempty(arch: TargetArch, n: int, d: int) -> (r: int)
    requires
        Storage::F32.finite(n),
        0x00800000 <= d <= 0x7f7fffff,
        abs(Storage::F32.decode(n)) + reciprocal_charge(arch, n, d) < Storage::F32.decode(d) * (two(
            128,
        ) - two(103)),
    ensures
        rcp_approx_ftz_f32(arch, d).allows(r),
        forall|s: int| #[trigger]
            rcp_approx_ftz_f32(arch, d).allows(s) ==> exists|q: int| #[trigger]
                mul_rn_f32(arch, n, s).allows(q),
{
    let t = Storage::F32;
    let r = reciprocal_witness(arch, d);
    assert forall|s: int| #[trigger] rcp_approx_ftz_f32(arch, d).allows(s) implies exists|q: int|
     #[trigger]
        mul_rn_f32(arch, n, s).allows(q) by {
        product(arch, n, d, s);
        let m = t.decode(d);
        let p = abs(t.decode(n) * t.decode(s));
        let limit = two(128) - two(103);
        assert(p < limit) by (nonlinear_arith)
            requires
                m > 0real,
                p * m < m * limit,
        ;
        crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(arch, n, s);
    }
    r
}

} // verus!
}

pub mod normalization_power {
    use crate::model_proofs::hardware_envelope::envelope::*;
    use crate::model_proofs::hardware_envelope::normalization::*;
    use verikernel_model::hardware::scalar::envelope::normalization::*;
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::ring;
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

pub(crate) proof fn normal_input(a: int, e: int)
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
    verimath_check::model_proofs::analysis::lemma_point(two(e));
    verimath_check::model_proofs::analysis::lemma_point(0real);
    assert(Cut::point(two(e)).above(0real));
    verimath_check::model_proofs::analysis::quotient::lemma_div_points(1real, two(e));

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
        broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

        vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
        lemma_layout(y);
        distance_budget(y, z, z, h.rcp_approx_rel, h.rcp_approx_abs);
    }
}

} // verus!
}
