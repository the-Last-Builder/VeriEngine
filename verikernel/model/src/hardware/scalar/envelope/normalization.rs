//! `rcp.approx.ftz.f32` of the rounded mass, then explicit `mul.rn.f32`.
//! The enclosure consumes both actual choices. `lemma_nonempty` separately
//! proves that the reciprocal and every following product have a choice.
use super::*;
use residual::accumulation;
use verimath_model::analysis::addition;

mod controls;
pub mod execution;
pub mod power;

verus! {

/// Bound on |(N R) D - N| before the multiply rounds, in numerator units.
pub open spec fn reciprocal_charge(arch: TargetArch, n: int, d: int) -> real {
    let h = spec_hw_profile(arch);
    let t = Storage::F32;
    abs(t.decode(n)) * (real_dy(h.rcp_approx_rel) + t.decode(d) * real_dy(h.rcp_approx_abs))
}

/// No division or result-dependent term. The relative multiply allowance
/// applies to the perturbed product, not the ideal quotient.
pub open spec fn radius(arch: TargetArch, n: int, d: int) -> real {
    let h = spec_hw_profile(arch);
    let t = Storage::F32;
    let c = reciprocal_charge(arch, n, d);
    c + real_dy(h.f32_mul_rel) * (abs(t.decode(n)) + c) + t.decode(d) * real_dy(h.f32_subnormal_abs)
}

// Use the same rational filter in both directions: unpack every permitted
// output, or show that a constructed reciprocal passes its numerical test.
proof fn distance_budget(word: int, exact: SpecRat, scale: SpecRat, rel: CoreDy, add: CoreDy)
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

proof fn product(arch: TargetArch, n: int, d: int, r: int)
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
    broadcast use ScalarResult::lemma_from_codes;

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
proof fn reciprocal_witness(arch: TargetArch, d: int) -> (r: int)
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
    broadcast use ScalarResult::lemma_from_codes;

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
        rounding::binary::lemma_mul_singleton(arch, n, s);
    }
    r
}

/// Spend the radius once, on the same rounded pair used by the signed
/// residual. A caller still owes its policy tolerance and prefix estimate.
pub proof fn lemma_within_budget(
    arch: TargetArch,
    steps: Seq<accumulation::Step>,
    end: int,
    y: Cut,
    r: int,
    q: int,
    tolerance: Cut,
)
    requires
        accumulation::admissible(arch, steps),
        0 <= end <= steps.len(),
        y.wf(),
        tolerance.wf(),
        ({
            let pair = accumulation::at(steps, end);
            let charge = radius(arch, pair.numerator, pair.mass);
            &&& rcp_approx_ftz_f32(arch, pair.mass).allows(r)
            &&& mul_rn_f32(arch, pair.numerator, r).allows(q)
            &&& accumulation::signed(steps, end, y).abs().add(Cut::point(charge)).le(
                tolerance.mul(Cut::point(Storage::F32.decode(pair.mass))),
            )
        }),
    ensures
        Storage::F32.finite(q),
        accumulation::has_positive(steps, end),
        accumulation::within_budget(steps, end, y, q, tolerance),
        Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance),
{
    let pair = accumulation::at(steps, end);
    lemma_radius(arch, pair.numerator, pair.mass, r, q);
    accumulation::lemma_prefix(arch, steps, end, y);
    let s = accumulation::signed(steps, end, y);
    let t = Storage::F32;
    let actual = abs(t.decode(q) * t.decode(pair.mass) - t.decode(pair.numerator));
    let charge = radius(arch, pair.numerator, pair.mass);
    ring::quotient::lemma_abs(s);
    analysis::lemma_point(actual);
    analysis::lemma_point(charge);
    limits::lemma_point_order(actual, charge);
    addition::lemma_add_order(Cut::point(actual), Cut::point(charge), s.abs());
    addition::lemma_add(s.abs(), Cut::point(actual));
    addition::lemma_add(s.abs(), Cut::point(charge));
    accumulation::lemma_bound(arch, steps, end, y, q, tolerance);
}

} // verus!
