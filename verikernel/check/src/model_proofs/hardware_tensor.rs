//! Verified proof lemmas for `hardware_tensor` declarative specifications.
pub mod tensor {
    use verikernel_model::hardware::tensor::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_mma_decode(t: Storage, bits: int)
    requires
        t == Storage::Bf16 || t == Storage::F32,
        t.finite(bits),
    ensures
        real_dy(mma_dy(t, bits)) == t.decode(bits),
{
    reveal(vstd::arithmetic::power::pow);
    if t == Storage::Bf16 {
        assert(Storage::Bf16.sign_bit() == 32768 && pow2(7) == 128) by (compute_only);
    } else {
        assert(Storage::F32.sign_bit() == 2147483648 && pow2(23) == 8388608) by (compute_only);
    }
    let d = mma_dy(t, bits);
    lemma_dy_scale(d);
    assert(real_dy(d) == d.m as real * two(d.e as int));
    let f = t.fraction_bits();
    let unit = pow2(f) as int;
    let mag = bits % t.sign_bit();
    let exp = mag / unit;
    let e = (if exp == 0 {
        1int
    } else {
        exp
    }) - 127;
    lemma_two_shift(e - f, f);
    let fraction = mag % unit;
    // The eight exponent bits have field 255 reserved for nonfinite
    // values. Establish field bounds independently of real arithmetic.
    let sign = t.sign_bit();
    assert(0 < unit <= 8388608 && sign == 256 * unit && mag < 255 * unit);
    vstd::arithmetic::div_mod::lemma_mod_bound(bits, sign);
    vstd::arithmetic::div_mod::lemma_mod_bound(mag, unit);
    assert(0 <= exp <= 254) by (nonlinear_arith)
        requires
            exp == mag / unit,
            0 < unit,
            0 <= mag < 255 * unit,
    ;
    let m = fraction + if exp == 0 {
        0int
    } else {
        unit
    };
    // Check that the bounded fields retain the mathematical integers.
    // For these finite formats |m| < 2^24, and e before shifting ranges
    // from -126 to 127. Subtracting at most 23 fits easily in i64.
    assert(d.e == e - f && d.m == if bits >= t.sign_bit() {
        -m
    } else {
        m
    });
    assert(sign / (2 * unit) == 128) by (nonlinear_arith)
        requires
            unit > 0,
            sign == 256 * unit,
    ;
    let s = if exp == 0 {
        fraction as real / unit as real
    } else {
        1real + fraction as real / unit as real
    };
    let low = two(e - f);
    let high = two(e);
    assert(m as real * low == s * high) by (nonlinear_arith)
        requires
            unit > 0,
            high == unit as real * low,
            m == fraction + if exp == 0 {
                0int
            } else {
                unit
            },
            s == if exp == 0 {
                fraction as real / unit as real
            } else {
                1real + fraction as real / unit as real
            },
    ;
    if bits >= t.sign_bit() {
        assert(d.m as real * low == -(m as real * low)) by (nonlinear_arith)
            requires
                d.m == -m,
        ;
    }
    assert(t.decode(bits) == if bits >= t.sign_bit() {
        -(s * two(e))
    } else {
        s * two(e)
    });
}

#[verifier::nonlinear]
pub(crate) proof fn dy_order(a: CoreDy, b: CoreDy)
    ensures
        rat_lt(dy_to_rat(a), dy_to_rat(b)) == (real_dy(a) < real_dy(b)),
{
    reveal(rat_lt);
    verimath_check::model_proofs::number::lemma_dy_to_rat_def(a);
    verimath_check::model_proofs::number::lemma_dy_to_rat_def(b);
}

/// Every participating bit pattern is finite and lies in the interval used for alignment.
pub proof fn lemma_bf16_range(v: Seq<u16>, n: nat, i: int)
    requires
        0 <= i < n <= v.len(),
        bf16_range(v, n) is Some,
    ensures
        Storage::Bf16.finite(v[i] as int),
        ({
            let r = bf16_range(v, n)->Some_0;
            let x = Storage::Bf16.decode(v[i] as int);
            real_dy(r.lo) <= x <= real_dy(r.hi)
        }),
    decreases n,
{
    let d = mma_dy(Storage::Bf16, v[n - 1] as int);
    // Success for n > 1 requires success for the shorter prefix. Its bounds
    // only widen. Recurse for an old index; for the new last index, the two
    // endpoint comparisons already place d inside. dy_order translates those
    // rational comparisons to the real order used by the postcondition.
    if n > 1 {
        let r = bf16_range(v, (n - 1) as nat)->Some_0;
        dy_order(d, r.lo);
        dy_order(r.hi, d);
        if i < n - 1 {
            lemma_bf16_range(v, (n - 1) as nat, i);
        }
    }
    lemma_mma_decode(Storage::Bf16, v[i] as int);
}

} // verus!
}

pub mod feasibility {
    use crate::model_proofs::hardware_tensor::tensor::*;
    use verikernel_model::hardware::tensor::feasibility::*;
    use verikernel_model::hardware::tensor::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
    use verimath_check::model_proofs::opspec::value::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis::logarithm;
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

pub(crate) proof fn product_magnitude(a: real, b: real)
    ensures
        abs(a * b) == abs(a) * abs(b),
{
    assert(abs(a * b) == abs(a) * abs(b)) by (nonlinear_arith);
}

/// Relate both rational sums to the decoded reference on any prefix. Each
/// earlier magnitude is bounded by the later one, even when the sum shrinks.
pub proof fn lemma_dot_prefix(dot: Bf16Dot, n: nat)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        bf16_range(dot.a, 16) is Some,
        bf16_range(dot.b, 16) is Some,
        n <= 16,
    ensures
        ({
            let (x, m) = dot.sums(n);
            let r = dot.decoded(n);
            &&& rat_wf(x) && rat_wf(m)
            &&& r.valid && r.x == rat_real(x) && r.mag == rat_real(m)
            &&& abs(r.x) <= r.mag
            &&& abs(Storage::F32.decode(dot.c as int)) <= r.mag
            &&& forall|k: nat| k <= n ==> rat_real((#[trigger] dot.sums(k)).1) <= r.mag
        }),
    decreases n,
{
    if n == 0 {
        let c = mma_dy(Storage::F32, dot.c as int);
        lemma_mma_decode(Storage::F32, dot.c as int);
        lemma_dy_to_rat_def(c);
        lemma_rat_abs(dy_to_rat(c));
    } else {
        let k = (n - 1) as nat;
        lemma_dot_prefix(dot, k);
        lemma_bf16_range(dot.a, 16, k as int);
        lemma_bf16_range(dot.b, 16, k as int);
        let t = Storage::Bf16;
        let a = dot.a[k as int] as int;
        let b = dot.b[k as int] as int;
        lemma_mma_decode(t, a);
        lemma_mma_decode(t, b);
        lemma_dy_to_rat_def(mma_dy(t, a));
        lemma_dy_to_rat_def(mma_dy(t, b));
        let u = dy_to_rat(mma_dy(t, a));
        let v = dy_to_rat(mma_dy(t, b));
        lemma_rat_mul(u, v);
        let prod = rat_mul(u, v);
        lemma_rat_abs(prod);
        product_magnitude(t.decode(a), t.decode(b));
        let (x, m) = dot.sums(k);
        lemma_rat_add(x, prod);
        lemma_rat_add(m, rat_abs(prod));
    }
}

// The model needs only nonnegativity here. Keep the *actual* alignment
// allowance (including its conditional zero branch) in the final estimate.
pub(crate) proof fn anchor_nonnegative(p: HwNumericProfile, a: CoreValueRange, b: CoreValueRange)
    requires
        rat_wf(dy_to_rat(p.mma_bf16_step_rel)),
    ensures
        rat_wf(spec_bf16_subnormal_anchor_bound(p, a, b)),
        rat_real(spec_bf16_subnormal_anchor_bound(p, a, b)) >= 0real,
{
    let ma = spec_range_abs_max(a);
    let mb = spec_range_abs_max(b);
    if rat_lt(rat_zero(), ma) && rat_lt(rat_zero(), mb) && (spec_range_may_subnormal(p, a)
        || spec_range_may_subnormal(p, b)) {
        lemma_dy_to_rat_def(a.lo);
        lemma_dy_to_rat_def(a.hi);
        lemma_dy_to_rat_def(b.lo);
        lemma_dy_to_rat_def(b.hi);
        lemma_rat_abs(dy_to_rat(a.lo));
        lemma_rat_abs(dy_to_rat(a.hi));
        lemma_rat_abs(dy_to_rat(b.lo));
        lemma_rat_abs(dy_to_rat(b.hi));
        let norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
        let high = rat_max(rat_max(ma, mb), norm);
        let rel = dy_to_rat(p.mma_bf16_step_rel);
        let ulp = dy_int_to_rat(1, -24);
        lemma_dy_int_to_rat_def(1, p.bf16_subnormal_exp as int);
        lemma_dy_int_to_rat_def(1, -24);
        lemma_rat_abs(ulp);
        lemma_rat_mul(norm, high);
        lemma_rat_mul(rel, rat_mul(norm, high));
        lemma_rat_mul(ma, mb);
        lemma_rat_mul(ulp, rat_mul(ma, mb));
        let nominal = rat_mul(rel, rat_mul(norm, high));
        let product = rat_mul(ulp, rat_mul(ma, mb));
        lemma_rat_compare(nominal, product);
        assert(rat_real(product) >= 0real) by (nonlinear_arith)
            requires
                rat_real(product) == rat_real(ulp) * (rat_real(ma) * rat_real(mb)),
                rat_real(ma) >= 0real,
                rat_real(mb) >= 0real,
                rat_real(ulp) > 0real,
        ;
        assert(rat_real(rat_max(nominal, product)) >= rat_real(product));
    } else {
        assert(rat_real(rat_zero()) == 0real) by (compute);
    }
}

// Compare the selected profile directly with both alternatives in lemma_cell_error.
pub(crate) proof fn profile_bounds(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& rat_wf(dy_to_rat(p.mma_bf16_step_rel))
            &&& rat_wf(dy_to_rat(p.mma_bf16_step_abs))
            &&& rat_wf(dy_to_rat(p.f32_max_finite))
            &&& real_dy(p.mma_bf16_step_rel) >= 1real / 16777216real
            &&& real_dy(p.mma_bf16_step_abs) >= two(-149) > 0real
            &&& real_dy(p.f32_max_finite) == two(128) - two(104) < two(128) - two(103)
        }),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    assert(real_dy(hopper_sm90::HOPPER_MMA_BF16_STEP_REL) >= 1real / 16777216real && real_dy(
        hopper_sm90::HOPPER_MMA_BF16_STEP_ABS,
    ) >= two(-149) > 0real && real_dy(hopper_sm90::HOPPER_F32_MAX_FINITE) == two(128) - two(104)
        < two(128) - two(103)) by (compute);
    let p = spec_hw_profile(arch);
    lemma_dy_to_rat_def(p.mma_bf16_step_rel);
    lemma_dy_to_rat_def(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.f32_max_finite);
}

pub(crate) proof fn enclosure(dot: Bf16Dot, arch: TargetArch)
    requires
        dot.has_headroom(arch),
        rat_wf(dot.sums(16).0) && rat_wf(dot.sums(16).1),
        abs(rat_real(dot.sums(16).0)) <= rat_real(dot.sums(16).1),
    ensures
        ({
            let p = spec_hw_profile(arch);
            let a = bf16_range(dot.a, 16)->Some_0;
            let b = bf16_range(dot.b, 16)->Some_0;
            let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
            let (x, m) = dot.sums(16);
            let err = rat_real(dot.radius(arch));
            &&& rat_wf(dot.radius(arch)) && rat_wf(anchor) && rat_real(anchor) >= 0real
            &&& err == real_dy(p.mma_bf16_step_rel) * rat_real(m) + real_dy(p.mma_bf16_step_abs)
                + rat_real(anchor)
            &&& err >= two(-149) > 0real
            &&& 16777216real * err >= rat_real(m)
            &&& rat_real(m) + err <= real_dy(p.f32_max_finite)
            &&& Storage::F32.castable(rat_real(x))
        }),
{
    profile_bounds(arch);
    let p = spec_hw_profile(arch);
    let a = bf16_range(dot.a, 16)->Some_0;
    let b = bf16_range(dot.b, 16)->Some_0;
    let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
    anchor_nonnegative(p, a, b);
    let (x, m) = dot.sums(16);
    let rel = dy_to_rat(p.mma_bf16_step_rel);
    let base = dy_to_rat(p.mma_bf16_step_abs);
    lemma_rat_mul(rel, m);
    lemma_rat_add(base, anchor);
    lemma_rat_add(rat_mul(rel, m), rat_add(base, anchor));
    let r = dot.radius(arch);
    lemma_rat_add(m, r);
    lemma_rat_abs(rat_add(m, r));
    lemma_rat_compare(rat_abs(rat_add(m, r)), dy_to_rat(p.f32_max_finite));
    assert(16777216real * (rat_real(rel) * rat_real(m)) >= rat_real(m)) by (nonlinear_arith)
        requires
            rat_real(rel) >= 1real / 16777216real,
            rat_real(m) >= 0real,
    ;
}

pub(crate) proof fn cell_comparison(dot: Bf16Dot, arch: TargetArch, d: u32)
    requires
        dot.has_headroom(arch),
        Storage::F32.finite(d as int),
        rat_wf(dot.sums(16).0),
        rat_wf(dot.radius(arch)),
    ensures
        dot.permits(arch, d) == (distance(d as int, dot.sums(16).0) <= rat_real(dot.radius(arch))),
{
    let x = dot.sums(16).0;
    let word = mma_dy(Storage::F32, d as int);
    lemma_mma_decode(Storage::F32, d as int);
    lemma_dy_to_rat_def(word);
    lemma_rat_sub(dy_to_rat(word), x);
    let delta = rat_sub(dy_to_rat(word), x);
    lemma_rat_abs(delta);
    lemma_rat_compare(rat_abs(delta), dot.radius(arch));
}

/// Supply the per-cell witness required by `fragments::lemma_mma_cells_compose`.
pub proof fn lemma_dot_exists(dot: Bf16Dot, arch: TargetArch) -> (d: u32)
    requires
        dot.has_headroom(arch),
    ensures
        dot.permits(arch, d),
        Storage::F32.finite(d as int),
{
    lemma_dot_prefix(dot, 16);
    enclosure(dot, arch);
    let x = dot.sums(16).0;
    let word = lemma_rn_cell_exists(x, false);
    lemma_layout(word);
    lemma_cell_error(word, x, false);
    cell_comparison(dot, arch, word as u32);
    word as u32
}

/// Every permitted result, not just the existence witness. The old C contributes
/// to both decoded sums; the alignment allowance uses the same signed intervals
/// as `permits`. The headroom guard also excludes a maximal finite C by itself.
pub proof fn lemma_dot_error(dot: Bf16Dot, arch: TargetArch, d: u32)
    requires
        dot.permits(arch, d),
    ensures
        dot.has_headroom(arch),
        Storage::F32.finite(d as int),
        ({
            let p = spec_hw_profile(arch);
            let a = bf16_range(dot.a, 16)->Some_0;
            let b = bf16_range(dot.b, 16)->Some_0;
            let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
            let r = dot.decoded(16);
            let (x, m) = dot.sums(16);
            let err = rat_real(dot.radius(arch));
            &&& rat_wf(anchor) && rat_real(anchor) >= 0real
            &&& rat_wf(x) && rat_wf(m) && rat_wf(dot.radius(arch))
            &&& r.valid && r.x == rat_real(x) && r.mag == rat_real(m)
            &&& abs(r.x) <= r.mag < real_dy(p.f32_max_finite)
            &&& abs(Storage::F32.decode(dot.c as int)) <= r.mag
            &&& r.mag + err <= real_dy(p.f32_max_finite)
            &&& err == real_dy(p.mma_bf16_step_rel) * r.mag + real_dy(p.mma_bf16_step_abs)
                + rat_real(anchor)
            &&& abs(Storage::F32.decode(d as int) - r.x) <= err
        }),
{
    lemma_dot_prefix(dot, 16);
    enclosure(dot, arch);
    cell_comparison(dot, arch, d);
}

} // verus!
}
