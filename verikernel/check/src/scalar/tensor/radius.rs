//! Convert the magnitude and independent operand maxima into a single MMA
//! allowance. In particular, max(|A|) * max(|B|) need not be a paired product.
use super::*;
use crate::model_proofs::hardware_tensor::tensor::*;
use crate::profile::hw_profile;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;

verus! {

pub(super) fn upper(a: CoreDy, b: CoreDy) -> (r: CoreDy)
    ensures
        real_dy(r) >= real_dy(a),
        real_dy(r) >= real_dy(b),
{
    if exact::cmp(a, b) >= 0 {
        a
    } else {
        b
    }
}

pub(super) open spec fn bounded(v: Seq<u16>, limit: CoreDy) -> bool {
    &&& v.len() == 16
    &&& forall|i: int|
        0 <= i < 16 ==> {
            &&& Storage::Bf16.finite(#[trigger] v[i] as int)
            &&& abs(Storage::Bf16.decode(v[i] as int)) <= real_dy(limit)
        }
}

// The model selects each endpoint from the actual inputs. Containment of
// the inputs in the range alone would not justify an upper bound on it.
proof fn endpoints(v: Seq<u16>, limit: CoreDy, n: nat)
    requires
        bounded(v, limit),
        1 <= n <= 16,
    ensures
        bf16_range(v, n) is Some,
        ({
            let r = bf16_range(v, n)->Some_0;
            &&& abs(real_dy(r.lo)) <= real_dy(limit)
            &&& abs(real_dy(r.hi)) <= real_dy(limit)
        }),
    decreases n,
{
    let word = v[n - 1] as int;
    lemma_mma_decode(Storage::Bf16, word);
    assert(abs(real_dy(mma_dy(Storage::Bf16, word))) <= real_dy(limit));
    if n > 1 {
        endpoints(v, limit, (n - 1) as nat);
    }
}

proof fn maximum(v: Seq<u16>, limit: CoreDy)
    requires
        bounded(v, limit),
    ensures
        bf16_range(v, 16) is Some,
        ({
            let m = spec_range_abs_max(bf16_range(v, 16)->Some_0);
            &&& rat_wf(m)
            &&& 0real <= rat_real(m) <= real_dy(limit)
        }),
{
    endpoints(v, limit, 16);
    let r = bf16_range(v, 16)->Some_0;
    lemma_dy_to_rat_def(r.lo);
    lemma_dy_to_rat_def(r.hi);
    lemma_rat_abs(dy_to_rat(r.lo));
    lemma_rat_abs(dy_to_rat(r.hi));
}

proof fn nonnegative(x: CoreDy)
    requires
        x.m >= 0,
    ensures
        rat_wf(dy_to_rat(x)),
        real_dy(x) >= 0real,
{
    lemma_dy_nonneg_iff(x);
    lemma_rat_compare(rat_zero(), dy_to_rat(x));
    assert(rat_real(rat_zero()) == 0real) by (compute);
}

proof fn multiply(x: real, y: real, a: real, b: real, z: real)
    requires
        0real <= x <= a,
        0real <= y <= b,
        a * b <= z,
    ensures
        0real <= x * y <= z,
{
    assert(0real <= x * y <= z) by (nonlinear_arith)
        requires
            0real <= x <= a,
            0real <= y <= b,
            a * b <= z,
    ;
}

// An uncertain range may intersect the subnormal interval. Charge the
// larger of both possible anchors without inferring the intersection from
// individual words. This also covers the model's conditional zero branch.
fn alignment(p: HwNumericProfile, a: CoreDy, b: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> forall|ra: CoreValueRange, rb: CoreValueRange|
            #![trigger spec_bf16_subnormal_anchor_bound(p, ra, rb)]
            ({
                let ma = spec_range_abs_max(ra);
                let mb = spec_range_abs_max(rb);
                &&& rat_wf(ma) && rat_wf(mb)
                &&& 0real <= rat_real(ma) <= real_dy(a)
                &&& 0real <= rat_real(mb) <= real_dy(b)
            }) ==> {
                let anchor = spec_bf16_subnormal_anchor_bound(p, ra, rb);
                &&& rat_wf(anchor)
                &&& 0real <= rat_real(anchor) <= real_dy(out->Some_0)
            },
{
    let rel = p.mma_bf16_step_rel;
    if rel.m < 0 {
        return None;
    }
    let norm = CoreDy { m: 1, e: p.bf16_subnormal_exp };
    let ulp = CoreDy { m: 1, e: -24 };
    let high = upper(upper(a, b), norm);
    let scale = mul_up(norm, high)?;
    let nominal = mul_up(rel, scale)?;
    let ab = mul_up(a, b)?;
    let product = mul_up(ulp, ab)?;
    let result = upper(nominal, product);
    proof {
        nonnegative(rel);
        nonnegative(norm);
        nonnegative(ulp);
        lemma_dy_to_rat_def(norm);
        lemma_dy_to_rat_def(ulp);
        assert forall|ra: CoreValueRange, rb: CoreValueRange|
            #![trigger spec_bf16_subnormal_anchor_bound(p, ra, rb)]
            ({
                let ma = spec_range_abs_max(ra);
                let mb = spec_range_abs_max(rb);
                &&& rat_wf(ma) && rat_wf(mb)
                &&& 0real <= rat_real(ma) <= real_dy(a)
                &&& 0real <= rat_real(mb) <= real_dy(b)
            }) implies {
            let anchor = spec_bf16_subnormal_anchor_bound(p, ra, rb);
            &&& rat_wf(anchor)
            &&& 0real <= rat_real(anchor) <= real_dy(result)
        } by {
            let ma = spec_range_abs_max(ra);
            let mb = spec_range_abs_max(rb);
            let h = rat_max(rat_max(ma, mb), dy_to_rat(norm));
            assert(rat_wf(h) && 0real <= rat_real(h) <= real_dy(high));
            lemma_rat_mul(dy_to_rat(norm), h);
            multiply(real_dy(norm), rat_real(h), real_dy(norm), real_dy(high), real_dy(scale));
            let s = rat_mul(dy_to_rat(norm), h);
            lemma_rat_mul(dy_to_rat(rel), s);
            multiply(real_dy(rel), rat_real(s), real_dy(rel), real_dy(scale), real_dy(nominal));
            lemma_rat_mul(ma, mb);
            multiply(rat_real(ma), rat_real(mb), real_dy(a), real_dy(b), real_dy(ab));
            lemma_rat_mul(dy_to_rat(ulp), rat_mul(ma, mb));
            multiply(
                real_dy(ulp),
                rat_real(rat_mul(ma, mb)),
                real_dy(ulp),
                real_dy(ab),
                real_dy(product),
            );
            assert(rat_real(rat_zero()) == 0real) by (compute);
        }
    }
    Some(result)
}

/// The postcondition uses the very same radius and overflow guard as
/// `Bf16Dot::permits`, before a candidate output word is chosen.
pub(super) fn checked(arch: TargetArch, mag: CoreDy, a: CoreDy, b: CoreDy) -> (out: Option<
    (CoreDy, CoreDy),
>)
    ensures
        out is Some ==> forall|words: Bf16Dot|
            #![trigger words.has_headroom(arch)]
            bounded(words.a, a) && bounded(words.b, b) && Storage::F32.finite(words.c as int)
                && words.decoded(16).mag <= real_dy(mag) ==> {
                &&& words.has_headroom(arch)
                &&& rat_real(words.radius(arch)) <= real_dy(out->Some_0.0)
                &&& words.decoded(16).mag + rat_real(words.radius(arch)) <= real_dy(out->Some_0.1)
            },
{
    let p = hw_profile(arch);
    let rel = p.mma_bf16_step_rel;
    let base = p.mma_bf16_step_abs;
    if rel.m < 0 || base.m < 0 {
        return None;
    }
    let anchor = alignment(p, a, b)?;
    let relative = mul_up(rel, mag)?;
    let radius = add_up(relative, add_up(base, anchor)?)?;
    let bound = add_up(mag, radius)?;
    if exact::cmp(bound, p.f32_max_finite) > 0 {
        return None;
    }
    proof {
        nonnegative(rel);
        nonnegative(base);
        lemma_dy_to_rat_def(p.f32_max_finite);
        assert forall|words: Bf16Dot|
            #![trigger words.has_headroom(arch)]
            bounded(words.a, a) && bounded(words.b, b) && Storage::F32.finite(words.c as int)
                && words.decoded(16).mag <= real_dy(mag) implies {
            &&& words.has_headroom(arch)
            &&& rat_real(words.radius(arch)) <= real_dy(radius)
            &&& words.decoded(16).mag + rat_real(words.radius(arch)) <= real_dy(bound)
        } by {
            maximum(words.a, a);
            maximum(words.b, b);
            lemma_dot_prefix(words, 16);
            let m = words.sums(16).1;
            let extra = spec_bf16_subnormal_anchor_bound(
                p,
                bf16_range(words.a, 16)->Some_0,
                bf16_range(words.b, 16)->Some_0,
            );
            assert(rat_wf(extra) && 0real <= rat_real(extra) <= real_dy(anchor));
            lemma_rat_mul(dy_to_rat(rel), m);
            multiply(real_dy(rel), rat_real(m), real_dy(rel), real_dy(mag), real_dy(relative));
            lemma_rat_add(dy_to_rat(base), extra);
            lemma_rat_add(rat_mul(dy_to_rat(rel), m), rat_add(dy_to_rat(base), extra));
            let err = words.radius(arch);
            assert(rat_wf(err) && 0real <= rat_real(err) <= real_dy(radius));
            lemma_rat_add(m, err);
            lemma_rat_abs(rat_add(m, err));
            lemma_rat_compare(rat_abs(rat_add(m, err)), dy_to_rat(p.f32_max_finite));
        }
    }
    Some((radius, bound))
}

} // verus!
