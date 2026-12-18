//! One scalar contribution to a correlated numerator and mass. Only the
//! numerator sees the BF16 cast. This is not a Tensor Core error model.
use super::*;
use verimath_model::analysis::addition::*;
use verimath_model::analysis::exponential::weighted::{residual::*, Totals};
use verimath_model::analysis::limits::*;
use verimath_model::analysis::ring::{quotient::*, *};
use verimath_model::analysis::*;
use vstd::arithmetic::power2::*;

pub mod accumulation;
mod controls;

verus! {

/// Either half of the actual packed result can supply `half` in `lemma_step`.
pub proof fn lemma_unpack(arch: TargetArch, hi: int, lo: int, word: int)
    requires
        cvt_rn_bf16x2_f32(arch, hi, lo).allows(word),
    ensures
        cvt_rn_bf16_f32(arch, hi).allows(word / 65536),
        cvt_rn_bf16_f32(arch, lo).allows(word % 65536),
{
    packed::lemma_packed_halves(arch, hi, lo, word);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

}

/// Widening transports the sign bit too, even when the value is zero.
pub proof fn lemma_widen(arch: TargetArch, half: int, wide: int)
    requires
        cvt_f32_bf16(arch, half).allows(wide),
    ensures
        Storage::Bf16.finite(half),
        Storage::F32.finite(wide),
        wide == half * 65536,
        Storage::F32.decode(wide) == Storage::Bf16.decode(half),
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let b = Storage::Bf16;
        &&& b.sign_bit() == 32768 && pow2(b.bits()) == 65536
        &&& pow2(b.fraction_bits()) == 128 && pow2(Storage::F32.fraction_bits()) == 8388608
    }) by (compute);
    lemma_layout(wide);
    let m = half % 32768;
    assert(wide % 0x80000000 == m * 65536);
    assert((m * 65536) / 8388608 == m / 128);
    assert((m * 65536) % 8388608 == (m % 128) * 65536);
    assert(((m % 128) * 65536) as real / 8388608real == (m % 128) as real / 128real);
    let b = Storage::Bf16;
    let t = Storage::F32;
    let u = pow2(b.fraction_bits()) as int;
    let k = pow2(t.fraction_bits()) as int;
    let n = wide % t.sign_bit();
    assert((wide >= t.sign_bit()) == (half >= b.sign_bit()));
    assert(t.sign_bit() / (2 * k) == b.sign_bit() / (2 * u) == 128);
    assert(n / k == m / u);
    assert((n % k) as real / k as real == (m % u) as real / u as real);
}

proof fn error(hw: SpecRat, exact: SpecRat, rel: CoreDy, floor: CoreDy)
    requires
        rat_wf(exact),
        spec_hw_f32_round_axiom(hw, exact, rel, floor),
    ensures
        abs(rat_real(hw) - rat_real(exact)) <= real_dy(rel) * abs(rat_real(exact)) + real_dy(floor),
{
    lemma_dy_to_rat_def(rel);
    lemma_dy_to_rat_def(floor);
    lemma_rat_sub(hw, exact);
    lemma_rat_abs(rat_sub(hw, exact));
    lemma_rat_abs(exact);
    lemma_rat_mul(dy_to_rat(rel), rat_abs(exact));
    let scale = rat_mul(dy_to_rat(rel), rat_abs(exact));
    lemma_rat_add(scale, dy_to_rat(floor));
    lemma_rat_compare(rat_abs(rat_sub(hw, exact)), rat_add(scale, dy_to_rat(floor)));
}

proof fn cast(arch: TargetArch, w: int, half: int, wide: int)
    requires
        cvt_rn_bf16_f32(arch, w).allows(half),
        cvt_f32_bf16(arch, half).allows(wide),
    ensures
        packed::rounded(arch, w, half),
        Storage::F32.finite(wide),
        Storage::F32.decode(wide) == Storage::Bf16.decode(half),
        ({
            let h = spec_hw_profile(arch);
            let x = Storage::F32.decode(w);
            abs(Storage::F32.decode(wide) - x) <= real_dy(h.bf16_cast_rel) * abs(x) + real_dy(
                h.bf16_cast_abs,
            )
        }),
{
    let h = spec_hw_profile(arch);
    lemma_widen(arch, half, wide);
    lemma_binary_value(Storage::F32, w);
    lemma_binary_value(Storage::Bf16, half);
    error(
        binary_value(Storage::Bf16, half),
        binary_value(Storage::F32, w),
        h.bf16_cast_rel,
        h.bf16_cast_abs,
    );
}

proof fn numerator(arch: TargetArch, p: int, wide: int, v: int, out: int)
    requires
        fma_rn_f32(arch, wide, v, p).allows(out),
    ensures
        Storage::F32.finite(p),
        Storage::F32.finite(v),
        Storage::F32.finite(out),
        ({
            let t = Storage::F32;
            let h = spec_hw_profile(arch);
            let fused = t.decode(wide) * t.decode(v) + t.decode(p);
            abs(t.decode(out) - fused) <= real_dy(h.f32_fma_rel) * abs(fused) + real_dy(
                h.f32_subnormal_abs,
            )
        }),
{
    let h = spec_hw_profile(arch);
    lemma_fma_target_bound(arch, wide, v, p, out);
    rounding::lemma_fma_exact(wide, v, p);
    lemma_binary_value(Storage::F32, out);
    error(
        binary_value(Storage::F32, out),
        rounding::fma_exact(wide, v, p),
        h.f32_fma_rel,
        h.f32_subnormal_abs,
    );
}

// Nearest to d+w is at least as close as either summand. The additive
// subnormal allowance alone would not imply positivity for a tiny sum.
proof fn mass(arch: TargetArch, d: int, w: int, out: int)
    requires
        add_rn_f32(arch, d, w).allows(out),
        Storage::F32.decode(d) >= 0real,
        Storage::F32.decode(w) >= 0real,
    ensures
        Storage::F32.finite(d),
        Storage::F32.finite(w),
        Storage::F32.finite(out),
        ({
            let t = Storage::F32;
            let h = spec_hw_profile(arch);
            let sum = t.decode(d) + t.decode(w);
            &&& t.decode(out) >= t.decode(d) && t.decode(out) >= t.decode(w)
            &&& (t.decode(out) > 0real) == (sum > 0real)
            &&& abs(t.decode(out) - sum) <= real_dy(h.f32_add_rel) * sum + real_dy(
                h.f32_subnormal_abs,
            )
        }),
{
    let h = spec_hw_profile(arch);
    let t = Storage::F32;
    lemma_binary_value(t, d);
    lemma_binary_value(t, w);
    lemma_rat_add(binary_value(t, d), binary_value(t, w));
    let y = rounding::binary::lemma_add_singleton(arch, d, w);
    assert(y == out);
    lemma_binary_value(t, out);
    error(
        binary_value(t, out),
        rat_add(binary_value(t, d), binary_value(t, w)),
        h.f32_add_rel,
        h.f32_subnormal_abs,
    );
}

// Change the sign of the native coefficient rather than enclosing y by
// native endpoints. The target may be a non-point cut.
proof fn local_error(y: Cut, dp: real, dd: real, bp: real, bd: real)
    requires
        y.wf(),
        abs(dp) <= bp,
        abs(dd) <= bd,
    ensures
        Cut::point(dp).sub(y.mul(Cut::point(dd))).abs().le(
            Cut::point(bp).add(Cut::point(bd).mul(y.abs())),
        ),
{
    let x = Cut::point(dp);
    let z = y.mul(Cut::point(dd));
    lemma_point(dp);
    lemma_point(dd);
    lemma_mul(y, Cut::point(dd));
    lemma_mul_neg(y, Cut::point(dd));
    lemma_neg(z);
    lemma_neg_add(x, z.neg());
    lemma_add_points(dp, 0real);
    lemma_add_points(dd, 0real);
    let positive = x.sub(z).nonnegative();
    let a = if positive {
        dp
    } else {
        -dp
    };
    let b = if positive == y.nonnegative() {
        -dd
    } else {
        dd
    };
    let part = Cut::point(b).mul(y.abs());
    lemma_abs(y);
    lemma_point(a);
    lemma_point(b);
    lemma_point(bp);
    lemma_point(bd);
    lemma_point_order(a, bp);
    lemma_point_order(b, bd);
    lemma_mul(Cut::point(b), y.abs());
    lemma_mul(Cut::point(bd), y.abs());
    assert(x.sub(z).abs() == Cut::point(a).add(part));
    lemma_mul_order(Cut::point(b), Cut::point(bd), y.abs());
    lemma_add_order(Cut::point(a), Cut::point(bp), part);
    lemma_add(Cut::point(bp), part);
    lemma_add_order(part, Cut::point(bd).mul(y.abs()), Cut::point(bp));
    lemma_add(Cut::point(bp), Cut::point(bd).mul(y.abs()));
}

pub open spec fn decoded(p: real, d: real) -> Totals {
    Totals { numerator: Cut::point(p), mass: Cut::point(d) }
}

proof fn update(y: Cut, p: real, d: real, w: real, v: real, dp: real, dd: real, bp: real, bd: real)
    requires
        y.wf(),
        d >= 0real,
        w >= 0real,
        abs(dp) <= bp,
        abs(dd) <= bd,
    ensures
        ({
            let prior = decoded(p, d).residual(y);
            let r = decoded(p + w * v + dp, d + w + dd).residual(y);
            let term = Cut::point(v).sub(y);
            let err = Cut::point(dp).sub(y.mul(Cut::point(dd)));
            let base = prior.abs().add(Cut::point(w).mul(term.abs()));
            &&& r.wf()
            &&& r == prior.add(Cut::point(w).mul(term)).add(err)
            &&& r.abs().le(base.add(err.abs()))
            &&& r.abs().le(base.add(Cut::point(bp).add(Cut::point(bd).mul(y.abs()))))
        }),
{
    lemma_point(p);
    lemma_point(d);
    lemma_point(w);
    lemma_point(v);
    lemma_point(dp);
    lemma_point(dd);
    lemma_point(1real);
    lemma_point_order(0real, 1real);
    lemma_point_order(0real, d);
    lemma_point_order(0real, w);
    let t = decoded(p, d);
    lemma_residual_step(
        y,
        t,
        Cut::point(1real),
        Cut::point(w),
        Cut::point(v),
        Cut::point(dp),
        Cut::point(dd),
    );
    lemma_mul_one(t.numerator);
    lemma_mul_one(t.mass);
    lemma_mul_points(w, v);
    lemma_add_points(p, w * v);
    lemma_add_points(p + w * v, dp);
    lemma_add_points(d, w);
    lemma_add_points(d + w, dd);
    lemma_mul(y, t.mass);
    lemma_sub(t.numerator, y.mul(t.mass));
    let prior = t.residual(y);
    lemma_abs(prior);
    lemma_mul_one(prior);
    lemma_mul_one(prior.abs());
    let term = Cut::point(v).sub(y);
    lemma_sub(Cut::point(v), y);
    lemma_abs(term);
    lemma_mul(Cut::point(w), term.abs());
    lemma_add(prior.abs(), Cut::point(w).mul(term.abs()));
    let base = prior.abs().add(Cut::point(w).mul(term.abs()));
    let err = Cut::point(dp).sub(y.mul(Cut::point(dd)));
    let bound = Cut::point(bp).add(Cut::point(bd).mul(y.abs()));
    local_error(y, dp, dd, bp, bd);
    lemma_mul(y, Cut::point(dd));
    lemma_sub(Cut::point(dp), y.mul(Cut::point(dd)));
    lemma_abs(err);
    lemma_abs(y);
    lemma_point(bp);
    lemma_point(bd);
    lemma_mul(Cut::point(bd), y.abs());
    lemma_add(Cut::point(bp), Cut::point(bd).mul(y.abs()));
    lemma_add_order(err.abs(), bound, base);
    lemma_add(base, err.abs());
    lemma_add(base, bound);
}

/// Every accepted pair of results, not just a nearest-word witness. The
/// signed identity retains cancellation. For normalization `r` is exactly
/// the residual on the left of `lemma_decoded_bound`; the final quotient's
/// rounding error and the policy budget remain separate obligations.
pub proof fn lemma_step(
    arch: TargetArch,
    y: Cut,
    p: int,
    d: int,
    w: int,
    v: int,
    half: int,
    wide: int,
    next_p: int,
    next_d: int,
)
    requires
        y.wf(),
        Storage::F32.decode(d) >= 0real,
        Storage::F32.decode(w) >= 0real,
        cvt_rn_bf16_f32(arch, w).allows(half),
        cvt_f32_bf16(arch, half).allows(wide),
        fma_rn_f32(arch, wide, v, p).allows(next_p),
        add_rn_f32(arch, d, w).allows(next_d),
    ensures
        packed::rounded(arch, w, half),
        Storage::F32.finite(wide),
        Storage::F32.finite(p) && Storage::F32.finite(d) && Storage::F32.finite(v),
        Storage::F32.finite(next_p) && Storage::F32.finite(next_d),
        ({
            let t = Storage::F32;
            let h = spec_hw_profile(arch);
            let weight = t.decode(w);
            let value = t.decode(v);
            let fused = t.decode(wide) * value + t.decode(p);
            let sum = t.decode(d) + weight;
            let delta = Storage::Bf16.decode(half) - weight;
            let fma = t.decode(next_p) - fused;
            let dp = delta * value + fma;
            let dd = t.decode(next_d) - sum;
            let bc = real_dy(h.bf16_cast_rel) * weight + real_dy(h.bf16_cast_abs);
            let bf = real_dy(h.f32_fma_rel) * abs(fused) + real_dy(h.f32_subnormal_abs);
            let bp = bc * abs(value) + bf;
            let bd = real_dy(h.f32_add_rel) * sum + real_dy(h.f32_subnormal_abs);
            let prior = decoded(t.decode(p), t.decode(d)).residual(y);
            let r = decoded(t.decode(next_p), t.decode(next_d)).residual(y);
            let term = Cut::point(value).sub(y);
            let err = Cut::point(dp).sub(y.mul(Cut::point(dd)));
            let base = prior.abs().add(Cut::point(weight).mul(term.abs()));
            &&& t.decode(wide) == Storage::Bf16.decode(half)
            &&& t.decode(next_d) >= t.decode(d) && t.decode(next_d) >= weight
            &&& (t.decode(next_d) > 0real) == (sum > 0real)
            &&& abs(delta) <= bc && abs(fma) <= bf && abs(dp) <= bp && abs(dd) <= bd
            &&& r.wf()
            &&& r == prior.add(Cut::point(weight).mul(term)).add(err)
            &&& r.abs().le(base.add(err.abs()))
            &&& r.abs().le(base.add(Cut::point(bp).add(Cut::point(bd).mul(y.abs()))))
        }),
{
    cast(arch, w, half, wide);
    numerator(arch, p, wide, v, next_p);
    mass(arch, d, w, next_d);
    let t = Storage::F32;
    let h = spec_hw_profile(arch);
    let weight = t.decode(w);
    let value = t.decode(v);
    let fused = t.decode(wide) * value + t.decode(p);
    let sum = t.decode(d) + weight;
    let delta = t.decode(wide) - weight;
    let fma = t.decode(next_p) - fused;
    let dp = delta * value + fma;
    let dd = t.decode(next_d) - sum;
    let bc = real_dy(h.bf16_cast_rel) * weight + real_dy(h.bf16_cast_abs);
    let bf = real_dy(h.f32_fma_rel) * abs(fused) + real_dy(h.f32_subnormal_abs);
    let bp = bc * abs(value) + bf;
    let bd = real_dy(h.f32_add_rel) * sum + real_dy(h.f32_subnormal_abs);
    assert(t.decode(next_p) == t.decode(p) + weight * value + dp) by (nonlinear_arith)
        requires
            dp == (t.decode(wide) - weight) * value + (t.decode(next_p) - (t.decode(wide) * value
                + t.decode(p))),
    ;
    assert(-(bc * abs(value)) <= delta * value <= bc * abs(value)) by (nonlinear_arith)
        requires
            -bc <= delta <= bc,
            abs(value) == if value < 0real {
                -value
            } else {
                value
            },
    ;
    update(y, t.decode(p), t.decode(d), weight, value, dp, dd, bp, bd);
}

} // verus!
