//! Unified nearest-even rounding error bounds for `F32`, `Bf16`, and `F16` over `Cut`.
//!
//! Verified proof lemmas bridging `Storage::nearest` / `codes::nearest` into affine
//! relative+absolute error bounds `|decode(nearest(x)) - x| <= u * |x| + eta`.
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::value as value_proofs;
use crate::model_proofs::rounding as rounding_proofs;
use crate::model_proofs::rounding::codes as codes_proofs;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::number::CoreDy;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::interval::completed::*;
use verimath_model::rounding::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

mod nearest;
pub(crate) use nearest::*;

verus! {

/// Exact unit roundoff `u = 2^-(p+1)` for IEEE/BF16 accumulator float formats.
pub open spec fn acc_float_rel_dy(t: Storage) -> CoreDy {
    match t {
        Storage::F32 => CoreDy { m: 1, e: -24i64 },
        Storage::F16 => CoreDy { m: 1, e: -11i64 },
        Storage::Bf16 => CoreDy { m: 1, e: -8i64 },
        _ => CoreDy { m: 0, e: 0 },
    }
}

/// Exact subnormal half-step `eta = 0.5 * min_subnormal` for accumulator float formats.
pub open spec fn acc_float_abs_dy(t: Storage) -> CoreDy {
    match t {
        Storage::F32 => CoreDy { m: 1, e: -150i64 },
        Storage::F16 => CoreDy { m: 1, e: -25i64 },
        Storage::Bf16 => CoreDy { m: 1, e: -134i64 },
        _ => CoreDy { m: 0, e: 0 },
    }
}

/// Finite magnitude cap `max_finite` as a `CoreDy`.
pub open spec fn acc_float_max_finite_dy(t: Storage) -> CoreDy {
    match t {
        // `(2^24 - 1) * 2^104 = 2^128 - 2^104`
        Storage::F32 => CoreDy { m: 16777215, e: 104 },
        // `(2^8 - 1) * 2^120 = 2^128 - 2^120`
        Storage::Bf16 => CoreDy { m: 255, e: 120 },
        // `65504 = 2047 * 2^5`
        Storage::F16 => CoreDy { m: 2047, e: 5 },
        _ => CoreDy { m: 0, e: 0 },
    }
}

/// Executable finite cap shared by input, output, cast, and storage bounds.
pub(crate) fn float_max_finite(t: Storage) -> (cap: CoreDy)
    requires
        t.is_acc_float(),
    ensures
        cap == acc_float_max_finite_dy(t),
        cap.m > 0,
{
    match t {
        Storage::F32 => CoreDy { m: 16777215, e: 104 },
        Storage::Bf16 => CoreDy { m: 255, e: 120 },
        _ => CoreDy { m: 2047, e: 5 },
    }
}

/// Return the unit roundoff, subnormal half-step, and finite cap.
pub(crate) fn rounding_parameters(t: Storage) -> (r: Option<(CoreDy, CoreDy, CoreDy)>)
    ensures
        r is Some <==> t.is_acc_float(),
        r is Some ==> r->Some_0 == (
            acc_float_rel_dy(t),
            acc_float_abs_dy(t),
            acc_float_max_finite_dy(t),
        ),
{
    let (rel, abs) = match t {
        Storage::F32 => (-24i64, -150i64),
        Storage::Bf16 => (-8i64, -134i64),
        Storage::F16 => (-11i64, -25i64),
        _ => return None,
    };
    Some((CoreDy { m: 1, e: rel }, CoreDy { m: 1, e: abs }, float_max_finite(t)))
}

spec fn float_unit(t: Storage) -> int {
    pow2(t.fraction_bits()) as int
}

spec fn float_bias(t: Storage) -> int {
    match t {
        Storage::F32 | Storage::Bf16 => 127,
        Storage::F16 => 15,
        _ => 0,
    }
}

spec fn float_max_mag_code(t: Storage) -> int {
    match t {
        Storage::F32 => 0x7f7fffff,
        Storage::Bf16 => 0x7f7f,
        Storage::F16 => 0x7bff,
        _ => 0,
    }
}

spec fn float_spacing(t: Storage, e: int) -> real {
    two(
        if e == 0 {
            1 - float_bias(t)
        } else {
            e - float_bias(t)
        },
    ) / float_unit(t) as real
}

spec fn float_mag(t: Storage, b: int) -> real {
    abs(t.decode(b))
}

proof fn lemma_float_layout(t: Storage, b: int)
    requires
        t.is_acc_float(),
    ensures
        t.sign_bit() > 0,
        float_unit(t) > 0,
        0 < float_max_mag_code(t) < t.sign_bit() - 1,
        t.sign_bit() / (2 * float_unit(t)) - 1 == float_bias(t),
        t.finite(b) == (0 <= b <= float_max_mag_code(t) || t.sign_bit() <= b <= t.sign_bit()
            + float_max_mag_code(t)),
        t.finite(b) ==> 0 <= b % t.sign_bit() <= float_max_mag_code(t),
        t.finite(b) ==> b % t.sign_bit() == if b >= t.sign_bit() {
            b - t.sign_bit()
        } else {
            b
        },
        t.finite(0) && t.decode(0) == 0real,
        t.finite(t.sign_bit()) && t.decode(t.sign_bit()) == 0real,
        t == Storage::F32 ==> t.sign_bit() == 0x80000000 && float_unit(t) == 8388608,
        t == Storage::Bf16 ==> t.sign_bit() == 0x8000 && float_unit(t) == 128,
        t == Storage::F16 ==> t.sign_bit() == 0x8000 && float_unit(t) == 1024,
{
    reveal(vstd::arithmetic::power::pow);
    match t {
        Storage::F32 => {
            assert(Storage::F32.sign_bit() / (2 * float_unit(Storage::F32)) - 1 == float_bias(
                Storage::F32,
            )) by (compute);
            assert(Storage::F32.sign_bit() == 0x80000000 && pow2(Storage::F32.bits()) == 0x100000000
                && pow2(Storage::F32.fraction_bits()) == 8388608 && Storage::F32.finite(0)
                && Storage::F32.decode(0) == 0real && Storage::F32.finite(0x80000000)
                && Storage::F32.decode(0x80000000) == 0real) by (compute);
        },
        Storage::Bf16 => {
            assert(Storage::Bf16.sign_bit() / (2 * float_unit(Storage::Bf16)) - 1 == float_bias(
                Storage::Bf16,
            )) by (compute);
            assert(Storage::Bf16.sign_bit() == 0x8000 && pow2(Storage::Bf16.bits()) == 0x10000
                && pow2(Storage::Bf16.fraction_bits()) == 128 && Storage::Bf16.finite(0)
                && Storage::Bf16.decode(0) == 0real && Storage::Bf16.finite(0x8000)
                && Storage::Bf16.decode(0x8000) == 0real) by (compute);
        },
        Storage::F16 => {
            assert(Storage::F16.sign_bit() / (2 * float_unit(Storage::F16)) - 1 == float_bias(
                Storage::F16,
            )) by (compute);
            assert(Storage::F16.sign_bit() == 0x8000 && pow2(Storage::F16.bits()) == 0x10000
                && pow2(Storage::F16.fraction_bits()) == 1024 && Storage::F16.finite(0)
                && Storage::F16.decode(0) == 0real && Storage::F16.finite(0x8000)
                && Storage::F16.decode(0x8000) == 0real) by (compute);
        },
        _ => {},
    }
    let sign = t.sign_bit();
    assert(pow2(t.bits()) == 2 * sign && sign > 0);
    if 0 <= b < 2 * sign {
        if b < sign {
            lemma_small_mod(b as nat, sign as nat);
        } else {
            lemma_small_mod((b - sign) as nat, sign as nat);
            lemma_mod_multiples_vanish(1, b - sign, sign);
        }
    }
}

proof fn lemma_float_significand(t: Storage, b: int)
    requires
        t.is_acc_float(),
        t.finite(b),
    ensures
        b >= t.sign_bit() ==> t.decode(b) <= 0real,
        b < t.sign_bit() ==> t.decode(b) >= 0real,
        ({
            let u = float_unit(t);
            let m = b % t.sign_bit();
            let e = m / u;
            let s = m % u + if e == 0 {
                0int
            } else {
                u
            };
            &&& float_spacing(t, e) > 0real
            &&& float_mag(t, b) == s as real * float_spacing(t, e)
            &&& e != 0 ==> u as real * float_spacing(t, e) <= float_mag(t, b)
        }),
{
    lemma_float_layout(t, b);
    let u = float_unit(t);
    let m = b % t.sign_bit();
    lemma_mod_bound(m, u);
    let e = m / u;
    let f = (m % u) as real;
    let k = if e == 0 {
        1 - float_bias(t)
    } else {
        e - float_bias(t)
    };
    rounding_proofs::lemma_scale(k);
    let sc = two(k);
    let v = if e == 0 {
        (f / u as real) * sc
    } else {
        (1real + f / u as real) * sc
    };
    assert(t.decode(b) == if b >= t.sign_bit() {
        -v
    } else {
        v
    });
    assert(v >= 0real && float_spacing(t, e) > 0real && (f / u as real) * sc == f * float_spacing(
        t,
        e,
    ) && 0real <= f * float_spacing(t, e) && (1real + f / u as real) * sc == (u as real + f)
        * float_spacing(t, e) && (u as real + f) * float_spacing(t, e) >= u as real * float_spacing(
        t,
        e,
    )) by (nonlinear_arith)
        requires
            u > 0,
            f >= 0real,
            sc > 0real,
            v == if e == 0 {
                (f / u as real) * sc
            } else {
                (1real + f / u as real) * sc
            },
            float_spacing(t, e) == sc / u as real,
    ;
}

proof fn lemma_float_spacing(t: Storage, b: int)
    requires
        t.is_acc_float(),
        t.finite(b),
        t.finite(b + 1),
    ensures
        float_mag(t, b) < float_mag(t, b + 1),
        ({
            let gap = float_mag(t, b + 1) - float_mag(t, b);
            gap == 2real * real_dy(acc_float_abs_dy(t)) || float_unit(t) as real * gap <= float_mag(
                t,
                b,
            )
        }),
{
    lemma_float_layout(t, b);
    lemma_float_layout(t, b + 1);
    lemma_float_significand(t, b);
    lemma_float_significand(t, b + 1);
    let u = float_unit(t);
    let m = b % t.sign_bit();
    assert((b + 1) % t.sign_bit() == m + 1);
    lemma_fundamental_div_mod(m, u);
    lemma_mod_bound(m, u);
    let e = m / u;
    let f = m % u;
    let s = f + if e == 0 {
        0int
    } else {
        u
    };
    let sp = float_spacing(t, e);
    if f == u - 1 {
        assert(m + 1 == u * (e + 1)) by (nonlinear_arith)
            requires
                m == u * e + f,
                f == u - 1,
        ;
        lemma_div_multiples_vanish(e + 1, u);
        lemma_mod_multiples_basic(e + 1, u);
        assert((m + 1) / u == e + 1 && (m + 1) % u == 0);
        assert(float_mag(t, b + 1) == u as real * float_spacing(t, e + 1));
        if e == 0 {
            assert(float_spacing(t, 1) == sp);
            assert(float_mag(t, b) == (u - 1) as real * sp);
            assert(float_mag(t, b + 1) == u as real * sp);
            assert(float_mag(t, b + 1) == float_mag(t, b) + sp) by (nonlinear_arith)
                requires
                    float_mag(t, b) == (u - 1) as real * sp,
                    float_mag(t, b + 1) == u as real * sp,
            ;
        } else {
            rounding_proofs::lemma_scale(e - float_bias(t));
            assert(float_spacing(t, e + 1) == 2real * sp) by (nonlinear_arith)
                requires
                    u > 0,
                    two(e + 1 - float_bias(t)) == 2real * two(e - float_bias(t)),
                    sp == two(e - float_bias(t)) / u as real,
                    float_spacing(t, e + 1) == two(e + 1 - float_bias(t)) / u as real,
            ;
            assert(float_mag(t, b) == (2 * u - 1) as real * sp);
            let m0 = float_mag(t, b);
            let m1 = float_mag(t, b + 1);
            assert(m1 == m0 + sp) by (nonlinear_arith)
                requires
                    m0 == (2 * u - 1) as real * sp,
                    m1 == u as real * (2real * sp),
            ;
        }
    } else {
        assert(m + 1 == u * e + (f + 1));
        lemma_fundamental_div_mod_converse(m + 1, u, e, f + 1);
        assert((m + 1) / u == e && (m + 1) % u == f + 1);
        assert(float_mag(t, b + 1) == (s + 1) as real * sp);
        assert(float_mag(t, b + 1) == float_mag(t, b) + sp) by (nonlinear_arith)
            requires
                float_mag(t, b) == s as real * sp,
                float_mag(t, b + 1) == (s + 1) as real * sp,
        ;
    }
    if e == 0 {
        let eta = acc_float_abs_dy(t);
        value_proofs::lemma_dy_scale(eta);
        reveal(vstd::arithmetic::power::pow);
        match t {
            Storage::F32 => {
                assert(two(-126) / 8388608real == 2real * (1real * two(-150))) by (compute);
            },
            Storage::Bf16 => {
                assert(two(-126) / 128real == 2real * (1real * two(-134))) by (compute);
            },
            Storage::F16 => {
                assert(two(-14) / 1024real == 2real * (1real * two(-25))) by (compute);
            },
            _ => {},
        }
    }
}

proof fn lemma_float_max_finite(t: Storage, b: int)
    requires
        t.is_acc_float(),
        t.finite(b),
        !t.finite(b + 1),
    ensures
        ({
            let cap = match t {
                Storage::F32 => two(128) - two(103),
                Storage::Bf16 => two(128) - two(119),
                Storage::F16 => 65520real,
                _ => 0real,
            };
            &&& float_mag(t, b) == real_dy(acc_float_max_finite_dy(t))
            &&& cap - float_mag(t, b) <= real_dy(acc_float_rel_dy(t)) * float_mag(t, b)
        }),
{
    lemma_float_layout(t, b);
    lemma_float_layout(t, b + 1);
    value_proofs::lemma_dy_scale(acc_float_max_finite_dy(t));
    value_proofs::lemma_dy_scale(acc_float_rel_dy(t));
    assert(b == float_max_mag_code(t) || b == t.sign_bit() + float_max_mag_code(t));
    reveal(vstd::arithmetic::power::pow);
    match t {
        Storage::F32 => {
            assert(b == 0x7f7fffff || b == 0xff7fffff);
            assert(float_mag(Storage::F32, 0x7f7fffff) == 16777215real * two(104) && float_mag(
                Storage::F32,
                0xff7fffff,
            ) == float_mag(Storage::F32, 0x7f7fffff) && (two(128) - two(103)) - 16777215real * two(
                104,
            ) <= (1real * two(-24)) * (16777215real * two(104))) by (compute);
        },
        Storage::Bf16 => {
            assert(b == 0x7f7f || b == 0xff7f);
            assert(float_mag(Storage::Bf16, 0x7f7f) == 255real * two(120) && float_mag(
                Storage::Bf16,
                0xff7f,
            ) == float_mag(Storage::Bf16, 0x7f7f) && (two(128) - two(119)) - 255real * two(120) <= (
            1real * two(-8)) * (255real * two(120))) by (compute);
        },
        Storage::F16 => {
            assert(b == 0x7bff || b == 0xfbff);
            assert(float_mag(Storage::F16, 0x7bff) == 2047real * two(5) && float_mag(
                Storage::F16,
                0xfbff,
            ) == float_mag(Storage::F16, 0x7bff) && 65520real - 2047real * two(5) <= (1real * two(
                -11,
            )) * (2047real * two(5))) by (compute);
        },
        _ => {},
    }
}

proof fn lemma_sub_neg(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.sub(b).neg() == b.sub(a),
{
    lemma_neg(a);
    lemma_neg(b);
    lemma_neg_add(a, b.neg());
    lemma_add(a.neg(), b);
}

/// `!closer(x, v, u)` implies `|u - x| <= |v - x|` on well-formed cuts.
proof fn lemma_not_closer_dist_le(x: Cut, u: real, v: real)
    requires
        x.wf(),
        !closer(x, v, u),
    ensures
        Cut::point(u).sub(x).abs().le(Cut::point(v).sub(x).abs()),
{
    let pu = Cut::point(u);
    let pv = Cut::point(v);
    cut_proofs::lemma_point(u);
    cut_proofs::lemma_point(v);
    lemma_neg(x);
    lemma_neg(pu);
    lemma_neg(pv);
    lemma_sub(pu, x);
    lemma_sub(pv, x);
    lemma_abs(pu.sub(x));
    lemma_abs(pv.sub(x));
    let du = pu.sub(x).abs();
    let dv = pv.sub(x).abs();
    if u == v {
        return;
    }
    let mid = (u + v) / 2real;
    assert forall|q: real| du.above(q) implies dv.above(q) by {
        if q < 0real {
            assert(dv.nonnegative());
            cut_proofs::lemma_point(0real);
            assert(Cut::point(0real).above(q));
        } else {
            let d1 = pu.sub(x);
            lemma_neg(d1);
            if d1.nonnegative() {
                assert(d1.above(q));
                let (a, nb) = lemma_add_elim(pu, x.neg(), q);
                lemma_neg_order(x, nb);
                assert(x.below(u - q)) by {
                    let r = choose|r: real| r < -nb && !x.above(r);
                    assert(r < u - q);
                }
                if u < v {
                    let p = choose|r: real| r < u - q && !x.above(r);
                    let t = (u - q + p) / 2real;
                    assert(!x.above(t) && t < v - q);
                    assert(x.below((t + v - q) / 2real));
                    let b2 = -((t + v - q) / 2real);
                    lemma_neg_order(x, b2);
                    let a3 = (v + (q - b2)) / 2real;
                    assert(a3 < v && q < a3 + b2);
                    lemma_add_intro(pv, x.neg(), a3, b2, q);
                    assert(pv.sub(x).above(q));
                    assert(pv.sub(x).nonnegative()) by {
                        let (aa, bb) = lemma_add_elim(pv, x.neg(), q);
                        assert forall|z: real| #[trigger] Cut::point(0real).above(z) implies pv.sub(
                            x,
                        ).above(z) by {
                            cut_proofs::lemma_point(0real);
                            lemma_add_intro(pv, x.neg(), aa, bb, z);
                        }
                    }
                } else {
                    assert(!x.below(mid));
                    let p = choose|r: real| r < u - q && !x.above(r);
                    if p < mid {
                        assert(x.below(mid));
                    }
                    assert(mid <= p < u - q);
                    assert(mid > v + q) by (nonlinear_arith)
                        requires
                            mid == (u + v) / 2real,
                            mid < u - q,
                    ;
                    let eps = (mid - (v + q)) / 2real;
                    assert(eps > 0real);
                    assert(x.above(v + q + eps)) by {
                        if !x.above(v + q + eps) {
                            assert(v + q + eps < mid);
                            assert(x.below(mid));
                        }
                    }
                    let nv = -v - eps / 2real;
                    lemma_neg_order(pv, nv);
                    assert(pv.neg().above(nv));
                    lemma_add_intro(x, pv.neg(), v + q + eps, nv, q);
                    lemma_sub_neg(pv, x);
                    assert(pv.sub(x).neg().above(q));
                    if pv.sub(x).nonnegative() {
                        lemma_neg_order(pv.sub(x), q);
                        let rr = choose|r: real| r < -q && !pv.sub(x).above(r);
                        cut_proofs::lemma_point(0real);
                        assert(Cut::point(0real).above(rr));
                    }
                }
            } else {
                lemma_sub_neg(pu, x);
                assert(x.sub(pu).above(q));
                let (a, nb) = lemma_add_elim(x, pu.neg(), q);
                lemma_neg_order(pu, nb);
                assert(a > u + q);
                if v < u {
                    let eps = (a - (v + q)) / 2real;
                    let nv = -v - eps;
                    lemma_neg_order(pv, nv);
                    assert(pv.neg().above(nv));
                    lemma_add_intro(x, pv.neg(), a, nv, q);
                    lemma_sub_neg(pv, x);
                    assert(pv.sub(x).neg().above(q));
                    if pv.sub(x).nonnegative() {
                        lemma_neg_order(pv.sub(x), q);
                        let rr = choose|r: real| r < -q && !pv.sub(x).above(r);
                        cut_proofs::lemma_point(0real);
                        assert(Cut::point(0real).above(rr));
                    }
                } else {
                    assert(!x.above(mid));
                    cut_proofs::lemma_separate(x, a, mid);
                    assert(v - mid > q) by (nonlinear_arith)
                        requires
                            mid == (u + v) / 2real,
                            u + q < a,
                            a < mid,
                    ;
                    let eps = (v - mid - q) / 2real;
                    assert(eps > 0real);
                    assert(x.below(mid + eps)) by {
                        assert(!x.above(mid));
                    }
                    let nx = -(mid + eps);
                    lemma_neg_order(x, nx);
                    let av = v - eps / 2real;
                    assert(pv.above(av) && q < av + nx);
                    lemma_add_intro(pv, x.neg(), av, nx, q);
                    assert(pv.sub(x).above(q));
                    assert(pv.sub(x).nonnegative()) by {
                        let (aa, bb) = lemma_add_elim(pv, x.neg(), q);
                        assert forall|z: real| #[trigger] Cut::point(0real).above(z) implies pv.sub(
                            x,
                        ).above(z) by {
                            cut_proofs::lemma_point(0real);
                            lemma_add_intro(pv, x.neg(), aa, bb, z);
                        }
                    }
                }
            }
        }
    }
}

/// Helper: for `a <= x <= b` (as cuts) if `d <= x - a` and `d <= b - x`, then `d <= (b - a) / 2`.
proof fn lemma_half_interval_bound(d: Cut, x: Cut, a: real, b: real)
    requires
        d.wf(),
        x.wf(),
        d.nonnegative(),
        Cut::point(a).le(x),
        x.le(Cut::point(b)),
        d.le(x.sub(Cut::point(a))),
        d.le(Cut::point(b).sub(x)),
    ensures
        d.le(Cut::point((b - a) / 2real)),
{
    let mid = (b - a) / 2real;
    cut_proofs::lemma_point(a);
    cut_proofs::lemma_point(b);
    cut_proofs::lemma_point(mid);
    lemma_neg(Cut::point(a));
    lemma_neg(x);
    limits_proofs::lemma_endpoints(d, mid);
    if d.above(mid) {
        let q = cut_proofs::lemma_raise(d, mid);
        assert(x.sub(Cut::point(a)).above(q));
        assert(Cut::point(b).sub(x).above(q));
        let (x1, na) = lemma_add_elim(x, Cut::point(a).neg(), q);
        lemma_neg_order(Cut::point(a), na);
        assert(a < -na);
        let (b1, nx) = lemma_add_elim(Cut::point(b), x.neg(), q);
        lemma_neg_order(x, nx);
        assert(b1 < b);
        let r = choose|r: real| r < -nx && !x.above(r);
        cut_proofs::lemma_separate(x, x1, r);
        assert(false) by (nonlinear_arith)
            requires
                mid == (b - a) / 2real,
                mid < q,
                a < -na,
                q < x1 + na,
                b1 < b,
                q < b1 + nx,
                x1 < r,
                r < -nx,
        ;
    }
}

/// Helper: for a cut `x` and same-sign `v`, `|v - x| == ||v| - |x||`.
proof fn lemma_same_sign_dist(x: Cut, v: real)
    requires
        x.wf(),
        x.below(0real) ==> v <= 0real,
        !x.below(0real) ==> v >= 0real,
    ensures
        Cut::point(v).sub(x).abs() == Cut::point(abs(v)).sub(x.abs()).abs(),
{
    cut_proofs::lemma_point(v);
    cut_proofs::lemma_point(abs(v));
    lemma_abs(x);
    if !x.below(0real) {
        cut_proofs::lemma_point(0real);
        limits_proofs::lemma_endpoints(x, 0real);
        assert(x.nonnegative());
        assert(x.abs() == x);
        assert(abs(v) == v);
    } else {
        cut_proofs::lemma_point(0real);
        limits_proofs::lemma_endpoints(x, 0real);
        assert(!x.nonnegative());
        assert(x.abs() == x.neg());
        assert(abs(v) == -v);
        lemma_add_points(v, 0real);
        assert(Cut::point(-v) == Cut::point(v).neg());
        lemma_sub(Cut::point(v), x);
        lemma_sub_neg(Cut::point(v), x);
        lemma_neg(x);
        lemma_neg(Cut::point(v));
        lemma_add(Cut::point(v).neg(), x);
        assert(Cut::point(-v).sub(x.neg()) == Cut::point(v).sub(x).neg());
        lemma_abs(Cut::point(v).sub(x));
    }
}

/// Helper: `a <= b` implies `|a - b| == b - a` and `|b - a| == b - a`.
proof fn lemma_sub_abs_ordered(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
        a.le(b),
    ensures
        a.sub(b).abs() == b.sub(a),
        b.sub(a).abs() == b.sub(a),
{
    lemma_sub(b, a);
    lemma_sub(a, b);
    lemma_sub_order(b, a);
    assert(b.sub(a).nonnegative());
    lemma_sub_neg(a, b);
    lemma_abs(a.sub(b));
    lemma_abs(b.sub(a));
}

/// Unified nearest-even rounding error theorem for `F32`, `Bf16`, and `F16` on arbitrary `Cut`s.
pub proof fn lemma_float_nearest_error(t: Storage, x: Cut)
    requires
        t.is_acc_float(),
        x.wf(),
        codes::castable(t, x),
        codes::nearest_ok(t, x),
    ensures
        ({
            let b = codes::nearest(t, x);
            let u = Cut::point(real_dy(acc_float_rel_dy(t)));
            let eta = Cut::point(real_dy(acc_float_abs_dy(t)));
            &&& t.finite(b)
            &&& Cut::point(t.decode(b)).sub(x).abs().le(u.mul(x.abs()).add(eta))
        }),
{
    let b = codes::nearest(t, x);
    let y = t.decode(b);
    let u_r = real_dy(acc_float_rel_dy(t));
    let eta_r = real_dy(acc_float_abs_dy(t));
    let u = Cut::point(u_r);
    let eta = Cut::point(eta_r);
    cut_proofs::lemma_point(u_r);
    cut_proofs::lemma_point(eta_r);
    value_proofs::lemma_dy_scale(acc_float_rel_dy(t));
    value_proofs::lemma_dy_scale(acc_float_abs_dy(t));
    reveal(vstd::arithmetic::power::pow);
    match t {
        Storage::F32 => {
            assert(1real * two(-24) == 1real / (2real * float_unit(Storage::F32) as real) && 1real
                * two(-24) > 0real && 1real * two(-150) > 0real) by (compute);
        },
        Storage::Bf16 => {
            assert(1real * two(-8) == 1real / (2real * float_unit(Storage::Bf16) as real) && 1real
                * two(-8) > 0real && 1real * two(-134) > 0real) by (compute);
        },
        Storage::F16 => {
            assert(1real * two(-11) == 1real / (2real * float_unit(Storage::F16) as real) && 1real
                * two(-11) > 0real && 1real * two(-25) > 0real) by (compute);
        },
        _ => {},
    }
    codes_proofs::lemma_nearest(t, x);
    let neg = x.below(0real);
    let z = if neg {
        t.sign_bit()
    } else {
        0
    };
    lemma_float_layout(t, z);
    lemma_abs(x);
    let m = x.abs();
    cut_proofs::lemma_point(0real);
    assert(Cut::point(float_mag(t, z)).le(m));
    let lo = lemma_float_bracket_cut(t, z, m);
    lemma_float_layout(t, lo);
    lemma_float_significand(t, lo);
    let d = Cut::point(y).sub(x).abs();
    cut_proofs::lemma_point(y);
    lemma_sub(Cut::point(y), x);
    lemma_abs(Cut::point(y).sub(x));
    assert(codes::preferred(t, b, lo, x));
    lemma_not_closer_dist_le(x, y, t.decode(lo));
    lemma_same_sign_dist(x, t.decode(lo));
    cut_proofs::lemma_point(float_mag(t, lo));
    lemma_sub_abs_ordered(Cut::point(float_mag(t, lo)), m);
    assert(d.le(m.sub(Cut::point(float_mag(t, lo)))));

    let rhs = u.mul(m).add(eta);
    lemma_mul(u, m);
    lemma_add(u.mul(m), eta);
    assert(u.mul(m).nonnegative()) by {
        assert(u.nonnegative() && m.nonnegative());
    }
    assert(eta.nonnegative());
    lemma_add_order(Cut::point(0real), eta, u.mul(m));
    lemma_add(Cut::point(0real), u.mul(m));
    lemma_add(eta, u.mul(m));
    lemma_add_zero(u.mul(m));
    assert(u.mul(m).le(rhs));
    lemma_add_order(Cut::point(0real), u.mul(m), eta);
    lemma_add_zero(eta);
    lemma_add(Cut::point(0real), eta);
    assert(eta.le(rhs));

    if t.finite(lo + 1) {
        lemma_float_layout(t, lo + 1);
        lemma_float_significand(t, lo + 1);
        assert(codes::preferred(t, b, lo + 1, x));
        lemma_not_closer_dist_le(x, y, t.decode(lo + 1));
        lemma_same_sign_dist(x, t.decode(lo + 1));
        cut_proofs::lemma_point(float_mag(t, lo + 1));
        limits_proofs::lemma_endpoints(m, float_mag(t, lo + 1));
        lemma_sub_abs_ordered(m, Cut::point(float_mag(t, lo + 1)));
        assert(d.le(Cut::point(float_mag(t, lo + 1)).sub(m)));
        lemma_half_interval_bound(d, m, float_mag(t, lo), float_mag(t, lo + 1));
        lemma_float_spacing(t, lo);
        let gap = float_mag(t, lo + 1) - float_mag(t, lo);
        let half = gap / 2real;
        cut_proofs::lemma_point(half);
        if gap == 2real * eta_r {
            assert(half == eta_r);
            assert(d.le(eta));
        } else {
            assert(half <= u_r * float_mag(t, lo)) by (nonlinear_arith)
                requires
                    float_unit(t) > 0,
                    u_r == 1real / (2real * float_unit(t) as real),
                    half == gap / 2real,
                    float_unit(t) as real * gap <= float_mag(t, lo),
            ;
            limits_proofs::lemma_point_order(half, u_r * float_mag(t, lo));
            lemma_mul_points(u_r, float_mag(t, lo));
            lemma_mul_order(Cut::point(float_mag(t, lo)), m, u);
            lemma_mul(Cut::point(float_mag(t, lo)), u);
            lemma_mul(m, u);
            assert(d.le(u.mul(m)));
        }
    } else {
        lemma_float_max_finite(t, lo);
        let cap = match t {
            Storage::F32 => two(128) - two(103),
            Storage::Bf16 => two(128) - two(119),
            Storage::F16 => 65520real,
            _ => 0real,
        };
        assert(codes::inside(x, cap));
        cut_proofs::lemma_point(cap);
        cut_proofs::lemma_point(-cap);
        lemma_neg(Cut::point(float_mag(t, lo)));
        assert(m.le(Cut::point(cap))) by {
            limits_proofs::lemma_endpoints(x, 0real);
            if !neg {
                assert(x.nonnegative());
                assert(m == x);
                limits_proofs::lemma_endpoints(x, cap);
            } else {
                assert(!x.nonnegative());
                assert(m == x.neg());
                lemma_neg_order(x, cap);
                limits_proofs::lemma_endpoints(x.neg(), cap);
            }
        }
        lemma_add_order(m, Cut::point(cap), Cut::point(float_mag(t, lo)).neg());
        lemma_add_points(cap, -float_mag(t, lo));
        lemma_add_points(float_mag(t, lo), 0real);
        assert(d.le(Cut::point(cap - float_mag(t, lo))));
        limits_proofs::lemma_point_order(cap - float_mag(t, lo), u_r * float_mag(t, lo));
        lemma_mul_points(u_r, float_mag(t, lo));
        lemma_mul_order(Cut::point(float_mag(t, lo)), m, u);
        lemma_mul(Cut::point(float_mag(t, lo)), u);
        lemma_mul(m, u);
        assert(d.le(u.mul(m)));
    }
}

/// Every finite `F32`, `Bf16`, or `F16` code decodes inside `[-max_finite(t), max_finite(t)]`.
pub proof fn lemma_float_finite_bounded(t: Storage, b: int)
    requires
        t.is_acc_float(),
        t.finite(b),
    ensures
        -real_dy(acc_float_max_finite_dy(t)) <= t.decode(b) <= real_dy(acc_float_max_finite_dy(t)),
{
    lemma_float_mag_le_max_step(t, b);
}

/// A real `Cut` bounded in `[-max_finite(t), max_finite(t)]` satisfies `codes::castable(t, x)`.
pub proof fn lemma_float_max_finite_castable(t: Storage, x: Cut)
    requires
        t.is_acc_float(),
        x.wf(),
        !x.below(-real_dy(acc_float_max_finite_dy(t))),
        !x.above(real_dy(acc_float_max_finite_dy(t))),
    ensures
        codes::castable(t, x),
{
    let cap = match t {
        Storage::F32 => two(128) - two(103),
        Storage::Bf16 => two(128) - two(119),
        Storage::F16 => 65520real,
        _ => 0real,
    };
    let m = real_dy(acc_float_max_finite_dy(t));
    value_proofs::lemma_dy_scale(acc_float_max_finite_dy(t));
    reveal(vstd::arithmetic::power::pow);
    match t {
        Storage::F32 => {
            assert(16777215real * two(104) < two(128) - two(103)) by (compute);
        },
        Storage::Bf16 => {
            assert(255real * two(120) < two(128) - two(119)) by (compute);
        },
        Storage::F16 => {
            assert(2047real * two(5) < 65520real) by (compute);
        },
        _ => {},
    }
    assert(m < cap);
    assert(x.below(cap)) by {
        assert(!x.above(m));
    };
    assert(x.above(-cap)) by {
        if !x.above(-cap) {
            assert(-cap < -m);
            assert(x.below(-m));
        }
    };
}

} // verus!
