//! O(1) verified error budget, hardware scalar constant bounds, and shared
//! real/cut/rounding primitives for tiled online and two-pass rescaled-monoid
//! reductions across Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`).
use verikernel_model::hardware::scalar::envelope::shift::drift as shift_drift;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

pub(super) use super::err_rescale::*;

verus! {

/// Unified dyadic error budget for `s_max` keys (`0 < s_max <= 65536`) and
/// `t_max` online tile rescalings (`0 <= t_max <= 64`, `t_max == 0` for
/// two-pass kernels):
/// - `F32` output:  `(7168  + 257 * t_max + 2 * s_max) * 2^-20`
/// - `Bf16` output: `(15361 + 257 * t_max + 2 * s_max) * 2^-20`
pub open spec fn online_budget_dy(s_max: u32, t_max: u32, out_dtype: Storage) -> CoreDy {
    let base: int = match out_dtype {
        Storage::F32 => 7168,
        _ => 15361,
    };
    CoreDy { m: (base + 257 * (t_max as int) + 2 * (s_max as int)) as i128, e: -20i64 }
}

/// F32 pre-narrowing budget (real value): `(7168 + 257 * t_max + 2 * s_max) / 1048576`.
pub open spec fn f32_budget_real(s_max: u32, t_max: u32) -> real {
    (7168real + 257real * (t_max as real) + 2real * (s_max as real)) / 1048576real
}

/// Running residual bound after `t` tile rescalings and `k` accumulated keys.
pub open spec fn err_at_online(t: int, k: int, mv: real) -> real {
    (6real / 1024real + (t as real) / 4096real + (k as real) / 2097152real) * mv + ((t + k) as real)
        / 1048576real
}

/// Construct exact `Samples` from ideal dot products, active flags, and finite F32 V words.
pub open spec fn make_samples(dots: Seq<real>, active: Seq<bool>, v_words: Seq<int>) -> Samples {
    Samples {
        scores: Seq::new(dots.len(), |j: int| scale::ideal(dots[j])),
        active,
        values: Seq::new(v_words.len(), |j: int| Cut::point(Storage::F32.decode(v_words[j]))),
    }
}

/// Executable tolerance check: verifies `0 < s_max <= 65536`, `t_max <= 64`,
/// `out_dtype in {F32, Bf16}`, and `online_budget_dy(s_max, t_max, out_dtype) <= abs_tol`.
pub fn budget_sufficient(s_max: u32, t_max: u32, out_dtype: Storage, abs_tol: CoreDy) -> (ok: bool)
    ensures
        ok ==> 0 < s_max <= 65536 && t_max <= 64 && (out_dtype is Bf16 || out_dtype is F32)
            && real_dy(online_budget_dy(s_max, t_max, out_dtype)) <= real_dy(abs_tol),
{
    if s_max == 0 || s_max > 65536 || t_max > 64 {
        return false;
    }
    let base: i128 = match out_dtype {
        Storage::F32 => 7168i128,
        Storage::Bf16 => 15361i128,
        _ => return false,
    };
    let b = CoreDy { m: base + 257i128 * (t_max as i128) + 2i128 * (s_max as i128), e: -20i64 };
    if !dy_le(b, abs_tol) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(b);
        lemma_dy_to_rat_wf(abs_tol);
        lemma_dy_to_rat_def(b);
        lemma_dy_to_rat_def(abs_tol);
        lemma_rat_compare(dy_to_rat(b), dy_to_rat(abs_tol));
    }
    true
}

pub(super) proof fn lemma_budget_decompose(s_max: u32, t_max: u32, out_dtype: Storage)
    requires
        0 < s_max <= 65536,
        t_max <= 64,
        out_dtype is Bf16 || out_dtype is F32,
    ensures
        out_dtype is F32 ==> f32_budget_real(s_max, t_max) == real_dy(
            online_budget_dy(s_max, t_max, out_dtype),
        ),
        out_dtype is Bf16 ==> f32_budget_real(s_max, t_max) + 1real / 128real + 1real / 1048576real
            == real_dy(online_budget_dy(s_max, t_max, out_dtype)),
        f32_budget_real(s_max, t_max) < 1real / 4real,
{
    let b = online_budget_dy(s_max, t_max, out_dtype);
    lemma_dy_scale(b);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-20) == 1real / 1048576real) by (compute);
}

pub(super) proof fn lemma_f32_overflow_margin()
    ensures
        150000real < two(128) - two(103),
        0real < two(-149),
        two(-149) < 1real / 1000000000000real,
        two(-149) < 1real / 1000000000000000real,
        two(-146) == 8real * two(-149),
        0real < two(-125) < 1real / 1000000000000000real,
        two(-123) == 4real * two(-125),
        two(-126) == Storage::F32.decode(0x0080_0000),
        Storage::F32.finite(0x0080_0000),
        Storage::F32.finite(0x3f80_0000),
        Storage::F32.decode(0x3f80_0000) == 1real,
        Storage::F32.finite(0xc180_0000),
        Storage::F32.decode(0xc180_0000) == -16real,
        Storage::F32.finite(0),
        Storage::F32.decode(0) == 0real,
        Storage::F32.finite(shift_drift::log2_e_word()),
        Storage::F32.decode(shift_drift::log2_e_word()) == 12102203real / 8388608real,
{
    lemma2_to64();
    lemma_scale(103);
    lemma_scale(128);
    lemma_pow2_adds(25, 103);
    lemma_pow2_unfold(25);
    lemma_pow2_adds(25, 25);
    lemma_pow2_pos(103);
    lemma_pow2_strictly_increases(20, 103);
    assert(pow2(25) == 33_554_432);
    assert(pow2(50) == 1_125_899_906_842_624);
    assert(two(128) == (pow2(25) as real) * (pow2(103) as real)) by (nonlinear_arith)
        requires
            two(128) == pow2(128) as real,
            pow2(128) == pow2(25) * pow2(103),
    ;
    assert(two(103) == pow2(103) as real);
    assert(two(128) - two(103) == (pow2(25) as real - 1real) * (pow2(103) as real))
        by (nonlinear_arith)
        requires
            two(128) == (pow2(25) as real) * (pow2(103) as real),
            two(103) == pow2(103) as real,
    ;
    lemma_scale(-149);
    lemma_scale(-146);
    lemma_scale(-125);
    lemma_scale(-123);
    lemma_pow2_adds(3, 146);
    lemma_pow2_adds(2, 123);
    lemma_pow2_pos(146);
    lemma_pow2_pos(123);
    assert(two(-146) == 8real * two(-149)) by (nonlinear_arith)
        requires
            two(-146) == 1real / (pow2(146) as real),
            two(-149) == 1real / (pow2(149) as real),
            pow2(149) == 8 * pow2(146),
            pow2(146) > 0,
    ;
    assert(two(-123) == 4real * two(-125)) by (nonlinear_arith)
        requires
            two(-123) == 1real / (pow2(123) as real),
            two(-125) == 1real / (pow2(125) as real),
            pow2(125) == 4 * pow2(123),
            pow2(123) > 0,
    ;
    lemma_pow2_strictly_increases(50, 125);
    lemma_pow2_strictly_increases(50, 149);
    assert(two(-149) < 1real / 1000000000000000real) by (nonlinear_arith)
        requires
            two(-149) == 1real / (pow2(149) as real),
            pow2(149) > pow2(50),
            pow2(50) == 1_125_899_906_842_624,
    ;
    assert(0real < two(-125) < 1real / 1000000000000000real) by (nonlinear_arith)
        requires
            two(-125) == 1real / (pow2(125) as real),
            pow2(125) > pow2(50),
            pow2(50) == 1_125_899_906_842_624,
    ;
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x0080_0000) && t.decode(0x0080_0000) == two(-126)
        &&& t.finite(0x3f80_0000) && t.decode(0x3f80_0000) == 1real
        &&& t.finite(0xc180_0000) && t.decode(0xc180_0000) == -16real
        &&& t.finite(0) && t.decode(0) == 0real
        &&& t.finite(0x3fb8_aa3b) && t.decode(0x3fb8_aa3b) == 12102203real / 8388608real
    }) by (compute);
}

/// Tight bounds on all Hopper and Blackwell hardware scalar error constants.
pub(super) proof fn lemma_hw_bounds(arch: TargetArch)
    ensures
        ({
            let h = spec_hw_profile(arch);
            &&& 0real <= real_dy(h.ex2_approx_rel) <= 1real / 2097152real
            &&& 0real <= real_dy(h.ex2_approx_abs) <= two(-125)
            &&& 0real <= real_dy(h.rcp_approx_rel) <= 1real / 4194304real
            &&& 0real <= real_dy(h.rcp_approx_abs) <= two(-125)
            &&& real_dy(h.f32_mul_rel) == 1real / 16777216real
            &&& real_dy(h.f32_subnormal_abs) == two(-149)
            &&& real_dy(h.bf16_cast_rel) == 1real / 256real
            &&& real_dy(h.bf16_cast_abs) == two(-134)
            &&& two(-134) < 1real / 1048576real
        }),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    let h = spec_hw_profile(arch);
    lemma_dy_scale(h.ex2_approx_rel);
    lemma_dy_scale(h.ex2_approx_abs);
    lemma_dy_scale(h.rcp_approx_rel);
    lemma_dy_scale(h.rcp_approx_abs);
    lemma_dy_scale(h.f32_mul_rel);
    lemma_dy_scale(h.f32_subnormal_abs);
    lemma_dy_scale(h.bf16_cast_rel);
    lemma_dy_scale(h.bf16_cast_abs);
    lemma_scale(-117);
    lemma_scale(-118);
    lemma_scale(-221);
    lemma_scale(-125);
    lemma_scale(-134);
    lemma_scale(-149);
    lemma_scale(-24);
    lemma_scale(-8);
    lemma_pow2_adds(96, 21);
    lemma_pow2_adds(96, 22);
    lemma_pow2_adds(96, 125);
    lemma_pow2_adds(48, 48);
    lemma_pow2_adds(24, 24);
    lemma_pow2_pos(125);
    lemma_pow2_pos(117);
    lemma_pow2_pos(118);
    lemma_pow2_pos(221);
    lemma_pow2_strictly_increases(20, 134);
    lemma2_to64();
    assert(pow2(20) == 1048576 && pow2(21) == 2097152 && pow2(22) == 4194304 && pow2(24) == 16777216
        && pow2(8) == 256);
    assert(pow2(48) == 16_777_216 * 16_777_216);
    assert(pow2(96) == pow2(48) * pow2(48));
    assert(h.ex2_approx_rel.m == 49_517_613_377_334_232_920_516_198_561 && h.ex2_approx_rel.e
        == -117 && h.ex2_approx_abs.m == 39_614_093_063_051_190_721_323_204_769
        && h.ex2_approx_abs.e == -221 && h.rcp_approx_rel.m
        == 59_421_128_969_248_821_924_656_578_573 && h.rcp_approx_rel.e == -118
        && h.rcp_approx_abs.m == 39_614_088_340_682_737_526_270_590_989 && h.rcp_approx_abs.e
        == -221 && h.f32_mul_rel.m == 1 && h.f32_mul_rel.e == -24 && h.f32_subnormal_abs.m == 1
        && h.f32_subnormal_abs.e == -149 && h.bf16_cast_rel.m == 1 && h.bf16_cast_rel.e == -8
        && h.bf16_cast_abs.m == 1 && h.bf16_cast_abs.e == -134);
    assert(real_dy(h.f32_mul_rel) == 1real / 16777216real && real_dy(h.f32_subnormal_abs) == two(
        -149,
    ) && real_dy(h.bf16_cast_rel) == 1real / 256real && real_dy(h.bf16_cast_abs) == two(-134))
        by (nonlinear_arith)
        requires
            real_dy(h.f32_mul_rel) == 1real * (1real / (pow2(24) as real)),
            pow2(24) == 16777216,
            real_dy(h.f32_subnormal_abs) == 1real * two(-149),
            real_dy(h.bf16_cast_rel) == 1real * (1real / (pow2(8) as real)),
            pow2(8) == 256,
            real_dy(h.bf16_cast_abs) == 1real * two(-134),
    ;
    assert(0real <= real_dy(h.ex2_approx_rel) <= 1real / 2097152real) by (nonlinear_arith)
        requires
            real_dy(h.ex2_approx_rel) == (h.ex2_approx_rel.m as real) * (1real / (pow2(
                117,
            ) as real)),
            pow2(117) == pow2(96) * pow2(21),
            pow2(21) == 2097152,
            pow2(48) == 16_777_216 * 16_777_216,
            pow2(96) == pow2(48) * pow2(48),
            h.ex2_approx_rel.m == 49_517_613_377_334_232_920_516_198_561,
    ;
    assert(0real <= real_dy(h.ex2_approx_abs) <= two(-125)) by (nonlinear_arith)
        requires
            real_dy(h.ex2_approx_abs) == (h.ex2_approx_abs.m as real) * (1real / (pow2(
                221,
            ) as real)),
            two(-125) == 1real / (pow2(125) as real),
            pow2(221) == pow2(96) * pow2(125),
            pow2(125) > 0,
            pow2(48) == 16_777_216 * 16_777_216,
            pow2(96) == pow2(48) * pow2(48),
            h.ex2_approx_abs.m == 39_614_093_063_051_190_721_323_204_769,
    ;
    assert(0real <= real_dy(h.rcp_approx_rel) <= 1real / 4194304real) by (nonlinear_arith)
        requires
            real_dy(h.rcp_approx_rel) == (h.rcp_approx_rel.m as real) * (1real / (pow2(
                118,
            ) as real)),
            pow2(118) == pow2(96) * pow2(22),
            pow2(22) == 4194304,
            pow2(48) == 16_777_216 * 16_777_216,
            pow2(96) == pow2(48) * pow2(48),
            h.rcp_approx_rel.m == 59_421_128_969_248_821_924_656_578_573,
    ;
    assert(0real <= real_dy(h.rcp_approx_abs) <= two(-125)) by (nonlinear_arith)
        requires
            real_dy(h.rcp_approx_abs) == (h.rcp_approx_abs.m as real) * (1real / (pow2(
                221,
            ) as real)),
            two(-125) == 1real / (pow2(125) as real),
            pow2(221) == pow2(96) * pow2(125),
            pow2(125) > 0,
            pow2(48) == 16_777_216 * 16_777_216,
            pow2(96) == pow2(48) * pow2(48),
            h.rcp_approx_abs.m == 39_614_088_340_682_737_526_270_590_989,
    ;
    assert(two(-134) < 1real / 1048576real) by (nonlinear_arith)
        requires
            two(-134) == 1real / (pow2(134) as real),
            pow2(134) > pow2(20),
            pow2(20) == 1048576,
    ;
}

pub(super) proof fn lemma_cut_triangle(a: Cut, b: Cut, c: Cut, b1: Cut, b2: Cut)
    requires
        a.wf() && b.wf() && c.wf() && b1.wf() && b2.wf(),
        a.sub(b).abs().le(b1),
        b.sub(c).abs().le(b2),
    ensures
        a.sub(c).wf(),
        a.sub(c).abs().le(b1.add(b2)),
{
    let x = a.sub(b);
    let y = b.sub(c);
    addition::lemma_sub(a, b);
    addition::lemma_sub(b, c);
    addition::lemma_sub(a, c);
    addition::lemma_neg(b);
    addition::lemma_neg(c);
    addition::lemma_add(x, y);
    addition::lemma_add_assoc(a, b.neg(), b);
    addition::lemma_add_zero(a);
    addition::lemma_add_assoc(a.sub(b), b, c.neg());
    assert(x.add(y) == a.sub(c));
    addition::lemma_neg(x);
    addition::lemma_neg(y);
    addition::lemma_neg_add(x, y);
    ring::quotient::lemma_abs(x);
    ring::quotient::lemma_abs(y);
    lemma_point(0real);
    lemma_order(x, Cut::point(0real));
    lemma_order(x.neg(), Cut::point(0real));
    lemma_order(y, Cut::point(0real));
    lemma_order(y.neg(), Cut::point(0real));
    let u = if x.add(y).nonnegative() {
        x
    } else {
        x.neg()
    };
    let v = if x.add(y).nonnegative() {
        y
    } else {
        y.neg()
    };
    addition::lemma_add_order(u, b1, v);
    addition::lemma_add(b1, v);
    addition::lemma_add_order(v, b2, b1);
    addition::lemma_add(b1, b2);
}

pub(super) proof fn lemma_cut_abs_symmetric(a: Cut, b: Cut)
    requires
        a.wf() && b.wf(),
    ensures
        a.sub(b).abs() == b.sub(a).abs(),
{
    addition::lemma_sub(a, b);
    addition::lemma_sub(b, a);
    addition::lemma_neg(a);
    addition::lemma_neg(b);
    addition::lemma_neg_add(a, b.neg());
    addition::lemma_add(a.neg(), b);
    ring::quotient::lemma_abs(a.sub(b));
}

pub(super) proof fn lemma_cut_mul_abs(a: Cut, b: Cut)
    requires
        a.wf() && b.wf(),
    ensures
        a.mul(b).abs() == a.abs().mul(b.abs()),
{
    let z = Cut::point(0real);
    lemma_point(0real);
    addition::lemma_neg(a);
    addition::lemma_neg(b);
    ring::quotient::lemma_abs(a);
    ring::quotient::lemma_abs(b);
    ring::lemma_mul(a, b);
    ring::lemma_mul_neg(a, b);
    ring::lemma_mul_neg(b, a);
    ring::lemma_mul_neg(a.neg(), b);
    addition::lemma_neg(a.mul(b));
    ring::quotient::lemma_abs(a.mul(b));
    let pa = if a.nonnegative() {
        a
    } else {
        a.neg()
    };
    let pb = if b.nonnegative() {
        b
    } else {
        b.neg()
    };
    ring::lemma_mul(pa, pb);
    assert(pa.mul(pb).nonnegative()) by {
        ring::lemma_mul_zero(pb);
        ring::lemma_mul_order(z, pa, pb);
    }
    if a.nonnegative() && b.nonnegative() {
        assert(a.mul(b) == pa.mul(pb));
    } else if a.nonnegative() && !b.nonnegative() {
        assert(a.mul(b).neg() == pa.mul(pb));
    } else if !a.nonnegative() && b.nonnegative() {
        assert(a.mul(b).neg() == pa.mul(pb));
    } else {
        assert(a.mul(b) == pa.mul(pb));
    }
}

pub(super) proof fn lemma_cut_add_abs(x: Cut, y: Cut, bx: Cut, by_: Cut)
    requires
        x.wf() && y.wf() && bx.wf() && by_.wf(),
        x.abs().le(bx),
        y.abs().le(by_),
    ensures
        x.add(y).wf(),
        x.add(y).abs().le(bx.add(by_)),
{
    addition::lemma_add(x, y);
    addition::lemma_neg(x);
    addition::lemma_neg(y);
    addition::lemma_neg_add(x, y);
    ring::quotient::lemma_abs(x);
    ring::quotient::lemma_abs(y);
    lemma_point(0real);
    lemma_order(x, Cut::point(0real));
    lemma_order(x.neg(), Cut::point(0real));
    lemma_order(y, Cut::point(0real));
    lemma_order(y.neg(), Cut::point(0real));
    let u = if x.add(y).nonnegative() {
        x
    } else {
        x.neg()
    };
    let v = if x.add(y).nonnegative() {
        y
    } else {
        y.neg()
    };
    addition::lemma_add_order(u, bx, v);
    addition::lemma_add(bx, v);
    addition::lemma_add_order(v, by_, bx);
    addition::lemma_add(bx, by_);
}

pub(super) proof fn lemma_cut_rearrange4(a: Cut, b: Cut, c: Cut, d: Cut)
    requires
        a.wf() && b.wf() && c.wf() && d.wf(),
    ensures
        a.add(b).add(c.add(d)) == a.add(c).add(b.add(d)),
{
    addition::lemma_add(a, b);
    addition::lemma_add(c, d);
    addition::lemma_add(a, c);
    addition::lemma_add(b, d);
    addition::lemma_add(b, c);
    addition::lemma_add_assoc(a, b, c.add(d));
    addition::lemma_add_assoc(b, c, d);
    addition::lemma_add_assoc(c, b, d);
    addition::lemma_add_assoc(a, c, b.add(d));
}

pub(super) proof fn lemma_add_monotone(arch: TargetArch, a: int, b: int, y: int)
    requires
        Storage::F32.finite(a) && Storage::F32.finite(b),
        Storage::F32.decode(a) >= 0real && Storage::F32.decode(b) >= 0real,
        add_rn_f32(arch, a, b).allows(y),
    ensures
        Storage::F32.finite(y),
        Storage::F32.decode(y) >= Storage::F32.decode(a),
        Storage::F32.decode(y) >= Storage::F32.decode(b),
{
    let t = Storage::F32;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    let x = rat_add(binary_value(t, a), binary_value(t, b));
    lemma_rat_add(binary_value(t, a), binary_value(t, b));
    lemma_layout(y);
    lemma_rn_cell_nearest(y, a, x, a >= t.sign_bit() && b >= t.sign_bit());
    lemma_rn_cell_nearest(y, b, x, a >= t.sign_bit() && b >= t.sign_bit());
    lemma_distance(y, x);
    lemma_distance(a, x);
    lemma_distance(b, x);
}

pub(super) proof fn lemma_zero_term_exact(arch: TargetArch, v: int, num: int, mass: int)
    requires
        Storage::F32.finite(v) && Storage::F32.finite(num) && Storage::F32.finite(mass),
    ensures
        exists|n2: int| #[trigger] fma_rn_f32(arch, 0, v, num).allows(n2),
        exists|m2: int| #[trigger] add_rn_f32(arch, mass, 0).allows(m2),
        forall|n2: int| #[trigger]
            fma_rn_f32(arch, 0, v, num).allows(n2) ==> Storage::F32.finite(n2)
                && Storage::F32.decode(n2) == Storage::F32.decode(num),
        forall|m2: int| #[trigger]
            add_rn_f32(arch, mass, 0).allows(m2) ==> Storage::F32.finite(m2) && Storage::F32.decode(
                m2,
            ) == Storage::F32.decode(mass),
{
    let t = Storage::F32;
    lemma_f32_overflow_margin();
    lemma_f32_range(num);
    lemma_f32_range(mass);
    assert(two(104) > two(103)) by {
        lemma_scale(103);
        lemma_scale(104);
        lemma_pow2_unfold(104);
        lemma_pow2_pos(103);
    }
    let n_w = crate::model_proofs::hardware_rounding::rounding::lemma_fma_singleton(
        arch,
        0,
        v,
        num,
    );
    let m_w = crate::model_proofs::hardware_rounding::binary::lemma_add_singleton(arch, mass, 0);
    assert(fma_rn_f32(arch, 0, v, num).allows(n_w));
    assert(add_rn_f32(arch, mass, 0).allows(m_w));
    assert forall|n2: int| #[trigger] fma_rn_f32(arch, 0, v, num).allows(n2) implies t.finite(n2)
        && t.decode(n2) == t.decode(num) by {
        assert(n2 == n_w);
        crate::model_proofs::hardware_rounding::rounding::lemma_fma_nearest(
            arch,
            0,
            v,
            num,
            n2,
            num,
        );
    }
    assert forall|m2: int| #[trigger] add_rn_f32(arch, mass, 0).allows(m2) implies t.finite(m2)
        && t.decode(m2) == t.decode(mass) by {
        assert(m2 == m_w);
        lemma_binary_value(t, mass);
        lemma_binary_value(t, 0);
        let x = rat_add(binary_value(t, mass), binary_value(t, 0));
        lemma_rat_add(binary_value(t, mass), binary_value(t, 0));
        lemma_rn_cell_nearest(m2, mass, x, mass >= t.sign_bit() && 0 >= t.sign_bit());
        lemma_distance(m2, x);
        lemma_distance(mass, x);
    }
}

pub(super) proof fn lemma_normal_positive_word(w: int)
    requires
        Storage::F32.finite(w),
        Storage::F32.decode(w) >= 1real,
    ensures
        0x0080_0000 <= w <= 0x7f7f_ffff,
{
    let t = Storage::F32;
    lemma_layout(w);
    lemma_significand(w);
    lemma_f32_overflow_margin();
    assert(w < t.sign_bit());
    if w < 0x0080_0000 {
        lemma_f32_magnitude_order(w, 0x0080_0000);
        assert(0real < two(-126) < 1real) by {
            lemma_scale(-126);
            lemma_pow2_strictly_increases(0, 126);
            lemma2_to64();
            assert(two(-126) < 1real) by (nonlinear_arith)
                requires
                    two(-126) == 1real / (pow2(126) as real),
                    pow2(126) > 1,
            ;
        }
        assert(false);
    }
}

} // verus!
