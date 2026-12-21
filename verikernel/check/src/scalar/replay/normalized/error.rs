//! Self-contained numerical error & non-faulting proof for two-pass shifted
//! exponential weighted-sum kernels (`max` pass + `ex2`/`fma`/`add` pass +
//! `rcp`/`mul`/`bf16` epilogue). Uses only the kept core hardware and VeriMath
//! theorems (no dependency on single-kernel residual towers).
use crate::model_proofs::hardware_envelope::normalization::*;
use crate::model_proofs::hardware_envelope::weight_precision::*;
use verikernel_model::hardware::scalar::envelope::{
    normalization::*,
    shift::{drift, *},
    *,
};
use verikernel_model::hardware::scalar::ex2;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::rounding;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::analysis::variation::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::analysis::exponential::weighted::{residual, *};
use verimath_model::analysis::{addition, exponential, limits, logarithm, positive, ring, *};
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Conservative dyadic error budget for `time` keys (`0 < time <= 65536`),
/// covering scaled dot-product, shift/log2(e) drift, `ex2.approx.ftz`,
/// Pass 2 F32 `fma.rn` + `add.rn` accumulation, `rcp.approx.ftz` + `mul.rn`,
/// and final `cvt.rn.bf16.f32`.
/// Value: `(15361 + 2 * time) * 2^-20` (`~= 0.0154` at `time = 384`).
pub(super) open spec fn budget_dy(time: u32) -> CoreDy {
    CoreDy { m: (15361 + 2 * (time as int)) as i128, e: -20i64 }
}

pub(super) open spec fn f32_budget_real(time: u32) -> real {
    6real / 1024real + (time as real) / 524288real + 1real / 1024real
}

pub(super) open spec fn err_at(k: int, mv: real) -> real {
    (6real / 1024real + (k as real) / 2097152real) * mv + (k as real) / 1048576real
}

pub(super) open spec fn make_shift(arch: TargetArch, scores: Seq<int>, active: Seq<bool>) -> Shift {
    Shift { arch, scores, active, sentinel: 0xc180_0000, scale: drift::log2_e_word() }
}

pub(super) open spec fn make_samples(
    dots: Seq<real>,
    active: Seq<bool>,
    v_words: Seq<int>,
) -> Samples {
    Samples {
        scores: Seq::new(dots.len(), |j: int| scale::ideal(dots[j])),
        active,
        values: Seq::new(v_words.len(), |j: int| Cut::point(Storage::F32.decode(v_words[j]))),
    }
}

/// Executable check that `0 < time <= 65536` and `budget_dy(time) <= abs_tol`.
pub(super) fn budget_sufficient(time: u32, abs_tol: CoreDy) -> (ok: bool)
    ensures
        ok ==> 0 < time <= 65536 && real_dy(budget_dy(time)) <= real_dy(abs_tol),
{
    if time == 0 || time > 65536 {
        return false;
    }
    let b = CoreDy { m: 15361i128 + 2i128 * (time as i128), e: -20i64 };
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

proof fn lemma_budget_decompose(time: u32)
    requires
        0 < time <= 65536,
    ensures
        f32_budget_real(time) + 1real / 128real + 1real / 1048576real == real_dy(budget_dy(time)),
        f32_budget_real(time) < 1real / 4real,
{
    let b = budget_dy(time);
    lemma_dy_scale(b);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-20) == 1real / 1048576real) by (compute);
    assert(real_dy(b) == (15361real + 2real * (time as real)) * (1real / 1048576real));
}

proof fn lemma_f32_overflow_margin()
    ensures
        150000real < two(128) - two(103),
        0real < two(-149),
        two(-149) < 1real / 1000000000000real,
        two(-147) == 4real * two(-149),
        0real < two(-125) < 1real / 1000000000000000real,
        two(-126) == Storage::F32.decode(0x0080_0000),
        Storage::F32.finite(0x0080_0000),
        Storage::F32.finite(0x3f80_0000),
        Storage::F32.decode(0x3f80_0000) == 1real,
        Storage::F32.finite(0),
        Storage::F32.decode(0) == 0real,
{
    lemma2_to64();
    lemma_scale(103);
    lemma_scale(128);
    lemma_pow2_adds(24, 104);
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
    lemma_scale(-147);
    lemma_scale(-125);
    lemma_pow2_adds(2, 147);
    lemma_pow2_pos(147);
    assert(two(-147) == 4real * two(-149)) by (nonlinear_arith)
        requires
            two(-147) == 1real / (pow2(147) as real),
            two(-149) == 1real / (pow2(149) as real),
            pow2(149) == 4 * pow2(147),
            pow2(147) > 0,
    ;
    lemma_pow2_strictly_increases(50, 125);
    lemma_pow2_strictly_increases(50, 149);
    assert(two(-149) < 1real / 1000000000000real) by (nonlinear_arith)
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
    assert(Storage::F32.finite(0x0080_0000) && Storage::F32.decode(0x0080_0000) == two(-126)
        && Storage::F32.finite(0x3f80_0000) && Storage::F32.decode(0x3f80_0000) == 1real
        && Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

/// Prove that the two-pass shifted-exp `Shift` configuration is `ready(32real)`.
pub(super) proof fn lemma_shift_ready(
    arch: TargetArch,
    active: Seq<bool>,
    dots: Seq<real>,
    scores: Seq<int>,
)
    requires
        scores.len() > 0,
        active.len() == scores.len(),
        dots.len() == scores.len(),
        exists|j: int| 0 <= j < active.len() && active[j],
        forall|j: int| 0 <= j < scores.len() ==> #[trigger] scale::scaled(dots[j], scores[j]),
    ensures
        make_shift(arch, scores, active).ready(32real),
{
    let sh = make_shift(arch, scores, active);
    lemma_f32_overflow_margin();
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xc180_0000)
        &&& t.decode(0xc180_0000) == -16real
        &&& t.finite(0x3fb8_aa3b)
        &&& t.decode(0x3fb8_aa3b) == 12102203real / 8388608real
    }) by (compute);
    assert forall|j: int| 0 <= j < scores.len() implies Storage::F32.finite(#[trigger] scores[j])
        && (active[j] ==> -16real <= Storage::F32.decode(scores[j]) <= 16real) by {
        assert(scale::scaled(dots[j], scores[j]));
    }
    assert(2real * 32real * (12102203real / 8388608real) < 150000real);
    assert(Storage::F32.castable(32real));
    assert(Storage::F32.castable(2real * 32real * Storage::F32.decode(0x3fb8_aa3b)));
    assert(sh.ready(32real));
}

proof fn lemma_cut_triangle(a: Cut, b: Cut, c: Cut, b1: Cut, b2: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
        b1.wf(),
        b2.wf(),
        a.sub(b).abs().le(b1),
        b.sub(c).abs().le(b2),
    ensures
        a.sub(c).wf(),
        a.sub(c).abs().le(b1.add(b2)),
{
    let x = a.sub(b);
    let y = b.sub(c);
    verimath_check::model_proofs::analysis::addition::lemma_sub(a, b);
    verimath_check::model_proofs::analysis::addition::lemma_sub(b, c);
    verimath_check::model_proofs::analysis::addition::lemma_sub(a, c);
    verimath_check::model_proofs::analysis::addition::lemma_neg(b);
    verimath_check::model_proofs::analysis::addition::lemma_neg(c);
    verimath_check::model_proofs::analysis::addition::lemma_add(x, y);
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(a, b.neg(), b);
    verimath_check::model_proofs::analysis::addition::lemma_add_zero(a);
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(a.sub(b), b, c.neg());
    assert(x.add(y) == a.sub(c));
    verimath_check::model_proofs::analysis::addition::lemma_neg(x);
    verimath_check::model_proofs::analysis::addition::lemma_neg(y);
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(x, y);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(x);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(y);
    verimath_check::model_proofs::analysis::lemma_point(0real);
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
    verimath_check::model_proofs::analysis::addition::lemma_add_order(u, b1, v);
    verimath_check::model_proofs::analysis::addition::lemma_add(b1, v);
    verimath_check::model_proofs::analysis::addition::lemma_add_order(v, b2, b1);
    verimath_check::model_proofs::analysis::addition::lemma_add(b1, b2);
}

proof fn lemma_cut_abs_symmetric(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.sub(b).abs() == b.sub(a).abs(),
{
    verimath_check::model_proofs::analysis::addition::lemma_sub(a, b);
    verimath_check::model_proofs::analysis::addition::lemma_sub(b, a);
    verimath_check::model_proofs::analysis::addition::lemma_neg(a);
    verimath_check::model_proofs::analysis::addition::lemma_neg(b);
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(a, b.neg());
    verimath_check::model_proofs::analysis::addition::lemma_add(a.neg(), b);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(a.sub(b));
}

/// Bound the distance between an issued active weight `w` and the exact
/// shifted exponential `exp(ideal(dots[j]) - M)`.
pub(super) proof fn lemma_weight_error(arch: TargetArch, sh: Shift, dots: Seq<real>, j: int, w: int)
    requires
        sh.ready(32real),
        sh.scale == drift::log2_e_word(),
        sh.arch == arch,
        dots.len() == sh.scores.len(),
        0 <= j < sh.scores.len(),
        sh.active[j],
        scale::scaled(dots[j], sh.scores[j]),
        ex2_approx_ftz_f32(arch, sh.argument(j)).allows(w),
    ensures
        Storage::F32.finite(w),
        0real <= Storage::F32.decode(w) <= 129real / 128real,
        flushed(sh.argument(j)).num == 0 ==> w == 0x3f80_0000 && Storage::F32.decode(w) == 1real,
        ({
            let t = Storage::F32;
            let m = Cut::point(t.decode(sh.maximum()));
            let e = scale::ideal(dots[j]).sub(m).exp();
            let wv = t.decode(w);
            &&& e.wf()
            &&& e.above(0real)
            &&& Cut::point(wv).sub(e).abs().le(
                Cut::point((3real / 1024real) * wv + 1real / 4194304real),
            )
        }),
{
    let t = Storage::F32;
    crate::model_proofs::hardware_envelope::shift::lemma_shift(sh, 32real);
    assert(sh.shifted(j));
    let a = sh.argument(j);
    let fl = flushed(a);
    lemma_f32_overflow_margin();
    assert(fl.num <= 0) by {
        lemma_layout(a);
        if a % t.sign_bit() >= 0x0080_0000 {
            lemma_binary_value(t, a);
            assert(rat_real(fl) == t.decode(a) <= 0real);
            assert(fl.den > 0);
            assert(fl.num <= 0) by (nonlinear_arith)
                requires
                    (fl.num as real) / (fl.den as real) <= 0real,
                    fl.den > 0,
            ;
        }
    }
    lemma_precision(arch, a, w);
    crate::model_proofs::hardware_envelope::drift::lemma_drift(sh, j);
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(fl);

    let mv = t.decode(sh.maximum());
    let sv = t.decode(sh.scores[j]);
    let wv = t.decode(w);
    let d = sv - mv;
    let m_cut = Cut::point(mv);
    let s_ideal = scale::ideal(dots[j]);
    let x_exact = s_ideal.sub(m_cut);
    let z = Cut::point(rat_real(fl)).mul(Cut::point(2real).log());

    verimath_check::model_proofs::analysis::lemma_point(mv);
    verimath_check::model_proofs::analysis::lemma_point(sv);
    verimath_check::model_proofs::analysis::lemma_point(d);
    verimath_check::model_proofs::analysis::lemma_point(-d);
    verimath_check::model_proofs::analysis::lemma_point(wv);
    verimath_check::model_proofs::analysis::lemma_point(1real / 4096real);
    verimath_check::model_proofs::analysis::lemma_point(1real / 2048real);
    verimath_check::model_proofs::analysis::addition::lemma_sub(s_ideal, m_cut);
    verimath_check::model_proofs::analysis::addition::lemma_sub(s_ideal, Cut::point(sv));
    verimath_check::model_proofs::analysis::addition::lemma_sub(x_exact, Cut::point(d));
    verimath_check::model_proofs::analysis::addition::lemma_add_points(mv, 0real);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(sv, 0real);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(d, 0real);
    verimath_check::model_proofs::analysis::addition::lemma_neg(Cut::point(sv));
    verimath_check::model_proofs::analysis::addition::lemma_neg(m_cut);
    verimath_check::model_proofs::analysis::addition::lemma_neg(Cut::point(d));
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
        s_ideal,
        m_cut.neg(),
        Cut::point(d).neg(),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_points(-mv, -d);
    assert(x_exact.sub(Cut::point(d)) == s_ideal.sub(Cut::point(sv)));

    // |s_ideal - sv| <= 1/4096
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(s_ideal, sv - 1real / 4096real);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(s_ideal, sv + 1real / 4096real);
    verimath_check::model_proofs::analysis::lemma_point(sv - 1real / 4096real);
    verimath_check::model_proofs::analysis::lemma_point(sv + 1real / 4096real);
    verimath_check::model_proofs::analysis::lemma_point(-1real / 4096real);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(-1real / 4096real, sv);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(1real / 4096real, sv);
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        Cut::point(-1real / 4096real),
        s_ideal.sub(Cut::point(sv)),
        Cut::point(sv),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        s_ideal.sub(Cut::point(sv)),
        Cut::point(1real / 4096real),
        Cut::point(sv),
    );
    verimath_check::model_proofs::analysis::addition::lemma_neg(s_ideal.sub(Cut::point(sv)));
    verimath_check::model_proofs::analysis::addition::lemma_neg_order(
        s_ideal.sub(Cut::point(sv)),
        1real / 4096real,
    );
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(
        s_ideal.sub(Cut::point(sv)),
        -1real / 4096real,
    );
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(
        s_ideal.sub(Cut::point(sv)).neg(),
        1real / 4096real,
    );
    assert(x_exact.sub(Cut::point(d)).abs().le(Cut::point(1real / 4096real)));

    // |z - d| <= 1/4096
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(z, d - 1real / 4096real);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(z, d + 1real / 4096real);
    verimath_check::model_proofs::analysis::lemma_point(d - 1real / 4096real);
    verimath_check::model_proofs::analysis::lemma_point(d + 1real / 4096real);
    verimath_check::model_proofs::analysis::addition::lemma_sub(z, Cut::point(d));
    verimath_check::model_proofs::analysis::addition::lemma_add_points(-1real / 4096real, d);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(1real / 4096real, d);
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        Cut::point(-1real / 4096real),
        z.sub(Cut::point(d)),
        Cut::point(d),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        z.sub(Cut::point(d)),
        Cut::point(1real / 4096real),
        Cut::point(d),
    );
    verimath_check::model_proofs::analysis::addition::lemma_neg(z.sub(Cut::point(d)));
    verimath_check::model_proofs::analysis::addition::lemma_neg_order(
        z.sub(Cut::point(d)),
        1real / 4096real,
    );
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(
        z.sub(Cut::point(d)),
        -1real / 4096real,
    );
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(
        z.sub(Cut::point(d)).neg(),
        1real / 4096real,
    );
    assert(z.sub(Cut::point(d)).abs().le(Cut::point(1real / 4096real)));

    lemma_cut_abs_symmetric(x_exact, Cut::point(d));
    lemma_cut_triangle(
        z,
        Cut::point(d),
        x_exact,
        Cut::point(1real / 4096real),
        Cut::point(1real / 4096real),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_points(
        1real / 4096real,
        1real / 4096real,
    );
    assert(z.sub(x_exact).abs().le(Cut::point(1real / 2048real)));

    lemma_exp_variation(z, x_exact);
    // Combine |w - z.exp()| <= wv/1024 + 1/8388608 and |z.exp() - e| <= z.exp()/1024.
    let p_err = wv / 1024real + 1real / 8388608real;
    let ze = z.exp();
    assert(ze == ex2::ideal(fl));
    verimath_check::model_proofs::analysis::lemma_point(0real);
    verimath_check::model_proofs::analysis::lemma_point(p_err);
    verimath_check::model_proofs::analysis::lemma_point(wv + p_err);
    verimath_check::model_proofs::analysis::lemma_point(1real / 1024real);
    verimath_check::model_proofs::analysis::addition::lemma_sub(ze, Cut::point(wv));
    verimath_check::model_proofs::analysis::quotient::lemma_abs(ze.sub(Cut::point(wv)));
    lemma_order(ze.sub(Cut::point(wv)), Cut::point(0real));
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        ze.sub(Cut::point(wv)),
        Cut::point(p_err),
        Cut::point(wv),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_points(p_err, wv);
    assert(ze.le(Cut::point(wv + p_err)));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, 1real / 1024real);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(
        ze,
        Cut::point(wv + p_err),
        Cut::point(1real / 1024real),
    );
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(wv + p_err, 1real / 1024real);
    assert(ze.sub(x_exact.exp()).abs().le(Cut::point((wv + p_err) * (1real / 1024real))));

    lemma_cut_abs_symmetric(ze, Cut::point(wv));
    verimath_check::model_proofs::analysis::lemma_point((wv + p_err) * (1real / 1024real));
    lemma_cut_triangle(
        Cut::point(wv),
        ze,
        x_exact.exp(),
        Cut::point(p_err),
        Cut::point((wv + p_err) * (1real / 1024real)),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_points(
        p_err,
        (wv + p_err) * (1real / 1024real),
    );
    let total = (3real / 1024real) * wv + 1real / 4194304real;
    verimath_check::model_proofs::analysis::lemma_point(total);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(
        p_err + (wv + p_err) * (1real / 1024real),
        total,
    );
}

/// Nonnegative RN addition is monotone in both operands.
proof fn lemma_add_monotone(arch: TargetArch, a: int, b: int, y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.decode(a) >= 0real,
        Storage::F32.decode(b) >= 0real,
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

/// Adding zero or FMA with zero factor preserves the decoded real value exactly.
proof fn lemma_zero_term_exact(arch: TargetArch, v: int, num: int, mass: int)
    requires
        Storage::F32.finite(v),
        Storage::F32.finite(num),
        Storage::F32.finite(mass),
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
    assert(Storage::F32.castable(t.decode(num)) && Storage::F32.castable(t.decode(mass)));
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

/// Inductive Pass 2 accumulator invariant after `k` steps (`0 <= k <= time`).
pub(super) open spec fn acc_inv(
    arch: TargetArch,
    time: u32,
    xs: Samples,
    sh: Shift,
    k_star: int,
    k: int,
    num: int,
    mass: int,
) -> bool {
    let t = Storage::F32;
    let m = Cut::point(t.decode(sh.maximum()));
    let exact0 = xs.fold(0, time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let pk = xs.fold(0, k, m);
    let nv = t.decode(num);
    let mv = t.decode(mass);
    let rk = Cut::point(nv).sub(pk.numerator).sub(y.mul(Cut::point(mv).sub(pk.mass)));
    &&& t.finite(num)
    &&& t.finite(mass)
    &&& 0real <= mv <= 2real * (k as real)
    &&& k > k_star ==> mv >= 1real
    &&& abs(nv) <= (1real + (k as real) / 2097152real) * mv + (k as real) * two(-147)
    &&& rk.wf()
    &&& rk.abs().le(Cut::point(err_at(k, mv)))
}

/// Base case of `acc_inv` at `k = 0`, `num = 0`, `mass = 0`.
pub(super) proof fn lemma_acc_init(
    arch: TargetArch,
    time: u32,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    k_star: int,
)
    requires
        0 < time <= 65536,
        dots.len() == time && scores.len() == time && active.len() == time && v_words.len() == time,
        0 <= k_star < time && active[k_star],
        forall|j: int| 0 <= j < time ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < time ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
    ensures
        acc_inv(
            arch,
            time,
            make_samples(dots, active, v_words),
            make_shift(arch, scores, active),
            k_star,
            0,
            0,
            0,
        ),
{
    lemma_f32_overflow_margin();
    let xs = make_samples(dots, active, v_words);
    let sh = make_shift(arch, scores, active);
    lemma_shift_ready(arch, active, dots, scores);
    crate::model_proofs::hardware_envelope::shift::lemma_maximum(sh);
    let zero = Cut::point(0real);
    verimath_check::model_proofs::analysis::lemma_point(0real);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            verimath_check::model_proofs::analysis::lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, time as int)) by {
        assert(active[k_star]);
    }
    lemma_normalized(xs, 0, time as int, zero);
    let y = xs.fold(0, time as int, zero).numerator.div(xs.fold(0, time as int, zero).mass);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(0real, 0real);
    verimath_check::model_proofs::analysis::addition::lemma_neg(zero);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(0real, -0real);
    verimath_check::model_proofs::analysis::ring::lemma_mul_zero(y);
    verimath_check::model_proofs::analysis::quotient::lemma_abs_point(0real);
    assert(zero.sub(zero) == zero);
    assert(y.mul(zero) == zero);
    assert(zero.sub(y.mul(zero)) == zero);
}

proof fn lemma_cut_mul_abs(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.mul(b).abs() == a.abs().mul(b.abs()),
{
    let z = Cut::point(0real);
    lemma_point(0real);
    verimath_check::model_proofs::analysis::addition::lemma_neg(a);
    verimath_check::model_proofs::analysis::addition::lemma_neg(b);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(a);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(b);
    verimath_check::model_proofs::analysis::ring::lemma_mul(a, b);
    verimath_check::model_proofs::analysis::ring::lemma_mul_neg(a, b);
    verimath_check::model_proofs::analysis::ring::lemma_mul_neg(b, a);
    verimath_check::model_proofs::analysis::ring::lemma_mul_neg(a.neg(), b);
    verimath_check::model_proofs::analysis::addition::lemma_neg(a.mul(b));
    verimath_check::model_proofs::analysis::quotient::lemma_abs(a.mul(b));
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
    assert(a.abs() == pa && b.abs() == pb);
    assert(pa.nonnegative() && pb.nonnegative());
    verimath_check::model_proofs::analysis::ring::lemma_mul(pa, pb);
    assert(pa.mul(pb).nonnegative()) by {
        verimath_check::model_proofs::analysis::ring::lemma_mul_zero(pb);
        verimath_check::model_proofs::analysis::ring::lemma_mul_order(z, pa, pb);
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

proof fn lemma_cut_add_abs(x: Cut, y: Cut, bx: Cut, by_: Cut)
    requires
        x.wf(),
        y.wf(),
        bx.wf(),
        by_.wf(),
        x.abs().le(bx),
        y.abs().le(by_),
    ensures
        x.add(y).wf(),
        x.add(y).abs().le(bx.add(by_)),
{
    verimath_check::model_proofs::analysis::addition::lemma_add(x, y);
    verimath_check::model_proofs::analysis::addition::lemma_neg(x);
    verimath_check::model_proofs::analysis::addition::lemma_neg(y);
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(x, y);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(x);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(y);
    verimath_check::model_proofs::analysis::lemma_point(0real);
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
    verimath_check::model_proofs::analysis::addition::lemma_add_order(u, bx, v);
    verimath_check::model_proofs::analysis::addition::lemma_add(bx, v);
    verimath_check::model_proofs::analysis::addition::lemma_add_order(v, by_, bx);
    verimath_check::model_proofs::analysis::addition::lemma_add(bx, by_);
}

proof fn lemma_cut_rearrange4(a: Cut, b: Cut, c: Cut, d: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
        d.wf(),
    ensures
        a.add(b).add(c.add(d)) == a.add(c).add(b.add(d)),
{
    verimath_check::model_proofs::analysis::addition::lemma_add(a, b);
    verimath_check::model_proofs::analysis::addition::lemma_add(c, d);
    verimath_check::model_proofs::analysis::addition::lemma_add(a, c);
    verimath_check::model_proofs::analysis::addition::lemma_add(b, d);
    verimath_check::model_proofs::analysis::addition::lemma_add(b, c);
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(a, b, c.add(d));
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(b, c, d);
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(c, b, d);
    verimath_check::model_proofs::analysis::addition::lemma_add_assoc(a, c, b.add(d));
}

proof fn lemma_residual_algebra_step(
    y: Cut,
    nv: real,
    mv: real,
    nv2: real,
    mv2: real,
    p_num: Cut,
    p_mass: Cut,
    e: Cut,
    v: real,
    w: real,
    dn: real,
    dm: real,
    prev_bound: real,
    w_err: real,
)
    requires
        y.wf(),
        y.abs().le(Cut::point(1real)),
        p_num.wf(),
        p_mass.wf(),
        e.wf(),
        abs(v) <= 1real,
        nv2 == w * v + nv + dn,
        mv2 == mv + w + dm,
        prev_bound >= 0real,
        w_err >= 0real,
        Cut::point(nv).sub(p_num).sub(y.mul(Cut::point(mv).sub(p_mass))).abs().le(
            Cut::point(prev_bound),
        ),
        Cut::point(w).sub(e).abs().le(Cut::point(w_err)),
    ensures
        ({
            let next_num = p_num.add(e.mul(Cut::point(v)));
            let next_mass = p_mass.add(e);
            let rk2 = Cut::point(nv2).sub(next_num).sub(y.mul(Cut::point(mv2).sub(next_mass)));
            &&& rk2.wf()
            &&& rk2.abs().le(Cut::point(prev_bound + 2real * w_err + abs(dn) + abs(dm)))
        }),
{
    let cv = Cut::point(v);
    let cw = Cut::point(w);
    let cdn = Cut::point(dn);
    let cdm = Cut::point(dm);
    let cnv = Cut::point(nv);
    let cmv = Cut::point(mv);
    let cnv2 = Cut::point(nv2);
    let cmv2 = Cut::point(mv2);
    verimath_check::model_proofs::analysis::lemma_point(v);
    verimath_check::model_proofs::analysis::lemma_point(w);
    verimath_check::model_proofs::analysis::lemma_point(dn);
    verimath_check::model_proofs::analysis::lemma_point(dm);
    verimath_check::model_proofs::analysis::lemma_point(nv);
    verimath_check::model_proofs::analysis::lemma_point(mv);
    verimath_check::model_proofs::analysis::lemma_point(nv2);
    verimath_check::model_proofs::analysis::lemma_point(mv2);
    verimath_check::model_proofs::analysis::lemma_point(1real);
    verimath_check::model_proofs::analysis::lemma_point(2real);

    let rk = cnv.sub(p_num).sub(y.mul(cmv.sub(p_mass)));
    let dw = cw.sub(e);
    let diff_vy = cv.sub(y);
    let t1 = dw.mul(diff_vy);
    let t2 = cdn.sub(y.mul(cdm));

    verimath_check::model_proofs::analysis::addition::lemma_sub(cnv, p_num);
    verimath_check::model_proofs::analysis::addition::lemma_sub(cmv, p_mass);
    verimath_check::model_proofs::analysis::ring::lemma_mul(y, cmv.sub(p_mass));
    verimath_check::model_proofs::analysis::addition::lemma_sub(
        cnv.sub(p_num),
        y.mul(cmv.sub(p_mass)),
    );
    verimath_check::model_proofs::analysis::addition::lemma_sub(cw, e);
    verimath_check::model_proofs::analysis::addition::lemma_sub(cv, y);
    verimath_check::model_proofs::analysis::ring::lemma_mul(dw, diff_vy);
    verimath_check::model_proofs::analysis::ring::lemma_mul(y, cdm);
    verimath_check::model_proofs::analysis::addition::lemma_sub(cdn, y.mul(cdm));

    let next_num = p_num.add(e.mul(cv));
    let next_mass = p_mass.add(e);
    verimath_check::model_proofs::analysis::ring::lemma_mul(e, cv);
    verimath_check::model_proofs::analysis::addition::lemma_add(p_num, e.mul(cv));
    verimath_check::model_proofs::analysis::addition::lemma_add(p_mass, e);
    verimath_check::model_proofs::analysis::addition::lemma_sub(cnv2, next_num);
    verimath_check::model_proofs::analysis::addition::lemma_sub(cmv2, next_mass);
    verimath_check::model_proofs::analysis::ring::lemma_mul(y, cmv2.sub(next_mass));
    let rk2 = cnv2.sub(next_num).sub(y.mul(cmv2.sub(next_mass)));
    verimath_check::model_proofs::analysis::addition::lemma_sub(
        cnv2.sub(next_num),
        y.mul(cmv2.sub(next_mass)),
    );

    // Prove rk2 == rk.add(t1.add(t2)) by expanding the two sides into the same ring sum.
    let a_num = cnv.sub(p_num);
    let a_mass = cmv.sub(p_mass);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(w, v);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(w * v, nv);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(w * v + nv, dn);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(mv, w);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(mv + w, dm);
    verimath_check::model_proofs::analysis::addition::lemma_neg(e);
    verimath_check::model_proofs::analysis::addition::lemma_neg(p_mass);
    verimath_check::model_proofs::analysis::addition::lemma_neg(p_num);
    verimath_check::model_proofs::analysis::addition::lemma_neg(e.mul(cv));
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(p_num, e.mul(cv));
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(p_mass, e);
    verimath_check::model_proofs::analysis::ring::lemma_mul_neg(cv, e);
    verimath_check::model_proofs::analysis::ring::lemma_mul(cv, dw);
    verimath_check::model_proofs::analysis::ring::lemma_mul(cv, cw);
    verimath_check::model_proofs::analysis::ring::lemma_mul(cv, e);
    verimath_check::model_proofs::analysis::ring::lemma_distributive(cv, cw, e.neg());
    assert(dw.mul(cv) == cw.mul(cv).sub(e.mul(cv)));

    // cmv2 - next_mass == (cmv - p_mass) + (cw - e) + cdm
    let b_mass = a_mass.add(dw).add(cdm);
    verimath_check::model_proofs::analysis::addition::lemma_add(a_mass, dw);
    verimath_check::model_proofs::analysis::addition::lemma_add(a_mass.add(dw), cdm);
    assert(cmv2.sub(next_mass) == b_mass) by {
        verimath_check::model_proofs::analysis::addition::lemma_add(cmv, cw);
        verimath_check::model_proofs::analysis::addition::lemma_add(p_mass.neg(), e.neg());
        verimath_check::model_proofs::analysis::addition::lemma_add(cmv.add(cw), cdm);
        verimath_check::model_proofs::analysis::addition::lemma_add(cdm, p_mass.neg().add(e.neg()));
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            cmv.add(cw),
            cdm,
            p_mass.neg().add(e.neg()),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add(
            cmv.add(cw),
            p_mass.neg().add(e.neg()),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            cmv.add(cw),
            p_mass.neg().add(e.neg()),
            cdm,
        );
        lemma_cut_rearrange4(cmv, cw, p_mass.neg(), e.neg());
    }

    // cnv2 - next_num == (cnv - p_num) + dw*cv + cdn
    let b_num = a_num.add(dw.mul(cv)).add(cdn);
    verimath_check::model_proofs::analysis::ring::lemma_mul(dw, cv);
    verimath_check::model_proofs::analysis::addition::lemma_add(a_num, dw.mul(cv));
    verimath_check::model_proofs::analysis::addition::lemma_add(a_num.add(dw.mul(cv)), cdn);
    assert(cnv2.sub(next_num) == b_num) by {
        let wv_c = cw.mul(cv);
        let ev_c = e.mul(cv);
        verimath_check::model_proofs::analysis::addition::lemma_add(wv_c, cnv);
        verimath_check::model_proofs::analysis::addition::lemma_add(p_num.neg(), ev_c.neg());
        verimath_check::model_proofs::analysis::addition::lemma_add(wv_c.add(cnv), cdn);
        verimath_check::model_proofs::analysis::addition::lemma_add(
            cdn,
            p_num.neg().add(ev_c.neg()),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            wv_c.add(cnv),
            cdn,
            p_num.neg().add(ev_c.neg()),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add(
            cnv.add(wv_c),
            p_num.neg().add(ev_c.neg()),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            cnv.add(wv_c),
            p_num.neg().add(ev_c.neg()),
            cdn,
        );
        lemma_cut_rearrange4(cnv, wv_c, p_num.neg(), ev_c.neg());
    }

    // Expand y * b_mass and subtract from b_num.
    verimath_check::model_proofs::analysis::ring::lemma_distributive(y, a_mass.add(dw), cdm);
    verimath_check::model_proofs::analysis::ring::lemma_distributive(y, a_mass, dw);
    verimath_check::model_proofs::analysis::ring::lemma_mul(y, dw);
    verimath_check::model_proofs::analysis::ring::lemma_mul(y, a_mass);
    verimath_check::model_proofs::analysis::addition::lemma_add(y.mul(a_mass), y.mul(dw));
    verimath_check::model_proofs::analysis::addition::lemma_neg(y);
    verimath_check::model_proofs::analysis::addition::lemma_neg(y.mul(a_mass));
    verimath_check::model_proofs::analysis::addition::lemma_neg(y.mul(dw));
    verimath_check::model_proofs::analysis::addition::lemma_neg(y.mul(cdm));
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(
        y.mul(a_mass).add(y.mul(dw)),
        y.mul(cdm),
    );
    verimath_check::model_proofs::analysis::addition::lemma_neg_add(y.mul(a_mass), y.mul(dw));
    verimath_check::model_proofs::analysis::ring::lemma_mul_neg(dw, y);
    verimath_check::model_proofs::analysis::ring::lemma_distributive(dw, cv, y.neg());
    assert(t1 == dw.mul(cv).sub(y.mul(dw)));

    assert(rk2 == rk.add(t1.add(t2))) by {
        let u1 = a_num;
        let u2 = dw.mul(cv);
        let u3 = cdn;
        let v1 = y.mul(a_mass).neg();
        let v2 = y.mul(dw).neg();
        let v3 = y.mul(cdm).neg();
        verimath_check::model_proofs::analysis::addition::lemma_add(u1, u2);
        verimath_check::model_proofs::analysis::addition::lemma_add(v1, v2);
        verimath_check::model_proofs::analysis::addition::lemma_add(u1, v1);
        verimath_check::model_proofs::analysis::addition::lemma_add(u2, v2);
        verimath_check::model_proofs::analysis::addition::lemma_add(u3, v3);
        lemma_cut_rearrange4(u1.add(u2), u3, v1.add(v2), v3);
        lemma_cut_rearrange4(u1, u2, v1, v2);
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(rk, t1, t2);
    }

    // Bound |t1| <= 2 * w_err, |t2| <= |dn| + |dm|.
    verimath_check::model_proofs::analysis::quotient::lemma_abs_point(v);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(abs(v), 1real);
    verimath_check::model_proofs::analysis::weighted_range::lemma_difference_bound(
        cv,
        y,
        Cut::point(1real),
    );
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(2real, 1real);
    assert(diff_vy.abs().le(Cut::point(2real)));

    // |dw * diff_vy| == |dw| * |diff_vy| <= w_err * 2
    verimath_check::model_proofs::analysis::lemma_point(w_err);
    verimath_check::model_proofs::analysis::lemma_point(2real * w_err);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(dw);
    verimath_check::model_proofs::analysis::quotient::lemma_abs(diff_vy);
    lemma_cut_mul_abs(dw, diff_vy);
    verimath_check::model_proofs::analysis::ring::lemma_mul(Cut::point(w_err), diff_vy.abs());
    verimath_check::model_proofs::analysis::ring::lemma_mul(Cut::point(w_err), Cut::point(2real));
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(
        dw.abs(),
        Cut::point(w_err),
        diff_vy.abs(),
    );
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(
        diff_vy.abs(),
        Cut::point(2real),
        Cut::point(w_err),
    );
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(w_err, 2real);
    assert(t1.abs().le(Cut::point(2real * w_err)));

    // |y * cdm| <= 1 * |dm| = |dm|, so |cdn - y * cdm| <= |dn| + |dm|.
    verimath_check::model_proofs::analysis::lemma_point(abs(dn));
    verimath_check::model_proofs::analysis::lemma_point(abs(dm));
    verimath_check::model_proofs::analysis::quotient::lemma_abs_point(dn);
    verimath_check::model_proofs::analysis::quotient::lemma_abs_point(dm);
    lemma_cut_mul_abs(y, cdm);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(
        y.abs(),
        Cut::point(1real),
        cdm.abs(),
    );
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(1real, abs(dm));
    assert(y.mul(cdm).abs().le(Cut::point(abs(dm))));
    verimath_check::model_proofs::analysis::quotient::lemma_abs(y.mul(cdm));
    lemma_cut_add_abs(cdn, y.mul(cdm).neg(), Cut::point(abs(dn)), Cut::point(abs(dm)));
    verimath_check::model_proofs::analysis::addition::lemma_add_points(abs(dn), abs(dm));
    assert(t2.abs().le(Cut::point(abs(dn) + abs(dm))));

    // Combine |rk + (t1 + t2)| <= prev_bound + 2*w_err + |dn| + |dm|.
    let b_t12 = 2real * w_err + abs(dn) + abs(dm);
    verimath_check::model_proofs::analysis::lemma_point(b_t12);
    verimath_check::model_proofs::analysis::lemma_point(prev_bound);
    verimath_check::model_proofs::analysis::lemma_point(abs(dn) + abs(dm));
    lemma_cut_add_abs(t1, t2, Cut::point(2real * w_err), Cut::point(abs(dn) + abs(dm)));
    verimath_check::model_proofs::analysis::addition::lemma_add_points(
        2real * w_err,
        abs(dn) + abs(dm),
    );
    assert(t1.add(t2).abs().le(Cut::point(b_t12)));

    let t12 = t1.add(t2);
    lemma_cut_add_abs(rk, t12, Cut::point(prev_bound), Cut::point(b_t12));
    verimath_check::model_proofs::analysis::addition::lemma_add_points(prev_bound, b_t12);
}

/// Inductive step of Pass 2 (`k -> k + 1`): proves both F32 `fma.rn` / `add.rn`
/// non-faulting existence and preservation of `acc_inv`.
pub(super) proof fn lemma_acc_step(
    arch: TargetArch,
    time: u32,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    k_star: int,
    k: int,
    num: int,
    mass: int,
    w: int,
)
    requires
        0 < time <= 65536,
        dots.len() == time && scores.len() == time && active.len() == time && v_words.len() == time,
        0 <= k_star < time && active[k_star],
        0 <= k < time,
        forall|j: int| 0 <= j < time ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < time ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
        ({
            let sh = make_shift(arch, scores, active);
            &&& flushed(sh.argument(k_star)).num == 0
            &&& if active[k] {
                ex2_approx_ftz_f32(arch, sh.argument(k)).allows(w)
            } else {
                w == 0
            }
        }),
        acc_inv(
            arch,
            time,
            make_samples(dots, active, v_words),
            make_shift(arch, scores, active),
            k_star,
            k,
            num,
            mass,
        ),
    ensures
        exists|n2: int| #[trigger] fma_rn_f32(arch, w, v_words[k], num).allows(n2),
        exists|m2: int| #[trigger] add_rn_f32(arch, mass, w).allows(m2),
        forall|n2: int, m2: int| #[trigger]
            fma_rn_f32(arch, w, v_words[k], num).allows(n2) && #[trigger] add_rn_f32(
                arch,
                mass,
                w,
            ).allows(m2) ==> acc_inv(
                arch,
                time,
                make_samples(dots, active, v_words),
                make_shift(arch, scores, active),
                k_star,
                k + 1,
                n2,
                m2,
            ),
{
    let t = Storage::F32;
    let xs = make_samples(dots, active, v_words);
    let sh = make_shift(arch, scores, active);
    lemma_f32_overflow_margin();
    lemma_shift_ready(arch, active, dots, scores);
    crate::model_proofs::hardware_envelope::shift::lemma_maximum(sh);
    let m_cut = Cut::point(t.decode(sh.maximum()));
    verimath_check::model_proofs::analysis::lemma_point(t.decode(sh.maximum()));
    verimath_check::model_proofs::analysis::lemma_point(0real);
    verimath_check::model_proofs::analysis::lemma_point(1real);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            verimath_check::model_proofs::analysis::lemma_point(t.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, time as int)) by {
        assert(active[k_star]);
    }
    assert forall|j: int| 0 <= j < time && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        verimath_check::model_proofs::analysis::quotient::lemma_abs_point(t.decode(v_words[j]));
        verimath_check::model_proofs::analysis::limits::lemma_point_order(
            abs(t.decode(v_words[j])),
            1real,
        );
    }
    verimath_check::model_proofs::analysis::weighted_range::lemma_fold_bound(
        xs,
        0,
        time as int,
        Cut::point(0real),
        Cut::point(1real),
    );
    lemma_fold(xs, 0, k, m_cut);
    lemma_term(xs, k, m_cut);
    let exact0 = xs.fold(0, time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);

    if !active[k] {
        assert(k != k_star);
        assert(w == 0);
        lemma_zero_term_exact(arch, v_words[k], num, mass);
        assert(xs.term(k, m_cut) == Totals::zero());
        let pk = xs.fold(0, k, m_cut);
        verimath_check::model_proofs::analysis::addition::lemma_add_zero(pk.numerator);
        verimath_check::model_proofs::analysis::addition::lemma_add_zero(pk.mass);
        assert(xs.fold(0, k + 1, m_cut) == pk);
        let mv = t.decode(mass);
        assert(mv >= 0real && two(-147) > 0real);
        assert((1real + (k as real) / 2097152real) * mv + (k as real) * two(-147) <= (1real + ((k
            + 1) as real) / 2097152real) * mv + ((k + 1) as real) * two(-147)) by (nonlinear_arith)
            requires
                mv >= 0real,
                two(-147) > 0real,
        ;
        assert(err_at(k, mv) <= err_at(k + 1, mv)) by (nonlinear_arith)
            requires
                mv >= 0real,
                err_at(k, mv) == (6real / 1024real + (k as real) / 2097152real) * mv + (k as real)
                    / 1048576real,
                err_at(k + 1, mv) == (6real / 1024real + ((k + 1) as real) / 2097152real) * mv + ((k
                    + 1) as real) / 1048576real,
        ;
        assert forall|n2: int, m2: int| #[trigger]
            fma_rn_f32(arch, w, v_words[k], num).allows(n2) && #[trigger] add_rn_f32(
                arch,
                mass,
                w,
            ).allows(m2) implies acc_inv(arch, time, xs, sh, k_star, k + 1, n2, m2) by {
            assert(t.decode(n2) == t.decode(num) && t.decode(m2) == mv);
            verimath_check::model_proofs::analysis::lemma_point(err_at(k, mv));
            verimath_check::model_proofs::analysis::lemma_point(err_at(k + 1, mv));
            verimath_check::model_proofs::analysis::limits::lemma_point_order(
                err_at(k, mv),
                err_at(k + 1, mv),
            );
        }
        return;
    }
    // Active step: bound weight error and FMA/ADD rounding errors.

    lemma_weight_error(arch, sh, dots, k, w);
    let wv = t.decode(w);
    let vv = t.decode(v_words[k]);
    let nv = t.decode(num);
    let mv = t.decode(mass);
    let c = 1real + (k as real) / 2097152real;
    assert(1real <= c <= 33real / 32real);
    assert(abs(wv * vv) <= wv) by (nonlinear_arith)
        requires
            0real <= wv,
            -1real <= vv <= 1real,
    ;
    assert(abs(nv) <= 140_000real) by (nonlinear_arith)
        requires
            0real <= mv <= 2real * (k as real),
            0 <= k < 65536,
            1real <= c <= 33real / 32real,
            abs(nv) <= c * mv + (k as real) * two(-147),
            two(-147) == 4real * two(-149),
            0real < two(-149) < 1real / 1000000000000real,
    ;
    assert(abs(wv * vv + nv) < 150000real && abs(mv + wv) < 150000real);
    let nw = crate::model_proofs::hardware_rounding::rounding::lemma_fma_singleton(
        arch,
        w,
        v_words[k],
        num,
    );
    let mw = crate::model_proofs::hardware_rounding::binary::lemma_add_singleton(arch, mass, w);
    assert(fma_rn_f32(arch, w, v_words[k], num).allows(nw));
    assert(add_rn_f32(arch, mass, w).allows(mw));
    let pk = xs.fold(0, k, m_cut);
    let e_cut = scale::ideal(dots[k]).sub(m_cut).exp();
    assert(xs.term(k, m_cut) == (Totals { mass: e_cut, numerator: e_cut.mul(Cut::point(vv)) }));
    lemma_acc_step_active(
        arch,
        k,
        k_star,
        num,
        mass,
        w,
        v_words[k],
        nw,
        mw,
        y,
        pk.numerator,
        pk.mass,
        e_cut,
    );
    assert forall|n2: int, m2: int| #[trigger]
        fma_rn_f32(arch, w, v_words[k], num).allows(n2) && #[trigger] add_rn_f32(
            arch,
            mass,
            w,
        ).allows(m2) implies acc_inv(arch, time, xs, sh, k_star, k + 1, n2, m2) by {
        assert(n2 == nw && m2 == mw);
    }
}

proof fn lemma_acc_step_active(
    arch: TargetArch,
    k: int,
    k_star: int,
    num: int,
    mass: int,
    w: int,
    v_word: int,
    n2: int,
    m2: int,
    y: Cut,
    p_num: Cut,
    p_mass: Cut,
    e_cut: Cut,
)
    requires
        0 <= k < 65536,
        Storage::F32.finite(num) && Storage::F32.finite(mass) && Storage::F32.finite(w)
            && Storage::F32.finite(v_word),
        0real <= Storage::F32.decode(w) <= 129real / 128real,
        k == k_star ==> Storage::F32.decode(w) == 1real,
        abs(Storage::F32.decode(v_word)) <= 1real,
        0real <= Storage::F32.decode(mass) <= 2real * (k as real),
        k > k_star ==> Storage::F32.decode(mass) >= 1real,
        abs(Storage::F32.decode(num)) <= (1real + (k as real) / 2097152real) * Storage::F32.decode(
            mass,
        ) + (k as real) * two(-147),
        y.wf() && y.abs().le(Cut::point(1real)),
        p_num.wf() && p_mass.wf() && e_cut.wf(),
        Cut::point(Storage::F32.decode(num)).sub(p_num).sub(
            y.mul(Cut::point(Storage::F32.decode(mass)).sub(p_mass)),
        ).abs().le(Cut::point(err_at(k, Storage::F32.decode(mass)))),
        Cut::point(Storage::F32.decode(w)).sub(e_cut).abs().le(
            Cut::point((3real / 1024real) * Storage::F32.decode(w) + 1real / 4194304real),
        ),
        fma_rn_f32(arch, w, v_word, num).allows(n2),
        add_rn_f32(arch, mass, w).allows(m2),
    ensures
        ({
            let t = Storage::F32;
            let nv2 = t.decode(n2);
            let mv2 = t.decode(m2);
            let vv = t.decode(v_word);
            let next_num = p_num.add(e_cut.mul(Cut::point(vv)));
            let next_mass = p_mass.add(e_cut);
            let rk2 = Cut::point(nv2).sub(next_num).sub(y.mul(Cut::point(mv2).sub(next_mass)));
            &&& t.finite(n2)
            &&& t.finite(m2)
            &&& 0real <= mv2 <= 2real * ((k + 1) as real)
            &&& (k + 1 > k_star ==> mv2 >= 1real)
            &&& abs(nv2) <= (1real + ((k + 1) as real) / 2097152real) * mv2 + ((k + 1) as real)
                * two(-147)
            &&& rk2.wf()
            &&& rk2.abs().le(Cut::point(err_at(k + 1, mv2)))
        }),
{
    let t = Storage::F32;
    lemma_f32_overflow_margin();
    lemma_add_monotone(arch, mass, w, m2);
    let wv = t.decode(w);
    let vv = t.decode(v_word);
    let nv = t.decode(num);
    let mv = t.decode(mass);
    let nv2 = t.decode(n2);
    let mv2 = t.decode(m2);
    let c = 1real + (k as real) / 2097152real;
    let dn = nv2 - (wv * vv + nv);
    let dm = mv2 - (mv + wv);

    crate::model_proofs::hardware_rounding::rounding::lemma_fma_exact(w, v_word, num);
    lemma_cell_error(
        n2,
        rounding::fma_exact(w, v_word, num),
        ((w >= t.sign_bit()) != (v_word >= t.sign_bit())) && num >= t.sign_bit(),
    );
    lemma_distance(n2, rounding::fma_exact(w, v_word, num));
    lemma_binary_value(t, mass);
    lemma_binary_value(t, w);
    let add_ex = rat_add(binary_value(t, mass), binary_value(t, w));
    lemma_rat_add(binary_value(t, mass), binary_value(t, w));
    lemma_cell_error(m2, add_ex, mass >= t.sign_bit() && w >= t.sign_bit());
    lemma_distance(m2, add_ex);

    assert(abs(wv * vv) <= wv) by (nonlinear_arith)
        requires
            0real <= wv,
            -1real <= vv <= 1real,
    ;
    assert(abs(dn) <= (abs(nv) + wv) / 16777216real + two(-149));
    assert(abs(dm) <= (mv + wv) / 16777216real + two(-149));

    assert(mv2 <= 2real * ((k + 1) as real)) by (nonlinear_arith)
        requires
            0real <= mv <= 2real * (k as real),
            0 <= k < 65536,
            0real <= wv <= 129real / 128real,
            mv2 == mv + wv + dm,
            abs(dm) <= (mv + wv) / 16777216real + two(-149),
            0real < two(-149) < 1real / 1000000000000real,
    ;

    let c2 = 1real + ((k + 1) as real) / 2097152real;
    assert(abs(nv2) <= c2 * mv2 + ((k + 1) as real) * two(-147)) by (nonlinear_arith)
        requires
            0 <= k < 65536,
            c == 1real + (k as real) / 2097152real,
            c2 == 1real + ((k + 1) as real) / 2097152real,
            0real <= mv <= mv2,
            0real <= wv <= mv2,
            abs(nv) <= c * mv + (k as real) * two(-147),
            abs(nv2) <= abs(nv) + wv + abs(dn),
            abs(dn) <= (abs(nv) + wv) / 16777216real + two(-149),
            mv + wv <= mv2 + abs(dm),
            abs(dm) <= (mv + wv) / 16777216real + two(-149),
            two(-147) == 4real * two(-149),
            0real < two(-149),
    ;

    let w_err = (3real / 1024real) * wv + 1real / 4194304real;
    assert(err_at(k, mv) >= 0real) by (nonlinear_arith)
        requires
            0 <= k,
            0real <= mv,
            err_at(k, mv) == (6real / 1024real + (k as real) / 2097152real) * mv + (k as real)
                / 1048576real,
    ;
    lemma_residual_algebra_step(
        y,
        nv,
        mv,
        nv2,
        mv2,
        p_num,
        p_mass,
        e_cut,
        vv,
        wv,
        dn,
        dm,
        err_at(k, mv),
        w_err,
    );
    assert(abs(dm) <= 2real * mv2 / 16777216real + two(-149));
    assert(abs(nv) <= (33real / 32real) * mv2 + 65536real * two(-147)) by (nonlinear_arith)
        requires
            0 <= k < 65536,
            c == 1real + (k as real) / 2097152real,
            0real <= mv <= mv2,
            abs(nv) <= c * mv + (k as real) * two(-147),
            two(-147) > 0real,
    ;
    assert(abs(dn) <= 3real * mv2 / 16777216real + 2real * two(-149));
    assert((6real / 1024real) * (mv + wv) <= (6real / 1024real) * (mv2 + abs(dm)));
    assert(((k as real) / 2097152real) * mv <= ((k as real) / 2097152real) * mv2)
        by (nonlinear_arith)
        requires
            0 <= k,
            0real <= mv <= mv2,
    ;
    assert(err_at(k, mv) == (6real / 1024real) * mv + ((k as real) / 2097152real) * mv + (k as real)
        / 1048576real) by (nonlinear_arith)
        requires
            err_at(k, mv) == (6real / 1024real + (k as real) / 2097152real) * mv + (k as real)
                / 1048576real,
    ;
    assert(err_at(k + 1, mv2) == (6real / 1024real) * mv2 + ((k as real) / 2097152real) * mv2 + (
    1real / 2097152real) * mv2 + (k as real) / 1048576real + 1real / 1048576real)
        by (nonlinear_arith)
        requires
            err_at(k + 1, mv2) == (6real / 1024real + ((k + 1) as real) / 2097152real) * mv2 + ((k
                + 1) as real) / 1048576real,
    ;
    assert(err_at(k, mv) + 2real * w_err + abs(dn) + abs(dm) <= err_at(k + 1, mv2));
    verimath_check::model_proofs::analysis::lemma_point(
        err_at(k, mv) + 2real * w_err + abs(dn) + abs(dm),
    );
    verimath_check::model_proofs::analysis::lemma_point(err_at(k + 1, mv2));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(
        err_at(k, mv) + 2real * w_err + abs(dn) + abs(dm),
        err_at(k + 1, mv2),
    );
}

proof fn lemma_hw_rcp_bf16_bounds(arch: TargetArch)
    ensures
        ({
            let h = spec_hw_profile(arch);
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
    lemma_dy_scale(h.rcp_approx_rel);
    lemma_dy_scale(h.rcp_approx_abs);
    lemma_dy_scale(h.f32_mul_rel);
    lemma_dy_scale(h.f32_subnormal_abs);
    lemma_dy_scale(h.bf16_cast_rel);
    lemma_dy_scale(h.bf16_cast_abs);
    lemma_scale(-118);
    lemma_scale(-221);
    lemma_scale(-125);
    lemma_scale(-134);
    lemma_scale(-149);
    lemma_scale(-24);
    lemma_scale(-8);
    lemma_pow2_adds(96, 22);
    lemma_pow2_adds(96, 125);
    lemma_pow2_adds(48, 48);
    lemma_pow2_adds(24, 24);
    lemma_pow2_pos(125);
    lemma_pow2_pos(118);
    lemma_pow2_pos(221);
    lemma_pow2_strictly_increases(20, 134);
    lemma2_to64();
    assert(pow2(20) == 1048576 && pow2(22) == 4194304 && pow2(24) == 16777216 && pow2(8) == 256);
    assert(pow2(48) == 16_777_216 * 16_777_216);
    assert(pow2(96) == pow2(48) * pow2(48));
    assert(h.rcp_approx_rel.m == 59_421_128_969_248_821_924_656_578_573 && h.rcp_approx_rel.e
        == -118 && h.rcp_approx_abs.m == 39_614_088_340_682_737_526_270_590_989
        && h.rcp_approx_abs.e == -221 && h.f32_mul_rel.m == 1 && h.f32_mul_rel.e == -24
        && h.f32_subnormal_abs.m == 1 && h.f32_subnormal_abs.e == -149 && h.bf16_cast_rel.m == 1
        && h.bf16_cast_rel.e == -8 && h.bf16_cast_abs.m == 1 && h.bf16_cast_abs.e == -134);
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

proof fn lemma_normal_positive_word(w: int)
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
        assert(abs(t.decode(w)) < abs(t.decode(0x0080_0000)));
        assert(false);
    }
}

proof fn lemma_epilogue_bf16_step(arch: TargetArch, time: u32, y: Cut, q: int, abs_tol: CoreDy)
    requires
        0 < time <= 65536,
        real_dy(budget_dy(time)) <= real_dy(abs_tol),
        y.wf(),
        y.abs().le(Cut::point(1real)),
        Storage::F32.finite(q),
        Cut::point(Storage::F32.decode(q)).sub(y).abs().le(Cut::point(f32_budget_real(time))),
    ensures
        hw_packed::castable(q),
        exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b),
        forall|b: int| #[trigger]
            cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                &&& Storage::Bf16.finite(b)
                &&& 0 <= b < 65536
                &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                    Cut::point(real_dy(abs_tol)),
                )
            },
{
    let t = Storage::F32;
    let qv = t.decode(q);
    let f32_tol = f32_budget_real(time);
    lemma_hw_rcp_bf16_bounds(arch);
    lemma_budget_decompose(time);
    verimath_check::model_proofs::analysis::lemma_point(qv);
    verimath_check::model_proofs::analysis::lemma_point(f32_tol);
    verimath_check::model_proofs::analysis::lemma_point(1real);
    verimath_check::model_proofs::analysis::lemma_point(0real);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(0real, 0real);
    verimath_check::model_proofs::analysis::addition::lemma_neg(Cut::point(0real));
    assert(Cut::point(0real).neg() == Cut::point(0real));
    verimath_check::model_proofs::analysis::addition::lemma_add_zero(y);
    verimath_check::model_proofs::analysis::addition::lemma_sub(y, Cut::point(0real));
    assert(y.sub(Cut::point(0real)) == y);
    lemma_cut_triangle(
        Cut::point(qv),
        y,
        Cut::point(0real),
        Cut::point(f32_tol),
        Cut::point(1real),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_points(f32_tol, 1real);
    verimath_check::model_proofs::analysis::quotient::lemma_abs_point(qv);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(qv, -0real);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(abs(qv), f32_tol + 1real);
    assert(abs(qv) <= 2real);
    assert(Storage::Bf16.castable(qv)) by {
        lemma2_to64();
        lemma_scale(119);
        lemma_scale(128);
        lemma_pow2_adds(9, 119);
        lemma_pow2_unfold(9);
        lemma_pow2_strictly_increases(10, 119);
        assert(pow2(9) == 512 && pow2(10) == 1024);
        assert(two(128) == (pow2(9) as real) * (pow2(119) as real)) by (nonlinear_arith)
            requires
                two(128) == pow2(128) as real,
                pow2(128) == pow2(9) * pow2(119),
        ;
        assert(two(128) - two(119) == 511real * (pow2(119) as real)) by (nonlinear_arith)
            requires
                two(128) == (pow2(9) as real) * (pow2(119) as real),
                two(119) == pow2(119) as real,
                pow2(9) == 512,
        ;
    }
    let pair = crate::model_proofs::hardware_packed::lemma_packed_exists(arch, q, q);
    assert(cvt_rn_bf16_f32(arch, q).allows(pair % 65536));
    vstd::set_lib::lemma_int_range(0, 65536);
    assert forall|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b) implies {
        &&& Storage::Bf16.finite(b)
        &&& 0 <= b < 65536
        &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(Cut::point(real_dy(abs_tol)))
    } by {
        assert(hw_packed::rounded(arch, q, b));
        let bv = Storage::Bf16.decode(b);
        let h = spec_hw_profile(arch);
        let x_rat = binary_value(t, q);
        let y_rat = binary_value(Storage::Bf16, b);
        lemma_binary_value(t, q);
        lemma_binary_value(Storage::Bf16, b);
        lemma_dy_to_rat_wf(h.bf16_cast_rel);
        lemma_dy_to_rat_wf(h.bf16_cast_abs);
        lemma_dy_to_rat_def(h.bf16_cast_rel);
        lemma_dy_to_rat_def(h.bf16_cast_abs);
        lemma_rat_sub(y_rat, x_rat);
        lemma_rat_abs(rat_sub(y_rat, x_rat));
        lemma_rat_abs(x_rat);
        lemma_rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat));
        lemma_rat_add(
            rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat)),
            dy_to_rat(h.bf16_cast_abs),
        );
        lemma_rat_compare(
            rat_abs(rat_sub(y_rat, x_rat)),
            rat_add(
                rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat)),
                dy_to_rat(h.bf16_cast_abs),
            ),
        );
        assert(abs(bv - qv) <= real_dy(h.bf16_cast_rel) * abs(qv) + real_dy(h.bf16_cast_abs));
        assert(abs(bv - qv) <= 1real / 128real + 1real / 1048576real) by (nonlinear_arith)
            requires
                abs(bv - qv) <= real_dy(h.bf16_cast_rel) * abs(qv) + real_dy(h.bf16_cast_abs),
                real_dy(h.bf16_cast_rel) == 1real / 256real,
                real_dy(h.bf16_cast_abs) == two(-134),
                two(-134) < 1real / 1048576real,
                abs(qv) <= 2real,
        ;
        verimath_check::model_proofs::analysis::lemma_point(bv);
        verimath_check::model_proofs::analysis::lemma_point(1real / 128real + 1real / 1048576real);
        verimath_check::model_proofs::analysis::lemma_point(real_dy(budget_dy(time)));
        verimath_check::model_proofs::analysis::lemma_point(real_dy(abs_tol));
        verimath_check::model_proofs::analysis::addition::lemma_add_points(bv, -qv);
        verimath_check::model_proofs::analysis::quotient::lemma_abs_point(bv - qv);
        verimath_check::model_proofs::analysis::limits::lemma_point_order(
            abs(bv - qv),
            1real / 128real + 1real / 1048576real,
        );
        lemma_cut_triangle(
            Cut::point(bv),
            Cut::point(qv),
            y,
            Cut::point(1real / 128real + 1real / 1048576real),
            Cut::point(f32_tol),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_points(
            1real / 128real + 1real / 1048576real,
            f32_tol,
        );
        verimath_check::model_proofs::analysis::limits::lemma_point_order(
            real_dy(budget_dy(time)),
            real_dy(abs_tol),
        );
    }
}

/// Prove epilogue (`rcp.approx.ftz` + `mul.rn` + `cvt.rn.bf16.f32`) non-faulting
/// existence and final BF16 distance `<= abs_tol` from `acc_inv(..., time, num, mass)`.
pub(super) proof fn lemma_epilogue(
    arch: TargetArch,
    time: u32,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    k_star: int,
    num: int,
    mass: int,
    abs_tol: CoreDy,
)
    requires
        0 < time <= 65536,
        real_dy(budget_dy(time)) <= real_dy(abs_tol),
        dots.len() == time && scores.len() == time && active.len() == time && v_words.len() == time,
        0 <= k_star < time && active[k_star],
        forall|j: int| 0 <= j < time ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < time ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
        acc_inv(
            arch,
            time,
            make_samples(dots, active, v_words),
            make_shift(arch, scores, active),
            k_star,
            time as int,
            num,
            mass,
        ),
    ensures
        exists|r: int| #[trigger] rcp_approx_ftz_f32(arch, mass).allows(r),
        forall|r: int| #[trigger]
            rcp_approx_ftz_f32(arch, mass).allows(r) ==> {
                &&& exists|q: int| #[trigger] mul_rn_f32(arch, num, r).allows(q)
                &&& forall|q: int| #[trigger]
                    mul_rn_f32(arch, num, r).allows(q) ==> {
                        &&& hw_packed::castable(q)
                        &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                        &&& forall|b: int| #[trigger]
                            cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                                let xs = make_samples(dots, active, v_words);
                                let exact0 = xs.fold(0, time as int, Cut::point(0real));
                                let y = exact0.numerator.div(exact0.mass);
                                &&& Storage::Bf16.finite(b)
                                &&& 0 <= b < 65536
                                &&& exact0.normalized() == Some(y)
                                &&& y.wf()
                                &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                                    Cut::point(real_dy(abs_tol)),
                                )
                            }
                    }
            },
{
    let t = Storage::F32;
    let xs = make_samples(dots, active, v_words);
    let sh = make_shift(arch, scores, active);
    lemma_f32_overflow_margin();
    lemma_hw_rcp_bf16_bounds(arch);
    lemma_budget_decompose(time);
    lemma_shift_ready(arch, active, dots, scores);
    crate::model_proofs::hardware_envelope::shift::lemma_maximum(sh);

    let nv = t.decode(num);
    let mv = t.decode(mass);
    lemma_normal_positive_word(mass);
    assert(1real <= mv <= 131_072real);
    assert(abs(nv) <= 2real * mv) by (nonlinear_arith)
        requires
            1real <= mv <= 131_072real,
            0 < time <= 65536,
            abs(nv) <= (1real + (time as real) / 2097152real) * mv + (time as real) * two(-147),
            two(-147) == 4real * two(-149),
            0real < two(-149) < 1real / 1000000000000real,
    ;
    let c = reciprocal_charge(arch, num, mass);
    let rad = radius(arch, num, mass);
    assert(c <= mv / 1048576real && rad <= mv / 1024real) by (nonlinear_arith)
        requires
            1real <= mv <= 131_072real,
            abs(nv) <= 2real * mv,
            0real <= real_dy(spec_hw_profile(arch).rcp_approx_rel) <= 1real / 4194304real,
            0real <= real_dy(spec_hw_profile(arch).rcp_approx_abs) <= two(-125),
            0real < two(-125) < 1real / 1000000000000000real,
            real_dy(spec_hw_profile(arch).f32_mul_rel) == 1real / 16777216real,
            real_dy(spec_hw_profile(arch).f32_subnormal_abs) == two(-149),
            0real < two(-149) < 1real / 1000000000000real,
            c == abs(nv) * (real_dy(spec_hw_profile(arch).rcp_approx_rel) + mv * real_dy(
                spec_hw_profile(arch).rcp_approx_abs,
            )),
            rad == c + real_dy(spec_hw_profile(arch).f32_mul_rel) * (abs(nv) + c) + mv * real_dy(
                spec_hw_profile(arch).f32_subnormal_abs,
            ),
    ;
    assert(abs(nv) + c < mv * (two(128) - two(103))) by (nonlinear_arith)
        requires
            1real <= mv,
            abs(nv) <= 2real * mv,
            c <= mv / 1048576real,
            150000real < two(128) - two(103),
    ;
    let _r0 = lemma_nonempty(arch, num, mass);

    // Connect rk at k == time directly to Cut::point(nv) - y * Cut::point(mv).
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            verimath_check::model_proofs::analysis::lemma_point(t.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, time as int)) by {
        assert(active[k_star]);
    }
    verimath_check::model_proofs::analysis::lemma_point(0real);
    verimath_check::model_proofs::analysis::lemma_point(1real);
    verimath_check::model_proofs::analysis::lemma_point(t.decode(sh.maximum()));
    let m_cut = Cut::point(t.decode(sh.maximum()));
    lemma_normalized(xs, 0, time as int, Cut::point(0real));
    lemma_normalized(xs, 0, time as int, m_cut);
    lemma_fold(xs, 0, time as int, m_cut);
    assert forall|j: int| 0 <= j < time && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        verimath_check::model_proofs::analysis::quotient::lemma_abs_point(t.decode(v_words[j]));
        verimath_check::model_proofs::analysis::limits::lemma_point_order(
            abs(t.decode(v_words[j])),
            1real,
        );
    }
    verimath_check::model_proofs::analysis::weighted_range::lemma_fold_bound(
        xs,
        0,
        time as int,
        Cut::point(0real),
        Cut::point(1real),
    );

    let exact0 = xs.fold(0, time as int, Cut::point(0real));
    let exactm = xs.fold(0, time as int, m_cut);
    let y = exact0.numerator.div(exact0.mass);
    assert(exactm.normalized() == Some(y));
    verimath_check::model_proofs::analysis::quotient::lemma_div(exactm.numerator, exactm.mass);
    assert(y.mul(exactm.mass) == exactm.numerator);

    // Therefore Cut::point(nv) - exactm.numerator - y*(Cut::point(mv) - exactm.mass) == Cut::point(nv) - y*Cut::point(mv).
    verimath_check::model_proofs::analysis::lemma_point(nv);
    verimath_check::model_proofs::analysis::lemma_point(mv);
    let cnv = Cut::point(nv);
    let cmv = Cut::point(mv);
    let rk = cnv.sub(exactm.numerator).sub(y.mul(cmv.sub(exactm.mass)));
    let direct = cnv.sub(y.mul(cmv));
    assert(rk == direct) by {
        verimath_check::model_proofs::analysis::addition::lemma_neg(exactm.mass);
        verimath_check::model_proofs::analysis::addition::lemma_neg(exactm.numerator);
        verimath_check::model_proofs::analysis::ring::lemma_mul(y, cmv);
        verimath_check::model_proofs::analysis::ring::lemma_mul(y, exactm.mass);
        verimath_check::model_proofs::analysis::ring::lemma_mul_neg(y, exactm.mass);
        verimath_check::model_proofs::analysis::ring::lemma_distributive(y, cmv, exactm.mass.neg());
        verimath_check::model_proofs::analysis::addition::lemma_neg_add(
            y.mul(cmv),
            y.mul(exactm.mass).neg(),
        );
        verimath_check::model_proofs::analysis::addition::lemma_neg(y.mul(cmv));
        verimath_check::model_proofs::analysis::addition::lemma_neg(y.mul(exactm.mass).neg());
        verimath_check::model_proofs::analysis::addition::lemma_add(
            y.mul(cmv).neg(),
            exactm.numerator,
        );
        verimath_check::model_proofs::analysis::addition::lemma_add(
            exactm.numerator.neg(),
            y.mul(cmv).neg(),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add(
            exactm.numerator.neg(),
            exactm.numerator,
        );
        verimath_check::model_proofs::analysis::addition::lemma_sub(
            exactm.numerator,
            exactm.numerator,
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            cnv,
            exactm.numerator.neg(),
            y.mul(cmv).neg().add(exactm.numerator),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            exactm.numerator.neg(),
            y.mul(cmv).neg(),
            exactm.numerator,
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            exactm.numerator.neg(),
            exactm.numerator,
            y.mul(cmv).neg(),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add(
            Cut::point(0real),
            y.mul(cmv).neg(),
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_zero(y.mul(cmv).neg());
    }

    let f32_tol = f32_budget_real(time);
    assert(err_at(time as int, mv) + rad <= f32_tol * mv) by (nonlinear_arith)
        requires
            1real <= mv,
            0 < time <= 65536,
            rad <= mv / 1024real,
            err_at(time as int, mv) == (6real / 1024real + (time as real) / 2097152real) * mv + (
            time as real) / 1048576real,
            f32_tol == 6real / 1024real + (time as real) / 524288real + 1real / 1024real,
    ;

    assert forall|r: int| #[trigger] rcp_approx_ftz_f32(arch, mass).allows(r) implies {
        &&& exists|q: int| #[trigger] mul_rn_f32(arch, num, r).allows(q)
        &&& forall|q: int| #[trigger]
            mul_rn_f32(arch, num, r).allows(q) ==> {
                &&& hw_packed::castable(q)
                &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                &&& forall|b: int| #[trigger]
                    cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                        &&& Storage::Bf16.finite(b)
                        &&& 0 <= b < 65536
                        &&& exact0.normalized() == Some(y)
                        &&& y.wf()
                        &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                            Cut::point(real_dy(abs_tol)),
                        )
                    }
            }
    } by {
        assert forall|q: int| #[trigger] mul_rn_f32(arch, num, r).allows(q) implies {
            &&& hw_packed::castable(q)
            &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
            &&& forall|b: int| #[trigger]
                cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                    &&& Storage::Bf16.finite(b)
                    &&& 0 <= b < 65536
                    &&& exact0.normalized() == Some(y)
                    &&& y.wf()
                    &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                        Cut::point(real_dy(abs_tol)),
                    )
                }
        } by {
            lemma_radius(arch, num, mass, r, q);
            let qv = t.decode(q);
            let actual = abs(qv * mv - nv);
            verimath_check::model_proofs::analysis::lemma_point(actual);
            verimath_check::model_proofs::analysis::lemma_point(rad);
            verimath_check::model_proofs::analysis::lemma_point(err_at(time as int, mv));
            verimath_check::model_proofs::analysis::lemma_point(f32_tol);
            verimath_check::model_proofs::analysis::lemma_point(f32_tol * mv);
            verimath_check::model_proofs::analysis::limits::lemma_point_order(actual, rad);
            verimath_check::model_proofs::analysis::quotient::lemma_abs(direct);
            verimath_check::model_proofs::analysis::addition::lemma_add_order(
                direct.abs(),
                Cut::point(err_at(time as int, mv)),
                Cut::point(actual),
            );
            verimath_check::model_proofs::analysis::addition::lemma_add(
                Cut::point(err_at(time as int, mv)),
                Cut::point(actual),
            );
            verimath_check::model_proofs::analysis::addition::lemma_add(
                Cut::point(err_at(time as int, mv)),
                Cut::point(rad),
            );
            verimath_check::model_proofs::analysis::addition::lemma_add_order(
                Cut::point(actual),
                Cut::point(rad),
                Cut::point(err_at(time as int, mv)),
            );
            verimath_check::model_proofs::analysis::addition::lemma_add_points(
                err_at(time as int, mv),
                rad,
            );
            verimath_check::model_proofs::analysis::limits::lemma_point_order(
                err_at(time as int, mv) + rad,
                f32_tol * mv,
            );
            verimath_check::model_proofs::analysis::ring::lemma_mul_points(f32_tol, mv);
            verimath_check::model_proofs::analysis::weighted_residual::lemma_normalized_bound(
                xs,
                0,
                time as int,
                nv,
                mv,
                qv,
                Cut::point(f32_tol),
            );
            lemma_epilogue_bf16_step(arch, time, y, q, abs_tol);
        }
    }
}

} // verus!
