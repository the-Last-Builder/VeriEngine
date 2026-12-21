//! Verified proof lemmas for `hardware::scalar::envelope` shift, drift, and weight precision.
pub mod shift {
    use crate::model_proofs::hardware_envelope::envelope::*;
    use verikernel_model::hardware::scalar::envelope::shift::*;
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::FlatPtxLine;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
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

// Choice only names the result. Each use below proves a singleton, hence
// existence and agreement with *every* result permitted by the instruction.
pub(crate) proof fn singleton(op: ScalarResult, word: int)
    requires
        op == ScalarResult::Finite(set![word]),
    ensures
        (choose|w: int| op.allows(w)) == word,
{
    assert(op.allows(word));
    assert(exists|w: int| op.allows(w));
}

/// -1 denotes the initial sentinel. Unlike the final active witness,
/// this invariant applies even before the first active key.
pub proof fn lemma_prefix(s: Shift, n: nat) -> (k: int)
    requires
        s.finite(),
        n <= s.scores.len(),
    ensures
        ({
            let t = Storage::F32;
            let m = s.prefix(n);
            &&& t.finite(m)
            &&& t.decode(s.sentinel) <= t.decode(m)
            &&& forall|i: int|
                0 <= i < n && #[trigger] s.active[i] ==> t.decode(s.scores[i]) <= t.decode(m)
            &&& (k == -1 && m == s.sentinel) || (0 <= k < n && s.active[k] && m == s.scores[k])
            &&& n > 0 ==> {
                let prev = s.prefix((n - 1) as nat);
                &&& max_f32(s.arch, prev, s.present(n - 1, prev)) == ScalarResult::Finite(set![m])
                &&& !s.active[n - 1] ==> m == prev
            }
        }),
    decreases n,
{
    hide(max_f32);
    if n == 0 {
        -1int
    } else {
        let j = n - 1;
        let k = lemma_prefix(s, j as nat);
        let prev = s.prefix(j as nat);
        let x = s.present(j, prev);
        let m = crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(
            s.arch,
            prev,
            x,
        );
        singleton(max_f32(s.arch, prev, x), m);
        assert(s.prefix(n) == m);
        assert forall|i: int| 0 <= i < n && #[trigger] s.active[i] implies Storage::F32.decode(
            s.scores[i],
        ) <= Storage::F32.decode(m) by {
            if i < j {
                assert(Storage::F32.decode(s.scores[i]) <= Storage::F32.decode(prev));
            }
        }
        if m == prev {
            k
        } else {
            j
        }
    }
}

/// An active key attains the decoded maximum, even if the winning word
/// was the sentinel or a zero encoding different from that key's.
pub proof fn lemma_maximum(s: Shift) -> (k: int)
    requires
        s.eligible(),
    ensures
        0 <= k < s.scores.len(),
        s.active[k],
        Storage::F32.finite(s.maximum()),
        Storage::F32.decode(s.scores[k]) == Storage::F32.decode(s.maximum()),
        forall|i: int|
            0 <= i < s.scores.len() && #[trigger] s.active[i] ==> Storage::F32.decode(s.scores[i])
                <= Storage::F32.decode(s.maximum()),
{
    hide(max_f32);
    let k = lemma_prefix(s, s.scores.len());
    if k == -1 {
        choose|i: int| 0 <= i < s.scores.len() && s.active[i]
    } else {
        k
    }
}

/// The returned local index and the arguments discharge the numerical
/// premises of operand::live::weight. No run, raw outcome or choice stream
/// is needed. Binding these words to fetched operands is separate.
pub proof fn lemma_shift(s: Shift, span: real) -> (k: int)
    requires
        s.ready(span),
    ensures
        0 <= k < s.scores.len(),
        s.active[k],
        Storage::F32.decode(s.scores[k]) == Storage::F32.decode(s.maximum()),
        forall|i: int| 0 <= i < s.scores.len() ==> #[trigger] s.shifted(i),
        Storage::F32.decode(s.argument(k)) == 0real,
        flushed(s.argument(k)).num == 0,
        ex2_approx_ftz_f32(s.arch, s.argument(k)).allows(0x3f800000),
{
    hide(max_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    let k = lemma_maximum(s);
    assert forall|i: int| 0 <= i < s.scores.len() implies #[trigger] s.shifted(i) by {
        let t = Storage::F32;
        let x = s.source(i);
        let m = s.maximum();
        assert(-span <= t.decode(x) - t.decode(m) <= 0real);
        let d = crate::model_proofs::hardware_rounding::binary::lemma_sub_singleton(s.arch, x, m);
        singleton(sub_rn_f32(s.arch, x, m), d);
        assert(s.delta(i) == d);
        lemma_zero(false);
        lemma_zero(true);
        lemma_layout(d);
        // The nearest-even inequality against +0 bounds both the sign
        // and magnitude, including differences rounding to either zero.
        let exact = t.decode(x) - t.decode(m);
        assert(abs(t.decode(d) - exact) <= abs(t.decode(0) - exact));
        assert(-2real * span <= t.decode(d) <= 0real);
        product_range(span, t.decode(d), t.decode(s.scale));
        let a = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(
            s.arch,
            d,
            s.scale,
        );
        singleton(mul_rn_f32(s.arch, d, s.scale), a);
        assert(s.argument(i) == a);
        let product = t.decode(d) * t.decode(s.scale);
        assert(abs(t.decode(a) - product) <= abs(t.decode(0) - product));
        assert(t.decode(a) <= 0real);
        if exact == 0real {
            lemma_significand(s.scale);
            lemma_layout(a);
            assert(product == 0real);
            assert(a == 0 || a == t.sign_bit());
            assert(flushed(a) == rat_zero());
        }
        crate::model_proofs::hardware_ex2::existence::lemma_nonpositive(s.arch, a);
        assert forall|y: int| #[trigger]
            ex2_approx_ftz_f32(s.arch, a).allows(y) && flushed(a).num == 0 implies y
            == 0x3f800000 by {
            lemma_ex2_bin(s.arch, a, y);
        }
    }
    assert(s.shifted(k));
    k
}

pub(crate) proof fn product_range(span: real, d: real, scale: real)
    requires
        -2real * span <= d <= 0real,
        scale > 0real,
        Storage::F32.castable(2real * span * scale),
    ensures
        d * scale <= 0real,
        Storage::F32.castable(d * scale),
        d == 0real ==> d * scale == 0real,
{
    assert(-(2real * span * scale) <= d * scale <= 0real) by (nonlinear_arith)
        requires
            -2real * span <= d <= 0real,
            scale > 0real,
    ;
}

} // verus!
}

pub mod drift {
    use crate::model_proofs::hardware_envelope::shift::*;
    use verikernel_model::hardware::scalar::envelope::shift::drift::*;
    use verikernel_model::hardware::scalar::envelope::shift::*;
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::FlatPtxLine;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::positive;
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

pub(crate) open spec fn coefficient() -> real {
    12102203real / 8388608real
}

pub(crate) proof fn scale_cell()
    ensures
        Storage::F32.decode(log2_e_word()) == coefficient(),
        completed::nearest(Cut::point(2real).log().reciprocal()) == log2_e_word(),
{
    verimath_check::model_proofs::rounding::completed::lemma_inverse_log_nearest();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(log2_e_word()) == coefficient()) by (compute);
}

// The relative branch costs at most 2^-18 for either instruction.
pub(crate) proof fn rounded(b: int, x: SpecRat, nz: bool)
    requires
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        rn_cell(Storage::F32, b, x, nz),
        abs(rat_real(x)) <= 64real,
    ensures
        distance(b, x) <= 1real / 262144real,
{
    lemma_cell_error(b, x, nz);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-149) < 1real / 262144real) by (compute);
}

pub(crate) proof fn flush_error(a: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) <= 0real,
    ensures
        rat_real(flushed(a)) <= 0real,
        abs(rat_real(flushed(a)) - Storage::F32.decode(a)) < 1real / 16777216real,
{
    let t = Storage::F32;
    lemma_layout(a);
    if a % t.sign_bit() < 0x00800000 {
        reveal(vstd::arithmetic::power::pow);
        assert({
            let t = Storage::F32;
            &&& rat_real(rat_zero()) == 0real
            &&& t.finite(0x00800000) && t.finite(0x80800000)
            &&& abs(t.decode(0x00800000)) < 1real / 16777216real
            &&& abs(t.decode(0x80800000)) < 1real / 16777216real
        }) by (compute);
        if a >= t.sign_bit() {
            lemma_f32_magnitude_order(a, 0x80800000);
        } else {
            lemma_f32_magnitude_order(a, 0x00800000);
        }
    } else {
        lemma_binary_value(t, a);
    }
}

// Keep this a linear-field statement: the scale is one rational constant.
// The subtraction error is scaled; the multiply rounding and FTZ are not.
pub(crate) proof fn composed_error(exact: real, d: real, a: real, f: real)
    requires
        abs(d - exact) <= 1real / 262144real,
        abs(a - d * coefficient()) <= 1real / 262144real,
        abs(f - a) < 1real / 16777216real,
    ensures
        abs(f - exact * coefficient()) < 1real / 65536real,
{
    let c = 12102203real / 8388608real;
    assert(-1real / 262144real <= d - exact <= 1real / 262144real);
    assert(-1real / 262144real <= a - d * c <= 1real / 262144real);
    assert(-1real / 16777216real < f - a < 1real / 16777216real);
    assert(-1real / 65536real < f - exact * c < 1real / 65536real);
}

pub(crate) proof fn physical(x: Shift, i: int)
    requires
        x.ready(32real),
        x.scale == log2_e_word(),
        0 <= i < x.scores.len(),
    ensures
        ({
            let t = Storage::F32;
            let d = t.decode(x.source(i)) - t.decode(x.maximum());
            let f = rat_real(flushed(x.argument(i)));
            &&& -32real <= d <= 0real
            &&& f <= 0real
            &&& abs(f - d * coefficient()) < 1real / 65536real
        }),
{
    hide(max_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    let t = Storage::F32;
    let m = x.maximum();
    let s = x.source(i);
    crate::model_proofs::hardware_envelope::shift::lemma_shift(x, 32real);
    assert(x.shifted(i));
    crate::model_proofs::hardware_envelope::shift::lemma_maximum(x);
    let exact = t.decode(s) - t.decode(m);
    assert(-32real <= exact <= 0real);
    let d = crate::model_proofs::hardware_rounding::binary::lemma_sub_singleton(x.arch, s, m);
    singleton(sub_rn_f32(x.arch, s, m), d);
    assert(d == x.delta(i));
    rounded(
        d,
        rat_sub(binary_value(t, s), binary_value(t, m)),
        s >= t.sign_bit() && m < t.sign_bit(),
    );
    scale_cell();
    assert(-33real <= t.decode(d) <= 0real);
    product_range(32real, t.decode(d), t.decode(x.scale));
    assert(0real < t.decode(x.scale) <= 3real / 2real);
    assert(-64real <= t.decode(d) * t.decode(x.scale) <= 0real) by (nonlinear_arith)
        requires
            -33real <= t.decode(d) <= 0real,
            0real < t.decode(x.scale) <= 3real / 2real,
    ;
    let a = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(x.arch, d, x.scale);
    singleton(mul_rn_f32(x.arch, d, x.scale), a);
    assert(a == x.argument(i));
    rounded(
        a,
        rat_mul(binary_value(t, d), binary_value(t, x.scale)),
        (d >= t.sign_bit()) != (x.scale >= t.sign_bit()),
    );
    flush_error(a);
    assert(abs(t.decode(d) - exact) <= 1real / 262144real);
    assert(abs(t.decode(a) - t.decode(d) * coefficient()) <= 1real / 262144real);
    composed_error(exact, t.decode(d), t.decode(a), rat_real(flushed(a)));
}

pub(crate) open spec fn lo() -> real {
    16777216real / 24204407real
}

pub(crate) open spec fn hi() -> real {
    16777216real / 24204405real
}

pub(crate) proof fn log_bounds()
    ensures
        ({
            let l = Cut::point(2real).log();
            &&& l.wf()
            &&& Cut::point(lo()).le(l)
            &&& l.le(Cut::point(hi()))
        }),
{
    let x = Cut::point(2real);
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    verimath_check::model_proofs::analysis::limits::lemma_point_order(2real, 1real);
    verimath_check::model_proofs::analysis::logarithm::lemma_log_wf(x);
    verimath_check::model_proofs::analysis::logarithm::lemma_log_above(x, 0real);
    verimath_check::model_proofs::analysis::logarithm::lemma_inverse_log_cell();
    verimath_check::model_proofs::analysis::positive::lemma_inverse_order(x.log(), lo());
    verimath_check::model_proofs::analysis::positive::lemma_inverse_order(x.log(), hi());
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(x.log(), lo());
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(x.log(), hi());
}

// Multiply by a nonnegative magnitude, then restore the argument sign.
pub(crate) proof fn change_base(f: real, d: real)
    requires
        -32real <= d <= 0real,
        f <= 0real,
        abs(f - d * coefficient()) < 1real / 65536real,
    ensures
        ({
            let z = Cut::point(f).mul(Cut::point(2real).log());
            &&& z.wf()
            &&& z.above(d - allowance())
            &&& z.below(d + allowance())
        }),
{
    let l = Cut::point(2real).log();
    let m = Cut::point(-f);
    let p = m.mul(l);
    log_bounds();
    verimath_check::model_proofs::analysis::lemma_point(-f);
    verimath_check::model_proofs::analysis::lemma_point(lo());
    verimath_check::model_proofs::analysis::lemma_point(hi());
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, -f);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(Cut::point(lo()), l, m);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(l, Cut::point(hi()), m);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(lo(), -f);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(hi(), -f);
    verimath_check::model_proofs::analysis::ring::lemma_mul(m, l);
    assert(Cut::point(lo() * (-f)).le(p));
    assert(p.le(Cut::point(hi() * (-f))));
    assert(abs(f - d * (12102203real / 8388608real)) < 1real / 65536real);
    assert(-d - allowance() < (16777216real / 24204407real) * (-f));
    assert((16777216real / 24204405real) * (-f) < -d + allowance());
    verimath_check::model_proofs::analysis::lemma_point(lo() * (-f));
    verimath_check::model_proofs::analysis::lemma_point(hi() * (-f));
    assert(p.above(-d - allowance()));
    assert(!p.above(hi() * (-f)));
    assert(p.below(-d + allowance()));
    verimath_check::model_proofs::analysis::addition::lemma_neg_order(p, d - allowance());
    verimath_check::model_proofs::analysis::addition::lemma_neg_order(p, d + allowance());
    verimath_check::model_proofs::analysis::addition::lemma_neg(p);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(-f, 0real);
    verimath_check::model_proofs::analysis::ring::lemma_mul_neg(m, l);
}

/// Includes masked keys (whose physical source is the maximum) and both zeros.
pub proof fn lemma_drift(x: Shift, i: int)
    requires
        x.ready(32real),
        x.scale == log2_e_word(),
        0 <= i < x.scores.len(),
    ensures
        ({
            let t = Storage::F32;
            let d = t.decode(x.source(i)) - t.decode(x.maximum());
            let z = Cut::point(rat_real(flushed(x.argument(i)))).mul(Cut::point(2real).log());
            &&& z.wf()
            &&& z.above(d - allowance())
            &&& z.below(d + allowance())
        }),
{
    physical(x, i);
    change_base(
        rat_real(flushed(x.argument(i))),
        Storage::F32.decode(x.source(i)) - Storage::F32.decode(x.maximum()),
    );
}

} // verus!
}

pub mod weight_precision {
    use crate::model_proofs::hardware_envelope::envelope::*;
    use verikernel_model::hardware::scalar::envelope::weight::*;
    use verikernel_model::hardware::scalar::envelope::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::scalar as op;
    use verikernel_model::operational::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::exponential;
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

pub(crate) proof fn coefficients(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& 0real <= real_dy(p.ex2_approx_rel) <= 1real / 2048real
            &&& real_dy(p.ex2_approx_abs) <= 1real / 16777216real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90);
        let q = spec_hw_profile(TargetArch::Sm120);
        &&& 0real <= real_dy(p.ex2_approx_rel) <= 1real / 2048real
        &&& real_dy(p.ex2_approx_abs) <= 1real / 16777216real
        &&& 0real <= real_dy(q.ex2_approx_rel) <= 1real / 2048real
        &&& real_dy(q.ex2_approx_abs) <= 1real / 16777216real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

pub(crate) proof fn unit_interval(x: SpecRat)
    requires
        rat_wf(x),
        x.num <= 0,
    ensures
        ex2::ideal(x).wf(),
        ex2::ideal(x).above(0real),
        ex2::ideal(x).le(Cut::point(1real)),
{
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(x);
    lemma_rat_abs(x);
    let l = Cut::point(2real).log();
    let t = Cut::point(rat_real(x));
    let zero = Cut::point(0real);
    verimath_check::model_proofs::analysis::lemma_point(2real);
    verimath_check::model_proofs::analysis::lemma_point(0real);
    verimath_check::model_proofs::analysis::lemma_point(rat_real(x));
    verimath_check::model_proofs::analysis::logarithm::lemma_exp_log(Cut::point(2real));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(zero, l);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(1real, 2real);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(rat_real(x), 0real);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(t, zero, l);
    verimath_check::model_proofs::analysis::ring::lemma_mul_zero(l);
    verimath_check::model_proofs::analysis::ring::lemma_mul(t, l);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(t.mul(l), zero);
}

// Compare the two proposed endpoints after scaling by the positive factors
// from the enclosure. No reciprocal of the output or of the ideal is needed.
pub(crate) proof fn endpoints(y: real, r: real, a: real)
    requires
        y >= 0real,
        0real <= r <= 1real / 2048real,
        a <= 1real / 16777216real,
    ensures
        ({
            let d = y / 1024real + 1real / 8388608real;
            &&& y + a <= (y + d) * (1real - r)
            &&& (y - d) * (1real + r) <= y - a
        }),
{
    assert(0real <= y * r <= y / 2048real) by (nonlinear_arith)
        requires
            y >= 0real,
            0real <= r <= 1real / 2048real,
    ;
    let d = y / 1024real + 1real / 8388608real;
    assert((y + d) * (1real - r) == y + d - y * r - d * r) by (nonlinear_arith);
    assert((y - d) * (1real + r) == y - d + y * r - d * r) by (nonlinear_arith);
    assert(0real <= d * r <= d / 2048real) by (nonlinear_arith)
        requires
            d >= 0real,
            0real <= r <= 1real / 2048real,
    ;
}

pub(crate) proof fn charge(z: Cut, y: real, r: real, a: real)
    requires
        z.wf(),
        z.le(Cut::point(1real)),
        y >= 0real,
        0real <= r <= 1real / 2048real,
        a <= 1real / 16777216real,
        z.mul(Cut::point(1real - r)).le(Cut::point(y + a)),
        Cut::point(y - a).le(z.mul(Cut::point(1real + r))),
    ensures
        y <= 129real / 128real,
        z.sub(Cut::point(y)).abs().le(Cut::point(y / 1024real + 1real / 8388608real)),
{
    let d = y / 1024real + 1real / 8388608real;
    let lo = y - d;
    let hi = y + d;
    let m = 1real - r;
    let p = 1real + r;
    endpoints(y, r, a);
    verimath_check::model_proofs::analysis::lemma_point(m);
    verimath_check::model_proofs::analysis::lemma_point(p);
    verimath_check::model_proofs::analysis::lemma_point(1real);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, m);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, p);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(
        z,
        Cut::point(1real),
        Cut::point(p),
    );
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(1real, p);
    assert(Cut::point(y - a).le(Cut::point(p)));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(y - a, p);
    verimath_check::model_proofs::analysis::lemma_point(lo);
    verimath_check::model_proofs::analysis::lemma_point(hi);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(lo * p, y - a);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(y + a, hi * m);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(lo, p);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(hi, m);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(Cut::point(lo), z, Cut::point(p));
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(z, Cut::point(hi), Cut::point(m));
    assert(Cut::point(lo).le(z));
    assert(z.le(Cut::point(hi)));
    let e = z.sub(Cut::point(y));
    verimath_check::model_proofs::analysis::lemma_point(y);
    verimath_check::model_proofs::analysis::lemma_point(d);
    verimath_check::model_proofs::analysis::lemma_point(-d);
    verimath_check::model_proofs::analysis::addition::lemma_sub(z, Cut::point(y));
    verimath_check::model_proofs::analysis::addition::lemma_add_points(-d, y);
    verimath_check::model_proofs::analysis::addition::lemma_add_points(d, y);
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        Cut::point(-d),
        e,
        Cut::point(y),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_order(
        e,
        Cut::point(d),
        Cut::point(y),
    );
    verimath_check::model_proofs::analysis::addition::lemma_neg(e);
    verimath_check::model_proofs::analysis::addition::lemma_neg_order(e, d);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(e, -d);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(e.neg(), d);
}

/// For any allowed result of a nonpositive flushed argument. The additive
/// term covers the underflow tail independently of the size of the word.
pub proof fn lemma_precision(arch: TargetArch, a: int, w: int)
    requires
        flushed(a).num <= 0,
        ex2_approx_ftz_f32(arch, a).allows(w),
    ensures
        Storage::F32.finite(a),
        Storage::F32.finite(w),
        flushed(a).num == 0 ==> w == 0x3f800000,
        ({
            let z = ex2::ideal(flushed(a));
            let y = Storage::F32.decode(w);
            &&& z.wf()
            &&& z.above(0real)
            &&& z.nonnegative()
            &&& z.le(Cut::point(1real))
            &&& 0real <= y <= 129real / 128real
            &&& z.sub(Cut::point(y)).abs().le(Cut::point(y / 1024real + 1real / 8388608real))
        }),
{
    let t = Storage::F32;
    let x = flushed(a);
    let p = spec_hw_profile(arch);
    let y = binary_value(t, w);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    lemma_ex2_bin(arch, a, w);
    lemma_binary_value(t, a);
    lemma_binary_value(t, w);
    unit_interval(x);
    if x.num % (x.den as int) == 0 {
        crate::model_proofs::hardware_envelope::bin::integral(x);
        crate::model_proofs::hardware_ex2::ex2::lemma_enclosure_point(
            p,
            x,
            dy_int_to_rat(1, x.num / (x.den as int)),
            y,
        );
    }
    assert(ex2::enclosure(p, x, ex2::ideal(x), y));
    lemma_rat_compare(rat_zero(), y);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    coefficients(arch);
    charge(ex2::ideal(x), t.decode(w), real_dy(p.ex2_approx_rel), real_dy(p.ex2_approx_abs));
}

} // verus!
}
