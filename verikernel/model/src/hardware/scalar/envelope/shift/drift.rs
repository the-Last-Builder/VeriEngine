//! Error before Ex2: two RN instructions, input FTZ and change of base.
use super::*;
use verimath_model::analysis::{addition, exponential, logarithm, positive};
use verimath_model::rounding::interval::completed;

mod controls;

verus! {

pub open spec fn log2_e_word() -> int {
    0x3fb8aa3b
}

pub open spec fn allowance() -> real {
    1real / 4096real
}

spec fn coefficient() -> real {
    12102203real / 8388608real
}

proof fn scale_cell()
    ensures
        Storage::F32.decode(log2_e_word()) == coefficient(),
        completed::nearest(Cut::point(2real).log().reciprocal()) == log2_e_word(),
{
    completed::lemma_inverse_log_nearest();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(log2_e_word()) == coefficient()) by (compute);
}

// The relative branch costs at most 2^-18 for either instruction.
proof fn rounded(b: int, x: SpecRat, nz: bool)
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

proof fn flush_error(a: int)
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
proof fn composed_error(exact: real, d: real, a: real, f: real)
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

proof fn physical(x: Shift, i: int)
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
    x.lemma_shift(32real);
    assert(x.shifted(i));
    x.lemma_maximum();
    let exact = t.decode(s) - t.decode(m);
    assert(-32real <= exact <= 0real);
    let d = rounding::binary::lemma_sub_singleton(x.arch, s, m);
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
    let a = rounding::binary::lemma_mul_singleton(x.arch, d, x.scale);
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

spec fn lo() -> real {
    16777216real / 24204407real
}

spec fn hi() -> real {
    16777216real / 24204405real
}

proof fn log_bounds()
    ensures
        ({
            let l = Cut::point(2real).log();
            &&& l.wf()
            &&& Cut::point(lo()).le(l)
            &&& l.le(Cut::point(hi()))
        }),
{
    let x = Cut::point(2real);
    analysis::lemma_point(2real);
    exponential::lemma_exp_zero();
    limits::lemma_point_order(2real, 1real);
    logarithm::lemma_log_wf(x);
    logarithm::lemma_log_above(x, 0real);
    logarithm::lemma_inverse_log_cell();
    positive::lemma_inverse_order(x.log(), lo());
    positive::lemma_inverse_order(x.log(), hi());
    limits::lemma_endpoints(x.log(), lo());
    limits::lemma_endpoints(x.log(), hi());
}

// Multiply by a nonnegative magnitude, then restore the argument sign.
proof fn change_base(f: real, d: real)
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
    analysis::lemma_point(-f);
    analysis::lemma_point(lo());
    analysis::lemma_point(hi());
    limits::lemma_point_order(0real, -f);
    ring::lemma_mul_order(Cut::point(lo()), l, m);
    ring::lemma_mul_order(l, Cut::point(hi()), m);
    ring::lemma_mul_points(lo(), -f);
    ring::lemma_mul_points(hi(), -f);
    ring::lemma_mul(m, l);
    assert(Cut::point(lo() * (-f)).le(p));
    assert(p.le(Cut::point(hi() * (-f))));
    assert(abs(f - d * (12102203real / 8388608real)) < 1real / 65536real);
    assert(-d - allowance() < (16777216real / 24204407real) * (-f));
    assert((16777216real / 24204405real) * (-f) < -d + allowance());
    analysis::lemma_point(lo() * (-f));
    analysis::lemma_point(hi() * (-f));
    assert(p.above(-d - allowance()));
    assert(!p.above(hi() * (-f)));
    assert(p.below(-d + allowance()));
    addition::lemma_neg_order(p, d - allowance());
    addition::lemma_neg_order(p, d + allowance());
    addition::lemma_neg(p);
    addition::lemma_add_points(-f, 0real);
    ring::lemma_mul_neg(m, l);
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
