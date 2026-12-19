//! Construct one admissible word without choosing a nearest representation of
//! a completed real. Execution remains free to select any allowed word.
use super::*;
use crate::ir::FlatPtxLine;
use crate::operational::*;
use envelope::{bin, weight, RationalRange};

verus! {

proof fn budget(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& 1real / 4194304real <= real_dy(p.ex2_approx_rel) < 1real
            &&& two(-126) <= real_dy(p.ex2_approx_abs)
            &&& two(-126) > 0real
            &&& rat_real(rat_zero()) == 0real
            &&& rat_real(rat_one()) == 1real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90);
        &&& 1real / 4194304real <= real_dy(p.ex2_approx_rel) < 1real
        &&& two(-126) <= real_dy(p.ex2_approx_abs)
        &&& two(-126) > 0real
        &&& rat_real(rat_zero()) == 0real
        &&& rat_real(rat_one()) == 1real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

// A normal exponent and its integer significand determine an actual word.
proof fn encode(e: int, j: int) -> (word: int)
    requires
        -126 <= e <= 0,
        8388608 <= j < 16777216,
    ensures
        ftz_outputs().contains(word),
        Storage::F32.finite(word),
        Storage::F32.decode(word) == j as real * two(e - 23),
        e == 0 && j == 8388608 ==> word == 0x3f800000,
{
    let t = Storage::F32;
    let word = (e + 127) * 8388608 + j - 8388608;
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    lemma_layout(word);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(Storage::F32.fraction_bits()) == 8388608 && pow2(23) == 8388608) by (compute);
    assert(word / 8388608 == e + 127 && word % 8388608 == j - 8388608);
    assert(Storage::F32.sign_bit() / (2 * pow2(Storage::F32.fraction_bits()) as int) == 128)
        by (compute);
    let m = j as real;
    let b = two(e);
    let d = two(e - 23);
    lemma_two_shift(e - 23, 23);
    assert(t.decode(word) == (1real + (m - 8388608real) / 8388608real) * b);
    assert((1real + (m - 8388608real) / 8388608real) * b == m * d) by (nonlinear_arith)
        requires
            b == 8388608real * d,
    ;
    word
}

// The completed grid has cells (lo, lo + d]. At the exact left bin
// boundary the preceding grid point is outside this bin. Use the boundary
// itself then, including at the smallest normal and at exactly one.
proof fn normal(z: Cut, e: int) -> (word: int)
    requires
        z.wf(),
        -126 <= e <= 0,
        Cut::point(two(e)).le(z),
        z.le(Cut::point(two(e + 1))),
    ensures
        ftz_outputs().contains(word),
        Storage::F32.finite(word),
        e == 0 && z.le(Cut::point(two(e))) ==> word == 0x3f800000,
        ({
            let n = (23 - e) as nat;
            let lo = limits::approximation(z, n);
            let d = two(e - 23);
            &&& z.above(lo) && !z.above(lo + d)
            &&& 0real < d && 4194304real * d <= lo
            &&& lo <= Storage::F32.decode(word) <= lo + d
        }),
{
    let n = (23 - e) as nat;
    let d = two(e - 23);
    let k = limits::grid_index(z, n);
    let lo = limits::approximation(z, n);
    limits::lemma_approximation(z, n);
    lemma_two_shift(e - 23, 23);
    lemma_scale(e);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(23) == 8388608) by (compute);
    assert(two(e) == 8388608real * d && two(e + 1) == 16777216real * d);
    assert(lo == k as real * d);
    assert(two(e) <= lo + d && lo < two(e + 1));
    assert(8388607real <= (k as real) < 16777216real && 4194304real * d <= lo) by (nonlinear_arith)
        requires
            d > 0real,
            lo == k as real * d,
            8388608real * d <= lo + d,
            lo < 16777216real * d,
    ;
    let j = if k < 8388608 {
        8388608int
    } else {
        k
    };
    let word = encode(e, j);
    if k < 8388608 {
        assert(k == 8388607);
        assert(lo == 8388607real * d);
    } else {
        assert(lo >= 8388608real * d) by (nonlinear_arith)
            requires
                k >= 8388608,
                d > 0real,
                lo == k as real * d,
        ;
    }
    word
}

// The same two inequalities cover the whole tail and every normal grid
// cell. No lower bound on z is needed to absorb the tail in the absolute term.
proof fn enclose(arch: TargetArch, x: SpecRat, z: Cut, word: int, lo: real, hi: real)
    requires
        rat_wf(x),
        z.wf(),
        z.above(lo),
        !z.above(hi),
        Storage::F32.finite(word),
        0real <= lo <= Storage::F32.decode(word) <= hi,
        hi <= two(-126) || 4194304real * (hi - lo) <= lo,
        rat_real(x) >= 0real ==> word == 0x3f800000,
    ensures
        enclosure(spec_hw_profile(arch), x, z, binary_value(Storage::F32, word)),
{
    let p = spec_hw_profile(arch);
    let y = binary_value(Storage::F32, word);
    let v = rat_real(y);
    let r = real_dy(p.ex2_approx_rel);
    let a = real_dy(p.ex2_approx_abs);
    budget(arch);
    lemma_binary_value(Storage::F32, word);
    lemma_rat_compare(rat_zero(), y);
    lemma_rat_compare(rat_zero(), x);
    if rat_real(x) >= 0real {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0x3f800000) == 1real) by (compute);
        let rel = dy_to_rat(p.ex2_approx_rel);
        let add = dy_to_rat(p.ex2_approx_abs);
        lemma_dy_to_rat_def(p.ex2_approx_rel);
        lemma_dy_to_rat_def(p.ex2_approx_abs);
        lemma_rat_add(rel, add);
        lemma_rat_sub(rat_one(), rat_add(rel, add));
        lemma_rat_compare(rat_sub(rat_one(), rat_add(rel, add)), y);
    }
    assert(hi * (1real - r) <= v + a && v - a <= lo * (1real + r)) by (nonlinear_arith)
        requires
            0real <= lo <= v <= hi,
            hi <= a || 4194304real * (hi - lo) <= lo,
            1real / 4194304real <= r < 1real,
            a >= 0real,
    ;
    scale_bracket(z, lo, hi, 1real - r, v + a);
    scale_bracket(z, lo, hi, 1real + r, v - a);
}

// The integral filter uses a rational point, not a completed exponential.
// Relate that point directly to the same power-of-two bin, even when the
// input exponent is too negative to fit in the bounded CoreDy format.
pub(super) proof fn integral(e: int)
    requires
        e <= 0,
    ensures
        rat_wf(dy_int_to_rat(1, e)),
        rat_real(dy_int_to_rat(1, e)) == two(e),
        0real < two(e) < two(e + 1),
        e < -126 ==> two(e) <= two(-126),
{
    lemma_dy_int_to_rat_def(1, e);
    lemma_scale(e);
    if e == 0 {
        reveal(vstd::arithmetic::power::pow);
        reveal(dy_int_to_rat);
        assert(rat_real(dy_int_to_rat(1, 0)) == two(0)) by (compute);
    } else {
        let z = dy_int_to_rat(1, e);
        let d = pow2((-e) as nat);
        assert(z.num as real / z.den as real == 1real / d as real) by (nonlinear_arith)
            requires
                z.num == 1,
                z.den == d,
                d > 0,
        ;
    }
    if e < -126 {
        let n = (-126 - e) as nat;
        lemma_two_shift(e, n);
        lemma_pow2_pos(n);
        let b = two(e);
        let k = pow2(n) as real;
        assert(b <= k * b) by (nonlinear_arith)
            requires
                b > 0real,
                k >= 1real,
        ;
    }
}

proof fn endpoint(d: CoreDy)
    requires
        d.m == 1,
    ensures
        real_dy(d) == two(d.e as int),
{
    lemma_dy_scale(d);
    let m = d.m as real;
    let b = two(d.e as int);
    assert(m * b == b) by (nonlinear_arith)
        requires
            m == 1real,
    ;
}

proof fn fractional(x: SpecRat)
    requires
        rat_wf(x),
        x.num % (x.den as int) != 0,
        x.num / (x.den as int) < 0,
    ensures
        ({
            let z = ideal(x);
            let e = x.num / (x.den as int);
            &&& z.wf() && z.above(0real)
            &&& e < -126 ==> z.le(Cut::point(two(-126)))
            &&& e >= -126 ==> Cut::point(two(e)).le(z) && z.le(Cut::point(two(e + 1)))
        }),
{
    lemma_ideal(x);
    bin::lemma_ideal_bin(x);
    let b = bin::ideal_bin(x);
    endpoint(b.hi);
    if x.num / (x.den as int) >= -126 {
        endpoint(b.lo);
    }
}

/// Includes both zero signs and all flushed inputs. The existential is the
/// exact premise of `weight::lemma_execute` and `weight::lemma_bracket`.
pub proof fn lemma_nonpositive(arch: TargetArch, a: int) -> (word: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.decode(a) <= 0real || a % Storage::F32.sign_bit() < 0x00800000,
    ensures
        ex2_approx_ftz_f32(arch, a).allows(word),
        exists|y: int| ex2_approx_ftz_f32(arch, a).allows(y),
        Storage::F32.finite(word),
        ftz_outputs().contains(word),
        envelope::flushed(a).num == 0 ==> word == 0x3f800000,
{
    let t = Storage::F32;
    let x = envelope::flushed(a);
    lemma_binary_value(t, a);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    lemma_rat_abs(x);
    assert(x.num <= 0);
    let e = x.num / (x.den as int);
    let rem = x.num % (x.den as int);
    if x.num == 0 {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, x.den as int, 0, 0);
    } else {
        let d = x.den as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x.num, d);
        vstd::arithmetic::div_mod::lemma_mod_bound(x.num, d);
        assert(e < 0) by (nonlinear_arith)
            requires
                x.num < 0,
                d > 0,
                rem >= 0,
                x.num == d * e + rem,
        ;
    }
    let point = dy_int_to_rat(1, e);
    let z = if rem == 0 {
        Cut::point(rat_real(point))
    } else {
        ideal(x)
    };
    if rem == 0 {
        integral(e);
        analysis::lemma_point(two(e));
        limits::lemma_point_order(two(e), two(e + 1));
        limits::lemma_point_order(two(e), two(-126));
    } else {
        fractional(x);
    }
    let word = if e < -126 {
        lemma_layout(0);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0) == 0real) by (compute);
        enclose(arch, x, z, 0, 0real, two(-126));
        0int
    } else {
        let w = normal(z, e);
        let lo = limits::approximation(z, (23 - e) as nat);
        enclose(arch, x, z, w, lo, lo + two(e - 23));
        w
    };
    if rem == 0 {
        lemma_binary_value(t, word);
        lemma_enclosure_point(spec_hw_profile(arch), x, point, binary_value(t, word));
    }
    broadcast use ScalarResult::lemma_from_codes;

    assert(ex2_approx_ftz_f32(arch, a).allows(word));
    word
}

/// No nonempty-filter or choice-stream premise, even on the masked path.
pub proof fn lemma_weight(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: weight::Registers,
    a: int,
    masked: bool,
)
    requires
        regs.ready(lines, s, a, masked),
        Storage::F32.finite(a),
        Storage::F32.decode(a) <= 0real || a % Storage::F32.sign_bit() < 0x00800000,
    ensures
        regs.committed(lines, ctx, s, a, masked),
        regs.bounded(
            lines,
            ctx,
            s,
            a,
            masked,
            RationalRange::dyadic(bin::ideal_bin(envelope::flushed(a))),
        ),
{
    hide(ex2_approx_ftz_f32);
    lemma_nonpositive(ctx.target_arch, a);
    weight::lemma_execute(lines, ctx, s, regs, a, masked);
}

/// Neither an invalid source nor an out-of-profile exponent can advance to
/// the selection, regardless of what its mask would have chosen.
pub proof fn lemma_unsupported(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: weight::Registers,
    a: int,
)
    requires
        regs.fetched(lines, s, a),
        !Storage::F32.finite(a) || envelope::flushed(a).num / (envelope::flushed(a).den as int)
            >= 128,
    ensures
        ex2_approx_ftz_f32(ctx.target_arch, a) is Unsupported,
        !spec_is_next(lines, ctx, s),
        spec_step(lines, ctx, s) == StepOutcome::Faulted(s, StepFault::UnsupportedScalar),
{
    weight::lemma_exponent(lines, ctx, s, regs, a);
}

} // verus!
