//! Verified proof lemmas for `verikernel_model::hardware::scalar::packed`.
use verikernel_model::hardware::scalar::packed::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::operational::*;
use verikernel_model::warp::rounds::*;
use verikernel_model::warp::*;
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

pub(crate) proof fn layout(b: int)
    ensures
        Storage::Bf16.sign_bit() == 32768,
        Storage::Bf16.finite(b) == (0 <= b <= 0x7f7f || 0x8000 <= b <= 0xff7f),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.sign_bit() == 32768 && pow2(Storage::Bf16.bits()) == 65536) by (compute);
}

pub(crate) open spec fn mag(b: int) -> real {
    abs(Storage::Bf16.decode(b))
}

pub(crate) open spec fn gap(e: int) -> real {
    two(
        if e == 0 {
            -126
        } else {
            e - 127
        },
    ) / 128real
}

pub(crate) proof fn significand(b: int)
    requires
        Storage::Bf16.finite(b),
    ensures
        Storage::Bf16.decode(b) == (if b >= 32768 {
            -mag(b)
        } else {
            mag(b)
        }),
        ({
            let m = b % 32768;
            let e = m / 128;
            let s = m % 128 + if e == 0 {
                0int
            } else {
                128
            };
            &&& gap(e) > 0real
            &&& mag(b) == s as real * gap(e)
            &&& e != 0 ==> 128real * gap(e) <= mag(b)
        }),
{
    layout(b);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(Storage::Bf16.fraction_bits()) == 128) by (compute);
    let e = (b % 32768) / 128;
    let f = ((b % 32768) % 128) as real;
    let k = if e == 0 {
        -126
    } else {
        e - 127
    };
    lemma_scale(k);
    let scale = two(k);
    assert(Storage::Bf16.sign_bit() / (2 * pow2(Storage::Bf16.fraction_bits()) as int) == 128);
    let v = if e == 0 {
        f / 128real * scale
    } else {
        (1real + f / 128real) * scale
    };
    assert(Storage::Bf16.decode(b) == if b >= 32768 {
        -v
    } else {
        v
    });
    assert(gap(e) > 0real && 0real <= f * gap(e) && f / 128real * scale == f * gap(e) && (1real + f
        / 128real) * scale == (128real + f) * gap(e) && (128real + f) * gap(e) >= 128real * gap(e))
        by (nonlinear_arith)
        requires
            f >= 0real,
            scale > 0real,
            gap(e) == scale / 128real,
    ;
}

// A carry between normal binades doubles the step only *after* the carry.
// Subnormals and the first normal binade have the same step.
pub(crate) proof fn adjacent(b: int)
    requires
        Storage::Bf16.finite(b),
        Storage::Bf16.finite(b + 1),
    ensures
        mag(b) < mag(b + 1),
        mag(b + 1) - mag(b) == 2real * two(-134) || 128real * (mag(b + 1) - mag(b)) <= mag(b),
{
    layout(b);
    layout(b + 1);
    significand(b);
    significand(b + 1);
    let m = b % 32768;
    let e = m / 128;
    let f = m % 128;
    let s = f + if e == 0 {
        0int
    } else {
        128
    };
    assert((b + 1) % 32768 == m + 1);
    if f == 127 {
        assert((m + 1) / 128 == e + 1 && (m + 1) % 128 == 0);
        assert(mag(b + 1) == 128real * gap(e + 1));
        if e != 0 {
            lemma_scale(e - 127);
            assert(gap(e + 1) == 2real * gap(e));
            assert(mag(b) == 255real * gap(e));
        } else {
            assert(mag(b) == 127real * gap(e));
        }
    } else {
        assert((m + 1) / 128 == e && (m + 1) % 128 == f + 1);
        assert((s + 1) as real * gap(e) == s as real * gap(e) + gap(e)) by (nonlinear_arith);
        assert(mag(b + 1) == (s + 1) as real * gap(e));
    }
    assert(mag(b + 1) == mag(b) + gap(e));
    if e == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(gap(0) == 2real * two(-134)) by (compute);
    }
}

pub(crate) proof fn bracket(b: int, m: real) -> (lo: int)
    requires
        Storage::Bf16.finite(b),
        mag(b) <= m,
    ensures
        Storage::Bf16.finite(lo),
        (lo >= 32768) == (b >= 32768),
        mag(lo) <= m,
        Storage::Bf16.finite(lo + 1) ==> m < mag(lo + 1),
    decreases 65536 - b,
{
    layout(b);
    layout(b + 1);
    if Storage::Bf16.finite(b + 1) && mag(b + 1) <= m {
        bracket(b + 1, m)
    } else {
        b
    }
}

pub(crate) open spec fn err(b: int, x: SpecRat) -> SpecRat {
    rat_abs(rat_sub(binary_value(Storage::Bf16, b), x))
}

pub(crate) proof fn distance_to(b: int, x: SpecRat)
    requires
        Storage::Bf16.finite(b),
        rat_wf(x),
        (b >= 32768) == (x.num < 0) || x.num == 0,
    ensures
        rat_wf(err(b, x)),
        rat_real(err(b, x)) == abs(mag(b) - abs(rat_real(x))),
{
    significand(b);
    lemma_binary_value(Storage::Bf16, b);
    lemma_rat_abs(x);
    lemma_rat_sub(binary_value(Storage::Bf16, b), x);
    lemma_rat_abs(rat_sub(binary_value(Storage::Bf16, b), x));
}

pub(crate) proof fn winner(x: SpecRat, negative_zero: bool) -> (b: int)
    requires
        rat_wf(x),
        Storage::Bf16.castable(rat_real(x)),
    ensures
        rn_cell(Storage::Bf16, b, x, negative_zero),
        256real * rat_real(err(b, x)) <= abs(rat_real(x)) || rat_real(err(b, x)) <= two(-134),
{
    let t = Storage::Bf16;
    let neg = x.num < 0 || (x.num == 0 && negative_zero);
    let z = if neg {
        32768int
    } else {
        0
    };
    let m = abs(rat_real(x));
    layout(z);
    assert(mag(z) == 0real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(mag(0) == 0real && mag(32768) == 0real) by (compute);
    }
    let lo = bracket(z, m);
    let hi = lo + 1;
    layout(lo);
    layout(hi);
    distance_to(lo, x);
    if t.finite(hi) {
        adjacent(lo);
        distance_to(hi, x);
        lemma_rat_compare(err(lo, x), err(hi, x));
        lemma_rat_compare(err(hi, x), err(lo, x));
    } else {
        // Castability stops strictly before the outer midpoint.
        reveal(vstd::arithmetic::power::pow);
        assert(mag(0x7f7f) == two(128) - 2real * two(119) && mag(0xff7f) == mag(0x7f7f) && 256real
            * two(119) <= mag(0x7f7f)) by (compute);
    }
    if !t.finite(hi) || rat_lt(err(lo, x), err(hi, x)) || (lo % 2 == 0 && rat_le(
        err(lo, x),
        err(hi, x),
    )) {
        if lo % 32768 != 0 {
            layout(lo - 1);
            adjacent(lo - 1);
            distance_to(lo - 1, x);
            lemma_rat_compare(err(lo, x), err(lo - 1, x));
        }
        lo
    } else {
        if t.finite(hi + 1) {
            layout(hi + 1);
            adjacent(hi);
            distance_to(hi + 1, x);
            lemma_rat_compare(err(hi, x), err(hi + 1, x));
        }
        hi
    }
}

pub(crate) proof fn profile(arch: TargetArch, b: int, x: SpecRat)
    requires
        rat_wf(x),
        Storage::Bf16.finite(b),
        256real * rat_real(err(b, x)) <= abs(rat_real(x)) || rat_real(err(b, x)) <= two(-134),
    ensures
        spec_hw_bf16_cast_axiom(spec_hw_profile(arch), x, binary_value(Storage::Bf16, b)),
{
    let p = spec_hw_profile(arch);
    let rel = dy_to_rat(p.bf16_cast_rel);
    let sub = dy_to_rat(p.bf16_cast_abs);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(rat_wf(rel) && rat_wf(sub) && rat_real(rel) == 1real / 256real && rat_real(sub) == two(
        -134,
    ) && two(-134) > 0real) by {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(8) == 256 && pow2(134) > 0 && two(-134) > 0real) by (compute);
    }
    lemma_binary_value(Storage::Bf16, b);
    lemma_rat_sub(binary_value(Storage::Bf16, b), x);
    lemma_rat_abs(rat_sub(binary_value(Storage::Bf16, b), x));
    lemma_rat_abs(x);
    lemma_rat_mul(rel, rat_abs(x));
    lemma_rat_add(rat_mul(rel, rat_abs(x)), sub);
    let d = rat_real(err(b, x));
    let m = abs(rat_real(x));
    assert(d <= rat_real(rel) * m + rat_real(sub)) by (nonlinear_arith)
        requires
            rat_real(rel) == 1real / 256real,
            rat_real(sub) > 0real,
            m >= 0real,
            256real * d <= m || d <= rat_real(sub),
    ;
    lemma_rat_compare(err(b, x), rat_add(rat_mul(rel, rat_abs(x)), sub));
}

pub(crate) proof fn half_exists(arch: TargetArch, a: int) -> (b: int)
    requires
        castable(a),
    ensures
        0 <= b < 65536,
        cvt_rn_bf16_f32(arch, a).allows(b),
{
    lemma_binary_value(Storage::F32, a);
    let x = binary_value(Storage::F32, a);
    let b = winner(x, a >= Storage::F32.sign_bit());
    profile(arch, b, x);
    layout(b);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    b
}

pub proof fn lemma_packed_exists(arch: TargetArch, hi: int, lo: int) -> (word: int)
    requires
        castable(hi),
        castable(lo),
    ensures
        cvt_rn_bf16x2_f32(arch, hi, lo).allows(word),
{
    hide(cvt_rn_bf16_f32);
    let h = half_exists(arch, hi);
    let l = half_exists(arch, lo);
    let word = h * 65536 + l;
    assert(word / 65536 == h && word % 65536 == l);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    word
}

// Within a sign, finite BF16 encodings have strictly increasing magnitude.
pub(crate) proof fn magnitude_order(a: int, b: int)
    requires
        Storage::Bf16.finite(a),
        Storage::Bf16.finite(b),
        (a >= 32768) == (b >= 32768),
        a < b,
    ensures
        mag(a) < mag(b),
    decreases b - a,
{
    layout(a);
    layout(b);
    layout(a + 1);
    adjacent(a);
    if a + 1 < b {
        magnitude_order(a + 1, b);
    }
}

/// An exactly representable operand has no conversion error. This is value
/// equality: a zero witness does not determine the sign of the result bits.
pub proof fn lemma_exact(arch: TargetArch, a: int, b: int, witness: int)
    requires
        rounded(arch, a, b),
        Storage::Bf16.finite(witness),
        Storage::F32.decode(a) == Storage::Bf16.decode(witness),
    ensures
        Storage::Bf16.decode(b) == Storage::F32.decode(a),
{
    let x = binary_value(Storage::F32, a);
    lemma_binary_value(Storage::F32, a);
    layout(b);
    layout(witness);
    // Compare on the result's side of zero, even for the other signed zero.
    let c = witness % 32768 + if b >= 32768 {
        32768int
    } else {
        0int
    };
    layout(c);
    assert(mag(c) == mag(witness)) by {
        // Changing the high bit preserves the exponent and fraction, even at zero.
        let sign = if b >= 32768 {
            1int
        } else {
            0int
        };
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            c,
            32768,
            sign,
            witness % 32768,
        );
        assert(c % 32768 == witness % 32768);
        significand(witness);
        significand(c);
    }
    assert(mag(witness) == abs(rat_real(x)));
    distance_to(b, x);
    if b < c {
        layout(b + 1);
        adjacent(b);
        if b + 1 < c {
            magnitude_order(b + 1, c);
        }
        distance_to(b + 1, x);
        lemma_rat_compare(err(b, x), err(b + 1, x));
        assert(false);
    } else if c < b {
        layout(b - 1);
        adjacent(b - 1);
        if c < b - 1 {
            magnitude_order(c, b - 1);
        }
        distance_to(b - 1, x);
        lemma_rat_compare(err(b, x), err(b - 1, x));
        assert(mag(c) <= mag(b - 1) && mag(b - 1) < mag(b));
        assert(rat_real(err(b - 1, x)) < rat_real(err(b, x)));
        assert(false);
    }
    lemma_binary_value(Storage::Bf16, b);
    lemma_rat_sub(binary_value(Storage::Bf16, b), x);
    lemma_rat_abs(rat_sub(binary_value(Storage::Bf16, b), x));
}

pub proof fn lemma_packed_halves(arch: TargetArch, hi: int, lo: int, word: int)
    requires
        cvt_rn_bf16x2_f32(arch, hi, lo).allows(word),
    ensures
        0 <= word < 0x100000000,
        rounded(arch, hi, word / 65536),
        rounded(arch, lo, word % 65536),
{
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    assert(cvt_rn_bf16_f32(arch, hi).allows(word / 65536));
    assert(cvt_rn_bf16_f32(arch, lo).allows(word % 65536));
    lemma_binary_value(Storage::F32, hi);
    lemma_binary_value(Storage::F32, lo);
}

/// No coupling or tie-breaking across lanes: any tuple of admitted words
/// can be committed at this same fetch.
pub proof fn lemma_commit(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shadows: Seq<Map<(u32, int), Cut>>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
    codes: Seq<int>,
) -> (out: (WarpState, Seq<Map<(u32, int), Cut>>))
    requires
        ready(lines, contexts, pre, shadows, dst, hi, lo),
        codes.len() == 32,
        forall|l: int|
            0 <= l < 32 ==> response(contexts[l], pre.threads[l], hi, lo).allows(
                #[trigger] codes[l],
            ),
    ensures
        step(lines, contexts, pre, shadows, dst, hi, lo, out.0, out.1),
        forall|l: int|
            0 <= l < 32 ==> spec_current_r(#[trigger] out.0.threads[l], dst) == Ok(codes[l]),
{
    hide(cvt_rn_bf16x2_f32);
    let threads = Seq::new(32, |l: int| write(pre.threads[l], dst, codes[l]));
    let after = Seq::new(
        32,
        |l: int| project(pre.threads[l], pre.ideals[l], shadows[l], dst, hi, lo),
    );
    assert forall|l: int| 0 <= l < 32 implies spec_current_r(#[trigger] threads[l], dst) == Ok(
        codes[l],
    ) by {
        assert(dst.id < pre.threads[l].r.len());
    }
    (WarpState { threads, ..pre }, after)
}

pub proof fn lemma_progress(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shadows: Seq<Map<(u32, int), Cut>>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
) -> (out: (WarpState, Seq<Map<(u32, int), Cut>>))
    requires
        ready(lines, contexts, pre, shadows, dst, hi, lo),
    ensures
        step(lines, contexts, pre, shadows, dst, hi, lo, out.0, out.1),
{
    hide(cvt_rn_bf16x2_f32);
    let codes = Seq::new(
        32,
        |l: int| choose|word: int| response(contexts[l], pre.threads[l], hi, lo).allows(word),
    );
    assert forall|l: int| 0 <= l < 32 implies response(contexts[l], pre.threads[l], hi, lo).allows(
        #[trigger] codes[l],
    ) by {
        let s = pre.threads[l];
        let w = lemma_packed_exists(
            contexts[l].target_arch,
            spec_current_f(s, hi)->Ok_0,
            spec_current_f(s, lo)->Ok_0,
        );
        assert(response(contexts[l], s, hi, lo).allows(w));
    }
    lemma_commit(lines, contexts, pre, shadows, dst, hi, lo, codes)
}

pub proof fn lemma_lane(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    shadows: Seq<Map<(u32, int), Cut>>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
    post: WarpState,
    after: Seq<Map<(u32, int), Cut>>,
    l: int,
) -> (word: int)
    requires
        step(lines, contexts, pre, shadows, dst, hi, lo, post, after),
        0 <= l < 32,
    ensures
        post.traces == pre.traces,
        post.ideals == pre.ideals,
        ({
            let s = pre.threads[l];
            let t = post.threads[l];
            let v = pre.ideals[l];
            &&& lines[s.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 { dst_r: dst, hi_f: hi, lo_f: lo },
            })
            &&& contexts[l].target_arch == contexts[0].target_arch
            &&& spec_state_well_formed(t)
            &&& t == spec_with_pc(spec_set_r(s, dst.id, word), s.pc + 1)
            &&& t.scalar_ordinal == s.scalar_ordinal && t.mem == s.mem
            &&& spec_current_r(t, dst) == Ok(word)
            &&& 0 <= word < 0x100000000
            &&& spec_current_f(s, hi) matches Ok(a) && rounded(
                contexts[l].target_arch,
                a,
                word / 65536,
            )
            &&& spec_current_f(s, lo) matches Ok(a) && rounded(
                contexts[l].target_arch,
                a,
                word % 65536,
            )
            &&& ideal_reg(s, v, lo) matches Some(low) && ideal_reg(s, v, hi) matches Some(high) && {
                &&& after[l] == shadows[l].insert((dst.id, 0int), low).insert((dst.id, 1int), high)
                &&& after[l].get((dst.id, 0int)) == Some(low)
                &&& after[l].get((dst.id, 1int)) == Some(high)
            }
        }),
{
    hide(cvt_rn_bf16x2_f32);
    let s = pre.threads[l];
    let t = post.threads[l];
    let word = spec_current_r(t, dst)->Ok_0;
    assert(response(contexts[l], s, hi, lo).allows(word));
    lemma_packed_halves(
        contexts[l].target_arch,
        spec_current_f(s, hi)->Ok_0,
        spec_current_f(s, lo)->Ok_0,
        word,
    );
    assert forall|i: int| 0 <= i < t.r.len() implies match #[trigger] t.r[i] {
        Some(a) => 0 <= a < 0x100000000,
        None => true,
    } by {
        if i != dst.id {
            assert(t.r[i] == s.r[i]);
        }
    }
    word
}

} // verus!
