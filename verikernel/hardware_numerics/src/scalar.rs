//! Isolated PTX scalar instructions on finite operands. RN here requires an explicit `.rn`;
//! these relations do not cover contraction or reassociation of unqualified add/sub/mul.
//! The PTX arithmetic rules and the selected profile's error bounds are model assumptions,
//! not a proof about the assembler or silicon.
//!
//! Read a scalar relation as a question about a proposed output word, not as a
//! recipe for computing it. Fix the launch target and source words first. Show
//! some result is allowed, then account for every allowed result. In PTX execution
//! `spec_resolve_scalar` can honor any allowed request. Only explicit F32 RN
//! add/sub/mul/FMA and F32 max feed that path, not the conversions or SFUs below.
//!
//! The examples at the end check particular bit patterns. For general F32 proofs
//! follow `rn_cell` into `rounding` (geometry and FMA) and `rounding::binary`.
use crate::*;
use verikernel_spec_model::opspec::value::*;
use verikernel_spec_model::opspec::Storage;
use vstd::arithmetic::power2::*;

pub mod rounding;

verus! {

/// A finite result admits **every** member, not a preferred witness. Exceptional means a
/// definite nonfinite result; Unsupported includes nonfinite inputs and gaps in the model.
pub ghost enum ScalarResult {
    Finite(Set<int>),
    Exceptional,
    Unsupported,
}

impl ScalarResult {
    // An inconsistent filter is a gap, not success with no outcomes to check.
    // The enum alone does not enforce this: the PTX resolver also rejects a
    // directly constructed empty Finite. Neither fault variant allows a word.
    pub open spec fn from_codes(bits: Set<int>) -> Self {
        if exists|b: int| bits.contains(b) {
            Self::Finite(bits)
        } else {
            Self::Unsupported
        }
    }

    pub open spec fn allows(self, bits: int) -> bool {
        self matches Self::Finite(codes) && codes.contains(bits)
    }

    // When enabled by `broadcast use`, the trigger rewrites a membership
    // question back to the filter, including when that filter accepts nothing.
    pub broadcast proof fn lemma_from_codes(codes: Set<int>, y: int)
        ensures
            #[trigger] Self::from_codes(codes).allows(y) == codes.contains(y),
    {
    }
}

/// Rational view of `Storage::decode` for the two binary formats with bias 127. The
/// profile predicates operate on rationals; no floating arithmetic occurs in this view.
/// For a finite word, `unit` is 2^23 (F32) or 2^7 (BF16). Strip the sign,
/// split off the fraction by remainder, and restore the leading one only for
/// normals. Exponent fields 0 and 1 use the same scale, 2^-126. Thus code 1
/// means 2^-149 or 2^-133, not the real number one. Both zeros decode to zero.
pub open spec fn binary_value(t: Storage, bits: int) -> SpecRat {
    let unit = pow2(t.fraction_bits()) as int;
    let mag = bits % t.sign_bit();
    let e = mag / unit;
    let sig = mag % unit + if e == 0 {
        0
    } else {
        unit
    };
    let num = if bits >= t.sign_bit() {
        -sig
    } else {
        sig
    };
    rat_mul(
        SpecRat { num, den: unit as nat },
        dy_int_to_rat(
            1,
            if e == 0 {
                -126
            } else {
                e - 127
            },
        ),
    )
}

pub proof fn lemma_binary_value(t: Storage, bits: int)
    requires
        t == Storage::F32 || t == Storage::Bf16,
        t.finite(bits),
    ensures
        rat_wf(binary_value(t, bits)),
        binary_value(t, bits).num as real / binary_value(t, bits).den as real == t.decode(bits),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(rat_mul);
    reveal(dy_int_to_rat);
    lemma_pow2_pos(t.fraction_bits());
    let unit = pow2(t.fraction_bits()) as int;
    assert(Storage::F32.sign_bit() / (2 * pow2(Storage::F32.fraction_bits()) as int) == 128)
        by (compute);
    assert(Storage::Bf16.sign_bit() / (2 * pow2(Storage::Bf16.fraction_bits()) as int) == 128)
        by (compute);
    assert(t.sign_bit() / (2 * unit) == 128);
    assert(unit > 0);
    let e = (bits % t.sign_bit()) / unit;
    let k = if e == 0 {
        -126
    } else {
        e - 127
    };
    if k < 0 {
        lemma_pow2_pos((-k) as nat);
    }
    let frac = (bits % t.sign_bit()) % unit;
    let sig = frac + if e == 0 {
        0
    } else {
        unit
    };
    let r = binary_value(t, bits);
    // Negative k contributes a power of two to the denominator. Its positivity
    // and unit > 0 justify interpreting the product as a quotient of reals.
    let scale = dy_int_to_rat(1, k);
    assert(scale.num as real / scale.den as real == two(k)) by {
        if k >= 0 {
            assert(scale.num == pow2(k as nat) && scale.den == 1);
            assert(scale.num as real / 1real == scale.num as real) by (nonlinear_arith);
        } else {
            assert(scale.num == 1 && scale.den == pow2((-k) as nat));
        }
    }
    let s = if bits >= t.sign_bit() {
        -sig
    } else {
        sig
    };
    let f = frac as real / unit as real;
    let a = if e == 0 {
        f
    } else {
        1real + f
    };
    let b = two(k);
    let negative = bits >= t.sign_bit();
    assert(t.decode(bits) == if negative {
        -(a * b)
    } else {
        a * b
    });
    assert(r.den > 0 && r.num as real / r.den as real == if negative {
        -(a * b)
    } else {
        a * b
    }) by (nonlinear_arith)
        requires
            unit > 0,
            scale.den > 0,
            r.num == s * scale.num,
            r.den == unit * scale.den,
            b == scale.num as real / scale.den as real,
            s == if negative {
                -sig
            } else {
                sig
            },
            sig == frac + if e == 0 {
                0
            } else {
                unit
            },
            f == frac as real / unit as real,
            a == if e == 0 {
                f
            } else {
                1real + f
            },
    ;
}

/// Signed-magnitude codes are ordered by magnitude within a sign. A code owns the interval
/// between its two adjacent midpoints, including either tie exactly when even. The outer
/// midpoint (overflow) is handled by `Storage::castable`, not by saturation to max finite.
/// Skip the predecessor at either zero and the successor at either last finite
/// magnitude. For a negative word b + 1 moves farther *below* zero. The sign of
/// nonzero x survives even when rounded to zero; `negative_zero` only breaks
/// the ambiguity when the exact rational itself is zero.
pub open spec fn rn_cell(t: Storage, b: int, x: SpecRat, negative_zero: bool) -> bool {
    let d = rat_abs(rat_sub(binary_value(t, b), x));
    let lo = rat_abs(rat_sub(binary_value(t, b - 1), x));
    let hi = rat_abs(rat_sub(binary_value(t, b + 1), x));
    &&& t.finite(b)
    &&& (b >= t.sign_bit()) == (x.num < 0 || (x.num == 0 && negative_zero))
    &&& b % t.sign_bit() == 0 || rat_lt(d, lo) || (b % 2 == 0 && rat_le(d, lo))
    &&& !t.finite(b + 1) || rat_lt(d, hi) || (b % 2 == 0 && rat_le(d, hi))
}

// Follow 1 + 2^-24 in `rounding_and_contraction`. Both inputs are finite
// and the exact sum is castable. The two neighbors 0x3f800000 and 0x3f800001
// are each 2^-24 away: both fit the error budget, but only the first is even.
// A word must pass both the cell test and the budget test.
pub open spec fn add_rn_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let t = Storage::F32;
    let p = spec_hw_profile(arch);
    let x = rat_add(binary_value(t, a), binary_value(t, b));
    if !t.finite(a) || !t.finite(b) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        let neg_zero = a >= t.sign_bit() && b >= t.sign_bit();
        ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int|
                    rn_cell(t, y, x, neg_zero) && spec_hw_f32_round_axiom(
                        binary_value(t, y),
                        x,
                        p.f32_add_rel,
                        p.f32_subnormal_abs,
                    ),
            ),
        )
    }
}

// Negate the word, not just its rational value: -0 minus +0 adds two
// negative zeros, whereas -0 minus -0 adds opposite signs and returns +0.
pub open spec fn sub_rn_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let sign = Storage::F32.sign_bit();
    if !Storage::F32.finite(b) {
        ScalarResult::Unsupported
    } else {
        add_rn_f32(
            arch,
            a,
            if b >= sign {
                b - sign
            } else {
                b + sign
            },
        )
    }
}

pub open spec fn mul_rn_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let t = Storage::F32;
    let p = spec_hw_profile(arch);
    let x = rat_mul(binary_value(t, a), binary_value(t, b));
    if !t.finite(a) || !t.finite(b) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        // With an exact zero factor, XOR retains the sign that the rational lost.
        let neg_zero = (a >= t.sign_bit()) != (b >= t.sign_bit());
        ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int|
                    rn_cell(t, y, x, neg_zero) && spec_hw_f32_round_axiom(
                        binary_value(t, y),
                        x,
                        p.f32_mul_rel,
                        p.f32_subnormal_abs,
                    ),
            ),
        )
    }
}

/// `fma.rn.f32` has no intermediate rounding or product overflow check.
/// For example, twice the largest finite F32 minus that same value fits,
/// though a separate multiply by two would already be Exceptional. For exact
/// zero, use -0 only when both product and addend have negative signs.
pub open spec fn fma_rn_f32(arch: TargetArch, a: int, b: int, c: int) -> ScalarResult {
    let t = Storage::F32;
    let p = spec_hw_profile(arch);
    let x = rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c));
    if !t.finite(a) || !t.finite(b) || !t.finite(c) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
        ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int|
                    rn_cell(t, y, x, neg_zero) && spec_hw_f32_round_axiom(
                        binary_value(t, y),
                        x,
                        p.f32_fma_rel,
                        p.f32_subnormal_abs,
                    ),
            ),
        )
    }
}

/// `max.f32` orders +0 above -0. No rounding and no FTZ.
pub open spec fn max_f32(arch: TargetArch, a: int, b: int) -> ScalarResult {
    let t = Storage::F32;
    let x = binary_value(t, a);
    let y = binary_value(t, b);
    let m = if rat_lt(x, y) || (a == t.sign_bit() && b == 0) {
        b
    } else {
        a
    };
    if t.finite(a) && t.finite(b) && spec_hw_f32_finite(spec_hw_profile(arch), binary_value(t, m)) {
        ScalarResult::Finite(set![m])
    } else {
        ScalarResult::Unsupported
    }
}

// Narrowing changes the grid and its outer midpoint. A finite F32 can
// overflow BF16 despite the shared exponent width. The sign of an input
// zero comes from the original F32 word, not the decoded rational.
pub open spec fn cvt_rn_bf16_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::Bf16;
    let x = binary_value(Storage::F32, a);
    if !Storage::F32.finite(a) {
        ScalarResult::Unsupported
    } else if !t.castable(x.num as real / x.den as real) {
        ScalarResult::Exceptional
    } else {
        ScalarResult::from_codes(
            Set::range(0, 0x10000).filter(
                |y: int|
                    rn_cell(t, y, x, a >= Storage::F32.sign_bit()) && spec_hw_bf16_cast_axiom(
                        spec_hw_profile(arch),
                        x,
                        binary_value(t, y),
                    ),
            ),
        )
    }
}

/// BF16 and F32 share the sign and exponent fields. Widening appends 16 zero fraction bits.
pub open spec fn cvt_f32_bf16(arch: TargetArch, a: int) -> ScalarResult {
    let y = a * 0x10000;
    if Storage::Bf16.finite(a) && spec_hw_f32_finite(
        spec_hw_profile(arch),
        binary_value(Storage::F32, y),
    ) {
        ScalarResult::Finite(set![y])
    } else {
        ScalarResult::Unsupported
    }
}

/// `cvt.rn.bf16x2.f32` packs the first source into the high half.
/// Check the halves independently, not as one F32 number. Unsupported on
/// either side takes precedence over a known overflow on the other side.
pub open spec fn cvt_rn_bf16x2_f32(arch: TargetArch, hi: int, lo: int) -> ScalarResult {
    match (cvt_rn_bf16_f32(arch, hi), cvt_rn_bf16_f32(arch, lo)) {
        (ScalarResult::Unsupported, _)
        | (_, ScalarResult::Unsupported) => ScalarResult::Unsupported,
        (ScalarResult::Finite(h), ScalarResult::Finite(l)) => ScalarResult::from_codes(
            Set::range(0, 0x100000000).filter(
                |y: int| h.contains(y / 0x10000) && l.contains(y % 0x10000),
            ),
        ),
        _ => ScalarResult::Exceptional,
    }
}

/// The SFU profiles enclose the final (flushed) result. Keep every +0 or positive normal
/// in the enclosure; the additive error is not permission to return a subnormal.
/// This half-open range starts at the smallest normal and excludes +infinity.
/// Flush-to-zero (FTZ) on the *input* is handled separately by each operation.
pub open spec fn ftz_outputs() -> Set<int> {
    Set::range(0x00800000, 0x7f800000).insert(0)
}

/// `rcp.approx.ftz.f32`: zero and flushed inputs yield signed infinity. The target bound
/// covers only positive denominators. Even the smallest positive normal has inverse 2^126,
/// so this range stays clear of overflow. Test magnitude before sign: a
/// negative subnormal flushes to -0 (Exceptional reciprocal), whereas a
/// negative normal lies outside the profile (Unsupported).
pub open spec fn rcp_approx_ftz_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::F32;
    if !t.finite(a) {
        ScalarResult::Unsupported
    } else if a % t.sign_bit() < 0x00800000 {
        ScalarResult::Exceptional
    } else if a >= t.sign_bit() {
        ScalarResult::Unsupported
    } else {
        ScalarResult::from_codes(
            ftz_outputs().filter(
                |y: int|
                    spec_hw_rcp_ftz_axiom(
                        spec_hw_profile(arch),
                        binary_value(t, a),
                        binary_value(t, y),
                    ),
            ),
        )
    }
}

/// `ex2.approx.ftz.f32`: for integral flushed operands the ideal is exactly dyadic. A
/// nonintegral exponent generally gives an irrational ideal. Do not
/// approximate the ideal, or apply a finite-only bound in the overflow region. PTX's
/// special-value rule for `ex2` maps either signed zero to exactly +1.
/// The remainder test checks integrality after flushing; division alone would
/// turn 0.5 into exponent 0. Exponent 128 and above are Unsupported here,
/// not classified by the explicit RN instructions' overflow rule.
pub open spec fn ex2_approx_ftz_f32(arch: TargetArch, a: int) -> ScalarResult {
    let t = Storage::F32;
    let x = if a % t.sign_bit() < 0x00800000 {
        rat_zero()
    } else {
        binary_value(t, a)
    };
    let e = x.num / (x.den as int);
    if !t.finite(a) || x.num % (x.den as int) != 0 || e >= 128 {
        ScalarResult::Unsupported
    } else {
        ScalarResult::from_codes(
            ftz_outputs().filter(
                |y: int|
                    (e != 0 || y == 0x3f800000) && spec_hw_ex2_ftz_axiom(
                        spec_hw_profile(arch),
                        x,
                        dy_int_to_rat(1, e),
                        binary_value(t, y),
                    ),
            ),
        )
    }
}

// This direction unpacks the filter for a given allowed y. It does not prove
// that such a y exists. `rounding::lemma_fma_singleton` supplies that step
// and uniqueness under the finite-input and castable-sum hypotheses.
pub proof fn lemma_fma_target_bound(arch: TargetArch, a: int, b: int, c: int, y: int)
    requires
        fma_rn_f32(arch, a, b, c).allows(y),
    ensures
        spec_hw_profile(arch).target_arch == arch,
        Storage::F32.finite(y),
        spec_hw_f32_round_axiom(
            binary_value(Storage::F32, y),
            rat_add(
                rat_mul(binary_value(Storage::F32, a), binary_value(Storage::F32, b)),
                binary_value(Storage::F32, c),
            ),
            spec_hw_profile(arch).f32_fma_rel,
            spec_hw_profile(arch).f32_subnormal_abs,
        ),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

/// Halfway above 1 rounds down to even. In contrast, (1+2^-23)(1-2^-23)-1 is -2^-46
/// with one rounding, but +0 with a separately rounded multiply and subtract.
proof fn rounding_and_contraction()
    ensures
        add_rn_f32(TargetArch::Sm90, 0x3f800000, 0x33800000).allows(0x3f800000),
        !add_rn_f32(TargetArch::Sm90, 0x3f800000, 0x33800000).allows(0x3f800001),
        mul_rn_f32(TargetArch::Sm120a, 0x3f800001, 0x3f7ffffe).allows(0x3f800000),
        !mul_rn_f32(TargetArch::Sm120a, 0x3f800001, 0x3f7ffffe).allows(0x3f7fffff),
        mul_rn_f32(TargetArch::Sm120a, 0x80000001, 0x3f000000).allows(0x80000000),
        !mul_rn_f32(TargetArch::Sm120a, 0x80000001, 0x3f000000).allows(0),
        sub_rn_f32(TargetArch::Sm120a, 0x3f800000, 0x3f800000).allows(0),
        !sub_rn_f32(TargetArch::Sm120a, 0x3f800000, 0x3f800000).allows(0x80000000),
        fma_rn_f32(TargetArch::Sm120a, 0x3f800001, 0x3f7ffffe, 0xbf800000).allows(0xa8800000),
        !fma_rn_f32(TargetArch::Sm120a, 0x3f800001, 0x3f7ffffe, 0xbf800000).allows(0),
        !fma_rn_f32(TargetArch::Sm120a, 0x3f800001, 0x3f7ffffe, 0xbf800000).allows(0xa8800001),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        // The reveals above let Verus compute the exact rational comparisons
        // on concrete words. Range membership and lemma_from_codes below then
        // lift those checks to allows, without enumerating 2^32 candidates.
        let p = spec_hw_profile(TargetArch::Sm90);
        let q = spec_hw_profile(TargetArch::Sm120a);
        let one = binary_value(t, 0x3f800000);
        let neg = binary_value(t, 0xbf800000);
        let sum = rat_add(one, binary_value(t, 0x33800000));
        let prod = rat_mul(binary_value(t, 0x3f800001), binary_value(t, 0x3f7ffffe));
        // -2^-149 times one half is midway between -0 and the first negative
        // subnormal. Even selects zero; the negative exact value excludes +0.
        let tiny = rat_mul(binary_value(t, 0x80000001), binary_value(t, 0x3f000000));
        let diff = rat_add(one, neg);
        let fused = rat_add(prod, neg);
        &&& t.finite(0x3f800000) && t.finite(0x33800000) && t.finite(0xbf800000)
        &&& t.finite(0x3f800001) && t.finite(0x3f7ffffe) && t.sign_bit() == 0x80000000
        &&& t.castable(sum.num as real / sum.den as real)
        &&& rn_cell(t, 0x3f800000, sum, false) && !rn_cell(t, 0x3f800001, sum, false)
        &&& spec_hw_f32_round_axiom(one, sum, p.f32_add_rel, p.f32_subnormal_abs)
        &&& t.castable(prod.num as real / prod.den as real) && rn_cell(t, 0x3f800000, prod, false)
        &&& !rn_cell(t, 0x3f7fffff, prod, false)
        &&& spec_hw_f32_round_axiom(one, prod, q.f32_mul_rel, q.f32_subnormal_abs)
        &&& t.finite(0x80000001) && t.finite(0x3f000000) && t.castable(
            tiny.num as real / tiny.den as real,
        )
        &&& rn_cell(t, 0x80000000, tiny, true) && !rn_cell(t, 0, tiny, true)
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0x80000000),
            tiny,
            q.f32_mul_rel,
            q.f32_subnormal_abs,
        )
        &&& t.castable(diff.num as real / diff.den as real)
        &&& rn_cell(t, 0, diff, false) && !rn_cell(t, 0x80000000, diff, false)
        &&& spec_hw_f32_round_axiom(binary_value(t, 0), diff, q.f32_add_rel, q.f32_subnormal_abs)
        &&& t.castable(fused.num as real / fused.den as real)
        &&& rn_cell(t, 0xa8800000, fused, false) && !rn_cell(t, 0, fused, false)
        &&& !rn_cell(t, 0xa8800001, fused, false)
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0xa8800000),
            fused,
            q.f32_fma_rel,
            q.f32_subnormal_abs,
        )
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

// 0x3f808000 as F32 is 1 + 2^-8, a BF16 tie rounding to 0x3f80. Packing
// that result above BF16 -0 gives the same hex digits as the first source
// but now they encode two components. Swapping those halves must fail.
proof fn signed_zero_and_conversion()
    ensures
        max_f32(TargetArch::Sm90a, 0x80000000, 0).allows(0),
        !max_f32(TargetArch::Sm90a, 0x80000000, 0).allows(0x80000000),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f808000).allows(0x3f80),
        !cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f808000).allows(0x3f81),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80000000).allows(0x8000),
        !cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80000000).allows(0),
        cvt_rn_bf16x2_f32(TargetArch::Sm90a, 0x3f808000, 0x80000000).allows(0x3f808000),
        !cvt_rn_bf16x2_f32(TargetArch::Sm90a, 0x3f808000, 0x80000000).allows(0x80003f80),
        cvt_f32_bf16(TargetArch::Sm90a, 1).allows(0x10000),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x7f7fffff) is Exceptional,
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x7f800000) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let u = Storage::Bf16;
        let p = spec_hw_profile(TargetArch::Sm90a);
        let neg = binary_value(t, 0x80000000);
        let tie = binary_value(t, 0x3f808000);
        let high = binary_value(t, 0x7f7fffff);
        &&& t.sign_bit() == 0x80000000 && t.finite(0x80000000) && t.finite(0)
        &&& spec_hw_f32_finite(p, binary_value(t, 0))
        &&& u.finite(1) && spec_hw_f32_finite(p, binary_value(t, 0x10000))
        &&& t.finite(0x3f808000) && u.castable(tie.num as real / tie.den as real)
        &&& rn_cell(u, 0x3f80, tie, false) && !rn_cell(u, 0x3f81, tie, false)
        &&& !rn_cell(u, 0x8000, tie, false) && !rn_cell(u, 0, neg, true)
        &&& spec_hw_bf16_cast_axiom(p, tie, binary_value(u, 0x3f80))
        &&& u.castable(neg.num as real / neg.den as real) && rn_cell(u, 0x8000, neg, true)
        &&& spec_hw_bf16_cast_axiom(p, neg, binary_value(u, 0x8000))
        &&& t.finite(0x7f7fffff) && !u.castable(high.num as real / high.den as real)
        &&& !t.finite(0x7f800000)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 0x10000);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

    assert(cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f808000).allows(0x3f80));
    assert(cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80000000).allows(0x8000));
}

// For 1/3 the Sm120 envelope admits the two indicated neighbors, not every
// nearby code. For the reciprocal of max finite, zero passes but a subnormal
// approximation fails the output-class test regardless of numerical closeness.
proof fn sfu_enclosures()
    ensures
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(0x3eaaaaaa),
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(0x3eaaaaab),
        !rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000).allows(0x3eaaaaad),
        rcp_approx_ftz_f32(TargetArch::Sm120, 0x7f7fffff).allows(0),
        !rcp_approx_ftz_f32(TargetArch::Sm120, 0x7f7fffff).allows(0x00200000),
        rcp_approx_ftz_f32(TargetArch::Sm120, 1) is Exceptional,
        rcp_approx_ftz_f32(TargetArch::Sm120, 0xbf800000) is Unsupported,
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x80000001).allows(0x3f800000),
        !ex2_approx_ftz_f32(TargetArch::Sm120, 0x80000001).allows(0x3f800001),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x3f800000).allows(0x40000000),
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x3f000000) is Unsupported,
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x43000000) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let p = spec_hw_profile(TargetArch::Sm120);
        let three = binary_value(t, 0x40400000);
        let one = binary_value(t, 0x3f800000);
        let half = binary_value(t, 0x3f000000);
        let high = binary_value(t, 0x43000000);
        &&& t.sign_bit() == 0x80000000 && t.finite(1) && t.finite(0xbf800000)
        &&& t.finite(0x40400000) && t.finite(0x7f7fffff)
        &&& spec_hw_rcp_ftz_axiom(p, three, binary_value(t, 0x3eaaaaaa))
        &&& spec_hw_rcp_ftz_axiom(p, three, binary_value(t, 0x3eaaaaab))
        &&& !spec_hw_rcp_ftz_axiom(p, three, binary_value(t, 0x3eaaaaad))
        &&& spec_hw_rcp_ftz_axiom(p, binary_value(t, 0x7f7fffff), binary_value(t, 0))
        &&& t.finite(0x80000001) && t.finite(0x3f800000)
        &&& one.num / (one.den as int) == 1 && one.num % (one.den as int) == 0
        &&& rat_zero().num % (rat_zero().den as int) == 0
        &&& rat_zero().num / (rat_zero().den as int) == 0
        &&& half.num % (half.den as int) != 0
        &&& high.num / (high.den as int) == 128
        &&& spec_hw_ex2_ftz_axiom(p, rat_zero(), dy_int_to_rat(1, 0), one)
        &&& spec_hw_ex2_ftz_axiom(p, one, dy_int_to_rat(1, 1), binary_value(t, 0x40000000))
    }) by (compute);
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use ScalarResult::lemma_from_codes;

}

} // verus!
