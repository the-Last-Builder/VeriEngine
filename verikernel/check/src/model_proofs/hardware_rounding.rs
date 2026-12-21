//! Verified proof lemmas for `hardware_rounding` declarative specifications.
pub mod rounding {
    use verikernel_model::hardware::scalar::rounding::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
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

/// The actual target's FMA enclosure contains the nearest-even cell result.
pub proof fn lemma_rn_cell_fma_bound(arch: TargetArch, b: int, x: SpecRat, negative_zero: bool)
    requires
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        rn_cell(Storage::F32, b, x, negative_zero),
    ensures
        spec_hw_f32_round_axiom(
            binary_value(Storage::F32, b),
            x,
            spec_hw_profile(arch).f32_fma_rel,
            spec_hw_profile(arch).f32_subnormal_abs,
        ),
{
    let p = spec_hw_profile(arch);
    // Splitting on the target exposes the actual dyadics in each table.
    // Neither coefficient is a free proof parameter. Both terms are
    // nonnegative, so their sum covers either case of lemma_cell_error.
    let rel = dy_to_rat(p.f32_fma_rel);
    let sub = dy_to_rat(p.f32_subnormal_abs);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(rat_wf(rel) && rat_wf(sub) && rat_real(rel) == 1real / 16777216real && rat_real(sub)
        == two(-149) && two(-149) > 0real) by {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(24) == 16777216 && pow2(149) > 0 && two(-149) > 0real) by (compute);
    }
    lemma_cell_error(b, x, negative_zero);
    lemma_distance(b, x);
    lemma_binary_value(Storage::F32, b);
    lemma_rat_abs(x);
    lemma_rat_mul(rel, rat_abs(x));
    lemma_rat_add(rat_mul(rel, rat_abs(x)), sub);
    let bound = rat_add(rat_mul(rel, rat_abs(x)), sub);
    let m = abs(rat_real(x));
    let d = distance(b, x);
    assert(d <= rat_real(rel) * m + rat_real(sub)) by (nonlinear_arith)
        requires
            rat_real(rel) == 1real / 16777216real,
            rat_real(sub) > 0real,
            m >= 0real,
            16777216real * d <= m || d <= rat_real(sub),
    ;
    lemma_rat_compare(rat_abs(rat_sub(binary_value(Storage::F32, b), x)), bound);
}

pub proof fn lemma_fma_exact(a: int, b: int, c: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
    ensures
        rat_wf(fma_exact(a, b, c)),
        rat_real(fma_exact(a, b, c)) == Storage::F32.decode(a) * Storage::F32.decode(b)
            + Storage::F32.decode(c),
{
    let t = Storage::F32;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_binary_value(t, c);
    lemma_rat_mul(binary_value(t, a), binary_value(t, b));
    lemma_rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c));
}

/// Under the model's finite and castable guards the allowed set is inhabited
/// and has exactly one member, even when the exact result is zero.
pub proof fn lemma_fma_singleton(arch: TargetArch, a: int, b: int, c: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        Storage::F32.castable(
            Storage::F32.decode(a) * Storage::F32.decode(b) + Storage::F32.decode(c),
        ),
    ensures
        fma_rn_f32(arch, a, b, c).allows(y),
        Storage::F32.finite(y),
        rn_cell(
            Storage::F32,
            y,
            fma_exact(a, b, c),
            ((a >= Storage::F32.sign_bit()) != (b >= Storage::F32.sign_bit())) && c
                >= Storage::F32.sign_bit(),
        ),
        forall|other: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(other) ==> other == y,
{
    let t = Storage::F32;
    lemma_fma_exact(a, b, c);
    let x = fma_exact(a, b, c);
    let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
    // Construct y before considering any other word. Cell membership
    // gives finiteness; the bound and 32-bit range discharge the remaining
    // filter conditions. Uniqueness alone would also hold for an empty set.
    let y = lemma_rn_cell_exists(x, neg_zero);
    lemma_rn_cell_fma_bound(arch, y, x, neg_zero);
    lemma_layout(y);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    assert(fma_rn_f32(arch, a, b, c).allows(y));
    assert forall|other: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(other) implies other
        == y by {
        lemma_rn_cell_unique(y, other, x, neg_zero);
    }
    y
}

/// Any allowed output, compared with an arbitrary finite approximation of
/// the same fused value. The approximation need not have the result's sign.
pub proof fn lemma_fma_nearest(arch: TargetArch, a: int, b: int, c: int, y: int, candidate: int)
    requires
        fma_rn_f32(arch, a, b, c).allows(y),
        Storage::F32.finite(candidate),
    ensures
        Storage::F32.finite(y),
        ({
            let t = Storage::F32;
            let exact = t.decode(a) * t.decode(b) + t.decode(c);
            &&& t.castable(exact)
            &&& abs(t.decode(y) - exact) <= abs(t.decode(candidate) - exact)
            &&& abs(t.decode(y) - exact) == abs(t.decode(candidate) - exact) && candidate % 2 == 0
                ==> y % 2 == 0
        }),
{
    let t = Storage::F32;
    lemma_fma_exact(a, b, c);
    let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
    lemma_rn_cell_nearest(y, candidate, fma_exact(a, b, c), neg_zero);
}

/// The target's rational range includes both endpoints of the finite F32 grid.
pub(crate) proof fn lemma_f32_profile_range(arch: TargetArch, b: int)
    requires
        Storage::F32.finite(b),
    ensures
        spec_hw_f32_finite(spec_hw_profile(arch), binary_value(Storage::F32, b)),
{
    let limit = spec_hw_profile(arch).f32_max_finite;
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    lemma_dy_to_rat_def(limit);
    assert(rat_real(dy_to_rat(limit)) == two(128) - two(104)) by {
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(rat_real(dy_int_to_rat(16777215, 104)) == two(128) - two(104)) by (compute);
    }
    let x = binary_value(Storage::F32, b);
    lemma_f32_range(b);
    lemma_binary_value(Storage::F32, b);
    lemma_rat_abs(x);
    lemma_rat_compare(rat_abs(x), dy_to_rat(limit));
}

/// No rounding or castability premise is needed for `max.f32`. The real
/// maximum alone does not distinguish the two encodings of zero.
pub proof fn lemma_max_singleton(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        max_f32(arch, a, b).allows(y),
        forall|other: int| #[trigger] max_f32(arch, a, b).allows(other) ==> other == y,
        Storage::F32.finite(y),
        spec_hw_f32_finite(spec_hw_profile(arch), binary_value(Storage::F32, y)),
        y == a || y == b,
        Storage::F32.decode(y) == max(Storage::F32.decode(a), Storage::F32.decode(b)),
        a == 0x80000000 && b == 0 ==> y == 0,
        a == 0 && b == 0x80000000 ==> y == 0,
        a == 0x80000000 && b == 0x80000000 ==> y == 0x80000000,
{
    let t = Storage::F32;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_rat_compare(binary_value(t, a), binary_value(t, b));
    lemma_layout(a);
    lemma_zero(false);
    lemma_zero(true);
    let y = if t.decode(a) < t.decode(b) || (a == t.sign_bit() && b == 0) {
        b
    } else {
        a
    };
    // y is an operand, so it already lies on the finite grid. Relating the
    // grid endpoint to the profile constant rules out max_f32's failure branch.
    lemma_f32_profile_range(arch, y);
    y
}

} // verus!
}

pub mod binary {
    use crate::model_proofs::hardware_rounding::rounding::*;
    use verikernel_model::hardware::scalar::rounding::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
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

// Transfer the guards expressed on real decodes to the rationals used by
// the instruction filters. A product can be exact here yet not fit in F32.
pub(crate) proof fn lemma_binary_exact(a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        ({
            let t = Storage::F32;
            let x = binary_value(t, a);
            let y = binary_value(t, b);
            &&& rat_wf(rat_add(x, y))
            &&& rat_real(rat_add(x, y)) == t.decode(a) + t.decode(b)
            &&& rat_wf(rat_sub(x, y))
            &&& rat_real(rat_sub(x, y)) == t.decode(a) - t.decode(b)
            &&& rat_wf(rat_mul(x, y))
            &&& rat_real(rat_mul(x, y)) == t.decode(a) * t.decode(b)
        }),
{
    let t = Storage::F32;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_rat_add(binary_value(t, a), binary_value(t, b));
    lemma_rat_sub(binary_value(t, a), binary_value(t, b));
    lemma_rat_mul(binary_value(t, a), binary_value(t, b));
}

/// Subtraction flips the second sign bit even for either encoding of zero.
pub(crate) proof fn lemma_subtrahend(arch: TargetArch, a: int, b: int) -> (neg: int)
    requires
        Storage::F32.finite(b),
    ensures
        sub_rn_f32(arch, a, b) == add_rn_f32(arch, a, neg),
        ({
            let t = Storage::F32;
            &&& t.finite(neg)
            &&& (neg >= t.sign_bit()) == (b < t.sign_bit())
            &&& t.decode(neg) == -t.decode(b)
            &&& rat_add(binary_value(t, a), binary_value(t, neg)) == rat_sub(
                binary_value(t, a),
                binary_value(t, b),
            )
        }),
{
    let t = Storage::F32;
    let neg = if b >= t.sign_bit() {
        b - t.sign_bit()
    } else {
        b + t.sign_bit()
    };
    lemma_layout(b);
    lemma_layout(neg);
    // The fraction and exponent survive unchanged, including for subnormals.
    // Thus the rational has the same denominator and negated numerator. This
    // proves equality of the SpecRat records, not only of their real values.
    assert(neg % t.sign_bit() == b % t.sign_bit());
    broadcast use vstd::arithmetic::mul::lemma_mul_unary_negation;

    reveal(rat_neg);
    assert(binary_value(t, neg) == rat_neg(binary_value(t, b))) by {
        reveal(rat_mul);
    }
    reveal(rat_add);
    reveal(rat_sub);
    neg
}

/// All three relative constants coincide on each selected profile. Only the
/// cell error estimate is shared with FMA, not its fused exact argument.
pub(crate) proof fn lemma_binary_cell(arch: TargetArch, x: SpecRat, negative_zero: bool) -> (y: int)
    requires
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
    ensures
        Set::range(0, 0x100000000).contains(y),
        rn_cell(Storage::F32, y, x, negative_zero),
        ({
            let p = spec_hw_profile(arch);
            let v = binary_value(Storage::F32, y);
            &&& p.target_arch == arch
            &&& spec_hw_f32_round_axiom(v, x, p.f32_add_rel, p.f32_subnormal_abs)
            &&& spec_hw_f32_round_axiom(v, x, p.f32_mul_rel, p.f32_subnormal_abs)
        }),
        rat_real(x) == 0real ==> y == 0 || y == Storage::F32.sign_bit(),
        (y >= Storage::F32.sign_bit()) == (rat_real(x) < 0real || (rat_real(x) == 0real
            && negative_zero)),
        forall|c: int| #[trigger]
            Storage::F32.finite(c) ==> {
                let dy = distance(y, x);
                let dc = distance(c, x);
                dy <= dc && (dy == dc && c % 2 == 0 ==> y % 2 == 0)
            },
{
    let p = spec_hw_profile(arch);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    // Check the coefficients in both target families before applying the FMA
    // bound to x. That lemma takes any castable rational, not three operands.
    assert(p.f32_add_rel == p.f32_fma_rel && p.f32_mul_rel == p.f32_fma_rel);
    let y = lemma_rn_cell_exists(x, negative_zero);
    lemma_rn_cell_fma_bound(arch, y, x, negative_zero);
    lemma_layout(y);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    lemma_rat_abs(x);
    assert forall|c: int| #[trigger] Storage::F32.finite(c) implies {
        let dy = distance(y, x);
        let dc = distance(c, x);
        dy <= dc && (dy == dc && c % 2 == 0 ==> y % 2 == 0)
    } by {
        lemma_rn_cell_nearest(y, c, x, negative_zero);
    }
    // The zero with the required sign has distance zero. A distinct winner
    // with that sign would have strictly positive magnitude, a contradiction.
    if rat_real(x) == 0real {
        let z = if negative_zero {
            Storage::F32.sign_bit()
        } else {
            0
        };
        lemma_zero(negative_zero);
        if y != z {
            lemma_f32_magnitude_order(z, y);
        }
    }
    y
}

pub(crate) proof fn lemma_singleton_result(result: ScalarResult, y: int)
    requires
        result.allows(y),
        forall|other: int| #[trigger] result.allows(other) ==> other == y,
    ensures
        result == ScalarResult::Finite(set![y]),
{
    if let ScalarResult::Finite(codes) = result {
        assert forall|c: int| #[trigger] codes.contains(c) implies c == y by {
            assert(result.allows(c));
        }
        // Extensional equality compares membership. The universal premise
        // excludes extra words; allows(y) supplies the reverse inclusion.
        assert(codes =~= set![y]);
    }
}

pub proof fn lemma_add_singleton(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.castable(Storage::F32.decode(a) + Storage::F32.decode(b)),
    ensures
        add_rn_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        add_rn_f32(arch, a, b).allows(y),
        forall|other: int| #[trigger] add_rn_f32(arch, a, b).allows(other) ==> other == y,
        Storage::F32.finite(y),
        ({
            let t = Storage::F32;
            let p = spec_hw_profile(arch);
            let x = rat_add(binary_value(t, a), binary_value(t, b));
            let exact = t.decode(a) + t.decode(b);
            let nz = a >= t.sign_bit() && b >= t.sign_bit();
            &&& rat_wf(x) && rat_real(x) == exact
            &&& rn_cell(t, y, x, nz)
            &&& p.target_arch == arch
            &&& spec_hw_f32_round_axiom(binary_value(t, y), x, p.f32_add_rel, p.f32_subnormal_abs)
            &&& exact == 0real ==> y == 0 || y == t.sign_bit()
            &&& (y >= t.sign_bit()) == (exact < 0real || (exact == 0real && nz))
            &&& forall|c: int| #[trigger]
                t.finite(c) ==> {
                    let dy = abs(t.decode(y) - exact);
                    let dc = abs(t.decode(c) - exact);
                    dy <= dc && (dy == dc && c % 2 == 0 ==> y % 2 == 0)
                }
        }),
{
    let t = Storage::F32;
    lemma_binary_exact(a, b);
    let x = rat_add(binary_value(t, a), binary_value(t, b));
    let nz = a >= t.sign_bit() && b >= t.sign_bit();
    let y = lemma_binary_cell(arch, x, nz);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    assert(add_rn_f32(arch, a, b).allows(y));
    assert forall|other: int| #[trigger] add_rn_f32(arch, a, b).allows(other) implies other
        == y by {
        lemma_rn_cell_unique(y, other, x, nz);
    }
    lemma_singleton_result(add_rn_f32(arch, a, b), y);
    y
}

pub proof fn lemma_sub_singleton(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.castable(Storage::F32.decode(a) - Storage::F32.decode(b)),
    ensures
        sub_rn_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        sub_rn_f32(arch, a, b).allows(y),
        forall|other: int| #[trigger] sub_rn_f32(arch, a, b).allows(other) ==> other == y,
        Storage::F32.finite(y),
        ({
            let t = Storage::F32;
            let p = spec_hw_profile(arch);
            let x = rat_sub(binary_value(t, a), binary_value(t, b));
            let exact = t.decode(a) - t.decode(b);
            let nz = a >= t.sign_bit() && b < t.sign_bit();
            &&& rat_wf(x) && rat_real(x) == exact
            &&& rn_cell(t, y, x, nz)
            &&& p.target_arch == arch
            &&& spec_hw_f32_round_axiom(binary_value(t, y), x, p.f32_add_rel, p.f32_subnormal_abs)
            &&& exact == 0real ==> y == 0 || y == t.sign_bit()
            &&& (y >= t.sign_bit()) == (exact < 0real || (exact == 0real && nz))
            &&& forall|c: int| #[trigger]
                t.finite(c) ==> {
                    let dy = abs(t.decode(y) - exact);
                    let dc = abs(t.decode(c) - exact);
                    dy <= dc && (dy == dc && c % 2 == 0 ==> y % 2 == 0)
                }
        }),
{
    // Addition's two-negative test now requires a set sign bit on a and a
    // clear sign bit on the original b. The real difference loses that detail.
    let neg = lemma_subtrahend(arch, a, b);
    lemma_add_singleton(arch, a, neg)
}

pub proof fn lemma_mul_singleton(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.castable(Storage::F32.decode(a) * Storage::F32.decode(b)),
    ensures
        mul_rn_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        mul_rn_f32(arch, a, b).allows(y),
        forall|other: int| #[trigger] mul_rn_f32(arch, a, b).allows(other) ==> other == y,
        Storage::F32.finite(y),
        ({
            let t = Storage::F32;
            let p = spec_hw_profile(arch);
            let x = rat_mul(binary_value(t, a), binary_value(t, b));
            let exact = t.decode(a) * t.decode(b);
            let nz = (a >= t.sign_bit()) != (b >= t.sign_bit());
            &&& rat_wf(x) && rat_real(x) == exact
            &&& rn_cell(t, y, x, nz)
            &&& p.target_arch == arch
            &&& spec_hw_f32_round_axiom(binary_value(t, y), x, p.f32_mul_rel, p.f32_subnormal_abs)
            &&& exact == 0real ==> y == 0 || y == t.sign_bit()
            &&& (y >= t.sign_bit()) == (exact < 0real || (exact == 0real && nz))
            &&& forall|c: int| #[trigger]
                t.finite(c) ==> {
                    let dy = abs(t.decode(y) - exact);
                    let dc = abs(t.decode(c) - exact);
                    dy <= dc && (dy == dc && c % 2 == 0 ==> y % 2 == 0)
                }
        }),
{
    let t = Storage::F32;
    lemma_binary_exact(a, b);
    let x = rat_mul(binary_value(t, a), binary_value(t, b));
    let nz = (a >= t.sign_bit()) != (b >= t.sign_bit());
    let y = lemma_binary_cell(arch, x, nz);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    assert(mul_rn_f32(arch, a, b).allows(y));
    assert forall|other: int| #[trigger] mul_rn_f32(arch, a, b).allows(other) implies other
        == y by {
        lemma_rn_cell_unique(y, other, x, nz);
    }
    lemma_singleton_result(mul_rn_f32(arch, a, b), y);
    y
}

pub proof fn lemma_binary_overflow(arch: TargetArch, a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        ({
            let t = Storage::F32;
            &&& !t.castable(t.decode(a) + t.decode(b)) ==> add_rn_f32(arch, a, b) is Exceptional
            &&& !t.castable(t.decode(a) - t.decode(b)) ==> sub_rn_f32(arch, a, b) is Exceptional
            &&& !t.castable(t.decode(a) * t.decode(b)) ==> mul_rn_f32(arch, a, b) is Exceptional
        }),
{
    lemma_binary_exact(a, b);
    lemma_subtrahend(arch, a, b);
}

} // verus!
}

pub mod fused {
    use crate::model_proofs::hardware_rounding::binary::*;
    use crate::model_proofs::hardware_rounding::rounding::*;
    use verikernel_model::hardware::scalar::rounding::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::number::*;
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

// Equal real values can have different rational representations. Compare
// their canonical words, respecting the instruction's exact-zero sign.
pub(crate) proof fn lemma_word(x: SpecRat, nz: bool, y: int)
    requires
        rat_wf(x),
        rn_cell(Storage::F32, y, x, nz),
    ensures
        y == if rat_real(x) == 0real {
            if nz {
                Storage::F32.sign_bit()
            } else {
                0
            }
        } else {
            Storage::F32.nearest(rat_real(x))
        },
{
    lemma_rat_abs(x);
    if rat_real(x) == 0real {
        let z = if nz {
            Storage::F32.sign_bit()
        } else {
            0
        };
        lemma_zero(nz);
        lemma_layout(y);
        lemma_rn_cell_nearest(y, z, x, nz);
        if y != z {
            lemma_f32_magnitude_order(z, y);
        }
    } else {
        lemma_rn_cell_canonical(x, y);
    }
}

pub(crate) proof fn lemma_fused_word(arch: TargetArch, a: int, b: int, c: int, x: SpecRat, y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        ({
            let t = Storage::F32;
            let nz = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
            &&& rat_real(x) == t.decode(a) * t.decode(b) + t.decode(c)
            &&& rn_cell(t, y, x, nz)
        }),
    ensures
        fma_rn_f32(arch, a, b, c) == ScalarResult::Finite(set![y]),
{
    let s = Storage::F32.sign_bit();
    let nz = ((a >= s) != (b >= s)) && c >= s;
    lemma_fma_exact(a, b, c);
    let w = lemma_fma_singleton(arch, a, b, c);
    lemma_word(fma_exact(a, b, c), nz, w);
    lemma_word(x, nz, y);
    lemma_singleton_result(fma_rn_f32(arch, a, b, c), w);
}

/// Each view has one rounding, with the same overflow guard and zero sign.
/// The negative zero addend preserves the sign of an exact zero product.
pub proof fn lemma_results(arch: TargetArch, a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        add_rn_f32(arch, a, b) == fma_rn_f32(arch, a, 0x3f800000, b),
        sub_rn_f32(arch, a, b) == fma_rn_f32(arch, b, 0xbf800000, a),
        mul_rn_f32(arch, a, b) == fma_rn_f32(arch, a, b, 0x80000000),
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.sign_bit() == 0x80000000
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0xbf800000) && t.decode(0xbf800000) == -1real
    }) by (compute);
    let t = Storage::F32;
    lemma_zero(true);
    assert(t.decode(a) * t.decode(0x3f800000) == t.decode(a) && t.decode(b) * t.decode(0xbf800000)
        == -t.decode(b)) by (nonlinear_arith)
        requires
            t.decode(0x3f800000) == 1real,
            t.decode(0xbf800000) == -1real,
    ;
    let x = binary_value(t, a);
    let y = binary_value(t, b);
    lemma_binary_overflow(arch, a, b);
    if t.castable(t.decode(a) + t.decode(b)) {
        let w = lemma_add_singleton(arch, a, b);
        lemma_fused_word(arch, a, 0x3f800000, b, rat_add(x, y), w);
    } else {
        lemma_fma_exact(a, 0x3f800000, b);
    }
    if t.castable(t.decode(a) - t.decode(b)) {
        let w = lemma_sub_singleton(arch, a, b);
        lemma_fused_word(arch, b, 0xbf800000, a, rat_sub(x, y), w);
    } else {
        lemma_fma_exact(b, 0xbf800000, a);
    }
    if t.castable(t.decode(a) * t.decode(b)) {
        let w = lemma_mul_singleton(arch, a, b);
        lemma_fused_word(arch, a, b, 0x80000000, rat_mul(x, y), w);
    } else {
        lemma_fma_exact(a, b, 0x80000000);
    }
}

} // verus!
}
