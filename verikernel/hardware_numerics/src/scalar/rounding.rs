//! F32 rounding and selection under the target's numerical profile.
//!
//! `lemma_fma_singleton` uses the finite grid in `verikernel_spec_model::rounding`
//! to find a unique nearest-even word. `lemma_rn_cell_fma_bound` shows that the
//! word also passes the selected profile's error filter under the castability
//! guard. `binary` reuses that bound; `lemma_max_singleton` proves selection.
use super::*;
use vstd::arithmetic::power2::*;

pub mod binary;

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

/// Exact fused value before any rounding or overflow check.
pub open spec fn fma_exact(a: int, b: int, c: int) -> SpecRat {
    let t = Storage::F32;
    rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c))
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
    broadcast use ScalarResult::lemma_from_codes;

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

/// Adding half an ulp at one never overflows, even at the largest input.
/// The unmodified input is a finite candidate regardless of cancellation.
proof fn fma_half_ulp_at_one(arch: TargetArch, a: int) -> (y: int)
    requires
        Storage::F32.finite(a),
    ensures
        fma_rn_f32(arch, a, 0x3f800000, 0x33800000).allows(y),
        forall|r: int| #[trigger]
            fma_rn_f32(arch, a, 0x3f800000, 0x33800000).allows(r) ==> abs(
                Storage::F32.decode(r) - (Storage::F32.decode(a) + two(-24)),
            ) <= two(-24),
{
    let t = Storage::F32;
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && Storage::F32.finite(0x33800000)
        && Storage::F32.decode(0x3f800000) == 1real && Storage::F32.decode(0x33800000) == two(-24)
        && 0real < two(-24) < two(103) && two(104) == 2real * two(103)) by (compute);
    lemma_f32_range(a);
    assert(t.decode(a) * t.decode(0x3f800000) == t.decode(a)) by (nonlinear_arith)
        requires
            t.decode(0x3f800000) == 1real,
    ;
    let y = lemma_fma_singleton(arch, a, 0x3f800000, 0x33800000);
    // The candidate a is exactly 2^-24 from the shifted ideal. Nearest
    // cannot do worse; this is not a claim that every a has the spacing at one.
    lemma_fma_nearest(arch, a, 0x3f800000, 0x33800000, y, a);
    y
}

/// Midpoints at one and the subnormal/normal boundary, exact cancellation,
/// negative zero and the last half-spacing before overflow.
proof fn fma_boundaries(arch: TargetArch)
    ensures
        fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(0x3f800000),
        !fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(0x3f800001),
        fma_rn_f32(arch, 1, 0x3f000000, 0x007fffff).allows(0x00800000),
        !fma_rn_f32(arch, 1, 0x3f000000, 0x007fffff).allows(0x007fffff),
        fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0xbf800000).allows(0),
        !fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0xbf800000).allows(0x80000000),
        fma_rn_f32(arch, 0x80000000, 0x3f800000, 0x80000000).allows(0x80000000),
        !fma_rn_f32(arch, 0x80000000, 0x3f800000, 0x80000000).allows(0),
        fma_rn_f32(arch, 0x7f7fffff, 0x3f800000, 0x72800000).allows(0x7f7fffff),
        fma_rn_f32(arch, 0x7f7fffff, 0x3f800000, 0x73000000) is Exceptional,
        fma_rn_f32(arch, 0x7f800000, 0x3f800000, 0) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let one = 0x3f800000int;
        let tie = fma_exact(one, one, 0x33800000);
        let transition = fma_exact(1, 0x3f000000, 0x007fffff);
        let cancel = fma_exact(one, one, 0xbf800000);
        let neg = fma_exact(0x80000000, one, 0x80000000);
        let last = fma_exact(0x7f7fffff, one, 0x72800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(one) && t.finite(0x33800000)
        &&& t.finite(1) && t.finite(0x3f000000) && t.finite(0x007fffff)
        &&& t.finite(0xbf800000) && t.finite(0x80000000)
        &&& t.finite(0x7f7fffff) && t.finite(0x72800000) && t.finite(0x73000000) && !t.finite(
            0x7f800000,
        )
        &&& t.castable(rat_real(tie)) && rn_cell(t, one, tie, false)
        &&& t.castable(rat_real(transition)) && rn_cell(t, 0x00800000, transition, false)
        &&& t.castable(rat_real(cancel)) && rn_cell(t, 0, cancel, false)
        &&& t.castable(rat_real(neg)) && rn_cell(t, 0x80000000, neg, true)
        &&& t.castable(rat_real(last)) && rn_cell(t, 0x7f7fffff, last, false)
        &&& !t.castable(rat_real(fma_exact(0x7f7fffff, one, 0x73000000)))
    }) by (compute);
    // Computation above checks the proposed cells without choosing a target.
    // For each case, the singleton theorem supplies an allowed word on arch;
    // uniqueness identifies that word with the concrete cell just checked.
    let one = 0x3f800000int;
    lemma_fma_exact(one, one, 0x33800000);
    let tie = lemma_fma_singleton(arch, one, one, 0x33800000);
    lemma_rn_cell_unique(tie, one, fma_exact(one, one, 0x33800000), false);
    lemma_fma_exact(1, 0x3f000000, 0x007fffff);
    let transition = lemma_fma_singleton(arch, 1, 0x3f000000, 0x007fffff);
    lemma_rn_cell_unique(transition, 0x00800000, fma_exact(1, 0x3f000000, 0x007fffff), false);
    lemma_fma_exact(one, one, 0xbf800000);
    let cancel = lemma_fma_singleton(arch, one, one, 0xbf800000);
    lemma_rn_cell_unique(cancel, 0, fma_exact(one, one, 0xbf800000), false);
    lemma_fma_exact(0x80000000, one, 0x80000000);
    let neg = lemma_fma_singleton(arch, 0x80000000, one, 0x80000000);
    lemma_rn_cell_unique(neg, 0x80000000, fma_exact(0x80000000, one, 0x80000000), true);
    lemma_fma_exact(0x7f7fffff, one, 0x72800000);
    let last = lemma_fma_singleton(arch, 0x7f7fffff, one, 0x72800000);
    lemma_rn_cell_unique(last, 0x7f7fffff, fma_exact(0x7f7fffff, one, 0x72800000), false);
}

/// The target's rational range includes both endpoints of the finite F32 grid.
proof fn lemma_f32_profile_range(arch: TargetArch, b: int)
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

pub proof fn lemma_max_nonfinite(arch: TargetArch, a: int, b: int)
    requires
        !Storage::F32.finite(a) || !Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == ScalarResult::Unsupported,
{
}

proof fn max_boundaries(arch: TargetArch)
    ensures
        max_f32(arch, 0xff7fffff, 0x7f7fffff).allows(0x7f7fffff),
        !max_f32(arch, 0xff7fffff, 0x7f7fffff).allows(0xff7fffff),
        max_f32(arch, 0x80000001, 0x80000000).allows(0x80000000),
        !max_f32(arch, 0x80000001, 0x80000000).allows(0),
        max_f32(arch, 0x7f800000, 0) is Unsupported,
        max_f32(arch, 0, 0x7fc00000) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xff7fffff) && t.finite(0x7f7fffff)
        &&& t.decode(0xff7fffff) < t.decode(0x7f7fffff)
        &&& t.finite(0x80000001) && t.finite(0x80000000)
        &&& t.decode(0x80000001) < t.decode(0x80000000)
        &&& !t.finite(0x7f800000) && !t.finite(0x7fc00000)
    }) by (compute);
    lemma_max_singleton(arch, 0xff7fffff, 0x7f7fffff);
    lemma_max_singleton(arch, 0x80000001, 0x80000000);
    lemma_max_nonfinite(arch, 0x7f800000, 0);
    lemma_max_nonfinite(arch, 0, 0x7fc00000);
}

} // verus!
