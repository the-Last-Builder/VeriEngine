//! Explicitly rounded F32 addition, subtraction and multiplication.
use super::*;

verus! {

proof fn lemma_binary_exact(a: int, b: int)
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
proof fn lemma_subtrahend(arch: TargetArch, a: int, b: int) -> (neg: int)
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
proof fn lemma_binary_cell(arch: TargetArch, x: SpecRat, negative_zero: bool) -> (y: int)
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

proof fn lemma_singleton_result(result: ScalarResult, y: int)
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
    broadcast use ScalarResult::lemma_from_codes;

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
    broadcast use ScalarResult::lemma_from_codes;

    assert(mul_rn_f32(arch, a, b).allows(y));
    assert forall|other: int| #[trigger] mul_rn_f32(arch, a, b).allows(other) implies other
        == y by {
        lemma_rn_cell_unique(y, other, x, nz);
    }
    lemma_singleton_result(mul_rn_f32(arch, a, b), y);
    y
}

pub proof fn lemma_binary_nonfinite(arch: TargetArch, a: int, b: int)
    requires
        !Storage::F32.finite(a) || !Storage::F32.finite(b),
    ensures
        add_rn_f32(arch, a, b) is Unsupported,
        sub_rn_f32(arch, a, b) is Unsupported,
        mul_rn_f32(arch, a, b) is Unsupported,
{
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

proof fn binary_zeros(arch: TargetArch)
    ensures
        add_rn_f32(arch, 0x80000000, 0x80000000) == ScalarResult::Finite(set![0x80000000int]),
        add_rn_f32(arch, 0x3f800000, 0xbf800000) == ScalarResult::Finite(set![0int]),
        sub_rn_f32(arch, 0x80000000, 0) == ScalarResult::Finite(set![0x80000000int]),
        sub_rn_f32(arch, 0x80000000, 0x80000000) == ScalarResult::Finite(set![0int]),
        mul_rn_f32(arch, 0, 0xbf800000) == ScalarResult::Finite(set![0x80000000int]),
        mul_rn_f32(arch, 0x80000000, 0xbf800000) == ScalarResult::Finite(set![0int]),
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.sign_bit() == 0x80000000 && t.castable(0real)
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0xbf800000) && t.decode(0xbf800000) == -1real
    }) by (compute);
    lemma_zero(false);
    lemma_zero(true);
    lemma_add_singleton(arch, 0x80000000, 0x80000000);
    lemma_add_singleton(arch, 0x3f800000, 0xbf800000);
    lemma_sub_singleton(arch, 0x80000000, 0);
    lemma_sub_singleton(arch, 0x80000000, 0x80000000);
    lemma_mul_singleton(arch, 0, 0xbf800000);
    lemma_mul_singleton(arch, 0x80000000, 0xbf800000);
}

/// Both tie directions near one, signed half-min-subnormal underflow, and
/// the midpoint between the largest subnormal and the smallest normal.
proof fn binary_midpoints(arch: TargetArch)
    ensures
        add_rn_f32(arch, 0x3f800000, 0x33800000) == ScalarResult::Finite(set![0x3f800000int]),
        sub_rn_f32(arch, 0x3f800001, 0xb3800000) == ScalarResult::Finite(set![0x3f800002int]),
        mul_rn_f32(arch, 1, 0x3f000000) == ScalarResult::Finite(set![0int]),
        mul_rn_f32(arch, 0x80000001, 0x3f000000) == ScalarResult::Finite(set![0x80000000int]),
        mul_rn_f32(arch, 0x00ffffff, 0x3f000000) == ScalarResult::Finite(set![0x00800000int]),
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
        let half = binary_value(t, 0x3f000000);
        let down = rat_add(binary_value(t, 0x3f800000), binary_value(t, 0x33800000));
        let up = rat_sub(binary_value(t, 0x3f800001), binary_value(t, 0xb3800000));
        &&& t.sign_bit() == 0x80000000
        &&& t.finite(0x3f800000) && t.finite(0x33800000)
        &&& t.finite(0x3f800001) && t.finite(0xb3800000)
        &&& t.finite(1) && t.finite(0x80000001) && t.finite(0x00ffffff) && t.finite(0x3f000000)
        &&& t.castable(rat_real(down)) && rn_cell(t, 0x3f800000, down, false)
        &&& t.castable(rat_real(up)) && rn_cell(t, 0x3f800002, up, false)
        &&& t.castable(rat_real(rat_mul(binary_value(t, 1), half)))
        &&& t.castable(rat_real(rat_mul(binary_value(t, 0x80000001), half)))
        &&& t.castable(rat_real(rat_mul(binary_value(t, 0x00ffffff), half)))
        &&& rn_cell(t, 0, rat_mul(binary_value(t, 1), half), false)
        &&& rn_cell(t, 0x80000000, rat_mul(binary_value(t, 0x80000001), half), true)
        &&& rn_cell(t, 0x00800000, rat_mul(binary_value(t, 0x00ffffff), half), false)
    }) by (compute);
    let t = Storage::F32;
    let half = binary_value(t, 0x3f000000);
    lemma_binary_exact(0x3f800000, 0x33800000);
    lemma_binary_exact(0x3f800001, 0xb3800000);
    lemma_binary_exact(1, 0x3f000000);
    lemma_binary_exact(0x80000001, 0x3f000000);
    lemma_binary_exact(0x00ffffff, 0x3f000000);
    let down = lemma_add_singleton(arch, 0x3f800000, 0x33800000);
    lemma_rn_cell_unique(
        down,
        0x3f800000,
        rat_add(binary_value(t, 0x3f800000), binary_value(t, 0x33800000)),
        false,
    );
    let up = lemma_sub_singleton(arch, 0x3f800001, 0xb3800000);
    lemma_rn_cell_unique(
        up,
        0x3f800002,
        rat_sub(binary_value(t, 0x3f800001), binary_value(t, 0xb3800000)),
        false,
    );
    let positive = lemma_mul_singleton(arch, 1, 0x3f000000);
    lemma_rn_cell_unique(positive, 0, rat_mul(binary_value(t, 1), half), false);
    let negative = lemma_mul_singleton(arch, 0x80000001, 0x3f000000);
    lemma_rn_cell_unique(negative, 0x80000000, rat_mul(binary_value(t, 0x80000001), half), true);
    let normal = lemma_mul_singleton(arch, 0x00ffffff, 0x3f000000);
    lemma_rn_cell_unique(normal, 0x00800000, rat_mul(binary_value(t, 0x00ffffff), half), false);
}

/// A separate multiply loses half a subnormal step. The fused sum instead
/// lands exactly on a midpoint and rounds up to the smallest normal.
proof fn separate_and_fused(arch: TargetArch)
    ensures
        mul_rn_f32(arch, 1, 0x3f000000) == ScalarResult::Finite(set![0int]),
        add_rn_f32(arch, 0, 0x007fffff) == ScalarResult::Finite(set![0x007fffffint]),
        fma_rn_f32(arch, 1, 0x3f000000, 0x007fffff).allows(0x00800000),
        !fma_rn_f32(arch, 1, 0x3f000000, 0x007fffff).allows(0x007fffff),
{
    binary_midpoints(arch);
    fma_boundaries(arch);
    lemma_zero(false);
    lemma_layout(0x007fffff);
    lemma_significand(0x007fffff);
    lemma_f32_range(0x007fffff);
    lemma_scale(103);
    let y = lemma_add_singleton(arch, 0, 0x007fffff);
    if y < 0x007fffff {
        lemma_f32_magnitude_order(y, 0x007fffff);
    } else if y > 0x007fffff {
        lemma_f32_magnitude_order(0x007fffff, y);
    }
}

/// Max finite plus a quarter spacing still rounds to max finite. The
/// midpoint itself is outside the castable interval on either side.
proof fn binary_limits(arch: TargetArch)
    ensures
        add_rn_f32(arch, 0x7f7fffff, 0x72800000) == ScalarResult::Finite(set![0x7f7fffffint]),
        add_rn_f32(arch, 0x7f7fffff, 0x73000000) is Exceptional,
        sub_rn_f32(arch, 0xff7fffff, 0x73000000) is Exceptional,
        mul_rn_f32(arch, 0x7f7fffff, 0x40000000) is Exceptional,
        add_rn_f32(arch, 0x7f800000, 0) is Unsupported,
        sub_rn_f32(arch, 0, 0x7fc00000) is Unsupported,
        mul_rn_f32(arch, 0, 0x7fc00000) is Unsupported,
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
        let last = binary_value(t, 0x7f7fffff);
        let x = rat_add(last, binary_value(t, 0x72800000));
        let half = binary_value(t, 0x73000000);
        &&& t.finite(0x7f7fffff) && t.finite(0xff7fffff) && t.sign_bit() == 0x80000000
        &&& t.finite(0x72800000) && t.finite(0x73000000) && t.finite(0x40000000)
        &&& !t.finite(0x7f800000) && !t.finite(0x7fc00000)
        &&& t.castable(rat_real(x)) && rn_cell(t, 0x7f7fffff, x, false)
        &&& !t.castable(rat_real(rat_add(last, half)))
        &&& !t.castable(rat_real(rat_sub(binary_value(t, 0xff7fffff), half)))
        &&& !t.castable(rat_real(rat_mul(last, binary_value(t, 0x40000000))))
    }) by (compute);
    let t = Storage::F32;
    let x = rat_add(binary_value(t, 0x7f7fffff), binary_value(t, 0x72800000));
    lemma_binary_exact(0x7f7fffff, 0x72800000);
    let y = lemma_add_singleton(arch, 0x7f7fffff, 0x72800000);
    lemma_rn_cell_unique(y, 0x7f7fffff, x, false);
    lemma_binary_exact(0x7f7fffff, 0x73000000);
    lemma_binary_exact(0xff7fffff, 0x73000000);
    lemma_binary_exact(0x7f7fffff, 0x40000000);
    lemma_binary_overflow(arch, 0x7f7fffff, 0x73000000);
    lemma_binary_overflow(arch, 0xff7fffff, 0x73000000);
    lemma_binary_overflow(arch, 0x7f7fffff, 0x40000000);
    lemma_binary_nonfinite(arch, 0x7f800000, 0);
    lemma_binary_nonfinite(arch, 0, 0x7fc00000);
}

} // verus!
