//! Nearest-even F32 on cuts. Only the input is completed: decoded values,
//! their midpoints and the overflow boundaries are all native field elements.
use super::*;
use verikernel_spec_model::analysis::*;

verus! {

/// Strict distance order. Neither direction holds for equal values (including
/// the two zeros) or at an exact midpoint.
pub open spec fn closer(x: Cut, u: real, v: real) -> bool {
    let m = (u + v) / 2real;
    (u < v && x.below(m)) || (v < u && x.above(m))
}

/// The two distance conditions in `Storage::nearest_candidate`, with parity
/// deciding only ties. The sign test belongs to the candidate, not the pair.
pub open spec fn preferred(b: int, c: int, x: Cut) -> bool {
    let u = Storage::F32.decode(b);
    let v = Storage::F32.decode(c);
    !closer(x, v, u) && (!closer(x, u, v) && c % 2 == 0 ==> b % 2 == 0)
}

pub open spec fn nearest_candidate(b: int, x: Cut) -> bool {
    let t = Storage::F32;
    &&& t.finite(b)
    &&& (b >= t.sign_bit()) == x.below(0real)
    &&& forall|c: int| #[trigger] t.finite(c) ==> preferred(b, c, x)
}

pub open spec fn nearest_defined(x: Cut) -> bool {
    exists|b: int|
        nearest_candidate(b, x) && forall|c: int| #[trigger] nearest_candidate(c, x) ==> c == b
}

pub open spec fn nearest(x: Cut) -> int {
    choose|b: int| nearest_candidate(b, x)
}

pub open spec fn castable(x: Cut) -> bool {
    let limit = two(128) - two(103);
    x.above(-limit) && x.below(limit)
}

proof fn exclusive(x: Cut, u: real, v: real)
    requires
        x.wf(),
    ensures
        !(closer(x, u, v) && closer(x, v, u)),
{
    let m = (u + v) / 2real;
    if x.below(m) {
        let r = choose|r: real| r < m && !x.above(r);
        assert(!x.above(m));
    }
}

// If u does not lose to v, every value strictly beyond v loses strictly.
proof fn beyond(x: Cut, u: real, v: real, w: real)
    requires
        x.wf(),
        u < v < w || w < v < u,
        !closer(x, v, u),
    ensures
        closer(x, u, w),
        !closer(x, w, u),
{
    if u < v {
        assert(!x.above((v + u) / 2real));
        assert(x.below((u + w) / 2real));
    } else if !x.above((u + w) / 2real) {
        assert(x.below((v + u) / 2real));
    }
    exclusive(x, u, w);
}

// Same-sign codes increase strictly in magnitude. Only the first step toward
// c can tie, and its two endpoints have different parity.
proof fn same_sign(b: int, c: int, x: Cut)
    requires
        x.wf(),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        (b >= Storage::F32.sign_bit()) == (c >= Storage::F32.sign_bit()),
        b != c,
        preferred(
            b,
            if b < c {
                b + 1
            } else {
                b - 1
            },
            x,
        ),
    ensures
        preferred(b, c, x),
        !preferred(c, b, x),
{
    let t = Storage::F32;
    let n = if b < c {
        b + 1
    } else {
        b - 1
    };
    if n != c {
        lemma_layout(b);
        lemma_layout(n);
        lemma_layout(c);
        lemma_significand(b);
        lemma_significand(n);
        lemma_significand(c);
        if b < c {
            lemma_f32_magnitude_order(b, n);
            lemma_f32_magnitude_order(n, c);
        } else {
            lemma_f32_magnitude_order(c, n);
            lemma_f32_magnitude_order(n, b);
        }
        beyond(x, t.decode(b), t.decode(n), t.decode(c));
    }
}

// Start at the zero of the required sign. Advance only when the next word
// wins; the preceding word then loses. The last finite word has no successor.
proof fn select(b: int, x: Cut) -> (winner: int)
    requires
        x.wf(),
        Storage::F32.finite(b),
        (b >= Storage::F32.sign_bit()) == x.below(0real),
        b % Storage::F32.sign_bit() != 0 ==> preferred(b, b - 1, x),
    ensures
        nearest_candidate(winner, x),
        forall|c: int| #[trigger] nearest_candidate(c, x) ==> c == winner,
    decreases 0x100000000 - b,
{
    let t = Storage::F32;
    lemma_layout(b);
    lemma_layout(b + 1);
    if t.finite(b + 1) && !preferred(b, b + 1, x) {
        exclusive(x, t.decode(b), t.decode(b + 1));
        select(b + 1, x)
    } else {
        let z = if x.below(0real) {
            t.sign_bit()
        } else {
            0
        };
        lemma_zero(x.below(0real));
        if b != z {
            same_sign(b, z, x);
            assert(closer(x, t.decode(b), 0real));
        }
        assert forall|c: int| #[trigger] t.finite(c) implies preferred(b, c, x) by {
            lemma_layout(c);
            if (c >= t.sign_bit()) == x.below(0real) {
                if b != c {
                    same_sign(b, c, x);
                }
            } else {
                // Zero on the requested side also beats or ties every word
                // of the opposite sign, including the other zero.
                lemma_significand(c);
                if b != z && t.decode(c) != 0real {
                    lemma_significand(b);
                    beyond(x, t.decode(b), 0real, t.decode(c));
                } else if b == z && x.below(0real) {
                    let r = choose|r: real| r < 0real && !x.above(r);
                    assert(!x.above(t.decode(c) / 2real));
                } else if b == z && x.below(t.decode(c) / 2real) {
                    let r = choose|r: real| r < t.decode(c) / 2real && !x.above(r);
                    assert(x.below(0real));
                }
            }
        }
        assert forall|c: int| #[trigger] nearest_candidate(c, x) implies c == b by {
            if b != c {
                lemma_layout(c);
                same_sign(b, c, x);
                assert(preferred(c, b, x));
            }
        }
        b
    }
}

/// Finite nearest is total, even outside the narrower domain of a cast.
pub proof fn lemma_nearest_defined(x: Cut)
    requires
        x.wf(),
    ensures
        nearest_defined(x),
        nearest_candidate(nearest(x), x),
        forall|c: int| #[trigger] nearest_candidate(c, x) ==> c == nearest(x),
{
    lemma_layout(0);
    lemma_zero(x.below(0real));
    let b = select(
        if x.below(0real) {
            Storage::F32.sign_bit()
        } else {
            0
        },
        x,
    );
    assert(nearest_candidate(b, x));
    assert(nearest_candidate(nearest(x), x));
}

/// Point embedding preserves every pairwise comparison, hence every candidate
/// (including its zero sign), the unique choice, and the open overflow test.
pub proof fn lemma_nearest_point(r: real)
    ensures
        ({
            let x = Cut::point(r);
            let t = Storage::F32;
            &&& x.wf()
            &&& forall|u: real, v: real| #[trigger] closer(x, u, v) == (abs(u - r) < abs(v - r))
            &&& forall|b: int| #[trigger] nearest_candidate(b, x) == t.nearest_candidate(b, r)
            &&& nearest_defined(x) == t.nearest_defined(r)
            &&& nearest_defined(x) ==> nearest(x) == t.nearest(r)
            &&& castable(x) == t.castable(r)
        }),
{
    let x = Cut::point(r);
    let t = Storage::F32;
    lemma_point(r);
    assert forall|u: real, v: real| #[trigger] closer(x, u, v) == (abs(u - r) < abs(v - r)) by {
        assert(x.below((u + v) / 2real) == (r < (u + v) / 2real));
    }
    assert forall|b: int| #[trigger] nearest_candidate(b, x) == t.nearest_candidate(b, r) by {
        assert forall|c: int| #[trigger]
            preferred(b, c, x) == {
                let db = abs(t.decode(b) - r);
                let dc = abs(t.decode(c) - r);
                db <= dc && (db == dc && c % 2 == 0 ==> b % 2 == 0)
            } by {
            assert(closer(x, t.decode(b), t.decode(c)) == (abs(t.decode(b) - r) < abs(
                t.decode(c) - r,
            )));
            assert(closer(x, t.decode(c), t.decode(b)) == (abs(t.decode(c) - r) < abs(
                t.decode(b) - r,
            )));
        }
    }
    lemma_nearest_defined(x);
    assert(t.nearest_candidate(nearest(x), r));
    assert forall|c: int| #[trigger] t.nearest_candidate(c, r) implies c == nearest(x) by {
        assert(nearest_candidate(c, x));
    }
    assert(t.nearest_candidate(t.nearest(r), r));
}

/// A competing midpoint cannot be strictly inside the cell: the native theorem
/// would give a strict winner at that very tie. An interior point determines
/// which side wins, and strict cut bounds exclude both boundary ties.
pub proof fn lemma_completed_cell(b: int, lo: real, hi: real, x: Cut)
    requires
        x.wf(),
        strict_cell(b, lo, hi),
        x.above(lo),
        x.below(hi),
    ensures
        nearest_defined(x),
        castable(x),
        nearest(x) == b,
        forall|c: int| #[trigger]
            Storage::F32.finite(c) && c != b ==> closer(
                x,
                Storage::F32.decode(b),
                Storage::F32.decode(c),
            ),
{
    let t = Storage::F32;
    let q = (lo + hi) / 2real;
    lemma_strict_cell(b, lo, hi, q);
    let limit = two(128) - two(103);
    if limit < hi {
        lemma_strict_cell(b, lo, hi, limit);
    }
    let r = choose|r: real| r < hi && !x.above(r);
    assert(x.below(limit));
    assert forall|c: int| #[trigger] t.finite(c) && c != b implies closer(
        x,
        t.decode(b),
        t.decode(c),
    ) by {
        let u = t.decode(b);
        let v = t.decode(c);
        let m = (u + v) / 2real;
        assert(abs(u - q) < abs(v - q));
        if lo < m < hi {
            lemma_strict_cell(b, lo, hi, m);
            assert(abs(u - m) < abs(v - m));
        }
        if u < v {
            assert(hi <= m);
            assert(x.below(m));
        } else {
            assert(m <= lo);
            assert(x.above(m));
        }
    }
    lemma_nearest_defined(x);
    assert(preferred(nearest(x), b, x));
}

pub proof fn lemma_inverse_root_nearest()
    ensures
        ({
            let x = Cut::point(128real).sqrt().reciprocal();
            &&& x == Cut::point(128real).reciprocal().sqrt()
            &&& x.wf()
            &&& nearest_defined(x)
            &&& castable(x)
            &&& nearest(x) == 0x3db504f3
            &&& forall|c: int| #[trigger]
                Storage::F32.finite(c) && c != 0x3db504f3 ==> closer(
                    x,
                    Storage::F32.decode(0x3db504f3),
                    Storage::F32.decode(c),
                )
        }),
{
    lemma_point(128real);
    multiplication::lemma_inverse_sqrt(Cut::point(128real));
    multiplication::lemma_inverse_sqrt_cell();
    lemma_scaling_cells();
    lemma_completed_cell(
        0x3db504f3,
        23726565real / 268435456real,
        23726567real / 268435456real,
        Cut::point(128real).sqrt().reciprocal(),
    );
}

pub proof fn lemma_inverse_log_nearest()
    ensures
        ({
            let x = Cut::point(2real).log().reciprocal();
            &&& x.wf()
            &&& nearest_defined(x)
            &&& castable(x)
            &&& nearest(x) == 0x3fb8aa3b
            &&& forall|c: int| #[trigger]
                Storage::F32.finite(c) && c != 0x3fb8aa3b ==> closer(
                    x,
                    Storage::F32.decode(0x3fb8aa3b),
                    Storage::F32.decode(c),
                )
        }),
{
    logarithm::lemma_inverse_log_cell();
    lemma_scaling_cells();
    lemma_completed_cell(
        0x3fb8aa3b,
        24204405real / 16777216real,
        24204407real / 16777216real,
        Cut::point(2real).log().reciprocal(),
    );
}

/// The dyadics enclose the exact value. The rounded F32 operand is
/// strictly below that enclosure, not a substitute for either endpoint.
pub open spec fn profile_log2_e(p: HwNumericProfile) -> bool {
    let x = Cut::point(2real).log().reciprocal();
    &&& x.wf()
    &&& x.above(real_dy(p.log2_e_lo))
    &&& x.below(real_dy(p.log2_e_hi))
    &&& nearest_defined(x)
    &&& castable(x)
    &&& nearest(x) == p.log2_e_f32_bits as int
    &&& Storage::F32.decode(p.log2_e_f32_bits as int) < real_dy(p.log2_e_lo)
}

pub proof fn lemma_profile_log2_e(arch: TargetArch)
    ensures
        profile_log2_e(spec_hw_profile(arch)),
{
    logarithm::lemma_inverse_log_dyadics();
    lemma_inverse_log_nearest();
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(95) == 39614081257132168796771975168) by (compute);
    assert(Storage::F32.decode(0x3fb8aa3b) == 12102203real / 8388608real) by (compute);
}

/// The left endpoint is not in the open cell. It chooses the even predecessor.
pub proof fn lemma_lower_midpoint()
    ensures
        ({
            let m = 23726565real / 268435456real;
            let x = Cut::point(m);
            &&& x.wf()
            &&& !x.above(m)
            &&& nearest_defined(x)
            &&& castable(x)
            &&& nearest(x) == 0x3db504f2
            &&& nearest(x) != 0x3db504f3
        }),
{
    let m = 23726565real / 268435456real;
    lemma_scaling_midpoint();
    lemma_nearest_point(m);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.castable(23726565real / 268435456real)) by (compute);
}

} // verus!
