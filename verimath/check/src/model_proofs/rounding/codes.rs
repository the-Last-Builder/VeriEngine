//! Proof laws for completed-real floor and IEEE-754 integer-code nearest-even rounding.
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::interval::completed;
use verimath_model::rounding::interval::completed::codes as codes_spec;
use verimath_model::rounding::interval::completed::codes::*;
use verimath_model::rounding::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_floor(x: Cut)
    requires
        x.wf(),
    ensures
        floor_cell(x, codes_spec::floor(x)),
        forall|n: int| #[trigger] floor_cell(x, n) ==> n == codes_spec::floor(x),
{
    // A unit bracket leaves just one integer boundary to decide. A cut equal
    // to that boundary lies in the upper cell, not the lower one.
    let p = crate::model_proofs::analysis::lemma_bracket(x, 1real);
    let i = p.floor();
    assert((i as real) <= p < i as real + 1real);
    if x.below(i as real) {
        let r = choose|r: real| r < i as real && !x.above(r);
        assert(x.above(r));
    }
    assert(x.below(i as real + 2real));
    let k = if x.below(i as real + 1real) {
        i
    } else {
        i + 1
    };
    assert(floor_cell(x, k));
    assert(floor_cell(x, codes_spec::floor(x)));
    assert forall|n: int| #[trigger] floor_cell(x, n) implies n == codes_spec::floor(x) by {
        if n < codes_spec::floor(x) {
            let r = choose|r: real| r < n as real + 1real && !x.above(r);
            assert(x.below(codes_spec::floor(x) as real));
        } else if codes_spec::floor(x) < n {
            let r = choose|r: real| r < codes_spec::floor(x) as real + 1real && !x.above(r);
            assert(x.below(n as real));
        }
    }
}

/// Round in value space, saturate, then encode (including I32 two's complement).
pub proof fn lemma_integer(t: Storage, x: Cut)
    requires
        t.integer(),
        x.wf(),
    ensures
        nearest_ok(t, x),
        castable(t, x),
        t.finite(nearest(t, x)),
        decode_int_bits(t, nearest(t, x)) == saturated(t, x),
        t.decode(nearest(t, x)) == saturated(t, x) as real,
        t.min_int() <= saturated(t, x) <= t.max_int(),
        ({
            let n = codes_spec::floor(x);
            let m = n as real + 0.5real;
            &&& floor_cell(x, n)
            &&& x.below(m) ==> round_half_even(x) == n
            &&& x.above(m) ==> round_half_even(x) == n + 1
            &&& !x.below(m) && !x.above(m) ==> round_half_even(x) % 2 == 0
        }),
{
    lemma_floor(x);
    let m = codes_spec::floor(x) as real + 0.5real;
    if x.below(m) {
        let r = choose|r: real| r < m && !x.above(r);
        assert(!x.above(m));
    }
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(8) == 256 && pow2(16) == 65536 && pow2(31) == 2147483648 && pow2(32) == 4294967296
        && pow2(64) == 18446744073709551616) by (compute);
    assert(t.min_int() <= saturated(t, x) <= t.max_int());
}

pub proof fn lemma_nearest(t: Storage, x: Cut)
    requires
        x.wf(),
        nearest_ok(t, x),
    ensures
        t.finite(nearest(t, x)),
        !t.integer() ==> nearest_candidate(t, nearest(t, x), x),
        !t.integer() ==> forall|c: int| #[trigger]
            nearest_candidate(t, c, x) ==> c == nearest(t, x),
{
    if t.integer() {
        lemma_integer(t, x);
    } else {
        let b = choose|b: int|
            nearest_candidate(t, b, x) && forall|c: int| #[trigger]
                nearest_candidate(t, c, x) ==> c == b;
        assert(nearest_candidate(t, nearest(t, x), x));
        assert(b == nearest(t, x));
    }
}

pub proof fn lemma_floor_point(r: real)
    ensures
        Cut::point(r).wf(),
        codes_spec::floor(Cut::point(r)) == r.floor(),
        round_half_even(Cut::point(r)) == Storage::round_half_even(r),
{
    cut_proofs::lemma_point(r);
    let x = Cut::point(r);
    lemma_floor(x);
    assert(floor_cell(x, r.floor()));
    assert(codes_spec::floor(x) == r.floor());
    assert(x.below(r.floor() as real + 0.5real) == (r < r.floor() as real + 0.5real));
}

/// Every pairwise comparison (hence every candidate and uniqueness test) is
/// preserved, without inferring the existence of any noninteger candidate.
pub proof fn lemma_nearest_point(t: Storage, r: real)
    ensures
        ({
            let x = Cut::point(r);
            &&& x.wf()
            &&& forall|u: real, v: real| #[trigger]
                completed::closer(x, u, v) == (abs(u - r) < abs(v - r))
            &&& forall|b: int| #[trigger] nearest_candidate(t, b, x) == t.nearest_candidate(b, r)
            &&& nearest_ok(t, x) == t.nearest_ok(r)
            &&& nearest_ok(t, x) ==> nearest(t, x) == t.nearest(r)
            &&& castable(t, x) == t.castable(r)
        }),
{
    let x = Cut::point(r);
    cut_proofs::lemma_point(r);
    assert forall|u: real, v: real| #[trigger]
        completed::closer(x, u, v) == (abs(u - r) < abs(v - r)) by {
        assert(x.below((u + v) / 2real) == (r < (u + v) / 2real));
    }
    assert forall|b: int| #[trigger] nearest_candidate(t, b, x) == t.nearest_candidate(b, r) by {
        assert forall|c: int| #[trigger]
            preferred(t, b, c, x) == {
                let db = abs(t.decode(b) - r);
                let dc = abs(t.decode(c) - r);
                db <= dc && (db == dc && c % 2 == 0 ==> b % 2 == 0)
            } by {
            assert(completed::closer(x, t.decode(b), t.decode(c)) == (abs(t.decode(b) - r) < abs(
                t.decode(c) - r,
            )));
            assert(completed::closer(x, t.decode(c), t.decode(b)) == (abs(t.decode(c) - r) < abs(
                t.decode(b) - r,
            )));
        }
    }
    if t.integer() {
        lemma_floor_point(r);
    } else {
        if nearest_ok(t, x) {
            lemma_nearest(t, x);
            assert(t.nearest_candidate(nearest(t, x), r));
            assert forall|c: int| #[trigger] t.nearest_candidate(c, r) implies c == nearest(
                t,
                x,
            ) by {
                assert(nearest_candidate(t, c, x));
            }
            assert(t.nearest_candidate(t.nearest(r), r));
        }
        if t.nearest_defined(r) {
            let b = choose|b: int|
                t.nearest_candidate(b, r) && forall|c: int| #[trigger]
                    t.nearest_candidate(c, r) ==> c == b;
            assert(nearest_candidate(t, b, x));
            assert forall|c: int| #[trigger] nearest_candidate(t, c, x) implies c == b by {
                assert(t.nearest_candidate(c, r));
            }
        }
    }
}

// Negative floor is not truncation. Exercise both directions of the tie rule,
// signed coding and saturation rather than wrapping at the unsigned endpoints.
proof fn integer_boundaries()
    ensures
        codes_spec::floor(Cut::point(-1.5real)) == -2,
        nearest(Storage::I32, Cut::point(-1.5real)) == 4294967294,
        nearest(Storage::I32, Cut::point(-2.5real)) == 4294967294,
        nearest(Storage::U8, Cut::point(1.5real)) == 2,
        nearest(Storage::U8, Cut::point(2.5real)) == 2,
        nearest(Storage::U8, Cut::point(-1.5real)) == 0,
        nearest(Storage::U8, Cut::point(255.5real)) == 255,
{
    lemma_floor_point(-1.5real);
    lemma_floor_point(-2.5real);
    lemma_floor_point(1.5real);
    lemma_floor_point(2.5real);
    lemma_floor_point(255.5real);
}

spec fn zero_layout_ok(t: Storage) -> bool {
    let unit = pow2(t.fraction_bits()) as int;
    let bias = t.sign_bit() / (2 * unit) - 1;
    &&& t.sign_bit() == 32768 && pow2(t.bits()) == 65536
    &&& t.finite(0) && t.decode(0) == 0real
    &&& t.finite(32768) && t.decode(32768) == 0real
    &&& unit > 0 && bias <= 127
    &&& two(1 - bias) / unit as real >= two(-133)
}

proof fn zero_layout(t: Storage)
    requires
        t == Storage::F16 || t == Storage::Bf16,
    ensures
        zero_layout_ok(t),
        0real < 2real * two(-135) < two(-133) < two(-126),
{
    reveal(vstd::arithmetic::power::pow);
    assert(0real < 2real * two(-135) < two(-133) < two(-126)) by (compute);
    assert(zero_layout_ok(Storage::F16) && zero_layout_ok(Storage::Bf16)) by (compute);
}

// In both 16-bit formats the least nonzero magnitude is at least 2^-133.
// The exponent-zero branch needs the subnormal spacing, not a hidden one.
proof fn zero_gap(t: Storage, b: int)
    requires
        t == Storage::F16 || t == Storage::Bf16,
        t.finite(b),
    ensures
        t.sign_bit() == 32768,
        b == 0 || b == 32768 ==> t.decode(b) == 0real,
        b != 0 && b != 32768 ==> abs(t.decode(b)) >= two(-133),
{
    let unit = pow2(t.fraction_bits()) as int;
    let mag = b % t.sign_bit();
    let e = mag / unit;
    let bias = t.sign_bit() / (2 * unit) - 1;
    let f = (mag % unit) as real / unit as real;
    zero_layout(t);
    if b == 0 || b == 32768 {
        return;
    }
    lemma_mod_bound(b, t.sign_bit());
    lemma_fundamental_div_mod(b, t.sign_bit());
    assert(mag > 0) by (nonlinear_arith)
        requires
            0 <= b < 65536,
            b != 0,
            b != 32768,
            t.sign_bit() == 32768,
            mag >= 0,
            b == t.sign_bit() * (b / t.sign_bit()) + mag,
    ;
    lemma_mod_bound(mag, unit);
    lemma_fundamental_div_mod(mag, unit);
    assert(e >= 0 && (e == 0 ==> mag % unit == mag)) by (nonlinear_arith)
        requires
            mag > 0,
            unit > 0,
            0 <= mag % unit < unit,
            mag == unit * e + mag % unit,
    ;
    assert(f >= 0real) by (nonlinear_arith)
        requires
            unit > 0,
            mag % unit >= 0,
            f == (mag % unit) as real / unit as real,
    ;
    if e == 0 {
        assert(mag % unit == mag);
        assert(two(1 - bias) / unit as real >= two(-133));
        assert(f * two(1 - bias) == mag as real * (two(1 - bias) / unit as real))
            by (nonlinear_arith)
            requires
                unit > 0,
                f == mag as real / unit as real,
        ;
        assert(f * two(1 - bias) >= two(-133)) by (nonlinear_arith)
            requires
                mag >= 1,
                f * two(1 - bias) == mag as real * (two(1 - bias) / unit as real),
                two(1 - bias) / unit as real >= two(-133) > 0real,
        ;
    } else {
        let n = (e - bias + 126) as nat;
        assert(e - bias == -126 + n);
        value_proofs::lemma_two_shift(-126, n);
        lemma_pow2_pos(n);
        assert(f >= 0real);
        assert((1real + f) * two(e - bias) >= two(-126)) by (nonlinear_arith)
            requires
                f >= 0real,
                two(-126) > 0real,
                two(e - bias) == pow2(n) as real * two(-126),
                pow2(n) >= 1,
        ;
    }
}

// Compare just one competitor with the origin. No nearest-code quantifiers
// or decode arithmetic are needed to decide which side of its midpoint wins.
proof fn zero_pair(t: Storage, c: int, r: real)
    requires
        t == Storage::F16 || t == Storage::Bf16,
        t.finite(c),
        r == 0real || r == -two(-135),
    ensures
        !completed::closer(Cut::point(r), t.decode(c), 0real),
        c != 0 && c != 32768 ==> completed::closer(Cut::point(r), 0real, t.decode(c)),
{
    zero_layout(t);
    zero_gap(t, c);
    cut_proofs::lemma_point(r);
    let m = t.decode(c) / 2real;
    assert(Cut::point(r).below(m) == (r < m));
}

// Exact zero selects +0; a tiny negative point selects -0. Both encodings
// are even and equally close, so parity alone would leave the choice ambiguous.
proof fn signed_zeros(t: Storage, r: real)
    requires
        t == Storage::F16 || t == Storage::Bf16,
        r == 0real || r == -two(-135),
    ensures
        nearest_ok(t, Cut::point(r)),
        nearest(t, Cut::point(r)) == if r < 0real {
            32768int
        } else {
            0int
        },
{
    let x = Cut::point(r);
    let z = if r < 0real {
        32768int
    } else {
        0int
    };
    cut_proofs::lemma_point(r);
    zero_layout(t);
    zero_gap(t, z);
    assert forall|c: int| #[trigger] t.finite(c) implies preferred(t, z, c, x) by {
        zero_pair(t, c, r);
    }
    assert(nearest_candidate(t, z, x));
    assert forall|c: int| #[trigger] nearest_candidate(t, c, x) implies c == z by {
        zero_pair(t, c, r);
        assert(preferred(t, c, z, x));
        assert(c == 0 || c == 32768);
    }
    assert(nearest_ok(t, x));
    lemma_nearest(t, x);
}

proof fn overflow_boundaries()
    ensures
        castable(Storage::F16, Cut::point(65504real)),
        !castable(Storage::F16, Cut::point(65520real)),
        !castable(Storage::F16, Cut::point(-65520real)),
        ({
            let limit = two(128) - two(119);
            &&& castable(Storage::Bf16, Cut::point(two(128) - two(120)))
            &&& !castable(Storage::Bf16, Cut::point(limit))
            &&& !castable(Storage::Bf16, Cut::point(-limit))
        }),
{
    let limit = two(128) - two(119);
    cut_proofs::lemma_point(65504real);
    cut_proofs::lemma_point(65520real);
    cut_proofs::lemma_point(-65520real);
    cut_proofs::lemma_point(two(128) - two(120));
    cut_proofs::lemma_point(limit);
    cut_proofs::lemma_point(-limit);
    reveal(vstd::arithmetic::power::pow);
    assert(0real < two(128) - two(120) < two(128) - two(119)) by (compute);
}

} // verus!
