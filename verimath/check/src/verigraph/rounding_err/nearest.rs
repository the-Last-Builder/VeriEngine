//! Totality of nearest-even rounding across the three accumulator formats.
//! The finite codes of each sign are contiguous and strictly ordered by magnitude.
use super::*;
use verimath_model::rounding::interval::completed::codes;

verus! {

pub(super) proof fn lemma_float_bracket_cut(t: Storage, b: int, m: Cut) -> (lo: int)
    requires
        t.is_acc_float(),
        m.wf(),
        t.finite(b),
        Cut::point(float_mag(t, b)).le(m),
    ensures
        t.finite(lo),
        (lo >= t.sign_bit()) == (b >= t.sign_bit()),
        Cut::point(float_mag(t, lo)).le(m),
        t.finite(lo + 1) ==> m.below(float_mag(t, lo + 1)),
    decreases (2 * t.sign_bit() - b),
{
    lemma_float_layout(t, b);
    lemma_float_layout(t, b + 1);
    if t.finite(b + 1) {
        assert((b + 1 >= t.sign_bit()) == (b >= t.sign_bit()));
        let next = Cut::point(float_mag(t, b + 1));
        cut_proofs::lemma_point(float_mag(t, b + 1));
        cut_proofs::lemma_order(next, m);
        if next.le(m) {
            lemma_float_bracket_cut(t, b + 1, m)
        } else {
            limits_proofs::lemma_endpoints(m, float_mag(t, b + 1));
            b
        }
    } else {
        b
    }
}

pub(super) proof fn lemma_float_mag_le_max_step(t: Storage, b: int)
    requires
        t.is_acc_float(),
        t.finite(b),
    ensures
        float_mag(t, b) <= real_dy(acc_float_max_finite_dy(t)),
    decreases (2 * t.sign_bit() - b),
{
    lemma_float_layout(t, b);
    lemma_float_layout(t, b + 1);
    if t.finite(b + 1) {
        lemma_float_spacing(t, b);
        lemma_float_mag_le_max_step(t, b + 1);
    } else {
        lemma_float_max_finite(t, b);
    }
}

proof fn increasing(t: Storage, a: int, b: int)
    requires
        t.is_acc_float(),
        t.finite(a),
        t.finite(b),
        a < b,
        (a >= t.sign_bit()) == (b >= t.sign_bit()),
    ensures
        float_mag(t, a) < float_mag(t, b),
        if a >= t.sign_bit() {
            t.decode(b) < t.decode(a)
        } else {
            t.decode(a) < t.decode(b)
        },
    decreases b - a,
{
    lemma_float_layout(t, a);
    lemma_float_layout(t, b);
    lemma_float_layout(t, a + 1);
    lemma_float_significand(t, a);
    lemma_float_significand(t, b);
    lemma_float_spacing(t, a);
    if a + 1 < b {
        increasing(t, a + 1, b);
    }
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

proof fn farther(x: Cut, u: real, v: real, w: real)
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

// A local winner beats all more distant competitors of its sign.
// An adjacent word can tie in distance, but has the opposite parity.
proof fn same_sign(t: Storage, b: int, c: int, x: Cut)
    requires
        t.is_acc_float(),
        x.wf(),
        t.finite(b),
        t.finite(c),
        b != c,
        (b >= t.sign_bit()) == (c >= t.sign_bit()),
        codes::preferred(
            t,
            b,
            if b < c {
                b + 1
            } else {
                b - 1
            },
            x,
        ),
    ensures
        codes::preferred(t, b, c, x),
        !codes::preferred(t, c, b, x),
{
    let n = if b < c {
        b + 1
    } else {
        b - 1
    };
    if n != c {
        lemma_float_layout(t, b);
        lemma_float_layout(t, n);
        lemma_float_layout(t, c);
        if b < c {
            increasing(t, b, n);
            increasing(t, n, c);
        } else {
            increasing(t, c, n);
            increasing(t, n, b);
        }
        farther(x, t.decode(b), t.decode(n), t.decode(c));
    }
}

proof fn select(t: Storage, b: int, x: Cut) -> (winner: int)
    requires
        t.is_acc_float(),
        x.wf(),
        t.finite(b),
        (b >= t.sign_bit()) == x.below(0real),
        b % t.sign_bit() != 0 ==> codes::preferred(t, b, b - 1, x),
    ensures
        codes::nearest_candidate(t, winner, x),
        forall|c: int| #[trigger] codes::nearest_candidate(t, c, x) ==> c == winner,
    decreases 2 * t.sign_bit() - b,
{
    lemma_float_layout(t, b);
    lemma_float_layout(t, b + 1);
    if t.finite(b + 1) && !codes::preferred(t, b, b + 1, x) {
        exclusive(x, t.decode(b), t.decode(b + 1));
        select(t, b + 1, x)
    } else {
        let z = if x.below(0real) {
            t.sign_bit()
        } else {
            0int
        };
        if b != z {
            same_sign(t, b, z, x);
            assert(closer(x, t.decode(b), 0real));
        }
        assert forall|c: int| #[trigger] t.finite(c) implies codes::preferred(t, b, c, x) by {
            lemma_float_layout(t, c);
            if (c >= t.sign_bit()) == x.below(0real) {
                if b != c {
                    same_sign(t, b, c, x);
                }
            } else {
                lemma_float_significand(t, c);
                if b != z && t.decode(c) != 0real {
                    lemma_float_significand(t, b);
                    farther(x, t.decode(b), 0real, t.decode(c));
                } else if b == z && x.below(0real) {
                    let r = choose|r: real| r < 0real && !x.above(r);
                    assert(!x.above(t.decode(c) / 2real));
                } else if b == z && x.below(t.decode(c) / 2real) {
                    let r = choose|r: real| r < t.decode(c) / 2real && !x.above(r);
                    assert(x.below(0real));
                }
            }
        }
        assert forall|c: int| #[trigger] codes::nearest_candidate(t, c, x) implies c == b by {
            if c != b {
                lemma_float_layout(t, c);
                same_sign(t, b, c, x);
                assert(codes::preferred(t, c, b, x));
            }
        }
        b
    }
}

pub(crate) proof fn nearest_defined_for_float(t: Storage, x: Cut)
    requires
        t.is_acc_float(),
        x.wf(),
    ensures
        codes::nearest_ok(t, x),
{
    let z = if x.below(0real) {
        t.sign_bit()
    } else {
        0int
    };
    lemma_float_layout(t, z);
    let winner = select(t, z, x);
    assert(codes::nearest_candidate(t, winner, x));
}

} // verus!
