//! A butterfly of distance k exchanges adjacent k-lane partial sums.
//! Each side sees the other half of the same group of 2k lanes.
use super::accumulation::*;
use super::*;
use verikernel_model::warp::shuffle::*;

verus! {

pub open spec fn span(s: nat) -> nat {
    if s == 0 {
        1
    } else if s == 1 {
        2
    } else if s == 2 {
        4
    } else if s == 3 {
        8
    } else if s == 4 {
        16
    } else {
        32
    }
}

pub open spec fn base(l: int, s: nat) -> int {
    l - l % (span(s) as int)
}

pub open spec fn peer(l: int, s: nat) -> int {
    shuffle_peer(l, span(s) as u32)
}

pub open spec fn ops(s: nat) -> nat {
    (257 * span(s) - 1) as nat
}

pub open spec fn sum(r: Row, l: int, s: nat) -> real {
    r.partial(base(l, s), span(s))
}

pub open spec fn partial(r: Row, l: int, s: nat, w: int) -> bool {
    tracks(w, sum(r, l, s), r.c.trips() + 3 + s, ops(s))
}

proof fn halves(l: int, s: nat)
    requires
        0 <= l < 32,
        s < 5,
    ensures
        ({
            let k = span(s);
            let a = base(l, s + 1);
            let b = base(l, s);
            let c = base(peer(l, s), s);
            &&& 0 <= peer(l, s) < 32
            &&& 0 <= a && a + 2 * k <= 32
            &&& span(s + 1) == 2 * k
            &&& (b == a && c == a + k) || (b == a + k && c == a)
        }),
{
    let u = l as u32;
    if s == 0 {
        assert((u ^ 1u32) == if u % 2u32 < 1 {
            u + 1u32
        } else {
            u - 1u32
        }) by (bit_vector)
            requires
                u < 32,
        ;
    } else if s == 1 {
        assert((u ^ 2u32) == if u % 4u32 < 2 {
            u + 2u32
        } else {
            u - 2u32
        }) by (bit_vector)
            requires
                u < 32,
        ;
    } else if s == 2 {
        assert((u ^ 4u32) == if u % 8u32 < 4 {
            u + 4u32
        } else {
            u - 4u32
        }) by (bit_vector)
            requires
                u < 32,
        ;
    } else if s == 3 {
        assert((u ^ 8u32) == if u % 16u32 < 8 {
            u + 8u32
        } else {
            u - 8u32
        }) by (bit_vector)
            requires
                u < 32,
        ;
    } else if s == 4 {
        assert((u ^ 16u32) == if u % 32u32 < 16 {
            u + 16u32
        } else {
            u - 16u32
        }) by (bit_vector)
            requires
                u < 32,
        ;
    }
}

pub proof fn join(r: Row, l: int, s: nat)
    requires
        r.valid(),
        0 <= l < 32,
        s < 5,
    ensures
        0 <= peer(l, s) < 32,
        span(s) < 32,
        ops(s + 1) == 2 * ops(s) + 1,
        sum(r, l, s) + sum(r, peer(l, s), s) == sum(r, l, s + 1),
        0real <= sum(r, l, s + 1) <= 16384real,
{
    halves(l, s);
    let k = span(s);
    let a = base(l, s + 1);
    stripe::join(r, a, k, k);
    stripe::group(r, a, 2 * k, r.c.trips());
}

pub proof fn first(r: Row, l: int, w: int)
    requires
        r.valid(),
        0 <= l < 32,
        accumulation::lane(r, l, r.c.trips(), w),
    ensures
        partial(r, l, 0, w),
        sum(r, l, 0) == r.stripe(l, r.c.trips()),
{
    hide(value);
    stripe::group(r, l, 1, r.c.trips());
    assert(base(l, 0) == l);
    assert(2 * r.c.trips() <= 256);
}

pub proof fn add(r: Row, l: int, s: nat, x: int, y: int)
    requires
        r.valid(),
        0 <= l < 32,
        s < 5,
        partial(r, l, s, x),
        partial(r, peer(l, s), s, y),
    ensures
        close(value(x) + value(y), sum(r, l, s + 1), r.c.trips() + 3 + s, 2 * ops(s)),
        Storage::F32.castable(value(x) + value(y)),
{
    hide(value);
    join(r, l, s);
    let d = r.c.trips() + 3 + s;
    combine(value(x), value(y), sum(r, l, s), sum(r, peer(l, s), s), d, (ops(s), ops(s)));
    range(value(x) + value(y), sum(r, l, s + 1), d, 2 * ops(s));
}

pub proof fn finish(r: Row, l: int, s: nat, x: int, y: int, w: int)
    requires
        r.valid(),
        0 <= l < 32,
        s < 5,
        partial(r, l, s, x),
        partial(r, peer(l, s), s, y),
        rounded(w, value(x) + value(y)),
    ensures
        partial(r, l, s + 1, w),
{
    hide(value);
    join(r, l, s);
    add(r, l, s, x, y);
    next(w, value(x) + value(y), sum(r, l, s + 1), r.c.trips() + 3 + s, 2 * ops(s));
}

pub proof fn total(r: Row, l: int, w: int)
    requires
        r.valid(),
        0 <= l < 32,
        partial(r, l, 5, w),
    ensures
        mean::reduced(r, w),
        sum(r, l, 5) == r.total().x,
{
    hide(value);
    stripe::total(r);
    assert(base(l, 5) == 0);
}

} // verus!
