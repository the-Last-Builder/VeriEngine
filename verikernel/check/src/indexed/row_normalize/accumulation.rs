//! Roundoff in sums of nonnegative terms. The relative coefficient
//! follows the reduction depth and the absolute allowance counts operations.
use super::*;

verus! {

pub open spec fn error(s: real, depth: nat, ops: nat) -> real {
    (s * depth as real) / 8388608real + ops as real / 1152921504606846976real
}

pub open spec fn close(v: real, s: real, d: nat, n: nat) -> bool {
    0real <= s && abs(v - s) <= error(s, d, n)
}

pub open spec fn tracks(w: int, s: real, d: nat, n: nat) -> bool {
    Storage::F32.finite(w) && close(value(w), s, d, n)
}

pub proof fn combine(x: real, y: real, s: real, t: real, d: nat, count: (nat, nat))
    requires
        close(x, s, d, count.0),
        close(y, t, d, count.1),
    ensures
        close(x + y, s + t, d, count.0 + count.1),
{
    assert((s + t) * d as real == s * d as real + t * d as real) by (nonlinear_arith);
}

pub proof fn range(x: real, s: real, d: nat, n: nat)
    requires
        close(x, s, d, n),
        d <= 200,
        n <= 16384,
        0real <= s <= 32768real,
    ensures
        abs(x) <= s + s / 32768real + 1real / 70368744177664real,
        Storage::F32.castable(x),
{
    assert(s * (d as real) <= s * 200real) by (nonlinear_arith)
        requires
            s >= 0real,
            (d as real) <= 200real,
    ;
    budget::small(x);
}

pub proof fn next(w: int, x: real, s: real, d: nat, n: nat)
    requires
        close(x, s, d, n),
        d <= 200,
        n <= 16384,
        s <= 32768real,
        rounded(w, x),
    ensures
        tracks(w, s, d + 1, n + 1),
{
    hide(value);
    range(x, s, d, n);
    assert(s * ((d + 1) as real) == s * (d as real) + s) by (nonlinear_arith)
        requires
            (d + 1) as real == d as real + 1real,
    ;
    assert(error(s, d + 1, n + 1) == error(s, d, n) + s / 8388608real + 1real
        / 1152921504606846976real);
}

proof fn squared(v: real, x: real)
    requires
        -2real <= x <= 2real,
        abs(v - x) <= abs(x) / 16777216real + tiny(),
    ensures
        close(v * v, x * x, 3, 1),
{
    let u = abs(x);
    let e = v - x;
    assert(x * x == u * u && 0real <= x * x) by (nonlinear_arith)
        requires
            u == x || u == -x,
    ;
    let z = e * e + 2real * e * x;
    assert(z == v * v - x * x) by (nonlinear_arith)
        requires
            e == v - x,
            z == e * e + 2real * e * x,
    ;
    assert(-error(x * x, 3, 1) <= z <= error(x * x, 3, 1)) by (nonlinear_arith)
        requires
            0real <= u <= 2real,
            -u <= x <= u,
            x * x == u * u,
            z == e * e + 2real * e * x,
            -(u / 16777216real + tiny()) <= e <= u / 16777216real + tiny(),
            tiny() == 1real / 1208925819614629174706176real,
            error(x * x, 3, 1) == (x * x * 3real) / 8388608real + 1real / 1152921504606846976real,
    ;
}

pub open spec fn lane(r: Row, l: int, n: nat, w: int) -> bool {
    tracks(w, r.stripe(l, n), n + 3, 2 * n)
}

pub proof fn square(r: Row, l: int, n: nat, w: int, v: int)
    requires
        r.valid(),
        0 <= l < 32,
        n < r.c.trips(),
        lane(r, l, n, w),
        rounded(v, r.input(l + 32 * n).x),
    ensures
        ({
            let x = value(v) * value(v) + value(w);
            &&& close(x, r.stripe(l, n + 1), n + 3, 2 * n + 1)
            &&& Storage::F32.castable(x)
        }),
{
    hide(value);
    let i = l + 32 * n;
    let u = r.input(i).x;
    stripe::lane(r, l, n + 1);
    row::range(r, i);
    squared(value(v), u);
    assert(u * u * 3real <= u * u * ((n + 3) as real)) by (nonlinear_arith)
        requires
            3real <= (n + 3) as real,
    ;
    assert(close(value(v) * value(v), u * u, n + 3, 1));
    combine(value(v) * value(v), value(w), u * u, r.stripe(l, n), n + 3, (1, 2 * n));
    assert(n < 128);
    range(value(v) * value(v) + value(w), r.stripe(l, n + 1), n + 3, 2 * n + 1);
}

pub proof fn accumulate(r: Row, l: int, n: nat, w: int, v: int, out: int)
    requires
        r.valid(),
        0 <= l < 32,
        n < r.c.trips(),
        lane(r, l, n, w),
        rounded(v, r.input(l + 32 * n).x),
        rounded(out, value(v) * value(v) + value(w)),
    ensures
        lane(r, l, n + 1, out),
{
    hide(value);
    square(r, l, n, w, v);
    stripe::lane(r, l, n + 1);
    next(out, value(v) * value(v) + value(w), r.stripe(l, n + 1), n + 3, 2 * n + 1);
}

} // verus!
