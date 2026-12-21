//! Bound one Newton correction without treating either product as exact.
//! The final residual is strictly smaller than the hardware seed bound.
use super::seed::*;
use super::*;

verus! {

pub open spec fn refined(x: real, z: real) -> bool {
    &&& 1real / 16real <= z <= 514real
    &&& abs(x * (z * z) - 1real) <= 1real / 3145728real
}

pub proof fn products(x: real, y: real)
    requires
        seed(x, y),
    ensures
        y * (-1real / 2real) == -(y / 2real),
        Storage::F32.castable(y * (-1real / 2real)),
        Storage::F32.castable(x * y),
        1real / 1048576real <= x * y <= 3078real,
{
    assert(1real / 1048576real <= x * y <= 3078real) by (nonlinear_arith)
        requires
            1real / 131072real <= x <= 6real,
            1real / 8real <= y <= 513real,
    ;
    assert(y * (-1real / 2real) == -(y / 2real)) by (nonlinear_arith);
    budget::small(y * (-1real / 2real));
    budget::small(x * y);
}

proof fn pair(u: real, v: real, a: real, b: real)
    requires
        u >= 1real / 16real,
        v >= 1real / 1048576real,
        0real <= u * v <= 501real / 1000real,
        abs(a + u) <= u / 16777216real + tiny(),
        abs(b - v) <= v / 16777216real + tiny(),
    ensures
        abs(a * b + u * v) <= 1real / 15000000real,
{
    let k = 1real - 1real / 16000000real;
    let m = 1real + 1real / 16000000real;
    assert(k * u == u - u / 16000000real && m * u == u + u / 16000000real && k * v == v - v
        / 16000000real && m * v == v + v / 16000000real) by (nonlinear_arith)
        requires
            k == 1real - 1real / 16000000real,
            m == 1real + 1real / 16000000real,
    ;
    assert(0real <= k * u <= -a <= m * u && 0real <= k * v <= b <= m * v);
    assert(k * k * (u * v) <= -(a * b) <= m * m * (u * v)) by (nonlinear_arith)
        requires
            0real <= k * u <= -a <= m * u,
            0real <= k * v <= b <= m * v,
    ;
    assert(-1real / 15000000real <= a * b + u * v <= 1real / 15000000real) by (nonlinear_arith)
        requires
            k == 1real - 1real / 16000000real,
            m == 1real + 1real / 16000000real,
            0real <= u * v <= 501real / 1000real,
            k * k * (u * v) <= -(a * b) <= m * m * (u * v),
    ;
}

pub proof fn correction(x: real, y: real, a: int, b: int)
    requires
        seed(x, y),
        rounded(a, y * (-1real / 2real)),
        rounded(b, x * y),
    ensures
        ({
            let d = value(a) * value(b) + 1real / 2real;
            &&& Storage::F32.castable(d)
            &&& abs(d) <= 1real / 1048576real
            &&& abs(d + (x * (y * y) - 1real) / 2real) <= 1real / 15000000real
        }),
{
    hide(value);
    products(x, y);
    assert((y / 2real) * (x * y) == x * (y * y) / 2real) by (nonlinear_arith);
    pair(y / 2real, x * y, value(a), value(b));
    budget::small(value(a) * value(b) + 1real / 2real);
}

pub proof fn delta(x: real, y: real, a: int, b: int, d: int)
    requires
        seed(x, y),
        rounded(a, y * (-1real / 2real)),
        rounded(b, x * y),
        rounded(d, value(a) * value(b) + 1real / 2real),
    ensures
        abs(value(d) + (x * (y * y) - 1real) / 2real) <= 1real / 14000000real,
        abs(value(d)) <= 1real / 1048576real,
        Storage::F32.castable(y * value(d) + y),
        0real <= y * value(d) + y <= y + y / 1048576real,
{
    hide(value);
    correction(x, y, a, b);
    let e = value(d);
    assert(0real <= y * e + y <= y + y / 1048576real) by (nonlinear_arith)
        requires
            0real <= y,
            -1real / 1048576real <= e <= 1real / 1048576real,
    ;
    budget::small(y * e + y);
}

proof fn cancel(u: real, q: real)
    requires
        abs(u) <= 1real / 1048576real,
        abs(u + 2real * q) <= 2real / 7000000real,
    ensures
        abs((1real + u) * (1real + q) * (1real + q) - 1real) <= 1real / 3145728real,
{
    let a = (1real + u) * (1real + q) * (1real + q) - 1real;
    assert(-1real / 3145728real <= a <= 1real / 3145728real) by (nonlinear_arith)
        requires
            a == (1real + u) * (1real + q) * (1real + q) - 1real,
            -1real / 1048576real <= u <= 1real / 1048576real,
            -1real / 1048576real <= q <= 1real / 1048576real,
            -2real / 7000000real <= u + 2real * q <= 2real / 7000000real,
    ;
}

pub proof fn step(x: real, y: real, d: real, w: int)
    requires
        seed(x, y),
        abs(d + (x * (y * y) - 1real) / 2real) <= 1real / 14000000real,
        0real <= y * d + y <= y + y / 1048576real,
        rounded(w, y * d + y),
    ensures
        refined(x, value(w)),
{
    hide(value);
    let z = value(w);
    let u = x * (y * y) - 1real;
    let q = z / y - 1real;
    assert(-y / 16000000real <= z - (y * d + y) <= y / 16000000real);
    assert(-1real / 16000000real <= q - d <= 1real / 16000000real) by (nonlinear_arith)
        requires
            y > 0real,
            q == z / y - 1real,
            -y / 16000000real <= z - (y * d + y) <= y / 16000000real,
    ;
    assert(1real / 16real <= z <= 514real && x * (z * z) == (1real + u) * (1real + q) * (1real + q))
        by (nonlinear_arith)
        requires
            u == x * (y * y) - 1real,
            1real / 8real <= y <= 513real,
            q == z / y - 1real,
            -1real / 1048576real <= q <= 1real / 1048576real,
    ;
    cancel(u, q);
}

} // verus!
