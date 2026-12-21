//! The two rounded products enter one FMA. In either orientation, the
//! coefficient of the sine product has magnitude at most one.
use super::super::rounding::*;
use super::*;

verus! {

pub proof fn unit(x: real, y: real)
    requires
        -1real <= x <= 1real,
        -1real <= y <= 1real,
    ensures
        -1real <= x * y <= 1real,
        Storage::F32.castable(x * y),
{
    assert(-1real <= x * y <= 1real) by (nonlinear_arith)
        requires
            -1real <= x <= 1real,
            -1real <= y <= 1real,
    ;
    budget::small(x * y);
}

pub proof fn fused(x: real, y: real, z: real, b: int, c: int)
    requires
        -1real <= x <= 1real,
        -1real <= y <= 1real,
        -1real <= z <= 1real,
        rounded(b, y),
        rounded(c, z),
    ensures
        -2real <= x * y + z <= 2real,
        -3real <= x * value(b) + value(c) <= 3real,
        Storage::F32.castable(x * value(b) + value(c)),
        abs((x * value(b) + value(c)) - (x * y + z)) <= 1real / 4194304real,
{
    hide(value);
    unit(x, y);
    let q = value(b);
    assert(-1real / 8388608real <= x * q - x * y <= 1real / 8388608real) by (nonlinear_arith)
        requires
            -1real <= x <= 1real,
            -1real / 8388608real <= q - y <= 1real / 8388608real,
    ;
    budget::small(x * q + value(c));
}

pub proof fn bound(x: real, y: real, z: real, b: int, c: int, w: int)
    requires
        -1real <= x <= 1real,
        -1real <= y <= 1real,
        -1real <= z <= 1real,
        rounded(b, y),
        rounded(c, z),
        rounded(w, x * value(b) + value(c)),
    ensures
        abs(value(w) - (x * y + z)) <= 1real / 1048576real,
{
    hide(value);
    fused(x, y, z, b, c);
}

} // verus!
