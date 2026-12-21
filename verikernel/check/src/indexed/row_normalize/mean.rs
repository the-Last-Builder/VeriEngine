//! Propagate the reduction error through scaling, the positive epsilon
//! and the refined reciprocal. The root interval compares the computed
//! scale with the mathematical mean, including a completely zero row.
use super::accumulation::*;
use super::newton::*;
use super::root::*;
use super::witness::*;
use super::*;

verus! {

pub open spec fn reduced(r: Row, w: int) -> bool {
    tracks(w, r.total().x, r.c.trips() + 8, 8223)
}

pub open spec fn stable(r: Row, x: real) -> bool {
    safe(x) && abs(x - r.mean()) <= r.mean() / 50000real
}

pub open spec fn accurate(r: Row, z: real) -> bool {
    &&& 1real / 16real <= z <= 514real
    &&& Cut::point(z - z / 65536real).le(inverse(r.mean()))
    &&& inverse(r.mean()).le(Cut::point(z + z / 65536real))
}

pub proof fn scaled(r: Row, w: int)
    requires
        r.valid(),
        reduced(r, w),
    ensures
        ({
            let x = value(w) * r.c.scale();
            &&& close(x, r.total().x * r.c.scale(), r.c.trips() + 8, 8223)
            &&& Storage::F32.castable(x)
        }),
{
    hide(value);
    row::total(r);
    let s = r.total().x;
    let y = value(w);
    let d = (r.c.trips() + 8) as real;
    let a = r.c.scale();
    let b = s * a;
    assert(0real < a <= 1real);
    assert(b * d == s * d * a) by (nonlinear_arith)
        requires
            b == s * a,
    ;
    assert(-error(b, r.c.trips() + 8, 8223) <= y * a - b <= error(b, r.c.trips() + 8, 8223))
        by (nonlinear_arith)
        requires
            0real < a <= 1real,
            b == s * a,
            b * d == s * d * a,
            -(s * d / 8388608real + 8223real / 1152921504606846976real) <= y - s <= s * d
                / 8388608real + 8223real / 1152921504606846976real,
            error(b, r.c.trips() + 8, 8223) == b * d / 8388608real + 8223real
                / 1152921504606846976real,
    ;
    assert(0real <= b <= 5real);
    range(y * a, b, r.c.trips() + 8, 8223);
}

pub proof fn add_epsilon(r: Row, w: int, p: int)
    requires
        r.valid(),
        reduced(r, w),
        rounded(p, value(w) * r.c.scale()),
    ensures
        close(value(p) + 1real / 65536real, r.mean(), r.c.trips() + 9, 8224),
        Storage::F32.castable(value(p) + 1real / 65536real),
{
    hide(value);
    row::total(r);
    scaled(r, w);
    let s = r.total().x * r.c.scale();
    next(p, value(w) * r.c.scale(), s, r.c.trips() + 8, 8223);
    assert(r.mean() * ((r.c.trips() + 9) as real) >= s * ((r.c.trips() + 9) as real))
        by (nonlinear_arith)
        requires
            r.mean() >= s,
            (r.c.trips() + 9) as real >= 0real,
    ;
    range(value(p) + 1real / 65536real, r.mean(), r.c.trips() + 9, 8224);
}

pub proof fn shifted(r: Row, w: int, p: int, q: int)
    requires
        r.valid(),
        reduced(r, w),
        rounded(p, value(w) * r.c.scale()),
        rounded(q, value(p) + 1real / 65536real),
    ensures
        stable(r, value(q)),
{
    hide(value);
    row::total(r);
    add_epsilon(r, w, p);
    next(q, value(p) + 1real / 65536real, r.mean(), r.c.trips() + 9, 8224);
    assert(r.mean() * ((r.c.trips() + 10) as real) <= r.mean() * 138real) by (nonlinear_arith)
        requires
            r.mean() >= 0real,
            ((r.c.trips() + 10) as real) <= 138real,
    ;
}

proof fn perturb(m: real, x: real, z: real)
    requires
        1real / 65536real <= m <= 5real,
        abs(x - m) <= m / 50000real,
        refined(x, z),
    ensures
        m * ((z - z / 65536real) * (z - z / 65536real)) <= 1real,
        1real <= m * ((z + z / 65536real) * (z + z / 65536real)),
{
    assert(1real - 1real / 40000real <= m * (z * z) <= 1real + 1real / 40000real)
        by (nonlinear_arith)
        requires
            1real - 1real / 3145728real <= x * (z * z) <= 1real + 1real / 3145728real,
            m - m / 50000real <= x <= m + m / 50000real,
    ;
    assert(m * ((z - z / 65536real) * (z - z / 65536real)) <= 1real && 1real <= m * ((z + z
        / 65536real) * (z + z / 65536real))) by (nonlinear_arith)
        requires
            1real - 1real / 40000real <= m * (z * z) <= 1real + 1real / 40000real,
    ;
}

pub proof fn refined_root(r: Row, x: real, z: real)
    requires
        r.valid(),
        stable(r, x),
        refined(x, z),
    ensures
        accurate(r, z),
{
    row::total(r);
    perturb(r.mean(), x, z);
    root::compare(r.mean(), z - z / 65536real);
    root::compare(r.mean(), z + z / 65536real);
}

} // verus!
