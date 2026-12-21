//! Final two F32 products and the BF16 narrowing. A small additive
//! term also covers subnormal inputs and cancellation in the residual.
use super::*;

verus! {

pub proof fn scale(x: real, v: int, z: real)
    requires
        -2real <= x <= 2real,
        rounded(v, x),
        1real / 16real <= z <= 514real,
    ensures
        Storage::F32.castable(value(v) * z),
        -1028real <= x * z <= 1028real,
        abs(value(v) * z - x * z) <= abs(x * z) / 16777216real + 514real * tiny(),
{
    hide(value);
    let y = value(v);
    budget::product(x, z);
    assert(-1028real <= x * z <= 1028real) by (nonlinear_arith)
        requires
            -2real <= x <= 2real,
            0real <= z <= 514real,
    ;
    let e = abs(x * z) / 16777216real + 514real * tiny();
    assert(-e <= y * z - x * z <= e) by (nonlinear_arith)
        requires
            -(abs(x) / 16777216real + tiny()) <= y - x <= abs(x) / 16777216real + tiny(),
            e == abs(x * z) / 16777216real + 514real * tiny(),
            0real <= z <= 514real,
            abs(x * z) == abs(x) * z,
            tiny() > 0real,
    ;
    budget::small(y * z);
}

pub proof fn multiply(x: real, v: int, z: real, g: real, y: int)
    requires
        -2real <= x <= 2real,
        rounded(v, x),
        1real / 16real <= z <= 514real,
        -1real <= g <= 1real,
        rounded(y, value(v) * z),
    ensures
        Storage::F32.castable(value(y) * g),
        -1028real <= z * (x * g) <= 1028real,
        abs(value(y) * g - z * (x * g)) <= abs(z * (x * g)) / 4194304real + 1024real * tiny(),
{
    hide(value);
    scale(x, v, z);
    let s = x * z;
    let t = value(y);
    assert(abs(t - s) <= abs(s) / 4194304real + 1024real * tiny());
    budget::product(s, g);
    assert(z * (x * g) == s * g) by (nonlinear_arith)
        requires
            s == x * z,
    ;
    let e = abs(s * g) / 4194304real + 1024real * tiny();
    assert(-e <= t * g - s * g <= e) by (nonlinear_arith)
        requires
            -(abs(s) / 4194304real + 1024real * tiny()) <= t - s <= abs(s) / 4194304real + 1024real
                * tiny(),
            e == abs(s * g) / 4194304real + 1024real * tiny(),
            -1real <= g <= 1real,
            abs(s * g) == abs(s) * abs(g),
            abs(g) == g || abs(g) == -g,
            abs(s) >= 0real,
            tiny() > 0real,
    ;
    assert(-1028real <= s * g <= 1028real) by (nonlinear_arith)
        requires
            -1028real <= s <= 1028real,
            -1real <= g <= 1real,
    ;
    budget::small(t * g);
}

pub proof fn cast(x: real, v: int, z: real, g: real, y: int, w: int)
    requires
        -2real <= x <= 2real,
        rounded(v, x),
        1real / 16real <= z <= 514real,
        -1real <= g <= 1real,
        rounded(y, value(v) * z),
        rounded(w, value(y) * g),
    ensures
        verikernel_model::hardware::scalar::packed::castable(w),
        abs(value(w) - z * (x * g)) <= abs(z * (x * g)) / 1048576real + 1real / 1073741824real,
{
    hide(Storage::decode);
    multiply(x, v, z, g, y);
    budget::small(value(w));
}

pub proof fn narrow(r: Row, j: int, z: real, arch: TargetArch, w: int, y: int)
    requires
        r.described(),
        0 <= j < r.width(),
        mean::accurate(r, z),
        abs(value(w) - z * r.factor(j).x) <= abs(z * r.factor(j).x) / 1048576real + 1real
            / 1073741824real,
        verikernel_model::hardware::scalar::packed::rounded(arch, w, y),
    ensures
        correct(&r.h.s, &r.h.inp, r.coords(j), y, Some(r.ideal(j))),
{
    hide(value);
    hide(Storage::decode);
    hide(correct);
    bf16(arch, w, y);
    let c = z * r.factor(j).x;
    assert(tolerance::close(Storage::Bf16.decode(y), c));
    tolerance::result(r, j, z, y);
}

} // verus!
