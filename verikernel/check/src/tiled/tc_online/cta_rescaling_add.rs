//! Forward error of a nonnegative local sum and two butterfly additions.
use super::error_p_hw::*;
use super::shfl_aux::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Depth bounds the relative error. Count bounds the total subnormal error.
pub open spec fn mass_rounding(w: int, exact: real, depth: nat, count: nat) -> bool {
    let f = Storage::F32;
    &&& f.finite(w) && 0real <= f.decode(w) && 0real <= exact
    &&& abs(f.decode(w) - exact) <= (2real * depth as real / 16777216real) * exact + (3real
        * count as real / 2real) * two(-149)
}

proof fn lemma_error_margin(x: real, d: real, k: real, eps: real)
    requires
        0real <= x,
        0real <= d <= 32real,
        0real <= k <= 67real,
        0real < eps < 1real,
    ensures
        x + (2real * d / 16777216real) * x + (3real * k / 2real) * eps <= 2real * x + 101real * eps,
{
    assert((2real * d / 16777216real) * x <= x) by (nonlinear_arith)
        requires
            0real <= d <= 32real,
            0real <= x,
    ;
    assert((3real * k / 2real) * eps <= 101real * eps) by (nonlinear_arith)
        requires
            0real <= k <= 67real,
            0real < eps,
    ;
}

proof fn lemma_combine_error(x: real, approx: real, out: real, d: real, k: real, eps: real)
    requires
        0real <= d <= 32real,
        0real <= k <= 67real,
        0real <= x,
        0real <= approx,
        0real < eps < 1real,
        abs(approx - x) <= (2real * d / 16777216real) * x + (3real * k / 2real) * eps,
        abs(out - approx) <= approx / 16777216real + eps,
    ensures
        abs(out - x) <= (2real * (d + 1real) / 16777216real) * x + (3real * (k + 1real) / 2real)
            * eps,
{
    lemma_error_margin(x, d, k, eps);
    assert(approx / 16777216real <= 2real * x / 16777216real + eps / 2real);
    assert((2real * (d + 1real) / 16777216real) * x == (2real * d / 16777216real) * x + 2real * x
        / 16777216real) by (nonlinear_arith);
    assert((3real * (k + 1real) / 2real) * eps == (3real * k / 2real) * eps + 3real * eps / 2real)
        by (nonlinear_arith);
}

proof fn lemma_add_errors(u: real, v: real, d: real, m: real, n: real, eps: real)
    ensures
        (2real * d / 16777216real) * u + (3real * m / 2real) * eps + (2real * d / 16777216real) * v
            + (3real * n / 2real) * eps == (2real * d / 16777216real) * (u + v) + (3real * (m + n)
            / 2real) * eps,
{
    assert((2real * d / 16777216real) * (u + v) == (2real * d / 16777216real) * u + (2real * d
        / 16777216real) * v) by (nonlinear_arith);
    assert((3real * (m + n) / 2real) * eps == (3real * m / 2real) * eps + (3real * n / 2real) * eps)
        by (nonlinear_arith);
}

/// The same lemma covers adding a leaf (count zero), a peer, or the previous mass.
pub proof fn lemma_mass_add(
    arch: TargetArch,
    a: (int, real, nat),
    b: (int, real, nat),
    depth: nat,
) -> (w: int)
    requires
        depth <= 32,
        a.2 + b.2 <= 67,
        mass_rounding(a.0, a.1, depth, a.2),
        mass_rounding(b.0, b.1, depth, b.2),
        a.1 + b.1 <= 20000real,
    ensures
        add_rn_f32(arch, a.0, b.0) == ScalarResult::Finite(set![w]),
        Storage::F32.decode(w) >= Storage::F32.decode(a.0),
        Storage::F32.decode(w) >= Storage::F32.decode(b.0),
        mass_rounding(w, a.1 + b.1, depth + 1, a.2 + b.2 + 1),
{
    let f = Storage::F32;
    let x = f.decode(a.0);
    let y = f.decode(b.0);
    let u = a.1;
    let v = b.1;
    let d = depth as real;
    let m = a.2 as real;
    let n = b.2 as real;
    let eps = two(-149);
    lemma_tc_hw_bounds(arch);
    lemma_add_errors(u, v, d, m, n, eps);
    assert(abs(x + y - (u + v)) <= (2real * d / 16777216real) * (u + v) + 3real * (m + n) / 2real
        * eps);
    lemma_error_margin(u + v, d, m + n, eps);
    assert(x + y <= 10000000real);
    let w = lemma_add_rn_f32_comm_err(arch, a.0, b.0);
    lemma_combine_error(u + v, x + y, f.decode(w), d, m + n, eps);
    w
}

pub proof fn lemma_mass_leaf(w: int, d: nat)
    requires
        Storage::F32.finite(w),
        0real <= Storage::F32.decode(w),
    ensures
        mass_rounding(w, Storage::F32.decode(w), d, 0),
{
    let z = 0nat;
    assert((3real * z as real / 2real) * two(-149) == 0real) by (nonlinear_arith)
        requires
            z == 0nat,
    ;
    assert(0real <= (2real * d as real / 16777216real) * Storage::F32.decode(w))
        by (nonlinear_arith)
        requires
            0real <= d as real,
            0real <= Storage::F32.decode(w),
    ;
}

pub proof fn lemma_mass_bound(x: real, w: int, bc: int)
    requires
        bc == 32 || bc == 64,
        0real < two(-149),
        mass_rounding(w, x, (bc / 4 + 3) as nat, (bc + 4) as nat),
    ensures
        abs(Storage::F32.decode(w) - x) <= (bc as real / 8388608real) * x + (2 * bc) as real * two(
            -149,
        ),
{
    let e = two(-149);
    let k = (bc + 4) as real;
    let d = (bc / 4 + 3) as real;
    let b = bc as real;
    assert(d <= b && 3real * k <= 4real * b) by {
        if bc == 32 {
        } else {
        }
    }
    assert((2real * d / 16777216real) * x <= (b / 8388608real) * x) by (nonlinear_arith)
        requires
            d <= b,
            0real <= x,
    ;
    assert((3real * k / 2real) * e <= (2real * b) * e) by (nonlinear_arith)
        requires
            3real * k <= 4real * b,
            0real < e,
    ;
}

} // verus!
