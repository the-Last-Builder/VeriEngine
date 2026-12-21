//! A nearby dyadic point supplies a nonempty hardware result set. The
//! actual step may choose any word in that set.
use super::root::*;
use super::*;
use verikernel_model::hardware::rsqrt;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::analysis::{cut::*, limits::*, ring::*};
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::limits::*;
use verimath_model::number::*;
use verimath_model::rounding::*;

verus! {

pub open spec fn safe(x: real) -> bool {
    1real / 131072real <= x <= 6real
}

pub proof fn profile(arch: TargetArch)
    ensures
        ({
            let p = spec_hw_profile(arch);
            &&& real_dy(p.rsqrt_approx_rel) == 1real / 4194304real
            &&& 0real <= real_dy(p.rsqrt_approx_abs) <= tiny()
            &&& rat_wf(rat_zero()) && rat_real(rat_zero()) == 0real
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let p = spec_hw_profile(TargetArch::Sm90a);
        &&& real_dy(p.rsqrt_approx_rel) == 1real / 4194304real
        &&& 0real <= real_dy(p.rsqrt_approx_abs) <= tiny()
        &&& rat_wf(rat_zero()) && rat_real(rat_zero()) == 0real
    }) by (compute);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
}

pub proof fn scale(z: Cut, k: real, y: real)
    requires
        z.wf(),
        k > 0real,
    ensures
        z.mul(Cut::point(k)).le(Cut::point(y)) == z.le(Cut::point(y / k)),
        Cut::point(y).le(z.mul(Cut::point(k))) == Cut::point(y / k).le(z),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_point(k);
    lemma_point(y / k);
    lemma_point_order(0real, k);
    lemma_mul_order(z, Cut::point(y / k), Cut::point(k));
    lemma_mul_order(Cut::point(y / k), z, Cut::point(k));
    lemma_mul_points(y / k, k);
    assert((y / k) * k == y) by (nonlinear_arith)
        requires
            k > 0real,
    ;
}

proof fn approximate(x: real) -> (w: int)
    requires
        safe(x),
    ensures
        ({
            let z = inverse(x);
            let y = value(w);
            &&& Storage::F32.finite(w) && ftz_outputs().contains(w)
            &&& 1real / 8real <= y <= 513real
            &&& z.le(Cut::point(y / (1real - 1real / 4194304real)))
            &&& Cut::point(y / (1real + 1real / 4194304real)).le(z)
        }),
{
    hide(inverse);
    hide(Storage::decode);
    let z = inverse(x);
    root::identity(x);
    root::compare(x, 1real / 4real);
    root::compare(x, 512real);
    assert(Cut::point(1real / 4real).le(z));
    assert(z.le(Cut::point(512real)));
    lemma_approximation(z, 32);
    let a = approximation(z, 32);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-32) == 1real / 4294967296real) by (compute);
    assert(!z.above(a + 1real / 4294967296real));
    assert(1real / 4real <= a + 1real / 4294967296real && a <= 512real);
    let u = SpecRat { num: verimath_model::analysis::limits::grid_index(z, 32), den: 4294967296 };
    assert(rat_real(u) == a) by (nonlinear_arith)
        requires
            a == u.num as real * (1real / 4294967296real),
            u.den == 4294967296,
    ;
    let w = lemma_rn_cell_exists(u, false);
    budget::small(a);
    lemma_cell_error(w, u, false);
    assert(two(-149) < tiny()) by (compute);
    normal(w);
    let y = value(w);
    lemma_endpoints(z, a);
    lemma_endpoints(z, a + 1real / 4294967296real);
    lemma_point_order(a + 1real / 4294967296real, y / (1real - 1real / 4194304real));
    lemma_point_order(y / (1real + 1real / 4194304real), a);
    assert(1real / 8real <= y <= 513real);
    let lo = y / (1real + 1real / 4194304real);
    let hi = y / (1real - 1real / 4194304real);
    assert(lo <= a && a + 1real / 4294967296real <= hi) by (nonlinear_arith)
        requires
            1real / 4real <= a + 1real / 4294967296real,
            a <= 512real,
            a - a / 16777216real - tiny() <= y <= a + a / 16777216real + tiny(),
            tiny() == 1real / 1208925819614629174706176real,
            lo == y / (1real + 1real / 4194304real),
            hi == y / (1real - 1real / 4194304real),
    ;
    assert(Cut::point(a).le(z));
    assert(z.le(Cut::point(a + 1real / 4294967296real)));
    assert(Cut::point(lo).le(z));
    assert(z.le(Cut::point(hi)));
    w
}

pub proof fn witness(arch: TargetArch, x: real) -> (w: int)
    requires
        safe(x),
    ensures
        ftz_outputs().contains(w),
        rsqrt::enclosure(spec_hw_profile(arch), inverse(x), binary_value(Storage::F32, w)),
{
    hide(inverse);
    hide(Storage::decode);
    profile(arch);
    root::identity(x);
    let w = approximate(x);
    let y = value(w);
    let a = real_dy(spec_hw_profile(arch).rsqrt_approx_abs);
    let r = 1real / 4194304real;
    scale(inverse(x), 1real - r, y);
    scale(inverse(x), 1real + r, y);
    lemma_point_order(y, y + a);
    lemma_point_order(y - a, y);
    lemma_binary_value(Storage::F32, w);
    lemma_rat_compare(rat_zero(), binary_value(Storage::F32, w));
    w
}

} // verus!
