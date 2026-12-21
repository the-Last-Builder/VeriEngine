//! Common bounded output policy and finite reference checks.
use super::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::numerics::exact::cmp;
use verimath_check::verigraph::rounding_err::*;

verus! {

pub const ZERO: CoreDy = CoreDy { m: 0, e: 0 };

pub open spec fn sufficient(p: TolerancePolicy, a: CoreDy, r: CoreDy) -> bool {
    match p {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact } => real_dy(a)
            <= real_dy(abs_tol) && real_dy(r) <= real_dy(rel_tol),
        _ => false,
    }
}

pub open spec fn policy(s: &OpSpec, b: u32, a: CoreDy, r: CoreDy) -> bool {
    let p = resolved_policy(s, b as int);
    p is Some && sufficient(p->Some_0, a, r)
}

pub fn check(s: &OpSpec, b: u32, a: CoreDy, r: CoreDy) -> (ok: bool)
    ensures
        ok ==> policy(s, b, a, r),
{
    if b as usize >= s.numerics.output_tolerance.len() {
        return false;
    }
    let Some(p) = s.numerics.output_tolerance[b as usize] else {
        let Some(p) = s.numerics.default_tolerance else {
            return false;
        };
        return enough(p, a, r);
    };
    enough(p, a, r)
}

fn enough(p: TolerancePolicy, a: CoreDy, r: CoreDy) -> (ok: bool)
    ensures
        ok ==> sufficient(p, a, r),
{
    let TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact } = p else {
        return false;
    };
    cmp(a, abs_tol) <= 0 && cmp(r, rel_tol) <= 0
}

pub proof fn finite(d: Storage, w: int)
    requires
        element::supported(d),
        d.finite(w),
    ensures
        d.castable(d.decode(w)),
{
    hide(Storage::decode);
    lemma_float_finite_bounded(d, w);
    lemma_dy_scale(acc_float_max_finite_dy(d));
    reveal(vstd::arithmetic::power::pow);
    if d is Bf16 {
        assert(255real * two(120) < two(128) - two(119)) by (compute);
    } else {
        assert(16777215real * two(104) < two(128) - two(103)) by (compute);
    }
}

pub proof fn small(x: real)
    requires
        -1048576real <= x <= 1048576real,
    ensures
        Storage::F32.castable(x),
        Storage::Bf16.castable(x),
{
    reveal(vstd::arithmetic::power::pow);
    assert(1048576real < two(128) - two(119) && 1048576real < two(128) - two(103)) by (compute);
}

pub proof fn zero()
    ensures
        real_dy(ZERO) == 0real,
{
    domain::integer_range(CoreValueRange { lo: ZERO, hi: ZERO });
}

pub proof fn product(x: real, y: real)
    ensures
        exact(x).times(exact(y)) == exact(x * y),
{
    if x >= 0real {
        if y >= 0real {
            assert(x * y >= 0real) by (nonlinear_arith)
                requires
                    x >= 0real,
                    y >= 0real,
            ;
        } else {
            assert(x * y <= 0real && x * (-y) == -(x * y)) by (nonlinear_arith)
                requires
                    x >= 0real,
                    y < 0real,
            ;
        }
    } else if y >= 0real {
        assert(x * y <= 0real && (-x) * y == -(x * y)) by (nonlinear_arith)
            requires
                x < 0real,
                y >= 0real,
        ;
    } else {
        assert(x * y >= 0real && (-x) * (-y) == x * y) by (nonlinear_arith)
            requires
                x < 0real,
                y < 0real,
        ;
    }
}

pub proof fn point(h: Grid, p: Shape, w: int, z: Option<Cut>, n: Number)
    requires
        h.bound(),
        n.valid,
        abs(n.x) <= n.mag,
        h.dtype().castable(n.x),
        eval_expr(&h.s, &h.inp, p, Seq::empty(), &h.s.math.outputs@[0].body) == Value::Real(n),
        h.dtype().finite(w),
        ideal_scalar(h.dtype(), w, z) == Some(Cut::point(n.x)),
        match resolved_policy(&h.s, h.out() as int) {
            Some(
                TolerancePolicy::Bounded { abs_tol, rel_tol, scale: ToleranceScale::Exact },
            ) => abs(h.dtype().decode(w) - n.x) <= real_dy(abs_tol) && real_dy(rel_tol) >= 0real,
            _ => false,
        },
    ensures
        correct(&h.s, &h.inp, p, w, z),
{
    hide(eval_expr);
    if let Some(TolerancePolicy::Bounded { rel_tol, .. }) = resolved_policy(&h.s, h.out() as int) {
        assert(real_dy(rel_tol) * abs(n.x) >= 0real) by (nonlinear_arith)
            requires
                real_dy(rel_tol) >= 0real,
                abs(n.x) >= 0real,
        ;
    }
}

} // verus!
