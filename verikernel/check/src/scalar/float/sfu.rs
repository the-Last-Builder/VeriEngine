//! Constant affine results for integral ex2 and reciprocals of normal powers of two.
use super::*;
use crate::profile::hw_profile;
use verikernel_model::hardware;

verus! {

pub(in crate::scalar) open spec fn at_exponent(
    a: Float,
    r: Float,
    reciprocal: bool,
    at: spec_fn(Cell) -> real,
    e: int,
) -> bool {
    let x = affine::eval(a.ideal, at);
    let z = if reciprocal {
        two(-e)
    } else {
        two(e)
    };
    &&& real_dy(a.error) == 0real
    &&& if reciprocal {
        -126 <= e <= 127 && x == two(e)
    } else {
        e <= 0 && x == e as real
    }
    &&& affine::eval(r.ideal, at) == z
    &&& 0real <= real_dy(r.error)
    &&& z + real_dy(r.error) <= real_dy(r.bound)
    &&& if !reciprocal && e == 0 {
        real_dy(r.error) == 0real
    } else {
        forall|arch: TargetArch|
            #![trigger hardware::spec_hw_profile(arch)]
            {
                let p = hardware::spec_hw_profile(arch);
                real_dy(r.error) >= if reciprocal {
                    real_dy(p.rcp_approx_rel) * z + real_dy(p.rcp_approx_abs)
                } else {
                    real_dy(p.ex2_approx_rel) * z + real_dy(p.ex2_approx_abs)
                }
            }
    }
}

pub(in crate::scalar) open spec fn correct_at(
    a: Float,
    r: Float,
    reciprocal: bool,
    at: spec_fn(Cell) -> real,
) -> bool {
    exists|e: int| #[trigger] at_exponent(a, r, reciprocal, at, e)
}

pub(in crate::scalar) open spec fn correct(a: Float, r: Float, reciprocal: bool) -> bool {
    forall|at: spec_fn(Cell) -> real| #[trigger] correct_at(a, r, reciprocal, at)
}

// Decode a candidate from the significand and scale. Exact comparison is what
// rules out fractional exponents and significands with extra set bits.
fn exponent(d: CoreDy, reciprocal: bool) -> (out: Option<i64>)
    ensures
        out is Some ==> ({
            let e = out->Some_0 as int;
            if reciprocal {
                -126 <= e <= 127 && real_dy(d) == two(e)
            } else {
                e <= 0 && real_dy(d) == e as real
            }
        }),
{
    if reciprocal {
        if d.m <= 0 {
            return None;
        }
        let mut m = d.m;
        let mut e = d.e;
        while m > 1 && e < 127
            decreases m,
        {
            m /= 2;
            e += 1;
        }
        if !(-126..=127).contains(&e) || exact::cmp(d, power_of_two(e)) != 0 {
            return None;
        }
        Some(e)
    } else {
        let value = if d.m == 0 {
            0i128
        } else if d.m > 0 || d.e < -127 || d.e > 63 {
            return None;
        } else if d.e < 0 {
            d.m >> (-d.e as u32)
        } else {
            d.m.checked_mul(1i128 << (d.e as u32))?
        };
        if value < i64::MIN as i128 || value > 0 {
            return None;
        }
        let e = value as i64;
        let candidate = core_dy_from_int(e);
        if exact::cmp(d, candidate) != 0 {
            return None;
        }
        proof {
            lemma_dy_scale(candidate);
            reveal(vstd::arithmetic::power::pow);
            assert(two(0) == 1real) by (compute);
        }
        Some(e)
    }
}

fn larger(a: CoreDy, b: CoreDy) -> (r: CoreDy)
    ensures
        real_dy(r) >= real_dy(a),
        real_dy(r) >= real_dy(b),
        a.m >= 0 ==> real_dy(r) >= 0real,
{
    proof {
        lemma_dy_nonneg_iff(a);
        lemma_rat_compare(rat_zero(), dy_to_rat(a));
        assert(rat_real(rat_zero()) == 0real) by (compute);
    }
    if exact::cmp(a, b) >= 0 {
        a
    } else {
        b
    }
}

// The same Float can be consumed on either target family. Bound the two
// coefficients separately before performing the outward-rounded arithmetic.
fn radius(z: CoreDy, reciprocal: bool) -> (out: Option<CoreDy>)
    requires
        real_dy(z) >= 0real,
    ensures
        out is Some ==> real_dy(out->Some_0) >= 0real,
        out is Some ==> forall|arch: TargetArch|
            #![trigger hardware::spec_hw_profile(arch)]
            {
                let p = hardware::spec_hw_profile(arch);
                real_dy(out->Some_0) >= if reciprocal {
                    real_dy(p.rcp_approx_rel) * real_dy(z) + real_dy(p.rcp_approx_abs)
                } else {
                    real_dy(p.ex2_approx_rel) * real_dy(z) + real_dy(p.ex2_approx_abs)
                }
            },
{
    let h = hw_profile(TargetArch::Sm90);
    let b = hw_profile(TargetArch::Sm120);
    let (rel, floor) = if reciprocal {
        (larger(h.rcp_approx_rel, b.rcp_approx_rel), larger(h.rcp_approx_abs, b.rcp_approx_abs))
    } else {
        (larger(h.ex2_approx_rel, b.ex2_approx_rel), larger(h.ex2_approx_abs, b.ex2_approx_abs))
    };
    let error = add_up(mul_up(rel, z)?, floor)?;
    proof {
        assert(0real <= real_dy(rel) * real_dy(z)) by (nonlinear_arith)
            requires
                real_dy(rel) >= 0real,
                real_dy(z) >= 0real,
        ;
        assert forall|arch: TargetArch|
            #![trigger hardware::spec_hw_profile(arch)]
            {
                let p = hardware::spec_hw_profile(arch);
                real_dy(error) >= if reciprocal {
                    real_dy(p.rcp_approx_rel) * real_dy(z) + real_dy(p.rcp_approx_abs)
                } else {
                    real_dy(p.ex2_approx_rel) * real_dy(z) + real_dy(p.ex2_approx_abs)
                }
            } by {
            let p = hardware::spec_hw_profile(arch);
            let c = if reciprocal {
                p.rcp_approx_rel
            } else {
                p.ex2_approx_rel
            };
            match arch {
                TargetArch::Sm90 | TargetArch::Sm90a => {},
                TargetArch::Sm120 | TargetArch::Sm120a => {},
            }
            assert(real_dy(c) * real_dy(z) <= real_dy(rel) * real_dy(z)) by (nonlinear_arith)
                requires
                    real_dy(c) <= real_dy(rel),
                    real_dy(z) >= 0real,
            ;
        }
    }
    Some(error)
}

pub(in crate::scalar) fn evaluate(a: Float, reciprocal: bool) -> (out: Option<Float>)
    ensures
        out is Some ==> correct(a, out->Some_0, reciprocal),
{
    if a.error.m != 0 || (a.ideal.variable.is_some() && a.ideal.scale.m != 0) {
        return None;
    }
    let e = exponent(a.ideal.bias, reciprocal)?;
    let k = if reciprocal {
        -e
    } else {
        e
    };
    let z = power_of_two(k);
    proof {
        lemma_scale(k as int);
        lemma_zero(a.error);
        if a.ideal.variable.is_some() {
            lemma_zero(a.ideal.scale);
        }
    }
    let (error, bound) = if !reciprocal && e == 0 {
        (a.error, z)
    } else {
        let error = radius(z, reciprocal)?;
        (error, add_up(z, error)?)
    };
    let r = Float { ideal: affine::constant(z), error, bound };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger] correct_at(a, r, reciprocal, at) by {
            assert(affine::eval(a.ideal, at) == real_dy(a.ideal.bias));
            assert(at_exponent(a, r, reciprocal, at, e as int));
        }
    }
    Some(r)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn constant(m: i128, e: i64) -> Float {
        Float {
            ideal: affine::constant(CoreDy { m, e }),
            ..immediate(0).unwrap()
        }
    }

    #[test]
    fn integral_ex2_from_f32_including_both_zeros() {
        for (bits, e) in [
            (0, 0),
            (0x80000000, 0),
            (0xbf800000, -1),
            (0xc0000000, -2),
            (0xc2fc0000, -126),
            (0xc3150000, -149),
        ] {
            let r = evaluate(immediate(bits).unwrap(), false).unwrap();
            assert_eq!(r.ideal.bias, CoreDy { m: 1, e });
            assert_eq!(r.error.m == 0, e == 0);
            assert_eq!(
                exact::cmp(r.bound, r.ideal.bias),
                if e == 0 { 0 } else { 1 }
            );
        }
        for bits in [1, 0x80000001, 0xbf000000, 0xbfc00000, 0x3f800000] {
            assert!(evaluate(immediate(bits).unwrap(), false).is_none());
        }
    }

    #[test]
    fn reciprocal_normal_powers_and_neighbors() {
        for (bits, e) in [
            (0x00800000, 126),
            (0x3f000000, 1),
            (0x3f800000, 0),
            (0x40000000, -1),
            (0x7f000000, -127),
        ] {
            let r = evaluate(immediate(bits).unwrap(), true).unwrap();
            assert_eq!(r.ideal.bias, CoreDy { m: 1, e });
            assert!(r.error.m > 0);
            assert_eq!(exact::cmp(r.bound, r.ideal.bias), 1);
        }
        for bits in [
            0, 0x80000000, 1, 0x00400000, 0xbf800000, 0x3f800001, 0x40400000, 0x7f7fffff,
        ] {
            assert!(evaluate(immediate(bits).unwrap(), true).is_none());
        }
    }

    #[test]
    fn significand_and_scale_edges_do_not_wrap() {
        assert_eq!(
            evaluate(constant(-1, 63), false).unwrap().ideal.bias.e,
            i64::MIN
        );
        assert_eq!(
            evaluate(constant(i128::MIN, -127), false)
                .unwrap()
                .ideal
                .bias
                .e,
            -1
        );
        assert_eq!(evaluate(constant(-3, 2), false).unwrap().ideal.bias.e, -12);
        assert_eq!(
            evaluate(constant(1 << 126, -252), true)
                .unwrap()
                .ideal
                .bias
                .e,
            126
        );
        for e in [i64::MIN, i64::MAX] {
            assert!(evaluate(constant(-1, e), false).is_none());
            assert!(evaluate(constant(2, e), true).is_none());
            assert_eq!(evaluate(constant(0, e), false).unwrap().error.m, 0);
        }
        assert!(evaluate(constant(i128::MIN, 1), false).is_none());
        assert!(evaluate(constant(-2, 63), false).is_none());
        assert!(evaluate(constant(i128::MAX, -126), true).is_none());
    }

    #[test]
    fn nonconstant_or_inexact_operands_are_inconclusive() {
        let x = input(
            Cell {
                buffer: 0,
                index: 0,
            },
            None,
        );
        for reciprocal in [false, true] {
            let mut a = constant(if reciprocal { 1 } else { -1 }, 0);
            a.error = CoreDy { m: 1, e: -149 };
            assert!(evaluate(a, reciprocal).is_none());
            assert!(evaluate(x, reciprocal).is_none());
        }
    }
}
