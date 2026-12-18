//! Exact single-cell projection of ideal real values. This does not establish
//! formula definedness or preserve bit-level distinctions such as signed zero.
use super::dyadic::*;
use super::exact;
use super::rat::*;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Cell {
    pub buffer: u32,
    pub index: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct Affine {
    pub variable: Option<Cell>,
    pub scale: CoreDy,
    pub bias: CoreDy,
}

pub open spec fn eval(v: Affine, at: spec_fn(Cell) -> real) -> real {
    match v.variable {
        Some(c) => real_dy(v.scale) * at(c) + real_dy(v.bias),
        None => real_dy(v.bias),
    }
}

pub fn constant(bias: CoreDy) -> (v: Affine)
    ensures
        v.variable == None,
        v.bias == bias,
        forall|at: spec_fn(Cell) -> real| #[trigger] eval(v, at) == real_dy(bias),
{
    Affine { variable: None, scale: core_dy_zero(), bias }
}

pub fn variable(cell: Cell) -> (v: Affine)
    ensures
        v.variable == Some(cell),
        forall|at: spec_fn(Cell) -> real| #[trigger] eval(v, at) == at(cell),
{
    proof {
        assert(0real / 1real == 0real && 1real / 1real == 1real) by (nonlinear_arith);
    }
    Affine { variable: Some(cell), scale: core_dy_one(), bias: core_dy_zero() }
}

// Public fields allow noncanonical inputs, including unused nonzero scales.
fn normalized(v: Affine) -> (r: Affine)
    ensures
        forall|at: spec_fn(Cell) -> real|
            #![trigger eval(v, at)]
            #![trigger eval(r, at)]
            eval(r, at) == eval(v, at),
{
    if v.variable.is_none() || v.scale.m == 0 {
        proof {
            if v.scale.m == 0 {
                lemma_dy_to_rat_wf(v.scale);
                reveal(dy_to_rat);
                reveal(dy_int_to_rat);
                assert(dy_to_rat(v.scale).num == 0);
                let d = dy_to_rat(v.scale).den;
                assert(0real / d as real == 0real) by (nonlinear_arith)
                    requires
                        d > 0,
                ;
                assert(real_dy(v.scale) == 0real);
            }
        }
        constant(v.bias)
    } else {
        v
    }
}

fn same_cell(a: Cell, b: Cell) -> (same: bool)
    ensures
        same == (a == b),
{
    a.buffer == b.buffer && a.index == b.index
}

pub fn add(a: Affine, b: Affine) -> (out: Option<Affine>)
    ensures
        match out {
            Some(r) => forall|at: spec_fn(Cell) -> real| #[trigger]
                eval(r, at) == eval(a, at) + eval(b, at),
            None => true,
        },
{
    let x = normalized(a);
    let y = normalized(b);
    let (variable, scale) = match (x.variable, y.variable) {
        (Some(c), Some(d)) => {
            if !same_cell(c, d) {
                return None;
            }
            match exact::add(x.scale, y.scale) {
                Some(s) => (Some(c), s),
                None => return None,
            }
        },
        (Some(_), None) => (x.variable, x.scale),
        (None, _) => (y.variable, y.scale),
    };
    let bias = match exact::add(x.bias, y.bias) {
        Some(z) => z,
        None => return None,
    };
    let sum = Affine { variable, scale, bias };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(sum, at) == eval(x, at) + eval(y, at) by {
            if let (Some(c), Some(_)) = (x.variable, y.variable) {
                let s = real_dy(x.scale);
                let t = real_dy(y.scale);
                assert((s + t) * at(c) == s * at(c) + t * at(c)) by (nonlinear_arith);
            }
        }
    }
    Some(normalized(sum))
}

fn neg(d: CoreDy) -> (out: Option<CoreDy>)
    ensures
        match out {
            Some(r) => real_dy(r) == -real_dy(d),
            None => true,
        },
{
    let r = match dy_neg(d) {
        Some(z) => z,
        None => return None,
    };
    proof {
        let x = dy_to_rat(d);
        lemma_dy_to_rat_wf(d);
        lemma_rat_wf_ops(x, x);
        lemma_rat_order_props(dy_to_rat(r), rat_neg(x));
        lemma_rat_compare(dy_to_rat(r), rat_neg(x));
        lemma_rat_compare(rat_neg(x), dy_to_rat(r));
        reveal(rat_neg);
        assert((-x.num) as real / x.den as real == -(x.num as real / x.den as real))
            by (nonlinear_arith)
            requires
                x.den > 0,
        ;
    }
    Some(r)
}

pub fn sub(a: Affine, b: Affine) -> (out: Option<Affine>)
    ensures
        match out {
            Some(r) => forall|at: spec_fn(Cell) -> real| #[trigger]
                eval(r, at) == eval(a, at) - eval(b, at),
            None => true,
        },
{
    let bias = match neg(b.bias) {
        Some(z) => z,
        None => return None,
    };
    let scale = match b.variable {
        Some(_) => match neg(b.scale) {
            Some(s) => s,
            None => return None,
        },
        None => b.scale,
    };
    let minus_b = Affine { variable: b.variable, scale, bias };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger] eval(minus_b, at) == -eval(b, at) by {
            if let Some(c) = b.variable {
                let s = real_dy(b.scale);
                assert((-s) * at(c) == -(s * at(c))) by (nonlinear_arith);
            }
        }
    }
    add(a, minus_b)
}

fn scaled(v: Affine, k: CoreDy) -> (out: Option<Affine>)
    ensures
        match out {
            Some(r) => forall|at: spec_fn(Cell) -> real| #[trigger]
                eval(r, at) == eval(v, at) * real_dy(k),
            None => true,
        },
{
    let bias = match exact::mul(v.bias, k) {
        Some(z) => z,
        None => return None,
    };
    if v.variable.is_none() {
        return Some(constant(bias));
    }
    let scale = match exact::mul(v.scale, k) {
        Some(s) => s,
        None => return None,
    };
    let product = Affine { variable: v.variable, scale, bias };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(product, at) == eval(v, at) * real_dy(k) by {
            if let Some(c) = v.variable {
                let s = real_dy(v.scale);
                let b = real_dy(v.bias);
                let t = real_dy(k);
                assert((s * t) * at(c) + b * t == (s * at(c) + b) * t) by (nonlinear_arith);
            }
        }
    }
    Some(normalized(product))
}

pub fn mul(a: Affine, b: Affine) -> (out: Option<Affine>)
    ensures
        match out {
            Some(r) => forall|at: spec_fn(Cell) -> real| #[trigger]
                eval(r, at) == eval(a, at) * eval(b, at),
            None => true,
        },
{
    let x = normalized(a);
    let y = normalized(b);
    if x.variable.is_none() {
        proof {
            assert forall|at: spec_fn(Cell) -> real| #[trigger]
                eval(y, at) * real_dy(x.bias) == real_dy(x.bias) * eval(y, at) by {
                assert(eval(y, at) * real_dy(x.bias) == real_dy(x.bias) * eval(y, at))
                    by (nonlinear_arith);
            }
        }
        scaled(y, x.bias)
    } else if y.variable.is_none() {
        scaled(x, y.bias)
    } else {
        None
    }
}

pub fn equivalent(a: Affine, b: Affine) -> (same: bool)
    ensures
        same ==> forall|at: spec_fn(Cell) -> real| #[trigger] eval(a, at) == eval(b, at),
{
    let x = normalized(a);
    let y = normalized(b);
    if exact::cmp(x.bias, y.bias) != 0 {
        return false;
    }
    match (x.variable, y.variable) {
        (None, None) => true,
        (Some(c), Some(d)) => same_cell(c, d) && exact::cmp(x.scale, y.scale) == 0,
        _ => false,
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    const X: Cell = Cell {
        buffer: 7,
        index: 13,
    };

    fn dy(m: i128, e: i64) -> CoreDy {
        CoreDy { m, e }
    }

    #[test]
    fn signed_coefficients_and_wrong_addend() {
        let x = variable(X);
        let product = mul(constant(dy(-7, -3)), x).unwrap();
        let sum = add(product, constant(dy(1, -24))).unwrap();
        let expected = Affine {
            variable: Some(X),
            scale: dy(-28, -5),
            bias: dy(8, -27),
        };
        assert!(equivalent(sum, expected));
        assert!(!equivalent(sum, product));
        assert!(equivalent(sub(sum, product).unwrap(), constant(dy(1, -24))));
        let shifted = sub(x, constant(dy(5, 2))).unwrap();
        let scaled = mul(shifted, constant(dy(-3, -1))).unwrap();
        assert!(equivalent(
            scaled,
            Affine {
                variable: Some(X),
                scale: dy(-3, -1),
                bias: dy(30, 0)
            }
        ));
    }

    #[test]
    fn independent_cells_and_nonlinear_products() {
        let x = variable(X);
        assert!(mul(x, x).is_none());
        for cell in [Cell { index: 14, ..X }, Cell { buffer: 8, ..X }] {
            let y = variable(cell);
            assert!(!equivalent(x, y));
            assert!(add(x, y).is_none());
            assert!(sub(x, y).is_none());
            assert!(mul(x, y).is_none());
            let canceled = sub(x, x).unwrap();
            assert!(equivalent(add(canceled, y).unwrap(), y));
            assert!(equivalent(mul(canceled, y).unwrap(), constant(dy(0, 0))));
        }
    }

    #[test]
    fn zero_and_unused_slopes_do_not_restrict_the_cell() {
        let y = variable(Cell { index: 0, ..X });
        let one = Affine {
            variable: Some(X),
            scale: dy(0, -149),
            bias: dy(4, -2),
        };
        let unused = Affine {
            variable: None,
            scale: dy(i128::MIN, i64::MAX),
            bias: dy(1, 0),
        };
        assert!(equivalent(one, unused));
        assert!(equivalent(mul(y, one).unwrap(), y));
        assert!(equivalent(sub(add(one, y).unwrap(), unused).unwrap(), y));
    }

    #[test]
    fn refuses_inexact_coefficients() {
        let tiny = mul(variable(X), constant(dy(1, -1000))).unwrap();
        assert!(add(variable(X), tiny).is_none());
        let wide = constant(dy((1 << 70) + 1, 0));
        assert!(mul(mul(variable(X), wide).unwrap(), wide).is_none());
        assert!(sub(variable(X), constant(dy(i128::MIN, i64::MAX))).is_none());
    }
}
