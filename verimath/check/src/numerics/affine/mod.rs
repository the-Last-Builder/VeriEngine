//! Exact strided sums and ordered pointwise products. This does not establish
//! formula definedness or preserve bit-level distinctions such as signed zero.
use super::dyadic::*;
use super::exact;
use super::rat::*;
use crate::model_proofs::rounding as rounding_proofs;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Cell {
    pub buffer: u32,
    pub index: u32,
}

/// The last ordinal is inclusive: a run always contains its first cell.
/// A paired run uses the same ordinal on both axes, not a Cartesian product.
#[derive(Copy, Clone, Debug)]
pub struct Run {
    pub last: u32,
    pub stride: u32,
    pub pair: Option<(Cell, u32)>,
}

#[derive(Copy, Clone, Debug)]
pub struct Affine {
    pub variable: Option<Cell>,
    pub run: Run,
    pub scale: CoreDy,
    pub bias: CoreDy,
}

pub open spec fn offset(c: Cell, stride: u32, i: nat) -> Cell {
    Cell { buffer: c.buffer, index: (c.index + i * stride) as u32 }
}

pub open spec fn term(c: Cell, r: Run, i: nat, at: spec_fn(Cell) -> real) -> real {
    let x = at(offset(c, r.stride, i));
    match r.pair {
        Some((d, step)) => x * at(offset(d, step, i)),
        None => x,
    }
}

#[verifier::opaque]
pub open spec fn series(c: Cell, r: Run, n: nat, at: spec_fn(Cell) -> real) -> real
    decreases n,
{
    if n == 0 {
        term(c, r, 0, at)
    } else {
        series(c, r, (n - 1) as nat, at) + term(c, r, n, at)
    }
}

pub open spec fn eval(v: Affine, at: spec_fn(Cell) -> real) -> real {
    match v.variable {
        Some(c) => real_dy(v.scale) * series(c, v.run, v.run.last as nat, at) + real_dy(v.bias),
        None => real_dy(v.bias),
    }
}

pub fn singleton(v: Affine) -> (ok: bool)
    ensures
        ok && v.variable.is_some() ==> forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(v, at) == real_dy(v.scale) * at(v.variable->Some_0) + real_dy(v.bias),
        ok && v.variable.is_some() ==> v.run.last == 0 && v.run.pair == None,
{
    proof {
        reveal(series);
    }
    v.variable.is_none() || (v.run.last == 0 && v.run.pair.is_none())
}

fn single_run() -> (r: Run)
    ensures
        r.last == 0,
        r.stride == 1,
        r.pair == None,
{
    Run { last: 0, stride: 1, pair: None }
}

pub fn constant(bias: CoreDy) -> (v: Affine)
    ensures
        v.variable == None,
        v.bias == bias,
        forall|at: spec_fn(Cell) -> real| #[trigger] eval(v, at) == real_dy(bias),
{
    Affine { variable: None, run: single_run(), scale: core_dy_zero(), bias }
}

pub fn variable(cell: Cell) -> (v: Affine)
    ensures
        v.variable == Some(cell),
        forall|at: spec_fn(Cell) -> real| #[trigger] eval(v, at) == at(cell),
{
    proof {
        reveal(series);
        assert(0real / 1real == 0real && 1real / 1real == 1real) by (nonlinear_arith);
    }
    Affine { variable: Some(cell), run: single_run(), scale: core_dy_one(), bias: core_dy_zero() }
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

fn valid_axis(c: Cell, step: u32, last: u32) -> bool {
    if step == 0 {
        return false;
    }
    let Some(delta) = step.checked_mul(last) else { return false };
    c.index.checked_add(delta).is_some()
}

fn valid(v: Affine) -> bool {
    let Some(c) = v.variable else { return true };
    valid_axis(c, v.run.stride, v.run.last) && match v.run.pair {
        Some((d, step)) => valid_axis(d, step, v.run.last),
        None => true,
    }
}

fn same_run(a: Run, b: Run) -> (same: bool)
    ensures
        same == (a == b),
{
    a.last == b.last && a.stride == b.stride && match (a.pair, b.pair) {
        (Some((c, s)), Some((d, t))) => s == t && same_cell(c, d),
        (None, None) => true,
        _ => false,
    }
}

// A singleton imposes no stride. Otherwise the second tile must start
// exactly one stride after the last cell, independently on each axis.
spec fn adjacent(c: Cell, s: u32, m: u32, d: Cell, t: u32, n: u32, step: u32) -> bool {
    &&& d.buffer == c.buffer
    &&& d.index == c.index + (m + 1) * step
    &&& m == 0 || s == step
    &&& n == 0 || t == step
}

fn join_axis(c: Cell, s: u32, m: u32, d: Cell, t: u32, n: u32) -> (out: Option<u32>)
    ensures
        out is Some ==> adjacent(c, s, m, d, t, n, out->Some_0),
{
    if c.buffer != d.buffer || c.index >= d.index {
        return None;
    }
    let delta = d.index - c.index;
    let step = if m == 0 {
        delta
    } else {
        s
    };
    if n != 0 && t != step {
        return None;
    }
    if m.checked_add(1)?.checked_mul(step)? == delta {
        Some(step)
    } else {
        None
    }
}

proof fn offsets(c: Cell, s: u32, m: u32, d: Cell, t: u32, n: u32, step: u32, i: nat)
    requires
        adjacent(c, s, m, d, t, n, step),
    ensures
        i <= m ==> offset(c, step, i) == offset(c, s, i),
        i <= n ==> offset(c, step, (m + 1 + i) as nat) == offset(d, t, i),
{
    if i <= m {
        assert(i * step == i * s) by (nonlinear_arith)
            requires
                i == 0 || step == s,
        ;
    }
    if i <= n {
        assert((m + 1 + i) * step == (m + 1) * step + i * t) by (nonlinear_arith)
            requires
                i == 0 || step == t,
        ;
    }
}

spec fn joined(c: Cell, a: Run, d: Cell, b: Run, r: Run) -> bool {
    &&& r.last == a.last + 1 + b.last
    &&& adjacent(c, a.stride, a.last, d, b.stride, b.last, r.stride)
    &&& match (a.pair, b.pair, r.pair) {
        (Some((e, s)), Some((f, t)), Some((g, step))) => e == g && adjacent(
            e,
            s,
            a.last,
            f,
            t,
            b.last,
            step,
        ),
        (None, None, None) => true,
        _ => false,
    }
}

proof fn split(c: Cell, a: Run, d: Cell, b: Run, r: Run, i: nat, at: spec_fn(Cell) -> real)
    requires
        joined(c, a, d, b, r),
        i <= r.last,
    ensures
        series(c, r, i, at) == if i <= a.last {
            series(c, a, i, at)
        } else {
            series(c, a, a.last as nat, at) + series(d, b, (i - a.last - 1) as nat, at)
        },
    decreases i,
{
    reveal(series);
    if i > 0 {
        split(c, a, d, b, r, (i - 1) as nat, at);
    }
    let j = if i <= a.last {
        i
    } else {
        (i - a.last - 1) as nat
    };
    offsets(c, a.stride, a.last, d, b.stride, b.last, r.stride, j);
    if let (Some((e, s)), Some((f, t)), Some((_, step))) = (a.pair, b.pair, r.pair) {
        offsets(e, s, a.last, f, t, b.last, step, j);
    }
    if i <= a.last {
        assert(term(c, r, i, at) == term(c, a, i, at));
    } else {
        assert(term(c, r, i, at) == term(d, b, j, at));
    }
}

fn join(c: Cell, a: Run, d: Cell, b: Run) -> (out: Option<Run>)
    ensures
        out is Some ==> joined(c, a, d, b, out->Some_0),
{
    let last = a.last.checked_add(1)?.checked_add(b.last)?;
    let stride = join_axis(c, a.stride, a.last, d, b.stride, b.last)?;
    let pair = match (a.pair, b.pair) {
        (Some((e, s)), Some((f, t))) => Some((e, join_axis(e, s, a.last, f, t, b.last)?)),
        (None, None) => None,
        _ => return None,
    };
    Some(Run { last, stride, pair })
}

fn concatenate(x: Affine, c: Cell, y: Affine, d: Cell, bias: CoreDy) -> (out: Option<Affine>)
    requires
        x.variable == Some(c),
        y.variable == Some(d),
        real_dy(bias) == real_dy(x.bias) + real_dy(y.bias),
    ensures
        out is Some ==> forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(out->Some_0, at) == eval(x, at) + eval(y, at),
{
    let run = join(c, x.run, d, y.run)?;
    let sum = Affine { run, bias, ..x };
    if exact::cmp(x.scale, y.scale) != 0 || !valid(sum) {
        return None;
    }
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(sum, at) == eval(x, at) + eval(y, at) by {
            split(c, x.run, d, y.run, run, run.last as nat, at);
            let u = series(c, x.run, x.run.last as nat, at);
            let v = series(d, y.run, y.run.last as nat, at);
            let s = real_dy(x.scale);
            assert(s * (u + v) == s * u + s * v) by (nonlinear_arith);
        }
    }
    Some(sum)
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
    if !valid(x) || !valid(y) {
        return None;
    }
    let bias = exact::add(x.bias, y.bias)?;
    let sum = match (x.variable, y.variable) {
        (Some(c), Some(d)) => {
            if !same_cell(c, d) {
                return if c.index < d.index {
                    concatenate(x, c, y, d, bias)
                } else {
                    concatenate(y, d, x, c, bias)
                };
            }
            if !same_run(x.run, y.run) {
                return None;
            }
            Affine { scale: exact::add(x.scale, y.scale)?, bias, ..x }
        },
        (Some(_), None) => Affine { bias, ..x },
        (None, _) => Affine { bias, ..y },
    };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(sum, at) == eval(x, at) + eval(y, at) by {
            if let (Some(c), Some(_)) = (x.variable, y.variable) {
                let s = real_dy(x.scale);
                let t = real_dy(y.scale);
                let u = series(c, x.run, x.run.last as nat, at);
                assert((s + t) * u == s * u + t * u) by (nonlinear_arith);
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
        rounding_proofs::lemma_rat_compare(dy_to_rat(r), rat_neg(x));
        rounding_proofs::lemma_rat_compare(rat_neg(x), dy_to_rat(r));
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
    let minus_b = Affine { scale, bias, ..b };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger] eval(minus_b, at) == -eval(b, at) by {
            if let Some(c) = b.variable {
                let s = real_dy(b.scale);
                let u = series(c, b.run, b.run.last as nat, at);
                assert((-s) * u == -(s * u)) by (nonlinear_arith);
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
    let product = Affine { scale, bias, ..v };
    proof {
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(product, at) == eval(v, at) * real_dy(k) by {
            if let Some(c) = v.variable {
                let s = real_dy(v.scale);
                let b = real_dy(v.bias);
                let t = real_dy(k);
                let u = series(c, v.run, v.run.last as nat, at);
                assert((s * t) * u + b * t == (s * u + b) * t) by (nonlinear_arith);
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
    if !valid(x) || !valid(y) {
        return None;
    }
    let Some(c) = x.variable else {
        proof {
            assert forall|at: spec_fn(Cell) -> real| #[trigger]
                eval(y, at) * real_dy(x.bias) == real_dy(x.bias) * eval(y, at) by {
                assert(eval(y, at) * real_dy(x.bias) == real_dy(x.bias) * eval(y, at))
                    by (nonlinear_arith);
            }
        }
        return scaled(y, x.bias);
    };
    let Some(d) = y.variable else {
        return scaled(x, y.bias);
    };
    let zero = core_dy_zero();
    if !singleton(x) || !singleton(y) || exact::cmp(x.bias, zero) != 0 || exact::cmp(y.bias, zero)
        != 0 {
        return None;
    }
    let scale = exact::mul(x.scale, y.scale)?;
    let run = Run { last: 0, stride: 1, pair: Some((d, 1)) };
    let product = Affine { variable: Some(c), run, scale, bias: zero };
    proof {
        reveal(series);
        assert(0real / 1real == 0real) by (nonlinear_arith);
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            eval(product, at) == eval(x, at) * eval(y, at) by {
            let s = real_dy(x.scale);
            let t = real_dy(y.scale);
            assert((s * t) * (at(c) * at(d)) == (s * at(c)) * (t * at(d))) by (nonlinear_arith);
        }
    }
    Some(product)
}

pub fn equivalent(a: Affine, b: Affine) -> (same: bool)
    ensures
        same ==> forall|at: spec_fn(Cell) -> real| #[trigger] eval(a, at) == eval(b, at),
{
    let x = normalized(a);
    let y = normalized(b);
    if !valid(x) || !valid(y) || exact::cmp(x.bias, y.bias) != 0 {
        return false;
    }
    match (x.variable, y.variable) {
        (None, None) => true,
        (Some(c), Some(d)) => same_cell(c, d) && same_run(x.run, y.run) && exact::cmp(
            x.scale,
            y.scale,
        ) == 0,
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
            scale: dy(-28, -5),
            bias: dy(8, -27),
            ..x
        };
        assert!(equivalent(sum, expected));
        assert!(!equivalent(sum, product));
        assert!(equivalent(sub(sum, product).unwrap(), constant(dy(1, -24))));
        let shifted = sub(x, constant(dy(5, 2))).unwrap();
        let scaled = mul(shifted, constant(dy(-3, -1))).unwrap();
        assert!(equivalent(
            scaled,
            Affine {
                scale: dy(-3, -1),
                bias: dy(30, 0),
                ..x
            }
        ));
    }

    #[test]
    fn independent_cells_and_nonlinear_products() {
        let x = variable(X);
        let square = mul(x, x).unwrap();
        assert!(!singleton(square));
        assert!(!equivalent(square, x));
        assert!(mul(square, x).is_none());
        assert!(mul(add(x, constant(dy(1, 0))).unwrap(), x).is_none());
        for cell in [Cell { index: 14, ..X }, Cell { buffer: 8, ..X }] {
            let y = variable(cell);
            assert!(!equivalent(x, y));
            assert_eq!(add(x, y).is_some(), X.buffer == cell.buffer);
            assert!(sub(x, y).is_none());
            let pair = mul(x, y).unwrap();
            assert!(!equivalent(pair, square));
            assert!(!equivalent(pair, mul(y, x).unwrap()));
            assert!(add(pair, x).is_none());
            let canceled = sub(x, x).unwrap();
            assert!(equivalent(add(canceled, y).unwrap(), y));
            assert!(equivalent(mul(canceled, y).unwrap(), constant(dy(0, 0))));
        }
    }

    fn left(i: u32) -> Affine {
        variable(Cell {
            index: 13 + 3 * i,
            ..X
        })
    }

    fn right(i: u32) -> Affine {
        variable(Cell {
            buffer: 8,
            index: 2 + 5 * i,
        })
    }

    fn tile(start: u32, end: u32, term: impl Fn(u32) -> Affine) -> Affine {
        (start..end)
            .map(term)
            .fold(constant(dy(0, 0)), |sum, x| add(sum, x).unwrap())
    }

    #[test]
    fn signed_strided_runs_and_tails() {
        let all = tile(0, 17, left);
        assert!(!singleton(all));
        assert_eq!(all.variable, Some(X));
        assert_eq!((all.run.stride, all.run.last), (3, 16));
        let prefix = tile(0, 16, left);
        assert!(!equivalent(all, prefix));
        assert!(!equivalent(all, left(0)));
        assert!(equivalent(add(left(16), prefix).unwrap(), all));
        assert!(add(all, prefix).is_none());
        assert!(add(prefix, left(15)).is_none());
        assert!(add(prefix, left(17)).is_none());
        let k = constant(dy(-3, -2));
        let signed = tile(0, 17, |i| mul(left(i), k).unwrap());
        assert!(equivalent(signed, mul(k, all).unwrap()));
        assert!(equivalent(sub(signed, signed).unwrap(), constant(dy(0, 0))));
        assert!(equivalent(
            add(signed, signed).unwrap(),
            mul(all, constant(dy(-6, -2))).unwrap()
        ));
        let other_stride = tile(0, 17, |i| left(2 * i));
        assert!(!equivalent(other_stride, all));
        assert!(add(prefix, add(left(16), left(18)).unwrap()).is_none());
        assert!(add(left(0), tile(1, 17, left)).is_some());
    }

    #[test]
    fn contractions_preserve_each_axis_and_coefficient() {
        let dot = |i| mul(left(i), right(i)).unwrap();
        let all = tile(0, 17, dot);
        let first = tile(0, 8, dot);
        let rest = tile(8, 17, dot);
        assert!(equivalent(add(rest, first).unwrap(), all));
        assert!(!equivalent(first, all));
        assert!(add(first, tile(9, 17, dot)).is_none());
        assert!(add(first, mul(left(8), right(9)).unwrap()).is_none());
        assert!(add(first, mul(left(8), right(7)).unwrap()).is_none());
        assert!(add(
            first,
            tile(0, 9, |i| mul(left(8 + i), right(8 + 2 * i)).unwrap())
        )
        .is_none());
        assert!(!equivalent(
            all,
            tile(0, 17, |i| mul(left(i), right(2 * i)).unwrap())
        ));
        assert!(!equivalent(
            all,
            tile(0, 17, |i| mul(right(i), left(i)).unwrap())
        ));
        assert!(mul(tile(0, 17, left), tile(0, 17, right)).is_none());
        assert!(mul(left(0), tile(0, 17, right)).is_none());
        let k = constant(dy(-7, -3));
        let weighted = tile(0, 17, |i| mul(left(i), mul(k, right(i)).unwrap()).unwrap());
        assert!(equivalent(weighted, mul(all, k).unwrap()));
        assert!(!equivalent(weighted, all));
    }

    #[test]
    fn rejects_invalid_or_wrapping_ordinals() {
        let low = variable(Cell { index: 0, ..X });
        let high = variable(Cell {
            index: u32::MAX,
            ..X
        });
        let edge = add(high, low).unwrap();
        assert_eq!(edge.run.stride, u32::MAX);
        assert!(add(
            edge,
            variable(Cell {
                index: u32::MAX - 1,
                ..X
            })
        )
        .is_none());
        for run in [
            Run {
                last: 2,
                ..edge.run
            },
            Run {
                stride: 0,
                ..edge.run
            },
            Run {
                pair: Some((high.variable.unwrap(), 1)),
                ..edge.run
            },
        ] {
            let malformed = Affine { run, ..low };
            assert!(!equivalent(malformed, malformed));
            assert!(add(malformed, low).is_none());
            assert!(mul(malformed, constant(dy(1, 0))).is_none());
        }
        let huge = Affine {
            run: Run {
                last: u32::MAX,
                ..low.run
            },
            ..low
        };
        assert!(add(huge, high).is_none());
        assert!(!equivalent(huge, low));
    }

    #[test]
    fn zero_and_unused_slopes_do_not_restrict_the_cell() {
        let y = variable(Cell { index: 0, ..X });
        let one = Affine {
            scale: dy(0, -149),
            bias: dy(4, -2),
            ..variable(X)
        };
        let unused = Affine {
            variable: None,
            scale: dy(i128::MIN, i64::MAX),
            bias: dy(1, 0),
            ..mul(y, y).unwrap()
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
