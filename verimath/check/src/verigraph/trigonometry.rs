//! Bounds for the native sine and cosine series wherever their limits exist.
mod majorant;
mod mean;
mod norm;
mod polynomial;
mod taylor;

use crate::model_proofs::opspec::value as values;
use verimath_model::opspec::value::*;
use verimath_model::opspec::UnaryOp;
use vstd::prelude::*;

verus! {

/// Power parity of each native trigonometric series.
pub open spec fn parity(op: UnaryOp) -> nat {
    if op is Sin {
        1nat
    } else {
        0nat
    }
}

proof fn cutoff(x: real, odd: nat, eps: real) -> (start: nat)
    requires
        trig(x, odd) is Some,
        eps > 0real,
    ensures
        within(taylor::terms(x, odd), trig(x, odd)->Some_0, eps, start),
{
    let f = taylor::terms(x, odd);
    let v = trig(x, odd)->Some_0;
    values::series_is_limit(f, v);
    assert(converges(f, v, eps));
    choose|k: nat| within(f, v, eps, k)
}

proof fn approximate_pair(x: real, y: real, odd: nat, eps: real)
    requires
        odd <= 1,
        trig(x, odd) is Some,
        trig(y, odd) is Some,
        eps > 0real,
    ensures
        ({
            let a = trig(x, odd)->Some_0;
            let b = trig(y, odd)->Some_0;
            &&& abs(a) <= 1real + 2real * eps
            &&& abs(b) <= 1real + 2real * eps
            &&& abs(a - b) <= abs(x - y) + eps * (2real + abs(x - y))
        }),
{
    let u = cutoff(x, odd, eps);
    let v = cutoff(y, odd, eps);
    let w = norm::approximation(1real + abs(x) + abs(y), eps, odd);
    let n = u + v + w;
    let a = partial(taylor::terms(x, odd), n);
    let b = partial(taylor::terms(y, odd), n);
    assert(abs(a - trig(x, odd)->Some_0) < eps && abs(b - trig(y, odd)->Some_0) < eps);
    assert(abs(a - b) <= (1real + eps) * abs(x - y));
    let d = abs(x - y);
    assert((1real + eps) * d + 2real * eps == d + eps * (2real + d)) by (nonlinear_arith);
}

/// The model represents a native trigonometric series by an optional limit.
/// Whenever both results exist, each lies in [-1,1] and their distance is at
/// most that of the arguments. Parity zero denotes cosine and one denotes sine.
pub proof fn lemma_trig_lipschitz(x: real, y: real, odd: nat)
    requires
        odd <= 1,
        trig(x, odd) is Some,
        trig(y, odd) is Some,
    ensures
        ({
            let a = trig(x, odd)->Some_0;
            let b = trig(y, odd)->Some_0;
            &&& abs(a) <= 1real
            &&& abs(b) <= 1real
            &&& abs(a - b) <= abs(x - y)
        }),
{
    let a = trig(x, odd)->Some_0;
    let b = trig(y, odd)->Some_0;
    if abs(a) > 1real {
        approximate_pair(x, y, odd, (abs(a) - 1real) / 4real);
    }
    if abs(b) > 1real {
        approximate_pair(x, y, odd, (abs(b) - 1real) / 4real);
    }
    let d = abs(x - y);
    let gap = abs(a - b) - d;
    if gap > 0real {
        let eps = gap / (4real + 2real * d);
        assert(eps > 0real && eps * (2real + d) < gap) by (nonlinear_arith)
            requires
                d >= 0real,
                gap > 0real,
                eps == gap / (4real + 2real * d),
        ;
        approximate_pair(x, y, odd, eps);
    }
}

} // verus!
