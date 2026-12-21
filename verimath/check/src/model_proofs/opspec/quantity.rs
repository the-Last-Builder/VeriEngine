//! Proof laws connecting `Quantity` completed-real algebra with `Value` evaluation.
use crate::model_proofs::analysis::{addition, limits, native, quotient};
use verimath_model::analysis::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Recover the native value when each summand is represented, including
/// the incoming accumulator. No such representation is required in general.
pub proof fn lemma_sum_points(seed: real, n: nat, f: spec_fn(int) -> Number, g: spec_fn(int) -> Cut)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == Cut::point(#[trigger] f(k).x),
    ensures
        sum_cuts(n, g) == Cut::point(sum(n, f).x),
        Cut::point(seed).add(sum_cuts(n, g)) == Cut::point(seed + sum(n, f).x),
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_sum_points(seed, m, f, g);
        assert(g(n - 1) == Cut::point(f(n - 1).x));
        crate::model_proofs::analysis::addition::lemma_add_points(sum(m, f).x, f(n - 1).x);
    }
    crate::model_proofs::analysis::addition::lemma_add_points(seed, sum(n, f).x);
}

pub proof fn lemma_value(q: Quantity)
    ensures
        Quantity::read(q.value()) == Some(q),
        value_valid(q.value()) == q.valid(),
{
    native::lemma_native(q.x);
    native::lemma_native(q.mag);
    if let (Some(x), Some(mag)) = (q.x.native(), q.mag.native()) {
        assert(q.x == Cut::point(x) && q.mag == Cut::point(mag));
        crate::model_proofs::analysis::lemma_point(x);
        crate::model_proofs::analysis::lemma_point(mag);
        quotient::lemma_abs_point(x);
        crate::model_proofs::analysis::limits::lemma_point_order(abs(x), mag);
    }
}

pub proof fn lemma_points(x: real, mag: real)
    ensures
        (Quantity { x: Cut::point(x), mag: Cut::point(mag) }).value() == Value::Real(
            Number { x, mag, valid: true },
        ),
        Quantity::exact(Cut::point(x)).value() == Value::Real(exact(x)),
{
    native::lemma_native_point(x);
    native::lemma_native_point(mag);
    native::lemma_native_point(abs(x));
    quotient::lemma_abs_point(x);
}

} // verus!
