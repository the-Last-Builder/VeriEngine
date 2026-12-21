//! Storage conversions on well-formed cuts. Only the input is completed: decoded
//! values, midpoints and overflow boundaries are native field elements.
//! Quantize needs `nearest_ok`; Cast additionally needs `castable`.
use super::completed::*;
use super::interval::*;
use super::*;
use crate::analysis::*;
use crate::opspec::value::*;
use crate::opspec::Storage;
use vstd::prelude::*;

verus! {

/// The left endpoint belongs to this cell, even for negative integers.
pub open spec fn floor_cell(x: Cut, n: int) -> bool {
    !x.below(n as real) && x.below(n as real + 1real)
}

pub open spec fn floor(x: Cut) -> int {
    choose|n: int| floor_cell(x, n)
}

pub open spec fn round_half_even(x: Cut) -> int {
    let n = floor(x);
    let m = n as real + 0.5real;
    if x.below(m) || (!x.above(m) && n % 2 == 0) {
        n
    } else {
        n + 1
    }
}

pub open spec fn saturated(t: Storage, x: Cut) -> int {
    let n = round_half_even(x);
    if n < t.min_int() {
        t.min_int()
    } else if n > t.max_int() {
        t.max_int()
    } else {
        n
    }
}

pub open spec fn preferred(t: Storage, b: int, c: int, x: Cut) -> bool {
    let u = t.decode(b);
    let v = t.decode(c);
    !closer(x, v, u) && (!closer(x, u, v) && c % 2 == 0 ==> b % 2 == 0)
}

pub open spec fn nearest_candidate(t: Storage, b: int, x: Cut) -> bool {
    &&& t.finite(b)
    &&& !t.signed_magnitude() || (b >= t.sign_bit()) == x.below(0real)
    &&& forall|c: int| #[trigger] t.finite(c) ==> preferred(t, b, c, x)
}

pub open spec fn nearest_ok(t: Storage, x: Cut) -> bool {
    t.integer() || exists|b: int|
        nearest_candidate(t, b, x) && forall|c: int| #[trigger]
            nearest_candidate(t, c, x) ==> c == b
}

/// Use only for well-formed inputs under `nearest_ok`. For integer storage the
/// floor exists by `lemma_floor`; there is no choice of a nearest bit pattern.
pub open spec fn nearest(t: Storage, x: Cut) -> int {
    if t.integer() {
        encode_int(t, saturated(t, x))
    } else {
        choose|b: int| nearest_candidate(t, b, x)
    }
}

pub open spec fn inside(x: Cut, limit: real) -> bool {
    x.above(-limit) && x.below(limit)
}

pub open spec fn castable(t: Storage, x: Cut) -> bool {
    match t {
        Storage::F32 => inside(x, two(128) - two(103)),
        Storage::Bf16 => inside(x, two(128) - two(119)),
        Storage::F16 => inside(x, 65520real),
        _ => true,
    }
}

} // verus!
