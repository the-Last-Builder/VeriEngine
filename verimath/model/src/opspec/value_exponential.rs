//! Finite exponential polynomials. The bounds compare truncations, without
//! requiring a limit or a logarithm to exist.
use super::value::*;
use vstd::prelude::*;

verus! {

pub open spec fn term(x: real, n: nat) -> real {
    pow(x, n) / factorial(n)
}

/// Includes the term of degree `n`.
pub open spec fn poly(x: real, n: nat) -> real {
    partial(|k: nat| term(x, k), n + 1)
}

} // verus!
