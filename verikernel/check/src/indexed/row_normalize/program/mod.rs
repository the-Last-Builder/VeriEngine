//! Bind the two loop bodies and the five converged shuffle sites.
use super::*;
mod plain;
mod residual;

verus! {

pub open spec fn program(c: Config, p: &KernelProgram, l: Seq<FlatPtxLine>) -> bool {
    if c.add {
        residual::residual(c, p, l)
    } else {
        plain::plain(c, p, l)
    }
}

pub fn recognize(c: Config, p: &KernelProgram, l: &[FlatPtxLine]) -> (ok: bool)
    ensures
        ok ==> program(c, p, l@),
{
    if c.add {
        residual::check_residual(c, p, l)
    } else {
        plain::check_plain(c, p, l)
    }
}

} // verus!
