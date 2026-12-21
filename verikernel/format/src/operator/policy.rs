use super::numbers::*;
use super::tags::*;
use crate::wire::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn tolerance(v: Option<TolerancePolicy>, t: Seq<u8>) -> Seq<u8> {
    match v {
        None => tag(0, t),
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, scale: reference }) => tag(
            1,
            tag(0, dyadic(abs_tol, dyadic(rel_tol, scale(reference, t)))),
        ),
        Some(TolerancePolicy::ExactBits) => tag(1, tag(1, t)),
    }
}

pub(super) fn put_tolerance(
    out: &mut Vec<u8>,
    v: &Option<TolerancePolicy>,
    Ghost(t): Ghost<Seq<u8>>,
) -> (r: Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, tolerance(*v, t), t, true, r.is_ok()),
{
    proof {
        reveal(tolerance);
    }
    match v {
        None => put_tag(out, 0, Ghost(t)),
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, scale: reference }) => {
            let ghost end = scale(*reference, t);
            let ghost bounds = dyadic(*abs_tol, dyadic(*rel_tol, end));
            put_tag(out, 1, Ghost(tag(0, bounds)))?;
            put_tag(out, 0, Ghost(bounds))?;
            put_dyadic(out, *abs_tol, Ghost(dyadic(*rel_tol, end)))?;
            put_dyadic(out, *rel_tol, Ghost(end))?;
            put_scale(out, *reference, Ghost(t))
        },
        Some(TolerancePolicy::ExactBits) => {
            put_tag(out, 1, Ghost(tag(1, t)))?;
            put_tag(out, 1, Ghost(t))
        },
    }
}

pub(super) fn get_tolerance(s: &[u8]) -> (r: Result<(Option<TolerancePolicy>, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == tolerance(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Option<TolerancePolicy>, t: Seq<u8>|
            s@ == #[trigger] tolerance(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(tolerance);
    }
    let (present, s) = get_tag(s)?;
    match present {
        0 => Ok((None, s)),
        1 => {
            let (kind, s) = get_tag(s)?;
            match kind {
                0 => {
                    let (abs_tol, s) = get_dyadic(s)?;
                    let (rel_tol, s) = get_dyadic(s)?;
                    let (scale, s) = get_scale(s)?;
                    Ok((Some(TolerancePolicy::Bounded { abs_tol, rel_tol, scale }), s))
                },
                1 => Ok((Some(TolerancePolicy::ExactBits), s)),
                _ => Err(WireError::InvalidTag),
            }
        },
        _ => Err(WireError::InvalidTag),
    }
}

} // verus!
