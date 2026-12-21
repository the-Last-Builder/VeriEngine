//! Match each canonical specification to the same slot table. All aliases
//! and directions are checked independently of the launch's pointer order.
use super::*;
use verikernel_format::operator::*;
use verimath_model::opspec::{BufferDecl, OpSpec};
use vstd::prelude::*;

verus! {

pub open spec fn effective(st: &Stage, i: int, a: Axis) -> Axis {
    match &st.reduction {
        Some(r) if i == 0 => Axis::Fixed(r.width),
        _ => a,
    }
}

pub open spec fn port(slot: &Slot, st: &Stage, b: Bucket, i: int, v: &BufferDecl) -> bool {
    &&& v.dtype == slot.dtype
    &&& v.shape@.len() == slot.shape@.len()
    &&& forall|d: int|
        0 <= d < v.shape@.len() ==> shape::matches_axis(
            effective(st, i, slot.shape@[d]),
            #[trigger] v.shape@[d],
            st.axis,
            b,
        )
}

fn same_type(a: Storage, b: Storage) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!((a,b),
        (Storage::U8, Storage::U8) |
        (Storage::U16, Storage::U16) |
        (Storage::U32, Storage::U32) |
        (Storage::I32, Storage::I32) |
        (Storage::U64, Storage::U64) |
        (Storage::F16, Storage::F16) |
        (Storage::Bf16, Storage::Bf16) |
        (Storage::F32, Storage::F32) |
        (Storage::E4m3, Storage::E4m3) |
        (Storage::E5m2, Storage::E5m2) |
        (Storage::E2m1x2, Storage::E2m1x2) |
        (Storage::Ue4m3, Storage::Ue4m3) |
        (Storage::Ue8m0, Storage::Ue8m0)
    )
}

fn same_access(a: Access, b: Access) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!((a,b), (Access::In, Access::In) | (Access::Out, Access::Out) |
        (Access::InOut, Access::InOut))
}

fn check_port(slot: &Slot, st: &Stage, b: &Bucket, i: usize, v: &BufferDecl) -> (ok: bool)
    ensures
        ok ==> port(slot, st, *b, i as int, v),
{
    if !same_type(v.dtype, slot.dtype) || v.shape.len() != slot.shape.len() {
        return false;
    }
    let mut d = 0usize;
    while d < v.shape.len()
        invariant
            d <= v.shape@.len() == slot.shape@.len(),
            forall|k: int|
                0 <= k < d ==> shape::matches_axis(
                    effective(st, i as int, slot.shape@[k]),
                    #[trigger] v.shape@[k],
                    st.axis,
                    *b,
                ),
        decreases v.shape.len() - d,
    {
        let a = match &st.reduction {
            Some(r) if i == 0 => Axis::Fixed(r.width),
            _ => slot.shape[d],
        };
        if !shape::accepts(a, &v.shape[d], st.axis, b) {
            return false;
        }
        d += 1;
    }
    true
}

pub open spec fn conforms(step: &Step, st: &Stage, b: Bucket, s: &OpSpec) -> bool {
    let args = st.bindings@;
    &&& shape::covers_domain(step.maxima@, st.axis, b, s)
    &&& args.len() == s.domain.buffers@.len() == s.effects.access@.len()
    &&& forall|i: int|
        0 <= i < args.len() ==> {
            let a = #[trigger] args[i];
            &&& a.slot < step.slots@.len()
            &&& a.access == s.effects.access@[i]
            &&& port(&step.slots@[a.slot as int], st, b, i, &s.domain.buffers@[i])
        }
    &&& match &st.reduction {
        Some(r) => reduction::sum(s, r) && budget::covered(r, s),
        None => true,
    }
}

fn matches_spec(step: &Step, st: &Stage, b: &Bucket, s: &OpSpec, idx: usize) -> (res: Result<
    (),
    Issue,
>)
    ensures
        res is Ok ==> conforms(step, st, *b, s),
{
    let err = Issue::Contract { bucket: idx };
    let args = &st.bindings;
    if args.len() != s.domain.buffers.len() || args.len() != s.effects.access.len()
        || !shape::bounds(&step.maxima, st.axis, b, s) {
        return Err(err);
    }
    let mut i = 0usize;
    while i < args.len()
        invariant
            args == &st.bindings,
            i <= args@.len() == s.domain.buffers@.len() == s.effects.access@.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let a = #[trigger] args@[j];
                    &&& a.slot < step.slots@.len()
                    &&& a.access == s.effects.access@[j]
                    &&& port(&step.slots@[a.slot as int], st, *b, j, &s.domain.buffers@[j])
                },
        decreases args.len() - i,
    {
        let a = args[i];
        if a.slot >= step.slots.len() || !same_access(a.access, s.effects.access[i]) || !check_port(
            &step.slots[a.slot],
            st,
            b,
            i,
            &s.domain.buffers[i],
        ) {
            return Err(err);
        }
        i += 1;
    }
    if let Some(r) = &st.reduction {
        if !reduction::check(s, r) {
            return Err(Issue::ShardSum { bucket: idx });
        }
        if !budget::check(s, r) {
            return Err(Issue::ErrorBudget);
        }
    }
    Ok(())
}

proof fn transport(step: &Step, st: &Stage, b: Bucket, x: &OpSpec, y: &OpSpec)
    requires
        same_spec(*x, *y),
        conforms(step, st, b, y),
    ensures
        conforms(step, st, b, x),
{
    assert forall|i: int| 0 <= i < st.bindings@.len() implies {
        let a = #[trigger] st.bindings@[i];
        &&& a.slot < step.slots@.len()
        &&& a.access == x.effects.access@[i]
        &&& port(&step.slots@[a.slot as int], st, b, i, &x.domain.buffers@[i])
    } by {
        let v = x.domain.buffers@[i];
        let w = y.domain.buffers@[i];
        assert(v.shape@ == w.shape@ && v.dtype == w.dtype);
    };
    if st.reduction is Some {
        assert(x.domain.buffers@[0].shape@ == y.domain.buffers@[0].shape@);
        assert(x.domain.buffers@[1].shape@ == y.domain.buffers@[1].shape@);
    }
}

pub open spec fn canonical_contract(step: &Step, st: &Stage, b: Bucket) -> bool {
    forall|s: OpSpec| #[trigger] canonical_spec(s, b.spec@) ==> conforms(step, st, b, &s)
}

pub(super) fn check(step: &Step, st: &Stage, b: &Bucket, idx: usize) -> (res: Result<(), Issue>)
    ensures
        res is Ok ==> canonical_contract(step, st, *b),
{
    let Ok(s) = read_spec(b.spec) else { return Err(Issue::InvalidKernel { bucket: idx }) };
    matches_spec(step, st, b, &s, idx)?;
    proof {
        assert forall|x: OpSpec| #[trigger] canonical_spec(x, b.spec@) implies conforms(
            step,
            st,
            *b,
            &x,
        ) by {
            transport(step, st, *b, &x, &s);
        };
    }
    Ok(())
}

} // verus!
