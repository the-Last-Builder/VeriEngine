//! Shape and interval refinement for a launch. Runtime variables are positive,
//! while a specialized static kernel may represent a variable only at one value.
use super::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Extent, OpSpec};
use vstd::prelude::*;

verus! {

pub type Env = spec_fn(u32) -> int;

pub open spec fn valid_value(maxima: Seq<u64>, env: Env, i: int) -> bool {
    1 <= env(i as u32) <= maxima[i]
}

pub open spec fn legal(maxima: Seq<u64>, env: Env) -> bool {
    &&& maxima.len() <= u32::MAX
    &&& forall|i: int| 0 <= i < maxima.len() ==> #[trigger] valid_value(maxima, env, i)
}

pub open spec fn valid_axis(a: Axis, len: int) -> bool {
    match a {
        Axis::Fixed(n) => n > 0,
        Axis::Rows { dim, width } => dim < len && width > 0,
    }
}

pub open spec fn valid_slot(s: &Slot, len: int) -> bool {
    &&& s.shape@.len() > 0
    &&& forall|j: int| 0 <= j < s.shape@.len() ==> valid_axis(#[trigger] s.shape@[j], len)
    &&& match s.role {
        Role::Paged { capacity } => {
            &&& capacity > 0
            &&& s.dtype == Storage::F32
            &&& s.shape@.len() == 1
            &&& s.shape@[0] is Fixed
        },
        _ => true,
    }
}

fn slot_ok(s: &Slot, len: usize) -> (ok: bool)
    ensures
        ok ==> valid_slot(s, len as int),
{
    if s.shape.is_empty() {
        return false;
    }
    if let Role::Paged { capacity } = s.role {
        if capacity == 0 || !matches!(s.dtype, Storage::F32) || s.shape.len() != 1
            || !matches!(s.shape[0], Axis::Fixed(_)) {
            return false;
        }
    }
    let mut i = 0usize;
    while i < s.shape.len()
        invariant
            i <= s.shape@.len(),
            forall|j: int| 0 <= j < i ==> valid_axis(#[trigger] s.shape@[j], len as int),
        decreases s.shape.len() - i,
    {
        match s.shape[i] {
            Axis::Fixed(n) => if n == 0 {
                return false;
            },
            Axis::Rows { dim, width } => if dim >= len || width == 0 {
                return false;
            },
        }
        i += 1;
    }
    true
}

pub open spec fn domain(step: &Step) -> bool {
    &&& 0 < step.maxima@.len() <= u32::MAX
    &&& forall|i: int| 0 <= i < step.maxima@.len() ==> 0 < #[trigger] step.maxima@[i] <= u32::MAX
    &&& forall|j: int|
        0 <= j < step.slots@.len() ==> valid_slot(
            &#[trigger] step.slots@[j],
            step.maxima@.len() as int,
        )
}

pub(super) fn check(step: &Step) -> (res: Result<(), Issue>)
    ensures
        res is Ok ==> domain(step),
{
    let n = step.maxima.len();
    if n == 0 || n > u32::MAX as usize {
        return Err(Issue::InvalidAxis);
    }
    let mut i = 0usize;
    while i < n
        invariant
            i <= n == step.maxima@.len(),
            forall|k: int| 0 <= k < i ==> 0 < #[trigger] step.maxima@[k] <= u32::MAX,
        decreases n - i,
    {
        if step.maxima[i] == 0 || step.maxima[i] > u32::MAX as u64 {
            return Err(Issue::InvalidAxis);
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < step.slots.len()
        invariant
            j <= step.slots@.len(),
            forall|k: int| 0 <= k < j ==> valid_slot(&#[trigger] step.slots@[k], n as int),
        decreases step.slots.len() - j,
    {
        if !slot_ok(&step.slots[j], n) {
            return Err(Issue::InvalidSlot { slot: j });
        }
        j += 1;
    }
    Ok(())
}

pub open spec fn value(a: Axis, env: Env) -> int {
    match a {
        Axis::Fixed(n) => n as int,
        Axis::Rows { dim, width } => env(dim as u32) * width,
    }
}

pub open spec fn matches_axis(a: Axis, e: Extent, axis: usize, b: Bucket) -> bool {
    match (a, e) {
        (Axis::Fixed(n), Extent::Const { val }) => n == val,
        (Axis::Rows { dim, width }, Extent::Const { val }) => dim == axis && b.min == b.max && val
            == width * b.min,
        (Axis::Rows { dim, width }, Extent::Dim { dim_id }) => dim == dim_id && width == 1,
        _ => false,
    }
}

pub proof fn axis_refines(a: Axis, e: Extent, axis: usize, b: Bucket, env: Env)
    requires
        matches_axis(a, e, axis, b),
        dispatch::hit(b, env(axis as u32)),
    ensures
        value(a, env) == extent(e, env),
{
    if let Axis::Rows { dim, width } = a {
        if let Extent::Const { val } = e {
            assert(env(dim as u32) * width == width * b.min) by (nonlinear_arith)
                requires
                    env(dim as u32) == b.min,
            ;
        }
    }
}

pub(super) fn accepts(a: Axis, e: &Extent, axis: usize, b: &Bucket) -> (ok: bool)
    ensures
        ok ==> matches_axis(a, *e, axis, *b),
{
    match (a, e) {
        (Axis::Fixed(n), Extent::Const { val }) => n == *val,
        (Axis::Rows { dim, width }, Extent::Const { val }) => {
            if let Some(n) = width.checked_mul(b.min) {
                dim == axis && b.min == b.max && *val == n
            } else {
                false
            }
        },
        (Axis::Rows { dim, width }, Extent::Dim { dim_id }) => dim == *dim_id as usize && width
            == 1,
        _ => false,
    }
}

pub open spec fn covers_domain(maxima: Seq<u64>, axis: usize, b: Bucket, s: &OpSpec) -> bool {
    &&& s.domain.constraints@.len() == 0
    &&& s.domain.dims@.len() <= maxima.len()
    &&& forall|i: int|
        0 <= i < s.domain.dims@.len() ==> {
            let d = #[trigger] s.domain.dims@[i];
            &&& d.multiple_of == 1
            &&& if i == axis {
                d.min <= b.min && b.max <= d.max
            } else {
                d.min <= 1 && maxima[i] <= d.max
            }
        }
    &&& forall|i: int|
        0 <= i < s.domain.scalars@.len() ==> {
            let p = #[trigger] s.domain.scalars@[i];
            &&& p.binds_dim is Some
            &&& p.binds_dim->Some_0 < s.domain.dims@.len()
            &&& p.dtype == Storage::U32
            &&& p.value_range is None
        }
}

pub(super) fn bounds(maxima: &Vec<u64>, axis: usize, b: &Bucket, s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> covers_domain(maxima@, axis, *b, s),
{
    if !s.domain.constraints.is_empty() || s.domain.dims.len() > maxima.len() {
        return false;
    }
    let mut i = 0usize;
    while i < s.domain.dims.len()
        invariant
            i <= s.domain.dims@.len() <= maxima@.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let d = #[trigger] s.domain.dims@[j];
                    &&& d.multiple_of == 1
                    &&& if j == axis {
                        d.min <= b.min && b.max <= d.max
                    } else {
                        d.min <= 1 && maxima@[j] <= d.max
                    }
                },
        decreases s.domain.dims.len() - i,
    {
        let d = s.domain.dims[i];
        let lo = if i == axis {
            b.min
        } else {
            1
        };
        let hi = if i == axis {
            b.max
        } else {
            maxima[i]
        };
        if d.min > lo || hi > d.max || d.multiple_of != 1 {
            return false;
        }
        i += 1;
    }
    let mut k = 0usize;
    while k < s.domain.scalars.len()
        invariant
            k <= s.domain.scalars@.len(),
            forall|j: int|
                0 <= j < k ==> {
                    let p = #[trigger] s.domain.scalars@[j];
                    &&& p.binds_dim is Some
                    &&& p.binds_dim->Some_0 < s.domain.dims@.len()
                    &&& p.dtype == Storage::U32
                    &&& p.value_range is None
                },
        decreases s.domain.scalars.len() - k,
    {
        let p = s.domain.scalars[k];
        let Some(id) = p.binds_dim else { return false };
        if id as usize >= s.domain.dims.len() || !matches!(p.dtype, Storage::U32)
            || p.value_range.is_some() {
            return false;
        }
        k += 1;
    }
    true
}

} // verus!
