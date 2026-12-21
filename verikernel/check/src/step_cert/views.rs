//! A concatenation is a read-only view over two independently initialized
//! scratch vectors. Both producers write directly into disjoint subranges.
use super::*;
use vstd::prelude::*;

verus! {

pub open spec fn contains(role: Role, i: usize) -> bool {
    match role {
        Role::Concat { left, right } => i == left || i == right,
        _ => false,
    }
}

fn member(role: Role, i: usize) -> (ok: bool)
    ensures
        ok == contains(role, i),
{
    match role {
        Role::Concat { left, right } => i == left || i == right,
        _ => false,
    }
}

pub open spec fn separate(slots: Seq<Slot>, a: usize, b: usize) -> bool {
    &&& a != b
    &&& !contains(slots[a as int].role, b)
    &&& !contains(slots[b as int].role, a)
}

pub(super) fn disjoint(slots: &Vec<Slot>, a: usize, b: usize) -> (ok: bool)
    ensures
        ok ==> separate(slots@, a, b),
{
    a != b && a < slots.len() && b < slots.len() && !member(slots[a].role, b) && !member(
        slots[b].role,
        a,
    )
}

pub open spec fn twice(a: Axis, b: Axis) -> bool {
    match (a, b) {
        (Axis::Fixed(n), Axis::Fixed(m)) => m == n + n,
        (Axis::Rows { dim: d, width: n }, Axis::Rows { dim: e, width: m }) => d == e && m == n + n,
        _ => false,
    }
}

fn doubled(a: Axis, b: Axis) -> (ok: bool)
    ensures
        ok ==> twice(a, b),
{
    match (a, b) {
        (Axis::Fixed(n), Axis::Fixed(m)) => n.checked_add(n) == Some(m),
        (Axis::Rows { dim: d, width: n }, Axis::Rows { dim: e, width: m }) => d == e
            && n.checked_add(n) == Some(m),
        _ => false,
    }
}

pub open spec fn half(s: &Slot, view: &Slot) -> bool {
    &&& s.role == Role::Scratch
    &&& s.dtype == Storage::F32
    &&& s.shape@.len() == 1
    &&& twice(s.shape@[0], view.shape@[0])
}

fn part(s: &Slot, view: &Slot) -> (ok: bool)
    requires
        view.shape@.len() == 1,
    ensures
        ok ==> half(s, view),
{
    matches!(s.role, Role::Scratch) && matches!(s.dtype, Storage::F32) && s.shape.len() == 1
        && doubled(s.shape[0], view.shape[0])
}

pub open spec fn valid(slots: Seq<Slot>, i: int) -> bool {
    let view = &slots[i];
    match view.role {
        Role::Concat { left, right } => {
            &&& left != right
            &&& left < slots.len()
            &&& right < slots.len()
            &&& view.dtype == Storage::F32
            &&& view.shape@.len() == 1
            &&& half(&slots[left as int], view)
            &&& half(&slots[right as int], view)
            &&& forall|k: int|
                0 <= k < slots.len() && k != i ==> !contains((#[trigger] slots[k]).role, left)
                    && !contains(slots[k].role, right)
        },
        _ => true,
    }
}

fn check_view(slots: &Vec<Slot>, i: usize) -> (ok: bool)
    requires
        i < slots@.len(),
    ensures
        ok ==> valid(slots@, i as int),
{
    let v = &slots[i];
    let Role::Concat { left, right } = v.role else { return true };
    if left == right || left >= slots.len() || right >= slots.len()
        || !matches!(v.dtype, Storage::F32) || v.shape.len() != 1 || !part(&slots[left], v)
        || !part(&slots[right], v) {
        return false;
    }
    let mut k = 0usize;
    while k < slots.len()
        invariant
            k <= slots@.len(),
            forall|j: int|
                0 <= j < k && j != i ==> !contains((#[trigger] slots@[j]).role, left) && !contains(
                    slots@[j].role,
                    right,
                ),
        decreases slots.len() - k,
    {
        if k != i && (member(slots[k].role, left) || member(slots[k].role, right)) {
            return false;
        }
        k += 1;
    }
    true
}

pub open spec fn layout(slots: Seq<Slot>) -> bool {
    forall|i: int| 0 <= i < slots.len() ==> #[trigger] valid(slots, i)
}

pub(super) fn check(slots: &Vec<Slot>) -> (res: Result<(), Issue>)
    ensures
        res is Ok ==> layout(slots@),
{
    let mut i = 0usize;
    while i < slots.len()
        invariant
            i <= slots@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] valid(slots@, j),
        decreases slots.len() - i,
    {
        if !check_view(slots, i) {
            return Err(Issue::InvalidSlot { slot: i });
        }
        i += 1;
    }
    Ok(())
}

proof fn length(a: Axis, b: Axis, env: shape::Env)
    requires
        twice(a, b),
    ensures
        shape::value(b, env) == 2 * shape::value(a, env),
{
    if let (Axis::Rows { dim, width }, Axis::Rows { dim: _, width: m }) = (a, b) {
        let d = env(dim as u32);
        assert(d * m == 2 * (d * width)) by (nonlinear_arith)
            requires
                m == width + width,
        ;
    }
}

/// The right subrange begins at the exclusive end of the left and
/// finishes at the exclusive end of the joined vector at every shape.
pub proof fn split(slots: Seq<Slot>, i: int, env: shape::Env, left: usize, right: usize)
    requires
        layout(slots),
        0 <= i < slots.len(),
        slots[i].role == (Role::Concat { left, right }),
    ensures
        shape::value(slots[left as int].shape@[0], env) == shape::value(
            slots[right as int].shape@[0],
            env,
        ),
        shape::value(slots[left as int].shape@[0], env) + shape::value(
            slots[right as int].shape@[0],
            env,
        ) == shape::value(slots[i].shape@[0], env),
{
    assert(valid(slots, i));
    length(slots[left as int].shape@[0], slots[i].shape@[0], env);
    length(slots[right as int].shape@[0], slots[i].shape@[0], env);
}

} // verus!
