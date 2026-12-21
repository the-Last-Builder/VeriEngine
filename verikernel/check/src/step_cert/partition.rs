//! A compact column split and its row reduction. Each rank reads one
//! consecutive vector and reduces to a single F32 contribution.
use super::*;
use vstd::prelude::*;

verus! {

pub open spec fn start(r: &Reduction, rank: int) -> int {
    rank * r.width
}

pub open spec fn index(r: &Reduction, rank: int, offset: int) -> int {
    start(r, rank) + offset
}

pub open spec fn cost(r: &Reduction, n: int) -> int {
    n * r.local_error + (n - 1) * r.add_error
}

pub open spec fn exact(r: &Reduction) -> bool {
    &&& 0 < r.width <= i64::MAX
    &&& 0 < r.world_size == r.ends@.len()
    &&& forall|i: int| 0 <= i < r.ends@.len() ==> #[trigger] r.ends@[i] == start(r, i + 1)
    &&& cost(r, r.world_size as int) <= r.total_error
}

pub open spec fn vector(s: &Slot, n: int) -> bool {
    &&& s.dtype == Storage::F32
    &&& !(s.role is Paged)
    &&& s.shape@.len() == 1
    &&& s.shape@[0] is Fixed
    &&& s.shape@[0]->Fixed_0 == n
}

fn matches_vector(s: &Slot, n: u64) -> (ok: bool)
    ensures
        ok ==> vector(s, n as int),
{
    matches!(s.dtype, Storage::F32) && !matches!(s.role, Role::Paged { .. }) && s.shape.len() == 1
        && matches!(s.shape[0], Axis::Fixed(m) if n == m)
}

pub open spec fn valid(step: &Step, st: &Stage) -> bool {
    match &st.reduction {
        None => true,
        Some(r) => {
            let a = st.bindings@;
            &&& exact(r)
            &&& a.len() == 2
            &&& a[0].access == Access::In
            &&& a[1].access == Access::Out
            &&& a[0].slot < step.slots@.len()
            &&& a[1].slot < step.slots@.len()
            &&& vector(&step.slots@[a[0].slot as int], start(r, r.world_size as int))
            &&& vector(&step.slots@[a[1].slot as int], 1)
        },
    }
}

fn check_ends(r: &Reduction) -> (res: Result<u64, Issue>)
    ensures
        res is Ok ==> exact(r) && res->Ok_0 == start(r, r.world_size as int),
{
    let n = r.world_size as u64;
    if r.width == 0 || r.width > i64::MAX as u64 || n == 0 || r.ends.len() != n as usize {
        return Err(Issue::ShardPartition);
    }
    let mut i = 0usize;
    let mut end = 0u64;
    while i < r.ends.len()
        invariant
            i <= r.ends@.len() == n,
            end == start(r, i as int),
            forall|j: int| 0 <= j < i ==> #[trigger] r.ends@[j] == start(r, j + 1),
        decreases r.ends.len() - i,
    {
        let Some(next) = end.checked_add(r.width) else { return Err(Issue::ShardPartition) };
        if r.ends[i] != next {
            return Err(Issue::ShardPartition);
        }
        assert(next == start(r, i + 1)) by (nonlinear_arith)
            requires
                next == i * r.width + r.width,
        ;
        end = next;
        i += 1;
    }
    let Some(partials) = n.checked_mul(r.local_error) else { return Err(Issue::ErrorBudget) };
    let Some(adds) = (n - 1).checked_mul(r.add_error) else { return Err(Issue::ErrorBudget) };
    let Some(total) = partials.checked_add(adds) else { return Err(Issue::ErrorBudget) };
    if total > r.total_error {
        return Err(Issue::ErrorBudget);
    }
    Ok(end)
}

pub(super) fn check(step: &Step, st: &Stage) -> (res: Result<(), Issue>)
    ensures
        res is Ok ==> valid(step, st),
{
    let Some(r) = &st.reduction else { return Ok(()) };
    let end = check_ends(r)?;
    let args = &st.bindings;
    if args.len() != 2 || !matches!(args[0].access, Access::In)
        || !matches!(args[1].access, Access::Out) || args[0].slot >= step.slots.len()
        || args[1].slot >= step.slots.len() || !matches_vector(&step.slots[args[0].slot], end)
        || !matches_vector(&step.slots[args[1].slot], 1) {
        return Err(Issue::ShardPartition);
    }
    Ok(())
}

pub proof fn advance(r: &Reduction, rank: int)
    ensures
        start(r, rank + 1) == start(r, rank) + r.width,
{
    assert((rank + 1) * r.width == rank * r.width + r.width) by (nonlinear_arith);
}

/// Every global column has exactly one (rank, local column) coordinate.
pub proof fn column(r: &Reduction, j: int) -> (p: (int, int))
    requires
        exact(r),
        0 <= j < start(r, r.world_size as int),
    ensures
        0 <= p.0 < r.world_size,
        0 <= p.1 < r.width,
        start(r, p.0) + p.1 == j,
        forall|a: int, b: int|
            0 <= b < r.width && #[trigger] index(r, a, b) == j ==> a == p.0 && b == p.1,
{
    let d = r.width as int;
    let p = (j / d, j % d);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(j, d);
    vstd::arithmetic::div_mod::lemma_mod_bound(j, d);
    assert(p.0 < r.world_size) by (nonlinear_arith)
        requires
            0 < d,
            j == d * p.0 + p.1,
            0 <= p.1,
            j < r.world_size * d,
    ;
    assert forall|a: int, b: int| 0 <= b < r.width && #[trigger] index(r, a, b) == j implies a
        == p.0 && b == p.1 by {
        assert(a * d == d * a) by (nonlinear_arith);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(j, d, a, b);
    };
    p
}

} // verus!
