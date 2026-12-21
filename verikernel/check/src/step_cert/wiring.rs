//! Definite initialization, ownership and page permissions in launch order.
use super::*;
use vstd::prelude::*;

verus! {

pub open spec fn writes(b: Binding, slot: usize, page: Option<u32>) -> bool {
    b.slot == slot && b.page == page && b.access != Access::In
}

pub open spec fn produces(stage: &Stage, slot: usize, page: Option<u32>) -> bool {
    exists|i: int|
        0 <= i < stage.bindings@.len() && writes(#[trigger] stage.bindings@[i], slot, page)
}

pub open spec fn produced(step: &Step, n: int, slot: usize, page: Option<u32>) -> bool {
    exists|i: int| 0 <= i < n && #[trigger] produces(&step.stages@[i], slot, page)
}

fn was_written(step: &Step, n: usize, slot: usize, page: Option<u32>) -> (yes: bool)
    requires
        n <= step.stages@.len(),
    ensures
        yes == produced(step, n as int, slot, page),
{
    let mut i = 0usize;
    while i < n
        invariant
            i <= n <= step.stages@.len(),
            !produced(step, i as int, slot, page),
        decreases n - i,
    {
        let args = &step.stages[i].bindings;
        let mut j = 0usize;
        while j < args.len()
            invariant
                i < n <= step.stages@.len(),
                args == &step.stages@[i as int].bindings,
                j <= args@.len(),
                forall|k: int| 0 <= k < j ==> !writes(#[trigger] args@[k], slot, page),
            decreases args.len() - j,
        {
            let b = args[j];
            if b.slot == slot && b.page == page && !matches!(b.access, Access::In) {
                assert(produces(&step.stages@[i as int], slot, page));
                return true;
            }
            j += 1;
        }
        assert(!produces(&step.stages@[i as int], slot, page));
        i += 1;
    }
    false
}

fn listed(pages: &Vec<Page>, n: usize, p: Page) -> (yes: bool)
    requires
        n <= pages@.len(),
    ensures
        yes == (exists|i: int| 0 <= i < n && #[trigger] pages@[i] == p),
{
    let mut i = 0;
    while i < n
        invariant
            i <= n <= pages@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] pages@[j] != p,
        decreases n - i,
    {
        if pages[i].slot == p.slot && pages[i].index == p.index {
            return true;
        }
        i += 1;
    }
    false
}

pub open spec fn allowed(step: &Step, pos: int, b: Binding) -> bool {
    &&& b.slot < step.slots@.len()
    &&& match step.slots@[b.slot as int].role {
        Role::Input => b.access == Access::In && b.page is None,
        Role::Output => b.access == Access::Out && b.page is None && !produced(
            step,
            pos,
            b.slot,
            None,
        ),
        Role::Scratch => b.page is None && (b.access == Access::Out || (b.access == Access::In
            && produced(step, pos, b.slot, None))),
        Role::Concat { left, right } => b.page is None && b.access == Access::In && produced(
            step,
            pos,
            left,
            None,
        ) && produced(step, pos, right, None),
        Role::Paged { capacity } => match b.page {
            Some(index) => {
                &&& index < capacity
                &&& b.access == Access::In || (b.access == Access::InOut && step.writes@.contains(
                    Page { slot: b.slot, index },
                ))
            },
            None => false,
        },
    }
}

fn permission(step: &Step, pos: usize, b: Binding) -> (res: Result<(), Issue>)
    requires
        pos < step.stages@.len(),
    ensures
        res is Ok ==> allowed(step, pos as int, b),
{
    let slot = b.slot;
    if slot >= step.slots.len() {
        return Err(Issue::InvalidSlot { slot });
    }
    if let Role::Paged { capacity } = step.slots[slot].role {
        let Some(index) = b.page else { return Err(Issue::Frame { slot }) };
        if index >= capacity || matches!(b.access, Access::Out) {
            return Err(Issue::Frame { slot });
        }
        let p = Page { slot, index };
        if matches!(b.access, Access::InOut) && !listed(&step.writes, step.writes.len(), p) {
            return Err(Issue::Frame { slot });
        }
        return Ok(());
    }
    if b.page.is_some() {
        return Err(Issue::Frame { slot });
    }
    match (step.slots[slot].role, b.access) {
        (Role::Input, Access::In) | (Role::Scratch, Access::Out) => Ok(()),
        (Role::Scratch, Access::In) => {
            if was_written(step, pos, slot, None) {
                Ok(())
            } else {
                Err(Issue::Uninitialized { slot })
            }
        },
        (Role::Concat { left, right }, Access::In) => {
            if !was_written(step, pos, left, None) || !was_written(step, pos, right, None) {
                return Err(Issue::Uninitialized { slot });
            }
            Ok(())
        },
        (Role::Output, Access::Out) => {
            if was_written(step, pos, slot, None) {
                Err(Issue::Access { slot })
            } else {
                Ok(())
            }
        },
        _ => Err(Issue::Access { slot }),
    }
}

pub open spec fn ready(step: &Step, pos: int) -> bool {
    let args = step.stages@[pos].bindings@;
    &&& forall|i: int| 0 <= i < args.len() ==> allowed(step, pos, #[trigger] args[i])
    &&& forall|i: int, j: int|
        0 <= j < i < args.len() ==> views::separate(
            step.slots@,
            (#[trigger] args[i]).slot,
            (#[trigger] args[j]).slot,
        )
}

pub(super) fn check_stage(step: &Step, pos: usize) -> (res: Result<(), Issue>)
    requires
        pos < step.stages@.len(),
    ensures
        res is Ok ==> ready(step, pos as int),
{
    let args = &step.stages[pos].bindings;
    let mut i = 0usize;
    while i < args.len()
        invariant
            pos < step.stages@.len(),
            args == &step.stages@[pos as int].bindings,
            i <= args@.len(),
            forall|k: int| 0 <= k < i ==> allowed(step, pos as int, #[trigger] args@[k]),
            forall|k: int, j: int|
                0 <= j < k < i ==> views::separate(
                    step.slots@,
                    (#[trigger] args@[k]).slot,
                    (#[trigger] args@[j]).slot,
                ),
        decreases args.len() - i,
    {
        let b = args[i];
        permission(step, pos, b)?;
        let mut j = 0usize;
        while j < i
            invariant
                j <= i < args@.len(),
                forall|k: int|
                    0 <= k < j ==> views::separate(step.slots@, b.slot, (#[trigger] args@[k]).slot),
            decreases i - j,
        {
            if !views::disjoint(&step.slots, b.slot, args[j].slot) {
                return Err(Issue::Aliased { slot: b.slot });
            }
            j += 1;
        }
        i += 1;
    }
    Ok(())
}

pub open spec fn complete(step: &Step) -> bool {
    let n = step.stages@.len() as int;
    &&& forall|slot: usize|
        slot < step.slots@.len() && (#[trigger] step.slots@[slot as int]).role == Role::Output
            ==> produced(step, n, slot, None)
    &&& forall|i: int|
        0 <= i < step.writes@.len() ==> {
            let p = #[trigger] step.writes@[i];
            produced(step, n, p.slot, Some(p.index))
        }
}

pub(super) fn check_outputs(step: &Step) -> (res: Result<(), Issue>)
    ensures
        res is Ok ==> complete(step),
{
    let n = step.stages.len();
    let mut i = 0usize;
    while i < step.writes.len()
        invariant
            n == step.stages@.len(),
            i <= step.writes@.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let p = #[trigger] step.writes@[j];
                    produced(step, n as int, p.slot, Some(p.index))
                },
        decreases step.writes.len() - i,
    {
        let p = step.writes[i];
        if listed(&step.writes, i, p) || !was_written(step, n, p.slot, Some(p.index)) {
            return Err(Issue::Frame { slot: p.slot });
        }
        i += 1;
    }
    let mut k = 0usize;
    while k < step.slots.len()
        invariant
            n == step.stages@.len(),
            k <= step.slots@.len(),
            forall|slot: usize|
                slot < k && (#[trigger] step.slots@[slot as int]).role == Role::Output ==> produced(
                    step,
                    n as int,
                    slot,
                    None,
                ),
        decreases step.slots.len() - k,
    {
        if matches!(step.slots[k].role, Role::Output) && !was_written(step, n, k, None) {
            return Err(Issue::OutputMissing { slot: k });
        }
        k += 1;
    }
    Ok(())
}

} // verus!
