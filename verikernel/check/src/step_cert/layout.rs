//! Physical layout of paged FP32 state. The engine applies a plane's base
//! offset, while the graph supplies the page index times the frame stride.
use super::*;
use vstd::prelude::*;

verus! {

pub struct Layout {
    offsets: Vec<u64>,
    stride: u64,
}

pub open spec fn bytes(s: &Slot) -> int {
    if s.role is Paged {
        s.shape@[0]->Fixed_0 * 4
    } else {
        0
    }
}

pub open spec fn align(n: int, k: int) -> int {
    ((n + k - 1) / k) * k
}

pub open spec fn prefix(slots: Seq<Slot>, n: int) -> int
    decreases
            if n <= 0 {
                0int
            } else {
                n
            },
{
    if n <= 0 {
        0
    } else {
        prefix(slots, n - 1) + align(bytes(&slots[n - 1]), 128)
    }
}

pub open spec fn stride(slots: Seq<Slot>) -> int {
    align(prefix(slots, slots.len() as int), 4096)
}

pub open spec fn fits(slots: Seq<Slot>, i: int) -> bool {
    let r = slots[i].role;
    r is Paged ==> stride(slots) * r->Paged_capacity <= u64::MAX
}

impl Layout {
    pub closed spec fn describes(&self, slots: Seq<Slot>) -> bool {
        &&& self.stride == stride(slots)
        &&& self.offsets@.len() == slots.len()
        &&& forall|i: int|
            0 <= i < slots.len() ==> {
                &&& #[trigger] self.offsets@[i] == prefix(slots, i)
                &&& fits(slots, i)
            }
    }

    pub proof fn capacity(&self, slots: Seq<Slot>, i: int)
        requires
            self.describes(slots),
            0 <= i < slots.len(),
        ensures
            fits(slots, i),
    {
        assert(self.offsets@[i] == prefix(slots, i));
    }

    pub fn frame_bytes(&self) -> (n: u64)
        ensures
            forall|slots: Seq<Slot>| #[trigger] self.describes(slots) ==> n == stride(slots),
    {
        self.stride
    }

    pub fn plane_offsets(&self) -> (offsets: &[u64])
        ensures
            forall|slots: Seq<Slot>| #[trigger]
                self.describes(slots) ==> offsets@.len() == slots.len() && forall|i: int|
                    0 <= i < slots.len() ==> #[trigger] offsets@[i] == prefix(slots, i),
    {
        self.offsets.as_slice()
    }

    /// The SDK already accounts for the plane offset on its state pointer.
    pub fn page_offset(&self, index: u32) -> (off: Option<u64>)
        ensures
            forall|slots: Seq<Slot>| #[trigger]
                self.describes(slots) ==> {
                    &&& off is Some <==> index * stride(slots) <= u64::MAX
                    &&& off is Some ==> off->Some_0 == index * stride(slots)
                },
    {
        (index as u64).checked_mul(self.stride)
    }
}

fn padding(s: &Slot) -> (n: Option<u64>)
    ensures
        n is Some ==> n->Some_0 == align(bytes(s), 128),
{
    if !matches!(s.role,Role::Paged{..}) {
        return Some(0);
    }
    if s.shape.len() != 1 {
        return None;
    }
    let Axis::Fixed(words) = s.shape[0] else { return None };
    if words == 0 || words > (u64::MAX - 127) / 4 {
        return None;
    }
    Some(((words * 4 + 127) / 128) * 128)
}

pub(super) fn build(slots: &Vec<Slot>) -> (res: Result<Layout, Issue>)
    ensures
        res is Ok ==> res->Ok_0.describes(slots@),
{
    let mut offsets = Vec::new();
    let mut size = 0u64;
    let mut i = 0usize;
    while i < slots.len()
        invariant
            i == offsets@.len() <= slots@.len(),
            size == prefix(slots@, i as int),
            forall|k: int| 0 <= k < i ==> #[trigger] offsets@[k] == prefix(slots@, k),
        decreases slots.len() - i,
    {
        let Some(n) = padding(&slots[i]) else { return Err(Issue::Frame { slot: i }) };
        let Some(next) = size.checked_add(n) else { return Err(Issue::Frame { slot: i }) };
        offsets.push(size);
        size = next;
        i += 1;
    }
    let Some(total) = size.checked_add(4095) else { return Err(Issue::Frame { slot: i }) };
    let Some(length) = (total / 4096).checked_mul(4096) else { return Err(Issue::Frame { slot: i })
    };
    assert(length == stride(slots@));
    let mut j = 0usize;
    while j < slots.len()
        invariant
            length == stride(slots@),
            j <= slots@.len(),
            forall|k: int| 0 <= k < j ==> #[trigger] fits(slots@, k),
        decreases slots.len() - j,
    {
        if let Role::Paged { capacity } = slots[j].role {
            if length.checked_mul(capacity as u64).is_none() {
                return Err(Issue::Frame { slot: j });
            }
        }
        assert(fits(slots@, j as int));
        j += 1;
    }
    Ok(Layout { offsets, stride: length })
}

} // verus!
