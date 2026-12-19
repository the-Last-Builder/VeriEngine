//! One logical cell per successful store, in program order. Loads leave no
//! runtime entry; the proof relates both kinds of access to the event trace.
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, Extent, OpSpec, Storage};
use vstd::prelude::*;

verus! {

pub fn empty() -> (writes: Vec<Cell>)
    ensures
        writes@ == Seq::<Cell>::empty(),
{
    Vec::new()
}

pub(super) fn contains(writes: &Vec<Cell>, cell: Cell) -> (found: bool)
    ensures
        found == writes@.contains(cell),
{
    let mut i = 0;
    while i < writes.len()
        invariant
            i <= writes.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] writes@[j] != cell,
        decreases writes.len() - i,
    {
        let c = writes[i];
        if c.buffer == cell.buffer && c.index == cell.index {
            return true;
        }
        i += 1;
    }
    false
}

fn supported(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> static_vectors(s) && effects_well_formed(s),
{
    let n = s.domain.buffers.len();
    let e = &s.effects;
    if e.access.len() != n || e.null_slot_protected.len() != n
        || matches!(vector_domain(s), VectorDomain::Unsupported) {
        return false;
    }
    let mut b = 0;
    while b < n
        invariant
            static_vectors(s),
            e == &s.effects,
            b <= n == s.domain.buffers.len() == e.access.len() == e.null_slot_protected.len(),
            forall|j: int|
                0 <= j < b && #[trigger] e.null_slot_protected@[j] ==> e.access@[j]
                    == Access::InOut,
        decreases n - b,
    {
        if e.null_slot_protected[b] && !matches!(e.access[b], Access::InOut) {
            return false;
        }
        b += 1;
    }
    true
}

pub open spec fn declared(s: &OpSpec, c: Cell) -> bool {
    &&& static_vectors(s)
    &&& c.buffer < s.domain.buffers@.len()
    &&& c.index < vector_len(s, c.buffer as int)
}

// Old tensors have a sentinel outside their shape. A constant witness input
// may be substituted only at a declared coordinate.
pub(super) fn in_vector(s: &OpSpec, c: Cell) -> (ok: bool)
    ensures
        static_vectors(s) && ok ==> declared(s, c),
{
    let b = c.buffer as usize;
    if b >= s.domain.buffers.len() {
        return false;
    }
    let shape = &s.domain.buffers[b].shape;
    shape.len() == 1 && matches!(&shape[0], Extent::Const { val } if (c.index as u64) < *val)
}

pub open spec fn required(s: &OpSpec, c: Cell) -> bool {
    declared(s, c) && !protected_location(s, c.buffer as int, seq![c.index as int])
}

pub open spec fn recorded(
    s: &OpSpec,
    before: Seq<Cell>,
    cell: Cell,
    is_write: bool,
    after: Seq<Cell>,
) -> bool {
    &&& declared(s, cell)
    &&& if is_write {
        &&& required(s, cell)
        &&& !before.contains(cell)
        &&& after == before.push(cell)
    } else {
        readable_buffer(s, cell.buffer as int) && after == before
    }
}

/// Reject unsupported declarations, prohibited accesses and repeated stores
/// without changing the ledger. Permission does not establish initialization.
pub fn record(s: &OpSpec, writes: &mut Vec<Cell>, cell: Cell, is_write: bool) -> (ok: bool)
    ensures
        ok ==> recorded(s, old(writes)@, cell, is_write, final(writes)@),
        !ok ==> final(writes)@ == old(writes)@,
{
    let b = cell.buffer as usize;
    if b >= s.domain.buffers.len() || !supported(s) {
        return false;
    }
    proof {
        assert(vector_buffer(&s.domain.buffers@[b as int]));
    }
    let Extent::Const { val } = &s.domain.buffers[b].shape[0] else {
        return false;
    };
    if cell.index as u64 >= *val {
        return false;
    }
    let access = s.effects.access[b];
    if !is_write {
        matches!(access, Access::In | Access::InOut)
    } else if matches!(access, Access::In) || (cell.index == 0 && s.effects.null_slot_protected[b])
        || contains(writes, cell) {
        false
    } else {
        writes.push(cell);
        true
    }
}

pub open spec fn covered(s: &OpSpec, writes: Seq<Cell>) -> bool {
    &&& static_vectors(s)
    &&& forall|c: Cell| required(s, c) ==> #[trigger] writes.contains(c)
}

fn range_present(writes: &Vec<Cell>, buffer: u32, start: u64, end: u64) -> (res: Result<(), Cell>)
    requires
        start <= end <= 4294967296,
    ensures
        res is Err ==> {
            let c = res->Err_0;
            &&& c.buffer == buffer && start <= c.index < end
            &&& !writes@.contains(c)
        },
        res is Ok ==> forall|c: Cell|
            c.buffer == buffer && start <= c.index < end ==> #[trigger] writes@.contains(c),
{
    let mut i = start;
    while i < end
        invariant
            start <= i <= end <= 4294967296,
            forall|c: Cell|
                c.buffer == buffer && start <= c.index < i ==> #[trigger] writes@.contains(c),
        decreases end - i,
    {
        let cell = Cell { buffer, index: i as u32 };
        if !contains(writes, cell) {
            return Err(cell);
        }
        i += 1;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gap {
    Missing(Cell),
    Inconsistent,
}

/// Search at most one coordinate past the remaining number of stores, even
/// when an output declares 2^32 cells. A missing address is not a verdict.
pub fn complete(s: &OpSpec, writes: &Vec<Cell>) -> (res: Result<(), Gap>)
    ensures
        res is Ok ==> covered(s, writes@),
        res matches Err(Gap::Missing(c)) ==> required(s, c) && !writes@.contains(c),
{
    if !supported(s) {
        return Err(Gap::Inconsistent);
    }
    let mut remaining = writes.len() as u64;
    let mut b = 0;
    while b < s.domain.buffers.len()
        invariant
            static_vectors(s),
            effects_well_formed(s),
            b <= s.domain.buffers.len(),
            forall|c: Cell| c.buffer < b && required(s, c) ==> #[trigger] writes@.contains(c),
        decreases s.domain.buffers.len() - b,
    {
        if !matches!(s.effects.access[b], Access::In) {
            proof {
                assert(vector_buffer(&s.domain.buffers@[b as int]));
            }
            let Extent::Const { val } = &s.domain.buffers[b].shape[0] else {
                return Err(Gap::Inconsistent);
            };
            let start = if s.effects.null_slot_protected[b] {
                1u64
            } else {
                0u64
            };
            let count = *val - start;
            let end = if count > remaining {
                start + remaining + 1
            } else {
                *val
            };
            if let Err(cell) = range_present(writes, b as u32, start, end) {
                return Err(Gap::Missing(cell));
            }
            if count > remaining {
                return Err(Gap::Inconsistent);
            }
            remaining -= count;
        }
        b += 1;
    }
    if remaining == 0 {
        Ok(())
    } else {
        Err(Gap::Inconsistent)
    }
}

pub open spec fn written(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    c: Cell,
) -> bool {
    exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && cells::event_at(
            s,
            inp,
            ctx,
            events[i],
            c.buffer,
            seq![c.index as int],
        )
}

pub open spec fn tracking(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    writes: Seq<Cell>,
) -> bool {
    &&& cells::accesses_allowed(s, inp, ctx, events)
    &&& writes.no_duplicates()
    &&& forall|c: Cell| #[trigger] writes.contains(c) <==> written(s, inp, ctx, events, c)
    &&& forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write && #[trigger] events[j].is_write
            ==> events[i].addr != events[j].addr
}

pub proof fn lemma_empty(s: &OpSpec, inp: &InputState, ctx: ThreadContext)
    ensures
        tracking(s, inp, ctx, Seq::empty(), Seq::empty()),
{
}

proof fn lemma_push_permissions(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    e: MemoryEvent,
    cell: Cell,
)
    requires
        cells::accesses_allowed(s, inp, ctx, events),
        cells::permitted_at(s, inp, ctx, e, cell.buffer, seq![cell.index as int]),
    ensures
        cells::accesses_allowed(s, inp, ctx, events.push(e)),
{
    hide(cells::permitted_at);
    let next = events.push(e);
    let allowed = |ev: MemoryEvent|
        exists|b: u32, p: Shape| cells::permitted_at(s, inp, ctx, ev, b, p);
    assert forall|i: int| 0 <= i < next.len() implies allowed(#[trigger] next[i]) by {
        if i < events.len() {
            assert(next[i] == events[i]);
        } else {
            assert(next[i] == e);
        }
    }
}

proof fn lemma_push_written(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    e: MemoryEvent,
    c: Cell,
)
    ensures
        written(s, inp, ctx, events.push(e), c) <==> written(s, inp, ctx, events, c) || (e.is_write
            && cells::event_at(s, inp, ctx, e, c.buffer, seq![c.index as int])),
{
    hide(cells::event_at);
    let next = events.push(e);
    let store = |ev: MemoryEvent|
        ev.is_write && cells::event_at(s, inp, ctx, ev, c.buffer, seq![c.index as int]);
    if written(s, inp, ctx, next, c) {
        let i = choose|i: int| 0 <= i < next.len() && store(#[trigger] next[i]);
        if i < events.len() {
            assert(next[i] == events[i]);
        } else {
            assert(next[i] == e);
        }
    }
    if written(s, inp, ctx, events, c) {
        let i = choose|i: int| 0 <= i < events.len() && store(#[trigger] events[i]);
        assert(next[i] == events[i]);
    }
    assert(next[events.len() as int] == e);
}

/// Equal starting addresses alone do not imply equal widths. A permitted
/// store has a nonempty span, so its first byte determines its owner.
pub(super) proof fn lemma_store_owner(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    i: int,
    c: Cell,
)
    requires
        cells::binding(s, inp, params, ctx, mem),
        cells::accesses_allowed(s, inp, ctx, events),
        0 <= i < events.len(),
        events[i].is_write,
        f32_cell(s, inp, c.buffer, seq![c.index as int]),
        events[i].addr == element::at(s, ctx, c.buffer, seq![c.index as int]),
    ensures
        written(s, inp, ctx, events, c),
{
    hide(cells::binding);
    hide(element::at);
    let p = seq![c.index as int];
    let (b, q) = choose|b: u32, q: Shape| cells::permitted_at(s, inp, ctx, events[i], b, q);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        mem,
        b,
        q,
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        mem,
        c.buffer,
        p,
    );
    crate::model_proofs::effects_ownership::ownership::lemma_unique_owner(
        s,
        inp,
        params,
        ctx,
        mem,
        b,
        q,
        c.buffer,
        p,
        events[i].addr,
    );
}

/// The binding refers to the initial image, never the current memory. The
/// caller establishes address, transfer width and direction from the step.
pub proof fn lemma_extend(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    before: Seq<Cell>,
    cell: Cell,
    e: MemoryEvent,
    after: Seq<Cell>,
)
    requires
        cells::binding(s, inp, params, ctx, mem),
        tracking(s, inp, ctx, events, before),
        recorded(s, before, cell, e.is_write, after),
        e.width == element::width(buffer_dtype_at(s, cell.buffer as int)),
        e.addr == element::at(s, ctx, cell.buffer, seq![cell.index as int]),
    ensures
        tracking(s, inp, ctx, events.push(e), after),
{
    hide(cells::binding);
    hide(element::at);
    hide(cells::accesses_allowed);
    let b = cell.buffer;
    let p = seq![cell.index as int];
    lemma_vector_index(s, inp, b as int, cell.index as int);
    assert(cells::permitted_at(s, inp, ctx, e, b, p));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        mem,
        b,
        p,
    );
    lemma_push_permissions(s, inp, ctx, events, e, cell);
    let next = events.push(e);
    assert forall|c: Cell| #[trigger] after.contains(c) <==> written(s, inp, ctx, next, c) by {
        lemma_push_written(s, inp, ctx, events, e, c);
        let q = seq![c.index as int];
        if cells::event_at(s, inp, ctx, e, c.buffer, q) {
            crate::model_proofs::effects_ownership::ownership::lemma_unique_owner(
                s,
                inp,
                params,
                ctx,
                mem,
                b,
                p,
                c.buffer,
                q,
                e.addr,
            );
            assert(p[0] == q[0]);
            assert(c == cell);
        }
        if e.is_write {
            assert(after[before.len() as int] == cell);
            if before.contains(c) {
                let i = choose|i: int| 0 <= i < before.len() && #[trigger] before[i] == c;
                assert(after[i] == c);
            }
            if after.contains(c) && c != cell {
                let i = choose|i: int| 0 <= i < after.len() && #[trigger] after[i] == c;
                assert(before[i] == c);
            }
        }
        assert(after.contains(c) == (before.contains(c) || (e.is_write && c == cell)));
    }
    assert forall|i: int, j: int|
        0 <= i < j < next.len() && #[trigger] next[i].is_write
            && #[trigger] next[j].is_write implies next[i].addr != next[j].addr by {
        assert(next[i] == events[i]);
        if j < events.len() {
            assert(next[j] == events[j]);
        } else {
            assert(next[j] == e);
            assert(!before.contains(cell));
            if events[i].addr == e.addr {
                lemma_store_owner(s, inp, params, ctx, mem, events, i, cell);
            }
        }
    }
}

/// Convert a required tensor coordinate to the exact cell in the ledger.
pub proof fn lemma_required(s: &OpSpec, inp: &InputState, writes: Seq<Cell>, b: u32, p: Shape)
    requires
        covered(s, writes),
        f32_cell(s, inp, b, p),
        !protected_location(s, b as int, p),
    ensures
        p == seq![p[0]],
        0 <= p[0] <= u32::MAX,
        writes.contains(Cell { buffer: b, index: p[0] as u32 }),
{
    lemma_vector_shape(s, inp, b as int);
    assert(0 <= p[0] < vector_len(s, b as int));
    assert(p =~= seq![p[0]]);
    assert(required(s, Cell { buffer: b, index: p[0] as u32 }));
}

pub proof fn lemma_complete(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    writes: Seq<Cell>,
)
    requires
        tracking(s, inp, ctx, events, writes),
        covered(s, writes),
    ensures
        cells::store_coverage(s, inp, ctx, events),
{
    hide(cells::accesses_allowed);
    hide(cells::event_at);
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && cells::event_at(
            s,
            inp,
            ctx,
            events[i],
            b,
            p,
        ) by {
        lemma_required(s, inp, writes, b, p);
        assert(written(s, inp, ctx, events, Cell { buffer: b, index: p[0] as u32 }));
    }
}

/// An over-wide store touching both halfwords counts for neither, even at
/// the correct base. Two occurrences of the same store cannot count as one.
proof fn adjacent_halfwords(s: &OpSpec, inp: &InputState, ctx: ThreadContext)
    requires
        buffer_dtype_at(s, 0) == Storage::Bf16,
        f32_cell(s, inp, 0, seq![0int]),
        f32_cell(s, inp, 0, seq![1int]),
        ctx.params_u64.dom().contains(0),
{
    hide(buffer_shape);
    let left = Cell { buffer: 0, index: 0 };
    let right = Cell { buffer: 0, index: 1 };
    let a = ctx.params_u64[0] as int;
    let e = MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: true,
        addr: a,
        width: 2,
        bytes: seq![0int, 0int],
    };
    let f = MemoryEvent { addr: a + 2, ..e };
    let wide = MemoryEvent { width: 4, bytes: seq![0int, 0int, 0int, 0int], ..e };
    let zero = MemoryEvent { width: 0, bytes: Seq::empty(), ..e };
    let empty = Seq::<MemoryEvent>::empty();
    lemma_push_written(s, inp, ctx, empty, e, left);
    lemma_push_written(s, inp, ctx, empty, e, right);
    lemma_push_written(s, inp, ctx, empty, f, right);
    lemma_push_written(s, inp, ctx, empty, wide, left);
    lemma_push_written(s, inp, ctx, empty, wide, right);
    lemma_push_written(s, inp, ctx, empty, zero, left);
    assert(written(s, inp, ctx, empty.push(e), left));
    assert(!written(s, inp, ctx, empty.push(e), right));
    assert(written(s, inp, ctx, empty.push(f), right));
    assert(!written(s, inp, ctx, empty.push(wide), left));
    assert(!written(s, inp, ctx, empty.push(wide), right));
    assert(!written(s, inp, ctx, empty.push(zero), left));
    let twice = seq![e, e];
    assert(twice[0].is_write && twice[1].is_write);
    assert(!tracking(s, inp, ctx, twice, seq![left]));
}

/// A protected store is still a write, even when every byte is unchanged.
proof fn protected_rewrite(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    c: Cell,
    writes: Seq<Cell>,
)
    requires
        cells::binding(s, inp, params, ctx, mem),
        f32_cell(s, inp, c.buffer, seq![c.index as int]),
        readable_buffer(s, c.buffer as int),
        protected_location(s, c.buffer as int, seq![c.index as int]),
{
    hide(cells::binding);
    let b = c.buffer;
    let p = seq![c.index as int];
    let a = element::at(s, ctx, b, p);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        params,
        ctx,
        mem,
        b,
        p,
    );
    let d = buffer_dtype_at(s, b as int);
    let e = MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: true,
        addr: a,
        width: element::width(d),
        bytes: element::bytes(d, old_bits(inp, b as int, p)),
    };
    let events = seq![e];
    assert(events[0].is_write);
    assert(written(s, inp, ctx, events, c));
    assert(!tracking(s, inp, ctx, events, writes)) by {
        if tracking(s, inp, ctx, events, writes) {
            crate::model_proofs::effects_ownership::ownership::lemma_access_byte(
                s,
                inp,
                params,
                ctx,
                mem,
                events,
                0,
                b,
                p,
                a,
            );
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::opspec::{BufferDecl, Domain, Effects, Math, Mode, Numerics, Storage};

    fn spec() -> OpSpec {
        OpSpec {
            domain: Domain {
                buffers: [1u64 << 32, 2, 3]
                    .into_iter()
                    .map(|val| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
            },
            effects: Effects {
                access: vec![Access::In, Access::Out, Access::InOut],
                null_slot_protected: vec![false, false, true],
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![],
            },
        }
    }

    fn cell(buffer: u32, index: u32) -> Cell {
        Cell { buffer, index }
    }

    #[test]
    fn reads_writes_and_protected_state() {
        let s = spec();
        let mut w = empty();
        assert!(record(&s, &mut w, cell(0, u32::MAX), false));
        assert!(!record(&s, &mut w, cell(0, 0), true));
        assert!(!record(&s, &mut w, cell(1, 1), false));
        assert!(record(&s, &mut w, cell(2, 0), false));
        assert!(!record(&s, &mut w, cell(2, 0), true));
        assert!(!record(&s, &mut w, cell(2, 3), false));
        assert!(!record(&s, &mut w, cell(1, 2), true));
        assert!(!record(&s, &mut w, cell(3, 0), true));
        assert!(w.is_empty());
    }

    #[test]
    fn independent_outputs_in_store_order() {
        let s = spec();
        let mut w = empty();
        for c in [cell(2, 2), cell(1, 1), cell(1, 0)] {
            assert!(record(&s, &mut w, c, true));
        }
        assert!(record(&s, &mut w, cell(2, 2), false));
        assert!(!record(&s, &mut w, cell(2, 2), true));
        assert_eq!(complete(&s, &w), Err(Gap::Missing(cell(2, 1))));
        assert_eq!(
            complete(&s, &vec![cell(2, 2), cell(1, 1), cell(1, 0), cell(2, 2)]),
            Err(Gap::Missing(cell(2, 1)))
        );
        assert!(record(&s, &mut w, cell(2, 1), true));
        assert_eq!(w, [cell(2, 2), cell(1, 1), cell(1, 0), cell(2, 1)]);
        assert_eq!(complete(&s, &w), Ok(()));
    }

    #[test]
    fn mixed_storage_counts_cells_not_bytes() {
        let mut s = spec();
        s.domain.buffers[0].dtype = Storage::Bf16;
        s.domain.buffers[2].dtype = Storage::Bf16;
        let mut w = empty();
        assert!(record(&s, &mut w, cell(0, u32::MAX), false));
        assert!(!record(&s, &mut w, cell(2, 0), true));
        for c in [cell(2, 1), cell(1, 0), cell(2, 2)] {
            assert!(record(&s, &mut w, c, true));
        }
        assert!(!record(&s, &mut w, cell(2, 1), true));
        assert_eq!(complete(&s, &w), Err(Gap::Missing(cell(1, 1))));
        assert!(record(&s, &mut w, cell(1, 1), true));
        assert_eq!(complete(&s, &w), Ok(()));
        s.domain.buffers[0].dtype = Storage::F16;
        assert!(!record(&s, &mut w, cell(0, 0), false));
        assert_eq!(complete(&s, &w), Err(Gap::Inconsistent));
    }

    #[test]
    fn full_width_extent_and_invalid_declarations() {
        let mut s = spec();
        s.effects.access[0] = Access::Out;
        let mut w = empty();
        assert!(record(&s, &mut w, cell(0, u32::MAX), true));
        assert_eq!(complete(&s, &w), Err(Gap::Missing(cell(0, 0))));
        s.domain.buffers[0].shape[0] = Extent::Const {
            val: (1u64 << 32) + 1,
        };
        assert!(!record(&s, &mut w, cell(0, 0), true));
        s.domain.buffers[0].shape[0] = Extent::Const { val: 1 };
        s.effects.null_slot_protected.pop();
        assert!(!record(&s, &mut w, cell(2, 0), true));
        assert_eq!(complete(&s, &w), Err(Gap::Inconsistent));
    }
}
