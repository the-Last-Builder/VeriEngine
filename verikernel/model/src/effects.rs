//! Physical effects of one finite, normally returning PTX thread. The binding is deliberately
//! narrow: one contiguous F32 vector per pointer parameter, in buffer order, with disjoint
//! byte ranges. It says nothing about the remaining launch contract or other threads.
//!
//! Read `lemma_f32_trace_effects` from two directions. From the machine,
//! `lemma_trace_byte` relates every final byte to the stores that actually ran.
//! From the tensor contract, `lemma_f32_byte_writes` identifies those stores
//! with the writes to a logical cell. `lemma_f32_cell_effect` combines the two
//! to justify the counts and initialized words in `f32_observation`. What a
//! newly written word should *mean* is a separate question in `kernel_return`.
use crate::ir::*;
use crate::launch::{CoreParamDecl, CoreParamKind};
use crate::operational::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;
use vstd::set_lib::*;

pub mod element;
pub mod store;

verus! {

pub open spec fn f32_cell(s: &OpSpec, inp: &InputState, b: u32, p: Shape) -> bool {
    b < s.domain.buffers@.len() && inside(buffer_shape(s, inp, b as int), p)
}

// For a cell under f32_binding, b is both the buffer ID and the parameter
// key, and p[0] is its only element index. These are mathematical
// byte addresses, not the wrapped sums computed by a PTX AddU64. The end
// is exclusive: a last word starting at 2^64 - 4 fits exactly.
pub open spec fn f32_address(ctx: ThreadContext, b: u32, p: Shape) -> int {
    element::address(Storage::F32, ctx.params_u64[b] as int, p[0])
}

pub open spec fn f32_end(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32) -> int {
    element::address(Storage::F32, ctx.params_u64[b] as int, buffer_shape(s, inp, b as int)[0])
}

/// `params` is the pointer-only slice of the contract (CoreLaunch.params@ in its entirety).
/// No assumption about the presence or initial contents of write-only bytes.
/// The declared ranges must be disjoint even if the initial byte map is sparse.
/// Conversely, a byte present in that map need not belong to any buffer. Only
/// readable cells are tied to the logical input, bit for bit, not by F32 equality.
pub open spec fn f32_binding(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    &&& input_valid(s, inp)
    &&& spec_mem_well_formed(mem)
    &&& s.domain.scalars@.len() == 0 && s.domain.dims@.len() == 0
    &&& s.domain.buffers@.len() == params.len() <= 4294967296
    &&& ctx.params_u32.dom().is_empty()
    &&& forall|b: u32| #[trigger] ctx.params_u64.dom().contains(b) <==> b < params.len()
    &&& forall|i: int|
        0 <= i < params.len() ==> {
            let b = i as u32;
            let param = #[trigger] params[i];
            let sh = buffer_shape(s, inp, i);
            &&& param.param_id == b && param.kind == (CoreParamKind::Ptr { buf_id: b })
            &&& s.domain.buffers@[i].dtype == Storage::F32
            &&& sh.len() == 1 && sh[0] > 0
            &&& ctx.params_u64[b] as int % 4 == 0
            &&& f32_end(s, inp, ctx, b) <= 18446744073709551616
        }
    &&& forall|a: u32, b: u32|
        #![trigger ctx.params_u64[a], ctx.params_u64[b]]
        a < params.len() && b < params.len() && a != b ==> f32_end(s, inp, ctx, a)
            <= ctx.params_u64[b] as int || f32_end(s, inp, ctx, b) <= ctx.params_u64[a] as int
    &&& forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
            let addr = f32_address(ctx, b, p);
            &&& spec_bytes_initialized(mem, addr, 4)
            &&& spec_load_u32_le(mem, addr) == old_bits(inp, b as int, p)
        }
}

pub open spec fn f32_event_at(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    e: MemoryEvent,
    b: u32,
    p: Shape,
) -> bool {
    f32_cell(s, inp, b, p) && e.width == 4 && e.addr == f32_address(ctx, b, p)
}

// Permission is about the actual address and direction, not the register
// used to compute it. An initialized Out cell still cannot be read. An In
// cell or a protected InOut slot may be read but not written, even unchanged.
pub open spec fn f32_permitted_at(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    e: MemoryEvent,
    b: u32,
    p: Shape,
) -> bool {
    f32_event_at(s, inp, ctx, e, b, p) && if e.is_write {
        !protected_location(s, b as int, p)
    } else {
        readable_buffer(s, b as int)
    }
}

/// Every access, not only stores, must transfer exactly one declared word.
pub open spec fn f32_accesses_allowed(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
) -> bool {
    // Keep the event visible to the index trigger even when disproving permission.
    let allowed = |e: MemoryEvent| exists|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, e, b, p);
    forall|i: int| 0 <= i < events.len() ==> allowed(#[trigger] events[i])
}

/// Physical store obligations, independent of the observation: all required addresses occur
/// and no two distinct dynamic stores target the same address.
/// Permission asks for a cell for each event. Coverage goes the other way:
/// find a write for each required cell. An empty trace passes permission;
/// an extra store at a fresh unowned address can pass coverage. Both tests
/// are needed, and neither compares the transferred data to a formula.
pub open spec fn f32_store_coverage(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
) -> bool {
    &&& forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) ==> exists|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
                ctx,
                b,
                p,
            )
    &&& forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write && #[trigger] events[j].is_write
            ==> events[i].addr != events[j].addr
}

/// Indices preserve multiplicity, even for two stores of identical bytes.
/// Keep positions in the full event sequence, including preceding loads.
/// These differ from `step_index` and `pc`: many steps emit nothing, and
/// a loop can revisit one store site.
pub open spec fn f32_write_indices(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
) -> Set<int> {
    set_int_range(0, events.len() as int).filter(
        |i: int| events[i].is_write && f32_event_at(s, inp, ctx, events[i], b, p),
    )
}

pub open spec fn writes_byte(e: MemoryEvent, a: int) -> bool {
    e.is_write && e.addr <= a < e.addr + e.width
}

// Lack of a map entry means uninitialized, not a stored zero. Compare
// membership in both directions before consulting the old byte's value.
// Creating a zero at an absent address would violate this frame condition.
pub open spec fn byte_unchanged(before: Map<int, int>, after: Map<int, int>, a: int) -> bool {
    &&& before.dom().contains(a) == after.dom().contains(a)
    &&& before.dom().contains(a) ==> before[a] == after[a]
}

/// At every byte, either no store occurred and even absence is preserved, or the last
/// covering store initialized that byte with the actual transferred value.
pub open spec fn trace_byte_effect(
    before: Map<int, int>,
    after: Map<int, int>,
    events: Seq<MemoryEvent>,
    a: int,
) -> bool {
    if forall|i: int| 0 <= i < events.len() ==> !writes_byte(#[trigger] events[i], a) {
        byte_unchanged(before, after, a)
    } else {
        after.dom().contains(a) && exists|i: int|
            {
                &&& 0 <= i < events.len()
                &&& writes_byte(#[trigger] events[i], a)
                &&& after[a] == events[i].bytes[a - events[i].addr]
                &&& forall|j: int| i < j < events.len() ==> !writes_byte(#[trigger] events[j], a)
            }
    }
}

/// Raw observation, not a safety predicate. Only the theorem below licenses use for effects:
/// it checks *all* events before reasoning about cells. `acc_dtype` is immaterial to effects;
/// the theorem holds for every choice and gives no evidence for an accumulator precision.
pub open spec fn f32_observation(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    n: nat,
    acc_dtype: Storage,
) -> Execution {
    let mem = spec_trace_state_after(lines, ctx, state, n).mem;
    let events = spec_collect_trace_events(lines, ctx, state, n);
    f32_image_observation(s, inp, ctx, mem, events, acc_dtype)
}

/// Read final bits from the image and count physical occurrences, not changed bytes.
pub open spec fn f32_image_observation(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    acc_dtype: Storage,
) -> Execution {
    // Non-cells have no matching indices and a sentinel outside the word
    // range. That projection would hide an unowned store. Even for a real
    // cell the raw load here is not evidence that its bytes were present.
    Execution {
        acc_dtype,
        bits: |b: u32, p: Shape|
            if f32_cell(s, inp, b, p) {
                spec_load_u32_le(mem, f32_address(ctx, b, p))
            } else {
                -1
            },
        writes: |b: u32, p: Shape| f32_write_indices(s, inp, ctx, events, b, p).len(),
    }
}

pub open spec fn f32_store_at(events: Seq<MemoryEvent>, i: int, addr: int) -> bool {
    0 <= i < events.len() && events[i].is_write && events[i].addr == addr && events[i].width == 4
}

} // verus!
