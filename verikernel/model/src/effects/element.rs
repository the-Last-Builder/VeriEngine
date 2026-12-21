//! Raw, little-endian vector storage. Geometry follows the frozen buffer,
//! never the type of an instruction that happens to reach the byte address.
use super::*;

verus! {

pub open spec fn supported(d: Storage) -> bool {
    d is F32 || d is Bf16
}

/// 32-bit integer words moved by `operational::word`, laid out like F32 cells.
/// They carry no F32 provenance; any value bound comes from the declared input
/// range, not from the kernel. A 64-bit integer buffer has no cell here.
pub open spec fn integer(d: Storage) -> bool {
    d is U32 || d is I32
}

/// Floating or integer storage with a modeled global transfer of one whole cell.
pub open spec fn transferable(d: Storage) -> bool {
    supported(d) || integer(d)
}

pub open spec fn width(d: Storage) -> nat {
    d.bits() / 8
}

pub open spec fn address(d: Storage, base: int, i: int) -> int
    recommends
        transferable(d),
{
    base + (if d is Bf16 {
        2 * i
    } else {
        4 * i
    })
}

pub open spec fn load(d: Storage, mem: Map<int, int>, a: int) -> int
    recommends
        transferable(d),
{
    if d is Bf16 {
        spec_load_u16_le(mem, a)
    } else {
        spec_load_u32_le(mem, a)
    }
}

pub open spec fn bytes(d: Storage, word: int) -> Seq<int>
    recommends
        transferable(d),
{
    spec_u32_le_bytes(word).take(width(d) as int)
}

pub open spec fn end(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32) -> int {
    address(
        buffer_dtype_at(s, b as int),
        ctx.params_u64[b] as int,
        buffer_shape(s, inp, b as int)[0],
    )
}

pub open spec fn at(s: &OpSpec, ctx: ThreadContext, b: u32, p: Shape) -> int {
    address(buffer_dtype_at(s, b as int), ctx.params_u64[b] as int, p[0])
}

} // verus!
/// Pointer ownership for a sequence of committed global accesses. The initial
/// image witnesses readable inputs only. Ownership neither authenticates the
/// event payloads nor determines what a load read or what bytes survived.
pub mod ownership {
    use super::*;
    use crate::launch::TargetArch;
    use crate::satisfaction::binding::*;

    verus! {

pub open spec fn pointers(s: &OpSpec, params: Seq<CoreParamDecl>) -> bool {
    &&& s.domain.scalars@.len() == 0 && s.domain.dims@.len() == 0
    &&& s.domain.buffers@.len() == params.len() <= 4294967296
    &&& forall|i: int|
        0 <= i < params.len() ==> {
            let param = #[trigger] params[i];
            &&& param.param_id == i
            &&& param.kind == (CoreParamKind::Ptr { buf_id: i as u32 })
        }
}

/// Allocation is independent of initialization: even two absent output
/// bytes cannot share storage with another vector.
pub open spec fn layout(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
) -> bool {
    &&& input_valid(s, inp)
    &&& pointers(s, params)
    &&& ctx.params_u32.dom().is_empty()
    &&& forall|b: u32| #[trigger] ctx.params_u64.dom().contains(b) <==> b < params.len()
    &&& forall|b: u32|
        b < params.len() ==> #[trigger] interval(s, inp, ctx, b) && buffer_shape(
            s,
            inp,
            b as int,
        )[0] > 0
    &&& forall|a: u32, b: u32|
        #![trigger ctx.params_u64[a], ctx.params_u64[b]]
        a < params.len() && b < params.len() && a != b ==> end(s, inp, ctx, a)
            <= ctx.params_u64[b] as int || end(s, inp, ctx, b) <= ctx.params_u64[a] as int
}

pub open spec fn binding(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    &&& layout(s, inp, params, ctx)
    &&& spec_mem_well_formed(mem)
    &&& forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
            let d = buffer_dtype_at(s, b as int);
            let a = at(s, ctx, b, p);
            &&& spec_bytes_initialized(mem, a, width(d))
            &&& load(d, mem, a) == old_bits(inp, b as int, p)
        }
}

pub open spec fn owns_byte(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    b: u32,
    p: Shape,
    a: int,
) -> bool {
    &&& f32_cell(s, inp, b, p)
    &&& at(s, ctx, b, p) <= a < at(s, ctx, b, p) + width(buffer_dtype_at(s, b as int))
}

/// A committed access must match the entire cell, not just a starting byte
/// or an initialized subrange. Its contents are a separate obligation.
pub open spec fn event_at(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    e: MemoryEvent,
    b: u32,
    p: Shape,
) -> bool {
    &&& f32_cell(s, inp, b, p)
    &&& e.addr == at(s, ctx, b, p)
    &&& e.width == width(buffer_dtype_at(s, b as int))
}

pub open spec fn permitted_at(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    e: MemoryEvent,
    b: u32,
    p: Shape,
) -> bool {
    event_at(s, inp, ctx, e, b, p) && if e.is_write {
        !protected_location(s, b as int, p)
    } else {
        readable_buffer(s, b as int)
    }
}

pub open spec fn accesses_allowed(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
) -> bool {
    let allowed = |e: MemoryEvent| exists|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    forall|i: int| 0 <= i < events.len() ==> allowed(#[trigger] events[i])
}

/// Require a full-width witness even before checking permission. The second
/// clause counts dynamic occurrences, not distinct values or static sites.
pub open spec fn store_coverage(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
) -> bool {
    &&& forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) ==> exists|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && event_at(
                s,
                inp,
                ctx,
                events[i],
                b,
                p,
            )
    &&& forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write && #[trigger] events[j].is_write
            ==> events[i].addr != events[j].addr
}

pub open spec fn write_indices(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
) -> Set<int> {
    set_int_range(0, events.len() as int).filter(
        |i: int| events[i].is_write && event_at(s, inp, ctx, events[i], b, p),
    )
}

} // verus!
    /// Physical cells of a completed grid. Flattening counts occurrences; the
/// per-thread latest-store relation, not flat order, supplies their bytes.
pub mod image {
        use super::*;
        use crate::global_effects::*;
        use crate::interference::*;

        verus! {

/// A raw projection, not evidence of provenance, arithmetic precision or
/// correct values. As in the F32 projection, non-cells have sentinel bits.
pub open spec fn observation(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
) -> Execution {
    Execution {
        acc_dtype,
        bits: |b: u32, p: Shape|
            if f32_cell(s, inp, b, p) && supported(buffer_dtype_at(s, b as int)) {
                load(buffer_dtype_at(s, b as int), after, at(s, ctx, b, p))
            } else {
                -1
            },
        writes: |b: u32, p: Shape| write_indices(s, inp, ctx, grid_events(traces), b, p).len(),
    }
}

} // verus!
    }

    /// Derive thread separation from cell permissions and global store multiplicity.
    pub mod separation {
        use super::*;
        use crate::interference;

        verus! {

/// Buffers with a writable cell cannot supply reads, even of another cell.
pub open spec fn disjoint(s: &OpSpec, inp: &InputState) -> bool {
    forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) ==> !readable_buffer(
            s,
            b as int,
        )
}

} // verus!
    }

    /// Specialization of physical ownership to the original F32 projections.
    pub mod words {
        use super::*;
        use crate::global_effects::*;
        use crate::interference::*;

        verus! {

pub open spec fn all(s: &OpSpec) -> bool {
    forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> #[trigger] buffer_dtype_at(s, i) == Storage::F32
}

} // verus!
    }
}
