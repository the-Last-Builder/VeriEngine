//! Pointer ownership for a sequence of committed global accesses. The initial
//! image witnesses readable inputs only. Ownership neither authenticates the
//! event payloads nor determines what a load read or what bytes survived.
use super::*;
use crate::launch::TargetArch;
use crate::satisfaction::binding::*;

mod controls;
pub mod image;
pub mod separation;
pub mod words;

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

/// Any admissible placement has a sparse witness, including adjacent buffers
/// of different widths. Other admissible images may initialize more bytes.
pub proof fn lemma_realize(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
) -> (mem: Map<int, int>)
    requires
        layout(s, inp, params, ctx),
    ensures
        binding(s, inp, params, ctx, mem),
        forall|a: int| #[trigger]
            mem.dom().contains(a) ==> exists|b: u32| supplies_byte(s, inp, ctx, b, a),
{
    hide(input_valid);
    lemma_input_image(s, inp, ctx)
}

/// One placement for the ABI's pointer count and vectors with u32 indices.
/// The witness also aligns every base for tensor maps. These slot sizes and
/// alignments are sufficient for existence, not restrictions on binding.
pub proof fn lemma_binding_exists(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    target: TargetArch,
    coords: ThreadCoords,
    choices: spec_fn(nat) -> int,
) -> (witness: (ThreadContext, Map<int, int>))
    requires
        input_valid(s, inp),
        pointers(s, params),
        8 * params.len() <= 32764,
        forall|i: int|
            0 <= i < params.len() ==> {
                let sh = #[trigger] buffer_shape(s, inp, i);
                &&& supported(buffer_dtype_at(s, i))
                &&& sh.len() == 1 && 1 <= sh[0] <= 4294967296
            },
    ensures
        ({
            let (ctx, mem) = witness;
            &&& ctx.target_arch == target && ctx.coords == coords && ctx.scalar_choices == choices
            &&& binding(s, inp, params, ctx, mem)
            &&& forall|b: u32|
                b < params.len() ==> #[trigger] ctx.params_u64[b] > 0 && ctx.params_u64[b] % 16 == 0
        }),
{
    hide(input_valid);
    hide(buffer_shape);
    let n = params.len();
    u32::range_properties(0, n as u32);
    let ctx = ThreadContext {
        target_arch: target,
        coords,
        scalar_choices: choices,
        params_u32: Map::empty(),
        params_u64: Map::new(Set::range(0u32, n as u32), |b: u32| (16 + 17179869184 * b) as u64),
    };
    assert forall|b: u32| b < n implies {
        &&& #[trigger] ctx.params_u64[b] as int == 16 + 17179869184 * b
        &&& end(s, inp, ctx, b) <= 16 + 17179869184 * (b + 1)
        &&& interval(s, inp, ctx, b)
    } by {
        assert(16 + 17179869184 * b <= u64::MAX);
        assert(1 <= buffer_shape(s, inp, b as int)[0] <= 4294967296);
        if buffer_dtype_at(s, b as int) is Bf16 {
        } else {
            assert(buffer_dtype_at(s, b as int) is F32);
        }
    }
    assert forall|b: u32| b < n implies #[trigger] interval(s, inp, ctx, b) && buffer_shape(
        s,
        inp,
        b as int,
    )[0] > 0 by {
        assert(ctx.params_u64[b] as int == 16 + 17179869184 * b);
    }
    (ctx, lemma_realize(s, inp, params, ctx))
}

/// The old contract is exactly the all-F32 restriction, including sparse
/// images, declaration order, alignment and the exclusive 2^64 endpoint.
pub proof fn lemma_f32_binding(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    ensures
        f32_binding(s, inp, params, ctx, mem) <==> binding(s, inp, params, ctx, mem) && (forall|
            i: int,
        |
            0 <= i < s.domain.buffers@.len() ==> #[trigger] buffer_dtype_at(s, i) == Storage::F32),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    if f32_binding(s, inp, params, ctx, mem) {
        assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_dtype_at(
            s,
            i,
        ) == Storage::F32 by {
            assert(params[i].param_id == i as u32);
        }
        assert forall|b: u32| b < params.len() implies #[trigger] interval(s, inp, ctx, b)
            && buffer_shape(s, inp, b as int)[0] > 0 by {
            assert(params[b as int].param_id == b);
            assert(end(s, inp, ctx, b) == f32_end(s, inp, ctx, b));
        }
        assert(binding(s, inp, params, ctx, mem));
    }
    if binding(s, inp, params, ctx, mem) && (forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> #[trigger] buffer_dtype_at(s, i) == Storage::F32) {
        assert forall|i: int| 0 <= i < params.len() implies {
            let b = i as u32;
            let param = #[trigger] params[i];
            let sh = buffer_shape(s, inp, i);
            &&& param.param_id == b && param.kind == (CoreParamKind::Ptr { buf_id: b })
            &&& s.domain.buffers@[i].dtype == Storage::F32
            &&& sh.len() == 1 && sh[0] > 0
            &&& ctx.params_u64[b] as int % 4 == 0
            &&& f32_end(s, inp, ctx, b) <= 18446744073709551616
        } by {
            assert((i as u32) as int == i);
            assert(interval(s, inp, ctx, i as u32));
            assert(buffer_dtype_at(s, i) == Storage::F32);
        }
        assert(f32_binding(s, inp, params, ctx, mem));
    }
}

pub proof fn lemma_cell_bounds(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    b: u32,
    p: Shape,
)
    requires
        binding(s, inp, params, ctx, mem),
        f32_cell(s, inp, b, p),
    ensures
        b < params.len(),
        p.len() == 1,
        interval(s, inp, ctx, b),
        ({
            let a = at(s, ctx, b, p);
            let w = width(buffer_dtype_at(s, b as int));
            &&& 0 < w
            &&& ctx.params_u64[b] as int <= a
            &&& a % w as int == 0
            &&& a + w <= end(s, inp, ctx, b) <= 18446744073709551616
        }),
{
    hide(input_valid);
    hide(buffer_shape);
    assert(interval(s, inp, ctx, b));
    let n = buffer_shape(s, inp, b as int)[0];
    assert(0 <= p[0] < n);
    lemma_bounds(buffer_dtype_at(s, b as int), ctx.params_u64[b] as int, n, p[0]);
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

/// Invert the address of any allocated byte, even an uninitialized one.
pub proof fn lemma_byte_owner(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    b: u32,
    a: int,
)
    requires
        binding(s, inp, params, ctx, mem),
        b < params.len(),
        ctx.params_u64[b] as int <= a < end(s, inp, ctx, b),
    ensures
        owns_byte(
            s,
            inp,
            ctx,
            b,
            seq![(a - ctx.params_u64[b] as int) / width(buffer_dtype_at(s, b as int)) as int],
            a,
        ),
{
    hide(input_valid);
    hide(buffer_shape);
    assert(interval(s, inp, ctx, b));
    let d = buffer_dtype_at(s, b as int);
    let base = ctx.params_u64[b] as int;
    let offset = a - base;
    let i = offset / width(d) as int;
    if d is Bf16 {
        assert(i == offset / 2);
        assert(2 * i <= offset < 2 * i + 2);
    } else {
        assert(d is F32);
        assert(i == offset / 4);
        assert(4 * i <= offset < 4 * i + 4);
    }
    assert(0 <= i < buffer_shape(s, inp, b as int)[0]);
    assert(f32_cell(s, inp, b, seq![i]));
    assert(at(s, ctx, b, seq![i]) == address(d, base, i));
}

pub proof fn lemma_unique_owner(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    b: u32,
    p: Shape,
    c: u32,
    q: Shape,
    a: int,
)
    requires
        binding(s, inp, params, ctx, mem),
        owns_byte(s, inp, ctx, b, p, a),
        owns_byte(s, inp, ctx, c, q, a),
    ensures
        b == c,
        p == q,
{
    hide(input_valid);
    hide(buffer_shape);
    lemma_cell_bounds(s, inp, params, ctx, mem, b, p);
    lemma_cell_bounds(s, inp, params, ctx, mem, c, q);
    assert(b == c);
    let d = buffer_dtype_at(s, b as int);
    lemma_index(d, ctx.params_u64[b] as int, p[0], a);
    lemma_index(d, ctx.params_u64[b] as int, q[0], a);
    assert(p =~= q);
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

pub proof fn lemma_write_index(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
)
    ensures
        forall|i: int| #[trigger]
            write_indices(s, inp, ctx, events, b, p).contains(i) <==> 0 <= i < events.len()
                && events[i].is_write && event_at(s, inp, ctx, events[i], b, p),
{
    lemma_int_range(0, events.len() as int);
}

/// A single overlapping byte forces an allowed event to be the full,
/// directionally permitted access to this very cell.
pub proof fn lemma_access_byte(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    i: int,
    b: u32,
    p: Shape,
    a: int,
)
    requires
        binding(s, inp, params, ctx, mem),
        accesses_allowed(s, inp, ctx, events),
        0 <= i < events.len(),
        events[i].addr <= a < events[i].addr + events[i].width,
        owns_byte(s, inp, ctx, b, p, a),
    ensures
        permitted_at(s, inp, ctx, events[i], b, p),
{
    hide(binding);
    let (c, q) = choose|c: u32, q: Shape| permitted_at(s, inp, ctx, events[i], c, q);
    lemma_unique_owner(s, inp, params, ctx, mem, b, p, c, q, a);
}

/// No event is dropped or charged twice. All its bytes have one owner.
pub proof fn lemma_event_owner(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    i: int,
)
    requires
        binding(s, inp, params, ctx, mem),
        accesses_allowed(s, inp, ctx, events),
        0 <= i < events.len(),
    ensures
        exists|b: u32, p: Shape|
            {
                &&& #[trigger] permitted_at(s, inp, ctx, events[i], b, p)
                &&& write_indices(s, inp, ctx, events, b, p).contains(i) == events[i].is_write
                &&& forall|a: int| #[trigger]
                    owns_byte(s, inp, ctx, b, p, a) <==> events[i].addr <= a < events[i].addr
                        + events[i].width
                &&& forall|c: u32, q: Shape| #[trigger]
                    event_at(s, inp, ctx, events[i], c, q) ==> c == b && q == p
            },
{
    hide(binding);
    let e = events[i];
    let (b, p) = choose|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    lemma_cell_bounds(s, inp, params, ctx, mem, b, p);
    lemma_write_index(s, inp, ctx, events, b, p);
    assert forall|c: u32, q: Shape| #[trigger] event_at(s, inp, ctx, e, c, q) implies c == b && q
        == p by {
        lemma_unique_owner(s, inp, params, ctx, mem, b, p, c, q, e.addr);
    }
}

/// Each byte sees exactly the cell's set of stores. Permission alone rules
/// out any touch by a store to protected bytes, including an unchanged value.
pub proof fn lemma_byte_writes(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
    a: int,
)
    requires
        binding(s, inp, params, ctx, mem),
        accesses_allowed(s, inp, ctx, events),
        owns_byte(s, inp, ctx, b, p, a),
    ensures
        forall|i: int| #[trigger]
            write_indices(s, inp, ctx, events, b, p).contains(i) <==> 0 <= i < events.len()
                && writes_byte(events[i], a),
        protected_location(s, b as int, p) ==> write_indices(s, inp, ctx, events, b, p) == Set::<
            int,
        >::empty(),
{
    hide(binding);
    lemma_write_index(s, inp, ctx, events, b, p);
    let indices = write_indices(s, inp, ctx, events, b, p);
    assert forall|i: int|
        0 <= i < events.len() && writes_byte(#[trigger] events[i], a) implies indices.contains(i)
        && !protected_location(s, b as int, p) by {
        lemma_access_byte(s, inp, params, ctx, mem, events, i, b, p, a);
    }
    if protected_location(s, b as int, p) {
        assert(indices =~= Set::<int>::empty());
    }
}

/// Count occurrences in the full event sequence, including intervening loads.
/// The singleton witness is common to every byte by lemma_byte_writes.
pub proof fn lemma_write_count(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
)
    requires
        binding(s, inp, params, ctx, mem),
        accesses_allowed(s, inp, ctx, events),
        store_coverage(s, inp, ctx, events),
    ensures
        ({
            let indices = write_indices(s, inp, ctx, events, b, p);
            if f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) {
                indices.len() == 1 && exists|i: int| #[trigger]
                    indices.contains(i) && indices == set![i]
            } else {
                indices == Set::<int>::empty()
            }
        }),
{
    hide(binding);
    lemma_write_index(s, inp, ctx, events, b, p);
    let indices = write_indices(s, inp, ctx, events, b, p);
    if !f32_cell(s, inp, b, p) {
        assert(indices =~= Set::<int>::empty());
    } else if protected_location(s, b as int, p) {
        lemma_cell_bounds(s, inp, params, ctx, mem, b, p);
        lemma_byte_writes(s, inp, params, ctx, mem, events, b, p, at(s, ctx, b, p));
    } else {
        let i = choose|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && event_at(
                s,
                inp,
                ctx,
                events[i],
                b,
                p,
            );
        assert(indices.contains(i));
        assert(indices =~= set![i]);
    }
}

} // verus!
