//! Verified proof lemmas for `effects_ownership` declarative specifications.
pub use super::effects_ownership_image as image;

pub mod element {
    use verikernel_model::effects::element::*;
    use verikernel_model::effects::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::operational::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

/// Geometry uses mathematical offsets. No wrapping arithmetic can supply
/// the last halfword or word unless its complete span fits the allocation.
pub proof fn lemma_bounds(d: Storage, base: int, n: int, i: int)
    requires
        supported(d),
        0 <= base,
        base % width(d) as int == 0,
        0 <= i < n,
        address(d, base, n) <= 18446744073709551616,
    ensures
        address(d, base, i) == base + width(d) * i,
        base <= address(d, base, i),
        address(d, base, i) % width(d) as int == 0,
        address(d, base, i) + width(d) <= address(d, base, n),
{
    if d is Bf16 {
    } else {
        assert(d is F32);
    }
}

pub proof fn lemma_index(d: Storage, base: int, i: int, a: int)
    requires
        supported(d),
        address(d, base, i) <= a < address(d, base, i) + width(d),
    ensures
        (a - base) / width(d) as int == i,
        (a - base) % width(d) as int == a - address(d, base, i),
{
    let offset = a - base;
    if d is Bf16 {
        assert(offset / 2 == i && offset % 2 == offset - 2 * i);
    } else {
        assert(d is F32);
        assert(offset / 4 == i && offset % 4 == offset - 4 * i);
    }
}

/// Recover a cell from the bytes actually published to the completed
/// memory image. No zero extension of an absent high byte is allowed.
pub proof fn lemma_readback(d: Storage, mem: Map<int, int>, a: int, word: int)
    requires
        supported(d),
        0 <= word < (if d is Bf16 {
            65536int
        } else {
            4294967296int
        }),
        forall|k: int|
            a <= k < a + width(d) ==> #[trigger] mem.dom().contains(k) && mem[k] == bytes(d, word)[k
                - a],
    ensures
        spec_bytes_initialized(mem, a, width(d)),
        load(d, mem, a) == word,
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(mem.dom().contains(a) && mem.dom().contains(a + 1));
    if d is Bf16 {
        assert(word == word % 256 + 256 * (word / 256));
        assert(0 <= word / 256 < 256);
    } else {
        assert(d is F32);
        assert(mem.dom().contains(a + 2) && mem.dom().contains(a + 3));
        assert(spec_store_u32_le(mem, a, word) =~= mem);
        crate::model_proofs::satisfaction::core::lemma_u32_store_readback(mem, a, word);
    }
}

} // verus!
}

pub mod ownership {
    use crate::model_proofs::effects_ownership::element::*;
    use crate::model_proofs::satisfaction::binding::*;
    use verikernel_model::effects::element::ownership::*;
    use verikernel_model::effects::element::*;
    use verikernel_model::effects::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::binding::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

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
}

pub mod words {
    use crate::model_proofs::effects::core::*;
    use crate::model_proofs::effects_ownership::ownership::*;
    use verikernel_model::effects::element::ownership::words::*;
    use verikernel_model::effects::element::ownership::*;
    use verikernel_model::effects::element::*;
    use verikernel_model::effects::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::binding::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

/// Separate width from ownership: a coverage witness need not produce
/// another permission witness and hence another cell to cover.
pub(crate) proof fn lemma_coverage(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
)
    requires
        all(s),
    ensures
        store_coverage(s, inp, ctx, events) ==> f32_store_coverage(s, inp, ctx, events),
        (forall|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write ==> events[i].width == 4)
            ==> f32_store_coverage(s, inp, ctx, events) == store_coverage(s, inp, ctx, events),
{
    hide(buffer_shape);
    hide(protected_location);
    hide(address);
    if f32_store_coverage(s, inp, ctx, events) && (forall|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write ==> events[i].width == 4) {
        assert forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) implies exists|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && event_at(
                s,
                inp,
                ctx,
                events[i],
                b,
                p,
            ) by {
            let i = choose|i: int|
                0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr
                    == f32_address(ctx, b, p);
            assert(events[i].width == 4);
            assert(event_at(s, inp, ctx, events[i], b, p));
        }
    }
}

/// Both index sets already test width. Only the address-only coverage witness
/// needs permission to recover the missing width, not a disjoint allocation.
pub proof fn lemma_permissions(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
)
    requires
        all(s),
    ensures
        f32_accesses_allowed(s, inp, ctx, events) == accesses_allowed(s, inp, ctx, events),
        store_coverage(s, inp, ctx, events) ==> f32_store_coverage(s, inp, ctx, events),
        accesses_allowed(s, inp, ctx, events) ==> f32_store_coverage(s, inp, ctx, events)
            == store_coverage(s, inp, ctx, events),
        forall|b: u32, p: Shape|
            #![trigger f32_write_indices(s, inp, ctx, events, b, p)]
            #![trigger write_indices(s, inp, ctx, events, b, p)]
            f32_write_indices(s, inp, ctx, events, b, p) == write_indices(
                s,
                inp,
                ctx,
                events,
                b,
                p,
            ),
{
    hide(buffer_shape);
    hide(protected_location);
    hide(readable_buffer);
    hide(address);
    hide(f32_store_coverage);
    hide(store_coverage);
    hide(f32_write_indices);
    hide(write_indices);
    let word = |e: MemoryEvent| exists|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, e, b, p);
    let allowed = |e: MemoryEvent| exists|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    assert forall|i: int| 0 <= i < events.len() implies {
        let e = #[trigger] events[i];
        &&& word(e) == allowed(e)
        &&& allowed(e) ==> e.width == 4
    } by {
        let e = events[i];
        if word(e) {
            let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, e, b, p);
            assert(permitted_at(s, inp, ctx, e, b, p));
        }
        if allowed(e) {
            let (b, p) = choose|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
            assert(f32_permitted_at(s, inp, ctx, e, b, p));
        }
    }
    assert(f32_accesses_allowed(s, inp, ctx, events) == accesses_allowed(s, inp, ctx, events));
    lemma_coverage(s, inp, ctx, events);
    assert forall|b: u32, p: Shape| #[trigger]
        f32_write_indices(s, inp, ctx, events, b, p) == write_indices(
            s,
            inp,
            ctx,
            events,
            b,
            p,
        ) by {
        lemma_f32_write_index(s, inp, ctx, events, b, p);
        lemma_write_index(s, inp, ctx, events, b, p);
        assert(f32_write_indices(s, inp, ctx, events, b, p) =~= write_indices(
            s,
            inp,
            ctx,
            events,
            b,
            p,
        ));
    }
}

/// This is equality of raw projections, even on sparse images, malformed
/// traces and non-cells. It does not establish completion or effects.
pub proof fn lemma_observation(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    after: Map<int, int>,
    ts: Seq<Seq<MemoryEvent>>,
    acc: Storage,
)
    requires
        all(s),
    ensures
        grid_f32_observation(s, inp, ctx, after, ts, acc) == image::observation(
            s,
            inp,
            ctx,
            after,
            ts,
            acc,
        ),
        f32_accesses_allowed(s, inp, ctx, grid_events(ts)) == accesses_allowed(
            s,
            inp,
            ctx,
            grid_events(ts),
        ),
        accesses_allowed(s, inp, ctx, grid_events(ts)) ==> f32_store_coverage(
            s,
            inp,
            ctx,
            grid_events(ts),
        ) == store_coverage(s, inp, ctx, grid_events(ts)),
{
    hide(grid_events);
    hide(buffer_shape);
    hide(address);
    hide(f32_accesses_allowed);
    hide(accesses_allowed);
    hide(f32_store_coverage);
    hide(store_coverage);
    hide(spec_load_u32_le);
    hide(f32_write_indices);
    hide(write_indices);
    lemma_permissions(s, inp, ctx, grid_events(ts));
    let left = grid_f32_observation(s, inp, ctx, after, ts, acc);
    let right = image::observation(s, inp, ctx, after, ts, acc);
    assert(left.bits =~= right.bits);
    assert(left.writes =~= right.writes);
}

} // verus!
}
