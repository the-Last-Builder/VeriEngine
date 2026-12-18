//! Physical examples, not claims that an instruction produced these events.
use super::*;
use verimath_model::opspec::Access;

verus! {

spec fn transfer(step: nat, addr: int, d: Storage, word: int, write: bool) -> MemoryEvent {
    MemoryEvent {
        step_index: step,
        pc: step,
        is_write: write,
        addr,
        width: width(d),
        bytes: bytes(d, word),
    }
}

/// F32 Out[1] immediately followed by BF16 InOut[2] with a protected
/// first slot. Both old halfwords are negative zero.
spec fn vectors(s: &OpSpec, inp: &InputState) -> bool {
    &&& s.domain.buffers@.len() == 2
    &&& buffer_dtype_at(s, 0) == Storage::F32 && buffer_dtype_at(s, 1) == Storage::Bf16
    &&& buffer_shape(s, inp, 0) == seq![1int] && buffer_shape(s, inp, 1) == seq![2int]
    &&& access_at(s, 0) == Some(Access::Out) && !null_slot_protected_at(s, 0)
    &&& access_at(s, 1) == Some(Access::InOut) && null_slot_protected_at(s, 1)
    &&& old_bits(inp, 1, seq![0int]) == 0x8000 && old_bits(inp, 1, seq![1int]) == 0x8000
}

spec fn adjacent(ctx: ThreadContext) -> ThreadContext {
    ThreadContext {
        params_u32: Map::empty(),
        params_u64: map![0u32 => 18446744073709551608u64, 1u32 => 18446744073709551612u64],
        ..ctx
    }
}

spec fn transfers() -> Seq<MemoryEvent> {
    seq![
        transfer(1, 18446744073709551612, Storage::Bf16, 0x8000, false),
        transfer(3, 18446744073709551608, Storage::F32, 0x80000000, true),
        transfer(4, 18446744073709551614, Storage::Bf16, 0x8000, true),
    ]
}

proof fn mixed_accesses(s: &OpSpec, inp: &InputState, ctx: ThreadContext)
    requires
        vectors(s, inp),
    ensures
        accesses_allowed(s, inp, adjacent(ctx), transfers()),
        store_coverage(s, inp, adjacent(ctx), transfers()),
{
    hide(buffer_shape);
    let ctx = adjacent(ctx);
    let events = transfers();
    let zero = seq![0int];
    let one = seq![1int];
    assert(f32_cell(s, inp, 0, zero));
    assert(f32_cell(s, inp, 1, zero));
    assert(f32_cell(s, inp, 1, one));
    assert(permitted_at(s, inp, ctx, events[0], 1, zero));
    assert(permitted_at(s, inp, ctx, events[1], 0, zero));
    assert(permitted_at(s, inp, ctx, events[2], 1, one));
    let allowed = |e: MemoryEvent| exists|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    assert forall|i: int| 0 <= i < events.len() implies allowed(#[trigger] events[i]) by {
        assert(i == 0 || i == 1 || i == 2);
    }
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
        assert(0 <= p[0] < buffer_shape(s, inp, b as int)[0]);
        if b == 0 {
            assert(p =~= zero);
            assert(event_at(s, inp, ctx, events[1], b, p));
        } else {
            assert(b == 1);
            assert(p =~= one);
            assert(event_at(s, inp, ctx, events[2], b, p));
        }
    }
    assert forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write
            && #[trigger] events[j].is_write implies events[i].addr != events[j].addr by {
        assert(i == 1 && j == 2);
    }
}

/// Positions, not payload inequality, distinguish one required rewrite from
/// two. An initialized write-only cell still cannot be loaded.
proof fn rejected_accesses(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    base: ThreadContext,
    mem: Map<int, int>,
)
    requires
        vectors(s, inp),
        binding(s, inp, params, adjacent(base), mem),
{
    hide(binding);
    hide(buffer_shape);
    let ctx = adjacent(base);
    let a = 18446744073709551608int;
    let zero = seq![0int];
    let one = seq![1int];
    let events = transfers();
    let halves = seq![
        transfer(0, a, Storage::Bf16, 0, true),
        transfer(1, a + 2, Storage::Bf16, 0x8000, true),
        events[2],
    ];
    let merged = seq![events[1], transfer(4, a + 4, Storage::F32, 0x80008000, true)];
    let partial = events.push(transfer(5, a + 3, Storage::Bf16, 0, true));
    let read_out = events.push(transfer(5, a, Storage::F32, 0x80000000, false));
    let protected = events.push(transfer(5, a + 4, Storage::Bf16, 0x8000, true));
    let repeated = events.push(MemoryEvent { step_index: 6, ..events[2] });
    assert(owns_byte(s, inp, ctx, 0, zero, a));
    assert(owns_byte(s, inp, ctx, 1, zero, a + 4));
    assert(owns_byte(s, inp, ctx, 1, one, a + 7));
    if accesses_allowed(s, inp, ctx, halves) {
        lemma_access_byte(s, inp, params, ctx, mem, halves, 0, 0, zero, a);
        assert(false);
    }
    if accesses_allowed(s, inp, ctx, merged) {
        lemma_access_byte(s, inp, params, ctx, mem, merged, 1, 1, one, a + 7);
        assert(false);
    }
    if accesses_allowed(s, inp, ctx, partial) {
        lemma_access_byte(s, inp, params, ctx, mem, partial, 3, 0, zero, a + 3);
        assert(false);
    }
    if accesses_allowed(s, inp, ctx, read_out) {
        lemma_access_byte(s, inp, params, ctx, mem, read_out, 3, 0, zero, a);
        assert(false);
    }
    if accesses_allowed(s, inp, ctx, protected) {
        lemma_access_byte(s, inp, params, ctx, mem, protected, 3, 1, zero, a + 4);
        assert(false);
    }
    assert(!store_coverage(s, inp, ctx, repeated)) by {
        assert(repeated[2].is_write && repeated[3].is_write);
        assert(repeated[2].bytes == repeated[3].bytes);
    }
    assert(!store_coverage(s, inp, ctx, events.take(2))) by {
        assert(f32_cell(s, inp, 1, one));
        assert forall|i: int| 0 <= i < 2 implies !event_at(
            s,
            inp,
            ctx,
            #[trigger] events.take(2)[i],
            1,
            one,
        ) by {
            assert(i == 0 || i == 1);
        }
    }
    assert(!store_coverage(s, inp, ctx, halves)) by {
        assert(f32_cell(s, inp, 0, zero));
        assert forall|i: int| 0 <= i < halves.len() implies !event_at(
            s,
            inp,
            ctx,
            #[trigger] halves[i],
            0,
            zero,
        ) by {
            assert(i == 0 || i == 1 || i == 2);
        }
    }
    assert(!store_coverage(s, inp, ctx, merged)) by {
        assert(f32_cell(s, inp, 1, one));
        assert forall|i: int| 0 <= i < merged.len() implies !event_at(
            s,
            inp,
            ctx,
            #[trigger] merged[i],
            1,
            one,
        ) by {
            assert(i == 0 || i == 1);
        }
    }
}

proof fn signed_zero(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    base: ThreadContext,
    mem: Map<int, int>,
)
    requires
        vectors(s, inp),
        binding(s, inp, params, adjacent(base), mem),
{
    hide(layout);
    hide(spec_mem_well_formed);
    hide(spec_bytes_initialized);
    hide(buffer_shape);
    let ctx = adjacent(base);
    let a = 18446744073709551608int;
    assert(f32_cell(s, inp, 1, seq![0int]) && f32_cell(s, inp, 1, seq![1int]));
    assert(load(Storage::Bf16, mem, a + 4) == 0x8000 && load(Storage::Bf16, mem, a + 6) == 0x8000);
    let positive_zero = mem.insert(a + 6, 0).insert(a + 7, 0);
    assert(load(Storage::Bf16, positive_zero, a + 6) == 0);
    assert(!binding(s, inp, params, ctx, positive_zero));
}

proof fn rejected_layouts(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    base: ThreadContext,
)
    requires
        vectors(s, inp),
        pointers(s, params),
{
    hide(input_valid);
    hide(buffer_shape);
    let ctx = adjacent(base);
    let a = 18446744073709551608int;
    let too_far = ThreadContext { params_u64: ctx.params_u64.insert(1, (a + 6) as u64), ..ctx };
    assert(!interval(s, inp, too_far, 1));
    assert(!layout(s, inp, params, too_far));
    let overlap = ThreadContext { params_u64: ctx.params_u64.insert(1, (a + 2) as u64), ..ctx };
    assert(end(s, inp, overlap, 0) > overlap.params_u64[1] as int && end(s, inp, overlap, 1)
        > overlap.params_u64[0] as int);
    assert(!layout(s, inp, params, overlap));
}

/// Construct the layout and sparse image from logical inputs, rather than
/// assuming these concrete pointers or memory already satisfy binding.
proof fn last_halfword(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    base: ThreadContext,
)
    requires
        input_valid(s, inp),
        pointers(s, params),
        vectors(s, inp),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(binding);
    hide(accesses_allowed);
    hide(store_coverage);
    hide(write_indices);
    let ctx = adjacent(base);
    let a = 18446744073709551608int;
    let one = seq![1int];
    assert(end(s, inp, ctx, 0) == a + 4 && end(s, inp, ctx, 1) == 18446744073709551616);
    assert forall|b: u32| #[trigger] ctx.params_u64.dom().contains(b) <==> b < params.len() by {
        assert(b == 0 || b == 1 || b >= 2);
    }
    assert forall|i: u32, j: u32|
        #![trigger ctx.params_u64[i],ctx.params_u64[j]]
        i < params.len() && j < params.len() && i != j implies end(s, inp, ctx, i)
        <= ctx.params_u64[j] as int || end(s, inp, ctx, j) <= ctx.params_u64[i] as int by {
        assert(i == 0 && j == 1 || i == 1 && j == 0);
    }
    assert(ctx.params_u64[0] as int % 4 == 0 && ctx.params_u64[1] as int % 2 == 0);
    assert(interval(s, inp, ctx, 0));
    assert(interval(s, inp, ctx, 1));
    assert forall|b: u32| b < params.len() implies #[trigger] interval(s, inp, ctx, b)
        && buffer_shape(s, inp, b as int)[0] > 0 by {
        if b == 0 {
            assert(buffer_shape(s, inp, 0)[0] == 1);
        } else {
            assert(b == 1);
            assert(buffer_shape(s, inp, 1)[0] == 2);
        }
    }
    assert(layout(s, inp, params, ctx));
    let mem = lemma_realize(s, inp, params, ctx);
    assert(!mem.dom().contains(a)) by {
        if mem.dom().contains(a) {
            let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
            assert(b == 1);
        }
    }
    signed_zero(s, inp, params, base, mem);
    rejected_layouts(s, inp, params, base);
    mixed_accesses(s, inp, base);
    lemma_write_count(s, inp, params, ctx, mem, transfers(), 1, one);
    lemma_byte_writes(s, inp, params, ctx, mem, transfers(), 1, one, a + 7);
    assert(write_indices(s, inp, ctx, transfers(), 1, one).contains(2));
    assert(write_indices(s, inp, ctx, transfers(), 1, one).len() == 1);
    rejected_accesses(s, inp, params, base, mem);
}

} // verus!
