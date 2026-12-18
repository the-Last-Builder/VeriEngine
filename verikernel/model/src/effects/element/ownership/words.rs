//! Specialization of physical ownership to the original F32 projections.
use super::*;
use crate::global_effects::*;
use crate::interference::*;

mod controls;

verus! {

pub open spec fn all(s: &OpSpec) -> bool {
    forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> #[trigger] buffer_dtype_at(s, i) == Storage::F32
}

/// Separate width from ownership: a coverage witness need not produce
/// another permission witness and hence another cell to cover.
proof fn lemma_coverage(s: &OpSpec, inp: &InputState, ctx: ThreadContext, events: Seq<MemoryEvent>)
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
