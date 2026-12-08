use super::*;

verus! {

broadcast use vstd::iset::group_iset_lemmas;

pub(crate) proof fn lemma_core_transition_preserves_host(
    before: &CacheCore,
    after: &CacheCore,
    fp: CoreFootprint,
    host: &HostBackend,
)
    requires
        core_transition(before, after, fp),
        host.well_formed(before),
        !fp.touched_timelines.contains(host.timeline),
        fp.excludes_source(host.ctx.source@.source()) || source_fresh_for_ledger(
            host.ctx.source@,
            after.ledger_spec()@,
        ),
    ensures
        host.well_formed(after),
{
    reveal(core_transition);
    assert(after.timelines_spec().next_seq_spec()[host.timeline as int]
        == before.timelines_spec().next_seq_spec()[host.timeline as int]);
    assert(after.timelines_spec().confirmed_seq_spec()[host.timeline as int]
        == before.timelines_spec().confirmed_seq_spec()[host.timeline as int]);
    if fp.excludes_source(host.ctx.source@.source()) {
        lemma_core_transition_preserves_source(before, after, fp, host.ctx.source@);
    }
    lemma_slab_bound_same_layout(
        before,
        after,
        host.tier,
        host.first_frame,
        host.num_frames,
        host.buffer.space(),
    );
}

pub(crate) proof fn lemma_core_tier_append_preserves_host(
    before: &CacheCore,
    after: &CacheCore,
    host: &HostBackend,
)
    requires
        before.well_formed(),
        after.well_formed(),
        crate::backends::device::core_tier_append(before, after),
        host.well_formed(before),
    ensures
        host.well_formed(after),
{
    reveal(slab_bound_to_core);
    assert(after.tiers_spec()[host.tier.index() as int]
        == before.tiers_spec()[host.tier.index() as int]);
    assert(after.frames_spec().tier_frame_sizes_spec()@[host.tier.index() as int]
        == before.frames_spec().tier_frame_sizes_spec()@[host.tier.index() as int]);
    assert(after.timelines_spec().kinds_spec()[host.timeline as int]
        == before.timelines_spec().kinds_spec()[host.timeline as int]);
    assert(after.timelines_spec().next_seq_spec()[host.timeline as int]
        == before.timelines_spec().next_seq_spec()[host.timeline as int]);
    assert(after.timelines_spec().confirmed_seq_spec()[host.timeline as int]
        == before.timelines_spec().confirmed_seq_spec()[host.timeline as int]);
    crate::backends::device::lemma_slab_bound_tier_append(
        before,
        after,
        host.tier,
        host.first_frame,
        host.num_frames,
        host.buffer.space(),
    );
}

} // verus!
