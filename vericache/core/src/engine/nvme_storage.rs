#[cfg(verus_only)]
use crate::backends::device::core_tier_append;
#[cfg(feature = "nvme")]
use crate::backends::nvme::NvmeBackend;
#[cfg(all(feature = "nvme", verus_only))]
use crate::backends::nvme::{
    lemma_core_tier_append_preserves_nvme, lemma_core_transition_preserves_nvme, nvme_pending_valid,
};
#[cfg(verus_only)]
use crate::backends::{core_transition, CoreFootprint};
#[cfg(verus_only)]
use crate::backends::{host::HostBackend, DeviceBackend};
#[cfg(all(feature = "nvme", verus_only))]
use crate::frame::STATE_SEALING;
#[cfg(verus_only)]
use crate::kernel::CacheCore;
#[cfg(feature = "nvme")]
use crate::spec::FrameId;
#[cfg(verus_only)]
use crate::spec::TimelineId;
use crate::spec::{ArenaId, TierId};
#[cfg(all(feature = "nvme", verus_only))]
use crate::timeline::TimelineKind;
#[cfg(all(feature = "nvme", verus_only))]
use transfer::nvme::DIRECT_IO_ALIGNMENT;
use vstd::prelude::*;

/// Per-NVMe-arena storage collection (`Vec<NvmeBackend>` when `nvme` is enabled,
/// zero-sized unit `()` otherwise). Each NVMe-enabled arena owns its dedicated
/// `NvmeFile { base_offset }` + `IoUring` to avoid cross-arena footprint coupling.
#[cfg(feature = "nvme")]
pub type NvmeStorage = Vec<NvmeBackend>;
#[cfg(not(feature = "nvme"))]
pub type NvmeStorage = ();

verus! {

pub(super) fn empty_nvme_storage() -> (r: NvmeStorage)
    ensures
        #[cfg(feature = "nvme")]
        r@.len() == 0,
{
    #[cfg(feature = "nvme")]
    let r = Vec::new();
    #[cfg(not(feature = "nvme"))]
    let r = ();
    r
}

#[cfg(feature = "nvme")]
pub open(crate) spec fn nvme_pair_disjoint(a: &NvmeBackend, b: &NvmeBackend) -> bool {
    forall|ka: int, kb: int|
        0 <= ka < a.pending_transfers_spec().len() && 0 <= kb < b.pending_transfers_spec().len()
            ==> match (#[trigger]
            a.pending_transfers_spec()[ka],
            #[trigger] b.pending_transfers_spec()[kb],
        ) {
            (Some(op_a), Some(op_b)) => {
                &&& op_a.hop.dst_frame != op_b.hop.dst_frame
                &&& op_a.hop.src_lease.slot_spec() != op_b.hop.src_lease.slot_spec()
            },
            _ => true,
        }
}

#[cfg(feature = "nvme")]
pub open(crate) spec fn nvme_pairwise_disjoint(nvme: Seq<NvmeBackend>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < nvme.len() ==> nvme_pair_disjoint(#[trigger] &nvme[i], #[trigger] &nvme[j])
}

pub open(crate) spec fn nvme_well_formed(nvme: &NvmeStorage, core: &CacheCore) -> bool {
    #[cfg(feature = "nvme")]
    let valid = {
        &&& forall|i: int| 0 <= i < nvme@.len() ==> (#[trigger] nvme@[i]).well_formed(core)
        &&& forall|i: int, j: int|
            0 <= i < j < nvme@.len() ==> {
                &&& (#[trigger] nvme@[i]).tier_spec() != (#[trigger] nvme@[j]).tier_spec()
                &&& nvme@[i].arena_spec() != nvme@[j].arena_spec()
                &&& nvme@[i].timeline_spec() != nvme@[j].timeline_spec()
            }
        &&& nvme_pairwise_disjoint(nvme@)
    };
    #[cfg(not(feature = "nvme"))]
    let valid = true;
    valid
}

pub open(crate) spec fn nvme_compatible<D: DeviceBackend>(
    nvme: &NvmeStorage,
    core: &CacheCore,
    hosts: Seq<HostBackend>,
    devices: Seq<D>,
) -> bool {
    #[cfg(feature = "nvme")]
    let compatible = forall|i: int|
        0 <= i < nvme@.len() ==> {
            let n = #[trigger] nvme@[i];
            &&& (forall|h: int|
                0 <= h < hosts.len() ==> {
                    &&& n.timeline_spec() != (#[trigger] hosts[h]).timeline_spec()
                    &&& (hosts[h].arena_spec() == n.arena_spec() ==> hosts[h].buffer_spec().align()
                        % (DIRECT_IO_ALIGNMENT as usize) == 0)
                })
            &&& (forall|d: int|
                0 <= d < devices.len() ==> n.timeline_spec() != (
                #[trigger] devices[d]).timeline_id_spec())
        };
    #[cfg(not(feature = "nvme"))]
    let compatible = true;
    nvme_well_formed(nvme, core) && compatible
}

pub open(crate) spec fn nvme_timeline_distinct(nvme: &NvmeStorage, timeline: TimelineId) -> bool {
    #[cfg(feature = "nvme")]
    let distinct = forall|i: int|
        0 <= i < nvme@.len() ==> (#[trigger] nvme@[i]).timeline_spec() != timeline;
    #[cfg(not(feature = "nvme"))]
    let distinct = true;
    distinct
}

pub open(crate) spec fn nvme_pending_untouched(
    nvme: &NvmeStorage,
    before: &CacheCore,
    fp: CoreFootprint,
) -> bool {
    #[cfg(feature = "nvme")]
    let untouched = forall|i: int|
        0 <= i < nvme@.len() ==> (#[trigger] nvme@[i]).pending_untouched(before, fp);
    #[cfg(not(feature = "nvme"))]
    let untouched = true;
    untouched
}

pub open(crate) spec fn nvme_untouched(
    nvme: &NvmeStorage,
    before: &CacheCore,
    fp: CoreFootprint,
) -> bool {
    #[cfg(feature = "nvme")]
    let timeline_untouched = forall|i: int|
        0 <= i < nvme@.len() ==> !fp.touched_timelines.contains(
            (#[trigger] nvme@[i]).timeline_spec(),
        );
    #[cfg(not(feature = "nvme"))]
    let timeline_untouched = true;
    timeline_untouched && nvme_pending_untouched(nvme, before, fp)
}

pub(super) proof fn lemma_nvme_timeline_distinct_from_kind(
    nvme: &NvmeStorage,
    core: &CacheCore,
    tl: TimelineId,
)
    requires
        nvme_well_formed(nvme, core),
        (tl as int) < core.timelines_spec().kinds_spec().len(),
        !(core.timelines_spec().kinds_spec()[tl as int] is IoUring),
    ensures
        nvme_timeline_distinct(nvme, tl),
{
    #[cfg(feature = "nvme")]
    {
        assert forall|i: int| 0 <= i < nvme@.len() implies (#[trigger] nvme@[i]).timeline_spec()
            != tl by {
            assert(nvme@[i].well_formed(core));
            assert(core.timelines_spec().kinds_spec()[nvme@[i].timeline_spec() as int]
                == TimelineKind::IoUring);
        }
    }
}

#[cfg(feature = "nvme")]
pub(super) proof fn lemma_nvme_op_valid_facts(nvme: &NvmeBackend, core: &CacheCore, k: int)
    requires
        nvme.well_formed(core),
        0 <= k < nvme.pending_transfers_spec().len(),
        nvme.pending_transfers_spec()[k] is Some,
    ensures
        ({
            let op = nvme.pending_transfers_spec()[k]->Some_0;
            &&& op.hop.dst_frame.0 < core.frames_spec().metas_spec().len()
            &&& core.frames_spec().meta(op.hop.dst_frame).state == STATE_SEALING
            &&& core.frames_spec().frame(op.hop.dst_frame).token is None
            &&& core.active_lease_matches(op.hop.src_lease)
            &&& (op.hop.src_lease.slot_spec() as usize) < core.active_leases_spec().len()
            &&& core.active_leases_spec()[op.hop.src_lease.slot_spec() as int] is Some
        }),
{
    reveal(nvme_pending_valid);
    let op = nvme.pending_transfers_spec()[k]->Some_0;
    assert(op.valid(core, nvme.timeline_spec(), k));
}

#[cfg(feature = "nvme")]
pub(super) proof fn lemma_nvme_poll_untouched_siblings(
    old_nvme: Seq<NvmeBackend>,
    siblings: &NvmeStorage,
    polled: &NvmeBackend,
    ni: int,
    before: &CacheCore,
)
    requires
        0 <= ni < old_nvme.len(),
        old_nvme[ni] == *polled,
        siblings@ == old_nvme.remove(ni),
        forall|i: int| 0 <= i < old_nvme.len() ==> (#[trigger] old_nvme[i]).well_formed(before),
        forall|i: int, j: int|
            0 <= i < j < old_nvme.len() ==> {
                &&& (#[trigger] old_nvme[i]).tier_spec() != (#[trigger] old_nvme[j]).tier_spec()
                &&& old_nvme[i].arena_spec() != old_nvme[j].arena_spec()
                &&& old_nvme[i].timeline_spec() != old_nvme[j].timeline_spec()
            },
        nvme_pairwise_disjoint(old_nvme),
    ensures
        nvme_well_formed(siblings, before),
        nvme_untouched(siblings, before, polled.poll_footprint()),
{
    broadcast use vstd::iset::group_iset_lemmas;

    let fp = polled.poll_footprint();
    assert forall|i: int| 0 <= i < siblings@.len() implies {
        &&& (#[trigger] siblings@[i]).well_formed(before)
        &&& !fp.touched_timelines.contains(siblings@[i].timeline_spec())
        &&& siblings@[i].pending_untouched(before, fp)
    } by {
        let orig = if i < ni {
            i
        } else {
            i + 1
        };
        assert(siblings@[i] == old_nvme[orig]);
        if orig < ni {
            assert(old_nvme[orig].timeline_spec() != old_nvme[ni].timeline_spec());
            assert(nvme_pair_disjoint(&old_nvme[orig], &old_nvme[ni]));
        } else {
            assert(old_nvme[ni].timeline_spec() != old_nvme[orig].timeline_spec());
            assert(nvme_pair_disjoint(&old_nvme[ni], &old_nvme[orig]));
        }
        let pending = siblings@[i].pending_transfers_spec();
        let polled_pending = polled.pending_transfers_spec();
        assert forall|k: int| 0 <= k < pending.len() implies ((#[trigger] pending[k]) matches Some(
            op,
        ) ==> {
            &&& !fp.touched_in_flight_frames.contains(op.hop.dst_frame)
            &&& !fp.touched_internal_leases.contains(op.hop.src_lease.slot_spec())
        }) by {
            if let Some(op) = pending[k] {
                if fp.touched_in_flight_frames.contains(op.hop.dst_frame) {
                    let kp = choose|kp: int|
                        0 <= kp < polled_pending.len() && ((
                        #[trigger] polled_pending[kp]) matches Some(opp) && opp.hop.dst_frame
                            == op.hop.dst_frame);
                    if orig < ni {
                        assert(old_nvme[orig].pending_transfers_spec()[k] == Some(op));
                        assert(old_nvme[ni].pending_transfers_spec()[kp] == polled_pending[kp]);
                    } else {
                        assert(old_nvme[ni].pending_transfers_spec()[kp] == polled_pending[kp]);
                        assert(old_nvme[orig].pending_transfers_spec()[k] == Some(op));
                    }
                    assert(false);
                }
                if fp.touched_internal_leases.contains(op.hop.src_lease.slot_spec()) {
                    let kp = choose|kp: int|
                        0 <= kp < polled_pending.len() && ((
                        #[trigger] polled_pending[kp]) matches Some(opp)
                            && opp.hop.src_lease.slot_spec() == op.hop.src_lease.slot_spec());
                    if orig < ni {
                        assert(old_nvme[orig].pending_transfers_spec()[k] == Some(op));
                        assert(old_nvme[ni].pending_transfers_spec()[kp] == polled_pending[kp]);
                    } else {
                        assert(old_nvme[ni].pending_transfers_spec()[kp] == polled_pending[kp]);
                        assert(old_nvme[orig].pending_transfers_spec()[k] == Some(op));
                    }
                    assert(false);
                }
            }
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < siblings@.len() implies {
        &&& (#[trigger] siblings@[i]).tier_spec() != (#[trigger] siblings@[j]).tier_spec()
        &&& siblings@[i].arena_spec() != siblings@[j].arena_spec()
        &&& siblings@[i].timeline_spec() != siblings@[j].timeline_spec()
        &&& nvme_pair_disjoint(&siblings@[i], &siblings@[j])
    } by {
        let oi = if i < ni {
            i
        } else {
            i + 1
        };
        let oj = if j < ni {
            j
        } else {
            j + 1
        };
        assert(siblings@[i] == old_nvme[oi]);
        assert(siblings@[j] == old_nvme[oj]);
        assert(oi < oj);
    }
}

pub(super) proof fn lemma_preserve_nvme(
    before: &CacheCore,
    after: &CacheCore,
    fp: CoreFootprint,
    nvme: &NvmeStorage,
)
    requires
        before.well_formed(),
        after.well_formed(),
        core_transition(before, after, fp),
        nvme_well_formed(nvme, before),
        nvme_untouched(nvme, before, fp),
    ensures
        nvme_well_formed(nvme, after),
{
    #[cfg(feature = "nvme")]
    {
        assert forall|i: int| 0 <= i < nvme@.len() implies (#[trigger] nvme@[i]).well_formed(
            after,
        ) by {
            lemma_core_transition_preserves_nvme(before, after, fp, &nvme@[i]);
        }
    }
}

pub(super) proof fn lemma_preserve_nvme_tier_append(
    before: &CacheCore,
    after: &CacheCore,
    nvme: &NvmeStorage,
)
    requires
        before.well_formed(),
        after.well_formed(),
        nvme_well_formed(nvme, before),
        core_tier_append(before, after),
    ensures
        nvme_well_formed(nvme, after),
{
    #[cfg(feature = "nvme")]
    {
        assert forall|i: int| 0 <= i < nvme@.len() implies (#[trigger] nvme@[i]).well_formed(
            after,
        ) by {
            lemma_core_tier_append_preserves_nvme(before, after, &nvme@[i]);
        }
    }
}

pub open spec fn nvme_same_config(a: &NvmeStorage, b: &NvmeStorage) -> bool {
    #[cfg(feature = "nvme")]
    let ok = a@.len() == b@.len() && forall|n: int|
        0 <= n < b@.len() ==> {
            &&& (#[trigger] b@[n]).tier_spec() == a@[n].tier_spec()
            &&& b@[n].arena_spec() == a@[n].arena_spec()
            &&& b@[n].timeline_spec() == a@[n].timeline_spec()
            &&& b@[n].first_frame_spec() == a@[n].first_frame_spec()
            &&& b@[n].num_frames_spec() == a@[n].num_frames_spec()
        };
    #[cfg(not(feature = "nvme"))]
    let ok = true;
    ok
}

pub(super) proof fn lemma_nvme_same_config_trans(a: &NvmeStorage, b: &NvmeStorage, c: &NvmeStorage)
    requires
        nvme_same_config(a, b),
        nvme_same_config(b, c),
    ensures
        nvme_same_config(a, c),
{
    #[cfg(feature = "nvme")]
    {
        assert forall|n: int| 0 <= n < c@.len() implies {
            &&& (#[trigger] c@[n]).tier_spec() == a@[n].tier_spec()
            &&& c@[n].arena_spec() == a@[n].arena_spec()
            &&& c@[n].timeline_spec() == a@[n].timeline_spec()
            &&& c@[n].first_frame_spec() == a@[n].first_frame_spec()
            &&& c@[n].num_frames_spec() == a@[n].num_frames_spec()
        } by {
            assert(b@[n].tier_spec() == a@[n].tier_spec());
        }
    }
}

pub(super) proof fn lemma_nvme_same_config_timeline_distinct(
    a: &NvmeStorage,
    b: &NvmeStorage,
    tl: TimelineId,
)
    requires
        nvme_same_config(a, b),
        nvme_timeline_distinct(a, tl),
    ensures
        nvme_timeline_distinct(b, tl),
{
    #[cfg(feature = "nvme")]
    {
        assert forall|n: int| 0 <= n < b@.len() implies (#[trigger] b@[n]).timeline_spec()
            != tl by {
            assert(a@[n].timeline_spec() != tl);
        }
    }
}

pub open(crate) spec fn nvme_tier_spec(nvme: &NvmeStorage) -> Option<TierId> {
    #[cfg(feature = "nvme")]
    let tier = if nvme@.len() > 0 {
        Some(nvme@[0].tier_spec())
    } else {
        None
    };
    #[cfg(not(feature = "nvme"))]
    let tier = None;
    tier
}

#[cfg_attr(not(feature = "nvme"), allow(unused_variables))]
pub(super) fn nvme_tier(nvme: &NvmeStorage) -> (t: Option<TierId>)
    ensures
        t == nvme_tier_spec(nvme),
{
    #[cfg(feature = "nvme")]
    let tier = if nvme.len() > 0 {
        Some(nvme[0].tier_id())
    } else {
        None
    };
    #[cfg(not(feature = "nvme"))]
    let tier = None;
    tier
}

#[cfg(feature = "nvme")]
pub(super) fn nvme_index_for_tier(nvme: &NvmeStorage, tier: TierId) -> (r: Option<usize>)
    requires
        forall|i: int, j: int|
            0 <= i < j < nvme@.len() ==> (#[trigger] nvme@[i]).tier_spec() != (
            #[trigger] nvme@[j]).tier_spec(),
    ensures
        match r {
            Some(idx) => idx < nvme@.len() && nvme@[idx as int].tier_spec() == tier,
            None => forall|i: int|
                0 <= i < nvme@.len() ==> (#[trigger] nvme@[i]).tier_spec() != tier,
        },
{
    let mut i: usize = 0;
    while i < nvme.len()
        invariant
            i <= nvme@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] nvme@[k]).tier_spec() != tier,
        decreases nvme@.len() - i,
    {
        if nvme[i].tier_id().0 == tier.0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(feature = "nvme")]
pub(super) fn nvme_index_for_arena(nvme: &NvmeStorage, arena: ArenaId) -> (r: Option<usize>)
    requires
        forall|i: int, j: int|
            0 <= i < j < nvme@.len() ==> (#[trigger] nvme@[i]).arena_spec() != (
            #[trigger] nvme@[j]).arena_spec(),
    ensures
        match r {
            Some(idx) => idx < nvme@.len() && nvme@[idx as int].arena_spec() == arena,
            None => forall|i: int|
                0 <= i < nvme@.len() ==> (#[trigger] nvme@[i]).arena_spec() != arena,
        },
{
    let mut i: usize = 0;
    while i < nvme.len()
        invariant
            i <= nvme@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] nvme@[k]).arena_spec() != arena,
        decreases nvme@.len() - i,
    {
        if nvme[i].arena_id().0 == arena.0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(feature = "nvme")]
pub(super) fn nvme_index_for_frame(nvme: &NvmeStorage, frame: FrameId) -> (r: Option<usize>)
    ensures
        match r {
            Some(idx) => idx < nvme@.len() && nvme@[idx as int].owns(frame),
            None => forall|i: int| 0 <= i < nvme@.len() ==> !(#[trigger] nvme@[i]).owns(frame),
        },
{
    let mut i: usize = 0;
    while i < nvme.len()
        invariant
            i <= nvme@.len(),
            forall|k: int| 0 <= k < i ==> !(#[trigger] nvme@[k]).owns(frame),
        decreases nvme@.len() - i,
    {
        if nvme[i].owns_frame(frame) {
            return Some(i);
        }
        i += 1;
    }
    None
}

} // verus!
