#[cfg(all(feature = "rdma", verus_only))]
use super::nvme_storage::nvme_timeline_distinct;
use super::NvmeStorage;
#[cfg(verus_only)]
use crate::backends::device::core_tier_append;
#[cfg(verus_only)]
use crate::backends::host::HostBackend;
#[cfg(all(feature = "rdma", not(verus_only)))]
use crate::backends::rdma::peer::PeerSession;
#[cfg(all(feature = "rdma", verus_only))]
use crate::backends::rdma::peer::{lemma_pending_pull_frame_is_sealing, PeerSession};
#[cfg(all(feature = "rdma", verus_only))]
use crate::backends::rdma::{
    leases_free_of_share, lemma_core_transition_preserves_peer_session, peer_leases_disjoint,
    peer_pulls_disjoint,
};
#[cfg(verus_only)]
use crate::backends::{core_transition, CoreFootprint, DeviceBackend};
#[cfg(all(feature = "rdma", verus_only))]
use crate::frame::STATE_SEALING;
#[cfg(verus_only)]
use crate::kernel::CacheCore;
#[cfg(all(feature = "rdma", verus_only))]
use crate::spec::FrameId;
#[cfg(all(feature = "rdma", verus_only))]
use crate::timeline::TimelineKind;
#[cfg(all(feature = "rdma", verus_only))]
use transfer_core::domain::TransferShare;
use transfer_core::transport::ByteTransport;
use vstd::prelude::*;

/// Conditional RDMA peer collection (`Vec<PeerSession<T>>` under `feature = "rdma"`,
/// zero-sized `PhantomData<T>` when `rdma` is disabled).
#[cfg(feature = "rdma")]
pub type PeerStorage<T> = Vec<PeerSession<T>>;
#[cfg(not(feature = "rdma"))]
pub type PeerStorage<T> = core::marker::PhantomData<T>;

verus! {

pub(super) fn empty_peer_storage<T: ByteTransport>() -> (r: PeerStorage<T>)
    ensures
        #[cfg(feature = "rdma")]
        r@.len() == 0,
{
    #[cfg(feature = "rdma")]
    let r = Vec::new();
    #[cfg(not(feature = "rdma"))]
    let r = core::marker::PhantomData;
    r
}

#[cfg(feature = "rdma")]
pub open(crate) spec fn nvme_peer_pulls_disjoint(
    nvme: &NvmeStorage,
    pulls: Seq<crate::backends::rdma::peer::ParkedRdmaPull>,
) -> bool {
    #[cfg(feature = "nvme")]
    let ok = forall|n: int, k: int, j: int|
        0 <= n < nvme@.len() && 0 <= k < nvme@[n].pending_transfers_spec().len() && 0 <= j
            < pulls.len() ==> ((#[trigger] nvme@[n].pending_transfers_spec()[k]) matches Some(op)
            ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame);
    #[cfg(not(feature = "nvme"))]
    let ok = true;
    ok
}

#[cfg(feature = "rdma")]
pub open(crate) spec fn peer_session_compatible<T: ByteTransport, D: DeviceBackend>(
    core: &CacheCore,
    hosts: Seq<HostBackend>,
    devices: Seq<D>,
    nvme: &NvmeStorage,
    p: &PeerSession<T>,
) -> bool {
    &&& p.well_formed(core)
    &&& (forall|h: int|
        0 <= h < hosts.len() ==> p.rdma.timeline_id != (#[trigger] hosts[h]).timeline_spec())
    &&& (forall|d: int|
        0 <= d < devices.len() ==> p.rdma.timeline_id != (#[trigger] devices[d]).timeline_id_spec())
    &&& nvme_timeline_distinct(nvme, p.rdma.timeline_id)
    &&& nvme_peer_pulls_disjoint(nvme, p.pending_pulls@)
    &&& p.rdma.peer_node != core.node()
    &&& p.rdma.qp.peer() == p.rdma.peer_node
    &&& p.rdma.qp.pd_id() == p.rdma.window_pool.pd()
    &&& p.rdma.qp.source().well_formed()
    &&& p.rdma.qp.source().source().is_rdma_qp()
    &&& p.rdma.qp.source().node() != p.rdma.peer_node
}

#[cfg(feature = "rdma")]
pub open(crate) spec fn peers_pairwise_disjoint<T: ByteTransport>(
    peers: Seq<PeerSession<T>>,
) -> bool {
    forall|p: int, q: int|
        0 <= p < q < peers.len() ==> {
            let a = #[trigger] peers[p];
            let b = #[trigger] peers[q];
            &&& a.rdma.timeline_id != b.rdma.timeline_id
            &&& a.rdma.peer_node != b.rdma.peer_node
            &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
            &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
        }
}

pub open(crate) spec fn peer_storage_well_formed<T: ByteTransport, D: DeviceBackend>(
    peers: &PeerStorage<T>,
    core: &CacheCore,
    hosts: Seq<HostBackend>,
    devices: Seq<D>,
    nvme: &NvmeStorage,
) -> bool {
    #[cfg(feature = "rdma")]
    let valid = {
        &&& forall|i: int|
            #![trigger peers@[i]]
            0 <= i < peers@.len() ==> peer_session_compatible(
                core,
                hosts,
                devices,
                nvme,
                &peers@[i],
            )
        &&& peers_pairwise_disjoint(peers@)
    };
    #[cfg(not(feature = "rdma"))]
    let valid = true;
    valid
}

pub open(crate) spec fn peer_storage_timeline_distinct<T: ByteTransport>(
    peers: &PeerStorage<T>,
    tl: crate::spec::TimelineId,
) -> bool {
    #[cfg(feature = "rdma")]
    let ok = forall|i: int| 0 <= i < peers@.len() ==> (#[trigger] peers@[i]).rdma.timeline_id != tl;
    #[cfg(not(feature = "rdma"))]
    let ok = true;
    ok
}

pub open(crate) spec fn peer_storage_untouched<T: ByteTransport>(
    peers: &PeerStorage<T>,
    before: &CacheCore,
    fp: CoreFootprint,
) -> bool {
    #[cfg(feature = "rdma")]
    let untouched = forall|i: int|
        #![trigger peers@[i]]
        0 <= i < peers@.len() ==> {
            let p = peers@[i];
            &&& !fp.touched_timelines.contains(p.rdma.timeline_id)
            &&& p.rdma.pins_untouched(fp)
            &&& p.pending_pulls_untouched(fp)
        };
    #[cfg(not(feature = "rdma"))]
    let untouched = true;
    untouched
}

pub(super) proof fn lemma_peer_timeline_distinct_from_kind<T: ByteTransport>(
    peers: &PeerStorage<T>,
    core: &CacheCore,
    tl: crate::spec::TimelineId,
)
    requires
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(core),
        (tl as int) < core.timelines_spec().kinds_spec().len(),
        !(core.timelines_spec().kinds_spec()[tl as int] is RdmaQueuePair),
    ensures
        peer_storage_timeline_distinct(peers, tl),
{
    #[cfg(feature = "rdma")]
    {
        reveal(PeerSession::well_formed);
        assert forall|i: int| 0 <= i < peers@.len() implies (#[trigger] peers@[i]).rdma.timeline_id
            != tl by {
            assert(peers@[i].rdma.well_formed(core));
            assert(core.timelines_spec().kinds_spec()[peers@[i].rdma.timeline_id as int] == (
            TimelineKind::RdmaQueuePair { peer_node: peers@[i].rdma.peer_node }));
        }
    }
}

pub(super) proof fn lemma_peer_pulls_untouched_not_checked_out_sealing<T: ByteTransport>(
    peers: &PeerStorage<T>,
    before: &CacheCore,
    fp: CoreFootprint,
)
    requires
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(before),
        #[cfg(feature = "rdma")]
        forall|f: FrameId| #[trigger]
            fp.touched_in_flight_frames.contains(f) && f.0 < before.frames_spec().metas_spec().len()
                ==> (before.frames_spec().frame(f).token is Some || before.frames_spec().meta(
                f,
            ).state != STATE_SEALING),
    ensures
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).pending_pulls_untouched(fp),
{
    #[cfg(feature = "rdma")]
    {
        assert forall|i: int| 0 <= i < peers@.len() implies (
        #[trigger] peers@[i]).pending_pulls_untouched(fp) by {
            assert forall|k: int|
                0 <= k
                    < peers@[i].pending_pulls@.len() implies !fp.touched_in_flight_frames.contains(
                (#[trigger] peers@[i].pending_pulls@[k]).pull.handle.frame,
            ) by {
                lemma_pending_pull_frame_is_sealing(&peers@[i], before, k);
            }
        }
    }
}

#[cfg(feature = "nvme")]
pub(super) proof fn lemma_peer_pulls_untouched_by_nvme_poll<T: ByteTransport>(
    peers: &PeerStorage<T>,
    nvme: &NvmeStorage,
    ni: int,
)
    requires
        0 <= ni < nvme@.len(),
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> nvme_peer_pulls_disjoint(
                nvme,
                (#[trigger] peers@[i]).pending_pulls@,
            ),
    ensures
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).pending_pulls_untouched(
                nvme@[ni].poll_footprint(),
            ),
{
    #[cfg(feature = "rdma")]
    {
        broadcast use vstd::iset::group_iset_lemmas;

        let fp = nvme@[ni].poll_footprint();
        let pending = nvme@[ni].pending_transfers_spec();
        assert forall|i: int| 0 <= i < peers@.len() implies (
        #[trigger] peers@[i]).pending_pulls_untouched(fp) by {
            assert forall|k: int|
                0 <= k
                    < peers@[i].pending_pulls@.len() implies !fp.touched_in_flight_frames.contains(
                (#[trigger] peers@[i].pending_pulls@[k]).pull.handle.frame,
            ) by {
                let f = peers@[i].pending_pulls@[k].pull.handle.frame;
                if fp.touched_in_flight_frames.contains(f) {
                    let s = choose|s: int|
                        0 <= s < pending.len() && ((#[trigger] pending[s]) matches Some(op)
                            && op.hop.dst_frame == f);
                    assert(nvme@[ni].pending_transfers_spec()[s] == pending[s]);
                    assert(false);
                }
            }
        }
    }
}

pub(super) proof fn lemma_preserve_peer_storage<T: ByteTransport>(
    before: &CacheCore,
    after: &CacheCore,
    fp: CoreFootprint,
    peers: &PeerStorage<T>,
)
    requires
        before.well_formed(),
        after.well_formed(),
        core_transition(before, after, fp),
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(before),
        peer_storage_untouched(peers, before, fp),
    ensures
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(after),
{
    #[cfg(feature = "rdma")]
    {
        assert forall|i: int| 0 <= i < peers@.len() implies (#[trigger] peers@[i]).well_formed(
            after,
        ) by {
            lemma_core_transition_preserves_peer_session(before, after, fp, &peers@[i]);
        }
    }
}

pub(super) proof fn lemma_preserve_peer_storage_tier_append<T: ByteTransport>(
    before: &CacheCore,
    after: &CacheCore,
    peers: &PeerStorage<T>,
)
    requires
        before.well_formed(),
        after.well_formed(),
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(before),
        core_tier_append(before, after),
    ensures
        #[cfg(feature = "rdma")]
        forall|i: int|
            0 <= i < peers@.len() ==> (#[trigger] peers@[i]).well_formed(after),
{
    #[cfg(feature = "rdma")]
    {
        assert forall|i: int| 0 <= i < peers@.len() implies (#[trigger] peers@[i]).well_formed(
            after,
        ) by {
            peers@[i].lemma_core_tier_append_preserves_peer(before, after);
        }
    }
}

} // verus!
