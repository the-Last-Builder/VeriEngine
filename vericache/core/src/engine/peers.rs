#![cfg_attr(verus_only, verifier::loop_isolation(false))]
//! Verified multi-peer RDMA session integration on `CacheEngine<T, D>`:
//! dynamic peer add/remove, multi-arena fetch/grant/pull, non-blocking
//! `start_pull_from_grant` / `try_complete_pull` / `try_complete_ready_pulls`,
//! explicit batch admission (`grant_fetch_batch_explicit`), full-duplex CQ
//! pumping, cooperative-first MW revocation, and QP error/reset/reconnect.
#[cfg(verus_only)]
use super::nvme_storage::{
    lemma_preserve_nvme, nvme_compatible, nvme_timeline_distinct, nvme_well_formed,
};
#[cfg(verus_only)]
use super::peer_storage::{peer_session_compatible, peers_pairwise_disjoint};
use super::CacheEngine;
#[cfg(verus_only)]
use super::{devices_well_formed, hosts_well_formed};
#[cfg(verus_only)]
use crate::backends::host::lemma_core_transition_preserves_host;
use crate::backends::rdma::peer::{
    FetchBatchPulls, FetchGrantOutcome, FetchOutcome, PeerMessage, PeerProgress, PeerSession,
    PendingInboundGrant, ServeOutcome,
};
use crate::backends::rdma::protocol::{ControlPayload, ReadGrantMeta, ReadReleaseMeta};
use crate::backends::rdma::pull::PullTarget;
use crate::backends::rdma::rdma_error;
use crate::backends::rdma::RegisteredSlab;
#[cfg(verus_only)]
use crate::backends::rdma::{
    lemma_core_transition_preserves_peer_session, lemma_foreign_shares_trans,
    lemma_peer_core_step_retiring_except, lemma_peer_core_step_to_retiring,
    lemma_peer_core_step_trans_retire_new_init, lemma_peer_leases_disjoint_sym,
    lemma_peer_pulls_disjoint_sym, lemma_peer_step_footprint_with_pins,
    lemma_peer_step_preserves_sibling_session, lemma_peer_step_retiring_footprint_with_pins,
    lemma_peer_step_retiring_preserves_sibling_session, peer_core_step, peer_core_step_except,
    peer_core_step_retiring, peer_foreign_shares_preserved, peer_leases_disjoint,
    peer_pulls_disjoint, peer_step_with_pins, peer_step_with_pins_set,
};
#[cfg(verus_only)]
use crate::backends::{core_transition, lemma_core_wf_facts};
use crate::backends::{BackendResult, DeviceBackend, DeviceStream};
#[cfg(verus_only)]
use crate::frame::*;
use crate::kernel::*;
use crate::provenance::ValueCertificate;
#[cfg(verus_only)]
use crate::provenance::{complete_receipts, replica_valid};
use crate::spec::*;
#[cfg(verus_only)]
use foundation::tracked::knowledge_of;
use transfer::context::*;
#[cfg(verus_only)]
use transfer::domain::NodeId;
use transfer::rdma;
#[cfg(verus_only)]
use transfer::transport::GrantKind;
use transfer::transport::{ByteTransport, ChannelError, GrantTag, Statement};
#[cfg(verus_only)]
use vericache_kernel::compose::*;
use vericache_kernel::spi::*;
use vstd::prelude::*;

verus! {

/// Pending `READ_GRANT` received from a remote donor, ready for either blocking
/// `pull_with_grant_from` or non-blocking `start_pull_from_grant` + `try_complete_pull`.
pub struct PendingReadGrant {
    pub(crate) core_id: Option<u64>,
    pub(crate) peer_timeline: TimelineId,
    pub(crate) connection_epoch: u64,
    pub(crate) tag: GrantTag,
    pub(crate) meta: ReadGrantMeta,
    pub(crate) cap: rdma::RemoteCapability,
    pub(crate) share: Tracked<ShareCap>,
    pub(crate) statement: Tracked<Statement>,
    pub(crate) cert: Ghost<ValueCertificate>,
    pub(crate) revoked: Tracked<RevokedMap>,
    pub(crate) version_binding: Tracked<Option<VersionBinding>>,
}

impl PendingReadGrant {
    pub fn tag(&self) -> (tag: GrantTag)
        ensures
            tag == self.tag_spec(),
    {
        self.tag
    }

    pub fn meta(&self) -> (meta: ReadGrantMeta)
        ensures
            meta == self.meta_spec(),
    {
        self.meta
    }

    pub open(crate) spec fn tag_spec(&self) -> GrantTag {
        self.tag
    }

    pub open(crate) spec fn meta_spec(&self) -> ReadGrantMeta {
        self.meta
    }

    pub(crate) fn matches_connection<T: ByteTransport>(&self, peer: &PeerSession<T>) -> bool {
        self.core_id == peer.rdma.core_id && self.peer_timeline == peer.rdma.timeline_id
            && self.connection_epoch == peer.reconnect_epoch
    }

    pub(crate) fn into_pending(self) -> (grant: PendingInboundGrant)
        ensures
            grant.tag == self.tag,
            grant.meta == self.meta,
            grant.cap == self.cap,
            grant.share == self.share,
            grant.statement == self.statement,
            grant.cert == self.cert,
            grant.revoked == self.revoked,
            grant.version_binding == self.version_binding,
    {
        PendingInboundGrant {
            tag: self.tag,
            meta: self.meta,
            cap: self.cap,
            share: self.share,
            statement: self.statement,
            cert: self.cert,
            revoked: self.revoked,
            version_binding: self.version_binding,
        }
    }

    pub open(crate) spec fn valid_for_peer<T: ByteTransport, D: DeviceBackend>(
        &self,
        engine: &CacheEngine<T, D>,
        peer_idx: int,
    ) -> bool {
        &&& 0 <= peer_idx < engine.peers_spec()@.len()
        &&& engine.peers_spec()@[peer_idx].channel.received().contains_key(self.tag)
        &&& engine.peers_spec()@[peer_idx].channel.received()[self.tag] == (GrantKind::ReadShare {
            slot: self.cap.slot_ref(),
            share_id: self.share@.share(),
        })
        &&& self.statement@.valid(engine.core_spec().instance_id(), engine.core_spec().node())
        &&& self.statement@.knows.set() == knowledge_of(
            engine.core_spec().node(),
            self.statement@.closure(),
        )
        &&& self.cap.well_formed()
        &&& self.cap.slot_ref().loc.node == engine.peers_spec()@[peer_idx].rdma.peer_node
        &&& self.cap.access() == rdma::RemoteAccess::ReadOnly
        &&& self.cap.share() == Some(self.share@.share())
        &&& self.cap.slot_ref() == self.cert@.slot
        &&& self.cert@.slot.is_full()
        &&& self.cert@.bytes.len() == self.meta.frame_size
        &&& self.share@.is_fenced()
        &&& self.share@.instance_id() == engine.core_spec().instance_id()
        &&& self.share@.loc() == self.cap.slot_ref().loc
        &&& self.share@.frontier().last_writer == Some(self.cert@.writer)
        &&& transfer::transport::covers(self.share@.frontier(), self.statement@.closure())
        &&& self.revoked@.instance_id() == engine.core_spec().instance_id()
        &&& crate::provenance::complete_receipts_map(self.statement@.submitted)
        &&& crate::backends::rdma::protocol::statement_replica_valid(
            self.statement@.submitted,
            self.statement@.succeeded,
            self.revoked@,
            self.statement@.facts,
            self.cert@,
        )
        &&& (self.version_binding@ matches Some(b) && b.instance_id()
            == cluster_version_instance_id() && b.key() == (
            self.meta.version.origin_node as NodeId,
            self.meta.version.seq,
        ) && b.value() == self.cert@.bytes)
    }
}

/// High-level event returned by `CacheEngine::poll_peer_event_from`.
pub enum DistributedEvent {
    Control(ControlPayload),
    ReadGrant(PendingReadGrant),
    ReadReleased { tag: GrantTag, meta: ReadReleaseMeta, was_active: bool },
    Unexpected,
}

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    /// Re-establish all host, device (including pending async puts), NVMe, and
    /// sibling peer invariants after a single peer step with `peer_core_step`
    /// and `peer_foreign_shares_preserved`.
    pub(super) fn restore_after_peer_step(
        &mut self,
        peer_idx: usize,
        Ghost(before): Ghost<CacheCore>,
        Ghost(before_peers): Ghost<Seq<PeerSession<T>>>,
        Tracked(instance): Tracked<&TransferInstance>,
    )
        requires
            before.well_formed(),
            before.has_version_registry(),
            old(self).core_spec().well_formed(),
            old(self).core_spec().has_version_registry(),
            old(self).core_spec().all_versions_bound(),
            instance.id() == old(self).core_spec().instance_id(),
            (peer_idx as int) < old(self).peers_spec()@.len(),
            old(self).peers_spec()@.len() == before_peers.len(),
            forall|j: int|
                0 <= j < before_peers.len() && j != peer_idx as int ==> (#[trigger] old(
                    self,
                ).peers_spec()@[j]) == before_peers[j],
            forall|j: int|
                #![trigger before_peers[j]]
                0 <= j < before_peers.len() ==> peer_session_compatible(
                    &before,
                    old(self).hosts_spec()@,
                    old(self).devices_spec()@,
                    &old(self).nvme_spec(),
                    &before_peers[j],
                ),
            peers_pairwise_disjoint(before_peers),
            old(self).peers_spec()@[peer_idx as int].well_formed(&old(self).core_spec()),
            old(self).peers_spec()@[peer_idx as int].rdma.timeline_id
                == before_peers[peer_idx as int].rdma.timeline_id,
            old(self).peers_spec()@[peer_idx as int].rdma.qp.peer() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma.peer_node,
            old(self).peers_spec()@[peer_idx as int].rdma.qp.pd_id() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma.window_pool.pd(),
            old(self).peers_spec()@[peer_idx as int].rdma.qp.source().well_formed(),
            old(self).peers_spec()@[peer_idx as int].rdma.qp.source().source().is_rdma_qp(),
            peer_core_step(
                &before,
                &old(self).core_spec(),
                old(self).peers_spec()@[peer_idx as int].rdma.timeline_id,
            ),
            old(self).peers_spec()@[peer_idx as int].pending_pulls@
                == before_peers[peer_idx as int].pending_pulls@ || old(
                self,
            ).peers_spec()@[peer_idx as int].pending_pull_frames().subset_of(
                before_peers[peer_idx as int].pending_pull_frames(),
            ) || (forall|i: int|
                0 <= i < old(self).peers_spec()@[peer_idx as int].pending_pulls@.len() ==> {
                    let f = (#[trigger] old(
                        self,
                    ).peers_spec()@[peer_idx as int].pending_pulls@[i]).pull.handle.frame;
                    before_peers[peer_idx as int].pending_pull_frames().contains(f) || (f.0
                        < before.frames_spec().metas_spec().len() && before.frames_spec().meta(
                        f,
                    ).state == STATE_EMPTY)
                }),
            peer_foreign_shares_preserved(
                &before,
                &old(self).core_spec(),
                before_peers[peer_idx as int].rdma.active_leases@,
                old(self).peers_spec()@[peer_idx as int].rdma.active_leases@,
            ),
            old(self).host_ctx_spec().ready(
                old(self).core_spec().instance_id(),
                old(self).core_spec().node(),
            ),
            hosts_well_formed(old(self).hosts_spec()@, &old(self).host_ctx_spec(), &before),
            devices_well_formed(
                old(self).devices_spec()@,
                old(self).hosts_spec()@,
                old(self).pending_device_bindings_spec()@,
                &before,
            ),
            nvme_compatible(
                &old(self).nvme_spec(),
                &before,
                old(self).hosts_spec()@,
                old(self).devices_spec()@,
            ),
            super::arenas_well_formed(
                old(self).arenas_spec()@,
                &before,
                old(self).hosts_spec()@,
                old(self).devices_spec()@,
                &old(self).nvme_spec(),
            ),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec() == old(self).core_spec().frames_spec(),
            final(self).core_spec().timelines_spec() == old(self).core_spec().timelines_spec(),
            final(self).core_spec().ledger_spec() == old(self).core_spec().ledger_spec(),
    {
        proof {
            lemma_peer_core_step_to_retiring(
                &before,
                &self.core,
                self.peers@[peer_idx as int].rdma.timeline_id,
                ISet::empty(),
            );
        }
        self.restore_after_peer_step_retiring(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Ghost(ISet::empty()),
            Tracked(instance),
        );
    }

    fn prove_hosts_sources_fresh(&self, Tracked(instance): Tracked<&TransferInstance>)
        requires
            self.core.well_formed(),
            instance.id() == self.core.instance_id(),
            forall|h: int|
                0 <= h < self.hosts@.len() ==> {
                    let s = (#[trigger] self.hosts@[h]).ctx_spec().source@;
                    &&& s.well_formed()
                    &&& s.id() == self.core.instance_id()
                    &&& s.node() == self.core.node()
                },
        ensures
            forall|h: int|
                0 <= h < self.hosts@.len() ==> source_fresh_for_ledger(
                    (#[trigger] self.hosts@[h]).ctx_spec().source@,
                    self.core.ledger_spec()@,
                ),
    {
        let mut h_idx: usize = 0;
        while h_idx < self.hosts.len()
            invariant
                h_idx <= self.hosts@.len(),
                self.core.well_formed(),
                instance.id() == self.core.instance_id(),
                forall|h: int|
                    0 <= h < self.hosts@.len() ==> {
                        let s = (#[trigger] self.hosts@[h]).ctx_spec().source@;
                        &&& s.well_formed()
                        &&& s.id() == self.core.instance_id()
                        &&& s.node() == self.core.node()
                    },
                forall|h: int|
                    0 <= h < h_idx ==> source_fresh_for_ledger(
                        (#[trigger] self.hosts@[h]).ctx_spec().source@,
                        self.core.ledger_spec()@,
                    ),
            decreases self.hosts@.len() - h_idx,
        {
            let _host = &self.hosts[h_idx];
            proof {
                _host.ctx.source.borrow().lemma_all_future_unsubmitted(
                    instance,
                    &self.core.borrow_ledger().submitted,
                );
            }
            h_idx += 1;
        }
    }

    pub(super) fn restore_after_peer_step_retiring(
        &mut self,
        peer_idx: usize,
        Ghost(before): Ghost<CacheCore>,
        Ghost(before_peers): Ghost<Seq<PeerSession<T>>>,
        Ghost(retired): Ghost<ISet<FrameId>>,
        Tracked(instance): Tracked<&TransferInstance>,
    )
        requires
            before.well_formed(),
            before.has_version_registry(),
            old(self).core_spec().well_formed(),
            old(self).core_spec().has_version_registry(),
            old(self).core_spec().all_versions_bound(),
            instance.id() == old(self).core_spec().instance_id(),
            (peer_idx as int) < old(self).peers_spec()@.len(),
            old(self).peers_spec()@.len() == before_peers.len(),
            forall|j: int|
                0 <= j < before_peers.len() && j != peer_idx as int ==> (#[trigger] old(
                    self,
                ).peers_spec()@[j]) == before_peers[j],
            forall|j: int|
                #![trigger before_peers[j]]
                0 <= j < before_peers.len() ==> peer_session_compatible(
                    &before,
                    old(self).hosts_spec()@,
                    old(self).devices_spec()@,
                    &old(self).nvme_spec(),
                    &before_peers[j],
                ),
            peers_pairwise_disjoint(before_peers),
            old(self).peers_spec()@[peer_idx as int].well_formed(&old(self).core_spec()),
            old(self).peers_spec()@[peer_idx as int].rdma.timeline_id
                == before_peers[peer_idx as int].rdma.timeline_id,
            old(self).peers_spec()@[peer_idx as int].rdma.qp.peer() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma.peer_node,
            old(self).peers_spec()@[peer_idx as int].rdma.qp.pd_id() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma.window_pool.pd(),
            old(self).peers_spec()@[peer_idx as int].rdma.qp.source().well_formed(),
            old(self).peers_spec()@[peer_idx as int].rdma.qp.source().source().is_rdma_qp(),
            peer_core_step_retiring(
                &before,
                &old(self).core_spec(),
                old(self).peers_spec()@[peer_idx as int].rdma.timeline_id,
                retired,
            ),
            forall|f: FrameId| #[trigger]
                retired.contains(f)
                    ==> before_peers[peer_idx as int].pending_pull_frames().contains(f),
            old(self).peers_spec()@[peer_idx as int].pending_pulls@
                == before_peers[peer_idx as int].pending_pulls@ || old(
                self,
            ).peers_spec()@[peer_idx as int].pending_pull_frames().subset_of(
                before_peers[peer_idx as int].pending_pull_frames(),
            ) || (forall|i: int|
                0 <= i < old(self).peers_spec()@[peer_idx as int].pending_pulls@.len() ==> {
                    let f = (#[trigger] old(
                        self,
                    ).peers_spec()@[peer_idx as int].pending_pulls@[i]).pull.handle.frame;
                    before_peers[peer_idx as int].pending_pull_frames().contains(f) || (f.0
                        < before.frames_spec().metas_spec().len() && before.frames_spec().meta(
                        f,
                    ).state == STATE_EMPTY)
                }),
            peer_foreign_shares_preserved(
                &before,
                &old(self).core_spec(),
                before_peers[peer_idx as int].rdma.active_leases@,
                old(self).peers_spec()@[peer_idx as int].rdma.active_leases@,
            ),
            old(self).host_ctx_spec().ready(
                old(self).core_spec().instance_id(),
                old(self).core_spec().node(),
            ),
            hosts_well_formed(old(self).hosts_spec()@, &old(self).host_ctx_spec(), &before),
            devices_well_formed(
                old(self).devices_spec()@,
                old(self).hosts_spec()@,
                old(self).pending_device_bindings_spec()@,
                &before,
            ),
            nvme_compatible(
                &old(self).nvme_spec(),
                &before,
                old(self).hosts_spec()@,
                old(self).devices_spec()@,
            ),
            super::arenas_well_formed(
                old(self).arenas_spec()@,
                &before,
                old(self).hosts_spec()@,
                old(self).devices_spec()@,
                &old(self).nvme_spec(),
            ),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(self).core_spec().frames_spec() == old(self).core_spec().frames_spec(),
            final(self).core_spec().timelines_spec() == old(self).core_spec().timelines_spec(),
            final(self).core_spec().ledger_spec() == old(self).core_spec().ledger_spec(),
    {
        hide(CacheCore::well_formed);
        let ghost rdma_tl = self.peers@[peer_idx as int].rdma.timeline_id;
        let ghost before_leases = before_peers[peer_idx as int].rdma.active_leases@;
        let ghost after_leases = self.peers@[peer_idx as int].rdma.active_leases@;
        let ghost fp = peer_step_with_pins_set(rdma_tl, retired, before_leases);
        proof {
            reveal(peer_core_step_retiring);
            reveal(core_transition);
            lemma_core_wf_facts(&self.core);
            lemma_core_wf_facts(&before);
            assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                let s = (#[trigger] self.hosts@[h]).ctx_spec().source@;
                &&& s.well_formed()
                &&& s.id() == self.core.instance_id()
                &&& s.node() == self.core.node()
            } by {
                assert(self.hosts@[h].well_formed(&before));
            }
        }
        self.prove_hosts_sources_fresh(Tracked(instance));
        proof {
            reveal(peer_core_step_retiring);
            reveal(core_transition);
            reveal(crate::backends::rdma::peer::pending_pulls_valid_state);
            lemma_core_wf_facts(&self.core);
            lemma_core_wf_facts(&before);
            assert(before_peers[peer_idx as int].well_formed(&before));
            assert(self.core.timelines_spec().kinds_spec() == before.timelines_spec().kinds_spec());
            assert(self.peers@[peer_idx as int].rdma.peer_node
                == before_peers[peer_idx as int].rdma.peer_node);
            self.host_ctx.source.borrow().lemma_all_future_unsubmitted(
                instance,
                &self.core.borrow_ledger().submitted,
            );
            lemma_peer_step_retiring_footprint_with_pins(
                &before,
                &self.core,
                rdma_tl,
                retired,
                before_leases,
                after_leases,
            );
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).well_formed(&self.core) by {
                assert(peer_session_compatible(
                    &before,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                    &before_peers[peer_idx as int],
                ));
                lemma_core_transition_preserves_host(&before, &self.core, fp, &self.hosts@[h]);
            }
            assert(peer_session_compatible(
                &before,
                self.hosts@,
                self.devices@,
                &self.nvme,
                &before_peers[peer_idx as int],
            ));
            #[cfg(feature = "nvme")]
            {
                assert(fp.touched_internal_leases.is_empty());
                assert forall|n: int| 0 <= n < self.nvme@.len() implies (
                #[trigger] self.nvme@[n]).pending_untouched(&before, fp) by {
                    let pending = self.nvme@[n].pending_transfers_spec();
                    assert forall|k: int| 0 <= k < pending.len() implies ((
                    #[trigger] pending[k]) matches Some(op)
                        ==> !fp.touched_in_flight_frames.contains(op.hop.dst_frame)) by {
                        if let Some(op) = pending[k] {
                            if fp.touched_in_flight_frames.contains(op.hop.dst_frame) {
                                assert(retired.contains(op.hop.dst_frame));
                                let j = choose|j: int|
                                    0 <= j < before_peers[peer_idx as int].pending_pulls@.len() && (
                                    #[trigger] before_peers[peer_idx as int].pending_pulls@[j]).pull.handle.frame
                                        == op.hop.dst_frame;
                                assert(self.nvme@[n].pending_transfers_spec()[k] == Some(op));
                                assert(before_peers[peer_idx as int].pending_pulls@[j].pull.handle.frame
                                    != op.hop.dst_frame);
                            }
                        }
                    }
                }
            }
            assert(fp.touched_timelines =~= ISet::empty().insert(rdma_tl));
            lemma_preserve_nvme(&before, &self.core, fp, &self.nvme);
            assert forall|j: int| 0 <= j < self.peers@.len() && j != peer_idx as int implies {
                &&& (#[trigger] self.peers@[j]).well_formed(&self.core)
                &&& peer_leases_disjoint(self.peers@[j].rdma.active_leases@, after_leases)
                &&& peer_leases_disjoint(after_leases, self.peers@[j].rdma.active_leases@)
                &&& peer_pulls_disjoint(
                    self.peers@[j].pending_pulls@,
                    self.peers@[peer_idx as int].pending_pulls@,
                )
                &&& peer_pulls_disjoint(
                    self.peers@[peer_idx as int].pending_pulls@,
                    self.peers@[j].pending_pulls@,
                )
            } by {
                assert(self.peers@[j] == before_peers[j]);
                assert(peer_session_compatible(
                    &before,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                    &before_peers[j],
                ));
                if j < peer_idx as int {
                    assert(before_peers[j].rdma.timeline_id != rdma_tl);
                    assert(peer_leases_disjoint(
                        before_peers[j].rdma.active_leases@,
                        before_leases,
                    ));
                    assert(peer_pulls_disjoint(
                        before_peers[j].pending_pulls@,
                        before_peers[peer_idx as int].pending_pulls@,
                    ));
                } else {
                    assert(rdma_tl != before_peers[j].rdma.timeline_id);
                    assert(peer_leases_disjoint(
                        before_leases,
                        before_peers[j].rdma.active_leases@,
                    ));
                    lemma_peer_leases_disjoint_sym(
                        before_leases,
                        before_peers[j].rdma.active_leases@,
                    );
                    assert(peer_pulls_disjoint(
                        before_peers[peer_idx as int].pending_pulls@,
                        before_peers[j].pending_pulls@,
                    ));
                    lemma_peer_pulls_disjoint_sym(
                        before_peers[peer_idx as int].pending_pulls@,
                        before_peers[j].pending_pulls@,
                    );
                }
                lemma_peer_step_retiring_preserves_sibling_session(
                    &before,
                    &self.core,
                    rdma_tl,
                    retired,
                    before_leases,
                    after_leases,
                    &self.peers@[j],
                );
                assert forall|a_i: int, b_i: int|
                    0 <= a_i < self.peers@[j].pending_pulls@.len() && 0 <= b_i
                        < self.peers@[peer_idx as int].pending_pulls@.len() implies (
                #[trigger] self.peers@[j].pending_pulls@[a_i]).pull.handle.frame != (
                #[trigger] self.peers@[peer_idx as int].pending_pulls@[b_i]).pull.handle.frame by {
                    let b_entry = self.peers@[peer_idx as int].pending_pulls@[b_i];
                    if before_peers[peer_idx as int].pending_pull_frames().contains(
                        b_entry.pull.handle.frame,
                    ) {
                        let k = choose|k: int|
                            0 <= k < before_peers[peer_idx as int].pending_pulls@.len()
                                && before_peers[peer_idx as int].pending_pulls@[k].pull.handle.frame
                                == b_entry.pull.handle.frame;
                        assert(before_peers[j].pending_pulls@[a_i].pull.handle.frame
                            != before_peers[peer_idx as int].pending_pulls@[k].pull.handle.frame);
                    } else {
                        assert(before.frames_spec().meta(
                            before_peers[j].pending_pulls@[a_i].pull.handle.frame,
                        ).state == STATE_SEALING);
                    }
                }
                lemma_peer_pulls_disjoint_sym(
                    self.peers@[j].pending_pulls@,
                    self.peers@[peer_idx as int].pending_pulls@,
                );
            }
            assert forall|p: int, q: int| 0 <= p < q < self.peers@.len() implies {
                let a = #[trigger] self.peers@[p];
                let b = #[trigger] self.peers@[q];
                &&& a.rdma.timeline_id != b.rdma.timeline_id
                &&& a.rdma.peer_node != b.rdma.peer_node
                &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
                &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
            } by {
                if p == peer_idx as int {
                    assert(self.peers@[q] == before_peers[q]);
                    assert(self.peers@[q].well_formed(&self.core));
                } else if q == peer_idx as int {
                    assert(self.peers@[p] == before_peers[p]);
                    assert(self.peers@[p].well_formed(&self.core));
                } else {
                    assert(self.peers@[p] == before_peers[p]);
                    assert(self.peers@[q] == before_peers[q]);
                }
            }
            assert forall|i: int|
                #![trigger self.peers@[i]]
                0 <= i < self.peers@.len() implies peer_session_compatible(
                &self.core,
                self.hosts@,
                self.devices@,
                &self.nvme,
                &self.peers@[i],
            ) by {
                if i == peer_idx as int {
                    assert(peer_session_compatible(
                        &before,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                        &before_peers[peer_idx as int],
                    ));
                    #[cfg(feature = "nvme")]
                    {
                        reveal(crate::backends::nvme::nvme_pending_valid);
                        assert forall|n: int, k: int, j: int|
                            0 <= n < self.nvme@.len() && 0 <= k
                                < self.nvme@[n].pending_transfers_spec().len() && 0 <= j
                                < self.peers@[i].pending_pulls@.len() implies ((
                        #[trigger] self.nvme@[n].pending_transfers_spec()[k]) matches Some(op)
                            ==> op.hop.dst_frame != (
                        #[trigger] self.peers@[i].pending_pulls@[j]).pull.handle.frame) by {
                            if let Some(op) = self.nvme@[n].pending_transfers_spec()[k] {
                                let entry = self.peers@[i].pending_pulls@[j];
                                if before_peers[i].pending_pull_frames().contains(
                                    entry.pull.handle.frame,
                                ) {
                                    let old_j = choose|old_j: int|
                                        0 <= old_j < before_peers[i].pending_pulls@.len()
                                            && before_peers[i].pending_pulls@[old_j].pull.handle.frame
                                            == entry.pull.handle.frame;
                                    assert(op.hop.dst_frame
                                        != before_peers[i].pending_pulls@[old_j].pull.handle.frame);
                                } else {
                                    assert(self.nvme@[n].well_formed(&before));
                                    assert(before.frames_spec().meta(op.hop.dst_frame).state
                                        == STATE_SEALING);
                                }
                            }
                        }
                    }
                } else {
                    assert(self.peers@[i] == before_peers[i]);
                    assert(peer_session_compatible(
                        &before,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                        &before_peers[i],
                    ));
                    assert(self.peers@[i].well_formed(&self.core));
                }
            }
            assert forall|f: FrameId| #[trigger]
                fp.touched_in_flight_frames.contains(f) && f.0
                    < before.frames_spec().metas_spec().len() implies before.frames_spec().frame(
                f,
            ).token is None by {
                assert(before_peers[peer_idx as int].pending_pull_frames().contains(f));
                let idx = choose|idx: int|
                    0 <= idx < before_peers[peer_idx as int].pending_pulls@.len()
                        && before_peers[peer_idx as int].pending_pulls@[idx].pull.handle.frame == f;
                assert(before_peers[peer_idx as int].pending_pulls@[idx].valid(
                    &before_peers[peer_idx as int].rdma,
                    &before_peers[peer_idx as int].channel,
                    &before,
                ));
            }
        }
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                self.core == old(self).core,
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                self.pending_device_bindings == old(self).pending_device_bindings,
                before.well_formed(),
                self.core.well_formed(),
                self.core.has_version_registry(),
                self.core.all_versions_bound(),
                before.has_version_registry(),
                before.instance_id() == self.core.instance_id(),
                instance.id() == self.core.instance_id(),
                core_transition(&before, &self.core, fp),
                peer_core_step_retiring(&before, &self.core, rdma_tl, retired),
                forall|f: FrameId| #[trigger]
                    fp.touched_in_flight_frames.contains(f) && f.0
                        < before.frames_spec().metas_spec().len() ==> before.frames_spec().frame(
                        f,
                    ).token is None,
                peer_session_compatible(
                    &before,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                    &before_peers[peer_idx as int],
                ),
                devices_well_formed(
                    self.devices@,
                    self.hosts@,
                    self.pending_device_bindings@,
                    &before,
                ),
                forall|k: int|
                    0 <= k < di ==> {
                        let c = #[trigger] self.devices@[k];
                        &&& c.well_formed(&self.core)
                        &&& c.pending_put_bindings_covered(self.pending_device_bindings@)
                    },
            decreases self.devices@.len() - di,
        {
            proof {
                self.devices@[di as int].lemma_device_layout(&before);
            }
            self.devices[di].stream().lemma_source_fresh(
                Tracked(instance),
                Tracked(&self.core.borrow_ledger().submitted),
            );
            proof {
                reveal(peer_core_step_retiring);
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                assert(self.core.frames_spec().consistent(self.core.kernel_view())) by {
                    reveal(CacheCore::well_formed);
                }
                lemma_core_wf_facts(&before);
                assert forall|f: FrameId|
                    f.0 < before.frames_spec().metas_spec().len() && FrameTable::is_in_flight_state(
                        (#[trigger] before.frames_spec().meta(f)).state,
                    ) && before.frames_spec().frame(
                        f,
                    ).token is Some implies self.core.frames_spec().ghosts_spec()@.contains_key(
                    f.0 as nat,
                ) && self.core.frames_spec().ghosts_spec()@[f.0 as nat]
                    == before.frames_spec().frame(f) by {
                    assert(!fp.touched_in_flight_frames.contains(f));
                    assert(f.0 < self.core.frames_spec().metas_spec().len());
                    assert(self.core.frames_spec().frame(f) == before.frames_spec().frame(f));
                }
                let ghost pre_core = self.core;
                let tracked (frame_ghosts, ledger) = self.core.borrow_frame_ghosts_and_ledger();
                self.devices@[di as int].prove_pending_destinations_preserved(
                    &before,
                    frame_ghosts,
                    ledger,
                    instance,
                );
                assert(self.core == pre_core);
                assert(self.devices@[di as int].timeline_id_spec() != rdma_tl);
                assert(fp.touched_timelines =~= ISet::empty().insert(rdma_tl));
                self.devices@[di as int].preserve_across_core_transition_with_bindings(
                    &before,
                    &self.core,
                    self.core.borrow_version_registry(),
                    self.pending_device_bindings.borrow(),
                    fp,
                );
            }
            di += 1;
        }
        proof {
            reveal(FrameTable::same_layout);
            assert(super::arenas_well_formed(
                self.arenas@,
                &self.core,
                self.hosts@,
                self.devices@,
                &self.nvme,
            ));
        }
    }

    /// Attach a freshly-connected `PeerSession<T>` (`active_leases@.len() == 0`)
    /// with distinct `timeline_id` and `peer_node`.
    pub fn add_peer(&mut self, peer: PeerSession<T>) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
            old(self).core_spec().has_version_registry(),
            peer_session_compatible(
                &old(self).core_spec(),
                old(self).hosts_spec()@,
                old(self).devices_spec()@,
                &old(self).nvme_spec(),
                &peer,
            ),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            r.is_ok() ==> final(self).peers_spec()@ == old(self).peers_spec()@.push(peer),
            r.is_err() ==> *final(self) == *old(self),
    {
        if !self.matches_peer(&peer) {
            return Err(CoreError::InvalidArgument);
        }
        if !peer.rdma.active_leases.is_empty() || !peer.pending_pulls.is_empty() {
            return Err(CoreError::WouldConflict);
        }
        let mut i = 0;
        while i < self.peers.len()
            invariant
                *self == *old(self),
                self.well_formed(),
                i <= self.peers@.len(),
                forall|j: int|
                    0 <= j < i ==> {
                        let existing = #[trigger] self.peers@[j];
                        &&& existing.rdma.timeline_id != peer.rdma.timeline_id
                        &&& existing.rdma.peer_node != peer.rdma.peer_node
                    },
            decreases self.peers@.len() - i,
        {
            let existing = &self.peers[i];
            if existing.rdma.timeline_id == peer.rdma.timeline_id || existing.rdma.peer_node
                == peer.rdma.peer_node {
                return Err(CoreError::WouldConflict);
            }
            i += 1;
        }
        let ghost before_peers = self.peers@;
        self.peers.push(peer);
        proof {
            assert forall|p: int, q: int| 0 <= p < q < self.peers@.len() implies {
                let a = #[trigger] self.peers@[p];
                let b = #[trigger] self.peers@[q];
                &&& a.rdma.timeline_id != b.rdma.timeline_id
                &&& a.rdma.peer_node != b.rdma.peer_node
                &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
                &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
            } by {
                if q < before_peers.len() {
                    assert(self.peers@[p] == before_peers[p]);
                    assert(self.peers@[q] == before_peers[q]);
                } else {
                    assert(self.peers@[p] == before_peers[p]);
                    assert(self.peers@[q].rdma.active_leases@.len() == 0);
                    assert(self.peers@[q].pending_pulls@.len() == 0);
                }
            }
        }
        Ok(())
    }

    /// Detach a peer after its remote leases, in-flight pulls, and pending grants have drained.
    pub fn remove_peer(&mut self, peer_idx: usize) -> (r: Result<PeerSession<T>, CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            peers_pairwise_disjoint(final(self).peers_spec()@),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).host_ctx_spec() == old(self).host_ctx_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).pending_device_bindings_spec() == old(self).pending_device_bindings_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            match r {
                Ok(peer) => {
                    &&& peer_idx < old(self).peers_spec()@.len()
                    &&& peer == old(self).peers_spec()@[peer_idx as int]
                    &&& peer.rdma_spec().active_leases_spec()@.len() == 0
                    &&& final(self).peers_spec()@ == old(self).peers_spec()@.remove(peer_idx as int)
                    &&& peer_session_compatible(
                        &final(self).core_spec(),
                        final(self).hosts_spec()@,
                        final(self).devices_spec()@,
                        &final(self).nvme_spec(),
                        &peer,
                    )
                },
                Err(CoreError::InvalidArgument) => peer_idx >= old(self).peers_spec()@.len()
                    && *final(self) == *old(self),
                Err(CoreError::WouldConflict) => peer_idx < old(self).peers_spec()@.len()
                    && *final(self) == *old(self),
                Err(_) => false,
            },
    {
        hide(CacheCore::well_formed);
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        let peer = &self.peers[peer_idx];
        if !peer.rdma.active_leases.is_empty() || peer.rdma.cq.in_flight_count() != 0
            || !peer.pending_inbound_grants.is_empty() || !peer.pending_pulls.is_empty() {
            return Err(CoreError::WouldConflict);
        }
        let ghost before_peers = self.peers@;
        let removed = self.peers.remove(peer_idx);
        proof {
            assert forall|i: int|
                #![trigger self.peers@[i]]
                0 <= i < self.peers@.len() implies peer_session_compatible(
                &self.core,
                self.hosts@,
                self.devices@,
                &self.nvme,
                &self.peers@[i],
            ) by {
                let prior = if i < peer_idx {
                    i
                } else {
                    i + 1
                };
                assert(self.peers@[i] == before_peers[prior]);
            }
            assert forall|p: int, q: int| 0 <= p < q < self.peers@.len() implies {
                let a = #[trigger] self.peers@[p];
                let b = #[trigger] self.peers@[q];
                &&& a.rdma.timeline_id != b.rdma.timeline_id
                &&& a.rdma.peer_node != b.rdma.peer_node
                &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
                &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
            } by {
                let old_p = if p < peer_idx {
                    p
                } else {
                    p + 1
                };
                let old_q = if q < peer_idx {
                    q
                } else {
                    q + 1
                };
                assert(0 <= old_p < old_q < before_peers.len());
                assert(self.peers@[p] == before_peers[old_p]);
                assert(self.peers@[q] == before_peers[old_q]);
            }
        }
        Ok(removed)
    }

    pub fn peer_count(&self) -> (n: usize)
        ensures
            n == self.peers_spec()@.len(),
    {
        self.peers.len()
    }

    pub fn find_peer_index(&self, peer_node: u64) -> (r: Option<usize>)
        ensures
            match r {
                Some(idx) => (idx as int) < self.peers_spec()@.len()
                    && self.peers_spec()@[idx as int].rdma_spec().peer_node_spec()
                    == peer_node as NodeId,
                None => forall|i: int|
                    0 <= i < self.peers_spec()@.len() ==> (
                    #[trigger] self.peers_spec()@[i]).rdma_spec().peer_node_spec()
                        != peer_node as NodeId,
            },
    {
        let mut i: usize = 0;
        while i < self.peers.len()
            invariant
                i <= self.peers@.len(),
                forall|j: int|
                    0 <= j < i ==> (#[trigger] self.peers@[j]).rdma.peer_node
                        != peer_node as NodeId,
            decreases self.peers@.len() - i,
        {
            if self.peers[i].rdma.peer_node == peer_node {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub fn send_control_to(
        &mut self,
        peer_idx: usize,
        payload: ControlPayload,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        match self.peers[peer_idx].send_control(&self.core, payload, Tracked(instance)) {
            Ok(value) => Ok(value),
            Err(ChannelError::InvalidFrame) => Err(CoreError::InvalidArgument),
            Err(_) => Err(rdma_error(rdma::RdmaError(-1))),
        }
    }

    pub fn send_fetch_request_to(
        &mut self,
        peer_idx: usize,
        arena: ArenaId,
        key: ObjectKey,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<u64, CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        if self.peers[peer_idx].next_request_id == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        match self.peers[peer_idx].send_fetch_request(&self.core, arena, key, Tracked(instance)) {
            Ok(value) => Ok(value),
            Err(ChannelError::InvalidFrame) => Err(CoreError::InvalidArgument),
            Err(_) => Err(rdma_error(rdma::RdmaError(-1))),
        }
    }

    pub fn send_fetch_batch_to(
        &mut self,
        peer_idx: usize,
        reqs: &[(ArenaId, ObjectKey)],
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<u64, CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            r matches Ok(base) ==> base == old(
                self,
            ).peers_spec()@[peer_idx as int].next_request_id_spec() && base + reqs.len()
                <= u64::MAX,
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        match self.peers[peer_idx].send_fetch_batch(&self.core, reqs, Tracked(instance)) {
            Ok(value) => Ok(value),
            Err(ChannelError::InvalidFrame) => Err(CoreError::InvalidArgument),
            Err(_) => Err(rdma_error(rdma::RdmaError(-1))),
        }
    }

    pub fn serve_fetch_request_for_peer(
        &mut self,
        peer_idx: usize,
        tier: TierId,
        request_id: u64,
        key: ObjectKey,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<ServeOutcome, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if self.peers[peer_idx].next_grant_tag == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].serve_fetch_request(
            &mut self.core,
            tier,
            request_id,
            key,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn serve_fetch_request_multi_for_peer(
        &mut self,
        peer_idx: usize,
        primary_tier: TierId,
        fallback_tier: Option<TierId>,
        request_id: u64,
        key: ObjectKey,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<ServeOutcome, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if primary_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(tier) = fallback_tier {
            if tier.as_index() >= self.core.tier_count() {
                return Err(CoreError::InvalidArgument);
            }
        }
        if self.peers[peer_idx].next_grant_tag == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].serve_fetch_request_multi(
            &mut self.core,
            primary_tier,
            fallback_tier,
            request_id,
            key,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn poll_peer_event_from(
        &mut self,
        peer_idx: usize,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<DistributedEvent, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            r matches Ok(DistributedEvent::ReadGrant(ref g)) ==> g.valid_for_peer(
                final(self),
                peer_idx as int,
            ),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        let ghost before_peers = self.peers@;
        let msg = match self.peers[peer_idx].recv_message(&self.core, Tracked(instance)) {
            Ok(m) => m,
            Err(_) => return Err(rdma_error(rdma::RdmaError(-1))),
        };
        match msg {
            PeerMessage::Control { payload, .. } => Ok(DistributedEvent::Control(payload)),
            PeerMessage::ReadGrant {
                tag,
                meta,
                cap,
                share,
                statement,
                cert,
                revoked,
                version_binding,
            } => Ok(
                DistributedEvent::ReadGrant(
                    PendingReadGrant {
                        core_id: self.peers[peer_idx].rdma.core_id,
                        peer_timeline: self.peers[peer_idx].rdma.timeline_id,
                        connection_epoch: self.peers[peer_idx].reconnect_epoch,
                        tag,
                        meta,
                        cap,
                        share,
                        statement,
                        cert,
                        revoked,
                        version_binding,
                    },
                ),
            ),
            PeerMessage::ReadRelease { tag, meta, share, statement } => {
                let ghost before = self.core;
                let res = self.peers[peer_idx].handle_read_release(
                    &mut self.core,
                    tag,
                    share,
                    statement,
                    Tracked(instance),
                );
                self.restore_after_peer_step(
                    peer_idx,
                    Ghost(before),
                    Ghost(before_peers),
                    Tracked(instance),
                );
                match res {
                    Ok(()) => Ok(DistributedEvent::ReadReleased { tag, meta, was_active: true }),
                    Err(CoreError::InvalidArgument) => {
                        Ok(DistributedEvent::ReadReleased { tag, meta, was_active: false })
                    },
                    Err(e) => Err(e),
                }
            },
            PeerMessage::Unexpected => Ok(DistributedEvent::Unexpected),
        }
    }

    /// Non-blocking start of an RDMA READ / GPUDirect RDMA pull from a received
    /// `PendingReadGrant`, parking the in-flight pull inside `self.peers[peer_idx].pending_pulls`.
    pub fn start_pull_from_grant(
        &mut self,
        peer_idx: usize,
        req_id: u64,
        arena: ArenaId,
        key: ObjectKey,
        dst_tier: TierId,
        target: PullTarget,
        grant: PendingReadGrant,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            grant.valid_for_peer(old(self), peer_idx as int),
            old(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().ready(),
            old(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is ReadyToSend,
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if !grant.matches_connection(&self.peers[peer_idx]) {
            return Err(CoreError::InvalidArgument);
        }
        if let Err(e) = self.check_pull_target(peer_idx, dst_tier, target) {
            let ghost before = self.core;
            let ghost before_peers = self.peers@;
            self.peers[peer_idx].discard_read_grant(
                &mut self.core,
                grant.into_pending(),
                Tracked(instance),
            );
            self.restore_after_peer_step(
                peer_idx,
                Ghost(before),
                Ghost(before_peers),
                Tracked(instance),
            );
            return Err(e);
        }
        if self.peers[peer_idx].rdma.qp.effective_max_rd_atomic_exec() == 0 {
            let ghost before = self.core;
            let ghost before_peers = self.peers@;
            self.peers[peer_idx].discard_read_grant(
                &mut self.core,
                grant.into_pending(),
                Tracked(instance),
            );
            self.restore_after_peer_step(
                peer_idx,
                Ghost(before),
                Ghost(before_peers),
                Tracked(instance),
            );
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].start_pull_from_grant(
            &mut self.core,
            req_id,
            arena,
            key,
            dst_tier,
            target,
            grant.into_pending(),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    /// Non-blocking completion attempt for a single parked pull identified by `request_id`.
    /// Flushes GDR BAR1 visibility via `complete_gdr_slot` before publishing GPU pulls.
    pub fn try_complete_pull(
        &mut self,
        peer_idx: usize,
        request_id: u64,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<Option<FetchOutcome>, CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let ghost retired = self.peers@[peer_idx as int].pending_pull_frames();
        let res = self.peers[peer_idx].try_complete_pull(
            &mut self.core,
            request_id,
            Tracked(instance),
        );
        self.restore_after_peer_step_retiring(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Ghost(retired),
            Tracked(instance),
        );
        res
    }

    /// Non-blockingly poll CQ and complete every ready parked pull on `peer_idx`.
    pub fn try_complete_ready_pulls(
        &mut self,
        peer_idx: usize,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<Vec<(u64, ArenaId, ObjectKey, FetchOutcome)>, CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let ghost retired = self.peers@[peer_idx as int].pending_pull_frames();
        let res = self.peers[peer_idx].try_complete_ready_pulls(&mut self.core, Tracked(instance));
        self.restore_after_peer_step_retiring(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Ghost(retired),
            Tracked(instance),
        );
        res
    }

    pub fn pull_with_grant_from(
        &mut self,
        peer_idx: usize,
        key: ObjectKey,
        dst_tier: TierId,
        target: PullTarget,
        grant: PendingReadGrant,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<FetchOutcome, CoreError>)
        requires
            old(self).well_formed(),
            grant.valid_for_peer(old(self), peer_idx as int),
            old(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().ready(),
            old(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is ReadyToSend,
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        self.check_pull_target(peer_idx, dst_tier, target)?;
        if !grant.matches_connection(&self.peers[peer_idx]) || grant.meta.key != key {
            return Err(CoreError::InvalidArgument);
        }
        if self.peers[peer_idx].rdma.qp.effective_max_rd_atomic_exec() == 0 {
            return Err(CoreError::InvalidArgument);
        }
        if grant.meta.frame_size != self.core.registered_tier_frame_size(dst_tier) as u64 {
            return Err(CoreError::InvalidArgument);
        }
        let PendingReadGrant {
            tag,
            meta,
            cap,
            share,
            statement,
            cert,
            revoked,
            version_binding,
            ..
        } = grant;
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let ghost orig_share_frontier = share@.frontier();
        self.peers[peer_idx].reap_pending_pull_completions(&self.core);
        let pull = match self.peers[peer_idx].fetch_post_pull(
            &mut self.core,
            key,
            dst_tier,
            target,
            meta,
            &cap,
            share,
            statement,
            cert,
            revoked,
            Tracked(instance),
        ) {
            Ok(p) => p,
            Err((e, sh)) => {
                self.peers[peer_idx].fetch_release_grant(
                    &self.core,
                    tag,
                    meta.request_id,
                    sh,
                    Tracked(instance),
                );
                self.restore_after_peer_step(
                    peer_idx,
                    Ghost(before),
                    Ghost(before_peers),
                    Tracked(instance),
                );
                return Err(e);
            },
        };
        let ghost after_post = self.core;
        let ghost after_post_leases = self.peers@[peer_idx as int].rdma.active_leases@;
        let ghost pull_frame = pull.handle.frame;
        let tracked vb = version_binding.get().tracked_unwrap();
        let res = self.peers[peer_idx].fetch_complete_pull(
            &mut self.core,
            tag,
            meta.request_id,
            pull,
            Tracked(vb),
            Ghost(orig_share_frontier),
            Tracked(instance),
        );
        proof {
            lemma_peer_core_step_trans_retire_new_init(
                &before,
                &after_post,
                &self.core,
                self.peers@[peer_idx as int].rdma.timeline_id,
                pull_frame,
            );
            lemma_foreign_shares_trans(
                &before,
                &after_post,
                &self.core,
                before_peers[peer_idx as int].rdma.active_leases@,
                after_post_leases,
                self.peers@[peer_idx as int].rdma.active_leases@,
            );
        }
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn fetch_batch_from_peer(
        &mut self,
        peer_idx: usize,
        dst_tier: TierId,
        target: PullTarget,
        grants: Vec<PendingReadGrant>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (res: Result<FetchBatchPulls, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len(),
            old(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().ready(),
            old(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is ReadyToSend,
            instance.id() == old(self).core_spec().instance_id(),
            forall|i: int|
                0 <= i < grants.len() ==> (#[trigger] grants[i]).valid_for_peer(
                    old(self),
                    peer_idx as int,
                ),
            forall|i: int, j: int|
                0 <= i < j < grants.len() ==> (#[trigger] grants[i]).tag_spec() != (
                #[trigger] grants[j]).tag_spec(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            res matches Ok(r) ==> r.results.len() + r.pending.len() == grants.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        self.check_pull_target(peer_idx, dst_tier, target)?;
        if self.peers[peer_idx].rdma.qp.effective_max_rd_atomic_exec() == 0 {
            return Err(CoreError::InvalidArgument);
        }
        let count = grants.len();
        let ghost original = grants@;
        let mut input = grants.into_iter();
        let mut pending: Vec<PendingInboundGrant> = Vec::with_capacity(count);
        while pending.len() < count
            invariant
                *self == *old(self),
                self.well_formed(),
                peer_idx < self.peers@.len(),
                self.peers@[peer_idx as int].rdma.qp.ready(),
                self.peers@[peer_idx as int].rdma.qp.state() is ReadyToSend,
                pending.len() <= count == original.len(),
                vstd::std_specs::iter::IteratorSpec::remaining(&input) == original.skip(
                    pending.len() as int,
                ),
                forall|i: int|
                    0 <= i < pending.len() ==> {
                        let g = #[trigger] pending[i];
                        &&& g.tag == original[i].tag
                        &&& g.valid(
                            &self.core,
                            &self.peers@[peer_idx as int].channel,
                            self.peers@[peer_idx as int].rdma.peer_node,
                        )
                    },
                forall|i: int|
                    0 <= i < count ==> (#[trigger] original[i]).valid_for_peer(
                        self,
                        peer_idx as int,
                    ),
            decreases count - pending.len(),
        {
            let grant = input.next().unwrap();
            if !grant.matches_connection(&self.peers[peer_idx]) {
                return Err(CoreError::InvalidArgument);
            }
            pending.push(grant.into_pending());
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let r = self.peers[peer_idx].fetch_batch_from_grants(
            &mut self.core,
            dst_tier,
            target,
            pending,
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        Ok(r)
    }

    pub fn fetch_from_peer(
        &mut self,
        peer_idx: usize,
        key: ObjectKey,
        dst_tier: TierId,
        target: PullTarget,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<FetchOutcome, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        self.check_pull_target(peer_idx, dst_tier, target)?;
        if self.peers[peer_idx].next_request_id == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        if self.peers[peer_idx].rdma.qp.effective_max_rd_atomic_exec() == 0 {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].fetch_remote_frame(
            &mut self.core,
            key,
            dst_tier,
            target,
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn fetch_from_peer_duplex(
        &mut self,
        peer_idx: usize,
        serve_tier: TierId,
        pd: Option<&rdma::ProtectionDomain>,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        key: ObjectKey,
        dst_tier: TierId,
        target: PullTarget,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<FetchOutcome, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                &&& (pd matches Some(pr) ==> pr.id() == p.rdma_spec().window_pool_spec().pd()
                    && pr.node() == old(self).core_spec().node())
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        self.check_pull_target(peer_idx, dst_tier, target)?;
        if self.peers[peer_idx].next_request_id == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        if let Some(pd) = pd {
            self.check_peer_pd(peer_idx, pd)?;
        }
        if self.peers[peer_idx].rdma.qp.effective_max_rd_atomic_exec() == 0 {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].fetch_remote_frame_duplex(
            &mut self.core,
            serve_tier,
            pd,
            tokens,
            key,
            dst_tier,
            target,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn fetch_from_peer_duplex_multi(
        &mut self,
        peer_idx: usize,
        primary_serve_tier: TierId,
        fallback_serve_tier: Option<TierId>,
        pd: Option<&rdma::ProtectionDomain>,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        key: ObjectKey,
        dst_tier: TierId,
        target: PullTarget,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<FetchOutcome, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                &&& (pd matches Some(pr) ==> pr.id() == p.rdma_spec().window_pool_spec().pd()
                    && pr.node() == old(self).core_spec().node())
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if primary_serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(tier) = fallback_serve_tier {
            if tier.as_index() >= self.core.tier_count() {
                return Err(CoreError::InvalidArgument);
            }
        }
        self.check_pull_target(peer_idx, dst_tier, target)?;
        if self.peers[peer_idx].next_request_id == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        if let Some(pd) = pd {
            self.check_peer_pd(peer_idx, pd)?;
        }
        if self.peers[peer_idx].rdma.qp.effective_max_rd_atomic_exec() == 0 {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].fetch_remote_frame_duplex_multi(
            &mut self.core,
            primary_serve_tier,
            fallback_serve_tier,
            pd,
            tokens,
            key,
            dst_tier,
            target,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn poll_peer_progress(
        &mut self,
        peer_idx: usize,
        serve_tier: TierId,
        pd: Option<&rdma::ProtectionDomain>,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PeerProgress, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                &&& (pd matches Some(pr) ==> pr.id() == p.rdma_spec().window_pool_spec().pd()
                    && pr.node() == old(self).core_spec().node())
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            peer_idx < old(self).peers_spec()@.len()
                ==> final(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma_spec().qp_spec(),
            forall|j: int|
                0 <= j < old(self).peers_spec()@.len() && j != peer_idx as int ==> (
                #[trigger] final(self).peers_spec()@[j]) == old(self).peers_spec()@[j],
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(pd) = pd {
            self.check_peer_pd(peer_idx, pd)?;
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].poll_progress(
            &mut self.core,
            serve_tier,
            pd,
            tokens,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn poll_all_peers_progress(
        &mut self,
        serve_tier: TierId,
        replenish: bool,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PeerProgress, CoreError>)
        requires
            old(self).well_formed(),
            forall|i: int|
                0 <= i < old(self).peers_spec()@.len() ==> {
                    let p = #[trigger] old(self).peers_spec()@[i];
                    &&& p.rdma_spec().qp_spec().ready()
                    &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        if serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        self.check_all_peers_ready()?;
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() implies (#[trigger] self.peers@[i])
                == old(self).peers_spec()@[i] by {}
        }
        let mut total = PeerProgress::empty();
        let mut idx: usize = 0;
        while idx < self.peers.len()
            invariant
                idx <= self.peers@.len(),
                self.well_formed(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.peers@.len() == old(self).peers@.len(),
                self.core.node_id_spec() == old(self).core.node_id_spec(),
                self.core.instance_id() == old(self).core.instance_id(),
                forall|i: int|
                    0 <= i < self.peers@.len() ==> {
                        let p = #[trigger] self.peers@[i];
                        &&& p.rdma_spec().qp_spec() == old(self).peers@[i].rdma_spec().qp_spec()
                        &&& p.rdma_spec().qp_spec().ready()
                        &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                    },
                instance.id() == self.core.instance_id(),
                shares.well_formed(),
                shares.id() == old(shares).id(),
                shares.node() == old(shares).node(),
                shares.id() == self.core.instance_id(),
                shares.node() == self.core.node(),
                forall|k: int|
                    0 <= k < tokens@.len() ==> (#[trigger] tokens@[k])@.well_formed()
                        && tokens@[k]@.source().is_rdma_qp() && tokens@[k]@.node()
                        == self.core.node(),
            decreases self.peers@.len() - idx,
        {
            let ghost before = self.core;
            let ghost before_peers = self.peers@;
            let res = if replenish {
                let pd_clone = self.peers[idx].rdma.qp.protection_domain().clone_ref();
                self.peers[idx].poll_progress(
                    &mut self.core,
                    serve_tier,
                    Some(&pd_clone),
                    tokens,
                    Tracked(shares),
                    Tracked(instance),
                )
            } else {
                self.peers[idx].poll_progress(
                    &mut self.core,
                    serve_tier,
                    None,
                    tokens,
                    Tracked(shares),
                    Tracked(instance),
                )
            };
            self.restore_after_peer_step(
                idx,
                Ghost(before),
                Ghost(before_peers),
                Tracked(instance),
            );
            let p = res?;
            total.accumulate(p);
            idx += 1;
        }
        Ok(total)
    }

    pub fn poll_peer_progress_multi(
        &mut self,
        peer_idx: usize,
        primary_serve_tier: TierId,
        fallback_serve_tier: Option<TierId>,
        pd: Option<&rdma::ProtectionDomain>,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PeerProgress, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                &&& (pd matches Some(pr) ==> pr.id() == p.rdma_spec().window_pool_spec().pd()
                    && pr.node() == old(self).core_spec().node())
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            peer_idx < old(self).peers_spec()@.len()
                ==> final(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma_spec().qp_spec(),
            forall|j: int|
                0 <= j < old(self).peers_spec()@.len() && j != peer_idx as int ==> (
                #[trigger] final(self).peers_spec()@[j]) == old(self).peers_spec()@[j],
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if primary_serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(tier) = fallback_serve_tier {
            if tier.as_index() >= self.core.tier_count() {
                return Err(CoreError::InvalidArgument);
            }
        }
        if let Some(pd) = pd {
            self.check_peer_pd(peer_idx, pd)?;
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].poll_progress_multi(
            &mut self.core,
            primary_serve_tier,
            fallback_serve_tier,
            pd,
            tokens,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn poll_all_peers_progress_multi(
        &mut self,
        primary_serve_tier: TierId,
        fallback_serve_tier: Option<TierId>,
        replenish: bool,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PeerProgress, CoreError>)
        requires
            old(self).well_formed(),
            forall|i: int|
                0 <= i < old(self).peers_spec()@.len() ==> {
                    let p = #[trigger] old(self).peers_spec()@[i];
                    &&& p.rdma_spec().qp_spec().ready()
                    &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        if primary_serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        if let Some(tier) = fallback_serve_tier {
            if tier.as_index() >= self.core.tier_count() {
                return Err(CoreError::InvalidArgument);
            }
        }
        self.check_all_peers_ready()?;
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() implies (#[trigger] self.peers@[i])
                == old(self).peers_spec()@[i] by {}
        }
        let mut total = PeerProgress::empty();
        let mut idx: usize = 0;
        while idx < self.peers.len()
            invariant
                idx <= self.peers@.len(),
                self.well_formed(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.peers@.len() == old(self).peers@.len(),
                self.core.node_id_spec() == old(self).core.node_id_spec(),
                self.core.instance_id() == old(self).core.instance_id(),
                forall|i: int|
                    0 <= i < self.peers@.len() ==> {
                        let p = #[trigger] self.peers@[i];
                        &&& p.rdma_spec().qp_spec() == old(self).peers@[i].rdma_spec().qp_spec()
                        &&& p.rdma_spec().qp_spec().ready()
                        &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                    },
                instance.id() == self.core.instance_id(),
                shares.well_formed(),
                shares.id() == old(shares).id(),
                shares.node() == old(shares).node(),
                shares.id() == self.core.instance_id(),
                shares.node() == self.core.node(),
                forall|k: int|
                    0 <= k < tokens@.len() ==> (#[trigger] tokens@[k])@.well_formed()
                        && tokens@[k]@.source().is_rdma_qp() && tokens@[k]@.node()
                        == self.core.node(),
            decreases self.peers@.len() - idx,
        {
            let ghost before = self.core;
            let ghost before_peers = self.peers@;
            let res = if replenish {
                let pd_clone = self.peers[idx].rdma.qp.protection_domain().clone_ref();
                self.peers[idx].poll_progress_multi(
                    &mut self.core,
                    primary_serve_tier,
                    fallback_serve_tier,
                    Some(&pd_clone),
                    tokens,
                    Tracked(shares),
                    Tracked(instance),
                )
            } else {
                self.peers[idx].poll_progress_multi(
                    &mut self.core,
                    primary_serve_tier,
                    fallback_serve_tier,
                    None,
                    tokens,
                    Tracked(shares),
                    Tracked(instance),
                )
            };
            self.restore_after_peer_step(
                idx,
                Ghost(before),
                Ghost(before_peers),
                Tracked(instance),
            );
            let p = res?;
            total.accumulate(p);
            idx += 1;
        }
        Ok(total)
    }

    /// Pump one peer's CQ and protocol frames. Inbound fetch requests remain queued for
    /// caller admission via `take_inbound_fetches`.
    pub fn pump_peer_nonblocking(
        &mut self,
        peer_idx: usize,
        pd: Option<&rdma::ProtectionDomain>,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PeerProgress, CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let peer = old(self).peers_spec()@[peer_idx as int];
                &&& peer.rdma_spec().qp_spec().ready()
                &&& peer.rdma_spec().qp_spec().state() is ReadyToSend
                &&& (pd matches Some(p) ==> p.id() == peer.rdma_spec().window_pool_spec().pd()
                    && p.node() == old(self).core_spec().node())
            },
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            peer_idx < old(self).peers_spec()@.len()
                ==> final(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec() == old(
                self,
            ).peers_spec()@[peer_idx as int].rdma_spec().qp_spec(),
            forall|j: int|
                0 <= j < old(self).peers_spec()@.len() && j != peer_idx as int ==> (
                #[trigger] final(self).peers_spec()@[j]) == old(self).peers_spec()@[j],
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if let Some(pd) = pd {
            self.check_peer_pd(peer_idx, pd)?;
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].pump_nonblocking(
            &mut self.core,
            pd,
            tokens,
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn pump_all_peers_nonblocking(
        &mut self,
        replenish: bool,
        tokens: &mut Vec<Tracked<EventSourceToken>>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<PeerProgress, CoreError>)
        requires
            old(self).well_formed(),
            forall|i: int|
                0 <= i < old(self).peers_spec()@.len() ==> {
                    let p = #[trigger] old(self).peers_spec()@[i];
                    &&& p.rdma_spec().qp_spec().ready()
                    &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                },
            instance.id() == old(self).core_spec().instance_id(),
            forall|k: int|
                0 <= k < old(tokens)@.len() ==> (#[trigger] old(tokens)@[k])@.well_formed() && old(
                    tokens,
                )@[k]@.source().is_rdma_qp() && old(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            forall|k: int|
                0 <= k < final(tokens)@.len() ==> (#[trigger] final(tokens)@[k])@.well_formed()
                    && final(tokens)@[k]@.source().is_rdma_qp() && final(tokens)@[k]@.node() == old(
                    self,
                ).core_spec().node(),
    {
        hide(CacheCore::well_formed);
        self.check_all_peers_ready()?;
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() implies (#[trigger] self.peers@[i])
                == old(self).peers_spec()@[i] by {}
        }
        let mut total = PeerProgress::empty();
        let mut idx: usize = 0;
        while idx < self.peers.len()
            invariant
                idx <= self.peers@.len(),
                self.well_formed(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.peers@.len() == old(self).peers@.len(),
                self.core.node_id_spec() == old(self).core.node_id_spec(),
                self.core.instance_id() == old(self).core.instance_id(),
                forall|i: int|
                    0 <= i < self.peers@.len() ==> {
                        let p = #[trigger] self.peers@[i];
                        &&& p.rdma_spec().qp_spec() == old(self).peers@[i].rdma_spec().qp_spec()
                        &&& p.rdma_spec().qp_spec().ready()
                        &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                    },
                instance.id() == self.core.instance_id(),
                forall|k: int|
                    0 <= k < tokens@.len() ==> (#[trigger] tokens@[k])@.well_formed()
                        && tokens@[k]@.source().is_rdma_qp() && tokens@[k]@.node()
                        == self.core.node(),
            decreases self.peers@.len() - idx,
        {
            let ghost before = self.core;
            let ghost before_peers = self.peers@;
            let res = if replenish {
                let pd_clone = self.peers[idx].rdma.qp.protection_domain().clone_ref();
                self.peers[idx].pump_nonblocking(
                    &mut self.core,
                    Some(&pd_clone),
                    tokens,
                    Tracked(instance),
                )
            } else {
                self.peers[idx].pump_nonblocking(&mut self.core, None, tokens, Tracked(instance))
            };
            self.restore_after_peer_step(
                idx,
                Ghost(before),
                Ghost(before_peers),
                Tracked(instance),
            );
            let progress = res?;
            total.accumulate(progress);
            idx += 1;
        }
        Ok(total)
    }

    pub fn revoke_grant_cooperative_first(
        &mut self,
        peer_idx: usize,
        grant_tag: GrantTag,
        spin_budget: u32,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<Option<u32>, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].revoke_lease_cooperative_first(
            &mut self.core,
            &mut self.host_ctx,
            grant_tag,
            spin_budget,
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn drain_and_evict_frame_across_peers(
        &mut self,
        frame: FrameId,
        spin_budget: u32,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<usize, CoreError>)
        requires
            old(self).well_formed(),
            forall|i: int|
                0 <= i < old(self).peers_spec()@.len() ==> {
                    let p = #[trigger] old(self).peers_spec()@[i];
                    &&& p.rdma_spec().qp_spec().ready()
                    &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                },
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        self.core.check_published_frame(frame)?;
        self.check_all_peers_ready()?;
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() implies (#[trigger] self.peers@[i])
                == old(self).peers_spec()@[i] by {}
        }
        let mut total_evicted: usize = 0;
        let mut idx: usize = 0;
        while idx < self.peers.len()
            invariant
                idx <= self.peers@.len(),
                self.well_formed(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.peers@.len() == old(self).peers@.len(),
                self.core.instance_id() == old(self).core.instance_id(),
                instance.id() == self.core.instance_id(),
                forall|i: int|
                    0 <= i < self.peers@.len() ==> {
                        let p = #[trigger] self.peers@[i];
                        &&& p.rdma_spec().qp_spec() == old(self).peers@[i].rdma_spec().qp_spec()
                        &&& p.rdma_spec().qp_spec().ready()
                        &&& p.rdma_spec().qp_spec().state() is ReadyToSend
                    },
            decreases self.peers@.len() - idx,
        {
            let ghost before = self.core;
            let ghost before_peers = self.peers@;
            let res = self.peers[idx].drain_and_evict_frame_leases(
                &mut self.core,
                &mut self.host_ctx,
                frame,
                spin_budget,
                Tracked(instance),
            );
            self.restore_after_peer_step(
                idx,
                Ghost(before),
                Ghost(before_peers),
                Tracked(instance),
            );
            let n = res?;
            if total_evicted <= usize::MAX - n {
                total_evicted += n;
            }
            idx += 1;
        }
        let _ = self.evict_frame(frame);
        Ok(total_evicted)
    }

    pub fn revoke_peer_lease_unilateral(
        &mut self,
        peer_idx: usize,
        grant_tag: GrantTag,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<u32, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& p.rdma_spec().qp_spec().ready()
                &&& p.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].revoke_lease_unilateral(
            &mut self.core,
            &mut self.host_ctx,
            grant_tag,
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn acknowledge_peer_quarantined_window(&mut self, peer_idx: usize, mw_slot: u32) -> (r:
        BackendResult<()>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost old_peers = self.peers@;
        let res = self.peers[peer_idx].rdma.acknowledge_quarantined_window(&self.core, mw_slot);
        proof {
            reveal(PeerSession::well_formed);
            reveal(PeerSession::session_queues_valid);
            reveal(crate::backends::rdma::peer::pending_pulls_valid_state);
            assert(self.peers@[peer_idx as int].well_formed(&self.core));
            assert forall|i: int| 0 <= i < self.peers@.len() && i != peer_idx as int implies (
            #[trigger] self.peers@[i]) == old_peers[i] by {}
        }
        res
    }

    pub fn replenish_peer_window(
        &mut self,
        peer_idx: usize,
        mw_slot: u32,
        pd: &rdma::ProtectionDomain,
        Tracked(name): Tracked<EventSourceToken>,
    ) -> (r: BackendResult<()>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let p = old(self).peers_spec()@[peer_idx as int];
                &&& (mw_slot as int) < p.rdma_spec().window_pool_spec().slots_spec().len()
                &&& p.rdma_spec().window_pool_spec().slots_spec()[mw_slot as int].state_spec()
                    == crate::backends::rdma::MwSlotState::Vacant
                &&& pd.id() == p.rdma_spec().window_pool_spec().pd()
                &&& pd.node() == old(self).core_spec().node()
            },
            name.well_formed(),
            name.source().is_rdma_qp(),
            name.node() == pd.node(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        self.check_peer_pd(peer_idx, pd)?;
        let slots = &self.peers[peer_idx].rdma.window_pool.slots;
        if mw_slot as usize >= slots.len() {
            return Err(CoreError::InvalidArgument);
        }
        if !matches!(slots[mw_slot as usize].state, crate::backends::rdma::MwSlotState::Vacant) {
            return Err(CoreError::WouldConflict);
        }
        let ghost old_peers = self.peers@;
        let res = self.peers[peer_idx].rdma.replenish_window(
            &self.core,
            mw_slot,
            pd,
            Tracked(name),
        );
        proof {
            reveal(PeerSession::well_formed);
            reveal(PeerSession::session_queues_valid);
            reveal(crate::backends::rdma::peer::pending_pulls_valid_state);
            assert(self.peers@[peer_idx as int].well_formed(&self.core));
            assert forall|i: int| 0 <= i < self.peers@.len() && i != peer_idx as int implies (
            #[trigger] self.peers@[i]) == old_peers[i] by {}
        }
        res
    }

    pub fn enter_peer_qp_error(&mut self, peer_idx: usize) -> (r: BackendResult<
        Tracked<rdma::QpErrorWitness>,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            r.is_ok() ==> final(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state()
                == rdma::QueuePairState::Error,
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        self.peers[peer_idx].rdma.enter_qp_error(&self.core)
    }

    pub fn reset_and_reconnect_peer(
        &mut self,
        peer_idx: usize,
        psn: u32,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> (old(
                self,
            ).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is ReadyToSend || old(
                self,
            ).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is Error),
            psn <= 0xffffff,
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            r.is_ok() ==> final(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().ready()
                && final(self).peers_spec()@[peer_idx as int].rdma_spec().qp_spec().state() is ReadyToSend,
    {
        hide(CacheCore::well_formed);
        if peer_idx >= self.peers.len() || psn > 0xffffff {
            return Err(CoreError::InvalidArgument);
        }
        if self.peers[peer_idx].reconnect_epoch == u64::MAX {
            return Err(CoreError::SequenceExhausted);
        }
        if self.peers[peer_idx].rdma.cq.in_flight_count() != 0 {
            return Err(CoreError::WouldConflict);
        }
        proof {
            assert(self.peers@[peer_idx as int].rdma.cq.in_flight().is_empty());
        }
        let local_endpoint = self.peers[peer_idx].rdma.qp.reset_endpoint(psn);
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].reset_and_reconnect(
            &mut self.core,
            &mut self.host_ctx,
            &local_endpoint,
            psn,
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    pub fn shutdown_all_peers(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r:
        Result<(), CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            r.is_ok() ==> final(self).peers_spec()@.len() == 0,
    {
        hide(CacheCore::well_formed);
        while self.peers.len() > 0
            invariant
                self.well_formed(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.core.instance_id() == old(self).core.instance_id(),
                instance.id() == self.core.instance_id(),
            decreases self.peers@.len(),
        {
            let ghost pre_pop_peers = self.peers@;
            let mut peer = self.peers.pop().unwrap();
            let ghost last_idx = (pre_pop_peers.len() - 1) as int;
            let ghost before = self.core;
            let ghost before_leases = peer.rdma.active_leases@;
            let ghost rdma_tl = peer.rdma.timeline_id;
            let res = peer.shutdown(&mut self.core, &mut self.host_ctx, Tracked(instance));
            let ghost after_leases = peer.rdma.active_leases@;
            let ghost fp = peer_step_with_pins(rdma_tl, None, before_leases);
            proof {
                reveal(peer_core_step_except);
                reveal(core_transition);
                lemma_core_wf_facts(&self.core);
                lemma_core_wf_facts(&before);
                assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                    let s = (#[trigger] self.hosts@[h]).ctx_spec().source@;
                    &&& s.well_formed()
                    &&& s.id() == self.core.instance_id()
                    &&& s.node() == self.core.node()
                } by {
                    assert(self.hosts@[h].well_formed(&before));
                }
            }
            self.prove_hosts_sources_fresh(Tracked(instance));
            proof {
                reveal(peer_core_step_except);
                reveal(core_transition);
                lemma_core_wf_facts(&self.core);
                lemma_core_wf_facts(&before);
                self.host_ctx.source.borrow().lemma_all_future_unsubmitted(
                    instance,
                    &self.core.borrow_ledger().submitted,
                );
                lemma_peer_step_footprint_with_pins(
                    &before,
                    &self.core,
                    rdma_tl,
                    None,
                    before_leases,
                    after_leases,
                );
                assert forall|h: int| 0 <= h < self.hosts@.len() implies (
                #[trigger] self.hosts@[h]).well_formed(&self.core) by {
                    assert(peer_session_compatible(
                        &before,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                        &pre_pop_peers[last_idx],
                    ));
                    lemma_core_transition_preserves_host(&before, &self.core, fp, &self.hosts@[h]);
                }
                assert(peer_session_compatible(
                    &before,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                    &pre_pop_peers[last_idx],
                ));
                assert(fp.touched_timelines =~= ISet::empty().insert(rdma_tl));
                lemma_preserve_nvme(&before, &self.core, fp, &self.nvme);
                assert forall|j: int| 0 <= j < self.peers@.len() implies {
                    &&& (#[trigger] self.peers@[j]).well_formed(&self.core)
                    &&& peer_session_compatible(
                        &self.core,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                        &self.peers@[j],
                    )
                } by {
                    assert(self.peers@[j] == pre_pop_peers[j]);
                    assert(peer_session_compatible(
                        &before,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                        &pre_pop_peers[j],
                    ));
                    assert(pre_pop_peers[j].rdma.timeline_id != rdma_tl);
                    assert(peer_leases_disjoint(
                        pre_pop_peers[j].rdma.active_leases@,
                        before_leases,
                    ));
                    lemma_peer_step_preserves_sibling_session(
                        &before,
                        &self.core,
                        rdma_tl,
                        before_leases,
                        after_leases,
                        &self.peers@[j],
                    );
                }
                assert forall|p: int, q: int| 0 <= p < q < self.peers@.len() implies {
                    let a = #[trigger] self.peers@[p];
                    let b = #[trigger] self.peers@[q];
                    &&& a.rdma.timeline_id != b.rdma.timeline_id
                    &&& a.rdma.peer_node != b.rdma.peer_node
                    &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
                    &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
                } by {
                    assert(self.peers@[p] == pre_pop_peers[p]);
                    assert(self.peers@[q] == pre_pop_peers[q]);
                }
            }
            let ghost after_peer_core = self.core;
            let mut di: usize = 0;
            while di < self.devices.len()
                invariant
                    di <= self.devices@.len(),
                    self.core == after_peer_core,
                    self.hosts == old(self).hosts,
                    self.devices == old(self).devices,
                    self.nvme == old(self).nvme,
                    self.arenas == old(self).arenas,
                    self.peers@ == pre_pop_peers.drop_last(),
                    before.well_formed(),
                    before.has_version_registry(),
                    before.instance_id() == self.core.instance_id(),
                    self.core.well_formed(),
                    self.core.has_version_registry(),
                    self.core.all_versions_bound(),
                    self.core.instance_id() == old(self).core.instance_id(),
                    instance.id() == self.core.instance_id(),
                    core_transition(&before, &self.core, fp),
                    peer_core_step(&before, &self.core, rdma_tl),
                    fp.touched_in_flight_frames.is_empty(),
                    self.host_ctx.ready(self.core.instance_id(), self.core.node()),
                    source_fresh_for_ledger(self.host_ctx.source@, self.core.ledger_spec()@),
                    hosts_well_formed(self.hosts@, &self.host_ctx, &self.core),
                    nvme_compatible(&self.nvme, &self.core, self.hosts@, self.devices@),
                    super::peer_storage::peer_storage_well_formed(
                        &self.peers,
                        &self.core,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                    ),
                    peer_session_compatible(
                        &before,
                        self.hosts@,
                        self.devices@,
                        &self.nvme,
                        &pre_pop_peers[last_idx],
                    ),
                    devices_well_formed(
                        self.devices@,
                        self.hosts@,
                        self.pending_device_bindings@,
                        &before,
                    ),
                    forall|k: int|
                        0 <= k < di ==> {
                            let c = #[trigger] self.devices@[k];
                            &&& c.well_formed(&self.core)
                            &&& c.pending_put_bindings_covered(self.pending_device_bindings@)
                        },
                decreases self.devices@.len() - di,
            {
                proof {
                    self.devices@[di as int].lemma_device_layout(&before);
                }
                self.devices[di].stream().lemma_source_fresh(
                    Tracked(instance),
                    Tracked(&self.core.borrow_ledger().submitted),
                );
                proof {
                    reveal(peer_core_step_except);
                    reveal(core_transition);
                    reveal(FrameTable::same_layout);
                    assert(self.core.frames_spec().consistent(self.core.kernel_view())) by {
                        reveal(CacheCore::well_formed);
                    }
                    lemma_core_wf_facts(&before);
                    assert forall|f: FrameId|
                        f.0 < before.frames_spec().metas_spec().len()
                            && FrameTable::is_in_flight_state(
                            (#[trigger] before.frames_spec().meta(f)).state,
                        ) implies self.core.frames_spec().ghosts_spec()@.contains_key(f.0 as nat)
                        && self.core.frames_spec().ghosts_spec()@[f.0 as nat]
                        == before.frames_spec().frame(f) by {
                        assert(f.0 < self.core.frames_spec().metas_spec().len());
                        assert(self.core.frames_spec().frame(f) == before.frames_spec().frame(f));
                    }
                    let ghost pre_core = self.core;
                    let tracked (frame_ghosts, ledger) = self.core.borrow_frame_ghosts_and_ledger();
                    self.devices@[di as int].prove_pending_destinations_preserved(
                        &before,
                        frame_ghosts,
                        ledger,
                        instance,
                    );
                    assert(self.core == pre_core);
                    self.devices@[di as int].preserve_across_core_transition_with_bindings(
                        &before,
                        &self.core,
                        self.core.borrow_version_registry(),
                        self.pending_device_bindings.borrow(),
                        fp,
                    );
                }
                di += 1;
            }
            proof {
                reveal(FrameTable::same_layout);
                assert(super::arenas_well_formed(
                    self.arenas@,
                    &self.core,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                ));
            }
            res?;
        }
        Ok(())
    }

    pub fn take_inbound_fetches(&mut self, peer_idx: usize) -> (r: Result<
        Vec<(u64, ArenaId, ObjectKey)>,
        CoreError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost old_peers = self.peers@;
        let out = self.peers[peer_idx].take_inbound_fetches(&self.core);
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() && i != peer_idx as int implies (
            #[trigger] self.peers@[i]) == old_peers[i] by {}
        }
        Ok(out)
    }

    pub fn peer_bind_budget(&self, peer_idx: usize) -> (r: Result<usize, CoreError>)
        requires
            self.well_formed(),
        ensures
            peer_idx >= self.peers_spec()@.len() ==> r == Err(CoreError::InvalidArgument),
            r matches Ok(n) ==> peer_idx < self.peers_spec()@.len() && n
                <= self.peers_spec()@[peer_idx as int].rdma_spec().window_pool_spec().free_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        Ok(self.peers[peer_idx].bind_budget(&self.core))
    }

    pub fn reject_fetch_request(
        &mut self,
        peer_idx: usize,
        request_id: u64,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        if peer_idx >= self.peers.len() {
            return Err(CoreError::InvalidArgument);
        }
        self.peers[peer_idx].reject_fetch_request(&self.core, request_id, arena, Tracked(instance))
    }

    pub fn grant_fetch_from_frame(
        &mut self,
        peer_idx: usize,
        request_id: u64,
        key: ObjectKey,
        frame: FrameId,
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<(), CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let peer = old(self).peers_spec()@[peer_idx as int];
                &&& peer.rdma_spec().qp_spec().ready()
                &&& peer.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        self.core.check_published_frame(frame)?;
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].grant_fetch_from_frame(
            &mut self.core,
            request_id,
            key,
            frame,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    /// Admit a batch of inbound fetches on `serve_tier` in a single doorbell without
    /// implicitly sending `FetchMiss`; returns per-entry `FetchGrantOutcome`.
    pub fn grant_fetch_batch_explicit(
        &mut self,
        peer_idx: usize,
        serve_tier: TierId,
        entries: &[(u64, ArenaId, ObjectKey)],
        Tracked(shares): Tracked<&mut ShareSource>,
        Tracked(instance): Tracked<&TransferInstance>,
    ) -> (r: Result<Vec<FetchGrantOutcome>, CoreError>)
        requires
            old(self).well_formed(),
            peer_idx < old(self).peers_spec()@.len() ==> {
                let peer = old(self).peers_spec()@[peer_idx as int];
                &&& peer.rdma_spec().qp_spec().ready()
                &&& peer.rdma_spec().qp_spec().state() is ReadyToSend
            },
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok(v) ==> v@.len() == entries@.len(),
    {
        hide(CacheCore::well_formed);
        self.check_peer_ready(peer_idx)?;
        if serve_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost before_peers = self.peers@;
        let res = self.peers[peer_idx].grant_fetch_batch_explicit(
            &mut self.core,
            serve_tier,
            entries,
            Tracked(shares),
            Tracked(instance),
        );
        self.restore_after_peer_step(
            peer_idx,
            Ghost(before),
            Ghost(before_peers),
            Tracked(instance),
        );
        res
    }

    /// Attach a pre-registered shared host slab MR to every currently connected peer session
    /// (for dynamic `add_arena` after `add_peer`).
    pub fn attach_registered_host_slab_to_peers(&mut self, slab: &RegisteredSlab) -> (r:
        BackendResult<()>)
        requires
            old(self).well_formed(),
            slab.mr_spec().gpu_device_spec() is None,
            forall|i: int|
                0 <= i < old(self).peers_spec()@.len() ==> {
                    let p = #[trigger] old(self).peers_spec()@[i];
                    &&& p.rdma_spec().host_mr_for_tier_spec(slab.tier_spec()) is None
                    &&& slab.well_formed(
                        &old(self).core_spec(),
                        p.rdma_spec().window_pool_spec().pd(),
                    )
                },
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        proof {
            assert forall|j: int| 0 <= j < self.peers@.len() implies {
                let p = #[trigger] self.peers@[j];
                &&& p.rdma_spec().host_mr_for_tier_spec(slab.tier_spec()) is None
                &&& slab.well_formed(&self.core, p.rdma_spec().window_pool_spec().pd())
            } by {
                assert(self.peers@[j] == old(self).peers_spec()@[j]);
            }
        }
        let mut i: usize = 0;
        while i < self.peers.len()
            invariant
                i <= self.peers@.len(),
                self.well_formed(),
                self.core == old(self).core,
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.peers@.len() == old(self).peers@.len(),
                slab.mr_spec().gpu_device_spec() is None,
                forall|j: int|
                    i as int <= j < self.peers@.len() ==> {
                        let p = #[trigger] self.peers@[j];
                        &&& p.rdma_spec().host_mr_for_tier_spec(slab.tier_spec()) is None
                        &&& slab.well_formed(&self.core, p.rdma_spec().window_pool_spec().pd())
                    },
            decreases self.peers@.len() - i,
        {
            let cloned = slab.clone_ref();
            let ghost before_peers = self.peers@;
            let res = self.peers[i].attach_registered_host_slab(&self.core, cloned);
            proof {
                assert forall|k: int|
                    #![trigger self.peers@[k]]
                    0 <= k < self.peers@.len() implies peer_session_compatible(
                    &self.core,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                    &self.peers@[k],
                ) by {
                    if k != i as int {
                        assert(self.peers@[k] == before_peers[k]);
                    } else {
                        assert(peer_session_compatible(
                            &self.core,
                            self.hosts@,
                            self.devices@,
                            &self.nvme,
                            &before_peers[k],
                        ));
                    }
                }
                assert forall|p: int, q: int| 0 <= p < q < self.peers@.len() implies {
                    let a = #[trigger] self.peers@[p];
                    let b = #[trigger] self.peers@[q];
                    &&& a.rdma.timeline_id != b.rdma.timeline_id
                    &&& a.rdma.peer_node != b.rdma.peer_node
                    &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
                    &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
                } by {
                    assert(self.peers@[p].rdma.timeline_id == before_peers[p].rdma.timeline_id);
                    assert(self.peers@[q].rdma.timeline_id == before_peers[q].rdma.timeline_id);
                    assert(self.peers@[p].rdma.peer_node == before_peers[p].rdma.peer_node);
                    assert(self.peers@[q].rdma.peer_node == before_peers[q].rdma.peer_node);
                    assert(self.peers@[p].rdma.active_leases == before_peers[p].rdma.active_leases);
                    assert(self.peers@[q].rdma.active_leases == before_peers[q].rdma.active_leases);
                    assert(self.peers@[p].pending_pulls == before_peers[p].pending_pulls);
                    assert(self.peers@[q].pending_pulls == before_peers[q].pending_pulls);
                }
            }
            res?;
            i += 1;
        }
        Ok(())
    }

    /// Attach a pre-registered shared GPU slab MR to every currently connected peer session
    /// (for dynamic `add_arena` after `add_peer`).
    pub fn attach_registered_gpu_slab_to_peers(&mut self, slab: &RegisteredSlab) -> (r:
        BackendResult<()>)
        requires
            old(self).well_formed(),
            slab.mr_spec().gpu_device_spec() is Some,
            forall|i: int|
                0 <= i < old(self).peers_spec()@.len() ==> {
                    let p = #[trigger] old(self).peers_spec()@[i];
                    &&& p.rdma_spec().gpu_mr_for_tier_spec(slab.tier_spec()) is None
                    &&& slab.well_formed(
                        &old(self).core_spec(),
                        p.rdma_spec().window_pool_spec().pd(),
                    )
                },
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).peers_spec()@.len() == old(self).peers_spec()@.len(),
    {
        hide(CacheCore::well_formed);
        proof {
            assert forall|j: int| 0 <= j < self.peers@.len() implies {
                let p = #[trigger] self.peers@[j];
                &&& p.rdma_spec().gpu_mr_for_tier_spec(slab.tier_spec()) is None
                &&& slab.well_formed(&self.core, p.rdma_spec().window_pool_spec().pd())
            } by {
                assert(self.peers@[j] == old(self).peers_spec()@[j]);
            }
        }
        let mut i: usize = 0;
        while i < self.peers.len()
            invariant
                i <= self.peers@.len(),
                self.well_formed(),
                self.core == old(self).core,
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.nvme == old(self).nvme,
                self.arenas == old(self).arenas,
                self.peers@.len() == old(self).peers@.len(),
                slab.mr_spec().gpu_device_spec() is Some,
                forall|j: int|
                    i as int <= j < self.peers@.len() ==> {
                        let p = #[trigger] self.peers@[j];
                        &&& p.rdma_spec().gpu_mr_for_tier_spec(slab.tier_spec()) is None
                        &&& slab.well_formed(&self.core, p.rdma_spec().window_pool_spec().pd())
                    },
            decreases self.peers@.len() - i,
        {
            let cloned = slab.clone_ref();
            let ghost before_peers = self.peers@;
            let res = self.peers[i].attach_registered_gpu_slab(&self.core, cloned);
            proof {
                assert forall|k: int|
                    #![trigger self.peers@[k]]
                    0 <= k < self.peers@.len() implies peer_session_compatible(
                    &self.core,
                    self.hosts@,
                    self.devices@,
                    &self.nvme,
                    &self.peers@[k],
                ) by {
                    if k != i as int {
                        assert(self.peers@[k] == before_peers[k]);
                    } else {
                        assert(peer_session_compatible(
                            &self.core,
                            self.hosts@,
                            self.devices@,
                            &self.nvme,
                            &before_peers[k],
                        ));
                    }
                }
                assert forall|p: int, q: int| 0 <= p < q < self.peers@.len() implies {
                    let a = #[trigger] self.peers@[p];
                    let b = #[trigger] self.peers@[q];
                    &&& a.rdma.timeline_id != b.rdma.timeline_id
                    &&& a.rdma.peer_node != b.rdma.peer_node
                    &&& peer_leases_disjoint(a.rdma.active_leases@, b.rdma.active_leases@)
                    &&& peer_pulls_disjoint(a.pending_pulls@, b.pending_pulls@)
                } by {
                    assert(self.peers@[p].rdma.timeline_id == before_peers[p].rdma.timeline_id);
                    assert(self.peers@[q].rdma.timeline_id == before_peers[q].rdma.timeline_id);
                    assert(self.peers@[p].rdma.peer_node == before_peers[p].rdma.peer_node);
                    assert(self.peers@[q].rdma.peer_node == before_peers[q].rdma.peer_node);
                    assert(self.peers@[p].rdma.active_leases == before_peers[p].rdma.active_leases);
                    assert(self.peers@[q].rdma.active_leases == before_peers[q].rdma.active_leases);
                    assert(self.peers@[p].pending_pulls == before_peers[p].pending_pulls);
                    assert(self.peers@[q].pending_pulls == before_peers[q].pending_pulls);
                }
            }
            res?;
            i += 1;
        }
        Ok(())
    }
}

} // verus!
