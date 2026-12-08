#![cfg_attr(verus_only, verifier::loop_isolation(false))]
use super::boundary::is_caller_device_timeline;
#[cfg(verus_only)]
use super::nvme_storage::{lemma_nvme_same_config_trans, lemma_preserve_nvme, nvme_same_config};
#[cfg(feature = "nvme")]
use super::nvme_storage::{nvme_index_for_arena, nvme_index_for_frame, nvme_index_for_tier};
#[cfg(all(feature = "nvme", verus_only))]
use super::nvme_storage::{nvme_pair_disjoint, nvme_pairwise_disjoint};
#[cfg(verus_only)]
use super::peer_storage::lemma_preserve_peer_storage;
#[cfg(all(feature = "rdma", verus_only))]
use super::peer_storage::nvme_peer_pulls_disjoint;
use super::CacheEngine;
#[cfg(verus_only)]
use crate::backends::device::{
    device_put_binding_versions, device_puts_untouched, device_scatter_offsets_valid,
};
#[cfg(verus_only)]
use crate::backends::host::{host_read_witness, lemma_core_transition_preserves_host};
#[cfg(feature = "nvme")]
use crate::backends::nvme::NvmeProgress;
#[cfg(all(feature = "nvme", verus_only))]
use crate::backends::nvme::{lemma_nvme_pending_from_trans, lemma_nvme_widen_poll_footprint};
#[cfg(verus_only)]
use crate::backends::{
    core_transition, lemma_core_transition_no_event, lemma_core_transition_refl,
    lemma_core_transition_trans_same, lemma_core_wf_facts, lemma_versions_monotonic_trans,
    CoreFootprint,
};
use crate::backends::{BackendResult, DeviceBackend, DevicePollReport, DeviceSlice, DeviceStream};
use crate::frame::*;
#[cfg(verus_only)]
use crate::kernel::CacheCore;
use crate::provenance::ValueCertificate;
#[cfg(verus_only)]
use crate::provenance::*;
use crate::spec::*;
#[cfg(feature = "nvme")]
use crate::timeline::BITMAP_CAPACITY;
use transfer_core::context::*;
#[cfg(verus_only)]
use transfer_core::domain::TransferEvent;
use transfer_core::transport::ByteTransport;
#[cfg(verus_only)]
use vericache_kernel::compose::*;
use vericache_kernel::spi::*;
use vstd::prelude::*;

verus! {

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    fn device_index_for_target_tier(&self, tier: TierId) -> (r: Option<usize>)
        requires
            self.well_formed(),
        ensures
            match r {
                Some(idx) => idx < self.devices@.len() && (
                self.devices@[idx as int].device_tier_spec() == tier || (
                self.devices@[idx as int].pinned_host_layout_spec() matches Some((ht, _, _)) && ht
                    == tier)),
                None => true,
            },
    {
        if let Some(di) = self.device_index_for_tier(tier) {
            return Some(di);
        }
        if let Some(hi) = self.host_index_for_tier(tier) {
            let arena = self.hosts[hi].arena_id();
            if let Some(di) = self.device_index_for_arena(arena) {
                if let Some(pt) = self.devices[di].pinned_host_tier() {
                    if pt.0 == tier.0 {
                        return Some(di);
                    }
                }
            }
        }
        None
    }

    fn device_index_for_target_or_frame(&self, src_frame: FrameId, dst_tier: TierId) -> (r: Option<
        usize,
    >)
        requires
            self.well_formed(),
        ensures
            match r {
                Some(idx) => idx < self.devices@.len() && (self.devices@[idx as int].owns_device(
                    src_frame,
                ) || self.devices@[idx as int].device_tier_spec() == dst_tier || (
                self.devices@[idx as int].pinned_host_layout_spec() matches Some((ht, _, _)) && ht
                    == dst_tier)),
                None => true,
            },
    {
        if let Some(di) = self.device_index_for_target_tier(dst_tier) {
            return Some(di);
        }
        if let Some(di) = self.device_index_for_frame(src_frame) {
            return Some(di);
        }
        None
    }

    /// Synchronously write `data` into Host DRAM of `ArenaId::DEFAULT` and publish into `CacheCore`.
    pub fn put_host(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        key: ObjectKey,
        data: &[u8],
    ) -> (r: BackendResult<(VersionId, FrameId)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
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
            final(self).core_spec().has_version_registry() == old(
                self,
            ).core_spec().has_version_registry(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            match r {
                Err(_) => final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
                Ok((ver, frame)) => {
                    &&& exists|h: int|
                        0 <= h < final(self).hosts_spec().len() && (
                        #[trigger] final(self).hosts_spec()[h]).arena_spec() == ArenaId::DEFAULT
                            && final(self).hosts_spec()[h].owns(frame)
                    &&& final(self).core_spec().spec_spec()@.versions == old(
                        self,
                    ).core_spec().spec_spec()@.versions.insert(ver, data@)
                    &&& final(self).core_spec().spec_spec()@.catalog == old(
                        self,
                    ).core_spec().spec_spec()@.catalog.insert((ArenaId::DEFAULT, key), ver)
                    &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_PUBLISHED
                    &&& (final(self).core_spec().has_version_registry()
                        ==> final(self).core_spec().has_version_binding(ver))
                },
            },
    {
        self.put_host_in_arena(ArenaId::DEFAULT, Tracked(instance), key, data)
    }

    /// Synchronously write `data` into Host DRAM of `arena` and publish into `CacheCore`.
    pub fn put_host_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        key: ObjectKey,
        data: &[u8],
    ) -> (r: BackendResult<(VersionId, FrameId)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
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
            final(self).core_spec().has_version_registry() == old(
                self,
            ).core_spec().has_version_registry(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            match r {
                Err(_) => final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
                Ok((ver, frame)) => {
                    &&& exists|h: int|
                        0 <= h < final(self).hosts_spec().len() && (
                        #[trigger] final(self).hosts_spec()[h]).arena_spec() == arena
                            && final(self).hosts_spec()[h].owns(frame)
                    &&& final(self).core_spec().spec_spec()@.versions == old(
                        self,
                    ).core_spec().spec_spec()@.versions.insert(ver, data@)
                    &&& final(self).core_spec().spec_spec()@.catalog == old(
                        self,
                    ).core_spec().spec_spec()@.catalog.insert((arena, key), ver)
                    &&& final(self).core_spec().frames_spec().meta(frame).state == STATE_PUBLISHED
                    &&& (final(self).core_spec().has_version_registry()
                        ==> final(self).core_spec().has_version_binding(ver))
                },
            },
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let ghost before = self.core;
        let ghost src = self.host_ctx.source@.source();
        let ghost tl = self.hosts@[hi as int].timeline;
        let res = self.hosts[hi].put_host_with(
            &mut self.host_ctx,
            &mut self.core,
            Tracked(instance),
            key,
            data,
        );
        let ghost after_put = self.core;
        if let Ok((ver, _frame)) = res {
            proof {
                Self::lemma_version_registry_enabled_iff(&self.core);
            }
            if self.core.version_registry_enabled() {
                proof {
                    lemma_core_wf_facts(&after_put);
                    assert(ver.seq < before.version_seq_limit_spec()) by {
                        reveal(core_transition);
                    }
                    assert(before.version_registry_spec()@->Some_0.source.min_seq()
                        <= before.next_version_seq_spec() as nat) by {
                        reveal(CacheCore::well_formed);
                    }
                }
                let Tracked(binding) = self.core.prebind_local_version(ver, Ghost(data@));
                self.core.register_version_binding(ver, Tracked(binding));
            }
        }
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&after_put);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint::preserve_all(Some(tl), Some(src));
            let fp_post = CoreFootprint::preserve_all(None, None);
            assert(core_transition(&after_put, &self.core, fp_post)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
            }
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
            }
            assert(self.core.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec()) by {
                reveal(core_transition);
            }
            crate::backends::lemma_core_transition_preserves_source(
                &after_put,
                &self.core,
                fp_post,
                self.host_ctx.source@,
            );
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).well_formed(&self.core) by {
                if h != hi as int {
                    lemma_core_transition_preserves_host(&before, &self.core, fp, &self.hosts@[h]);
                } else {
                    lemma_core_transition_preserves_host(
                        &after_put,
                        &self.core,
                        fp_post,
                        &self.hosts@[h],
                    );
                }
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).well_formed(&self.core) by {
                self.devices@[d].preserve_across_core_transition(&before, &self.core, fp);
            }
            lemma_preserve_nvme(&before, &self.core, fp, &self.nvme);
            lemma_preserve_peer_storage(&before, &self.core, fp, &self.peers);
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        if !before.frames_spec().versions_spec()@.contains_key(v) {
                            assert(self.core.spec_spec()@.versions.contains_key(v));
                            assert(!before.spec_spec()@.versions.contains_key(v));
                            assert(res matches Ok((rv, _)) && rv == v);
                        }
                    }
                }
                assert forall|d: int| 0 <= d < self.devices@.len() implies (
                #[trigger] self.devices@[d]).pending_put_bindings_covered(
                    self.pending_device_bindings@,
                ) by {
                    self.devices@[d].lemma_pending_put_model();
                    self.devices@[d].lemma_pending_put_bindings(self.pending_device_bindings@);
                }
            }
            if let Ok((_ver, frame)) = res {
                assert(self.hosts_spec()[hi as int] == self.hosts@[hi as int]);
                assert(self.hosts_spec()[hi as int].arena_spec() == arena);
                assert(self.hosts_spec()[hi as int].owns(frame));
            }
        }
        res
    }

    /// Synchronously write `data` into Host DRAM tier `tier` and publish into `CacheCore`.
    pub fn put_host_in_tier(
        &mut self,
        tier: TierId,
        Tracked(instance): Tracked<&TransferInstance>,
        key: ObjectKey,
        data: &[u8],
    ) -> (r: BackendResult<(VersionId, FrameId)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        let Some(hi) = self.host_index_for_tier(tier) else {
            return Err(CoreError::UnsupportedTier);
        };
        let arena = self.hosts[hi].arena_id();
        self.put_host_in_arena(arena, Tracked(instance), key, data)
    }

    /// Asynchronously write one full frame from a caller device slice into
    /// `dst_tier` (GPU VRAM or attached pinned Host DRAM), pre-binding the
    /// version when version-registry tracking is enabled.
    pub fn put_gpu(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        dst_tier: TierId,
        key: ObjectKey,
        src: &D::Slice<'_>,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Ghost(src_cert): Ghost<ValueCertificate>,
    ) -> (r: BackendResult<(VersionId, FrameId, Ticket, SyncPoint)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            src.well_formed(),
            src.instance_id() == old(self).core_spec().instance_id(),
            src.slot_ref().loc.node == old(self).core_spec().node(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> (((#[trigger] old(
                    self,
                ).devices_spec()[d]).device_tier_spec() == dst_tier || (old(
                    self,
                ).devices_spec()[d].pinned_host_layout_spec() matches Some((ht, _, _)) && ht
                    == dst_tier)) ==> (src.slot_ref().sub_len == old(
                    self,
                ).core_spec().frames_spec().tier_frame_size(
                    old(self).devices_spec()[d].device_tier_spec(),
                ) && (src.slot_ref().loc.space.is_gpu() && src.slot_ref().loc.space.gpu_device()
                    != old(self).devices_spec()[d].device_spec() ==> (old(
                    src_perm,
                ).frontier().last_writer matches Some(w) ==> !(w.source.is_rdma_qp()))))),
            old(src_perm).valid_cooperative(
                old(self).core_spec().instance_id(),
                src.slot_ref().loc,
            ),
            read_admitted(old(src_perm).frontier(), old(self).core_spec().citations()),
            replica_valid(
                old(self).core_spec().ledger_spec()@,
                old(self).core_spec().node(),
                src_cert,
            ),
            source_slice_valid(src_cert, src.slot_ref()),
            src_cert.slot == src.slot_ref(),
            src_cert.bytes.len() == src.slot_ref().sub_len,
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() && (#[trigger] old(
                    self,
                ).core_spec().frames_spec().meta(f)).state == STATE_EMPTY ==> src.slot_ref().loc
                    != old(self).core_spec().frames_spec().frame(f).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        if dst_tier.as_index() >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        let Some(di) = self.device_index_for_target_tier(dst_tier) else {
            return Err(CoreError::UnsupportedTier);
        };
        if self.core.tier_frame_size(self.devices[di].device_tier_id()) != Some(src.len()) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost old_devices = self.devices@;
        let mut device = self.devices.remove(di);
        let ghost before = self.core;
        let ghost before_device = device;
        let ghost before_bindings = self.pending_device_bindings@;
        let ghost tl = device.timeline_id_spec();
        let ghost src_ev = device.event_source_spec();
        let ghost fp = CoreFootprint::preserve_all(Some(tl), Some(src_ev));
        proof {
            assert(old(self).devices_spec()[di as int] == device);
            assert(old_devices[di as int] == device);
        }
        let res = device.put_device(
            &mut self.core,
            Tracked(instance),
            dst_tier,
            key,
            src,
            Tracked(src_perm),
            Ghost(src_cert),
        );
        if let Ok((ver, _, _, _)) = res {
            proof {
                Self::lemma_version_registry_enabled_iff(&self.core);
            }
            if self.core.version_registry_enabled() {
                let ghost after_put = self.core;
                proof {
                    lemma_core_wf_facts(&after_put);
                    assert(ver.seq < before.version_seq_limit_spec()) by {
                        reveal(core_transition);
                    }
                    assert(before.version_registry_spec()@->Some_0.source.min_seq()
                        <= before.next_version_seq_spec() as nat) by {
                        reveal(CacheCore::well_formed);
                    }
                }
                let Tracked(binding) = self.core.prebind_local_version(ver, Ghost(src_cert.bytes));
                proof {
                    self.pending_device_bindings.borrow_mut().tracked_insert(ver, binding);
                    let binding_fp = CoreFootprint::preserve_all(None, None);
                    lemma_core_wf_facts(&after_put);
                    lemma_core_wf_facts(&self.core);
                    assert(core_transition(&after_put, &self.core, binding_fp)) by {
                        reveal(core_transition);
                        reveal(FrameTable::same_layout);
                    }
                    device.preserve_across_core_transition(&after_put, &self.core, binding_fp);
                    assert(core_transition(&before, &self.core, fp)) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        proof {
            before_device.lemma_device_layout(&before);
            device.lemma_same_config(&before_device);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                before_device.lemma_pending_put_bindings(before_bindings);
                device.lemma_pending_put_bindings(self.pending_device_bindings@);
                let before_puts = before_device.pending_puts_spec();
                let puts = device.pending_puts_spec();
                assert forall|i: int| 0 <= i < puts.len() implies (
                #[trigger] puts[i]).binding_covered(self.pending_device_bindings@) by {
                    if i < before_puts.len() {
                        assert(puts[i] == before_puts[i]);
                        assert(before_puts[i].binding_covered(before_bindings));
                        if let Ok((ver, _, _, _)) = res {
                            before_device.lemma_pending_put_valid(&before, i);
                            assert(!puts[i].publishes_version(ver));
                        }
                    } else {
                        assert(i == before_puts.len());
                        assert(puts[i] == puts.last());
                    }
                }
                assert forall|j: int| 0 <= j < self.devices@.len() implies (
                #[trigger] self.devices@[j]).pending_put_bindings_covered(
                    self.pending_device_bindings@,
                ) by {
                    let c = self.devices@[j];
                    c.lemma_pending_put_model();
                    c.lemma_pending_put_bindings(before_bindings);
                    c.lemma_pending_put_bindings(self.pending_device_bindings@);
                    let cputs = c.pending_puts_spec();
                    assert forall|k: int| 0 <= k < cputs.len() implies (
                    #[trigger] cputs[k]).binding_covered(self.pending_device_bindings@) by {
                        assert(cputs[k].binding_covered(before_bindings));
                        if let Ok((ver, _, _, _)) = res {
                            c.lemma_pending_put_valid(&before, k);
                            assert(ver.seq < before.version_seq_limit_spec()) by {
                                reveal(core_transition);
                            }
                            assert(!cputs[k].publishes_version(ver));
                        }
                    }
                }
                assert forall|j: int| 0 <= j < self.devices@.len() implies {
                    &&& device_put_binding_versions(device.pending_puts_spec()).disjoint(
                        device_put_binding_versions(
                            (#[trigger] self.devices@[j]).pending_puts_spec(),
                        ),
                    )
                    &&& device_put_binding_versions(self.devices@[j].pending_puts_spec()).disjoint(
                        device_put_binding_versions(device.pending_puts_spec()),
                    )
                } by {
                    let dputs = device.pending_puts_spec();
                    let jputs = self.devices@[j].pending_puts_spec();
                    assert forall|v: VersionId|
                        device_put_binding_versions(dputs).contains(
                            v,
                        ) implies !device_put_binding_versions(jputs).contains(v) by {
                        let k = choose|k: int|
                            0 <= k < dputs.len() && (#[trigger] dputs[k]).publishes_new_version(v);
                        if k < before_puts.len() {
                            assert(before_puts[k] == dputs[k]);
                            assert(device_put_binding_versions(before_puts).contains(v));
                        } else {
                            assert(res matches Ok((ver, _, _, _)) && v == ver);
                            assert(v.seq < before.version_seq_limit_spec()) by {
                                reveal(core_transition);
                            }
                            if device_put_binding_versions(jputs).contains(v) {
                                let jk = choose|jk: int|
                                    0 <= jk < jputs.len() && (
                                    #[trigger] jputs[jk]).publishes_new_version(v);
                                self.devices@[j].lemma_pending_put_valid(&before, jk);
                                assert(false);
                            }
                        }
                    }
                }
                lemma_core_wf_facts(&before);
                lemma_core_wf_facts(&self.core);
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(before.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            } else {
                assert forall|j: int| 0 <= j < self.devices@.len() implies {
                    &&& device_put_binding_versions(device.pending_puts_spec()).disjoint(
                        device_put_binding_versions(
                            (#[trigger] self.devices@[j]).pending_puts_spec(),
                        ),
                    )
                    &&& device_put_binding_versions(self.devices@[j].pending_puts_spec()).disjoint(
                        device_put_binding_versions(device.pending_puts_spec()),
                    )
                } by {
                    let dputs = device.pending_puts_spec();
                    let before_puts = before_device.pending_puts_spec();
                    let jputs = self.devices@[j].pending_puts_spec();
                    assert forall|v: VersionId|
                        device_put_binding_versions(dputs).contains(
                            v,
                        ) implies !device_put_binding_versions(jputs).contains(v) by {
                        let k = choose|k: int|
                            0 <= k < dputs.len() && (#[trigger] dputs[k]).publishes_new_version(v);
                        if k < before_puts.len() {
                            assert(before_puts[k] == dputs[k]);
                            assert(device_put_binding_versions(before_puts).contains(v));
                        } else {
                            assert(res matches Ok((ver, _, _, _)) && v == ver);
                            lemma_core_wf_facts(&self.core);
                            assert(v.seq < before.version_seq_limit_spec()) by {
                                reveal(core_transition);
                            }
                            if device_put_binding_versions(jputs).contains(v) {
                                let jk = choose|jk: int|
                                    0 <= jk < jputs.len() && (
                                    #[trigger] jputs[jk]).publishes_new_version(v);
                                self.devices@[j].lemma_pending_put_valid(&before, jk);
                                assert(false);
                            }
                        }
                    }
                }
            }
        }
        self.devices.insert(di, device);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|j: int| 0 <= j < self.devices@.len() && j != di as int implies (
            #[trigger] self.devices@[j]) == old_devices[j] by {}
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[a].id
                            && before.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.devices@[d].device_tier_spec() == t);
                    assert(self.devices@[d].device_arena_spec() == self.arenas@[a].id);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()
                        == before.frames_spec().tier_frame_sizes_spec()) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        res
    }

    /// Back-compat alias for `put_gpu` with version-registry binding support.
    pub fn submit_put_gpu_async(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        dst_tier: TierId,
        key: ObjectKey,
        src: &D::Slice<'_>,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Ghost(src_cert): Ghost<ValueCertificate>,
    ) -> (r: BackendResult<(VersionId, FrameId, Ticket, SyncPoint)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            src.well_formed(),
            src.instance_id() == old(self).core_spec().instance_id(),
            src.slot_ref().loc.node == old(self).core_spec().node(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> (((#[trigger] old(
                    self,
                ).devices_spec()[d]).device_tier_spec() == dst_tier || (old(
                    self,
                ).devices_spec()[d].pinned_host_layout_spec() matches Some((ht, _, _)) && ht
                    == dst_tier)) ==> (src.slot_ref().sub_len == old(
                    self,
                ).core_spec().frames_spec().tier_frame_size(
                    old(self).devices_spec()[d].device_tier_spec(),
                ) && (src.slot_ref().loc.space.is_gpu() && src.slot_ref().loc.space.gpu_device()
                    != old(self).devices_spec()[d].device_spec() ==> (old(
                    src_perm,
                ).frontier().last_writer matches Some(w) ==> !(w.source.is_rdma_qp()))))),
            old(src_perm).valid_cooperative(
                old(self).core_spec().instance_id(),
                src.slot_ref().loc,
            ),
            read_admitted(old(src_perm).frontier(), old(self).core_spec().citations()),
            replica_valid(
                old(self).core_spec().ledger_spec()@,
                old(self).core_spec().node(),
                src_cert,
            ),
            source_slice_valid(src_cert, src.slot_ref()),
            src_cert.slot == src.slot_ref(),
            src_cert.bytes.len() == src.slot_ref().sub_len,
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() && (#[trigger] old(
                    self,
                ).core_spec().frames_spec().meta(f)).state == STATE_EMPTY ==> src.slot_ref().loc
                    != old(self).core_spec().frames_spec().frame(f).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        self.put_gpu(Tracked(instance), dst_tier, key, src, Tracked(src_perm), Ghost(src_cert))
    }

    /// Synchronously upload a full frame on a caller stream into `ArenaId::DEFAULT`'s GPU tier.
    pub fn put_gpu_sync(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        src_stream: &mut D::Stream,
        src_timeline: TimelineId,
        key: ObjectKey,
        src: &D::Slice<'_>,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Ghost(src_cert): Ghost<ValueCertificate>,
    ) -> (r: BackendResult<(VersionId, FrameId)>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == ArenaId::DEFAULT && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(src_stream),
                        &old(self).core_spec(),
                        src_timeline,
                    )
                    &&& src_timeline != c.timeline_id_spec()
                    &&& old(src_stream).device_spec() == c.device_spec()
                    &&& src.slot_ref().sub_len == old(
                        self,
                    ).core_spec().frames_spec().tier_frame_size(c.device_tier_spec())
                    &&& (src.slot_ref().loc.space.is_gpu() && src.slot_ref().loc.space.gpu_device()
                        != c.device_spec() ==> (old(src_perm).frontier().last_writer matches Some(w)
                        ==> !(w.source.is_rdma_qp())))
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> src_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& src_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(src_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            super::nvme_storage::nvme_timeline_distinct(&old(self).nvme_spec(), src_timeline),
            super::peer_storage::peer_storage_timeline_distinct(
                &old(self).peers_spec(),
                src_timeline,
            ),
            old(self).core_spec().timelines_spec().confirmed_seq_spec()[src_timeline as int] + 1
                == old(self).core_spec().timelines_spec().next_seq_spec()[src_timeline as int],
            instance.id() == old(self).core_spec().instance_id(),
            src.well_formed(),
            src.instance_id() == old(self).core_spec().instance_id(),
            src.slot_ref().loc.node == old(self).core_spec().node(),
            old(src_perm).valid_cooperative(
                old(self).core_spec().instance_id(),
                src.slot_ref().loc,
            ),
            read_admitted(old(src_perm).frontier(), old(self).core_spec().citations()),
            replica_valid(
                old(self).core_spec().ledger_spec()@,
                old(self).core_spec().node(),
                src_cert,
            ),
            source_slice_valid(src_cert, src.slot_ref()),
            src_cert.slot == src.slot_ref(),
            src_cert.bytes.len() == src.slot_ref().sub_len,
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() && (#[trigger] old(
                    self,
                ).core_spec().frames_spec().meta(f)).state == STATE_EMPTY ==> src.slot_ref().loc
                    != old(self).core_spec().frames_spec().frame(f).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        self.put_gpu_sync_in_arena(
            ArenaId::DEFAULT,
            Tracked(instance),
            src_stream,
            src_timeline,
            key,
            src,
            Tracked(src_perm),
            Ghost(src_cert),
        )
    }

    /// Synchronously upload a full frame on a caller stream into `arena`'s GPU tier.
    pub fn put_gpu_sync_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        src_stream: &mut D::Stream,
        src_timeline: TimelineId,
        key: ObjectKey,
        src: &D::Slice<'_>,
        Tracked(src_perm): Tracked<&mut ReadPerm>,
        Ghost(src_cert): Ghost<ValueCertificate>,
    ) -> (r: BackendResult<(VersionId, FrameId)>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == arena && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(src_stream),
                        &old(self).core_spec(),
                        src_timeline,
                    )
                    &&& src_timeline != c.timeline_id_spec()
                    &&& old(src_stream).device_spec() == c.device_spec()
                    &&& src.slot_ref().sub_len == old(
                        self,
                    ).core_spec().frames_spec().tier_frame_size(c.device_tier_spec())
                    &&& (src.slot_ref().loc.space.is_gpu() && src.slot_ref().loc.space.gpu_device()
                        != c.device_spec() ==> (old(src_perm).frontier().last_writer matches Some(w)
                        ==> !(w.source.is_rdma_qp())))
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> src_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& src_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(src_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            super::nvme_storage::nvme_timeline_distinct(&old(self).nvme_spec(), src_timeline),
            super::peer_storage::peer_storage_timeline_distinct(
                &old(self).peers_spec(),
                src_timeline,
            ),
            old(self).core_spec().timelines_spec().confirmed_seq_spec()[src_timeline as int] + 1
                == old(self).core_spec().timelines_spec().next_seq_spec()[src_timeline as int],
            instance.id() == old(self).core_spec().instance_id(),
            src.well_formed(),
            src.instance_id() == old(self).core_spec().instance_id(),
            src.slot_ref().loc.node == old(self).core_spec().node(),
            old(src_perm).valid_cooperative(
                old(self).core_spec().instance_id(),
                src.slot_ref().loc,
            ),
            read_admitted(old(src_perm).frontier(), old(self).core_spec().citations()),
            replica_valid(
                old(self).core_spec().ledger_spec()@,
                old(self).core_spec().node(),
                src_cert,
            ),
            source_slice_valid(src_cert, src.slot_ref()),
            src_cert.slot == src.slot_ref(),
            src_cert.bytes.len() == src.slot_ref().sub_len,
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() && (#[trigger] old(
                    self,
                ).core_spec().frames_spec().meta(f)).state == STATE_EMPTY ==> src.slot_ref().loc
                    != old(self).core_spec().frames_spec().frame(f).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        if !is_caller_device_timeline::<D>(&self.core, src_timeline, src_stream) {
            return Err(CoreError::InvalidArgument);
        }
        if !self.core.timeline_is_idle(src_timeline) {
            return Err(CoreError::WouldConflict);
        }
        if !super::boundary::bind_caller_device_stream(
            &mut self.caller_device_streams,
            src_timeline,
            src_stream,
        ) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost src_ev = src_stream.source().source();
        proof {
            self.devices@[di as int].lemma_caller_stream_valid(*src_stream, &before, src_timeline);
            src_stream.lemma_source_kind();
        }
        let res = self.devices[di].put_device_sync(
            &mut self.core,
            Tracked(instance),
            src_stream,
            src_timeline,
            key,
            src,
            Tracked(src_perm),
            Ghost(src_cert),
        );
        let ghost after_put = self.core;
        if let Ok((ver, _frame)) = res {
            proof {
                Self::lemma_version_registry_enabled_iff(&self.core);
            }
            if self.core.version_registry_enabled() {
                proof {
                    lemma_core_wf_facts(&after_put);
                    assert(ver.seq < before.version_seq_limit_spec()) by {
                        reveal(core_transition);
                    }
                    assert(before.version_registry_spec()@->Some_0.source.min_seq()
                        <= before.next_version_seq_spec() as nat) by {
                        reveal(CacheCore::well_formed);
                    }
                }
                let Tracked(binding) = self.core.prebind_local_version(ver, Ghost(src_cert.bytes));
                self.core.register_version_binding(ver, Tracked(binding));
            }
        }
        proof {
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&after_put);
            lemma_core_wf_facts(&self.core);
            let fp = CoreFootprint::preserve_all(Some(src_timeline), Some(src_ev));
            assert(core_transition(&before, &self.core, fp)) by {
                reveal(core_transition);
                reveal(FrameTable::same_layout);
                reveal(FrameTable::same_directory);
            }
            assert(self.core.frames_spec().tier_frame_sizes_spec()
                == before.frames_spec().tier_frame_sizes_spec()) by {
                reveal(core_transition);
            }
            assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                &&& (#[trigger] self.hosts@[h]).timeline_spec() != src_timeline
                &&& self.hosts@[h].ctx.source@.source() != src_ev
            } by {
                assert(self.hosts@[h] == old(self).hosts_spec()[h]);
                assert(self.hosts@[h].well_formed(&before));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies {
                &&& (#[trigger] self.devices@[d]).timeline_id_spec() != src_timeline
                &&& self.devices@[d].event_source_spec() != src_ev
            } by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        if !before.frames_spec().versions_spec()@.contains_key(v) {
                            assert(res matches Ok((rv, _)) && rv == v);
                        }
                    }
                }
                assert forall|d: int| 0 <= d < self.devices@.len() implies (
                #[trigger] self.devices@[d]).pending_put_bindings_covered(
                    self.pending_device_bindings@,
                ) by {
                    self.devices@[d].lemma_pending_put_model();
                    self.devices@[d].lemma_pending_put_bindings(self.pending_device_bindings@);
                }
            }
        }
        res
    }

    /// Asynchronously gather multiple caller device slices into one GPU-VRAM frame
    /// in `ArenaId::DEFAULT`.
    pub fn put_gpu_scatter(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        key: ObjectKey,
        srcs: &[D::Slice<'_>],
        Tracked(src_perms): Tracked<&mut Map<int, ReadPerm>>,
        Ghost(src_certs): Ghost<Seq<ValueCertificate>>,
        Ghost(offsets): Ghost<Seq<usize>>,
        Ghost(bytes): Ghost<Seq<u8>>,
    ) -> (r: BackendResult<(VersionId, FrameId, Ticket, SyncPoint)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == ArenaId::DEFAULT && {
                    let c = old(self).devices_spec()[di];
                    &&& device_scatter_offsets_valid(
                        srcs@,
                        offsets,
                        old(self).core_spec().frames_spec().tier_frame_size(c.device_tier_spec()),
                    )
                    &&& bytes.len() == old(self).core_spec().frames_spec().tier_frame_size(
                        c.device_tier_spec(),
                    )
                },
            src_certs.len() == srcs@.len(),
            forall|i: int|
                0 <= i < srcs@.len() ==> {
                    &&& (#[trigger] srcs@[i]).instance_id() == old(self).core_spec().instance_id()
                    &&& srcs@[i].slot_ref().loc.node == old(self).core_spec().node()
                    &&& old(src_perms).dom().contains(i)
                    &&& old(src_perms)[i].valid_cooperative(
                        old(self).core_spec().instance_id(),
                        srcs@[i].slot_ref().loc,
                    )
                    &&& read_admitted(
                        old(src_perms)[i].frontier(),
                        old(self).core_spec().citations(),
                    )
                    &&& (forall|di: int|
                        0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                            self,
                        ).devices_spec()[di]).device_arena_spec() == ArenaId::DEFAULT ==> {
                            let c = old(self).devices_spec()[di];
                            srcs@[i].slot_ref().loc.space.is_gpu()
                                && srcs@[i].slot_ref().loc.space.gpu_device() != c.device_spec()
                                ==> (old(src_perms)[i].frontier().last_writer matches Some(w) ==> !(
                            w.source.is_rdma_qp()))
                        })
                    &&& replica_valid(
                        old(self).core_spec().ledger_spec()@,
                        old(self).core_spec().node(),
                        src_certs[i],
                    )
                    &&& source_slice_valid(src_certs[i], srcs@[i].slot_ref())
                    &&& src_certs[i].slot.well_formed()
                    &&& src_certs[i].bytes.len() == src_certs[i].slot.sub_len
                    &&& source_slice_bytes(src_certs[i], srcs@[i].slot_ref()) == bytes.subrange(
                        offsets[i] as int,
                        offsets[i + 1] as int,
                    )
                    &&& forall|f: FrameId|
                        f.0 < old(self).core_spec().frames_spec().metas_spec().len() && (
                        #[trigger] old(self).core_spec().frames_spec().meta(f)).state == STATE_EMPTY
                            ==> srcs@[i].slot_ref().loc != old(
                            self,
                        ).core_spec().frames_spec().frame(f).slot.loc
                },
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        self.put_gpu_scatter_in_arena(
            ArenaId::DEFAULT,
            Tracked(instance),
            key,
            srcs,
            Tracked(src_perms),
            Ghost(src_certs),
            Ghost(offsets),
            Ghost(bytes),
        )
    }

    /// Asynchronously gather multiple caller device slices into one GPU-VRAM frame in `arena`.
    pub fn put_gpu_scatter_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        key: ObjectKey,
        srcs: &[D::Slice<'_>],
        Tracked(src_perms): Tracked<&mut Map<int, ReadPerm>>,
        Ghost(src_certs): Ghost<Seq<ValueCertificate>>,
        Ghost(offsets): Ghost<Seq<usize>>,
        Ghost(bytes): Ghost<Seq<u8>>,
    ) -> (r: BackendResult<(VersionId, FrameId, Ticket, SyncPoint)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == arena && {
                    let c = old(self).devices_spec()[di];
                    &&& device_scatter_offsets_valid(
                        srcs@,
                        offsets,
                        old(self).core_spec().frames_spec().tier_frame_size(c.device_tier_spec()),
                    )
                    &&& bytes.len() == old(self).core_spec().frames_spec().tier_frame_size(
                        c.device_tier_spec(),
                    )
                },
            src_certs.len() == srcs@.len(),
            forall|i: int|
                0 <= i < srcs@.len() ==> {
                    &&& (#[trigger] srcs@[i]).instance_id() == old(self).core_spec().instance_id()
                    &&& srcs@[i].slot_ref().loc.node == old(self).core_spec().node()
                    &&& old(src_perms).dom().contains(i)
                    &&& old(src_perms)[i].valid_cooperative(
                        old(self).core_spec().instance_id(),
                        srcs@[i].slot_ref().loc,
                    )
                    &&& read_admitted(
                        old(src_perms)[i].frontier(),
                        old(self).core_spec().citations(),
                    )
                    &&& (forall|di: int|
                        0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                            self,
                        ).devices_spec()[di]).device_arena_spec() == arena ==> {
                            let c = old(self).devices_spec()[di];
                            srcs@[i].slot_ref().loc.space.is_gpu()
                                && srcs@[i].slot_ref().loc.space.gpu_device() != c.device_spec()
                                ==> (old(src_perms)[i].frontier().last_writer matches Some(w) ==> !(
                            w.source.is_rdma_qp()))
                        })
                    &&& replica_valid(
                        old(self).core_spec().ledger_spec()@,
                        old(self).core_spec().node(),
                        src_certs[i],
                    )
                    &&& source_slice_valid(src_certs[i], srcs@[i].slot_ref())
                    &&& src_certs[i].slot.well_formed()
                    &&& src_certs[i].bytes.len() == src_certs[i].slot.sub_len
                    &&& source_slice_bytes(src_certs[i], srcs@[i].slot_ref()) == bytes.subrange(
                        offsets[i] as int,
                        offsets[i + 1] as int,
                    )
                    &&& forall|f: FrameId|
                        f.0 < old(self).core_spec().frames_spec().metas_spec().len() && (
                        #[trigger] old(self).core_spec().frames_spec().meta(f)).state == STATE_EMPTY
                            ==> srcs@[i].slot_ref().loc != old(
                            self,
                        ).core_spec().frames_spec().frame(f).slot.loc
                },
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        if !super::boundary::device_slices_cover_frame(
            srcs,
            self.core.tier_frame_size(self.devices[di].device_tier_id()),
        ) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost old_devices = self.devices@;
        let mut device = self.devices.remove(di);
        let ghost before = self.core;
        let ghost before_device = device;
        let ghost before_bindings = self.pending_device_bindings@;
        let ghost tl = device.timeline_id_spec();
        let ghost src_ev = device.event_source_spec();
        let ghost fp = CoreFootprint::preserve_all(Some(tl), Some(src_ev));
        let res = device.put_device_scatter(
            &mut self.core,
            Tracked(instance),
            key,
            srcs,
            Tracked(src_perms),
            Ghost(src_certs),
            Ghost(offsets),
            Ghost(bytes),
        );
        if let Ok((ver, _, _, _)) = res {
            proof {
                Self::lemma_version_registry_enabled_iff(&self.core);
            }
            if self.core.version_registry_enabled() {
                let ghost after_put = self.core;
                proof {
                    lemma_core_wf_facts(&after_put);
                    assert(ver.seq < before.version_seq_limit_spec()) by {
                        reveal(core_transition);
                    }
                    assert(before.version_registry_spec()@->Some_0.source.min_seq()
                        <= before.next_version_seq_spec() as nat) by {
                        reveal(CacheCore::well_formed);
                    }
                }
                let Tracked(binding) = self.core.prebind_local_version(ver, Ghost(bytes));
                proof {
                    self.pending_device_bindings.borrow_mut().tracked_insert(ver, binding);
                    let binding_fp = CoreFootprint::preserve_all(None, None);
                    lemma_core_wf_facts(&after_put);
                    lemma_core_wf_facts(&self.core);
                    assert(core_transition(&after_put, &self.core, binding_fp)) by {
                        reveal(core_transition);
                        reveal(FrameTable::same_layout);
                    }
                    device.preserve_across_core_transition(&after_put, &self.core, binding_fp);
                    assert(core_transition(&before, &self.core, fp)) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        proof {
            before_device.lemma_device_layout(&before);
            device.lemma_same_config(&before_device);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                before_device.lemma_pending_put_bindings(before_bindings);
                device.lemma_pending_put_bindings(self.pending_device_bindings@);
                let before_puts = before_device.pending_puts_spec();
                let puts = device.pending_puts_spec();
                assert forall|i: int| 0 <= i < puts.len() implies (
                #[trigger] puts[i]).binding_covered(self.pending_device_bindings@) by {
                    if i < before_puts.len() {
                        assert(puts[i] == before_puts[i]);
                        assert(before_puts[i].binding_covered(before_bindings));
                        if let Ok((ver, _, _, _)) = res {
                            before_device.lemma_pending_put_valid(&before, i);
                            assert(!puts[i].publishes_version(ver));
                        }
                    } else {
                        assert(i == before_puts.len());
                        assert(puts[i] == puts.last());
                    }
                }
                assert forall|j: int| 0 <= j < self.devices@.len() implies (
                #[trigger] self.devices@[j]).pending_put_bindings_covered(
                    self.pending_device_bindings@,
                ) by {
                    let c = self.devices@[j];
                    c.lemma_pending_put_model();
                    c.lemma_pending_put_bindings(before_bindings);
                    c.lemma_pending_put_bindings(self.pending_device_bindings@);
                    let cputs = c.pending_puts_spec();
                    assert forall|k: int| 0 <= k < cputs.len() implies (
                    #[trigger] cputs[k]).binding_covered(self.pending_device_bindings@) by {
                        assert(cputs[k].binding_covered(before_bindings));
                        if let Ok((ver, _, _, _)) = res {
                            c.lemma_pending_put_valid(&before, k);
                            assert(ver.seq < before.version_seq_limit_spec()) by {
                                reveal(core_transition);
                            }
                            assert(!cputs[k].publishes_version(ver));
                        }
                    }
                }
                assert forall|j: int| 0 <= j < self.devices@.len() implies {
                    &&& device_put_binding_versions(device.pending_puts_spec()).disjoint(
                        device_put_binding_versions(
                            (#[trigger] self.devices@[j]).pending_puts_spec(),
                        ),
                    )
                    &&& device_put_binding_versions(self.devices@[j].pending_puts_spec()).disjoint(
                        device_put_binding_versions(device.pending_puts_spec()),
                    )
                } by {
                    let dputs = device.pending_puts_spec();
                    let jputs = self.devices@[j].pending_puts_spec();
                    assert forall|v: VersionId|
                        device_put_binding_versions(dputs).contains(
                            v,
                        ) implies !device_put_binding_versions(jputs).contains(v) by {
                        let k = choose|k: int|
                            0 <= k < dputs.len() && (#[trigger] dputs[k]).publishes_new_version(v);
                        if k < before_puts.len() {
                            assert(before_puts[k] == dputs[k]);
                            assert(device_put_binding_versions(before_puts).contains(v));
                        } else {
                            assert(res matches Ok((ver, _, _, _)) && v == ver);
                            assert(v.seq < before.version_seq_limit_spec()) by {
                                reveal(core_transition);
                            }
                            if device_put_binding_versions(jputs).contains(v) {
                                let jk = choose|jk: int|
                                    0 <= jk < jputs.len() && (
                                    #[trigger] jputs[jk]).publishes_new_version(v);
                                self.devices@[j].lemma_pending_put_valid(&before, jk);
                                assert(false);
                            }
                        }
                    }
                }
                lemma_core_wf_facts(&before);
                lemma_core_wf_facts(&self.core);
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(before.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            } else {
                assert forall|j: int| 0 <= j < self.devices@.len() implies {
                    &&& device_put_binding_versions(device.pending_puts_spec()).disjoint(
                        device_put_binding_versions(
                            (#[trigger] self.devices@[j]).pending_puts_spec(),
                        ),
                    )
                    &&& device_put_binding_versions(self.devices@[j].pending_puts_spec()).disjoint(
                        device_put_binding_versions(device.pending_puts_spec()),
                    )
                } by {
                    let dputs = device.pending_puts_spec();
                    let before_puts = before_device.pending_puts_spec();
                    let jputs = self.devices@[j].pending_puts_spec();
                    assert forall|v: VersionId|
                        device_put_binding_versions(dputs).contains(
                            v,
                        ) implies !device_put_binding_versions(jputs).contains(v) by {
                        let k = choose|k: int|
                            0 <= k < dputs.len() && (#[trigger] dputs[k]).publishes_new_version(v);
                        if k < before_puts.len() {
                            assert(before_puts[k] == dputs[k]);
                            assert(device_put_binding_versions(before_puts).contains(v));
                        } else {
                            assert(res matches Ok((ver, _, _, _)) && v == ver);
                            lemma_core_wf_facts(&self.core);
                            assert(v.seq < before.version_seq_limit_spec()) by {
                                reveal(core_transition);
                            }
                            if device_put_binding_versions(jputs).contains(v) {
                                let jk = choose|jk: int|
                                    0 <= jk < jputs.len() && (
                                    #[trigger] jputs[jk]).publishes_new_version(v);
                                self.devices@[j].lemma_pending_put_valid(&before, jk);
                                assert(false);
                            }
                        }
                    }
                }
            }
        }
        self.devices.insert(di, device);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|j: int| 0 <= j < self.devices@.len() && j != di as int implies (
            #[trigger] self.devices@[j]) == old_devices[j] by {}
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[a].id
                            && before.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.devices@[d].device_tier_spec() == t);
                    assert(self.devices@[d].device_arena_spec() == self.arenas@[a].id);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()
                        == before.frames_spec().tier_frame_sizes_spec()) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        res
    }

    /// Return the raw `CUevent` address backing a pending `SyncPoint`, if still live.
    pub fn cuda_event_handle(&self, point: SyncPoint) -> Option<usize>
        requires
            self.well_formed(),
    {
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
            decreases self.devices@.len() - di,
        {
            if let Some(handle) = self.devices[di].sync_point_event_raw_handle(point) {
                return Some(handle);
            }
            di += 1;
        }
        None
    }

    /// Asynchronously copy `src_frame` between GPU VRAM and attached Pinned Host DRAM
    /// without calling `stream_synchronize`. Returns `(dst_frame, ticket, sync_point)`.
    pub fn copy_hop_device(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
        dst_tier: TierId,
    ) -> (r: BackendResult<(FrameId, Ticket, SyncPoint)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        hide(CacheCore::well_formed);
        if dst_tier.as_index() >= self.core.tier_count() || src_frame.0 as usize
            >= self.core.frame_count() {
            return Err(CoreError::InvalidArgument);
        }
        let Some(di) = self.device_index_for_target_or_frame(src_frame, dst_tier) else {
            return Err(CoreError::UnsupportedTier);
        };
        let ghost old_devices = self.devices@;
        let mut device = self.devices.remove(di);
        let ghost before = self.core;
        let ghost before_device = device;
        let ghost tl = device.timeline_id_spec();
        let ghost src_ev = device.event_source_spec();
        let ghost fp = CoreFootprint::preserve_all(Some(tl), Some(src_ev));
        let res = device.copy_hop_device(
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            src_frame,
            dst_tier,
        );
        proof {
            before_device.lemma_device_layout(&before);
            device.lemma_same_config(&before_device);
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            let before_puts = before_device.pending_puts_spec();
            let puts = device.pending_puts_spec();
            if self.core.has_version_registry() {
                lemma_core_wf_facts(&before);
                lemma_core_wf_facts(&self.core);
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(before.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
                before_device.lemma_pending_put_bindings(self.pending_device_bindings@);
                device.lemma_pending_put_bindings(self.pending_device_bindings@);
                assert forall|i: int| 0 <= i < puts.len() implies (
                #[trigger] puts[i]).binding_covered(self.pending_device_bindings@) by {
                    if i < before_puts.len() {
                        assert(puts[i] == before_puts[i]);
                    } else {
                        assert(puts == before_puts.push(puts.last()));
                        assert(i == before_puts.len());
                        assert(puts[i] == puts.last());
                        assert(puts[i].binding_covered(self.pending_device_bindings@));
                    }
                }
            }
            assert forall|j: int| 0 <= j < self.devices@.len() implies {
                &&& device_put_binding_versions(puts).disjoint(
                    device_put_binding_versions((#[trigger] self.devices@[j]).pending_puts_spec()),
                )
                &&& device_put_binding_versions(self.devices@[j].pending_puts_spec()).disjoint(
                    device_put_binding_versions(puts),
                )
            } by {
                let jputs = self.devices@[j].pending_puts_spec();
                assert forall|v: VersionId|
                    device_put_binding_versions(puts).contains(
                        v,
                    ) implies !device_put_binding_versions(jputs).contains(v) by {
                    let k = choose|k: int|
                        0 <= k < puts.len() && (#[trigger] puts[k]).publishes_new_version(v);
                    assert(k < before_puts.len());
                    assert(before_puts[k] == puts[k]);
                    assert(device_put_binding_versions(before_puts).contains(v));
                }
            }
        }
        self.devices.insert(di, device);
        proof {
            assert(self.devices@.len() == old_devices.len());
            assert forall|j: int| 0 <= j < self.devices@.len() && j != di as int implies (
            #[trigger] self.devices@[j]) == old_devices[j] by {}
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).gpu_tier matches Some(t) ==> exists|d: int|
                0 <= d < self.devices@.len() && (#[trigger] self.devices@[d]).device_tier_spec()
                    == t && self.devices@[d].device_arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].gpu_tier {
                    let d = choose|d: int|
                        0 <= d < old_devices.len() && (#[trigger] old_devices[d]).device_tier_spec()
                            == t && old_devices[d].device_arena_spec() == self.arenas@[a].id
                            && before.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.devices@[d].device_tier_spec() == t);
                    assert(self.devices@[d].device_arena_spec() == self.arenas@[a].id);
                    assert(self.core.frames_spec().tier_frame_sizes_spec()
                        == before.frames_spec().tier_frame_sizes_spec()) by {
                        reveal(core_transition);
                    }
                }
            }
        }
        res
    }

    /// Unified non-blocking 1-hop copy across local tiers (GPU <-> Pinned DRAM, or DRAM <-> NVMe).
    pub fn copy_hop(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
        dst_tier: TierId,
    ) -> (r: BackendResult<(FrameId, Ticket, Option<SyncPoint>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
    {
        if dst_tier.as_index() >= self.core.tier_count() || src_frame.0 as usize
            >= self.core.frame_count() {
            return Err(CoreError::InvalidArgument);
        }
        #[cfg(feature = "nvme")]
        {
            if let Some(ni_src) = nvme_index_for_frame(&self.nvme, src_frame) {
                let nvme_arena = self.nvme[ni_src].arena_id();
                if let Some(hi) = self.host_index_for_tier(dst_tier) {
                    if self.hosts[hi].arena_id().0 == nvme_arena.0 {
                        let (dst_frame, ticket) = self.stage_nvme_to_dram(
                            Tracked(instance),
                            Tracked(shares),
                            src_frame,
                        )?;
                        let _ = self.submit_nvme_at(ni_src)?;
                        return Ok((dst_frame, ticket, None));
                    }
                }
                return Err(CoreError::UnsupportedTier);
            }
            if let Some(ni_dst) = nvme_index_for_tier(&self.nvme, dst_tier) {
                let nvme_arena = self.nvme[ni_dst].arena_id();
                if let Some(hi) = self.host_index_for_frame(src_frame) {
                    if self.hosts[hi].arena_id().0 == nvme_arena.0 {
                        let (dst_frame, ticket) = self.stage_dram_to_nvme(
                            Tracked(instance),
                            Tracked(shares),
                            src_frame,
                        )?;
                        let _ = self.submit_nvme_at(ni_dst)?;
                        return Ok((dst_frame, ticket, None));
                    }
                }
                return Err(CoreError::UnsupportedTier);
            }
        }
        let (dst_frame, ticket, sync_point) = self.copy_hop_device(
            Tracked(instance),
            Tracked(shares),
            src_frame,
            dst_tier,
        )?;
        Ok((dst_frame, ticket, Some(sync_point)))
    }

    /// Synchronously copy `src_frame` into `dst_tier` on `src_stream`.
    pub fn copy_hop_cuda_sync(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_stream: &mut D::Stream,
        src_timeline: TimelineId,
        src_frame: FrameId,
        dst_tier: TierId,
    ) -> (r: BackendResult<(VersionId, FrameId)>)
        requires
            old(self).well_formed(),
            forall|di: int|
                0 <= di < old(self).devices_spec().len() && ((#[trigger] old(
                    self,
                ).devices_spec()[di]).owns_device(src_frame) || old(
                    self,
                ).devices_spec()[di].owns_pinned_host(src_frame) || old(
                    self,
                ).devices_spec()[di].device_tier_spec() == dst_tier || (old(
                    self,
                ).devices_spec()[di].pinned_host_layout_spec() matches Some((ht, _, _)) && ht
                    == dst_tier)) ==> {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(src_stream),
                        &old(self).core_spec(),
                        src_timeline,
                    )
                    &&& src_timeline != c.timeline_id_spec()
                    &&& old(src_stream).device_spec() == c.device_spec()
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> src_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& src_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(src_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            super::nvme_storage::nvme_timeline_distinct(&old(self).nvme_spec(), src_timeline),
            super::peer_storage::peer_storage_timeline_distinct(
                &old(self).peers_spec(),
                src_timeline,
            ),
            old(self).core_spec().timelines_spec().confirmed_seq_spec()[src_timeline as int] + 1
                == old(self).core_spec().timelines_spec().next_seq_spec()[src_timeline as int],
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        hide(CacheCore::well_formed);
        if src_frame.0 as usize >= self.core.frame_count() || dst_tier.as_index()
            >= self.core.tier_count() {
            return Err(CoreError::InvalidArgument);
        }
        let Some(di) = self.device_index_for_target_or_frame(src_frame, dst_tier) else {
            return Err(CoreError::UnsupportedTier);
        };
        if !is_caller_device_timeline::<D>(&self.core, src_timeline, src_stream) {
            return Err(CoreError::InvalidArgument);
        }
        if !self.core.timeline_is_idle(src_timeline) {
            return Err(CoreError::WouldConflict);
        }
        if !super::boundary::bind_caller_device_stream(
            &mut self.caller_device_streams,
            src_timeline,
            src_stream,
        ) {
            return Err(CoreError::InvalidArgument);
        }
        let ghost before = self.core;
        let ghost src_source = src_stream.source().source();
        proof {
            assert(self.devices@[di as int] == old(self).devices_spec()[di as int]);
            self.devices@[di as int].lemma_caller_stream_valid(*src_stream, &before, src_timeline);
            src_stream.lemma_source_kind();
        }
        let res = self.devices[di].copy_hop_sync(
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            src_stream,
            src_timeline,
            src_frame,
            dst_tier,
        );
        proof {
            assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                &&& (#[trigger] self.hosts@[h]).timeline_spec() != src_timeline
                &&& self.hosts@[h].ctx.source@.source() != src_source
            } by {
                assert(self.hosts@[h] == old(self).hosts_spec()[h]);
                assert(self.hosts@[h].well_formed(&before));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies {
                &&& (#[trigger] self.devices@[d]).timeline_id_spec() != src_timeline
                &&& self.devices@[d].event_source_spec() != src_source
            } by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(src_timeline), Some(src_source)),
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(before.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            }
        }
        res
    }

    /// Synchronize all backend device streams and publish all completed GPU writes.
    pub fn synchronize_cuda(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r:
        BackendResult<DevicePollReport>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        if self.devices.is_empty() {
            return Err(CoreError::UnsupportedTier);
        }
        let mut total = DevicePollReport::empty();
        let mut di: usize = 0;
        while di < self.devices.len()
            invariant
                di <= self.devices@.len(),
                self.well_formed(),
                instance.id() == self.core.instance_id(),
                self.hosts == old(self).hosts,
                self.nvme == old(self).nvme,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                self.core.node_id_spec() == old(self).core_spec().node_id_spec(),
                self.core.instance_id() == old(self).core_spec().instance_id(),
                self.core.tiers_spec() == old(self).core_spec().tiers_spec(),
                old(self).core_spec().spec_spec()@.versions_monotonic(self.core.spec_spec()@),
            decreases self.devices@.len() - di,
        {
            let ghost iter_spec = self.core.spec_spec()@;
            let res = self.sync_one_device(di, Tracked(instance));
            proof {
                lemma_versions_monotonic_trans(
                    old(self).core.spec_spec()@,
                    iter_spec,
                    self.core.spec_spec()@,
                );
            }
            match res {
                Ok(rep) => {
                    total.events_completed = total.events_completed.saturating_add(
                        rep.events_completed,
                    );
                    total.writes_published = total.writes_published.saturating_add(
                        rep.writes_published,
                    );
                },
                Err(e) => return Err(e),
            }
            di += 1;
        }
        Ok(total)
    }

    /// Read `key` in `ArenaId::DEFAULT` into caller host slice `dst`.
    pub fn get_into_host(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
        dst: &mut [u8],
    ) -> (r: BackendResult<Option<VersionId>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(dst)@.len() == old(dst)@.len(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok(Some(v)) ==> final(self).core_spec().spec_spec()@.versions.contains_key(v)
                && final(dst)@.len() == final(self).core_spec().spec_spec()@.versions[v].len()
                && exists|read_ev: TransferEvent, cert: ValueCertificate| #[trigger]
                host_read_witness(&final(self).core_spec(), read_ev, cert, v, final(dst)@),
    {
        self.get_into_host_in_arena(ArenaId::DEFAULT, Tracked(instance), Tracked(shares), key, dst)
    }

    /// Read `key` in `arena` into caller host slice `dst`: hits Host DRAM directly (1-hop),
    /// or warms Host DRAM from GPU VRAM (2-hop D2H) or Local NVMe (2-hop `io_uring`)
    /// before reading.
    pub fn get_into_host_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
        dst: &mut [u8],
    ) -> (r: BackendResult<Option<VersionId>>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(dst)@.len() == old(dst)@.len(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok(Some(v)) ==> final(self).core_spec().spec_spec()@.versions.contains_key(v)
                && final(dst)@.len() == final(self).core_spec().spec_spec()@.versions[v].len()
                && exists|read_ev: TransferEvent, cert: ValueCertificate| #[trigger]
                host_read_witness(&final(self).core_spec(), read_ev, cert, v, final(dst)@),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let host_tier = self.hosts[hi].tier;
        if dst.len() != self.core.registered_tier_frame_size(host_tier) {
            return Err(CoreError::InvalidArgument);
        }
        // 1-hop: direct Host DRAM hit.

        if let Some((frame, _ver)) = self.core.lookup_tier(key, host_tier) {
            let ghost reader = self.host_ctx.source@.next_event();
            let ghost cert = self.core.frames_spec().frame(frame).cert.unwrap();
            let v = self.read_host_frame(Tracked(instance), Tracked(shares), frame, dst)?;
            assert(host_read_witness(&self.core, reader, cert, v, dst@));
            return Ok(Some(v));
        }
        // 2-hop: GPU VRAM -> Pinned Host DRAM -> Caller host slice.

        if let Some(di) = self.device_index_for_arena(arena) {
            if self.devices[di].has_pinned_host() {
                let gpu_tier = self.devices[di].device_tier_id();
                if let Some((gpu_frame, _ver)) = self.core.lookup_tier(key, gpu_tier) {
                    let _ = self.copy_hop_device(
                        Tracked(instance),
                        Tracked(shares),
                        gpu_frame,
                        host_tier,
                    )?;
                    let _ = self.synchronize_cuda(Tracked(instance))?;
                    if let Some((dram_frame, _v)) = self.core.lookup_tier(key, host_tier) {
                        let ghost reader = self.host_ctx.source@.next_event();
                        let ghost cert = self.core.frames_spec().frame(dram_frame).cert.unwrap();
                        let v = self.read_host_frame(
                            Tracked(instance),
                            Tracked(shares),
                            dram_frame,
                            dst,
                        )?;
                        assert(host_read_witness(&self.core, reader, cert, v, dst@));
                        return Ok(Some(v));
                    }
                    return Err(CoreError::StaleReplica);
                }
            }
        }
        // 2-hop: Local NVMe -> Host DRAM -> Caller host slice.

        #[cfg(feature = "nvme")]
        if let Some(ni) = nvme_index_for_arena(&self.nvme, arena) {
            let nvme_tier = self.nvme[ni].tier;
            if self.core.lookup_tier(key, nvme_tier).is_some() {
                let (_dram_frame, ticket) = match self.warm_host_from_nvme_in_arena(
                    arena,
                    Tracked(instance),
                    Tracked(shares),
                    key,
                ) {
                    Ok(pair) => pair,
                    Err((e, _)) => return Err(e),
                };
                if let Err((e, _)) = self.wait_nvme_ticket(Tracked(instance), ticket) {
                    return Err(e);
                }
                if let Some((dram_frame, _v)) = self.core.lookup_tier(key, host_tier) {
                    let ghost reader = self.host_ctx.source@.next_event();
                    let ghost cert = self.core.frames_spec().frame(dram_frame).cert.unwrap();
                    let v = self.read_host_frame(
                        Tracked(instance),
                        Tracked(shares),
                        dram_frame,
                        dst,
                    )?;
                    assert(host_read_witness(&self.core, reader, cert, v, dst@));
                    return Ok(Some(v));
                }
                return Err(CoreError::StaleReplica);
            }
        }
        Ok(None)
    }

    /// Read a published Host-DRAM frame directly into `dst`.
    pub fn read_host_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst: &mut [u8],
    ) -> (r: BackendResult<VersionId>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).nvme_spec() == old(self).nvme_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            final(dst)@.len() == old(dst)@.len(),
            r matches Ok(ver) ==> old(self).core_spec().frames_spec().meta(frame).state
                == STATE_PUBLISHED && old(self).core_spec().frames_spec().frame(frame).bound_version
                == Some(ver) && old(self).core_spec().frames_spec().frame(frame).cert is Some
                && host_read_witness(
                &final(self).core_spec(),
                old(self).host_ctx_spec().source@.next_event(),
                old(self).core_spec().frames_spec().frame(frame).cert.unwrap(),
                ver,
                final(dst)@,
            ),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        let Some(hi) = self.host_index_for_frame(frame) else {
            return Err(CoreError::InvalidArgument);
        };
        let ghost before = self.core;
        let ghost src = self.host_ctx.source@.source();
        let res = self.hosts[hi].read_frame_into_with(
            &mut self.host_ctx,
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            frame,
            dst,
        );
        proof {
            let fp = CoreFootprint::preserve_all(None, Some(src));
            assert forall|h: int| 0 <= h < self.hosts@.len() implies (
            #[trigger] self.hosts@[h]).well_formed(&self.core) by {
                if h != hi as int {
                    lemma_core_transition_preserves_host(&before, &self.core, fp, &self.hosts@[h]);
                }
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies (
            #[trigger] self.devices@[d]).well_formed(&self.core) by {
                self.devices@[d].preserve_across_core_transition(&before, &self.core, fp);
            }
            lemma_preserve_nvme(&before, &self.core, fp, &self.nvme);
            lemma_preserve_peer_storage(&before, &self.core, fp, &self.peers);
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(FrameTable::same_directory);
                }
            }
        }
        res
    }
}

#[cfg(feature = "nvme")]
impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    pub(super) fn submit_nvme_at(&mut self, ni: usize) -> (r: BackendResult<usize>)
        requires
            old(self).well_formed(),
            ni < old(self).nvme_spec()@.len(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).nvme_spec()@[ni as int].timeline_spec() == old(
                self,
            ).nvme_spec()@[ni as int].timeline_spec(),
            final(self).nvme_spec()@[ni as int].arena_spec() == old(
                self,
            ).nvme_spec()@[ni as int].arena_spec(),
            final(self).nvme_spec()@[ni as int].tier_spec() == old(
                self,
            ).nvme_spec()@[ni as int].tier_spec(),
            final(self).nvme_spec()@[ni as int].pending_transfers_spec() == old(
                self,
            ).nvme_spec()@[ni as int].pending_transfers_spec(),
            final(self).nvme_spec()@[ni as int].poll_footprint() == old(
                self,
            ).nvme_spec()@[ni as int].poll_footprint(),
            final(self).nvme_spec()@[ni as int].pending_from(&old(self).nvme_spec()@[ni as int]),
    {
        let ghost old_nvme = self.nvme;
        let mut nvme = self.nvme.remove(ni);
        let res = nvme.submit(Ghost(&self.core));
        self.nvme.insert(ni, nvme);
        proof {
            assert(self.nvme@.len() == old_nvme@.len());
            assert forall|j: int| 0 <= j < self.nvme@.len() && j != ni as int implies (
            #[trigger] self.nvme@[j]) == old_nvme@[j] by {}
            assert(nvme_pairwise_disjoint(self.nvme@)) by {
                assert forall|i: int, j: int|
                    0 <= i < j < self.nvme@.len() implies nvme_pair_disjoint(
                    #[trigger] &self.nvme@[i],
                    #[trigger] &self.nvme@[j],
                ) by {
                    assert(nvme_pair_disjoint(&old_nvme@[i], &old_nvme@[j]));
                    assert(self.nvme@[i].pending_transfers_spec()
                        == old_nvme@[i].pending_transfers_spec());
                    assert(self.nvme@[j].pending_transfers_spec()
                        == old_nvme@[j].pending_transfers_spec());
                }
            }
            #[cfg(feature = "rdma")]
            {
                assert forall|p: int| 0 <= p < self.peers@.len() implies nvme_peer_pulls_disjoint(
                    &self.nvme,
                    (#[trigger] self.peers@[p]).pending_pulls@,
                ) by {
                    let pulls = self.peers@[p].pending_pulls@;
                    assert forall|n: int, k: int, j: int|
                        0 <= n < self.nvme@.len() && 0 <= k
                            < self.nvme@[n].pending_transfers_spec().len() && 0 <= j
                            < pulls.len() implies ((
                    #[trigger] self.nvme@[n].pending_transfers_spec()[k]) matches Some(op)
                        ==> op.hop.dst_frame != (#[trigger] pulls[j]).pull.handle.frame) by {
                        assert(self.nvme@[n].pending_transfers_spec()
                            == old_nvme@[n].pending_transfers_spec());
                    }
                }
            }
            assert forall|a: int| 0 <= a < self.arenas@.len() implies ((
            #[trigger] self.arenas@[a]).nvme_tier matches Some(t) ==> exists|n: int|
                0 <= n < self.nvme@.len() && (#[trigger] self.nvme@[n]).tier_spec() == t
                    && self.nvme@[n].arena_spec() == self.arenas@[a].id
                    && self.core.frames_spec().tier_frame_size(t)
                    == self.arenas@[a].block_size) by {
                if let Some(t) = self.arenas@[a].nvme_tier {
                    let n = choose|n: int|
                        0 <= n < old_nvme@.len() && (#[trigger] old_nvme@[n]).tier_spec() == t
                            && old_nvme@[n].arena_spec() == self.arenas@[a].id
                            && self.core.frames_spec().tier_frame_size(t)
                            == self.arenas@[a].block_size;
                    assert(self.nvme@[n].tier_spec() == t);
                    assert(self.nvme@[n].arena_spec() == self.arenas@[a].id);
                }
            }
        }
        res
    }

    fn nvme_index_for_timeline(&self, tl: TimelineId) -> (r: Option<usize>)
        requires
            self.well_formed(),
        ensures
            match r {
                Some(ni) => ni < self.nvme@.len() && self.nvme@[ni as int].timeline_spec() == tl,
                None => forall|k: int|
                    0 <= k < self.nvme@.len() ==> (#[trigger] self.nvme@[k]).timeline_spec() != tl,
            },
    {
        let mut ni: usize = 0;
        while ni < self.nvme.len()
            invariant
                ni <= self.nvme@.len(),
                forall|k: int| 0 <= k < ni ==> (#[trigger] self.nvme@[k]).timeline_spec() != tl,
            decreases self.nvme@.len() - ni,
        {
            if self.nvme[ni].timeline == tl {
                return Some(ni);
            }
            ni += 1;
        }
        None
    }

    /// Submit staged operations on every registered NVMe arena backend.
    pub fn submit_staged_nvme(&mut self) -> (r: BackendResult<usize>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
    {
        let mut total: usize = 0;
        let mut ni: usize = 0;
        while ni < self.nvme.len()
            invariant
                ni <= self.nvme@.len(),
                self.well_formed(),
                self.core == old(self).core,
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                self.nvme@.len() == old(self).nvme@.len(),
            decreases self.nvme@.len() - ni,
        {
            let submitted = self.submit_nvme_at(ni)?;
            total = total.saturating_add(submitted);
            ni += 1;
        }
        Ok(total)
    }

    /// Alias for `submit_staged_nvme` across all arenas.
    pub fn flush_staged(&mut self) -> (r: BackendResult<usize>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).core_spec() == old(self).core_spec(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
    {
        self.submit_staged_nvme()
    }

    /// Stage and submit an async Host-DRAM -> Local-NVMe tier-down copy hop in `DEFAULT_ARENA_ID`.
    pub fn tier_dram_to_nvme(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, Ticket), (CoreError, Option<Ticket>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            r matches Err((_, Some(ticket))) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
    {
        self.tier_dram_to_nvme_in_arena(ArenaId::DEFAULT, Tracked(instance), Tracked(shares), key)
    }

    /// Alias for `tier_dram_to_nvme`.
    pub fn spill_host_to_nvme(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, Ticket), (CoreError, Option<Ticket>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            r matches Err((_, Some(ticket))) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
    {
        self.tier_dram_to_nvme_in_arena(ArenaId::DEFAULT, Tracked(instance), Tracked(shares), key)
    }

    /// Stage and submit an async Host-DRAM -> Local-NVMe tier-down copy hop in `arena`.
    pub fn tier_dram_to_nvme_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, Ticket), (CoreError, Option<Ticket>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            r matches Err((_, Some(ticket))) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
    {
        hide(CacheCore::well_formed);
        let Some(hi) = self.host_index_for_arena(arena) else {
            return Err((CoreError::UnsupportedTier, None));
        };
        let Some(ni) = nvme_index_for_arena(&self.nvme, arena) else {
            return Err((CoreError::UnsupportedTier, None));
        };
        let Some((src_frame, _ver)) = self.core.lookup_tier(key, self.hosts[hi].tier) else {
            return Err((CoreError::Miss, None));
        };
        let (dst_frame, ticket) = match self.stage_dram_to_nvme(
            Tracked(instance),
            Tracked(shares),
            src_frame,
        ) {
            Ok(pair) => pair,
            Err(e) => return Err((e, None)),
        };
        let submit_res = self.submit_nvme_at(ni);
        let rem_staged = self.nvme[ni].staged_len();
        match submit_res {
            Ok(n) if n > 0 && rem_staged == 0 => Ok((dst_frame, ticket)),
            Ok(_) => Err((CoreError::WouldConflict, Some(ticket))),
            Err(e) => Err((e, Some(ticket))),
        }
    }

    /// Stage a Host-DRAM -> Local-NVMe copy hop for `src_frame` into its arena's NVMe backend.
    pub fn stage_dram_to_nvme(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
    ) -> (r: BackendResult<(FrameId, Ticket)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
    {
        hide(CacheCore::well_formed);
        if src_frame.0 as usize >= self.core.frame_count() {
            return Err(CoreError::InvalidArgument);
        }
        let Some(hi) = self.host_index_for_frame(src_frame) else {
            return Err(CoreError::UnsupportedTier);
        };
        let arena = self.hosts[hi].arena_id();
        let Some(ni) = nvme_index_for_arena(&self.nvme, arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let host = &self.hosts[hi];
        let ghost old_nvme = self.nvme;
        let mut nvme = self.nvme.remove(ni);
        let ghost before = self.core;
        let ghost tl = nvme.timeline;
        let ghost src_ev = nvme.ring.source().source();
        let ghost fp = CoreFootprint::preserve_all(Some(tl), Some(src_ev));
        let staged = nvme.stage_dram_to_nvme(
            host,
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            src_frame,
        );
        proof {
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(before.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            }
        }
        self.nvme.insert(ni, nvme);
        proof {
            assert(self.nvme@.len() == old_nvme@.len());
            assert forall|j: int| 0 <= j < self.nvme@.len() && j != ni as int implies (
            #[trigger] self.nvme@[j]) == old_nvme@[j] by {}
            Self::lemma_nvme_reinsert_stage(
                &before,
                &self.core,
                &old_nvme,
                &self.nvme,
                ni as int,
                &self.hosts,
                &self.devices,
                &self.peers,
                &self.arenas,
            );
        }
        staged
    }

    /// Stage and submit an async Local-NVMe -> Host-DRAM warm-up copy hop in `DEFAULT_ARENA_ID`.
    pub fn warm_host_from_nvme(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, Ticket), (CoreError, Option<Ticket>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            r matches Err((_, Some(ticket))) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
    {
        self.warm_host_from_nvme_in_arena(ArenaId::DEFAULT, Tracked(instance), Tracked(shares), key)
    }

    /// Stage and submit an async Local-NVMe -> Host-DRAM warm-up copy hop in `arena`.
    pub fn warm_host_from_nvme_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, Ticket), (CoreError, Option<Ticket>)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            r matches Err((_, Some(ticket))) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            forall|ni: int|
                0 <= ni < old(self).nvme_spec()@.len() && (#[trigger] old(
                    self,
                ).nvme_spec()@[ni]).arena_spec() == arena ==> {
                    &&& core_transition(
                        &old(self).core_spec(),
                        &final(self).core_spec(),
                        CoreFootprint::preserve_all(
                            Some(old(self).nvme_spec()@[ni].timeline_spec()),
                            Some(old(self).nvme_spec()@[ni].ring_spec().source().source()),
                        ),
                    )
                    &&& final(self).nvme_spec()@[ni].timeline_spec() == old(
                        self,
                    ).nvme_spec()@[ni].timeline_spec()
                    &&& (r matches Ok((_, ticket)) ==> ticket.timeline_id() == old(
                        self,
                    ).nvme_spec()@[ni].timeline_spec())
                },
    {
        hide(CacheCore::well_formed);
        let Some(ni) = nvme_index_for_arena(&self.nvme, arena) else {
            return Err((CoreError::UnsupportedTier, None));
        };
        let nvme_tier = self.nvme[ni].tier;
        let Some((src_frame, _ver)) = self.core.lookup_tier(key, nvme_tier) else {
            proof {
                lemma_core_transition_refl(
                    &self.core,
                    CoreFootprint::preserve_all(
                        Some(self.nvme@[ni as int].timeline_spec()),
                        Some(self.nvme@[ni as int].ring_spec().source().source()),
                    ),
                );
            }
            return Err((CoreError::Miss, None));
        };
        proof {
            crate::backends::lemma_slab_owns_tier_frame(
                &self.core,
                self.nvme@[ni as int].tier_spec(),
                self.nvme@[ni as int].first_frame_spec(),
                self.nvme@[ni as int].num_frames_spec(),
                self.nvme@[ni as int].file_spec().space(),
                src_frame,
            );
        }
        let (dst_frame, ticket) = match self.stage_nvme_to_dram(
            Tracked(instance),
            Tracked(shares),
            src_frame,
        ) {
            Ok(pair) => pair,
            Err(e) => return Err((e, None)),
        };
        let ghost pre_submit_nvme = self.nvme;
        let submit_res = self.submit_nvme_at(ni);
        proof {
            lemma_nvme_same_config_trans(&old(self).nvme_spec(), &pre_submit_nvme, &self.nvme);
        }
        let rem_staged = self.nvme[ni].staged_len();
        match submit_res {
            Ok(n) if n > 0 && rem_staged == 0 => Ok((dst_frame, ticket)),
            Ok(_) => Err((CoreError::WouldConflict, Some(ticket))),
            Err(e) => Err((e, Some(ticket))),
        }
    }

    /// Stage a Local-NVMe -> Host-DRAM copy hop for `src_frame` in its arena.
    pub fn stage_nvme_to_dram(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        src_frame: FrameId,
    ) -> (r: BackendResult<(FrameId, Ticket)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).nvme_spec()@.len() == old(self).nvme_spec()@.len(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((_, ticket)) ==> ticket != Ticket::NONE
                && final(self).core_spec().timelines_spec().valid_ticket(ticket),
            forall|ni: int|
                0 <= ni < old(self).nvme_spec()@.len() && (#[trigger] old(
                    self,
                ).nvme_spec()@[ni]).owns(src_frame) ==> {
                    &&& core_transition(
                        &old(self).core_spec(),
                        &final(self).core_spec(),
                        CoreFootprint::preserve_all(
                            Some(old(self).nvme_spec()@[ni].timeline_spec()),
                            Some(old(self).nvme_spec()@[ni].ring_spec().source().source()),
                        ),
                    )
                    &&& final(self).nvme_spec()@[ni].timeline_spec() == old(
                        self,
                    ).nvme_spec()@[ni].timeline_spec()
                    &&& (r matches Ok((_, ticket)) ==> ticket.timeline_id() == old(
                        self,
                    ).nvme_spec()@[ni].timeline_spec())
                },
    {
        hide(CacheCore::well_formed);
        if src_frame.0 as usize >= self.core.frame_count() {
            proof {
                assert forall|ni: int|
                    0 <= ni < self.nvme@.len() && (#[trigger] self.nvme@[ni]).owns(
                        src_frame,
                    ) implies false by {
                    crate::backends::lemma_slab_frame_slot(
                        &self.core,
                        self.nvme@[ni].tier_spec(),
                        self.nvme@[ni].first_frame_spec(),
                        self.nvme@[ni].num_frames_spec(),
                        self.nvme@[ni].file_spec().space(),
                        src_frame,
                    );
                }
            }
            return Err(CoreError::InvalidArgument);
        }
        let Some(ni) = nvme_index_for_frame(&self.nvme, src_frame) else {
            return Err(CoreError::UnsupportedTier);
        };
        let arena = self.nvme[ni].arena_id();
        let Some(hi) = self.host_index_for_arena(arena) else {
            proof {
                assert forall|k: int|
                    0 <= k < self.nvme@.len() && (#[trigger] self.nvme@[k]).owns(
                        src_frame,
                    ) implies core_transition(
                    &self.core,
                    &self.core,
                    CoreFootprint::preserve_all(
                        Some(self.nvme@[k].timeline_spec()),
                        Some(self.nvme@[k].ring_spec().source().source()),
                    ),
                ) by {
                    lemma_core_transition_refl(
                        &self.core,
                        CoreFootprint::preserve_all(
                            Some(self.nvme@[k].timeline_spec()),
                            Some(self.nvme@[k].ring_spec().source().source()),
                        ),
                    );
                }
            }
            return Err(CoreError::UnsupportedTier);
        };
        let host = &self.hosts[hi];
        let ghost old_nvme = self.nvme;
        let mut nvme = self.nvme.remove(ni);
        let ghost before = self.core;
        let ghost tl = nvme.timeline;
        let ghost src_ev = nvme.ring.source().source();
        let ghost fp = CoreFootprint::preserve_all(Some(tl), Some(src_ev));
        let staged = nvme.stage_nvme_to_dram(
            host,
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            src_frame,
        );
        proof {
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                fp,
                &self.hosts,
                &self.host_ctx,
                &self.devices,
                &self.nvme,
                &self.peers,
            );
            lemma_core_wf_facts(&before);
            lemma_core_wf_facts(&self.core);
            if self.core.has_version_registry() {
                assert(self.core.all_versions_bound()) by {
                    reveal(core_transition);
                    assert forall|v: VersionId| #[trigger]
                        self.core.frames_spec().versions_spec()@.contains_key(
                            v,
                        ) implies self.core.has_version_binding(v) by {
                        assert(before.frames_spec().versions_spec()@.contains_key(v));
                    }
                }
            }
        }
        self.nvme.insert(ni, nvme);
        proof {
            assert(self.nvme@.len() == old_nvme@.len());
            assert forall|j: int| 0 <= j < self.nvme@.len() && j != ni as int implies (
            #[trigger] self.nvme@[j]) == old_nvme@[j] by {}
            assert forall|k: int|
                0 <= k < old_nvme@.len() && (#[trigger] old_nvme@[k]).owns(src_frame) implies k
                == ni as int by {
                if k != ni as int {
                    crate::backends::lemma_slab_frame_slot(
                        &before,
                        old_nvme@[k].tier_spec(),
                        old_nvme@[k].first_frame_spec(),
                        old_nvme@[k].num_frames_spec(),
                        old_nvme@[k].file_spec().space(),
                        src_frame,
                    );
                    crate::backends::lemma_slab_frame_slot(
                        &before,
                        old_nvme@[ni as int].tier_spec(),
                        old_nvme@[ni as int].first_frame_spec(),
                        old_nvme@[ni as int].num_frames_spec(),
                        old_nvme@[ni as int].file_spec().space(),
                        src_frame,
                    );
                    assert(old_nvme@[k].tier_spec() == old_nvme@[ni as int].tier_spec());
                    assert(false);
                }
            }
            Self::lemma_nvme_reinsert_stage(
                &before,
                &self.core,
                &old_nvme,
                &self.nvme,
                ni as int,
                &self.hosts,
                &self.devices,
                &self.peers,
                &self.arenas,
            );
        }
        staged
    }

    /// Non-blockingly poll up to `budget` completions across all NVMe arena backends.
    pub fn poll_nvme_completions(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        budget: usize,
    ) -> (r: Result<NvmeProgress, (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok(p) ==> p.completed + p.failed <= budget,
    {
        hide(CacheCore::well_formed);
        if self.nvme.is_empty() {
            return Err((CoreError::UnsupportedTier, NvmeProgress::empty()));
        }
        let mut total = NvmeProgress::empty();
        let mut ni: usize = 0;
        while ni < self.nvme.len()
            invariant
                ni <= self.nvme@.len(),
                total.completed + total.failed <= budget,
                self.well_formed(),
                instance.id() == self.core.instance_id(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                nvme_same_config(&old(self).nvme_spec(), &self.nvme),
                self.core.node_id_spec() == old(self).core_spec().node_id_spec(),
                self.core.instance_id() == old(self).core_spec().instance_id(),
                self.core.tiers_spec() == old(self).core_spec().tiers_spec(),
                old(self).core_spec().spec_spec()@.versions_monotonic(self.core.spec_spec()@),
            decreases self.nvme@.len() - ni,
        {
            let used = total.completed + total.failed;
            let rem = budget - used;
            if rem == 0 {
                break;
            }
            let ghost iter_spec = self.core.spec_spec()@;
            let ghost iter_nvme = self.nvme;
            let res = self.poll_one_nvme_up_to(ni, Tracked(instance), rem);
            proof {
                lemma_versions_monotonic_trans(
                    old(self).core.spec_spec()@,
                    iter_spec,
                    self.core.spec_spec()@,
                );
                lemma_nvme_same_config_trans(&old(self).nvme_spec(), &iter_nvme, &self.nvme);
            }
            match res {
                Ok(np) => {
                    total.completed = total.completed + np.completed;
                    total.failed = total.failed + np.failed;
                },
                Err((e, np)) => {
                    total.completed = total.completed.saturating_add(np.completed);
                    total.failed = total.failed.saturating_add(np.failed);
                    return Err((e, total));
                },
            }
            ni += 1;
        }
        Ok(total)
    }

    /// Wait for one completion on the first NVMe arena backend that has staged or in-flight work.
    pub fn wait_nvme_completion(&mut self, Tracked(instance): Tracked<&TransferInstance>) -> (r:
        Result<NvmeProgress, (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
    {
        hide(CacheCore::well_formed);
        if self.nvme.is_empty() {
            return Err((CoreError::UnsupportedTier, NvmeProgress::empty()));
        }
        let mut target: usize = 0;
        let mut i: usize = 0;
        while i < self.nvme.len()
            invariant
                i <= self.nvme@.len(),
                target < self.nvme@.len(),
            decreases self.nvme@.len() - i,
        {
            if self.nvme[i].staged_len() > 0 || self.nvme[i].in_flight_len() > 0 {
                target = i;
                break;
            }
            i += 1;
        }
        if self.nvme[target].staged_len() > 0 {
            if let Err(e) = self.submit_nvme_at(target) {
                return Err((e, NvmeProgress::empty()));
            }
        }
        let ghost pre_wait_nvme = self.nvme;
        let res = self.wait_one_nvme_step(target, Tracked(instance), NvmeProgress::empty());
        proof {
            lemma_nvme_same_config_trans(&old(self).nvme_spec(), &pre_wait_nvme, &self.nvme);
        }
        res
    }

    /// Synchronously wait for an NVMe `io_uring` `ticket` to retire, preserving
    /// non-dropping `NvmeProgress` on error.
    pub fn wait_nvme_ticket(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        ticket: Ticket,
    ) -> (r: Result<NvmeProgress, (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            nvme_same_config(&old(self).nvme_spec(), &final(self).nvme_spec()),
            final(self).core_spec().node_id_spec() == old(self).core_spec().node_id_spec(),
            final(self).core_spec().instance_id() == old(self).core_spec().instance_id(),
            final(self).core_spec().tiers_spec() == old(self).core_spec().tiers_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r.is_ok() ==> final(self).core_spec().timelines_spec().retired(ticket),
            forall|ni: int|
                0 <= ni < old(self).nvme_spec()@.len() && (#[trigger] old(
                    self,
                ).nvme_spec()@[ni]).timeline_spec() == ticket.timeline_id() ==> core_transition(
                    &old(self).core_spec(),
                    &final(self).core_spec(),
                    old(self).nvme_spec()@[ni].poll_footprint(),
                ),
    {
        hide(CacheCore::well_formed);
        if self.nvme.is_empty() {
            return Err((CoreError::UnsupportedTier, NvmeProgress::empty()));
        }
        proof {
            lemma_core_wf_facts(&self.core);
        }
        if ticket.is_none() || !self.core.timelines().contains_ticket(ticket) {
            proof {
                assert forall|k: int|
                    0 <= k < self.nvme@.len() && (#[trigger] self.nvme@[k]).timeline_spec()
                        == ticket.timeline_id() implies core_transition(
                    &self.core,
                    &self.core,
                    self.nvme@[k].poll_footprint(),
                ) by {
                    lemma_core_transition_refl(&self.core, self.nvme@[k].poll_footprint());
                }
            }
            return Err((CoreError::InvalidArgument, NvmeProgress::empty()));
        }
        let Some(ni) = self.nvme_index_for_timeline(ticket.timeline()) else {
            return Err((CoreError::InvalidArgument, NvmeProgress::empty()));
        };
        let ghost initial_nvme = self.nvme@[ni as int];
        let ghost poll_fp = initial_nvme.poll_footprint();
        let mut progress = NvmeProgress::empty();
        let mut steps: usize = 0;
        proof {
            lemma_core_wf_facts(&self.core);
            lemma_core_transition_refl(&self.core, poll_fp);
        }
        while steps < BITMAP_CAPACITY as usize && (self.nvme[ni].in_flight_len() > 0
            || self.nvme[ni].staged_len() > 0) && !self.core.timelines().is_retired(ticket)
            invariant
                steps <= BITMAP_CAPACITY as usize,
                progress.completed + progress.failed == steps,
                ni < self.nvme@.len(),
                self.well_formed(),
                self.hosts == old(self).hosts,
                self.devices == old(self).devices,
                self.peers == old(self).peers,
                self.arenas == old(self).arenas,
                nvme_same_config(&old(self).nvme_spec(), &self.nvme),
                initial_nvme == old(self).nvme@[ni as int],
                initial_nvme.poll_footprint() == poll_fp,
                self.nvme@[ni as int].pending_from(&initial_nvme),
                self.core.timelines_spec().bounds(),
                self.core.timelines_spec().valid_ticket(ticket),
                self.core.node_id_spec() == old(self).core.node_id_spec(),
                self.core.instance_id() == old(self).core.instance_id(),
                self.core.tiers_spec() == old(self).core.tiers_spec(),
                instance.id() == self.core.instance_id(),
                old(self).core.spec_spec()@.versions_monotonic(self.core.spec_spec()@),
                core_transition(&old(self).core, &self.core, poll_fp),
            decreases (BITMAP_CAPACITY as usize) - steps,
        {
            if self.nvme[ni].staged_len() > 0 && !self.core.timelines().is_retired(ticket) {
                let ghost pre_submit_all_nvme = self.nvme;
                let ghost pre_submit_nvme = self.nvme@[ni as int];
                let sub_res = self.submit_nvme_at(ni);
                proof {
                    lemma_nvme_same_config_trans(
                        &old(self).nvme_spec(),
                        &pre_submit_all_nvme,
                        &self.nvme,
                    );
                }
                match sub_res {
                    Ok(n) => {
                        proof {
                            lemma_nvme_pending_from_trans(
                                &initial_nvme,
                                &pre_submit_nvme,
                                &self.nvme@[ni as int],
                            );
                        }
                        if n == 0 && self.nvme[ni].in_flight_len() == 0 {
                            return Err((CoreError::WouldConflict, progress));
                        }
                    },
                    Err(e) => {
                        return Err((e, progress));
                    },
                }
            }
            if self.nvme[ni].in_flight_len() == 0 {
                return Err((CoreError::WouldConflict, progress));
            }
            let ghost before_step = self.core;
            let ghost before_all_nvme = self.nvme;
            let ghost before_nvme = self.nvme@[ni as int];
            let step_res = self.wait_one_nvme_step(ni, Tracked(instance), progress);
            proof {
                lemma_nvme_same_config_trans(&old(self).nvme_spec(), &before_all_nvme, &self.nvme);
                lemma_versions_monotonic_trans(
                    old(self).core.spec_spec()@,
                    before_step.spec_spec()@,
                    self.core.spec_spec()@,
                );
                lemma_nvme_pending_from_trans(&initial_nvme, &before_nvme, &self.nvme@[ni as int]);
                lemma_nvme_widen_poll_footprint(
                    &before_step,
                    &self.core,
                    &before_nvme,
                    &initial_nvme,
                );
                lemma_core_transition_trans_same(
                    &old(self).core,
                    &before_step,
                    &self.core,
                    poll_fp,
                );
                lemma_core_wf_facts(&self.core);
            }
            match step_res {
                Ok(p) => {
                    progress = p;
                    steps += 1;
                },
                Err((e, p)) => {
                    return Err((e, p));
                },
            }
        }
        if self.core.timelines().is_retired(ticket) {
            Ok(progress)
        } else {
            Err((CoreError::WouldConflict, progress))
        }
    }

    /// Synchronously spill `key` from Host DRAM to Local NVMe (`DEFAULT_ARENA_ID`).
    pub fn spill_host_to_nvme_sync(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, NvmeProgress), (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        let (frame, ticket) = match self.spill_host_to_nvme(
            Tracked(instance),
            Tracked(shares),
            key,
        ) {
            Ok(pair) => pair,
            Err((e, _)) => return Err((e, NvmeProgress::empty())),
        };
        let progress = self.wait_nvme_ticket(Tracked(instance), ticket)?;
        Ok((frame, progress))
    }

    /// Synchronously warm `key` from Local NVMe to Host DRAM (`DEFAULT_ARENA_ID`).
    pub fn warm_host_from_nvme_sync(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
    ) -> (r: Result<(FrameId, NvmeProgress), (CoreError, NvmeProgress)>)
        requires
            old(self).well_formed(),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
    {
        let (frame, ticket) = match self.warm_host_from_nvme(
            Tracked(instance),
            Tracked(shares),
            key,
        ) {
            Ok(pair) => pair,
            Err((e, _)) => return Err((e, NvmeProgress::empty())),
        };
        let progress = self.wait_nvme_ticket(Tracked(instance), ticket)?;
        Ok((frame, progress))
    }
}

} // verus!
