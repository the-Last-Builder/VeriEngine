use super::boundary::{bind_caller_device_stream, is_caller_device_timeline};
#[cfg(feature = "nvme")]
use super::nvme_storage::nvme_index_for_arena;
#[cfg(verus_only)]
use super::nvme_storage::{
    lemma_nvme_same_config_timeline_distinct, lemma_nvme_same_config_trans, nvme_timeline_distinct,
};
#[cfg(verus_only)]
use super::peer_storage::peer_storage_timeline_distinct;
use super::CacheEngine;
#[cfg(verus_only)]
use crate::backends::device::device_scatter_offsets_valid;
#[cfg(verus_only)]
use crate::backends::{lemma_core_transition_preserves_slot_disjoint_and_admitted, CoreFootprint};
use crate::backends::{BackendResult, DeviceBackend, DeviceSlice, DeviceStream};
use crate::frame::*;
#[cfg(verus_only)]
use crate::kernel::CacheCore;
use crate::spec::*;
#[cfg(verus_only)]
use foundation::tracked::Frontier;
use transfer_core::context::*;
use transfer_core::domain::TransferEvent;
#[cfg(verus_only)]
use transfer_core::memory::RdmaRegisterableSlab;
use transfer_core::transport::ByteTransport;
#[cfg(verus_only)]
use vericache_kernel::compose::*;
use vericache_kernel::spi::*;
use vstd::prelude::*;

verus! {

impl<T: ByteTransport, D: DeviceBackend> CacheEngine<T, D> {
    /// Read `key` in `ArenaId::DEFAULT` into caller GPU destination device slice
    /// `dst` on `dst_stream`.
    pub fn get_into_gpu(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dst: &D::Slice<'_>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> (r: BackendResult<Option<(VersionId, Ticket, Ghost<TransferEvent>)>>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == ArenaId::DEFAULT && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(dst_stream),
                        &old(self).core_spec(),
                        dst_timeline,
                    )
                    &&& dst_timeline != c.timeline_id_spec()
                    &&& dst.slot_ref().sub_len == old(
                        self,
                    ).core_spec().frames_spec().tier_frame_size(c.device_tier_spec())
                    &&& (dst.slot_ref().loc.space.is_gpu() ==> dst.slot_ref().loc.space.gpu_device()
                        == c.device_spec())
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            dst.well_formed(),
            dst.instance_id() == old(self).core_spec().instance_id(),
            dst.slot_ref().loc.node == old(self).core_spec().node(),
            slot_is_owned(*old(dst_tok), old(self).core_spec().instance_id(), dst.slot_ref().loc),
            write_admitted(slot_frontier(*old(dst_tok)), old(self).core_spec().citations()),
            old(self).core_spec().disjoint_from_published(ISet::empty().insert(dst.slot_ref().loc)),
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() ==> dst.slot_ref().loc
                    != (#[trigger] old(self).core_spec().frames_spec().frame(f)).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok(Some((version, ticket, ev))) ==> {
                &&& ticket != Ticket::NONE
                &&& ticket.timeline_id() == dst_timeline
                &&& final(self).core_spec().spec_spec()@.versions.contains_key(version)
                &&& slot_owned(
                    *final(dst_tok),
                    old(self).core_spec().instance_id(),
                    dst.slot_ref().loc,
                    Frontier { last_writer: Some(ev@), readers: ISet::empty() },
                )
            },
    {
        self.get_into_gpu_in_arena(
            ArenaId::DEFAULT,
            Tracked(instance),
            Tracked(shares),
            key,
            dst_stream,
            dst_timeline,
            dst,
            Tracked(dst_tok),
        )
    }

    /// Read `key` in `arena` into caller GPU destination device slice `dst` on
    /// `dst_stream` (1-hop GPU / pinned DRAM Ordered Handoff, or 2-hop NVMe ->
    /// pinned DRAM -> GPU).
    pub fn get_into_gpu_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dst: &D::Slice<'_>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> (r: BackendResult<Option<(VersionId, Ticket, Ghost<TransferEvent>)>>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == arena && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(dst_stream),
                        &old(self).core_spec(),
                        dst_timeline,
                    )
                    &&& dst_timeline != c.timeline_id_spec()
                    &&& dst.slot_ref().sub_len == old(
                        self,
                    ).core_spec().frames_spec().tier_frame_size(c.device_tier_spec())
                    &&& (dst.slot_ref().loc.space.is_gpu() ==> dst.slot_ref().loc.space.gpu_device()
                        == c.device_spec())
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            dst.well_formed(),
            dst.instance_id() == old(self).core_spec().instance_id(),
            dst.slot_ref().loc.node == old(self).core_spec().node(),
            slot_is_owned(*old(dst_tok), old(self).core_spec().instance_id(), dst.slot_ref().loc),
            write_admitted(slot_frontier(*old(dst_tok)), old(self).core_spec().citations()),
            old(self).core_spec().disjoint_from_published(ISet::empty().insert(dst.slot_ref().loc)),
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() ==> dst.slot_ref().loc
                    != (#[trigger] old(self).core_spec().frames_spec().frame(f)).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok(Some((version, ticket, ev))) ==> {
                &&& ticket != Ticket::NONE
                &&& ticket.timeline_id() == dst_timeline
                &&& final(self).core_spec().spec_spec()@.versions.contains_key(version)
                &&& slot_owned(
                    *final(dst_tok),
                    old(self).core_spec().instance_id(),
                    dst.slot_ref().loc,
                    Frontier { last_writer: Some(ev@), readers: ISet::empty() },
                )
            },
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err(CoreError::UnsupportedTier);
        };
        let gpu_tier = self.devices[di].device_tier_id();
        if dst_timeline == self.devices[di].timeline_id() || !is_caller_device_timeline::<D>(
            &self.core,
            dst_timeline,
            dst_stream,
        ) || self.core.tier_frame_size(gpu_tier) != Some(dst.len()) {
            return Err(CoreError::InvalidArgument);
        }
        if !bind_caller_device_stream(&mut self.caller_device_streams, dst_timeline, dst_stream) {
            return Err(CoreError::InvalidArgument);
        }
        let has_pinned = self.devices[di].has_pinned_host();
        // 1-hop: GPU VRAM -> Caller GPU stream.
        if let Some((gpu_frame, _ver)) = self.core.lookup_tier(key, gpu_tier) {
            let v = self.gpu_read_frame(
                di,
                Tracked(instance),
                Tracked(shares),
                gpu_frame,
                dst_stream,
                dst_timeline,
                dst,
                Tracked(dst_tok),
            )?;
            return Ok(Some(v));
        }
        // 1-hop: Pinned Host DRAM -> Caller GPU stream.

        if has_pinned {
            if let Some(hi) = self.host_index_for_arena(arena) {
                if let Some((dram_frame, _ver)) = self.core.lookup_tier(key, self.hosts[hi].tier) {
                    let v = self.gpu_read_frame(
                        di,
                        Tracked(instance),
                        Tracked(shares),
                        dram_frame,
                        dst_stream,
                        dst_timeline,
                        dst,
                        Tracked(dst_tok),
                    )?;
                    return Ok(Some(v));
                }
            }
        }
        // 2-hop: Local NVMe -> Pinned Host DRAM -> Caller GPU stream.

        #[cfg(feature = "nvme")]
        if has_pinned {
            if let Some(hi) = self.host_index_for_arena(arena) {
                if let Some(ni) = nvme_index_for_arena(&self.nvme, arena) {
                    let nvme_tier = self.nvme[ni].tier;
                    let host_tier = self.hosts[hi].tier;
                    if self.core.lookup_tier(key, nvme_tier).is_some() {
                        let ghost before_warm = self.core;
                        let ghost before_nvme = self.nvme;
                        let ghost nvme_tl = self.nvme@[ni as int].timeline;
                        let ghost nvme_src = self.nvme@[ni as int].ring.source().source();
                        let ghost backend = self.devices@[di as int];
                        proof {
                            backend.lemma_device_layout(&before_warm);
                            backend.lemma_caller_stream_valid(
                                *dst_stream,
                                &before_warm,
                                dst_timeline,
                            );
                            dst_stream.lemma_source_kind();
                        }
                        let warm_res = self.warm_host_from_nvme_in_arena(
                            arena,
                            Tracked(instance),
                            Tracked(shares),
                            key,
                        );
                        let (_dram_frame, ticket) = match warm_res {
                            Ok(pair) => pair,
                            Err((e, _)) => return Err(e),
                        };
                        let ghost after_warm_nvme = self.nvme;
                        proof {
                            backend.preserve_caller_stream(
                                &before_warm,
                                &self.core,
                                CoreFootprint::preserve_all(Some(nvme_tl), Some(nvme_src)),
                                *dst_stream,
                                dst_timeline,
                            );
                            lemma_core_transition_preserves_slot_disjoint_and_admitted(
                                &before_warm,
                                &self.core,
                                CoreFootprint::preserve_all(Some(nvme_tl), Some(nvme_src)),
                                *dst_tok,
                                dst.slot_ref().loc,
                            );
                        }
                        let ghost before_wait = self.core;
                        let ghost poll_fp = self.nvme@[ni as int].poll_footprint();
                        let wait_res = self.wait_nvme_ticket(Tracked(instance), ticket);
                        proof {
                            lemma_nvme_same_config_trans(
                                &before_nvme,
                                &after_warm_nvme,
                                &self.nvme,
                            );
                            lemma_nvme_same_config_timeline_distinct(
                                &before_nvme,
                                &self.nvme,
                                dst_timeline,
                            );
                            backend.lemma_device_layout(&self.core);
                            backend.preserve_caller_stream(
                                &before_wait,
                                &self.core,
                                poll_fp,
                                *dst_stream,
                                dst_timeline,
                            );
                            lemma_core_transition_preserves_slot_disjoint_and_admitted(
                                &before_wait,
                                &self.core,
                                poll_fp,
                                *dst_tok,
                                dst.slot_ref().loc,
                            );
                        }
                        if let Err((e, _)) = wait_res {
                            return Err(e);
                        }
                        if let Some((dram_frame, _v)) = self.core.lookup_tier(key, host_tier) {
                            let v = self.gpu_read_frame(
                                di,
                                Tracked(instance),
                                Tracked(shares),
                                dram_frame,
                                dst_stream,
                                dst_timeline,
                                dst,
                                Tracked(dst_tok),
                            )?;
                            return Ok(Some(v));
                        }
                        return Err(CoreError::StaleReplica);
                    }
                }
            }
        }
        Ok(None)
    }

    /// Read a specific published GPU/pinned-Host `frame` directly into `dst` on `dst_stream`.
    pub fn get_into_gpu_frame(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dst: &D::Slice<'_>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> (r: BackendResult<(VersionId, Ticket, Ghost<TransferEvent>)>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && ((#[trigger] old(
                    self,
                ).devices_spec()[di]).owns_device(frame) || old(
                    self,
                ).devices_spec()[di].owns_pinned_host(frame)) && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(dst_stream),
                        &old(self).core_spec(),
                        dst_timeline,
                    )
                    &&& dst_timeline != c.timeline_id_spec()
                    &&& dst.slot_ref().sub_len == old(
                        self,
                    ).core_spec().frames_spec().tier_frame_size(c.device_tier_spec())
                    &&& (dst.slot_ref().loc.space.is_gpu() ==> dst.slot_ref().loc.space.gpu_device()
                        == c.device_spec())
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            dst.well_formed(),
            dst.instance_id() == old(self).core_spec().instance_id(),
            dst.slot_ref().loc.node == old(self).core_spec().node(),
            slot_is_owned(*old(dst_tok), old(self).core_spec().instance_id(), dst.slot_ref().loc),
            write_admitted(slot_frontier(*old(dst_tok)), old(self).core_spec().citations()),
            old(self).core_spec().disjoint_from_published(ISet::empty().insert(dst.slot_ref().loc)),
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() ==> dst.slot_ref().loc
                    != (#[trigger] old(self).core_spec().frames_spec().frame(f)).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Ok((version, ticket, ev)) ==> {
                &&& ticket != Ticket::NONE
                &&& ticket.timeline_id() == dst_timeline
                &&& final(self).core_spec().spec_spec()@.versions.contains_key(version)
                &&& slot_owned(
                    *final(dst_tok),
                    old(self).core_spec().instance_id(),
                    dst.slot_ref().loc,
                    Frontier { last_writer: Some(ev@), readers: ISet::empty() },
                )
            },
    {
        hide(CacheCore::well_formed);
        if frame.0 as usize >= self.core.frame_count() {
            return Err(CoreError::InvalidArgument);
        }
        let (di_opt, hi_opt) = if let Some(d) = self.device_index_for_frame(frame) {
            (Some(d), None)
        } else if let Some(hi) = self.host_index_for_frame(frame) {
            let htier = self.hosts[hi].tier_id();
            let mut d: usize = 0;
            let mut found: Option<usize> = None;
            while d < self.devices.len()
                invariant
                    d <= self.devices@.len(),
                    found matches Some(idx) ==> (idx < self.devices@.len() && (
                    self.devices@[idx as int].pinned_host_layout_spec() matches Some((ht, _, _))
                        && ht == htier)),
                    found is None ==> forall|k: int|
                        0 <= k < d ==> !((#[trigger] self.devices@[k]).owns_pinned_host(frame)),
                decreases self.devices@.len() - d,
            {
                if let Some(pt) = self.devices[d].pinned_host_tier() {
                    if pt.0 == htier.0 {
                        found = Some(d);
                        break;
                    }
                }
                proof {
                    if self.devices@[d as int].owns_pinned_host(frame) {
                        self.devices@[d as int].lemma_device_layout(&self.core);
                        self.devices@[d as int].lemma_frame_ownership(frame);
                        let (ht, hf, hn) =
                            self.devices@[d as int].pinned_host_layout_spec().unwrap();
                        let h = choose|h: int|
                            0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec()
                                == ht && self.hosts@[h].first_frame_spec() == hf
                                && self.hosts@[h].num_frames_spec() == hn;
                        crate::backends::lemma_slab_frame_slot(
                            &self.core,
                            self.hosts@[h].tier_spec(),
                            self.hosts@[h].first_frame_spec(),
                            self.hosts@[h].num_frames_spec(),
                            self.hosts@[h].buffer_spec().space(),
                            frame,
                        );
                        crate::backends::lemma_slab_frame_slot(
                            &self.core,
                            self.hosts@[hi as int].tier_spec(),
                            self.hosts@[hi as int].first_frame_spec(),
                            self.hosts@[hi as int].num_frames_spec(),
                            self.hosts@[hi as int].buffer_spec().space(),
                            frame,
                        );
                        assert(ht == htier);
                        assert(false);
                    }
                }
                d += 1;
            }
            (found, Some(hi))
        } else {
            (None, None)
        };
        let Some(di) = di_opt else {
            return Err(CoreError::UnsupportedTier);
        };
        proof {
            let dw = choose|dw: int|
                0 <= dw < self.devices@.len() && ((#[trigger] self.devices@[dw]).owns_device(frame)
                    || self.devices@[dw].owns_pinned_host(frame)) && {
                    let c = self.devices@[dw];
                    &&& c.caller_stream_valid(*dst_stream, &self.core, dst_timeline)
                    &&& dst_timeline != c.timeline_id_spec()
                    &&& dst.slot_ref().sub_len == self.core.frames_spec().tier_frame_size(
                        c.device_tier_spec(),
                    )
                    &&& (dst.slot_ref().loc.space.is_gpu() ==> dst.slot_ref().loc.space.gpu_device()
                        == c.device_spec())
                };
            if dw != di as int {
                self.devices@[dw].lemma_device_layout(&self.core);
                self.devices@[dw].lemma_frame_ownership(frame);
                self.devices@[di as int].lemma_device_layout(&self.core);
                self.devices@[di as int].lemma_frame_ownership(frame);
                if self.devices@[di as int].owns_device(frame) {
                    crate::backends::lemma_slab_frame_slot(
                        &self.core,
                        self.devices@[di as int].device_tier_spec(),
                        self.devices@[di as int].device_first_frame_spec(),
                        self.devices@[di as int].device_num_frames_spec(),
                        self.devices@[di as int].buffer_spec().reg_space(),
                        frame,
                    );
                    if self.devices@[dw].owns_device(frame) {
                        crate::backends::lemma_slab_frame_slot(
                            &self.core,
                            self.devices@[dw].device_tier_spec(),
                            self.devices@[dw].device_first_frame_spec(),
                            self.devices@[dw].device_num_frames_spec(),
                            self.devices@[dw].buffer_spec().reg_space(),
                            frame,
                        );
                    } else {
                        let (ht, hf, hn) = self.devices@[dw].pinned_host_layout_spec().unwrap();
                        let h = choose|h: int|
                            0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec()
                                == ht && self.hosts@[h].first_frame_spec() == hf
                                && self.hosts@[h].num_frames_spec() == hn;
                        crate::backends::lemma_slab_frame_slot(
                            &self.core,
                            self.hosts@[h].tier_spec(),
                            self.hosts@[h].first_frame_spec(),
                            self.hosts@[h].num_frames_spec(),
                            self.hosts@[h].buffer_spec().space(),
                            frame,
                        );
                    }
                    assert(false);
                } else {
                    let hi = hi_opt.unwrap();
                    crate::backends::lemma_slab_frame_slot(
                        &self.core,
                        self.hosts@[hi as int].tier_spec(),
                        self.hosts@[hi as int].first_frame_spec(),
                        self.hosts@[hi as int].num_frames_spec(),
                        self.hosts@[hi as int].buffer_spec().space(),
                        frame,
                    );
                    if self.devices@[dw].owns_device(frame) {
                        crate::backends::lemma_slab_frame_slot(
                            &self.core,
                            self.devices@[dw].device_tier_spec(),
                            self.devices@[dw].device_first_frame_spec(),
                            self.devices@[dw].device_num_frames_spec(),
                            self.devices@[dw].buffer_spec().reg_space(),
                            frame,
                        );
                        assert(false);
                    }
                    assert(self.devices@[dw].owns_pinned_host(frame));
                    let (ht1, hf1, hn1) =
                        self.devices@[di as int].pinned_host_layout_spec().unwrap();
                    let (ht2, hf2, hn2) = self.devices@[dw].pinned_host_layout_spec().unwrap();
                    let h1 = choose|h: int|
                        0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == ht1
                            && self.hosts@[h].first_frame_spec() == hf1
                            && self.hosts@[h].num_frames_spec() == hn1
                            && self.hosts@[h].arena_spec()
                            == self.devices@[di as int].device_arena_spec();
                    let h2 = choose|h: int|
                        0 <= h < self.hosts@.len() && (#[trigger] self.hosts@[h]).tier_spec() == ht2
                            && self.hosts@[h].first_frame_spec() == hf2
                            && self.hosts@[h].num_frames_spec() == hn2
                            && self.hosts@[h].arena_spec() == self.devices@[dw].device_arena_spec();
                    crate::backends::lemma_slab_frame_slot(
                        &self.core,
                        self.hosts@[h2].tier_spec(),
                        self.hosts@[h2].first_frame_spec(),
                        self.hosts@[h2].num_frames_spec(),
                        self.hosts@[h2].buffer_spec().space(),
                        frame,
                    );
                    assert(ht1 == self.hosts@[hi as int].tier_spec());
                    assert(ht2 == self.hosts@[hi as int].tier_spec());
                    assert(ht1 == ht2);
                    assert(h1 == h2);
                    assert(self.devices@[di as int].device_arena_spec()
                        == self.devices@[dw].device_arena_spec());
                    assert(false);
                }
            }
        }
        if dst_timeline == self.devices[di].timeline_id() || !is_caller_device_timeline::<D>(
            &self.core,
            dst_timeline,
            dst_stream,
        ) || self.core.tier_frame_size(self.devices[di].device_tier_id()) != Some(dst.len()) {
            return Err(CoreError::InvalidArgument);
        }
        if !bind_caller_device_stream(&mut self.caller_device_streams, dst_timeline, dst_stream) {
            return Err(CoreError::InvalidArgument);
        }
        self.gpu_read_frame(
            di,
            Tracked(instance),
            Tracked(shares),
            frame,
            dst_stream,
            dst_timeline,
            dst,
            Tracked(dst_tok),
        )
    }

    fn gpu_read_frame(
        &mut self,
        di: usize,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dst: &D::Slice<'_>,
        Tracked(dst_tok): Tracked<&mut SlotToken>,
    ) -> (r: BackendResult<(VersionId, Ticket, Ghost<TransferEvent>)>)
        requires
            old(self).well_formed(),
            di < old(self).devices_spec().len(),
            old(self).devices_spec()[di as int].caller_stream_valid(
                *old(dst_stream),
                &old(self).core_spec(),
                dst_timeline,
            ),
            dst_timeline != old(self).devices_spec()[di as int].timeline_id_spec(),
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            dst.well_formed(),
            dst.instance_id() == old(self).core_spec().instance_id(),
            dst.slot_ref().loc.node == old(self).core_spec().node(),
            dst.slot_ref().sub_len == old(self).core_spec().frames_spec().tier_frame_size(
                old(self).devices_spec()[di as int].device_tier_spec(),
            ),
            dst.slot_ref().loc.space.is_gpu() ==> dst.slot_ref().loc.space.gpu_device() == old(
                self,
            ).devices_spec()[di as int].device_spec(),
            slot_is_owned(*old(dst_tok), old(self).core_spec().instance_id(), dst.slot_ref().loc),
            write_admitted(slot_frontier(*old(dst_tok)), old(self).core_spec().citations()),
            old(self).core_spec().disjoint_from_published(ISet::empty().insert(dst.slot_ref().loc)),
            forall|f: FrameId|
                f.0 < old(self).core_spec().frames_spec().metas_spec().len() ==> dst.slot_ref().loc
                    != (#[trigger] old(self).core_spec().frames_spec().frame(f)).slot.loc,
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Ok((version, ticket, ev)) ==> {
                &&& ticket != Ticket::NONE
                &&& ticket.timeline_id() == dst_timeline
                &&& final(self).core_spec().spec_spec()@.versions.contains_key(version)
                &&& slot_owned(
                    *final(dst_tok),
                    old(self).core_spec().instance_id(),
                    dst.slot_ref().loc,
                    Frontier { last_writer: Some(ev@), readers: ISet::empty() },
                )
            },
    {
        hide(CacheCore::well_formed);
        let ghost before = self.core;
        let ghost src_ev = dst_stream.source().source();
        proof {
            self.devices@[di as int].lemma_caller_stream_valid(*dst_stream, &before, dst_timeline);
            dst_stream.lemma_source_kind();
        }
        let res = self.devices[di].get_into_device(
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            frame,
            dst_stream,
            dst_timeline,
            dst,
            Tracked(dst_tok),
        );
        proof {
            assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                &&& (#[trigger] self.hosts@[h]).timeline_spec() != dst_timeline
                &&& self.hosts@[h].ctx.source@.source() != src_ev
            } by {
                assert(self.hosts@[h] == old(self).hosts_spec()[h]);
                assert(self.hosts@[h].well_formed(&before));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies {
                &&& (#[trigger] self.devices@[d]).timeline_id_spec() != dst_timeline
                &&& self.devices@[d].event_source_spec() != src_ev
            } by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(dst_timeline), Some(src_ev)),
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

    /// Scatter-read `key` in `ArenaId::DEFAULT` into multiple caller GPU destination
    /// device slices on `dst_stream`.
    pub fn get_into_gpu_scatter(
        &mut self,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dsts: &[D::Slice<'_>],
        Tracked(dst_toks): Tracked<&mut Map<int, SlotToken>>,
        Ghost(offsets): Ghost<Seq<usize>>,
    ) -> (r: Result<Option<(VersionId, Ticket)>, (CoreError, Option<Ticket>, usize)>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == ArenaId::DEFAULT && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(dst_stream),
                        &old(self).core_spec(),
                        dst_timeline,
                    )
                    &&& dst_timeline != c.timeline_id_spec()
                    &&& device_scatter_offsets_valid(
                        dsts@,
                        offsets,
                        old(self).core_spec().frames_spec().tier_frame_size(c.device_tier_spec()),
                    )
                    &&& (forall|i: int|
                        0 <= i < dsts@.len() && (#[trigger] dsts@[i]).slot_ref().loc.space.is_gpu()
                            ==> dsts@[i].slot_ref().loc.space.gpu_device() == c.device_spec())
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|i: int|
                0 <= i < dsts@.len() ==> {
                    &&& (#[trigger] dsts@[i]).instance_id() == old(self).core_spec().instance_id()
                    &&& dsts@[i].slot_ref().loc.node == old(self).core_spec().node()
                    &&& old(dst_toks).dom().contains(i)
                    &&& slot_is_owned(
                        old(dst_toks)[i],
                        old(self).core_spec().instance_id(),
                        dsts@[i].slot_ref().loc,
                    )
                    &&& write_admitted(
                        slot_frontier(old(dst_toks)[i]),
                        old(self).core_spec().citations(),
                    )
                    &&& old(self).core_spec().disjoint_from_published(
                        ISet::empty().insert(dsts@[i].slot_ref().loc),
                    )
                    &&& forall|f: FrameId|
                        f.0 < old(self).core_spec().frames_spec().metas_spec().len()
                            ==> dsts@[i].slot_ref().loc != (#[trigger] old(
                            self,
                        ).core_spec().frames_spec().frame(f)).slot.loc
                },
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Err((_, Some(ticket), completed_slices)) ==> completed_slices > 0
                && completed_slices <= dsts.len() && ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline,
            r matches Err((_, None, completed_slices)) ==> completed_slices == 0,
    {
        self.get_into_gpu_scatter_in_arena(
            ArenaId::DEFAULT,
            Tracked(instance),
            Tracked(shares),
            key,
            dst_stream,
            dst_timeline,
            dsts,
            Tracked(dst_toks),
            Ghost(offsets),
        )
    }

    /// Scatter-read `key` in `arena` into multiple caller GPU destination device
    /// slices on `dst_stream` (1-hop GPU / pinned DRAM, or 2-hop NVMe -> pinned DRAM -> GPU).
    pub fn get_into_gpu_scatter_in_arena(
        &mut self,
        arena: ArenaId,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        key: ObjectKey,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dsts: &[D::Slice<'_>],
        Tracked(dst_toks): Tracked<&mut Map<int, SlotToken>>,
        Ghost(offsets): Ghost<Seq<usize>>,
    ) -> (r: Result<Option<(VersionId, Ticket)>, (CoreError, Option<Ticket>, usize)>)
        requires
            old(self).well_formed(),
            exists|di: int|
                0 <= di < old(self).devices_spec().len() && (#[trigger] old(
                    self,
                ).devices_spec()[di]).device_arena_spec() == arena && {
                    let c = old(self).devices_spec()[di];
                    &&& c.caller_stream_valid(
                        *old(dst_stream),
                        &old(self).core_spec(),
                        dst_timeline,
                    )
                    &&& dst_timeline != c.timeline_id_spec()
                    &&& device_scatter_offsets_valid(
                        dsts@,
                        offsets,
                        old(self).core_spec().frames_spec().tier_frame_size(c.device_tier_spec()),
                    )
                    &&& (forall|i: int|
                        0 <= i < dsts@.len() && (#[trigger] dsts@[i]).slot_ref().loc.space.is_gpu()
                            ==> dsts@[i].slot_ref().loc.space.gpu_device() == c.device_spec())
                },
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            forall|i: int|
                0 <= i < dsts@.len() ==> {
                    &&& (#[trigger] dsts@[i]).instance_id() == old(self).core_spec().instance_id()
                    &&& dsts@[i].slot_ref().loc.node == old(self).core_spec().node()
                    &&& old(dst_toks).dom().contains(i)
                    &&& slot_is_owned(
                        old(dst_toks)[i],
                        old(self).core_spec().instance_id(),
                        dsts@[i].slot_ref().loc,
                    )
                    &&& write_admitted(
                        slot_frontier(old(dst_toks)[i]),
                        old(self).core_spec().citations(),
                    )
                    &&& old(self).core_spec().disjoint_from_published(
                        ISet::empty().insert(dsts@[i].slot_ref().loc),
                    )
                    &&& forall|f: FrameId|
                        f.0 < old(self).core_spec().frames_spec().metas_spec().len()
                            ==> dsts@[i].slot_ref().loc != (#[trigger] old(
                            self,
                        ).core_spec().frames_spec().frame(f)).slot.loc
                },
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            old(self).core_spec().spec_spec()@.versions_monotonic(
                final(self).core_spec().spec_spec()@,
            ),
            r matches Err((_, Some(ticket), completed_slices)) ==> completed_slices > 0
                && completed_slices <= dsts.len() && ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline,
            r matches Err((_, None, completed_slices)) ==> completed_slices == 0,
    {
        hide(CacheCore::well_formed);
        let Some(di) = self.device_index_for_arena(arena) else {
            return Err((CoreError::UnsupportedTier, None, 0));
        };
        let gpu_tier = self.devices[di].device_tier_id();
        if dst_timeline == self.devices[di].timeline_id() || !is_caller_device_timeline::<D>(
            &self.core,
            dst_timeline,
            dst_stream,
        ) || !super::boundary::device_slices_cover_frame(
            dsts,
            self.core.tier_frame_size(gpu_tier),
        ) {
            return Err((CoreError::InvalidArgument, None, 0));
        }
        if !bind_caller_device_stream(&mut self.caller_device_streams, dst_timeline, dst_stream) {
            return Err((CoreError::InvalidArgument, None, 0));
        }
        let has_pinned = self.devices[di].has_pinned_host();
        if let Some((gpu_frame, _ver)) = self.core.lookup_tier(key, gpu_tier) {
            let v = self.gpu_scatter_frame(
                di,
                Tracked(instance),
                Tracked(shares),
                gpu_frame,
                dst_stream,
                dst_timeline,
                dsts,
                Tracked(dst_toks),
                Ghost(offsets),
            )?;
            return Ok(Some(v));
        }
        if has_pinned {
            if let Some(hi) = self.host_index_for_arena(arena) {
                if let Some((dram_frame, _ver)) = self.core.lookup_tier(key, self.hosts[hi].tier) {
                    let v = self.gpu_scatter_frame(
                        di,
                        Tracked(instance),
                        Tracked(shares),
                        dram_frame,
                        dst_stream,
                        dst_timeline,
                        dsts,
                        Tracked(dst_toks),
                        Ghost(offsets),
                    )?;
                    return Ok(Some(v));
                }
            }
        }
        #[cfg(feature = "nvme")]
        if has_pinned {
            if let Some(hi) = self.host_index_for_arena(arena) {
                if let Some(ni) = nvme_index_for_arena(&self.nvme, arena) {
                    let nvme_tier = self.nvme[ni].tier;
                    let host_tier = self.hosts[hi].tier;
                    if self.core.lookup_tier(key, nvme_tier).is_some() {
                        let ghost before_warm = self.core;
                        let ghost before_nvme = self.nvme;
                        let ghost nvme_tl = self.nvme@[ni as int].timeline;
                        let ghost nvme_src = self.nvme@[ni as int].ring.source().source();
                        let ghost backend = self.devices@[di as int];
                        proof {
                            backend.lemma_device_layout(&before_warm);
                            backend.lemma_caller_stream_valid(
                                *dst_stream,
                                &before_warm,
                                dst_timeline,
                            );
                            dst_stream.lemma_source_kind();
                        }
                        let warm_res = self.warm_host_from_nvme_in_arena(
                            arena,
                            Tracked(instance),
                            Tracked(shares),
                            key,
                        );
                        let (_dram_frame, ticket) = match warm_res {
                            Ok(pair) => pair,
                            Err((e, _)) => return Err((e, None, 0)),
                        };
                        let ghost after_warm_nvme = self.nvme;
                        proof {
                            backend.preserve_caller_stream(
                                &before_warm,
                                &self.core,
                                CoreFootprint::preserve_all(Some(nvme_tl), Some(nvme_src)),
                                *dst_stream,
                                dst_timeline,
                            );
                            assert forall|k: int| 0 <= k < dsts@.len() implies {
                                &&& write_admitted(
                                    slot_frontier(dst_toks[k]),
                                    self.core.citations(),
                                )
                                &&& self.core.disjoint_from_published(
                                    ISet::empty().insert((#[trigger] dsts@[k]).slot_ref().loc),
                                )
                                &&& forall|f: FrameId|
                                    f.0 < self.core.frames_spec().metas_spec().len()
                                        ==> dsts@[k].slot_ref().loc != (
                                    #[trigger] self.core.frames_spec().frame(f)).slot.loc
                            } by {
                                assert(dsts@[k].instance_id() == self.core.instance_id());
                                assert(dst_toks.dom().contains(k));
                                lemma_core_transition_preserves_slot_disjoint_and_admitted(
                                    &before_warm,
                                    &self.core,
                                    CoreFootprint::preserve_all(Some(nvme_tl), Some(nvme_src)),
                                    dst_toks[k],
                                    dsts@[k].slot_ref().loc,
                                );
                            }
                        }
                        let ghost before_wait = self.core;
                        let ghost poll_fp = self.nvme@[ni as int].poll_footprint();
                        let wait_res = self.wait_nvme_ticket(Tracked(instance), ticket);
                        proof {
                            lemma_nvme_same_config_trans(
                                &before_nvme,
                                &after_warm_nvme,
                                &self.nvme,
                            );
                            lemma_nvme_same_config_timeline_distinct(
                                &before_nvme,
                                &self.nvme,
                                dst_timeline,
                            );
                            backend.lemma_device_layout(&self.core);
                            backend.preserve_caller_stream(
                                &before_wait,
                                &self.core,
                                poll_fp,
                                *dst_stream,
                                dst_timeline,
                            );
                            assert forall|k: int| 0 <= k < dsts@.len() implies {
                                &&& write_admitted(
                                    slot_frontier(dst_toks[k]),
                                    self.core.citations(),
                                )
                                &&& self.core.disjoint_from_published(
                                    ISet::empty().insert((#[trigger] dsts@[k]).slot_ref().loc),
                                )
                                &&& forall|f: FrameId|
                                    f.0 < self.core.frames_spec().metas_spec().len()
                                        ==> dsts@[k].slot_ref().loc != (
                                    #[trigger] self.core.frames_spec().frame(f)).slot.loc
                            } by {
                                assert(dsts@[k].instance_id() == self.core.instance_id());
                                assert(dst_toks.dom().contains(k));
                                lemma_core_transition_preserves_slot_disjoint_and_admitted(
                                    &before_wait,
                                    &self.core,
                                    poll_fp,
                                    dst_toks[k],
                                    dsts@[k].slot_ref().loc,
                                );
                            }
                        }
                        if let Err((e, _)) = wait_res {
                            return Err((e, None, 0));
                        }
                        if let Some((dram_frame, _v)) = self.core.lookup_tier(key, host_tier) {
                            let v = self.gpu_scatter_frame(
                                di,
                                Tracked(instance),
                                Tracked(shares),
                                dram_frame,
                                dst_stream,
                                dst_timeline,
                                dsts,
                                Tracked(dst_toks),
                                Ghost(offsets),
                            )?;
                            return Ok(Some(v));
                        }
                        return Err((CoreError::StaleReplica, None, 0));
                    }
                }
            }
        }
        Ok(None)
    }

    fn gpu_scatter_frame(
        &mut self,
        di: usize,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(shares): Tracked<&mut ShareSource>,
        frame: FrameId,
        dst_stream: &mut D::Stream,
        dst_timeline: TimelineId,
        dsts: &[D::Slice<'_>],
        Tracked(dst_toks): Tracked<&mut Map<int, SlotToken>>,
        Ghost(offsets): Ghost<Seq<usize>>,
    ) -> (r: Result<(VersionId, Ticket), (CoreError, Option<Ticket>, usize)>)
        requires
            old(self).well_formed(),
            di < old(self).devices_spec().len(),
            old(self).devices_spec()[di as int].caller_stream_valid(
                *old(dst_stream),
                &old(self).core_spec(),
                dst_timeline,
            ),
            dst_timeline != old(self).devices_spec()[di as int].timeline_id_spec(),
            forall|h: int|
                0 <= h < old(self).hosts_spec().len() ==> dst_timeline != (#[trigger] old(
                    self,
                ).hosts_spec()[h]).timeline_spec(),
            forall|d: int|
                0 <= d < old(self).devices_spec().len() ==> {
                    &&& dst_timeline != (#[trigger] old(self).devices_spec()[d]).timeline_id_spec()
                    &&& old(dst_stream).source().source() != old(
                        self,
                    ).devices_spec()[d].event_source_spec()
                },
            nvme_timeline_distinct(&old(self).nvme_spec(), dst_timeline),
            peer_storage_timeline_distinct(&old(self).peers_spec(), dst_timeline),
            instance.id() == old(self).core_spec().instance_id(),
            old(shares).well_formed(),
            old(shares).id() == old(self).core_spec().instance_id(),
            old(shares).node() == old(self).core_spec().node(),
            device_scatter_offsets_valid(
                dsts@,
                offsets,
                old(self).core_spec().frames_spec().tier_frame_size(
                    old(self).devices_spec()[di as int].device_tier_spec(),
                ),
            ),
            forall|i: int|
                0 <= i < dsts@.len() ==> {
                    &&& (#[trigger] dsts@[i]).instance_id() == old(self).core_spec().instance_id()
                    &&& dsts@[i].slot_ref().loc.node == old(self).core_spec().node()
                    &&& (dsts@[i].slot_ref().loc.space.is_gpu()
                        ==> dsts@[i].slot_ref().loc.space.gpu_device() == old(
                        self,
                    ).devices_spec()[di as int].device_spec())
                    &&& old(dst_toks).dom().contains(i)
                    &&& slot_is_owned(
                        old(dst_toks)[i],
                        old(self).core_spec().instance_id(),
                        dsts@[i].slot_ref().loc,
                    )
                    &&& write_admitted(
                        slot_frontier(old(dst_toks)[i]),
                        old(self).core_spec().citations(),
                    )
                    &&& old(self).core_spec().disjoint_from_published(
                        ISet::empty().insert(dsts@[i].slot_ref().loc),
                    )
                    &&& forall|f: FrameId|
                        f.0 < old(self).core_spec().frames_spec().metas_spec().len()
                            ==> dsts@[i].slot_ref().loc != (#[trigger] old(
                            self,
                        ).core_spec().frames_spec().frame(f)).slot.loc
                },
        ensures
            final(self).well_formed(),
            final(self).hosts_spec() == old(self).hosts_spec(),
            final(self).devices_spec() == old(self).devices_spec(),
            final(self).peers_spec() == old(self).peers_spec(),
            final(self).arenas_spec() == old(self).arenas_spec(),
            final(self).core_spec().spec_spec() == old(self).core_spec().spec_spec(),
            final(shares).well_formed(),
            final(shares).id() == old(shares).id(),
            final(shares).node() == old(shares).node(),
            r matches Err((_, Some(ticket), completed_slices)) ==> completed_slices > 0
                && completed_slices <= dsts.len() && ticket != Ticket::NONE && ticket.timeline_id()
                == dst_timeline,
            r matches Err((_, None, completed_slices)) ==> completed_slices == 0,
    {
        hide(CacheCore::well_formed);
        let ghost before = self.core;
        let ghost src_ev = dst_stream.source().source();
        proof {
            self.devices@[di as int].lemma_caller_stream_valid(*dst_stream, &before, dst_timeline);
            dst_stream.lemma_source_kind();
        }
        let res = self.devices[di].get_into_device_scatter(
            &mut self.core,
            Tracked(instance),
            Tracked(shares),
            frame,
            dst_stream,
            dst_timeline,
            dsts,
            Tracked(dst_toks),
            Ghost(offsets),
        );
        proof {
            assert forall|h: int| 0 <= h < self.hosts@.len() implies {
                &&& (#[trigger] self.hosts@[h]).timeline_spec() != dst_timeline
                &&& self.hosts@[h].ctx.source@.source() != src_ev
            } by {
                assert(self.hosts@[h] == old(self).hosts_spec()[h]);
                assert(self.hosts@[h].well_formed(&before));
            }
            assert forall|d: int| 0 <= d < self.devices@.len() implies {
                &&& (#[trigger] self.devices@[d]).timeline_id_spec() != dst_timeline
                &&& self.devices@[d].event_source_spec() != src_ev
            } by {
                assert(self.devices@[d] == old(self).devices_spec()[d]);
            }
            Self::lemma_preserve_siblings(
                &before,
                &self.core,
                CoreFootprint::preserve_all(Some(dst_timeline), Some(src_ev)),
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
}

} // verus!
