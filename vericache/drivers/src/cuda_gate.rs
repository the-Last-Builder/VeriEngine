//! Verified CUDA stream, event-fence pool, async copy, and non-blocking poll gate.
use crate::sys::bootstrap_ffi::SlotStateMirror;
use crate::sys::cuda_ffi::{
    self, CudaDeviceSlab, CudaEvent, CudaHostRegistration, CudaStream, ExternalStream,
};
use crate::sys::host_ffi::HostSlab;
use crate::sys::DriverError;
use crate::types::{map_monitor_err, DriverPollReport, StreamId};
use vericache_kernel::monitor::SlotMonitor;
#[cfg(verus_only)]
use vericache_kernel::timeline::timelines_monotone;
use vericache_kernel::timeline::{FenceId, TimelineKind};
use vericache_kernel::types::{SlotId, Ticket, TierId, STATE_PUBLISHED};
use vstd::prelude::*;

verus! {

struct StreamEntry {
    stream: CudaStream,
    timeline: u16,
    device: u32,
    is_external: bool,
}

struct PendingCudaSeal {
    slot: SlotId,
    ticket: Ticket,
    fence: FenceId,
}

/// Verified CUDA backend coordinator owned by `DriverGate`.
pub struct CudaGate {
    streams: Vec<StreamEntry>,
    event_pool: Vec<Option<CudaEvent>>,
    in_flight_fences: Vec<FenceId>,
    in_flight_seals: Vec<PendingCudaSeal>,
    host_regs: Vec<CudaHostRegistration>,
    device_slabs: Vec<Option<CudaDeviceSlab>>,
}

impl CudaGate {
    pub closed spec fn well_formed(&self, monitor: &SlotMonitor) -> bool {
        &&& self.device_slabs@.len() == monitor.tier_count_spec()
        &&& forall|i: int|
            0 <= i < self.streams@.len() ==> {
                let s = #[trigger] self.streams@[i];
                (s.timeline as usize) < monitor.timelines_spec().count_spec()
                    && monitor.timelines_spec().kind_spec(s.timeline) == (TimelineKind::CudaStream {
                    device: s.device,
                })
            }
    }

    pub closed spec fn stream_count_spec(&self) -> nat {
        self.streams@.len()
    }

    pub closed spec fn device_slab_present(&self, tier: TierId) -> bool {
        (tier.0 as int) < self.device_slabs@.len() && self.device_slabs@[tier.0 as int] is Some
    }

    pub proof fn lemma_preserve_monotone(&self, before: &SlotMonitor, after: &SlotMonitor)
        requires
            self.well_formed(before),
            after.tier_count_spec() == before.tier_count_spec(),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            self.well_formed(after),
    {
        assert forall|i: int| 0 <= i < self.streams@.len() implies {
            let s = #[trigger] self.streams@[i];
            (s.timeline as usize) < after.timelines_spec().count_spec()
                && after.timelines_spec().kind_spec(s.timeline) == (TimelineKind::CudaStream {
                device: s.device,
            })
        } by {
            let s = self.streams@[i];
            assert((s.timeline as usize) < before.timelines_spec().count_spec());
            assert(after.timelines_spec().kind_spec(s.timeline)
                == before.timelines_spec().kind_spec(s.timeline));
        }
    }

    pub(crate) fn new() -> (r: Self)
        ensures
            forall|m: &SlotMonitor| m.tier_count_spec() == 0 ==> #[trigger] r.well_formed(m),
            r.stream_count_spec() == 0,
    {
        Self {
            streams: Vec::new(),
            event_pool: Vec::new(),
            in_flight_fences: Vec::new(),
            in_flight_seals: Vec::new(),
            host_regs: Vec::new(),
            device_slabs: Vec::new(),
        }
    }

    /// Append the per-tier GPU slab entry (`Some` for GPU tiers, `None` otherwise).
    pub fn on_tier_registered(
        &mut self,
        slab_opt: Option<CudaDeviceSlab>,
        Ghost(before): Ghost<&SlotMonitor>,
        Ghost(after): Ghost<&SlotMonitor>,
    )
        requires
            old(self).well_formed(before),
            after.tier_count_spec() == before.tier_count_spec() + 1,
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            final(self).well_formed(after),
    {
        self.device_slabs.push(slab_opt);
        proof {
            assert forall|i: int| 0 <= i < self.streams@.len() implies {
                let s = #[trigger] self.streams@[i];
                (s.timeline as usize) < after.timelines_spec().count_spec()
                    && after.timelines_spec().kind_spec(s.timeline) == (TimelineKind::CudaStream {
                    device: s.device,
                })
            } by {
                let s = self.streams@[i];
                assert((s.timeline as usize) < before.timelines_spec().count_spec());
            }
        }
    }

    /// Best-effort portable host registration so host DRAM tiers support fast GPU DMA.
    pub fn try_register_host_slab(&mut self, slab: &HostSlab)
        ensures
            forall|m: &SlotMonitor|
                old(self).well_formed(m) ==> #[trigger] final(self).well_formed(m),
    {
        if let Ok(reg) = cuda_ffi::host_register_slab(slab) {
            self.host_regs.push(reg);
        }
    }

    pub fn device_slab(&self, tier: TierId) -> (r: Option<&CudaDeviceSlab>)
        ensures
            r is Some <==> self.device_slab_present(tier),
    {
        let idx = tier.0 as usize;
        if idx >= self.device_slabs.len() {
            return None;
        }
        match &self.device_slabs[idx] {
            Some(s) => Some(s),
            None => None,
        }
    }

    pub fn stream_timeline(&self, stream_id: StreamId) -> (r: Result<u16, DriverError>) {
        let idx = stream_id.0 as usize;
        if idx >= self.streams.len() {
            return Err(DriverError::InvalidArgument);
        }
        Ok(self.streams[idx].timeline)
    }

    pub fn register_external_stream(
        &mut self,
        monitor: &mut SlotMonitor,
        device: u32,
        ext: ExternalStream,
    ) -> (r: Result<StreamId, DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).fences_spec() == old(monitor).fences_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        if self.streams.len() >= u32::MAX as usize {
            return Err(DriverError::Busy);
        }
        let stream = match CudaStream::adopt_external(device, ext) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        let tl = match monitor.register_timeline(TimelineKind::CudaStream { device }) {
            Ok(t) => t,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let sid = StreamId(self.streams.len() as u32);
        self.streams.push(StreamEntry { stream, timeline: tl, device, is_external: true });
        proof {
            assert forall|i: int| 0 <= i < self.streams@.len() implies {
                let s = #[trigger] self.streams@[i];
                (s.timeline as usize) < monitor.timelines_spec().count_spec()
                    && monitor.timelines_spec().kind_spec(s.timeline) == (TimelineKind::CudaStream {
                    device: s.device,
                })
            } by {
                if i < old(self).streams@.len() {
                    let s = old(self).streams@[i];
                    assert((s.timeline as usize) < old(monitor).timelines_spec().count_spec());
                }
            }
        }
        Ok(sid)
    }

    pub fn create_stream(&mut self, monitor: &mut SlotMonitor, device: u32) -> (r: Result<
        StreamId,
        DriverError,
    >)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).fences_spec() == old(monitor).fences_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        if self.streams.len() >= u32::MAX as usize {
            return Err(DriverError::Busy);
        }
        let stream = match CudaStream::new(device) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        let tl = match monitor.register_timeline(TimelineKind::CudaStream { device }) {
            Ok(t) => t,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let sid = StreamId(self.streams.len() as u32);
        self.streams.push(StreamEntry { stream, timeline: tl, device, is_external: false });
        proof {
            assert forall|i: int| 0 <= i < self.streams@.len() implies {
                let s = #[trigger] self.streams@[i];
                (s.timeline as usize) < monitor.timelines_spec().count_spec()
                    && monitor.timelines_spec().kind_spec(s.timeline) == (TimelineKind::CudaStream {
                    device: s.device,
                })
            } by {
                if i < old(self).streams@.len() {
                    let s = old(self).streams@[i];
                    assert((s.timeline as usize) < old(monitor).timelines_spec().count_spec());
                }
            }
        }
        Ok(sid)
    }

    pub fn record_sync(&mut self, monitor: &mut SlotMonitor, stream_id: StreamId) -> (r: Result<
        Ticket,
        DriverError,
    >)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).fences_spec() == old(monitor).fences_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        let tl = match self.stream_timeline(stream_id) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        let tk = match monitor.issue_sync_ticket(tl) {
            Ok(k) => k,
            Err(e) => {
                proof {
                    self.lemma_preserve_monotone(old(monitor), monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        proof {
            self.lemma_preserve_monotone(old(monitor), monitor);
        }
        Ok(tk)
    }

    /// Record a `CudaEvent` on `stream_id` for `ticket` and register its `FenceId`.
    pub fn record_fence_for_ticket(
        &mut self,
        monitor: &mut SlotMonitor,
        stream_id: StreamId,
        ticket: Ticket,
    ) -> (r: Result<FenceId, DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).timelines_spec() == old(monitor).timelines_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            final(self).well_formed(final(monitor)),
    {
        let idx = stream_id.0 as usize;
        if idx >= self.streams.len() {
            return Err(DriverError::InvalidArgument);
        }
        let dev = self.streams[idx].device;
        let fresh_ev = match CudaEvent::new(dev) {
            Ok(ev) => ev,
            Err(e) => return Err(e),
        };
        let fid = match monitor.allocate_fence(ticket) {
            Ok(f) => f,
            Err(e) => {
                let _ = fresh_ev.destroy();
                return Err(map_monitor_err(e));
            },
        };
        let f_idx = fid.index as usize;
        while self.event_pool.len() <= f_idx
            invariant
                self.streams@ == old(self).streams@,
                self.device_slabs@ == old(self).device_slabs@,
            decreases (f_idx + 1) - self.event_pool.len(),
        {
            self.event_pool.push(None);
        }
        self.event_pool.set(f_idx, Some(fresh_ev));
        let rec_res = match &self.event_pool[f_idx] {
            Some(ev) => ev.record(&self.streams[idx].stream),
            None => Err(DriverError::Closed),
        };
        if let Err(e) = rec_res {
            let _ = monitor.release_fence(fid);
            return Err(e);
        }
        self.in_flight_fences.push(fid);
        Ok(fid)
    }

    pub fn record_fence(&mut self, monitor: &mut SlotMonitor, stream_id: StreamId) -> (r: Result<
        FenceId,
        DriverError,
    >)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        let tk = match self.record_sync(monitor, stream_id) {
            Ok(k) => k,
            Err(e) => return Err(e),
        };
        self.record_fence_for_ticket(monitor, stream_id, tk)
    }

    pub fn track_pending_seal(&mut self, slot: SlotId, ticket: Ticket, fence: FenceId)
        ensures
            forall|m: &SlotMonitor|
                old(self).well_formed(m) ==> #[trigger] final(self).well_formed(m),
    {
        self.in_flight_seals.push(PendingCudaSeal { slot, ticket, fence });
    }

    /// Fail-closed multi-fence wait: validates EVERY `FenceId` before enqueuing any GPU wait.
    pub fn stream_wait_fences(
        &self,
        monitor: &SlotMonitor,
        stream_id: StreamId,
        fences: &[FenceId],
    ) -> (r: Result<(), DriverError>)
        requires
            monitor.well_formed(),
            self.well_formed(monitor),
    {
        let s_idx = stream_id.0 as usize;
        if s_idx >= self.streams.len() {
            return Err(DriverError::InvalidArgument);
        }
        let len = fences.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == fences@.len(),
                monitor.well_formed(),
                forall|j: int|
                    0 <= j < i ==> ((#[trigger] fences@[j]).index as usize) < self.event_pool@.len()
                        && self.event_pool@[fences@[j].index as int] is Some,
            decreases len - i,
        {
            let fid = fences[i];
            if monitor.validate_fence(fid).is_err() {
                return Err(DriverError::InvalidArgument);
            }
            let e_idx = fid.index as usize;
            if e_idx >= self.event_pool.len() || self.event_pool[e_idx].is_none() {
                return Err(DriverError::InvalidArgument);
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < len
            invariant
                k <= len,
                len == fences@.len(),
                s_idx < self.streams@.len(),
                forall|j: int|
                    0 <= j < len ==> ((#[trigger] fences@[j]).index as usize)
                        < self.event_pool@.len()
                        && self.event_pool@[fences@[j].index as int] is Some,
            decreases len - k,
        {
            let e_idx = fences[k].index as usize;
            if let Some(ev) = &self.event_pool[e_idx] {
                if let Err(e) = cuda_ffi::stream_wait_event(&self.streams[s_idx].stream, ev) {
                    return Err(e);
                }
            }
            k += 1;
        }
        Ok(())
    }

    /// Enqueue async H2D, D2H, or D2D copy on `stream_id` without exposing raw pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_copy(
        &self,
        stream_id: StreamId,
        src_host: Option<&HostSlab>,
        src_gpu: Option<&CudaDeviceSlab>,
        src_offset: usize,
        dst_host: Option<&HostSlab>,
        dst_gpu: Option<&CudaDeviceSlab>,
        dst_offset: usize,
        byte_len: usize,
    ) -> (r: Result<(), DriverError>) {
        let s_idx = stream_id.0 as usize;
        if s_idx >= self.streams.len() {
            return Err(DriverError::InvalidArgument);
        }
        let stream = &self.streams[s_idx].stream;
        match (src_host, src_gpu, dst_host, dst_gpu) {
            (Some(sh), None, None, Some(dg)) => {
                cuda_ffi::memcpy_h2d_async(dg, dst_offset, sh, src_offset, byte_len, stream)
            },
            (None, Some(sg), Some(dh), None) => {
                cuda_ffi::memcpy_d2h_async(dh, dst_offset, sg, src_offset, byte_len, stream)
            },
            (None, Some(sg), None, Some(dg)) => {
                cuda_ffi::memcpy_d2d_async(dg, dst_offset, sg, src_offset, byte_len, stream)
            },
            _ => Err(DriverError::InvalidArgument),
        }
    }

    fn poll_fences(&mut self, monitor: &mut SlotMonitor, report: &mut DriverPollReport) -> (r:
        Result<(), DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        let mut remaining: Vec<FenceId> = Vec::new();
        let len = self.in_flight_fences.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.in_flight_fences@.len(),
                monitor.well_formed(),
                monitor.identity_preserved(old(monitor)),
                monitor.slots_spec() == old(monitor).slots_spec(),
                monitor.ro_slabs_unchanged(old(monitor)),
                monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                monitor.mws_spec() == old(monitor).mws_spec(),
                monitor.pulls_spec() == old(monitor).pulls_spec(),
                monitor.ledger_spec().extends(old(monitor).ledger_spec()),
                timelines_monotone(&old(monitor).timelines_spec(), &monitor.timelines_spec()),
                self.well_formed(monitor),
            decreases len - i,
        {
            let fid = self.in_flight_fences[i];
            let slot_opt = monitor.fence_slot(fid);
            let mut keep = false;
            if let Some(fslot) = slot_opt {
                if !fslot.retired {
                    let e_idx = fid.index as usize;
                    if e_idx < self.event_pool.len() {
                        if let Some(ev) = &self.event_pool[e_idx] {
                            match ev.query() {
                                Ok(true) => {
                                    let ghost m_prev = *monitor;
                                    if fslot.ticket != Ticket::NONE {
                                        let _ = monitor.advance_timeline_observed(
                                            fslot.ticket.timeline,
                                            fslot.ticket.seq,
                                        );
                                    }
                                    if monitor.retire_fence(fid).is_ok() {
                                        report.retired_fences.push(fid);
                                    }
                                    proof {
                                        self.lemma_preserve_monotone(&m_prev, monitor);
                                        vericache_kernel::provenance::KnowledgeLedger::lemma_extends_trans(

                                            old(monitor).ledger_spec(),
                                            m_prev.ledger_spec(),
                                            monitor.ledger_spec(),
                                        );
                                    }
                                },
                                Ok(false) => {
                                    keep = true;
                                },
                                Err(e) => {
                                    remaining.push(fid);
                                    let mut k = i + 1;
                                    while k < len
                                        invariant
                                            k <= len,
                                            len == self.in_flight_fences@.len(),
                                            self.well_formed(monitor),
                                        decreases len - k,
                                    {
                                        remaining.push(self.in_flight_fences[k]);
                                        k += 1;
                                    }
                                    self.in_flight_fences = remaining;
                                    return Err(e);
                                },
                            }
                        }
                    }
                }
            }
            if keep {
                remaining.push(fid);
            }
            i += 1;
        }
        self.in_flight_fences = remaining;
        Ok(())
    }

    fn poll_seals(
        &mut self,
        monitor: &mut SlotMonitor,
        mirror: &mut SlotStateMirror,
        report: &mut DriverPollReport,
    )
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).timelines_spec() == old(monitor).timelines_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            final(self).well_formed(final(monitor)),
    {
        let mut remaining: Vec<PendingCudaSeal> = Vec::new();
        let len = self.in_flight_seals.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.in_flight_seals@.len(),
                monitor.well_formed(),
                monitor.identity_preserved(old(monitor)),
                monitor.slots_locs_unchanged(old(monitor)),
                monitor.pin_shares_monotone(old(monitor)),
                monitor.ro_slabs_unchanged(old(monitor)),
                monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                monitor.mws_spec() == old(monitor).mws_spec(),
                monitor.pulls_spec() == old(monitor).pulls_spec(),
                monitor.timelines_spec() == old(monitor).timelines_spec(),
                monitor.ledger_spec() == old(monitor).ledger_spec(),
                self.well_formed(monitor),
            decreases len - i,
        {
            let seal = PendingCudaSeal {
                slot: self.in_flight_seals[i].slot,
                ticket: self.in_flight_seals[i].ticket,
                fence: self.in_flight_seals[i].fence,
            };
            let ready = match monitor.timeline_confirmed_seq(seal.ticket.timeline) {
                Some(conf) => conf >= seal.ticket.seq,
                None => false,
            };
            if ready {
                let ghost m_prev = *monitor;
                if let Ok(ver) = monitor.publish_slot(seal.slot) {
                    mirror.set(seal.slot.0 as usize, STATE_PUBLISHED);
                    report.published_slots.push((seal.slot, ver));
                }
                let _ = monitor.release_fence(seal.fence);
                proof {
                    broadcast use vstd::set::group_set_lemmas;

                    self.lemma_preserve_monotone(&m_prev, monitor);
                    assert forall|s: SlotId|
                        old(monitor).slots_spec().valid_slot_id(
                            s,
                        ) implies #[trigger] monitor.slots_spec().slot_loc_spec(s) == old(
                        monitor,
                    ).slots_spec().slot_loc_spec(s) && (old(monitor).slots_spec().ghost_spec(
                        s,
                    ).active_pin_shares.len() > 0 ==> (monitor.slots_spec().meta_spec(s).generation
                        == old(monitor).slots_spec().meta_spec(s).generation && old(
                        monitor,
                    ).slots_spec().ghost_spec(s).active_pin_shares.subset_of(
                        monitor.slots_spec().ghost_spec(s).active_pin_shares,
                    ))) by {
                        assert(m_prev.slots_spec().slot_loc_spec(s) == old(
                            monitor,
                        ).slots_spec().slot_loc_spec(s));
                        assert(monitor.slots_spec().slot_loc_spec(s)
                            == m_prev.slots_spec().slot_loc_spec(s));
                        if old(monitor).slots_spec().ghost_spec(s).active_pin_shares.len() > 0 {
                            let sh = old(monitor).slots_spec().ghost_spec(
                                s,
                            ).active_pin_shares.choose();
                            assert(m_prev.slots_spec().ghost_spec(s).active_pin_shares.contains(
                                sh,
                            ));
                            assert(m_prev.slots_spec().ghost_spec(s).active_pin_shares.len() > 0);
                        }
                    }
                }
            } else {
                remaining.push(seal);
            }
            i += 1;
        }
        self.in_flight_seals = remaining;
    }

    /// Non-blocking poll advancing CUDA timelines, retiring fences, and publishing GPU slots.
    pub fn poll(
        &mut self,
        monitor: &mut SlotMonitor,
        mirror: &mut SlotStateMirror,
        report: &mut DriverPollReport,
    ) -> (r: Result<(), DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        if let Err(e) = self.poll_fences(monitor, report) {
            proof {
                broadcast use vstd::set::group_set_lemmas;

                assert(monitor.slots_locs_unchanged(old(monitor)));
                assert(monitor.pin_shares_monotone(old(monitor)));
            }
            return Err(e);
        }
        let ghost m1 = *monitor;
        self.poll_seals(monitor, mirror, report);
        proof {
            broadcast use vstd::set::group_set_lemmas;

            assert(m1.slots_locs_unchanged(old(monitor)));
            assert(monitor.slots_locs_unchanged(old(monitor)));
            assert(monitor.pin_shares_monotone(old(monitor)));
        }
        Ok(())
    }

    /// Explicit deterministic teardown: events -> streams -> host regs -> device slabs.
    pub fn shutdown(mut self) {
        self.in_flight_seals.clear();
        self.in_flight_fences.clear();
        while self.event_pool.len() > 0
            decreases self.event_pool.len(),
        {
            if let Some(Some(ev)) = self.event_pool.pop() {
                let _ = ev.destroy();
            }
        }
        while self.streams.len() > 0
            decreases self.streams.len(),
        {
            if let Some(entry) = self.streams.pop() {
                let _ = entry.stream.destroy();
            }
        }
        while self.host_regs.len() > 0
            decreases self.host_regs.len(),
        {
            if let Some(reg) = self.host_regs.pop() {
                let _ = cuda_ffi::host_unregister(reg);
            }
        }
        self.device_slabs.clear();
    }
}

} // verus!
