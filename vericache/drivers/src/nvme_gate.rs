//! Verified NVMe `O_DIRECT` + Linux `io_uring` async transfer and row-gather gate.
use crate::sys::bootstrap_ffi::SlotStateMirror;
use crate::sys::host_ffi::HostSlab;
use crate::sys::nvme_ffi::{DirectFile, UringHandle, DIRECT_IO_ALIGNMENT, MAX_IO_LEN};
use crate::sys::DriverError;
use crate::types::{map_monitor_err, DriverPollReport};
use vericache_kernel::monitor::SlotMonitor;
#[cfg(verus_only)]
use vericache_kernel::provenance::KnowledgeLedger;
#[cfg(verus_only)]
use vericache_kernel::timeline::timelines_monotone;
use vericache_kernel::timeline::TimelineKind;
use vericache_kernel::types::{MonitorError, SlabId, SlotId, Ticket, TierId, STATE_PUBLISHED};
use vstd::prelude::*;

verus! {

const DEFAULT_URING_DEPTH: u32 = 256;

#[derive(Clone, Copy)]
enum PendingNvmeKind {
    SlotCopy { slot: SlotId, ticket: Ticket },
    RoSlabGather { gather_id: u64 },
}

#[derive(Clone, Copy)]
struct PendingNvmeOp {
    cookie_id: u64,
    expected_bytes: i32,
    kind: PendingNvmeKind,
}

#[derive(Clone, Copy)]
struct PendingGatherState {
    gather_id: u64,
    remaining: usize,
    total_bytes: usize,
    failed: bool,
}

/// Verified NVMe / `io_uring` coordinator owned by `DriverGate`.
pub struct NvmeGate {
    ring: Option<UringHandle>,
    timeline: Option<u16>,
    tier_files: Vec<Option<DirectFile>>,
    ro_slab_files: Vec<Option<DirectFile>>,
    pending_ops: Vec<PendingNvmeOp>,
    ready_to_publish: Vec<SlotId>,
    pending_gathers: Vec<PendingGatherState>,
    next_cookie: u64,
    next_gather_id: u64,
}

impl NvmeGate {
    pub closed spec fn well_formed(&self, monitor: &SlotMonitor) -> bool {
        &&& self.tier_files@.len() == monitor.tier_count_spec()
        &&& self.ro_slab_files@.len() == monitor.slab_count_spec()
        &&& (self.timeline matches Some(tl) ==> (tl as usize)
            < monitor.timelines_spec().count_spec() && monitor.timelines_spec().kind_spec(tl)
            == TimelineKind::IoUring)
    }

    pub proof fn lemma_preserve_monotone(&self, before: &SlotMonitor, after: &SlotMonitor)
        requires
            self.well_formed(before),
            after.tier_count_spec() == before.tier_count_spec(),
            after.slab_count_spec() == before.slab_count_spec(),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            self.well_formed(after),
    {
        if let Some(tl) = self.timeline {
            assert((tl as usize) < before.timelines_spec().count_spec());
            assert(after.timelines_spec().kind_spec(tl) == before.timelines_spec().kind_spec(tl));
        }
    }

    pub(crate) fn new() -> (r: Self)
        ensures
            forall|m: &SlotMonitor|
                m.tier_count_spec() == 0 && m.slab_count_spec() == 0 ==> #[trigger] r.well_formed(
                    m,
                ),
    {
        Self {
            ring: None,
            timeline: None,
            tier_files: Vec::new(),
            ro_slab_files: Vec::new(),
            pending_ops: Vec::new(),
            ready_to_publish: Vec::new(),
            pending_gathers: Vec::new(),
            next_cookie: 1,
            next_gather_id: 1,
        }
    }

    pub fn on_tier_registered(
        &mut self,
        file_opt: Option<DirectFile>,
        Ghost(before): Ghost<&SlotMonitor>,
        Ghost(after): Ghost<&SlotMonitor>,
    )
        requires
            old(self).well_formed(before),
            after.tier_count_spec() == before.tier_count_spec() + 1,
            after.slab_count_spec() == before.slab_count_spec(),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            final(self).well_formed(after),
    {
        self.tier_files.push(file_opt);
        proof {
            if let Some(tl) = self.timeline {
                assert((tl as usize) < before.timelines_spec().count_spec());
            }
        }
    }

    pub fn on_ro_slab_registered(
        &mut self,
        file_opt: Option<DirectFile>,
        Ghost(before): Ghost<&SlotMonitor>,
        Ghost(after): Ghost<&SlotMonitor>,
    )
        requires
            old(self).well_formed(before),
            after.tier_count_spec() == before.tier_count_spec(),
            after.slab_count_spec() == before.slab_count_spec() + 1,
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            final(self).well_formed(after),
    {
        self.ro_slab_files.push(file_opt);
        proof {
            if let Some(tl) = self.timeline {
                assert((tl as usize) < before.timelines_spec().count_spec());
            }
        }
    }

    pub fn ensure_ring(&mut self, monitor: &mut SlotMonitor) -> (r: Result<u16, DriverError>)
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
            r matches Ok(tl) ==> (tl as usize) < final(monitor).timelines_spec().count_spec()
                && final(monitor).timelines_spec().kind_spec(tl) == TimelineKind::IoUring,
    {
        if let Some(tl) = self.timeline {
            if self.ring.is_some() {
                return Ok(tl);
            }
        }
        let ring = match UringHandle::new(DEFAULT_URING_DEPTH) {
            Ok(h) => h,
            Err(e) => return Err(e),
        };
        let tl = match monitor.register_timeline(TimelineKind::IoUring) {
            Ok(t) => t,
            Err(e) => return Err(map_monitor_err(e)),
        };
        self.ring = Some(ring);
        self.timeline = Some(tl);
        Ok(tl)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_slot_copy(
        &mut self,
        is_write_to_nvme: bool,
        nvme_tier: TierId,
        file_offset: u64,
        host_slab: &HostSlab,
        host_offset: usize,
        byte_len: u64,
        dst_slot: SlotId,
        ticket: Ticket,
    ) -> (r: Result<(), DriverError>)
        ensures
            forall|m: &SlotMonitor|
                old(self).well_formed(m) ==> #[trigger] final(self).well_formed(m),
    {
        if byte_len == 0 || byte_len > MAX_IO_LEN as u64 || byte_len > i32::MAX as u64 {
            return Err(DriverError::InvalidArgument);
        }
        let t_idx = nvme_tier.0 as usize;
        if t_idx >= self.tier_files.len() {
            return Err(DriverError::InvalidArgument);
        }
        let cookie = self.next_cookie;
        if cookie == u64::MAX {
            return Err(DriverError::Busy);
        }
        let len_u32 = byte_len as u32;
        let ring = match &mut self.ring {
            Some(r) => r,
            None => return Err(DriverError::DriverUnavailable),
        };
        let file = match &self.tier_files[t_idx] {
            Some(f) => f,
            None => return Err(DriverError::InvalidArgument),
        };
        let stage_res = if is_write_to_nvme {
            ring.stage_host_write(file, file_offset, host_slab, host_offset, len_u32, cookie)
        } else {
            ring.stage_host_read(file, file_offset, host_slab, host_offset, len_u32, cookie)
        };
        if let Err(e) = stage_res {
            return Err(e);
        }
        if let Err(e) = ring.submit(1) {
            return Err(e);
        }
        self.next_cookie = cookie + 1;
        self.pending_ops.push(
            PendingNvmeOp {
                cookie_id: cookie,
                expected_bytes: len_u32 as i32,
                kind: PendingNvmeKind::SlotCopy { slot: dst_slot, ticket },
            },
        );
        Ok(())
    }

    /// Submit batched 4 KiB-aligned `IORING_OP_READ` SQEs for an NVMe `ReadOnlySlab` gather.
    pub fn submit_ro_slab_gather(
        &mut self,
        slab_id: SlabId,
        row_bytes: u64,
        row_ids: &[u32],
        dst_host: &HostSlab,
        dst_offset: usize,
    ) -> (r: Result<Option<u64>, DriverError>)
        ensures
            forall|m: SlotMonitor|
                old(self).well_formed(&m) ==> #[trigger] final(self).well_formed(&m),
    {
        if row_ids.len() == 0 {
            return Ok(None);
        }
        if row_bytes == 0 || row_bytes % DIRECT_IO_ALIGNMENT != 0 || row_bytes > MAX_IO_LEN as u64
            || (dst_offset as u64) % DIRECT_IO_ALIGNMENT != 0 {
            return Err(DriverError::InvalidArgument);
        }
        let s_idx = slab_id.0 as usize;
        if s_idx >= self.ro_slab_files.len() {
            return Err(DriverError::InvalidArgument);
        }
        if self.ro_slab_files[s_idx].is_none() || self.ring.is_none() {
            return Err(DriverError::DriverUnavailable);
        }
        let gather_id = self.next_gather_id;
        if gather_id == u64::MAX {
            return Err(DriverError::Busy);
        }
        let total_bytes = match (row_ids.len() as u64).checked_mul(row_bytes) {
            Some(b) if b <= usize::MAX as u64 => b as usize,
            _ => return Err(DriverError::InvalidArgument),
        };
        let mut submitted_ops: usize = 0;
        let mut staged_batch: u32 = 0;
        let len = row_ids.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                submitted_ops <= i,
                len == row_ids@.len(),
                s_idx < self.ro_slab_files@.len(),
                self.ro_slab_files@[s_idx as int] is Some,
                self.ring is Some,
                self.tier_files@ == old(self).tier_files@,
                self.ro_slab_files@ == old(self).ro_slab_files@,
                self.timeline == old(self).timeline,
                row_bytes > 0,
            decreases len - i,
        {
            let start_row = row_ids[i] as u64;
            let mut run: usize = 1;
            let max_run_u64 = (MAX_IO_LEN as u64) / row_bytes;
            while i + run < len && (run as u64) < max_run_u64 && start_row <= u64::MAX - (
            run as u64) && (row_ids[i + run] as u64) == start_row + (run as u64)
                invariant
                    i < len,
                    len == row_ids@.len(),
                    run >= 1,
                    i + run <= len,
                    row_bytes > 0,
                decreases len - (i + run),
            {
                run += 1;
            }
            let io_bytes_u64 = match (run as u64).checked_mul(row_bytes) {
                Some(b) if b <= MAX_IO_LEN as u64 && b <= i32::MAX as u64 => b,
                _ => return Err(DriverError::InvalidArgument),
            };
            let rel_off = match start_row.checked_mul(row_bytes) {
                Some(o) => o,
                None => return Err(DriverError::InvalidArgument),
            };
            let dst_off = match (i as u64).checked_mul(row_bytes) {
                Some(o) if o <= usize::MAX as u64 => match dst_offset.checked_add(o as usize) {
                    Some(d) => d,
                    None => return Err(DriverError::InvalidArgument),
                },
                _ => return Err(DriverError::InvalidArgument),
            };
            let cookie = self.next_cookie;
            if cookie == u64::MAX {
                return Err(DriverError::Busy);
            }
            let ring = match &mut self.ring {
                Some(r) => r,
                None => return Err(DriverError::DriverUnavailable),
            };
            let file = match &self.ro_slab_files[s_idx] {
                Some(f) => f,
                None => return Err(DriverError::InvalidArgument),
            };
            let sq_cap = ring.sq_capacity();
            if staged_batch > 0 && staged_batch >= sq_cap {
                if let Err(e) = ring.submit(staged_batch) {
                    return Err(e);
                }
                staged_batch = 0;
            }
            if let Err(e) = ring.stage_host_read(
                file,
                rel_off,
                dst_host,
                dst_off,
                io_bytes_u64 as u32,
                cookie,
            ) {
                if staged_batch > 0 {
                    let _ = ring.submit(staged_batch);
                }
                return Err(e);
            }
            self.next_cookie = cookie + 1;
            self.pending_ops.push(
                PendingNvmeOp {
                    cookie_id: cookie,
                    expected_bytes: io_bytes_u64 as i32,
                    kind: PendingNvmeKind::RoSlabGather { gather_id },
                },
            );
            staged_batch = staged_batch.saturating_add(1);
            submitted_ops += 1;
            i += run;
        }
        if staged_batch > 0 {
            if let Some(ring) = &mut self.ring {
                if let Err(e) = ring.submit(staged_batch) {
                    return Err(e);
                }
            }
        }
        self.next_gather_id = gather_id + 1;
        self.pending_gathers.push(
            PendingGatherState { gather_id, remaining: submitted_ops, total_bytes, failed: false },
        );
        Ok(Some(gather_id))
    }

    fn take_pending_op(&mut self, cookie_id: u64) -> (r: Option<PendingNvmeOp>)
        ensures
            final(self).tier_files@ == old(self).tier_files@,
            final(self).ro_slab_files@ == old(self).ro_slab_files@,
            final(self).timeline == old(self).timeline,
    {
        let len = self.pending_ops.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.pending_ops@.len(),
            decreases len - i,
        {
            if self.pending_ops[i].cookie_id == cookie_id {
                let op = self.pending_ops.swap_remove(i);
                return Some(op);
            }
            i += 1;
        }
        None
    }

    fn record_gather_completion(&mut self, gather_id: u64, ok: bool, report: &mut DriverPollReport)
        ensures
            final(self).tier_files@ == old(self).tier_files@,
            final(self).ro_slab_files@ == old(self).ro_slab_files@,
            final(self).timeline == old(self).timeline,
    {
        let len = self.pending_gathers.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.pending_gathers@.len(),
                self.tier_files@ == old(self).tier_files@,
                self.ro_slab_files@ == old(self).ro_slab_files@,
                self.timeline == old(self).timeline,
            decreases len - i,
        {
            if self.pending_gathers[i].gather_id == gather_id {
                let mut st = self.pending_gathers[i];
                if !ok {
                    st.failed = true;
                }
                if st.remaining > 0 {
                    st.remaining -= 1;
                }
                if st.remaining == 0 {
                    let _ = self.pending_gathers.swap_remove(i);
                    let res = if st.failed {
                        Err(DriverError::Io(5))
                    } else {
                        Ok(st.total_bytes)
                    };
                    report.completed_gathers.push((gather_id, res));
                } else {
                    self.pending_gathers.set(i, st);
                }
                return;
            }
            i += 1;
        }
    }

    fn sweep_ready_to_publish(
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
            final(monitor).fences_spec() == old(monitor).fences_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).timelines_spec() == old(monitor).timelines_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            final(self).well_formed(final(monitor)),
    {
        let mut remaining: Vec<SlotId> = Vec::new();
        let len = self.ready_to_publish.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.ready_to_publish@.len(),
                monitor.well_formed(),
                monitor.identity_preserved(old(monitor)),
                monitor.slots_locs_unchanged(old(monitor)),
                monitor.pin_shares_monotone(old(monitor)),
                monitor.ro_slabs_unchanged(old(monitor)),
                monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                monitor.mws_spec() == old(monitor).mws_spec(),
                monitor.fences_spec() == old(monitor).fences_spec(),
                monitor.pulls_spec() == old(monitor).pulls_spec(),
                monitor.timelines_spec() == old(monitor).timelines_spec(),
                monitor.ledger_spec() == old(monitor).ledger_spec(),
                self.well_formed(monitor),
            decreases len - i,
        {
            let slot = self.ready_to_publish[i];
            let ghost m_prev = *monitor;
            match monitor.publish_slot(slot) {
                Ok(ver) => {
                    mirror.set(slot.0 as usize, STATE_PUBLISHED);
                    report.published_slots.push((slot, ver));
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
                        ).active_pin_shares.len() > 0 ==> (monitor.slots_spec().meta_spec(
                            s,
                        ).generation == old(monitor).slots_spec().meta_spec(s).generation && old(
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
                                assert(m_prev.slots_spec().ghost_spec(s).active_pin_shares.len()
                                    > 0);
                            }
                        }
                    }
                },
                Err(MonitorError::WouldConflict) => {
                    remaining.push(slot);
                },
                Err(_) => {},
            }
            i += 1;
        }
        self.ready_to_publish = remaining;
    }

    /// Non-blocking CQE poll: failed CQEs NEVER publish `Sealing` slots, and out-of-order
    /// `io_uring` completions stay queued in `ready_to_publish` until the sliding window retires.
    pub fn poll(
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
            final(monitor).fences_spec() == old(monitor).fences_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        let cqes = match &mut self.ring {
            Some(r) => r.poll_cqes_vec(64),
            None => return,
        };
        let len = cqes.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == cqes@.len(),
                monitor.well_formed(),
                monitor.identity_preserved(old(monitor)),
                monitor.slots_locs_unchanged(old(monitor)),
                monitor.pin_shares_monotone(old(monitor)),
                monitor.ro_slabs_unchanged(old(monitor)),
                monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                monitor.mws_spec() == old(monitor).mws_spec(),
                monitor.fences_spec() == old(monitor).fences_spec(),
                monitor.pulls_spec() == old(monitor).pulls_spec(),
                monitor.ledger_spec().extends(old(monitor).ledger_spec()),
                timelines_monotone(&old(monitor).timelines_spec(), &monitor.timelines_spec()),
                self.well_formed(monitor),
            decreases len - i,
        {
            let (cookie, res) = cqes[i];
            if let Some(op) = self.take_pending_op(cookie) {
                let ok = res >= 0 && res == op.expected_bytes;
                match op.kind {
                    PendingNvmeKind::SlotCopy { slot, ticket } => {
                        let ghost m_prev = *monitor;
                        let _ = monitor.complete_timeline_seq_observed(
                            ticket.timeline,
                            ticket.seq,
                            ok,
                            Some(slot),
                        );
                        if ok {
                            self.ready_to_publish.push(slot);
                        } else {
                            report.failed_slots.push(slot);
                        }
                        proof {
                            broadcast use vstd::set::group_set_lemmas;

                            self.lemma_preserve_monotone(&m_prev, monitor);
                            KnowledgeLedger::lemma_extends_trans(
                                old(monitor).ledger_spec(),
                                m_prev.ledger_spec(),
                                monitor.ledger_spec(),
                            );
                        }
                    },
                    PendingNvmeKind::RoSlabGather { gather_id } => {
                        self.record_gather_completion(gather_id, ok, report);
                    },
                }
            }
            i += 1;
        }
        let ghost m_after_cqes = *monitor;
        self.sweep_ready_to_publish(monitor, mirror, report);
        proof {
            broadcast use vstd::set::group_set_lemmas;

            assert forall|s: SlotId|
                old(monitor).slots_spec().valid_slot_id(
                    s,
                ) implies #[trigger] monitor.slots_spec().slot_loc_spec(s) == old(
                monitor,
            ).slots_spec().slot_loc_spec(s) && (old(monitor).slots_spec().ghost_spec(
                s,
            ).active_pin_shares.len() > 0 ==> (monitor.slots_spec().meta_spec(s).generation == old(
                monitor,
            ).slots_spec().meta_spec(s).generation && old(monitor).slots_spec().ghost_spec(
                s,
            ).active_pin_shares.subset_of(
                monitor.slots_spec().ghost_spec(s).active_pin_shares,
            ))) by {
                assert(m_after_cqes.slots_spec().slot_loc_spec(s) == old(
                    monitor,
                ).slots_spec().slot_loc_spec(s));
                assert(monitor.slots_spec().slot_loc_spec(s)
                    == m_after_cqes.slots_spec().slot_loc_spec(s));
                if old(monitor).slots_spec().ghost_spec(s).active_pin_shares.len() > 0 {
                    let sh = old(monitor).slots_spec().ghost_spec(s).active_pin_shares.choose();
                    assert(m_after_cqes.slots_spec().ghost_spec(s).active_pin_shares.contains(sh));
                    assert(m_after_cqes.slots_spec().ghost_spec(s).active_pin_shares.len() > 0);
                }
            }
        }
    }

    /// Explicit deterministic teardown: ring first, then direct-I/O files.
    pub fn shutdown(mut self) {
        self.pending_ops.clear();
        self.ready_to_publish.clear();
        self.pending_gathers.clear();
        self.ring = None;
        self.tier_files.clear();
        self.ro_slab_files.clear();
    }
}

} // verus!
