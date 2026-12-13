//! Verified single-hop data-plane copies, `ReadOnlySlab` gathers, and RDMA peer operations
//! implemented on `DriverGate`.
use crate::gate::DriverGate;
use crate::sys::DriverError;
#[cfg(verus_only)]
use crate::types::{
    lemma_pin_monotone_after_rollback, lemma_pin_monotone_refl, lemma_pin_monotone_trans,
};
use crate::types::{map_monitor_err, StreamId};
use vericache_kernel::rdma::wire_cap::{CapWireFrame, GrantCapFrame};
use vericache_kernel::slot::{MutTicket, PinTicket};
use vericache_kernel::timeline::FenceId;
use vericache_kernel::types::{
    ScopedKey, SlabId, SlotId, SubRange, TierId, TierKind, STATE_MUTABLE, STATE_PUBLISHED,
    STATE_SEALING,
};
use vericache_tokens::storage_domain::NodeId;
use vstd::prelude::*;

verus! {

impl DriverGate {
    fn slot_offset_bytes(&self, slot: SlotId) -> (r: Result<
        (TierId, TierKind, u32, u64, u64),
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        proof {
            self.lemma_wf_open();
        }
        let meta = match self.monitor.slot_meta(slot) {
            Ok(m) => m,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let td = match self.monitor.tier_descriptor(meta.tier) {
            Ok(d) => d,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let fidx = match self.monitor.slot_frame_index(slot) {
            Ok(f) => f,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let base = match (fidx as u64).checked_mul(td.slot_bytes) {
            Some(b) => b,
            None => return Err(DriverError::InvalidArgument),
        };
        Ok((meta.tier, td.kind, td.device_id, base, td.slot_bytes))
    }

    fn resolve_copy_ranges(
        src_slot_bytes: u64,
        dst_slot_bytes: u64,
        sub_range: Option<SubRange>,
    ) -> (r: Result<(SubRange, SubRange), DriverError>) {
        match sub_range {
            None => {
                if src_slot_bytes != dst_slot_bytes || src_slot_bytes == 0 {
                    return Err(DriverError::InvalidArgument);
                }
                let full = SubRange { byte_offset: 0, byte_len: src_slot_bytes };
                Ok((full, full))
            },
            Some(sr) => {
                let end = match sr.byte_offset.checked_add(sr.byte_len) {
                    Some(e) => e,
                    None => return Err(DriverError::InvalidArgument),
                };
                if sr.byte_len == 0 || end > src_slot_bytes || sr.byte_len > dst_slot_bytes {
                    return Err(DriverError::InvalidArgument);
                }
                Ok((sr, SubRange { byte_offset: 0, byte_len: sr.byte_len }))
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_slot_host_to_host(
        &mut self,
        src_pin: &PinTicket,
        dst_mut: MutTicket,
        dst_key: ScopedKey,
        src_tier: TierId,
        dst_tier: TierId,
        src_off: u64,
        dst_off: u64,
        src_range: SubRange,
        dst_range: SubRange,
    ) -> (r: Result<(PinTicket, Option<FenceId>), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok((pin, _)) ==> final(self).valid_pin(&pin),
    {
        let st_idx = src_tier.0 as usize;
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let dt_idx = dst_tier.0 as usize;
        if st_idx >= self.host_slabs.len() || dt_idx >= self.host_slabs.len() {
            return Err(DriverError::InvalidArgument);
        }
        if src_off > usize::MAX as u64 || dst_off > usize::MAX as u64 || src_range.byte_len
            > usize::MAX as u64 {
            return Err(DriverError::InvalidArgument);
        }
        match (&self.host_slabs[dt_idx], &self.host_slabs[st_idx]) {
            (Some(dh), Some(sh)) => {
                if let Err(e) = dh.copy_slot_from(
                    dst_off as usize,
                    sh,
                    src_off as usize,
                    src_range.byte_len as usize,
                ) {
                    return Err(e);
                }
            },
            _ => return Err(DriverError::InvalidArgument),
        }
        let dst_slot = dst_mut.slot();
        let ghost dst_len: nat = if self.monitor.slots_spec().valid_slot_id(dst_slot) {
            self.monitor.slots_spec().slot_ref_spec(dst_slot).slot_len as nat
        } else {
            0
        };
        let (pin, _) = match self.monitor.copy_slot_and_seal(
            src_pin,
            dst_mut,
            dst_key,
            src_range,
            dst_range,
            None,
            Ghost(Seq::new(dst_len, |_i: int| 0u8)),
        ) {
            Ok(p) => p,
            Err(e) => {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            },
        };
        let ghost m_after_seal = self.monitor;
        self.mirror.set(dst_slot.0 as usize, STATE_SEALING);
        if let Err(e) = self.monitor.publish_slot(dst_slot) {
            let _ = self.monitor.release_pin(pin);
            proof {
                self.lemma_preserve_backends_monotone(old(self));
                lemma_pin_monotone_after_rollback(
                    &old(self).monitor,
                    &m_after_seal,
                    &self.monitor,
                    dst_slot,
                );
            }
            return Err(map_monitor_err(e));
        }
        self.mirror.set(dst_slot.0 as usize, STATE_PUBLISHED);
        proof {
            self.lemma_preserve_backends_monotone(old(self));
            self.monitor.lemma_pin_shares_monotone_preserves_pin(&m_after_seal, &pin);
            lemma_pin_monotone_trans(&old(self).monitor, &m_after_seal, &self.monitor);
        }
        Ok((pin, None))
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_slot_cuda(
        &mut self,
        src_pin: &PinTicket,
        dst_mut: MutTicket,
        dst_key: ScopedKey,
        src_tier: TierId,
        src_kind: TierKind,
        dst_tier: TierId,
        dst_kind: TierKind,
        src_off: u64,
        dst_off: u64,
        src_range: SubRange,
        dst_range: SubRange,
        stream_id: StreamId,
    ) -> (r: Result<(PinTicket, Option<FenceId>), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok((pin, _)) ==> final(self).valid_pin(&pin),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        if src_off > usize::MAX as u64 || dst_off > usize::MAX as u64 || src_range.byte_len
            > usize::MAX as u64 {
            return Err(DriverError::InvalidArgument);
        }
        let tl = match self.cuda.stream_timeline(stream_id) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        let st_idx = src_tier.0 as usize;
        let dt_idx = dst_tier.0 as usize;
        let src_h = if matches!(src_kind, TierKind::Dram) && st_idx < self.host_slabs.len() {
            match &self.host_slabs[st_idx] {
                Some(h) => Some(h),
                None => None,
            }
        } else {
            None
        };
        let dst_h = if matches!(dst_kind, TierKind::Dram) && dt_idx < self.host_slabs.len() {
            match &self.host_slabs[dt_idx] {
                Some(h) => Some(h),
                None => None,
            }
        } else {
            None
        };
        let src_g = if matches!(src_kind, TierKind::Gpu) {
            self.cuda.device_slab(src_tier)
        } else {
            None
        };
        let dst_g = if matches!(dst_kind, TierKind::Gpu) {
            self.cuda.device_slab(dst_tier)
        } else {
            None
        };
        if let Err(e) = self.cuda.enqueue_copy(
            stream_id,
            src_h,
            src_g,
            src_off as usize,
            dst_h,
            dst_g,
            dst_off as usize,
            src_range.byte_len as usize,
        ) {
            return Err(e);
        }
        let dst_slot = dst_mut.slot();
        let ghost dst_len: nat = if self.monitor.slots_spec().valid_slot_id(dst_slot) {
            self.monitor.slots_spec().slot_ref_spec(dst_slot).slot_len as nat
        } else {
            0
        };
        let (pin, wt) = match self.monitor.copy_slot_and_seal(
            src_pin,
            dst_mut,
            dst_key,
            src_range,
            dst_range,
            Some(tl),
            Ghost(Seq::new(dst_len, |_i: int| 0u8)),
        ) {
            Ok(p) => p,
            Err(e) => {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            },
        };
        self.mirror.set(dst_slot.0 as usize, STATE_SEALING);
        let ghost m_after_seal = self.monitor;
        proof {
            self.lemma_preserve_backends_monotone(old(self));
        }
        let fid = match self.cuda.record_fence_for_ticket(&mut self.monitor, stream_id, wt) {
            Ok(f) => f,
            Err(e) => {
                let ghost m_before_rel = self.monitor;
                let _ = self.monitor.release_pin(pin);
                proof {
                    self.cuda.lemma_preserve_monotone(&m_before_rel, &self.monitor);
                    self.nvme.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m_after_seal, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.lemma_wf_open();
                    lemma_pin_monotone_after_rollback(
                        &old(self).monitor,
                        &m_before_rel,
                        &self.monitor,
                        dst_slot,
                    );
                }
                return Err(e);
            },
        };
        let ghost m_after_fence = self.monitor;
        let _ = self.monitor.retain_fence(fid);
        proof {
            self.cuda.lemma_preserve_monotone(&m_after_fence, &self.monitor);
        }
        self.cuda.track_pending_seal(dst_slot, wt, fid);
        proof {
            self.nvme.lemma_preserve_monotone(&m_after_seal, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m_after_seal, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
            self.monitor.lemma_pin_shares_monotone_preserves_pin(&m_after_seal, &pin);
            lemma_pin_monotone_trans(&old(self).monitor, &m_after_seal, &self.monitor);
        }
        Ok((pin, Some(fid)))
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_slot_nvme(
        &mut self,
        src_pin: &PinTicket,
        dst_mut: MutTicket,
        dst_key: ScopedKey,
        is_write_to_nvme: bool,
        nvme_tier: TierId,
        host_tier: TierId,
        nvme_off: u64,
        host_off: u64,
        src_range: SubRange,
        dst_range: SubRange,
    ) -> (r: Result<(PinTicket, Option<FenceId>), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok((pin, _)) ==> final(self).valid_pin(&pin),
    {
        let ht_idx = host_tier.0 as usize;
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        if ht_idx >= self.host_slabs.len() || self.host_slabs[ht_idx].is_none() || host_off
            > usize::MAX as u64 {
            return Err(DriverError::InvalidArgument);
        }
        let ghost m0 = self.monitor;
        let tl = match self.nvme.ensure_ring(&mut self.monitor) {
            Ok(t) => t,
            Err(e) => {
                proof {
                    self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.lemma_wf_open();
                    lemma_pin_monotone_refl(&self.monitor);
                }
                return Err(e);
            },
        };
        let ghost m1 = self.monitor;
        proof {
            self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
        }
        let dst_slot = dst_mut.slot();
        let ghost dst_len: nat = if self.monitor.slots_spec().valid_slot_id(dst_slot) {
            self.monitor.slots_spec().slot_ref_spec(dst_slot).slot_len as nat
        } else {
            0
        };
        let (pin, wt) = match self.monitor.copy_slot_and_seal(
            src_pin,
            dst_mut,
            dst_key,
            src_range,
            dst_range,
            Some(tl),
            Ghost(Seq::new(dst_len, |_i: int| 0u8)),
        ) {
            Ok(p) => p,
            Err(e) => {
                proof {
                    self.cuda.lemma_preserve_monotone(&m1, &self.monitor);
                    self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m1, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.lemma_wf_open();
                    lemma_pin_monotone_refl(&m0);
                    lemma_pin_monotone_trans(&m0, &m1, &self.monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        let ghost m2 = self.monitor;
        let sub_res = match &self.host_slabs[ht_idx] {
            Some(hs) => self.nvme.submit_slot_copy(
                is_write_to_nvme,
                nvme_tier,
                nvme_off,
                hs,
                host_off as usize,
                src_range.byte_len,
                dst_slot,
                wt,
            ),
            None => Err(DriverError::InvalidArgument),
        };
        if let Err(e) = sub_res {
            let _ = self.monitor.release_pin(pin);
            proof {
                self.cuda.lemma_preserve_monotone(&m1, &self.monitor);
                self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
                self.rdma.lemma_preserve_monotone(&m1, &self.monitor);
                self.lemma_preserve_regions_locs_unchanged(old(self));
                self.lemma_wf_open();
                lemma_pin_monotone_after_rollback(&m1, &m2, &self.monitor, dst_slot);
            }
            return Err(e);
        }
        self.mirror.set(dst_slot.0 as usize, STATE_SEALING);
        proof {
            self.cuda.lemma_preserve_monotone(&m1, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m1, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&m0);
            lemma_pin_monotone_trans(&m0, &m1, &self.monitor);
            assert(self.monitor == m2);
        }
        Ok((pin, None))
    }

    /// Single-hop verified copy from a pinned `Published` slot into a `Mutable` slot,
    /// dispatching Host<->Host sync memcpy, Host/GPU `cuMemcpyAsync` + fence, or Host<->NVMe `io_uring`.
    pub fn copy_slot_async(
        &mut self,
        src_pin: &PinTicket,
        dst_mut: MutTicket,
        dst_key: ScopedKey,
        sub_range: Option<SubRange>,
        stream_opt: Option<StreamId>,
    ) -> (r: Result<(PinTicket, Option<FenceId>), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok((pin, _)) ==> final(self).valid_pin(&pin),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let (src_tier, src_kind, _, src_base, src_bytes) = match self.slot_offset_bytes(
            src_pin.slot(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (dst_tier, dst_kind, _, dst_base, dst_bytes) = match self.slot_offset_bytes(
            dst_mut.slot(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (src_range, dst_range) = match Self::resolve_copy_ranges(
            src_bytes,
            dst_bytes,
            sub_range,
        ) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let src_off = match src_base.checked_add(src_range.byte_offset) {
            Some(o) => o,
            None => return Err(DriverError::InvalidArgument),
        };
        let dst_off = dst_base;
        match (src_kind, dst_kind) {
            (TierKind::Dram, TierKind::Dram) => self.copy_slot_host_to_host(
                src_pin,
                dst_mut,
                dst_key,
                src_tier,
                dst_tier,
                src_off,
                dst_off,
                src_range,
                dst_range,
            ),
            (TierKind::Dram, TierKind::Gpu)
            | (TierKind::Gpu, TierKind::Dram)
            | (TierKind::Gpu, TierKind::Gpu) => match stream_opt {
                Some(sid) => self.copy_slot_cuda(
                    src_pin,
                    dst_mut,
                    dst_key,
                    src_tier,
                    src_kind,
                    dst_tier,
                    dst_kind,
                    src_off,
                    dst_off,
                    src_range,
                    dst_range,
                    sid,
                ),
                None => Err(DriverError::InvalidArgument),
            },
            (TierKind::Dram, TierKind::Nvme) => self.copy_slot_nvme(
                src_pin,
                dst_mut,
                dst_key,
                true,
                dst_tier,
                src_tier,
                dst_off,
                src_off,
                src_range,
                dst_range,
            ),
            (TierKind::Nvme, TierKind::Dram) => self.copy_slot_nvme(
                src_pin,
                dst_mut,
                dst_key,
                false,
                src_tier,
                dst_tier,
                src_off,
                dst_off,
                src_range,
                dst_range,
            ),
            _ => Err(DriverError::NotSupported),
        }
    }

    /// Lightweight `Mutable -> Mutable` scratch copy with zero catalog churn.
    pub fn copy_mut_to_mut_async(
        &mut self,
        src_mut: &MutTicket,
        dst_mut: &MutTicket,
        stream_opt: Option<StreamId>,
    ) -> (r: Result<Option<FenceId>, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let (src_tier, src_kind, _, src_base, src_bytes) = match self.slot_offset_bytes(
            src_mut.slot(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (dst_tier, dst_kind, _, dst_base, dst_bytes) = match self.slot_offset_bytes(
            dst_mut.slot(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if src_bytes != dst_bytes || src_bytes == 0 || src_base > usize::MAX as u64 || dst_base
            > usize::MAX as u64 || src_bytes > usize::MAX as u64 {
            return Err(DriverError::InvalidArgument);
        }
        let full = SubRange { byte_offset: 0, byte_len: src_bytes };
        match (src_kind, dst_kind) {
            (TierKind::Dram, TierKind::Dram) => {
                let st_idx = src_tier.0 as usize;
                let dt_idx = dst_tier.0 as usize;
                if st_idx >= self.host_slabs.len() || dt_idx >= self.host_slabs.len() {
                    return Err(DriverError::InvalidArgument);
                }
                if let Err(e) = self.monitor.submit_mut_to_mut_copy(
                    src_mut,
                    dst_mut,
                    full,
                    full,
                    None,
                ) {
                    proof {
                        self.lemma_preserve_backends_monotone(old(self));
                    }
                    return Err(map_monitor_err(e));
                }
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                match (&self.host_slabs[dt_idx], &self.host_slabs[st_idx]) {
                    (Some(dh), Some(sh)) => match dh.copy_slot_from(
                        dst_base as usize,
                        sh,
                        src_base as usize,
                        src_bytes as usize,
                    ) {
                        Ok(()) => Ok(None),
                        Err(e) => Err(e),
                    },
                    _ => Err(DriverError::InvalidArgument),
                }
            },
            (TierKind::Dram, TierKind::Gpu)
            | (TierKind::Gpu, TierKind::Dram)
            | (TierKind::Gpu, TierKind::Gpu) => {
                let sid = match stream_opt {
                    Some(s) => s,
                    None => return Err(DriverError::InvalidArgument),
                };
                let tl = match self.cuda.stream_timeline(sid) {
                    Ok(t) => t,
                    Err(e) => return Err(e),
                };
                let st_idx = src_tier.0 as usize;
                let dt_idx = dst_tier.0 as usize;
                let src_h = if matches!(src_kind, TierKind::Dram) && st_idx
                    < self.host_slabs.len() {
                    match &self.host_slabs[st_idx] {
                        Some(h) => Some(h),
                        None => None,
                    }
                } else {
                    None
                };
                let dst_h = if matches!(dst_kind, TierKind::Dram) && dt_idx
                    < self.host_slabs.len() {
                    match &self.host_slabs[dt_idx] {
                        Some(h) => Some(h),
                        None => None,
                    }
                } else {
                    None
                };
                let src_g = if matches!(src_kind, TierKind::Gpu) {
                    self.cuda.device_slab(src_tier)
                } else {
                    None
                };
                let dst_g = if matches!(dst_kind, TierKind::Gpu) {
                    self.cuda.device_slab(dst_tier)
                } else {
                    None
                };
                if let Err(e) = self.cuda.enqueue_copy(
                    sid,
                    src_h,
                    src_g,
                    src_base as usize,
                    dst_h,
                    dst_g,
                    dst_base as usize,
                    src_bytes as usize,
                ) {
                    return Err(e);
                }
                let wt = match self.monitor.submit_mut_to_mut_copy(
                    src_mut,
                    dst_mut,
                    full,
                    full,
                    Some(tl),
                ) {
                    Ok(k) => k,
                    Err(e) => {
                        proof {
                            self.lemma_preserve_backends_monotone(old(self));
                        }
                        return Err(map_monitor_err(e));
                    },
                };
                let ghost m1 = self.monitor;
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                let fid = match self.cuda.record_fence_for_ticket(&mut self.monitor, sid, wt) {
                    Ok(f) => f,
                    Err(e) => {
                        proof {
                            self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
                            self.rdma.lemma_preserve_monotone(&m1, &self.monitor);
                            self.lemma_preserve_regions_locs_unchanged(old(self));
                            self.lemma_wf_open();
                            lemma_pin_monotone_trans(&old(self).monitor, &m1, &self.monitor);
                        }
                        return Err(e);
                    },
                };
                proof {
                    self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m1, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.lemma_wf_open();
                    lemma_pin_monotone_trans(&old(self).monitor, &m1, &self.monitor);
                }
                Ok(Some(fid))
            },
            _ => Err(DriverError::NotSupported),
        }
    }

    /// Gather rows from an immutable `ReadOnlySlab` into a `Mutable` host DRAM slot.
    /// Returns `Ok(None)` for synchronous host-DRAM slabs or `Ok(Some(gather_id))` for async NVMe.
    pub fn gather_ro_slab_to_host(
        &mut self,
        slab_id: SlabId,
        row_ids: &[u32],
        dst_host_mut: &MutTicket,
    ) -> (r: Result<Option<u64>, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let (t_idx, dst_base, slot_bytes) = match self.host_slot_base(
            dst_host_mut.slot(),
            dst_host_mut.generation(),
            true,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let plan = match self.monitor.gather_slab_to_host_grant(slab_id, row_ids, slot_bytes) {
            Ok(p) => p,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let s_idx = slab_id.0 as usize;
        if s_idx >= self.ro_slab_host.len() {
            return Err(DriverError::InvalidArgument);
        }
        if let Some(host_ro) = &self.ro_slab_host[s_idx] {
            if plan.row_bytes > usize::MAX as u64 || host_ro.num_rows > usize::MAX as u64 {
                return Err(DriverError::InvalidArgument);
            }
            match &self.host_slabs[t_idx] {
                Some(dst_slab) => {
                    if let Err(e) = host_ro.slab.gather_rows_into(
                        plan.row_bytes as usize,
                        host_ro.num_rows as usize,
                        row_ids,
                        dst_slab,
                        dst_base,
                    ) {
                        return Err(e);
                    }
                },
                None => return Err(DriverError::InvalidArgument),
            }
            if let Err(e) = self.monitor.submit_mut_write(dst_host_mut, None) {
                proof {
                    self.lemma_preserve_backends_monotone(old(self));
                }
                return Err(map_monitor_err(e));
            }
            proof {
                self.lemma_preserve_backends_monotone(old(self));
            }
            return Ok(None);
        }
        let ghost m0 = self.monitor;
        let tl = match self.nvme.ensure_ring(&mut self.monitor) {
            Ok(t) => t,
            Err(e) => {
                proof {
                    self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
                    self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
                    self.lemma_preserve_regions_locs_unchanged(old(self));
                    self.lemma_wf_open();
                    lemma_pin_monotone_refl(&self.monitor);
                }
                return Err(e);
            },
        };
        let ghost m1 = self.monitor;
        if let Err(e) = self.monitor.submit_mut_write(dst_host_mut, Some(tl)) {
            proof {
                self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
                self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
                self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
                self.lemma_preserve_regions_locs_unchanged(old(self));
                self.lemma_wf_open();
                lemma_pin_monotone_refl(&m0);
                lemma_pin_monotone_trans(&m0, &m1, &self.monitor);
            }
            return Err(map_monitor_err(e));
        }
        proof {
            self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m1, &self.monitor);
            self.rdma.lemma_preserve_monotone(&m0, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&m0);
            lemma_pin_monotone_trans(&m0, &m1, &self.monitor);
        }
        let res = match &self.host_slabs[t_idx] {
            Some(dst_slab) => self.nvme.submit_ro_slab_gather(
                slab_id,
                plan.row_bytes,
                row_ids,
                dst_slab,
                dst_base,
            ),
            None => Err(DriverError::InvalidArgument),
        };
        proof {
            assert(self.nvme.well_formed(&self.monitor));
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&m0);
            lemma_pin_monotone_trans(&m0, &m1, &self.monitor);
        }
        res
    }

    fn slot_rdma_addr(&self, slot: SlotId, offset_in_slot: u64, byte_len: u64) -> (r: Result<
        (TierId, u64, bool, u32),
        DriverError,
    >)
        requires
            self.well_formed(),
    {
        let (tier, kind, dev, base, slot_bytes) = match self.slot_offset_bytes(slot) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let end = match offset_in_slot.checked_add(byte_len) {
            Some(e) if e <= slot_bytes => e,
            _ => return Err(DriverError::InvalidArgument),
        };
        let _ = end;
        let rel = match base.checked_add(offset_in_slot) {
            Some(o) if o <= usize::MAX as u64 && byte_len <= usize::MAX as u64 => o as usize,
            _ => return Err(DriverError::InvalidArgument),
        };
        match kind {
            TierKind::Dram => {
                let t_idx = tier.0 as usize;
                if t_idx >= self.host_slabs.len() {
                    return Err(DriverError::InvalidArgument);
                }
                match &self.host_slabs[t_idx] {
                    Some(h) => match h.offset_addr(rel, byte_len as usize) {
                        Ok(a) => Ok((tier, a, false, dev)),
                        Err(e) => Err(e),
                    },
                    None => Err(DriverError::InvalidArgument),
                }
            },
            TierKind::Gpu => match self.cuda.device_slab(tier) {
                Some(d) => match d.offset_addr(rel, byte_len as usize) {
                    Ok(a) => Ok((tier, a, true, dev)),
                    Err(e) => Err(e),
                },
                None => Err(DriverError::InvalidArgument),
            },
            TierKind::Nvme => Err(DriverError::NotSupported),
        }
    }

    /// Bind a Type-2B RDMA MW covering `sub_range` of a pinned slot for `peer_id`.
    pub fn grant_remote_read(
        &mut self,
        peer_id: NodeId,
        src_pin: &PinTicket,
        sub_range: SubRange,
    ) -> (r: Result<u64, DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let (tier, addr, _, _) = match self.slot_rdma_addr(
            src_pin.slot(),
            sub_range.byte_offset,
            sub_range.byte_len,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let ghost m0 = self.monitor;
        let res = self.rdma.grant_remote_read(
            &mut self.monitor,
            peer_id,
            src_pin,
            addr,
            tier,
            sub_range,
        );
        proof {
            self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m0, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
        }
        res
    }

    /// Initiate IBTA Option-A fenced unilateral revocation of an active remote grant.
    pub fn revoke_remote_grant_unilateral(&mut self, grant_tag: u64) -> (r: Result<(), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        let ghost m0 = self.monitor;
        proof {
            self.lemma_wf_open();
        }
        let res = self.rdma.revoke_remote_grant_unilateral(&mut self.monitor, grant_tag);
        proof {
            self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m0, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
        }
        res
    }

    /// Pull a remote slice via RDMA READ into a `Mutable` DRAM or GPU slot.
    pub fn pull_remote_slice_async(
        &mut self,
        peer_id: NodeId,
        grant_frame: GrantCapFrame,
        dst_mut: MutTicket,
        dst_key: ScopedKey,
        dst_offset: u64,
    ) -> (r: Result<(u64, PinTicket), DriverError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
            r matches Ok((_, pin)) ==> final(self).valid_pin(&pin),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let meta = match self.monitor.slot_meta(dst_mut.slot()) {
            Ok(m) => m,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if meta.state != STATE_MUTABLE || meta.generation != dst_mut.generation() {
            return Err(DriverError::Busy);
        }
        let (dst_tier, dst_addr, dst_is_gpu, dst_dev) = match self.slot_rdma_addr(
            dst_mut.slot(),
            0,
            grant_frame.range.byte_len,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let ghost m0 = self.monitor;
        let res = self.rdma.pull_remote_slice_async(
            &mut self.monitor,
            &mut self.mirror,
            peer_id,
            grant_frame,
            dst_mut,
            dst_key,
            dst_offset,
            dst_addr,
            dst_tier,
            dst_is_gpu,
            dst_dev,
        );
        proof {
            self.cuda.lemma_preserve_monotone(&m0, &self.monitor);
            self.nvme.lemma_preserve_monotone(&m0, &self.monitor);
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
        }
        res
    }

    /// Send a verified `wire_cap` control frame over a registered peer's non-blocking TCP channel.
    pub fn send_rdma_control(&mut self, peer_id: NodeId, frame: &CapWireFrame) -> (r: Result<
        bool,
        DriverError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).pin_shares_monotone(old(self)),
    {
        proof {
            self.lemma_wf_open();
            lemma_pin_monotone_refl(&self.monitor);
        }
        let res = self.rdma.send_control_frame(peer_id, frame);
        proof {
            assert(self.rdma.well_formed(&self.monitor));
            self.lemma_preserve_regions_locs_unchanged(old(self));
            self.lemma_wf_open();
        }
        res
    }
}

} // verus!
