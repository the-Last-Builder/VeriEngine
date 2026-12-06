//! Independent fenced free list and RAII handles for `PerSeq` recurrent slots.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

use vericache::{ComputeStreamId, ComputeSyncToken, PageLedger};

use super::types::{Denied, NULL_SLOT_ID, PoolConfig};

// ============================================================================
// Independent PerSeq Slot Free List (ComputeSyncToken-Fenced Reclamation)
// ============================================================================

struct SlotFreeListState {
    free_slots: BTreeSet<u32>,
    read_watermarks: BTreeMap<u32, BTreeMap<ComputeStreamId, u64>>,
    quarantined_slots: Vec<(u32, BTreeMap<ComputeStreamId, u64>)>,
}

pub(super) struct SlotFreeList {
    usable_slots: usize,
    state: Mutex<SlotFreeListState>,
}

impl SlotFreeList {
    pub(super) fn new(config: &PoolConfig) -> Self {
        let free_slots: BTreeSet<u32> = if config.has_per_seq {
            (1..config.total_slots).collect()
        } else {
            BTreeSet::new()
        };
        Self {
            usable_slots: config.usable_slots() as usize,
            state: Mutex::new(SlotFreeListState {
                free_slots,
                read_watermarks: BTreeMap::new(),
                quarantined_slots: Vec::new(),
            }),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, SlotFreeListState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        total_sequence_slots: usize,
        need_slot: bool,
        needed_pages: usize,
        free_pages: usize,
    ) -> Result<Option<OwnedSlot>, Denied> {
        let needed_slots = usize::from(need_slot);
        let required_total_slots = total_sequence_slots.max(needed_slots);
        if required_total_slots > self.usable_slots {
            return Err(Denied::ExceedsPool {
                requested_pages: needed_pages,
                total_pages: free_pages,
                needed_slots: required_total_slots,
                usable_slots: self.usable_slots,
            });
        }
        if !need_slot {
            return Ok(None);
        }
        let mut guard = self.lock_state();
        if guard.free_slots.is_empty() {
            return Err(Denied::Busy {
                needed_pages,
                free_pages,
                needed_slots: 1,
                free_slots: 0,
                quarantined_slots: guard.quarantined_slots.len(),
            });
        }
        let slot = guard.free_slots.pop_first().map(|slot_id| OwnedSlot {
            slot_id,
            free_list: Arc::clone(self),
            cancelled: false,
        });
        Ok(slot)
    }

    pub(super) fn record_read(&self, slot_id: u32, sync: ComputeSyncToken) {
        if slot_id == NULL_SLOT_ID || sync.is_none() {
            return;
        }
        let mut guard = self.lock_state();
        let entry = guard
            .read_watermarks
            .entry(slot_id)
            .or_default()
            .entry(sync.stream)
            .or_insert(0);
        if sync.sequence > *entry {
            *entry = sync.sequence;
        }
    }

    pub(super) fn release_slot(&self, slot_id: u32) {
        if slot_id == NULL_SLOT_ID {
            return;
        }
        let mut guard = self.lock_state();
        let marks = guard.read_watermarks.remove(&slot_id).unwrap_or_default();
        guard.quarantined_slots.push((slot_id, marks));
    }

    pub(super) fn cancel_unused_slot(&self, slot_id: u32) {
        if slot_id == NULL_SLOT_ID {
            return;
        }
        let mut guard = self.lock_state();
        guard.read_watermarks.remove(&slot_id);
        guard.free_slots.insert(slot_id);
    }

    pub(super) fn reap_retired(&self, ledger: &dyn PageLedger) -> usize {
        let mut guard = self.lock_state();
        let mut reclaimed = 0usize;
        let mut i = 0usize;
        while i < guard.quarantined_slots.len() {
            let marks = &mut guard.quarantined_slots[i].1;
            marks.retain(|&stream, &mut sequence| {
                !ledger.is_sync_retired(ComputeSyncToken { stream, sequence })
            });
            if marks.is_empty() {
                let (slot_id, _) = guard.quarantined_slots.swap_remove(i);
                guard.free_slots.insert(slot_id);
                reclaimed += 1;
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    pub(super) fn counts(&self) -> (usize, usize, usize) {
        let guard = self.lock_state();
        (
            self.usable_slots,
            guard.free_slots.len(),
            guard.quarantined_slots.len(),
        )
    }
}

/// RAII handle owning a physical per-sequence slot (`slot_id >= 1`).
pub struct OwnedSlot {
    slot_id: u32,
    free_list: Arc<SlotFreeList>,
    cancelled: bool,
}

impl fmt::Debug for OwnedSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedSlot")
            .field("slot_id", &self.slot_id)
            .finish()
    }
}

impl OwnedSlot {
    /// Physical slot identifier (guaranteed non-zero).
    pub fn slot_id(&self) -> u32 {
        self.slot_id
    }

    /// Records a compute-stream read/write fence watermark protecting this slot until retired.
    pub fn record_read(&self, sync: ComputeSyncToken) {
        self.free_list.record_read(self.slot_id, sync);
    }

    /// Returns a freshly allocated, never-used slot immediately to `free_slots` on atomic error.
    pub(super) fn cancel(mut self) {
        self.cancelled = true;
        self.free_list.cancel_unused_slot(self.slot_id);
    }
}

impl Drop for OwnedSlot {
    fn drop(&mut self) {
        if !self.cancelled {
            self.free_list.release_slot(self.slot_id);
        }
    }
}
