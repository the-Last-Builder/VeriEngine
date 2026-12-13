//! Shared driver-layer identifiers, poll reports, and error mappings.
use crate::sys::DriverError;
use vericache_kernel::monitor::SlotMonitor;
use vericache_kernel::rdma::wire_cap::{GrantCapFrame, RevokeFenceFrame};
use vericache_kernel::timeline::FenceId;
use vericache_kernel::types::{MonitorError, ScopedKey, SlotId, SlotState, TierId, VersionId};
use vstd::prelude::*;

verus! {

/// Opaque handle to a CUDA stream registered with `DriverGate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u32);

/// Snapshot entry describing one resident slot in a `(arena, tier)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentSlot {
    pub slot: SlotId,
    pub key: ScopedKey,
    pub tier: TierId,
    pub state: SlotState,
    pub version: VersionId,
    pub pinned: bool,
}

/// Completion record for one asynchronous RDMA pull (`(cookie_id, result)`).
pub type RdmaPullOutcome = (u64, Result<(SlotId, VersionId), DriverError>);

/// Summary of asynchronous completions observed during one non-blocking `DriverGate::poll`.
pub struct DriverPollReport {
    pub published_slots: Vec<(SlotId, VersionId)>,
    pub failed_slots: Vec<SlotId>,
    pub completed_gathers: Vec<(u64, Result<usize, DriverError>)>,
    pub retired_fences: Vec<FenceId>,
    pub completed_rdma_binds: Vec<u64>,
    pub completed_rdma_revokes: Vec<u64>,
    pub completed_rdma_pulls: Vec<RdmaPullOutcome>,
    pub inbound_grants: Vec<GrantCapFrame>,
    pub inbound_revokes: Vec<RevokeFenceFrame>,
}

impl DriverPollReport {
    pub fn empty() -> (r: Self)
        ensures
            r.published_slots@.len() == 0,
            r.failed_slots@.len() == 0,
            r.completed_gathers@.len() == 0,
            r.retired_fences@.len() == 0,
            r.completed_rdma_binds@.len() == 0,
            r.completed_rdma_revokes@.len() == 0,
            r.completed_rdma_pulls@.len() == 0,
            r.inbound_grants@.len() == 0,
            r.inbound_revokes@.len() == 0,
    {
        Self {
            published_slots: Vec::new(),
            failed_slots: Vec::new(),
            completed_gathers: Vec::new(),
            retired_fences: Vec::new(),
            completed_rdma_binds: Vec::new(),
            completed_rdma_revokes: Vec::new(),
            completed_rdma_pulls: Vec::new(),
            inbound_grants: Vec::new(),
            inbound_revokes: Vec::new(),
        }
    }
}

/// Total verified mapping from kernel `MonitorError` into driver-layer `DriverError`.
pub fn map_monitor_err(e: MonitorError) -> (r: DriverError) {
    match e {
        MonitorError::InvalidArgument
        | MonitorError::InvalidArena
        | MonitorError::InvalidTier
        | MonitorError::InvalidSlot
        | MonitorError::InvalidTimeline
        | MonitorError::InvalidTicket
        | MonitorError::InvalidFence
        | MonitorError::InvalidSlab
        | MonitorError::InvalidRange
        | MonitorError::InvalidGrant
        | MonitorError::TenantMismatch => DriverError::InvalidArgument,
        MonitorError::NotFound => DriverError::NotFound,
        MonitorError::AlreadyExists
        | MonitorError::CapacityExhausted
        | MonitorError::SlotInUse
        | MonitorError::SlotNotReclaimable
        | MonitorError::WouldConflict
        | MonitorError::SequenceExhausted
        | MonitorError::InvalidState => DriverError::Busy,
        MonitorError::WireDecodeError => DriverError::Protocol,
    }
}

pub(crate) proof fn lemma_pin_monotone_refl(m: &SlotMonitor)
    ensures
        m.pin_shares_monotone(m),
{
    broadcast use vstd::set::group_set_lemmas;

}

pub(crate) proof fn lemma_pin_monotone_trans(m0: &SlotMonitor, m1: &SlotMonitor, m2: &SlotMonitor)
    requires
        m1.pin_shares_monotone(m0),
        m2.pin_shares_monotone(m1),
    ensures
        m2.pin_shares_monotone(m0),
{
    broadcast use vstd::set::group_set_lemmas;

    assert forall|s: SlotId|
        m0.slots_spec().valid_slot_id(s) implies #[trigger] m2.slots_spec().slot_loc_spec(s)
        == m0.slots_spec().slot_loc_spec(s) && (m0.slots_spec().ghost_spec(
        s,
    ).active_pin_shares.len() > 0 ==> (m2.slots_spec().meta_spec(s).generation
        == m0.slots_spec().meta_spec(s).generation && m0.slots_spec().ghost_spec(
        s,
    ).active_pin_shares.subset_of(m2.slots_spec().ghost_spec(s).active_pin_shares))) by {
        assert(m1.slots_spec().slot_loc_spec(s) == m0.slots_spec().slot_loc_spec(s));
        assert(m2.slots_spec().slot_loc_spec(s) == m1.slots_spec().slot_loc_spec(s));
        if m0.slots_spec().ghost_spec(s).active_pin_shares.len() > 0 {
            let sh = m0.slots_spec().ghost_spec(s).active_pin_shares.choose();
            assert(m1.slots_spec().ghost_spec(s).active_pin_shares.contains(sh));
            assert(m1.slots_spec().ghost_spec(s).active_pin_shares.len() > 0);
        }
    }
}

pub(crate) proof fn lemma_pin_monotone_after_rollback(
    m0: &SlotMonitor,
    m1: &SlotMonitor,
    m2: &SlotMonitor,
    sid: SlotId,
)
    requires
        m1.pin_shares_monotone(m0),
        m2.identity_preserved(m1),
        m2.slots_locs_unchanged(m1),
        m2.slots_spec().unchanged_except(&m1.slots_spec(), sid),
        m0.slots_spec().valid_slot_id(sid) ==> m0.slots_spec().ghost_spec(
            sid,
        ).active_pin_shares.len() == 0,
    ensures
        m2.pin_shares_monotone(m0),
{
    broadcast use vstd::set::group_set_lemmas;

    assert forall|s: SlotId|
        m0.slots_spec().valid_slot_id(s) implies #[trigger] m2.slots_spec().slot_loc_spec(s)
        == m0.slots_spec().slot_loc_spec(s) && (m0.slots_spec().ghost_spec(
        s,
    ).active_pin_shares.len() > 0 ==> (m2.slots_spec().meta_spec(s).generation
        == m0.slots_spec().meta_spec(s).generation && m0.slots_spec().ghost_spec(
        s,
    ).active_pin_shares.subset_of(m2.slots_spec().ghost_spec(s).active_pin_shares))) by {
        assert(m1.slots_spec().slot_loc_spec(s) == m0.slots_spec().slot_loc_spec(s));
        assert(m2.slots_spec().slot_loc_spec(s) == m1.slots_spec().slot_loc_spec(s));
        if m0.slots_spec().ghost_spec(s).active_pin_shares.len() > 0 {
            assert(s != sid);
            assert(m2.slots_spec().meta_spec(s) == m1.slots_spec().meta_spec(s));
            assert(m2.slots_spec().ghost_spec(s) == m1.slots_spec().ghost_spec(s));
        }
    }
}

} // verus!
