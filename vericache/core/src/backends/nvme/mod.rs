use super::*;
#[cfg(verus_only)]
use foundation::tracked::Frontier;
use transfer::context::SyncContext;
use transfer::nvme::{
    self, IoUring, NvmeError, NvmeFile, NvmeSlice, DIRECT_IO_ALIGNMENT, MAX_IO_LEN,
};

mod poll;
#[cfg(verus_only)]
mod proofs;
mod stage;
mod stage_io;
#[cfg(verus_only)]
mod window_proofs;

#[cfg(verus_only)]
use proofs::*;
#[cfg(verus_only)]
use window_proofs::*;

#[cfg(verus_only)]
mod preserve;
#[cfg(verus_only)]
pub use preserve::*;

verus! {

pub fn nvme_error(e: NvmeError) -> (r: CoreError)
    ensures
        r == (CoreError::Backend { kind: BACKEND_NVME, code: e.0 }),
{
    CoreError::Backend { kind: BACKEND_NVME, code: e.0 }
}

/// Non-dropping NVMe completion progress counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeProgress {
    pub completed: usize,
    pub failed: usize,
}

impl NvmeProgress {
    pub fn empty() -> (r: Self)
        ensures
            r.completed == 0,
            r.failed == 0,
    {
        Self { completed: 0, failed: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmeOpKind {
    DramToNvme,
    NvmeToDram,
}

pub struct InFlightNvmeOp {
    pub kind: NvmeOpKind,
    pub hop: CopyHopHandle,
    pub ticket: Ticket,
    pub src_cap: Tracked<ShareCap>,
    pub dst_tok: Tracked<SlotToken>,
    pub copy: Ghost<ReplicaCopy>,
    pub aborted: bool,
}

/// Retention invariant for an in-flight NVMe copy hop. Unlike `ReplicaCopy::retained`,
/// destination-writer recency is proved at completion time via `TransferInstance::slot_writer_is_latest`
/// on `InFlightNvmeOp::dst_tok`, allowing arbitrary sibling RDMA/peer ledger merges while
/// NVMe `io_uring` operations are in flight.
pub open spec fn nvme_copy_retained(copy: ReplicaCopy, l: KnowledgeLedger, node: NodeId) -> bool {
    let d = copy.destination;
    let info = l.submitted.map()[copy.writer];
    &&& copy.before.valid(l.submitted.instance_id(), node)
    &&& copy.before.submitted.map().submap_of(l.submitted.map())
    &&& revoked_submap(copy.before.revoked, l.revoked)
    &&& copy.before.succeeded.dom().subset_of(l.succeeded.dom())
    &&& copy.before.citations(node).subset_of(l.citations(node))
    &&& replica_valid(copy.before, node, copy.source)
    &&& l.submitted.dom().contains(copy.writer)
    &&& source_slice_valid(copy.source, copy.source_slot)
    &&& d.well_formed() && copy.source_slot.sub_len == d.sub_len
    &&& info.access.reads.contains(copy.source_slot.loc) && info.access.writes.contains(d.loc)
    &&& effect_implies(info.effect, copy_effect(copy.source_slot, d))
    &&& info.preds.subset_of(copy.before.submitted.dom())
    &&& copy.before.citations(node).subset_of(info.preds)
}

impl InFlightNvmeOp {
    pub open(crate) spec fn valid(
        &self,
        core: &CacheCore,
        timeline: TimelineId,
        slot_idx: int,
    ) -> bool {
        let s = self.ticket.sequence();
        &&& self.ticket != Ticket::NONE
        &&& self.ticket.timeline_id() == timeline
        &&& (s % BITMAP_CAPACITY) as int == slot_idx
        &&& core.timelines_spec().issued(timeline, s)
        &&& core.timelines_spec().events_spec()@[(timeline, s)] == self.copy@.writer
        &&& self.hop.src_frame != self.hop.dst_frame
        &&& self.hop.src_frame.0 < core.frames_spec().metas_spec().len()
        &&& self.hop.dst_frame.0 < core.frames_spec().metas_spec().len()
        &&& self.hop.src_slot@ == core.frames_spec().frame(self.hop.src_frame).slot
        &&& self.hop.dst_slot@ == core.frames_spec().frame(self.hop.dst_frame).slot
        &&& self.hop.src_slot@.loc != self.hop.dst_slot@.loc
        &&& core.frames_spec().meta(self.hop.dst_frame).state == STATE_SEALING
        &&& !core.frames_spec().meta(self.hop.dst_frame).queued()
        &&& !core.frames_spec().meta(self.hop.dst_frame).overflow()
        &&& forall|j: int|
            0 <= j < 4 ==> #[trigger] core.frames_spec().meta(
                self.hop.dst_frame,
            ).inline_read_tickets[j] == Ticket::NONE
        &&& core.frames_spec().frame(self.hop.dst_frame).tier == self.hop.dst_tier
        &&& core.frames_spec().frame(self.hop.dst_frame).bound_key == Some(self.hop.key)
        &&& core.frames_spec().frame(self.hop.dst_frame).bound_version == Some(self.hop.version)
        &&& core.frames_spec().frame(self.hop.dst_frame).token is None
        &&& core.frames_spec().versions_spec()@.contains_key(self.hop.version)
        &&& core.frames_spec().versions_spec()@[self.hop.version] == self.hop.src_cert@.bytes
        &&& (self.hop.version.origin_node != core.node_id_spec() || self.hop.version.seq
            < core.next_version_seq_spec() || self.hop.version.seq >= core.version_seq_limit_spec())
        &&& self.hop.src_lease.frame_spec() == self.hop.src_frame
        &&& core.active_lease_matches(self.hop.src_lease)
        &&& core.active_leases_spec()[self.hop.src_lease.slot_spec() as int]->Some_0.internal
        &&& self.src_cap@.share()
            == core.active_leases_spec()[self.hop.src_lease.slot_spec() as int]->Some_0.share@
        &&& self.src_cap@.is_cooperative()
        &&& self.src_cap@.instance_id() == core.instance_id()
        &&& self.src_cap@.loc() == self.hop.src_slot@.loc
        &&& self.src_cap@.frontier().readers == ISet::empty().insert(self.copy@.writer)
        &&& slot_owned(
            self.dst_tok@,
            core.instance_id(),
            self.hop.dst_slot@.loc,
            Frontier { last_writer: Some(self.copy@.writer), readers: ISet::empty() },
        )
        &&& self.copy@.destination == self.hop.dst_slot@
        &&& self.copy@.source == self.hop.src_cert@
        &&& self.copy@.source_slot == self.hop.src_slot@
        &&& self.copy@.source.slot == self.copy@.source_slot
        &&& self.copy@.source.bytes.len() == self.copy@.destination.slot_len
        &&& self.copy@.source.bytes.len() == self.copy@.source_slot.sub_len
        &&& nvme_copy_retained(self.copy@, core.ledger_spec()@, core.node())
    }
}

/// Local NVMe storage backend owning an `O_DIRECT` `NvmeFile` slab (4KB aligned)
/// and an `io_uring` submission/completion ring.
pub struct NvmeBackend {
    pub(crate) core_id: Option<u64>,
    pub(crate) file: NvmeFile,
    pub(crate) ring: IoUring,
    pub(crate) arena: ArenaId,
    pub(crate) local_slot: u8,
    pub(crate) tier: TierId,
    pub(crate) timeline: TimelineId,
    pub(crate) first_frame: FrameId,
    pub(crate) num_frames: u32,
    pub(crate) bitmap: SlidingBitmap,
    pub(crate) in_flight_ops: [Option<PendingOperation>; BITMAP_SLOTS],
    pub(crate) pending_transfers: Vec<Option<InFlightNvmeOp>>,
}

#[verifier::opaque]
pub open spec fn nvme_pending_disjoint(pending_transfers: Seq<Option<InFlightNvmeOp>>) -> bool {
    &&& pending_transfers.len() == BITMAP_CAPACITY
    &&& forall|i: int, j: int|
        0 <= i < BITMAP_CAPACITY && 0 <= j < BITMAP_CAPACITY && i != j ==> match (#[trigger]
            pending_transfers[i],
            #[trigger] pending_transfers[j],
        ) {
            (Some(a), Some(b)) => a.hop.dst_frame != b.hop.dst_frame && a.hop.dst_slot@.loc
                != b.hop.dst_slot@.loc && a.hop.src_lease.slot_spec()
                != b.hop.src_lease.slot_spec(),
            _ => true,
        }
}

#[verifier::opaque]
pub open spec fn nvme_pending_valid(
    pending_transfers: Seq<Option<InFlightNvmeOp>>,
    in_flight_ops: [Option<PendingOperation>; BITMAP_SLOTS],
    ring: IoUring,
    core: &CacheCore,
    timeline: TimelineId,
) -> bool {
    &&& pending_transfers.len() == BITMAP_CAPACITY
    &&& nvme_pending_disjoint(pending_transfers)
    &&& forall|i: int|
        0 <= i < BITMAP_CAPACITY ==> (#[trigger] in_flight_ops[i]).is_some()
            == pending_transfers[i].is_some()
    &&& forall|i: int|
        0 <= i < BITMAP_CAPACITY ==> (#[trigger] pending_transfers[i] matches Some(op) ==> {
            &&& op.valid(core, timeline, i)
            &&& ring.pending().contains_key(op.ticket.sequence())
            &&& ring.pending()[op.ticket.sequence()].event == op.copy@.writer
        })
}

pub open spec fn ring_event_map(ring: IoUring) -> Map<u64, TransferEvent> {
    Map::new(ring.pending().dom(), |s: u64| ring.pending()[s].event)
}

#[verifier::opaque]
pub open(crate) spec fn nvme_window_wf(
    bitmap: SlidingBitmap,
    in_flight_ops: [Option<PendingOperation>; BITMAP_SLOTS],
    ring: IoUring,
    core: &CacheCore,
    timeline: TimelineId,
) -> bool {
    &&& bitmap.well_formed()
    &&& bitmap.observations(&core.timelines_spec(), timeline, core.node(), &core.ledger_spec()@)
    &&& window_matches(
        in_flight_ops,
        bitmap,
        &core.timelines_spec(),
        timeline,
        ring_event_map(ring),
    )
}

impl NvmeBackend {
    pub open(crate) spec fn arena_spec(&self) -> ArenaId {
        self.arena
    }

    pub open(crate) spec fn local_slot_spec(&self) -> u8 {
        self.local_slot
    }

    pub open(crate) spec fn first_frame_spec(&self) -> FrameId {
        self.first_frame
    }

    pub open(crate) spec fn num_frames_spec(&self) -> u32 {
        self.num_frames
    }

    pub open(crate) spec fn timeline_spec(&self) -> TimelineId {
        self.timeline
    }

    pub open(crate) spec fn tier_spec(&self) -> TierId {
        self.tier
    }

    pub open(crate) spec fn file_spec(&self) -> NvmeFile {
        self.file
    }

    pub open(crate) spec fn ring_spec(&self) -> IoUring {
        self.ring
    }

    pub open(crate) spec fn well_formed(&self, core: &CacheCore) -> bool {
        &&& self.file.well_formed()
        &&& self.file.instance_id() == core.instance_id()
        &&& self.file.node() == core.node()
        &&& self.file.num_slots() == self.num_frames as usize
        &&& self.file.slot_len() == core.frames_spec().tier_frame_size(self.tier) as u64
        &&& 0 < self.file.slot_len() <= MAX_IO_LEN
        &&& self.file.slot_len() % DIRECT_IO_ALIGNMENT == 0
        &&& self.ring.well_formed()
        &&& self.ring.instance_id() == core.instance_id()
        &&& self.ring.node() == core.node()
        &&& self.ring.source().source().is_io_uring()
        &&& self.tier.valid(core.tiers_spec().len())
        &&& core.tiers_spec()[self.tier.index() as int].kind == TierKind::LocalNvme
        &&& core.tiers_spec()[self.tier.index() as int].arena == self.arena
        &&& core.tiers_spec()[self.tier.index() as int].local_slot == self.local_slot
        &&& self.timeline < core.timelines_spec().count_spec()
        &&& core.timelines_spec().count_spec() <= MAX_TIMELINES
        &&& core.timelines_spec().kinds_spec()[self.timeline as int] == TimelineKind::IoUring
        &&& slab_bound_to_core(
            core,
            self.tier,
            self.first_frame,
            self.num_frames,
            self.file.space(),
        )
        &&& self.pending_transfers.len() == BITMAP_CAPACITY
        &&& nvme_window_wf(self.bitmap, self.in_flight_ops, self.ring, core, self.timeline)
        &&& nvme_pending_valid(
            self.pending_transfers@,
            self.in_flight_ops,
            self.ring,
            core,
            self.timeline,
        )
    }

    pub open(crate) spec fn owns(&self, frame: FrameId) -> bool {
        self.first_frame.0 <= frame.0 && frame.0 < self.first_frame.0 + self.num_frames
    }

    fn validate_init(
        core: &CacheCore,
        arena: ArenaId,
        local_slot: u8,
        num_frames: u32,
        ring_entries: u32,
        frame_size: usize,
        reserved_prefix_blocks: u32,
    ) -> (r: BackendResult<(usize, u64)>)
        requires
            core.well_formed(),
        ensures
            r matches Ok((count, slot_len)) ==> {
                &&& num_frames > 0 && ring_entries > 0
                &&& reserved_prefix_blocks < num_frames
                &&& (local_slot as usize) < MAX_ARENA_SLOTS
                &&& count == num_frames as usize
                &&& slot_len == frame_size as u64
                &&& 0 < slot_len <= MAX_IO_LEN
                &&& slot_len % DIRECT_IO_ALIGNMENT == 0
                &&& (count as nat) * (slot_len as nat) <= u64::MAX
                &&& core.tiers_spec().len() < MAX_TIERS
                &&& core.timelines_spec().count_spec() < MAX_TIMELINES
                &&& core.frames_spec().metas_spec().len() + count <= u32::MAX
                &&& core.tier_registration_allowed(
                    TierDescriptor {
                        id: TierId(0),
                        arena,
                        local_slot,
                        kind: TierKind::LocalNvme,
                        device_id: None,
                        host_accessible: false,
                        rdma_capable: false,
                    },
                    frame_size,
                    reserved_prefix_blocks,
                    num_frames,
                )
            },
    {
        hide(CacheCore::well_formed);
        proof {
            lemma_core_wf_facts(core);
        }
        if frame_size == 0 || num_frames == 0 || reserved_prefix_blocks >= num_frames || (
        local_slot as usize) >= MAX_ARENA_SLOTS || ring_entries == 0 || frame_size > MAX_IO_LEN || (
        frame_size as u64) % DIRECT_IO_ALIGNMENT != 0 {
            return Err(CoreError::InvalidArgument);
        }
        let count = num_frames as usize;
        let slot_len = frame_size as u64;
        if (count as u64) > u64::MAX / slot_len {
            return Err(CoreError::InvalidArgument);
        }
        if core.tier_count() >= MAX_TIERS || core.timeline_count() >= MAX_TIMELINES || count > (
        u32::MAX as usize) - core.frame_count() {
            return Err(CoreError::CapacityExhausted);
        }
        let tier_count = core.tier_count();
        let mut i: usize = 0;
        while i < tier_count
            invariant
                core.well_formed(),
                tier_count == core.tiers_spec().len(),
                0 <= i <= tier_count,
                forall|j: int|
                    0 <= j < i ==> (#[trigger]
                        core.tiers_spec()[j].arena,
                        core.tiers_spec()[j].local_slot,
                    ) != (arena, local_slot) && (core.tiers_spec()[j].arena == arena
                        ==> core.frames_spec().tier_frame_sizes_spec()[j] == frame_size),
            decreases tier_count - i,
        {
            let tid = TierId(i as u16);
            proof {
                lemma_core_wf_facts(core);
                assert(i < MAX_TIERS);
                assert(tid.index() == i);
                assert(core.catalog_spec().tier_slot_spec(i as int) == (
                    core.tiers_spec()[i as int].arena,
                    core.tiers_spec()[i as int].local_slot,
                ));
            }
            let (existing_arena, existing_slot) = core.catalog().tier_slot(tid);
            if existing_arena.0 == arena.0 && existing_slot == local_slot {
                return Err(CoreError::InvalidArgument);
            }
            if existing_arena.0 == arena.0 {
                let existing_size = core.registered_tier_frame_size(tid);
                if existing_size != frame_size {
                    return Err(CoreError::InvalidArgument);
                }
            }
            proof {
                assert(core.frames_spec().tier_frame_size(tid)
                    == core.frames_spec().tier_frame_sizes_spec()[i as int]);
            }
            i += 1;
        }
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(u64::MAX as int, slot_len as int);
            vstd::arithmetic::mul::lemma_mul_inequality(
                count as int,
                (u64::MAX / slot_len) as int,
                slot_len as int,
            );
            assert((count as nat) * (slot_len as nat) <= u64::MAX);
        }
        Ok((count, slot_len))
    }

    fn finish_init(
        core: &mut CacheCore,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&AllocSource>,
        file: NvmeFile,
        ring: IoUring,
        Tracked(tokens): Tracked<Map<usize, SlotToken>>,
        Ghost(before_alloc): Ghost<AllocSource>,
        arena: ArenaId,
        local_slot: u8,
        frame_size: usize,
        num_frames: u32,
        reserved_prefix_blocks: u32,
    ) -> (r: Self)
        requires
            old(core).well_formed(),
            instance.id() == old(core).instance_id(),
            before_alloc.well_formed(),
            before_alloc.id() == old(core).instance_id(),
            before_alloc.node() == old(core).node(),
            alloc_fresh_for_core(before_alloc, old(core)),
            alloc.well_formed(),
            alloc.id() == old(core).instance_id(),
            alloc.node() == old(core).node(),
            alloc.names() == before_alloc.names().tail(),
            !alloc.names().contains(before_alloc.next_alloc_id()),
            file.well_formed(),
            file.instance_id() == old(core).instance_id(),
            file.node() == old(core).node(),
            file.space().alloc_id() == before_alloc.next_alloc_id(),
            file.num_slots() == num_frames as usize,
            file.slot_len() == frame_size as u64,
            0 < file.slot_len() <= MAX_IO_LEN,
            file.slot_len() % DIRECT_IO_ALIGNMENT == 0,
            alloc.allocated_slab(before_alloc, file.space(), num_frames as usize, tokens),
            ring.well_formed(),
            ring.instance_id() == old(core).instance_id(),
            ring.node() == old(core).node(),
            ring.source().source().is_io_uring(),
            ring.pending() == Map::empty(),
            old(core).timelines_spec().count_spec() < MAX_TIMELINES,
            old(core).tier_registration_allowed(
                TierDescriptor {
                    id: TierId(0),
                    arena,
                    local_slot,
                    kind: TierKind::LocalNvme,
                    device_id: None,
                    host_accessible: false,
                    rdma_capable: false,
                },
                frame_size,
                reserved_prefix_blocks,
                num_frames,
            ),
        ensures
            final(core).well_formed(),
            alloc_fresh_for_core(*alloc, final(core)),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).ledger_spec() == old(core).ledger_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).spec_spec()@.catalog == old(core).spec_spec()@.catalog,
            final(core).spec_spec()@.versions == old(core).spec_spec()@.versions,
            final(core).spec_spec()@.frame_size == old(core).spec_spec()@.frame_size,
            final(core).spec_spec()@.arena_frame_sizes == old(
                core,
            ).spec_spec()@.arena_frame_sizes.insert(arena, frame_size),
            r.well_formed(final(core)),
            r.arena == arena,
            r.local_slot == local_slot,
            r.num_frames == num_frames,
            r.tier == TierId(old(core).tiers_spec().len() as u16),
            r.first_frame.0 == old(core).frames_spec().metas_spec().len(),
            r.timeline == old(core).timelines_spec().count_spec(),
            final(core).frames_spec().tier_frame_size(r.tier) == frame_size,
            forall|k: int|
                0 <= k < r.pending_transfers_spec().len() ==> (
                #[trigger] r.pending_transfers_spec()[k]).is_none(),
            crate::backends::device::core_tier_append(old(core), final(core)),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let count = num_frames as usize;
        let ghost slots;
        proof {
            slots =
            lemma_allocated_slab_disjoint_with_size(
                before_alloc,
                *alloc,
                core,
                file.space(),
                count,
                frame_size,
                tokens,
            );
        }
        let timeline = core.register_timeline(TimelineKind::IoUring).unwrap();
        let ghost after_tl = *core;
        let desc = TierDescriptor {
            id: TierId(0),
            arena,
            local_slot,
            kind: TierKind::LocalNvme,
            device_id: None,
            host_accessible: false,
            rdma_capable: false,
        };
        let (tier, first_frame) = core.register_tier_with_reserved(
            desc,
            frame_size,
            reserved_prefix_blocks,
            Ghost(slots),
            num_frames,
            Tracked(tokens),
        ).unwrap();
        let bitmap = SlidingBitmap::new();
        let in_flight_ops: [Option<PendingOperation>; BITMAP_SLOTS] = [None;BITMAP_SLOTS];
        let mut pending_transfers: Vec<Option<InFlightNvmeOp>> = Vec::with_capacity(BITMAP_SLOTS);
        let mut i: usize = 0;
        while i < BITMAP_SLOTS
            invariant
                i <= BITMAP_SLOTS,
                pending_transfers.len() == i,
                forall|k: int| 0 <= k < i ==> (#[trigger] pending_transfers[k]).is_none(),
            decreases BITMAP_SLOTS - i,
        {
            pending_transfers.push(None);
            i += 1;
        }
        proof {
            lemma_core_wf_facts(&after_tl);
            lemma_core_wf_facts(core);
            assert(after_tl.tiers_spec() == old(core).tiers_spec());
            assert(after_tl.catalog_spec() == old(core).catalog_spec());
            assert(after_tl.frames_spec().tier_frame_sizes_spec().len()
                == after_tl.tiers_spec().len()) by {
                reveal(FrameTable::shape);
            }
            assert forall|i: int| 0 <= i < old(core).tiers_spec().len() implies (
            #[trigger] core.tiers_spec()[i]) == old(core).tiers_spec()[i] by {
                assert(core.tiers_spec()[i] == after_tl.tiers_spec()[i]);
            }
            assert forall|i: int| 0 <= i < old(core).tiers_spec().len() implies (
            #[trigger] core.catalog_spec().tier_slots_spec()[i]) == old(
                core,
            ).catalog_spec().tier_slots_spec()[i] by {
                assert(core.catalog_spec().tier_slot_spec(i) == (
                    core.tiers_spec()[i].arena,
                    core.tiers_spec()[i].local_slot,
                ));
                assert(old(core).catalog_spec().tier_slot_spec(i) == (
                    old(core).tiers_spec()[i].arena,
                    old(core).tiers_spec()[i].local_slot,
                ));
            }
            assert forall|j: nat|
                old(core).frames_spec().metas_spec().len() <= j
                    < core.frames_spec().metas_spec().len() implies (
            #[trigger] core.frames_spec().ghosts_spec()@[j]).tier.index() >= old(
                core,
            ).tiers_spec().len() by {
                let k = (j - first_frame.0) as int;
                assert(core.frames_spec().frame(FrameId((first_frame.0 + k) as u32)).tier == tier);
            }
            lemma_after_register_tier(
                before_alloc,
                *alloc,
                &after_tl,
                core,
                tier,
                first_frame,
                num_frames,
                file.space(),
                slots,
            );
            lemma_nvme_init_state(bitmap, in_flight_ops, pending_transfers@, ring, core, timeline);
        }
        Self {
            core_id: core.runtime_id(),
            file,
            ring,
            arena,
            local_slot,
            tier,
            timeline,
            first_frame,
            num_frames,
            bitmap,
            in_flight_ops,
            pending_transfers,
        }
    }

    /// Create an `O_DIRECT` temporary NVMe slab file using the node default `frame_size`,
    /// initialize its `io_uring`, and register its `TierKind::LocalNvme` tier and
    /// `TimelineKind::IoUring` timeline in `core`.
    pub fn new(
        core: &mut CacheCore,
        host_ctx: &SyncContext,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(ring_source): Tracked<EventSourceToken>,
        dir: &str,
        num_frames: u32,
        ring_entries: u32,
    ) -> (r: BackendResult<Self>)
        requires
            old(core).well_formed(),
            instance.id() == old(core).instance_id(),
            host_ctx.ready(old(core).instance_id(), old(core).node()),
            old(alloc).well_formed(),
            old(alloc).id() == old(core).instance_id(),
            old(alloc).node() == old(core).node(),
            alloc_fresh_for_core(*old(alloc), old(core)),
            ring_source.well_formed(),
            ring_source.id() == old(core).instance_id(),
            ring_source.node() == old(core).node(),
            ring_source.source().is_io_uring(),
        ensures
            final(core).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), final(core)),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).ledger_spec() == old(core).ledger_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).spec_spec()@.catalog == old(core).spec_spec()@.catalog,
            final(core).spec_spec()@.versions == old(core).spec_spec()@.versions,
            final(core).spec_spec()@.frame_size == old(core).spec_spec()@.frame_size,
            match r {
                Err(_) => *final(core) == *old(core) && *final(alloc) == *old(alloc),
                Ok(b) => {
                    &&& b.well_formed(final(core))
                    &&& b.arena_spec() == ArenaId::DEFAULT
                    &&& b.local_slot_spec() == 2
                    &&& b.num_frames_spec() == num_frames
                    &&& b.tier_spec() == TierId(old(core).tiers_spec().len() as u16)
                    &&& b.first_frame_spec().0 == old(core).frames_spec().metas_spec().len()
                    &&& b.timeline_spec() == old(core).timelines_spec().count_spec()
                    &&& final(core).frames_spec().tier_frame_size(b.tier_spec()) == old(
                        core,
                    ).frames_spec().frame_size_spec()
                    &&& final(core).spec_spec()@.arena_frame_sizes == old(
                        core,
                    ).spec_spec()@.arena_frame_sizes.insert(
                        ArenaId::DEFAULT,
                        old(core).frames_spec().frame_size_spec(),
                    )
                },
            },
    {
        let frame_size = core.frame_size();
        Self::new_in_arena(
            core,
            host_ctx,
            Tracked(instance),
            Tracked(alloc),
            Tracked(ring_source),
            ArenaId::DEFAULT,
            2,
            dir,
            num_frames,
            ring_entries,
            frame_size,
            0,
        )
    }

    /// Create an `O_DIRECT` temporary NVMe slab file with an explicit per-tier
    /// `frame_size`, initialize its `io_uring`, and register its tier in `core`.
    pub fn new_with_frame_size(
        core: &mut CacheCore,
        host_ctx: &SyncContext,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(ring_source): Tracked<EventSourceToken>,
        dir: &str,
        num_frames: u32,
        ring_entries: u32,
        frame_size: usize,
    ) -> (r: BackendResult<Self>)
        requires
            old(core).well_formed(),
            instance.id() == old(core).instance_id(),
            host_ctx.ready(old(core).instance_id(), old(core).node()),
            old(alloc).well_formed(),
            old(alloc).id() == old(core).instance_id(),
            old(alloc).node() == old(core).node(),
            alloc_fresh_for_core(*old(alloc), old(core)),
            ring_source.well_formed(),
            ring_source.id() == old(core).instance_id(),
            ring_source.node() == old(core).node(),
            ring_source.source().is_io_uring(),
        ensures
            final(core).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), final(core)),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).ledger_spec() == old(core).ledger_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).spec_spec()@.catalog == old(core).spec_spec()@.catalog,
            final(core).spec_spec()@.versions == old(core).spec_spec()@.versions,
            final(core).spec_spec()@.frame_size == old(core).spec_spec()@.frame_size,
            match r {
                Err(_) => *final(core) == *old(core) && *final(alloc) == *old(alloc),
                Ok(b) => {
                    &&& b.well_formed(final(core))
                    &&& b.arena_spec() == ArenaId::DEFAULT
                    &&& b.local_slot_spec() == 2
                    &&& b.num_frames_spec() == num_frames
                    &&& b.tier_spec() == TierId(old(core).tiers_spec().len() as u16)
                    &&& b.first_frame_spec().0 == old(core).frames_spec().metas_spec().len()
                    &&& b.timeline_spec() == old(core).timelines_spec().count_spec()
                    &&& final(core).frames_spec().tier_frame_size(b.tier_spec()) == frame_size
                    &&& final(core).spec_spec()@.arena_frame_sizes == old(
                        core,
                    ).spec_spec()@.arena_frame_sizes.insert(ArenaId::DEFAULT, frame_size)
                },
            },
    {
        Self::new_in_arena(
            core,
            host_ctx,
            Tracked(instance),
            Tracked(alloc),
            Tracked(ring_source),
            ArenaId::DEFAULT,
            2,
            dir,
            num_frames,
            ring_entries,
            frame_size,
            0,
        )
    }

    /// Create an `O_DIRECT` temporary NVMe slab file in `(arena, local_slot)` with
    /// explicit `frame_size` and `reserved_prefix_blocks`.
    pub fn new_in_arena(
        core: &mut CacheCore,
        host_ctx: &SyncContext,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(ring_source): Tracked<EventSourceToken>,
        arena: ArenaId,
        local_slot: u8,
        dir: &str,
        num_frames: u32,
        ring_entries: u32,
        frame_size: usize,
        reserved_prefix_blocks: u32,
    ) -> (r: BackendResult<Self>)
        requires
            old(core).well_formed(),
            instance.id() == old(core).instance_id(),
            host_ctx.ready(old(core).instance_id(), old(core).node()),
            old(alloc).well_formed(),
            old(alloc).id() == old(core).instance_id(),
            old(alloc).node() == old(core).node(),
            alloc_fresh_for_core(*old(alloc), old(core)),
            ring_source.well_formed(),
            ring_source.id() == old(core).instance_id(),
            ring_source.node() == old(core).node(),
            ring_source.source().is_io_uring(),
        ensures
            final(core).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), final(core)),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).ledger_spec() == old(core).ledger_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).spec_spec()@.catalog == old(core).spec_spec()@.catalog,
            final(core).spec_spec()@.versions == old(core).spec_spec()@.versions,
            final(core).spec_spec()@.frame_size == old(core).spec_spec()@.frame_size,
            match r {
                Err(_) => *final(core) == *old(core) && *final(alloc) == *old(alloc),
                Ok(b) => {
                    &&& b.well_formed(final(core))
                    &&& b.arena_spec() == arena
                    &&& b.local_slot_spec() == local_slot
                    &&& b.num_frames_spec() == num_frames
                    &&& b.tier_spec() == TierId(old(core).tiers_spec().len() as u16)
                    &&& b.first_frame_spec().0 == old(core).frames_spec().metas_spec().len()
                    &&& b.timeline_spec() == old(core).timelines_spec().count_spec()
                    &&& final(core).frames_spec().tier_frame_size(b.tier_spec()) == frame_size
                    &&& final(core).spec_spec()@.arena_frame_sizes == old(
                        core,
                    ).spec_spec()@.arena_frame_sizes.insert(arena, frame_size)
                    &&& crate::backends::device::core_tier_append(old(core), final(core))
                },
            },
    {
        hide(CacheCore::well_formed);
        let (count, slot_len) = Self::validate_init(
            core,
            arena,
            local_slot,
            num_frames,
            ring_entries,
            frame_size,
            reserved_prefix_blocks,
        )?;
        let ring = match IoUring::new(Tracked(ring_source), ring_entries) {
            Ok(ring) => ring,
            Err((e, _)) => return Err(nvme_error(e)),
        };
        let ghost before_alloc = *alloc;
        let (file, Tracked(tokens)) = match NvmeFile::create_temp_slab(
            host_ctx,
            Tracked(instance),
            Tracked(alloc),
            dir,
            count,
            slot_len,
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = ring.destroy();
                return Err(nvme_error(e));
            },
        };
        Ok(
            Self::finish_init(
                core,
                Tracked(instance),
                Tracked(alloc),
                file,
                ring,
                Tracked(tokens),
                Ghost(before_alloc),
                arena,
                local_slot,
                frame_size,
                num_frames,
                reserved_prefix_blocks,
            ),
        )
    }

    /// Open or create an `O_DIRECT` NVMe slab file at an explicit filesystem `path`
    /// with per-tier `frame_size`, initialize its `io_uring`, and register its tier in `core`.
    pub fn new_with_path(
        core: &mut CacheCore,
        host_ctx: &SyncContext,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(ring_source): Tracked<EventSourceToken>,
        path: &str,
        num_frames: u32,
        ring_entries: u32,
        create_if_missing: bool,
        frame_size: usize,
    ) -> (r: BackendResult<Self>)
        requires
            old(core).well_formed(),
            instance.id() == old(core).instance_id(),
            host_ctx.ready(old(core).instance_id(), old(core).node()),
            old(alloc).well_formed(),
            old(alloc).id() == old(core).instance_id(),
            old(alloc).node() == old(core).node(),
            alloc_fresh_for_core(*old(alloc), old(core)),
            ring_source.well_formed(),
            ring_source.id() == old(core).instance_id(),
            ring_source.node() == old(core).node(),
            ring_source.source().is_io_uring(),
        ensures
            final(core).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), final(core)),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).ledger_spec() == old(core).ledger_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).spec_spec()@.catalog == old(core).spec_spec()@.catalog,
            final(core).spec_spec()@.versions == old(core).spec_spec()@.versions,
            final(core).spec_spec()@.frame_size == old(core).spec_spec()@.frame_size,
            match r {
                Err(_) => *final(core) == *old(core) && *final(alloc) == *old(alloc),
                Ok(b) => {
                    &&& b.well_formed(final(core))
                    &&& b.arena_spec() == ArenaId::DEFAULT
                    &&& b.local_slot_spec() == 2
                    &&& b.num_frames_spec() == num_frames
                    &&& b.tier_spec() == TierId(old(core).tiers_spec().len() as u16)
                    &&& b.first_frame_spec().0 == old(core).frames_spec().metas_spec().len()
                    &&& b.timeline_spec() == old(core).timelines_spec().count_spec()
                    &&& final(core).frames_spec().tier_frame_size(b.tier_spec()) == frame_size
                    &&& final(core).spec_spec()@.arena_frame_sizes == old(
                        core,
                    ).spec_spec()@.arena_frame_sizes.insert(ArenaId::DEFAULT, frame_size)
                },
            },
    {
        Self::new_with_slab(
            core,
            host_ctx,
            Tracked(instance),
            Tracked(alloc),
            Tracked(ring_source),
            ArenaId::DEFAULT,
            2,
            path,
            0,
            num_frames,
            ring_entries,
            create_if_missing,
            frame_size,
            0,
        )
    }

    /// Open or create an `O_DIRECT` NVMe slab file or block device range at
    /// `base_offset` inside `(arena, local_slot)` with explicit `frame_size` and
    /// `reserved_prefix_blocks`, owning a dedicated `IoUring`.
    pub fn new_with_slab(
        core: &mut CacheCore,
        host_ctx: &SyncContext,
        Tracked(instance): Tracked<&TransferInstance>,
        Tracked(alloc): Tracked<&mut AllocSource>,
        Tracked(ring_source): Tracked<EventSourceToken>,
        arena: ArenaId,
        local_slot: u8,
        path: &str,
        base_offset: u64,
        num_frames: u32,
        ring_entries: u32,
        create_if_missing: bool,
        frame_size: usize,
        reserved_prefix_blocks: u32,
    ) -> (r: BackendResult<Self>)
        requires
            old(core).well_formed(),
            instance.id() == old(core).instance_id(),
            host_ctx.ready(old(core).instance_id(), old(core).node()),
            old(alloc).well_formed(),
            old(alloc).id() == old(core).instance_id(),
            old(alloc).node() == old(core).node(),
            alloc_fresh_for_core(*old(alloc), old(core)),
            ring_source.well_formed(),
            ring_source.id() == old(core).instance_id(),
            ring_source.node() == old(core).node(),
            ring_source.source().is_io_uring(),
        ensures
            final(core).well_formed(),
            final(alloc).well_formed(),
            final(alloc).id() == old(alloc).id(),
            final(alloc).node() == old(alloc).node(),
            alloc_fresh_for_core(*final(alloc), final(core)),
            final(core).node_id_spec() == old(core).node_id_spec(),
            final(core).ledger_spec() == old(core).ledger_spec(),
            final(core).version_registry_spec() == old(core).version_registry_spec(),
            final(core).spec_spec()@.catalog == old(core).spec_spec()@.catalog,
            final(core).spec_spec()@.versions == old(core).spec_spec()@.versions,
            final(core).spec_spec()@.frame_size == old(core).spec_spec()@.frame_size,
            match r {
                Err(_) => *final(core) == *old(core) && *final(alloc) == *old(alloc),
                Ok(b) => {
                    &&& b.well_formed(final(core))
                    &&& b.arena_spec() == arena
                    &&& b.local_slot_spec() == local_slot
                    &&& b.num_frames_spec() == num_frames
                    &&& b.tier_spec() == TierId(old(core).tiers_spec().len() as u16)
                    &&& b.first_frame_spec().0 == old(core).frames_spec().metas_spec().len()
                    &&& b.timeline_spec() == old(core).timelines_spec().count_spec()
                    &&& final(core).frames_spec().tier_frame_size(b.tier_spec()) == frame_size
                    &&& final(core).spec_spec()@.arena_frame_sizes == old(
                        core,
                    ).spec_spec()@.arena_frame_sizes.insert(arena, frame_size)
                    &&& forall|k: int|
                        0 <= k < b.pending_transfers_spec().len() ==> (
                        #[trigger] b.pending_transfers_spec()[k]).is_none()
                    &&& crate::backends::device::core_tier_append(old(core), final(core))
                },
            },
    {
        hide(CacheCore::well_formed);
        let (count, slot_len) = Self::validate_init(
            core,
            arena,
            local_slot,
            num_frames,
            ring_entries,
            frame_size,
            reserved_prefix_blocks,
        )?;
        let total = (count as u64) * slot_len;
        if base_offset % DIRECT_IO_ALIGNMENT != 0 || base_offset > u64::MAX - total {
            return Err(CoreError::InvalidArgument);
        }
        let ring = match IoUring::new(Tracked(ring_source), ring_entries) {
            Ok(ring) => ring,
            Err((e, _)) => return Err(nvme_error(e)),
        };
        let ghost before_alloc = *alloc;
        let (file, Tracked(tokens)) = match NvmeFile::open_path_or_block_device_slab(
            host_ctx,
            Tracked(instance),
            Tracked(alloc),
            path,
            base_offset,
            count,
            slot_len,
            create_if_missing,
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = ring.destroy();
                return Err(nvme_error(e));
            },
        };
        Ok(
            Self::finish_init(
                core,
                Tracked(instance),
                Tracked(alloc),
                file,
                ring,
                Tracked(tokens),
                Ghost(before_alloc),
                arena,
                local_slot,
                frame_size,
                num_frames,
                reserved_prefix_blocks,
            ),
        )
    }

    pub fn arena_id(&self) -> (a: ArenaId)
        ensures
            a == self.arena_spec(),
    {
        self.arena
    }

    pub fn local_slot(&self) -> (s: u8)
        ensures
            s == self.local_slot_spec(),
    {
        self.local_slot
    }

    pub fn base_offset(&self) -> (o: u64)
        requires
            self.file_spec().well_formed(),
        ensures
            o == self.file_spec().base_offset_spec(),
    {
        self.file.base_offset()
    }

    proof fn lemma_abort_op_valid(
        bop: InFlightNvmeOp,
        aop: InFlightNvmeOp,
        core: &CacheCore,
        timeline: TimelineId,
        idx: int,
    )
        requires
            bop.valid(core, timeline, idx),
            aop == (InFlightNvmeOp { aborted: aop.aborted, ..bop }),
        ensures
            aop.valid(core, timeline, idx),
    {
        hide(CacheCore::well_formed);
        hide(nvme_copy_retained);
        hide(slot_owned);
        hide(replica_valid);
        hide(complete_receipts);
    }

    proof fn lemma_abort_slot_preserves_disjoint(
        before_vec: Seq<Option<InFlightNvmeOp>>,
        after_vec: Seq<Option<InFlightNvmeOp>>,
        idx: int,
    )
        requires
            before_vec.len() == BITMAP_CAPACITY,
            after_vec.len() == BITMAP_CAPACITY,
            0 <= idx < BITMAP_CAPACITY,
            nvme_pending_disjoint(before_vec),
            forall|i: int| 0 <= i < BITMAP_CAPACITY && i != idx ==> after_vec[i] == before_vec[i],
            before_vec[idx] matches Some(bop) && after_vec[idx] matches Some(aop) && aop.hop
                == bop.hop,
        ensures
            nvme_pending_disjoint(after_vec),
    {
        reveal(nvme_pending_disjoint);
        assert forall|i: int, j: int|
            0 <= i < BITMAP_CAPACITY && 0 <= j < BITMAP_CAPACITY && i != j implies match (
        #[trigger] after_vec[i], #[trigger] after_vec[j]) {
            (Some(a), Some(b)) => a.hop.dst_frame != b.hop.dst_frame && a.hop.dst_slot@.loc
                != b.hop.dst_slot@.loc && a.hop.src_lease.slot_spec()
                != b.hop.src_lease.slot_spec(),
            _ => true,
        } by {
            if let (Some(a), Some(b)) = (after_vec[i], after_vec[j]) {
                assert(before_vec[i] is Some && before_vec[j] is Some);
                let ba = before_vec[i]->Some_0;
                let bb = before_vec[j]->Some_0;
                assert(a.hop == ba.hop && b.hop == bb.hop);
            }
        }
    }

    proof fn lemma_abort_slot_preserves_pending(
        before_vec: Seq<Option<InFlightNvmeOp>>,
        after_vec: Seq<Option<InFlightNvmeOp>>,
        in_flight_ops: [Option<PendingOperation>; BITMAP_SLOTS],
        ring: nvme::IoUring,
        core: &CacheCore,
        timeline: TimelineId,
        idx: int,
    )
        requires
            before_vec.len() == BITMAP_CAPACITY,
            after_vec.len() == BITMAP_CAPACITY,
            0 <= idx < BITMAP_CAPACITY,
            nvme_pending_valid(before_vec, in_flight_ops, ring, core, timeline),
            forall|i: int| 0 <= i < BITMAP_CAPACITY && i != idx ==> after_vec[i] == before_vec[i],
            before_vec[idx] matches Some(bop) && after_vec[idx] matches Some(aop) && aop == (
            InFlightNvmeOp { aborted: aop.aborted, ..bop }),
        ensures
            nvme_pending_valid(after_vec, in_flight_ops, ring, core, timeline),
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        hide(InFlightNvmeOp::valid);
        reveal(nvme_pending_valid);
        Self::lemma_abort_slot_preserves_disjoint(before_vec, after_vec, idx);
        assert forall|i: int| 0 <= i < BITMAP_CAPACITY implies (
        #[trigger] after_vec[i] matches Some(p) ==> {
            &&& p.valid(core, timeline, i)
            &&& ring.pending().contains_key(p.ticket.sequence())
            &&& ring.pending()[p.ticket.sequence()].event == p.copy@.writer
        }) by {
            if i == idx {
                let bop = before_vec[idx]->Some_0;
                let aop = after_vec[idx]->Some_0;
                assert(bop.valid(core, timeline, idx));
                Self::lemma_abort_op_valid(bop, aop, core, timeline, idx);
                assert(ring.pending().contains_key(bop.ticket.sequence()));
                assert(ring.pending()[bop.ticket.sequence()].event == bop.copy@.writer);
            }
        }
    }

    /// Mark any in-flight NVMe copy operation targeting `dst_frame` as `aborted = true`
    /// while retaining its checked-out `SlotToken` inside `InFlightNvmeOp` until the
    /// `io_uring` CQE arrives.
    pub fn abort_in_flight(&mut self, dst_frame: FrameId, Ghost(core): Ghost<&CacheCore>) -> (found:
        bool)
        requires
            old(self).well_formed(core),
        ensures
            final(self).well_formed(core),
            final(self).arena_spec() == old(self).arena_spec(),
            final(self).local_slot_spec() == old(self).local_slot_spec(),
            final(self).tier_spec() == old(self).tier_spec(),
            final(self).timeline_spec() == old(self).timeline_spec(),
            final(self).first_frame_spec() == old(self).first_frame_spec(),
            final(self).num_frames_spec() == old(self).num_frames_spec(),
            final(self).pending_transfers_spec().len() == old(self).pending_transfers_spec().len(),
            forall|k: int|
                0 <= k < final(self).pending_transfers_spec().len() ==> match (#[trigger]
                    final(self).pending_transfers_spec()[k],
                    old(self).pending_transfers_spec()[k],
                ) {
                    (Some(a), Some(b)) => a.hop == b.hop,
                    (None, None) => true,
                    _ => false,
                },
    {
        hide(CacheCore::well_formed);
        hide(replica_valid);
        hide(complete_receipts);
        let mut idx: usize = 0;
        let mut found = false;
        while idx < BITMAP_CAPACITY as usize
            invariant
                idx <= BITMAP_CAPACITY as usize,
                self.pending_transfers.len() == BITMAP_CAPACITY,
                self.well_formed(core),
                self.arena == old(self).arena,
                self.local_slot == old(self).local_slot,
                self.tier == old(self).tier,
                self.timeline == old(self).timeline,
                self.first_frame == old(self).first_frame,
                self.num_frames == old(self).num_frames,
                forall|k: int|
                    0 <= k < BITMAP_CAPACITY ==> match (#[trigger]
                        self.pending_transfers@[k],
                        old(self).pending_transfers@[k],
                    ) {
                        (Some(a), Some(b)) => a.hop == b.hop,
                        (None, None) => true,
                        _ => false,
                    },
            decreases BITMAP_CAPACITY as usize - idx,
        {
            let ghost before_vec = self.pending_transfers@;
            let mut slot_val: Option<InFlightNvmeOp> = None;
            self.pending_transfers.set_and_swap(idx, &mut slot_val);
            if let Some(mut op) = slot_val {
                if op.hop.dst_frame == dst_frame {
                    op.aborted = true;
                    found = true;
                }
                let mut put_back = Some(op);
                self.pending_transfers.set_and_swap(idx, &mut put_back);
                proof {
                    Self::lemma_abort_slot_preserves_pending(
                        before_vec,
                        self.pending_transfers@,
                        self.in_flight_ops,
                        self.ring,
                        core,
                        self.timeline,
                        idx as int,
                    );
                }
            } else {
                let mut put_back = None;
                self.pending_transfers.set_and_swap(idx, &mut put_back);
                proof {
                    assert(self.pending_transfers@ =~= before_vec);
                }
            }
            idx += 1;
        }
        found
    }

    pub fn tier_id(&self) -> (t: TierId)
        ensures
            t == self.tier_spec(),
    {
        self.tier
    }

    pub fn timeline_id(&self) -> (t: TimelineId)
        ensures
            t == self.timeline_spec(),
    {
        self.timeline
    }

    pub fn owns_frame(&self, frame: FrameId) -> (r: bool)
        ensures
            r == self.owns(frame),
    {
        frame.0 >= self.first_frame.0 && frame.0 - self.first_frame.0 < self.num_frames
    }

    pub fn frame_slice(&self, frame: FrameId) -> (s: NvmeSlice<'_>)
        requires
            self.file_spec().well_formed(),
            self.file_spec().num_slots() == self.num_frames_spec() as usize,
            self.owns(frame),
        ensures
            s.well_formed(),
            s.slot_ref() == self.file_spec().slot_ref((frame.0 - self.first_frame_spec().0) as nat),
            s.file_offset() == ((frame.0 - self.first_frame_spec().0) as nat) * (
            self.file_spec().slot_len() as nat),
            s.file_offset() % DIRECT_IO_ALIGNMENT == 0,
            s.instance_id() == self.file_spec().instance_id(),
    {
        let idx = (frame.0 - self.first_frame.0) as usize;
        self.file.slot_slice(idx)
    }

    pub fn staged_len(&self) -> (n: usize)
        requires
            self.ring_spec().well_formed(),
        ensures
            n == self.ring_spec().staged_count(),
    {
        self.ring.staged_len()
    }

    pub(crate) fn in_flight_len(&self) -> (n: usize)
        requires
            self.ring.well_formed(),
        ensures
            n == self.ring.in_flight(),
    {
        self.ring.in_flight_len()
    }

    /// Preserve `NvmeBackend::well_formed` across dynamic tier registration (`core_tier_append`).
    pub(crate) proof fn lemma_core_tier_append_preserves_nvme(
        before: &CacheCore,
        after: &CacheCore,
        nvme: &NvmeBackend,
    )
        requires
            before.well_formed(),
            after.well_formed(),
            nvme.well_formed(before),
            crate::backends::device::core_tier_append(before, after),
        ensures
            nvme.well_formed(after),
    {
        crate::backends::nvme::lemma_core_tier_append_preserves_nvme(before, after, nvme);
    }

    /// Submit staged `io_uring` SQEs to the kernel.
    pub fn submit(&mut self, Ghost(core): Ghost<&CacheCore>) -> (r: BackendResult<usize>)
        requires
            old(self).well_formed(core),
        ensures
            final(self).well_formed(core),
            final(self).pending_transfers_spec() == old(self).pending_transfers_spec(),
            final(self).arena_spec() == old(self).arena_spec(),
            final(self).local_slot_spec() == old(self).local_slot_spec(),
            final(self).tier_spec() == old(self).tier_spec(),
            final(self).timeline_spec() == old(self).timeline_spec(),
            final(self).first_frame_spec() == old(self).first_frame_spec(),
            final(self).num_frames_spec() == old(self).num_frames_spec(),
            r matches Ok(n) ==> n <= old(self).ring_spec().staged_count()
                && final(self).ring_spec().staged() == old(self).ring_spec().staged().skip(
                n as int,
            ),
    {
        match self.ring.submit() {
            Ok(n) => {
                proof {
                    lemma_nvme_after_submit(
                        self.bitmap,
                        self.in_flight_ops,
                        self.pending_transfers@,
                        old(self).ring,
                        self.ring,
                        core,
                        self.timeline,
                    );
                }
                Ok(n)
            },
            Err(e) => Err(nvme_error(e)),
        }
    }
}

} // verus!
