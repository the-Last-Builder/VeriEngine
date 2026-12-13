//! Immutable read-only slab table (`ReadOnlySlab`) with verified row-gather
//! bounds checking and permanent read-only `SlotToken` / `ValueCertificate`.
#[cfg(verus_only)]
use crate::provenance::{
    preserves_slot, replica_survives_disjoint_writes, replica_valid, source_slice_valid,
};
use crate::provenance::{KnowledgeLedger, SlotToken, ValueCertificate, ValueProof};
use crate::types::{MonitorError, SlabId, TierKind, MAX_SLABS};
use vericache_tokens::storage_domain::{NodeId, SlotLoc, SlotRef, TransferEvent};
use vstd::prelude::*;
use vstd::tokens::InstanceId;

verus! {

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherPlan {
    pub slab_id: SlabId,
    pub row_count: u64,
    pub row_bytes: u64,
    pub total_bytes: u64,
}

pub struct ReadOnlySlab {
    pub id: SlabId,
    pub num_rows: u64,
    pub row_bytes: u64,
    pub backing_kind: TierKind,
    token: Tracked<SlotToken>,
    cert: Ghost<ValueCertificate>,
}

impl ReadOnlySlab {
    pub closed spec fn num_rows_spec(&self) -> u64 {
        self.num_rows
    }

    pub closed spec fn row_bytes_spec(&self) -> u64 {
        self.row_bytes
    }

    pub closed spec fn loc_spec(&self) -> SlotLoc {
        self.cert@.slot.loc
    }

    pub closed spec fn cert_spec(&self) -> ValueCertificate {
        self.cert@
    }

    pub closed spec fn token_spec(&self) -> SlotToken {
        self.token@
    }

    pub closed spec fn well_formed(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
    ) -> bool {
        &&& self.num_rows > 0
        &&& self.row_bytes > 0
        &&& (self.num_rows as nat) * (self.row_bytes as nat) <= u64::MAX
        &&& self.token@.well_formed()
        &&& self.token@.instance_id() == id
        &&& self.token@.loc() == self.cert@.slot.loc
        &&& self.cert@.slot.is_full()
        &&& self.cert@.slot.slot_len as nat == (self.num_rows as nat) * (self.row_bytes as nat)
        &&& self.cert@.proof == (ValueProof::ReadOnlySlab { slab: self.id, row: 0 })
        &&& replica_valid(*ledger, node, self.cert@)
    }

    pub proof fn lemma_preserve_disjoint(
        &self,
        id: InstanceId,
        node: NodeId,
        before: &KnowledgeLedger,
        after: &KnowledgeLedger,
    )
        requires
            before.valid(id, node),
            self.well_formed(id, node, before),
            preserves_slot(*before, *after, self.loc_spec()),
        ensures
            self.well_formed(id, node, after),
    {
        replica_survives_disjoint_writes(*before, *after, node, self.cert@);
    }

    /// Every valid row index `row < num_rows` is an in-bounds sub-slice of the slab certificate.
    pub proof fn lemma_row_slice_valid(
        &self,
        row: u32,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
    )
        requires
            self.well_formed(id, node, ledger),
            (row as u64) < self.num_rows_spec(),
        ensures
            ({
                let offset = ((row as u64) * self.row_bytes_spec()) as u64;
                let row_ref = SlotRef {
                    loc: self.loc_spec(),
                    slot_len: self.cert_spec().slot.slot_len,
                    sub_offset: offset,
                    sub_len: self.row_bytes_spec(),
                };
                (row as nat) * (self.row_bytes_spec() as nat) + (self.row_bytes_spec() as nat) <= (
                self.num_rows_spec() as nat) * (self.row_bytes_spec() as nat) && source_slice_valid(
                    self.cert_spec(),
                    row_ref,
                )
            }),
    {
        let r = row as nat;
        let n = self.num_rows as nat;
        let b = self.row_bytes as nat;
        assert(r + 1 <= n);
        assert((r + 1) * b == r * b + b) by (nonlinear_arith);
        assert((r + 1) * b <= n * b) by (nonlinear_arith)
            requires
                r + 1 <= n,
                b > 0,
        ;
    }
}

proof fn lemma_mul_fits_u64(a: u64, b: u64, cap: u64)
    requires
        b > 0,
        a <= cap / b,
    ensures
        (a as nat) * (b as nat) <= cap as nat,
{
    assert((a as nat) * (b as nat) <= (cap / b) as nat * (b as nat)) by (nonlinear_arith)
        requires
            a <= cap / b,
            b > 0,
    ;
    assert(((cap / b) as nat) * (b as nat) <= cap as nat) by (nonlinear_arith)
        requires
            b > 0,
    ;
}

pub struct RoSlabTable {
    slabs: Vec<ReadOnlySlab>,
}

impl RoSlabTable {
    pub closed spec fn count_spec(&self) -> nat {
        self.slabs@.len()
    }

    pub open spec fn valid_slab_id(&self, id: SlabId) -> bool {
        (id.0 as nat) < self.count_spec()
    }

    pub closed spec fn num_rows_spec(&self, id: SlabId) -> u64 {
        self.slabs@[id.0 as int].num_rows
    }

    pub closed spec fn row_bytes_spec(&self, id: SlabId) -> u64 {
        self.slabs@[id.0 as int].row_bytes
    }

    pub closed spec fn backing_kind_spec(&self, id: SlabId) -> TierKind {
        self.slabs@[id.0 as int].backing_kind
    }

    pub closed spec fn slab_loc_spec(&self, id: SlabId) -> SlotLoc {
        self.slabs@[id.0 as int].loc_spec()
    }

    pub closed spec fn well_formed(
        &self,
        id: InstanceId,
        node: NodeId,
        ledger: &KnowledgeLedger,
    ) -> bool {
        &&& self.slabs@.len() <= MAX_SLABS
        &&& forall|i: int|
            0 <= i < self.slabs@.len() ==> {
                let s = #[trigger] self.slabs@[i];
                s.id == SlabId(i as u16) && s.well_formed(id, node, ledger)
            }
    }

    pub proof fn lemma_preserve_disjoint_writes(
        &self,
        id: InstanceId,
        node: NodeId,
        before: &KnowledgeLedger,
        after: &KnowledgeLedger,
    )
        requires
            before.valid(id, node),
            self.well_formed(id, node, before),
            after.extends(*before),
            forall|sl: SlabId, e: TransferEvent|
                self.valid_slab_id(sl) && #[trigger] after.submitted.dom().contains(e)
                    && !before.submitted.dom().contains(e)
                    ==> !after.submitted.map()[e].access.writes.contains(
                    #[trigger] self.slab_loc_spec(sl),
                ),
        ensures
            self.well_formed(id, node, after),
    {
        assert forall|i: int| 0 <= i < self.slabs@.len() implies {
            let s = #[trigger] self.slabs@[i];
            s.id == SlabId(i as u16) && s.well_formed(id, node, after)
        } by {
            let s = self.slabs@[i];
            let sl = SlabId(i as u16);
            assert(s.id == sl && self.valid_slab_id(sl) && self.slab_loc_spec(sl) == s.loc_spec());
            assert forall|e: TransferEvent| #[trigger]
                after.submitted.dom().contains(e) && !before.submitted.dom().contains(
                    e,
                ) implies !after.submitted.map()[e].access.writes.contains(s.loc_spec()) by {
                assert(!after.submitted.map()[e].access.writes.contains(self.slab_loc_spec(sl)));
            }
            assert(preserves_slot(*before, *after, s.loc_spec()));
            s.lemma_preserve_disjoint(id, node, before, after);
        }
    }

    pub fn new() -> (r: Self)
        ensures
            r.count_spec() == 0,
            forall|id: InstanceId, node: NodeId, l: &KnowledgeLedger| #[trigger]
                r.well_formed(id, node, l),
    {
        Self { slabs: Vec::new() }
    }

    pub fn count(&self) -> (n: usize)
        ensures
            n as nat == self.count_spec(),
    {
        self.slabs.len()
    }

    pub fn register_slab(
        &mut self,
        num_rows: u64,
        row_bytes: u64,
        backing_kind: TierKind,
        Tracked(token): Tracked<SlotToken>,
        Ghost(cert): Ghost<ValueCertificate>,
        Ghost(id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<SlabId, MonitorError>)
        requires
            old(self).well_formed(id, node, ledger),
            token.well_formed(),
            token.instance_id() == id,
            token.loc() == cert.slot.loc,
            cert.slot.is_full(),
            cert.slot.slot_len as nat == (num_rows as nat) * (row_bytes as nat),
            cert.proof == (ValueProof::ReadOnlySlab {
                slab: SlabId(old(self).count_spec() as u16),
                row: 0,
            }),
            replica_valid(*ledger, node, cert),
        ensures
            final(self).well_formed(id, node, ledger),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(sid) => {
                    &&& sid.0 as nat == old(self).count_spec()
                    &&& final(self).count_spec() == old(self).count_spec() + 1
                    &&& final(self).num_rows_spec(sid) == num_rows
                    &&& final(self).row_bytes_spec(sid) == row_bytes
                    &&& final(self).backing_kind_spec(sid) == backing_kind
                    &&& final(self).slab_loc_spec(sid) == cert.slot.loc
                    &&& forall|i: int|
                        0 <= i < old(self).count_spec() ==> #[trigger] final(self).slab_loc_spec(
                            SlabId(i as u16),
                        ) == old(self).slab_loc_spec(SlabId(i as u16))
                },
            },
    {
        let idx = self.slabs.len();
        if idx >= MAX_SLABS {
            return Err(MonitorError::CapacityExhausted);
        }
        if num_rows == 0 || row_bytes == 0 {
            return Err(MonitorError::InvalidArgument);
        }
        if num_rows > u64::MAX / row_bytes {
            return Err(MonitorError::InvalidRange);
        }
        proof {
            lemma_mul_fits_u64(num_rows, row_bytes, u64::MAX);
        }
        let sid = SlabId(idx as u16);
        let slab = ReadOnlySlab {
            id: sid,
            num_rows,
            row_bytes,
            backing_kind,
            token: Tracked(token),
            cert: Ghost(cert),
        };
        self.slabs.push(slab);
        Ok(sid)
    }

    /// Validate a gather-to-host request, proving every `row_id < num_rows` and
    /// `row_ids.len() * row_bytes <= dst_capacity_bytes`.
    pub fn validate_gather_to_host(
        &self,
        slab_id: SlabId,
        row_ids: &[u32],
        dst_capacity_bytes: u64,
        Ghost(id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Tracked(ledger): Tracked<&KnowledgeLedger>,
    ) -> (r: Result<GatherPlan, MonitorError>)
        requires
            self.well_formed(id, node, ledger),
        ensures
            match r {
                Err(_) => true,
                Ok(plan) => {
                    &&& self.valid_slab_id(slab_id)
                    &&& plan.slab_id == slab_id
                    &&& plan.row_count == row_ids@.len() as u64
                    &&& plan.row_bytes == self.row_bytes_spec(slab_id)
                    &&& plan.total_bytes as nat == row_ids@.len() * (self.row_bytes_spec(
                        slab_id,
                    ) as nat)
                    &&& plan.total_bytes <= dst_capacity_bytes
                    &&& forall|i: int|
                        0 <= i < row_ids@.len() ==> (row_ids@[i] as u64) < self.num_rows_spec(
                            slab_id,
                        )
                },
            },
    {
        let idx = slab_id.0 as usize;
        if idx >= self.slabs.len() {
            return Err(MonitorError::InvalidSlab);
        }
        let slab = &self.slabs[idx];
        let count = row_ids.len() as u64;
        if count > dst_capacity_bytes / slab.row_bytes {
            return Err(MonitorError::InvalidRange);
        }
        proof {
            lemma_mul_fits_u64(count, slab.row_bytes, dst_capacity_bytes);
        }
        let total_bytes = count * slab.row_bytes;
        let len = row_ids.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == row_ids@.len(),
                forall|j: int| 0 <= j < i ==> (row_ids@[j] as u64) < slab.num_rows,
            decreases len - i,
        {
            if (row_ids[i] as u64) >= slab.num_rows {
                return Err(MonitorError::InvalidRange);
            }
            i += 1;
        }
        Ok(GatherPlan { slab_id, row_count: count, row_bytes: slab.row_bytes, total_bytes })
    }
}

} // verus!
