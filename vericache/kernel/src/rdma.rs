//! Flat RDMA Memory Window table (`MwTable`), remote pull assembly table
//! (`PullTable`), and verified LE binary capability wire codec + CRC32 +
//! `GrantTag` allocator (`wire_cap`).
use crate::provenance::{FenceRight, ShardPiece, ValueCertificate, VersionBinding};
use crate::timeline::TimelineTable;
#[cfg(verus_only)]
use crate::timeline::{lemma_monotone_preserves_ticket, timelines_monotone};
use crate::types::{
    MonitorError, SlotId, SubRange, Ticket, VersionId, MAX_MW_SLOTS, MAX_PULL_SLOTS,
};
use vericache_tokens::storage_domain::{NodeId, SlotLoc, SlotRef, TransferShare};
use vstd::prelude::*;
use vstd::tokens::InstanceId;

verus! {

// ---------------------------------------------------------------------------
// wire_cap: Verified LE Binary Codec + CRC32 + GrantTag Uniqueness
// ---------------------------------------------------------------------------
pub mod wire_cap {
    use crate::types::{MonitorError, SubRange, VersionId};
    use vstd::bytes::*;
    use vstd::prelude::*;
    use vstd::slice::slice_subrange;

    verus! {

    pub const WIRE_MAGIC: u32 = 0x5643_4150;

    pub const WIRE_VERSION: u8 = 1;

    pub const FRAME_GRANT_CAP: u8 = 1;

    pub const FRAME_RELEASE_CAP: u8 = 2;

    pub const FRAME_REVOKE_FENCE: u8 = 3;

    pub const GRANT_FRAME_LEN: usize = 62;

    pub const RELEASE_FRAME_LEN: usize = 26;

    pub const REVOKE_FRAME_LEN: usize = 34;

    pub const CRC32_POLY: u32 = 0xEDB8_8320;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct GrantCapFrame {
        pub grant_tag: u64,
        pub peer_node: u64,
        pub remote_addr: u64,
        pub rkey: u32,
        pub range: SubRange,
        pub version: VersionId,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ReleaseCapFrame {
        pub grant_tag: u64,
        pub peer_node: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RevokeFenceFrame {
        pub grant_tag: u64,
        pub peer_node: u64,
        pub fence_seq: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CapWireFrame {
        Grant(GrantCapFrame),
        Release(ReleaseCapFrame),
        RevokeFence(RevokeFenceFrame),
    }

    // -- Verified IEEE 802.3 CRC32 --

    pub open spec fn crc32_bit_step(crc: u32, bit: u8) -> u32 {
        if ((crc ^ (bit as u32)) & 1u32) != 0u32 {
            (crc >> 1u32) ^ CRC32_POLY
        } else {
            crc >> 1u32
        }
    }

    pub open spec fn crc32_byte_steps(crc: u32, byte: u8, rem: nat) -> u32
        decreases rem,
    {
        if rem == 0 {
            crc
        } else {
            let next_crc = crc32_bit_step(crc, (byte & 1u8));
            crc32_byte_steps(next_crc, (byte >> 1u8), (rem - 1) as nat)
        }
    }

    pub open spec fn spec_crc32_byte(crc: u32, byte: u8) -> u32 {
        crc32_byte_steps(crc, byte, 8)
    }

    pub open spec fn spec_crc32_prefix(data: Seq<u8>, n: int) -> u32
        decreases n,
    {
        if n <= 0 {
            0xFFFF_FFFFu32
        } else {
            spec_crc32_byte(spec_crc32_prefix(data, n - 1), data[n - 1])
        }
    }

    pub open spec fn spec_crc32(data: Seq<u8>) -> u32 {
        !spec_crc32_prefix(data, data.len() as int)
    }

    fn exec_crc32_byte(mut crc: u32, mut byte: u8) -> (out: u32)
        ensures
            out == spec_crc32_byte(crc, byte),
    {
        let mut rem: u8 = 8;
        let ghost orig_crc = crc;
        let ghost orig_byte = byte;
        while rem > 0
            invariant
                rem <= 8,
                crc32_byte_steps(crc, byte, rem as nat) == crc32_byte_steps(
                    orig_crc,
                    orig_byte,
                    8,
                ),
            decreases rem,
        {
            let bit = byte & 1u8;
            if ((crc ^ (bit as u32)) & 1u32) != 0u32 {
                crc = (crc >> 1u32) ^ CRC32_POLY;
            } else {
                crc = crc >> 1u32;
            }
            byte = byte >> 1u8;
            rem = rem - 1;
        }
        crc
    }

    pub fn compute_crc32(data: &[u8]) -> (checksum: u32)
        ensures
            checksum == spec_crc32(data@),
    {
        let mut crc: u32 = 0xFFFF_FFFFu32;
        let len = data.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == data@.len(),
                crc == spec_crc32_prefix(data@, i as int),
            decreases len - i,
        {
            crc = exec_crc32_byte(crc, data[i]);
            i += 1;
        }
        !crc
    }

    // -- LE Binary Wire Codec (strictly 3 frame types) --

    pub open spec fn wire_header_matches(b: Seq<u8>, tag: u8, total_len: int) -> bool {
        &&& b.len() == total_len
        &&& total_len >= 10
        &&& spec_u32_from_le_bytes(b.subrange(0, 4)) == WIRE_MAGIC
        &&& b[4] == WIRE_VERSION
        &&& b[5] == tag
        &&& spec_u32_from_le_bytes(b.subrange(total_len - 4, total_len)) == spec_crc32(
            b.subrange(0, total_len - 4),
        )
    }

    pub open spec fn frame_wire_matches(frame: CapWireFrame, b: Seq<u8>) -> bool {
        match frame {
            CapWireFrame::Grant(g) => {
                &&& wire_header_matches(b, FRAME_GRANT_CAP, GRANT_FRAME_LEN as int)
                &&& g.grant_tag == spec_u64_from_le_bytes(b.subrange(6, 14))
                &&& g.peer_node == spec_u64_from_le_bytes(b.subrange(14, 22))
                &&& g.remote_addr == spec_u64_from_le_bytes(b.subrange(22, 30))
                &&& g.rkey == spec_u32_from_le_bytes(b.subrange(30, 34))
                &&& g.range.byte_offset == spec_u64_from_le_bytes(b.subrange(34, 42))
                &&& g.range.byte_len == spec_u64_from_le_bytes(b.subrange(42, 50))
                &&& g.version.0 == spec_u64_from_le_bytes(b.subrange(50, 58))
            },
            CapWireFrame::Release(r) => {
                &&& wire_header_matches(b, FRAME_RELEASE_CAP, RELEASE_FRAME_LEN as int)
                &&& r.grant_tag == spec_u64_from_le_bytes(b.subrange(6, 14))
                &&& r.peer_node == spec_u64_from_le_bytes(b.subrange(14, 22))
            },
            CapWireFrame::RevokeFence(rf) => {
                &&& wire_header_matches(b, FRAME_REVOKE_FENCE, REVOKE_FRAME_LEN as int)
                &&& rf.grant_tag == spec_u64_from_le_bytes(b.subrange(6, 14))
                &&& rf.peer_node == spec_u64_from_le_bytes(b.subrange(14, 22))
                &&& rf.fence_seq == spec_u64_from_le_bytes(b.subrange(22, 30))
            },
        }
    }

    fn append_u32_le(buf: &mut Vec<u8>, v: u32)
        ensures
            final(buf)@.len() == old(buf)@.len() + 4,
            forall|i: int| 0 <= i < old(buf)@.len() ==> #[trigger] final(buf)@[i] == old(buf)@[i],
            forall|lo: int, hi: int|
                0 <= lo <= hi <= old(buf)@.len() ==> #[trigger] final(buf)@.subrange(lo, hi) == old(
                    buf,
                )@.subrange(lo, hi),
            spec_u32_from_le_bytes(
                final(buf)@.subrange(old(buf)@.len() as int, final(buf)@.len() as int),
            ) == v,
    {
        proof {
            lemma_auto_spec_u32_to_from_le_bytes();
        }
        let s = u32_to_le_bytes(v);
        buf.extend_from_slice(&s);
        proof {
            let n = old(buf)@.len() as int;
            assert(buf@.subrange(n, n + 4) =~= spec_u32_to_le_bytes(v));
            assert forall|lo: int, hi: int|
                0 <= lo <= hi <= n implies #[trigger] buf@.subrange(lo, hi) == old(buf)@.subrange(
                lo,
                hi,
            ) by {
                assert(buf@.subrange(lo, hi) =~= old(buf)@.subrange(lo, hi));
            }
        }
    }

    fn append_u64_le(buf: &mut Vec<u8>, v: u64)
        ensures
            final(buf)@.len() == old(buf)@.len() + 8,
            forall|i: int| 0 <= i < old(buf)@.len() ==> #[trigger] final(buf)@[i] == old(buf)@[i],
            forall|lo: int, hi: int|
                0 <= lo <= hi <= old(buf)@.len() ==> #[trigger] final(buf)@.subrange(lo, hi) == old(
                    buf,
                )@.subrange(lo, hi),
            spec_u64_from_le_bytes(
                final(buf)@.subrange(old(buf)@.len() as int, final(buf)@.len() as int),
            ) == v,
    {
        proof {
            lemma_auto_spec_u64_to_from_le_bytes();
        }
        let s = u64_to_le_bytes(v);
        buf.extend_from_slice(&s);
        proof {
            let n = old(buf)@.len() as int;
            assert(buf@.subrange(n, n + 8) =~= spec_u64_to_le_bytes(v));
            assert forall|lo: int, hi: int|
                0 <= lo <= hi <= n implies #[trigger] buf@.subrange(lo, hi) == old(buf)@.subrange(
                lo,
                hi,
            ) by {
                assert(buf@.subrange(lo, hi) =~= old(buf)@.subrange(lo, hi));
            }
        }
    }

    fn init_header(tag: u8) -> (b: Vec<u8>)
        ensures
            b@.len() == 6,
            spec_u32_from_le_bytes(b@.subrange(0, 4)) == WIRE_MAGIC,
            b@[4] == WIRE_VERSION,
            b@[5] == tag,
    {
        let mut b: Vec<u8> = Vec::new();
        append_u32_le(&mut b, WIRE_MAGIC);
        let ghost b4 = b@;
        b.push(WIRE_VERSION);
        b.push(tag);
        proof {
            assert(b@.subrange(0, 4) =~= b4);
            assert(b4.subrange(0, 4) =~= b4);
        }
        b
    }

    fn finish_crc(mut b: Vec<u8>) -> (out: Vec<u8>)
        requires
            b@.len() >= 6,
        ensures
            out@.len() == b@.len() + 4,
            forall|i: int| 0 <= i < b@.len() ==> #[trigger] out@[i] == b@[i],
            forall|lo: int, hi: int|
                0 <= lo <= hi <= b@.len() ==> #[trigger] out@.subrange(lo, hi) == b@.subrange(
                    lo,
                    hi,
                ),
            spec_u32_from_le_bytes(out@.subrange(b@.len() as int, out@.len() as int)) == spec_crc32(
                out@.subrange(0, b@.len() as int),
            ),
    {
        let crc = compute_crc32(b.as_slice());
        let ghost body = b@;
        append_u32_le(&mut b, crc);
        proof {
            assert(b@.subrange(0, body.len() as int) =~= body);
        }
        b
    }

    fn encode_grant(g: &GrantCapFrame) -> (out: Vec<u8>)
        ensures
            frame_wire_matches(CapWireFrame::Grant(*g), out@),
    {
        let mut b = init_header(FRAME_GRANT_CAP);
        append_u64_le(&mut b, g.grant_tag);
        append_u64_le(&mut b, g.peer_node);
        append_u64_le(&mut b, g.remote_addr);
        append_u32_le(&mut b, g.rkey);
        append_u64_le(&mut b, g.range.byte_offset);
        append_u64_le(&mut b, g.range.byte_len);
        append_u64_le(&mut b, g.version.0);
        finish_crc(b)
    }

    fn encode_release(r: &ReleaseCapFrame) -> (out: Vec<u8>)
        ensures
            frame_wire_matches(CapWireFrame::Release(*r), out@),
    {
        let mut b = init_header(FRAME_RELEASE_CAP);
        append_u64_le(&mut b, r.grant_tag);
        append_u64_le(&mut b, r.peer_node);
        finish_crc(b)
    }

    fn encode_revoke_fence(rf: &RevokeFenceFrame) -> (out: Vec<u8>)
        ensures
            frame_wire_matches(CapWireFrame::RevokeFence(*rf), out@),
    {
        let mut b = init_header(FRAME_REVOKE_FENCE);
        append_u64_le(&mut b, rf.grant_tag);
        append_u64_le(&mut b, rf.peer_node);
        append_u64_le(&mut b, rf.fence_seq);
        finish_crc(b)
    }

    pub fn encode_frame(frame: &CapWireFrame) -> (out: Vec<u8>)
        ensures
            frame_wire_matches(*frame, out@),
    {
        match frame {
            CapWireFrame::Grant(g) => encode_grant(g),
            CapWireFrame::Release(r) => encode_release(r),
            CapWireFrame::RevokeFence(rf) => encode_revoke_fence(rf),
        }
    }

    pub fn decode_frame(bytes: &[u8]) -> (r: Result<CapWireFrame, MonitorError>)
        ensures
            r matches Ok(f) ==> frame_wire_matches(f, bytes@),
            forall|f: CapWireFrame| #[trigger] frame_wire_matches(f, bytes@) ==> r == Ok(f),
    {
        if bytes.len() < 10 {
            return Err(MonitorError::WireDecodeError);
        }
        let magic = u32_from_le_bytes(slice_subrange(bytes, 0, 4));
        if magic != WIRE_MAGIC || bytes[4] != WIRE_VERSION {
            return Err(MonitorError::WireDecodeError);
        }
        let tag = bytes[5];
        let expected_len = if tag == FRAME_GRANT_CAP {
            GRANT_FRAME_LEN
        } else if tag == FRAME_RELEASE_CAP {
            RELEASE_FRAME_LEN
        } else if tag == FRAME_REVOKE_FENCE {
            REVOKE_FRAME_LEN
        } else {
            return Err(MonitorError::WireDecodeError);
        };
        if bytes.len() != expected_len {
            return Err(MonitorError::WireDecodeError);
        }
        let body_len = expected_len - 4;
        let expected_crc = compute_crc32(slice_subrange(bytes, 0, body_len));
        let wire_crc = u32_from_le_bytes(slice_subrange(bytes, body_len, expected_len));
        if wire_crc != expected_crc {
            return Err(MonitorError::WireDecodeError);
        }
        let grant_tag = u64_from_le_bytes(slice_subrange(bytes, 6, 14));
        let peer_node = u64_from_le_bytes(slice_subrange(bytes, 14, 22));
        if tag == FRAME_GRANT_CAP {
            let remote_addr = u64_from_le_bytes(slice_subrange(bytes, 22, 30));
            let rkey = u32_from_le_bytes(slice_subrange(bytes, 30, 34));
            let byte_offset = u64_from_le_bytes(slice_subrange(bytes, 34, 42));
            let byte_len = u64_from_le_bytes(slice_subrange(bytes, 42, 50));
            let version = VersionId(u64_from_le_bytes(slice_subrange(bytes, 50, 58)));
            Ok(
                CapWireFrame::Grant(
                    GrantCapFrame {
                        grant_tag,
                        peer_node,
                        remote_addr,
                        rkey,
                        range: SubRange { byte_offset, byte_len },
                        version,
                    },
                ),
            )
        } else if tag == FRAME_RELEASE_CAP {
            Ok(CapWireFrame::Release(ReleaseCapFrame { grant_tag, peer_node }))
        } else {
            let fence_seq = u64_from_le_bytes(slice_subrange(bytes, 22, 30));
            Ok(CapWireFrame::RevokeFence(RevokeFenceFrame { grant_tag, peer_node, fence_seq }))
        }
    }

    pub fn verify_wire_roundtrip(frame: &CapWireFrame) -> (decoded: CapWireFrame)
        ensures
            decoded == *frame,
    {
        let encoded = encode_frame(frame);
        match decode_frame(encoded.as_slice()) {
            Ok(f) => f,
            Err(_) => {
                proof {
                    assert(false);
                }
                *frame
            },
        }
    }

    // -- Monotonic Unique GrantTag Allocator --

    pub struct GrantTagAllocator {
        next_tag: u64,
        issued: Ghost<Set<u64>>,
    }

    impl GrantTagAllocator {
        pub closed spec fn issued_spec(&self) -> Set<u64> {
            self.issued@
        }

        pub closed spec fn well_formed(&self) -> bool {
            &&& self.next_tag >= 1
            &&& forall|t: u64| #[trigger] self.issued@.contains(t) ==> 1 <= t < self.next_tag
        }

        pub fn new() -> (a: Self)
            ensures
                a.well_formed(),
                a.issued_spec() == Set::<u64>::empty(),
        {
            Self { next_tag: 1, issued: Ghost(Set::empty()) }
        }

        pub fn alloc_tag(&mut self) -> (r: Result<u64, MonitorError>)
            requires
                old(self).well_formed(),
            ensures
                final(self).well_formed(),
                match r {
                    Err(_) => *final(self) == *old(self),
                    Ok(tag) => {
                        &&& tag >= 1
                        &&& !old(self).issued_spec().contains(tag)
                        &&& final(self).issued_spec() == old(self).issued_spec().insert(tag)
                    },
                },
        {
            if self.next_tag == u64::MAX {
                return Err(MonitorError::SequenceExhausted);
            }
            let tag = self.next_tag;
            self.next_tag = tag + 1;
            proof {
                broadcast use vstd::set::group_set_lemmas;

                assert(!self.issued@.contains(tag));
                self.issued = Ghost(self.issued@.insert(tag));
            }
            Ok(tag)
        }
    }

    }  // verus!


}

use wire_cap::{GrantCapFrame, GrantTagAllocator, ReleaseCapFrame, RevokeFenceFrame};

// ---------------------------------------------------------------------------
// Flat MwTable: Free -> Binding -> Bound -> Revoking -> Free
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MwId(pub u32);

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MwState {
    Free = 0,
    Binding = 1,
    Bound = 2,
    Revoking = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MwSlot {
    pub state: MwState,
    pub generation: u32,
    pub grant_tag: u64,
    pub slot: SlotId,
    pub slot_generation: u64,
    pub range: SubRange,
    pub rkey: u32,
    pub remote_addr: u64,
    pub peer_node: NodeId,
    pub version: VersionId,
    pub bind_ticket: Ticket,
    pub revoke_ticket: Ticket,
}

pub tracked struct MwGhost {
    pub ghost share: Option<TransferShare>,
    pub tracked fence_right: Option<FenceRight>,
    pub ghost source_cert: Option<ValueCertificate>,
    pub tracked version_binding: Option<VersionBinding>,
}

impl MwSlot {
    pub fn free_slot() -> (s: Self)
        ensures
            s.state == MwState::Free,
            s.generation == 1,
            s.bind_ticket == Ticket::NONE,
            s.revoke_ticket == Ticket::NONE,
    {
        Self {
            state: MwState::Free,
            generation: 1,
            grant_tag: 0,
            slot: SlotId(0),
            slot_generation: 0,
            range: SubRange { byte_offset: 0, byte_len: 0 },
            rkey: 0,
            remote_addr: 0,
            peer_node: 0,
            version: VersionId::NONE,
            bind_ticket: Ticket::NONE,
            revoke_ticket: Ticket::NONE,
        }
    }
}

pub open spec fn mw_entry_well_formed(
    s: MwSlot,
    g: MwGhost,
    id: InstanceId,
    ver_id: InstanceId,
    node: NodeId,
    timelines: &TimelineTable,
    issued_tags: Set<u64>,
) -> bool {
    &&& s.generation >= 1
    &&& match s.state {
        MwState::Free => g.fence_right is None && g.share is None,
        MwState::Binding | MwState::Bound | MwState::Revoking => {
            &&& issued_tags.contains(s.grant_tag)
            &&& timelines.valid_ticket(s.bind_ticket)
            &&& (s.state == MwState::Bound || s.state == MwState::Revoking) ==> timelines.retired(
                s.bind_ticket,
            )
            &&& s.state == MwState::Revoking ==> timelines.valid_ticket(s.revoke_ticket)
            &&& g.share matches Some(sh) && g.fence_right matches Some(fr) && fr.instance_id() == id
                && fr.share() == sh
            &&& g.version_binding matches Some(vb) && vb.instance_id() == ver_id && vb.key() == (
                node,
                s.version.0,
            )
        },
    }
}

pub struct MwTable {
    slots: Vec<MwSlot>,
    ghosts: Tracked<Map<nat, MwGhost>>,
    tags: GrantTagAllocator,
}

impl MwTable {
    pub closed spec fn len_spec(&self) -> nat {
        self.slots@.len()
    }

    pub open spec fn valid_mw_id(&self, id: MwId) -> bool {
        (id.0 as nat) < self.len_spec()
    }

    pub closed spec fn entry_spec(&self, id: MwId) -> MwSlot {
        self.slots@[id.0 as int]
    }

    pub closed spec fn ghost_spec(&self, id: MwId) -> MwGhost {
        self.ghosts@[id.0 as nat]
    }

    pub open spec fn unchanged_except(&self, before: &Self, mw_id: MwId) -> bool {
        &&& self.valid_mw_id(mw_id)
        &&& self.len_spec() >= before.len_spec()
        &&& forall|m: MwId|
            #![trigger self.entry_spec(m)]
            #![trigger self.ghost_spec(m)]
            #![trigger before.entry_spec(m)]
            #![trigger before.ghost_spec(m)]
            self.valid_mw_id(m) && m != mw_id ==> {
                &&& before.valid_mw_id(m)
                &&& self.entry_spec(m) == before.entry_spec(m)
                &&& self.ghost_spec(m) == before.ghost_spec(m)
            }
    }

    fn find_free_mw(&self) -> (idx: usize)
        ensures
            idx <= self.slots@.len(),
            idx < self.slots@.len() ==> self.slots@[idx as int].state == MwState::Free
                && self.slots@[idx as int].generation < u32::MAX,
    {
        let len = self.slots.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.slots@.len(),
            decreases len - i,
        {
            if matches!(self.slots[i].state, MwState::Free) && self.slots[i].generation < u32::MAX {
                return i;
            }
            i += 1;
        }
        len
    }

    pub closed spec fn well_formed(
        &self,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
    ) -> bool {
        &&& self.slots@.len() <= MAX_MW_SLOTS
        &&& self.tags.well_formed()
        &&& forall|i: nat| i < self.slots@.len() <==> #[trigger] self.ghosts@.contains_key(i)
        &&& forall|i: int|
            #![trigger self.slots@[i]]
            #![trigger self.ghosts@[i as nat]]
            0 <= i < self.slots@.len() ==> mw_entry_well_formed(
                self.slots@[i],
                self.ghosts@[i as nat],
                id,
                ver_id,
                node,
                timelines,
                self.tags.issued_spec(),
            )
    }

    pub proof fn lemma_preserve_timelines_monotone(
        &self,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        before: &TimelineTable,
        after: &TimelineTable,
    )
        requires
            self.well_formed(id, ver_id, node, before),
            timelines_monotone(before, after),
        ensures
            self.well_formed(id, ver_id, node, after),
    {
        assert forall|i: int|
            #![trigger self.slots@[i]]
            #![trigger self.ghosts@[i as nat]]
            0 <= i < self.slots@.len() implies mw_entry_well_formed(
            self.slots@[i],
            self.ghosts@[i as nat],
            id,
            ver_id,
            node,
            after,
            self.tags.issued_spec(),
        ) by {
            let s = self.slots@[i];
            if s.state != MwState::Free {
                lemma_monotone_preserves_ticket(before, after, s.bind_ticket);
                if s.state == MwState::Revoking {
                    lemma_monotone_preserves_ticket(before, after, s.revoke_ticket);
                }
            }
        }
    }

    pub fn new() -> (t: Self)
        ensures
            t.len_spec() == 0,
            forall|id: InstanceId, ver_id: InstanceId, node: NodeId, tl: &TimelineTable| #[trigger]
                t.well_formed(id, ver_id, node, tl),
    {
        Self {
            slots: Vec::new(),
            ghosts: Tracked(Map::tracked_empty()),
            tags: GrantTagAllocator::new(),
        }
    }

    pub fn entry(&self, id: MwId) -> (r: Result<MwSlot, MonitorError>)
        ensures
            match r {
                Ok(s) => self.valid_mw_id(id) && s == self.entry_spec(id),
                Err(_) => !self.valid_mw_id(id),
            },
    {
        let idx = id.0 as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidGrant);
        }
        Ok(self.slots[idx])
    }

    pub fn find_by_grant_tag(&self, grant_tag: u64) -> (r: Option<MwId>)
        ensures
            r matches Some(mid) ==> self.valid_mw_id(mid) && self.entry_spec(mid).state
                != MwState::Free && self.entry_spec(mid).grant_tag == grant_tag,
    {
        let len = self.slots.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.slots@.len(),
            decreases len - i,
        {
            let s = self.slots[i];
            if !matches!(s.state, MwState::Free) && s.grant_tag == grant_tag {
                if i <= u32::MAX as usize {
                    return Some(MwId(i as u32));
                }
            }
            i += 1;
        }
        None
    }

    proof fn lemma_update_well_formed(
        &self,
        before: &Self,
        idx: int,
        id: InstanceId,
        ver_id: InstanceId,
        node: NodeId,
        timelines: &TimelineTable,
    )
        requires
            before.well_formed(id, ver_id, node, timelines),
            self.tags.well_formed(),
            before.tags.issued_spec().subset_of(self.tags.issued_spec()),
            self.slots@.len() <= MAX_MW_SLOTS,
            0 <= idx < self.slots@.len(),
            self.slots@.len() >= before.slots@.len(),
            forall|k: nat| k < self.slots@.len() <==> #[trigger] self.ghosts@.contains_key(k),
            forall|j: int|
                #![trigger self.slots@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.slots@.len() && j != idx ==> j < before.slots@.len() && self.slots@[j]
                    == before.slots@[j] && self.ghosts@[j as nat] == before.ghosts@[j as nat],
            mw_entry_well_formed(
                self.slots@[idx],
                self.ghosts@[idx as nat],
                id,
                ver_id,
                node,
                timelines,
                self.tags.issued_spec(),
            ),
        ensures
            self.well_formed(id, ver_id, node, timelines),
    {
        assert forall|j: int|
            #![trigger self.slots@[j]]
            #![trigger self.ghosts@[j as nat]]
            0 <= j < self.slots@.len() implies mw_entry_well_formed(
            self.slots@[j],
            self.ghosts@[j as nat],
            id,
            ver_id,
            node,
            timelines,
            self.tags.issued_spec(),
        ) by {
            if j != idx {
                assert(before.slots@[j] == self.slots@[j]);
                assert(before.ghosts@[j as nat] == self.ghosts@[j as nat]);
            }
        }
    }

    /// Allocate a `Free -> Binding` MW slot with a unique `GrantTag` and build `GrantCapFrame`.
    pub fn begin_bind(
        &mut self,
        slot: SlotId,
        slot_generation: u64,
        range: SubRange,
        rkey: u32,
        remote_addr: u64,
        peer_node: NodeId,
        version: VersionId,
        bind_ticket: Ticket,
        timelines: &TimelineTable,
        Tracked(fence_right): Tracked<FenceRight>,
        Tracked(version_binding): Tracked<VersionBinding>,
        Ghost(source_cert): Ghost<ValueCertificate>,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<(MwId, GrantCapFrame), MonitorError>)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(id, ver_id, node, timelines),
            fence_right.instance_id() == id,
            version_binding.instance_id() == ver_id,
            version_binding.key() == (node, version.0),
        ensures
            final(self).well_formed(id, ver_id, node, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((mw_id, frame)) => {
                    &&& final(self).unchanged_except(old(self), mw_id)
                    &&& (mw_id.0 as nat) < old(self).len_spec() ==> old(self).entry_spec(
                        mw_id,
                    ).state == MwState::Free
                    &&& final(self).entry_spec(mw_id).state == MwState::Binding
                    &&& final(self).entry_spec(mw_id).slot == slot
                    &&& final(self).entry_spec(mw_id).grant_tag == frame.grant_tag
                    &&& final(self).ghost_spec(mw_id).share == Some(fence_right.share())
                    &&& final(self).ghost_spec(mw_id).fence_right == Some(fence_right)
                    &&& frame.peer_node == peer_node && frame.range == range && frame.rkey == rkey
                        && frame.remote_addr == remote_addr && frame.version == version
                },
            },
    {
        if !timelines.contains_ticket(bind_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        let len = self.slots.len();
        let free_idx = self.find_free_mw();
        if free_idx == len && len >= MAX_MW_SLOTS {
            return Err(MonitorError::CapacityExhausted);
        }
        let grant_tag = match self.tags.alloc_tag() {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        let next_gen = if free_idx < len {
            self.slots[free_idx].generation + 1
        } else {
            1
        };
        let entry = MwSlot {
            state: MwState::Binding,
            generation: next_gen,
            grant_tag,
            slot,
            slot_generation,
            range,
            rkey,
            remote_addr,
            peer_node,
            version,
            bind_ticket,
            revoke_ticket: Ticket::NONE,
        };
        if free_idx < len {
            self.slots.set(free_idx, entry);
        } else {
            self.slots.push(entry);
        }
        proof {
            broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

            let tracked mg = MwGhost {
                share: Some(fence_right.share()),
                fence_right: Some(fence_right),
                source_cert: Some(source_cert),
                version_binding: Some(version_binding),
            };
            self.ghosts.borrow_mut().tracked_insert(free_idx as nat, mg);
            self.lemma_update_well_formed(old(self), free_idx as int, id, ver_id, node, timelines);
        }
        let frame = GrantCapFrame { grant_tag, peer_node, remote_addr, rkey, range, version };
        Ok((MwId(free_idx as u32), frame))
    }

    /// Transition `Binding -> Bound` once `bind_ticket` has retired.
    pub fn complete_bind(
        &mut self,
        mw_id: MwId,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<(), MonitorError>)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(id, ver_id, node, timelines),
        ensures
            final(self).well_formed(id, ver_id, node, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => {
                    &&& final(self).len_spec() == old(self).len_spec()
                    &&& final(self).unchanged_except(old(self), mw_id)
                    &&& old(self).entry_spec(mw_id).state == MwState::Binding
                    &&& final(self).entry_spec(mw_id).state == MwState::Bound
                    &&& final(self).entry_spec(mw_id).slot == old(self).entry_spec(mw_id).slot
                    &&& final(self).ghost_spec(mw_id) == old(self).ghost_spec(mw_id)
                },
            },
    {
        let idx = mw_id.0 as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidGrant);
        }
        let mut s = self.slots[idx];
        if !matches!(s.state, MwState::Binding) {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.is_retired(s.bind_ticket) {
            return Err(MonitorError::WouldConflict);
        }
        s.state = MwState::Bound;
        self.slots.set(idx, s);
        proof {
            assert forall|j: int|
                #![trigger self.slots@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.slots@.len() implies mw_entry_well_formed(
                self.slots@[j],
                self.ghosts@[j as nat],
                id,
                ver_id,
                node,
                timelines,
                self.tags.issued_spec(),
            ) by {
                if j != idx as int {
                    assert(old(self).slots@[j] == self.slots@[j]);
                }
            }
        }
        Ok(())
    }

    /// Cooperative `ReleaseCapFrame` release (`Bound -> Free`).
    pub fn complete_cooperative_release(
        &mut self,
        mw_id: MwId,
        frame: ReleaseCapFrame,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
        Ghost(timelines): Ghost<&TimelineTable>,
    ) -> (r: Result<SlotId, MonitorError>)
        requires
            old(self).well_formed(id, ver_id, node, timelines),
        ensures
            final(self).well_formed(id, ver_id, node, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(sid) => {
                    &&& final(self).unchanged_except(old(self), mw_id)
                    &&& old(self).valid_mw_id(mw_id)
                    &&& old(self).entry_spec(mw_id).state == MwState::Bound
                    &&& old(self).entry_spec(mw_id).slot == sid
                    &&& final(self).entry_spec(mw_id).state == MwState::Free
                },
            },
    {
        let idx = mw_id.0 as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidGrant);
        }
        let mut s = self.slots[idx];
        if !matches!(s.state, MwState::Bound) {
            return Err(MonitorError::InvalidState);
        }
        if s.grant_tag != frame.grant_tag || s.peer_node != frame.peer_node {
            return Err(MonitorError::InvalidGrant);
        }
        let sid = s.slot;
        s.state = MwState::Free;
        s.bind_ticket = Ticket::NONE;
        s.revoke_ticket = Ticket::NONE;
        self.slots.set(idx, s);
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked empty_g = MwGhost {
                share: None,
                fence_right: None,
                source_cert: None,
                version_binding: None,
            };
            self.ghosts.borrow_mut().tracked_insert(idx as nat, empty_g);
            assert forall|j: int|
                #![trigger self.slots@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.slots@.len() implies mw_entry_well_formed(
                self.slots@[j],
                self.ghosts@[j as nat],
                id,
                ver_id,
                node,
                timelines,
                self.tags.issued_spec(),
            ) by {
                if j != idx as int {
                    assert(old(self).slots@[j] == self.slots@[j]);
                    assert(old(self).ghosts@[j as nat] == self.ghosts@[j as nat]);
                }
            }
        }
        Ok(sid)
    }

    /// Initiate IBTA Option-A unilateral fenced revocation (`Bound -> Revoking`).
    pub fn begin_revoke(
        &mut self,
        mw_id: MwId,
        revoke_ticket: Ticket,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<RevokeFenceFrame, MonitorError>)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(id, ver_id, node, timelines),
        ensures
            final(self).well_formed(id, ver_id, node, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(frame) => {
                    &&& final(self).len_spec() == old(self).len_spec()
                    &&& final(self).unchanged_except(old(self), mw_id)
                    &&& old(self).entry_spec(mw_id).state == MwState::Bound
                    &&& final(self).entry_spec(mw_id).state == MwState::Revoking
                    &&& final(self).entry_spec(mw_id).slot == old(self).entry_spec(mw_id).slot
                    &&& final(self).entry_spec(mw_id).revoke_ticket == revoke_ticket
                    &&& final(self).ghost_spec(mw_id) == old(self).ghost_spec(mw_id)
                    &&& frame.grant_tag == final(self).entry_spec(mw_id).grant_tag
                    &&& frame.peer_node == final(self).entry_spec(mw_id).peer_node
                    &&& frame.fence_seq == revoke_ticket.seq
                },
            },
    {
        let idx = mw_id.0 as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidGrant);
        }
        let mut s = self.slots[idx];
        if !matches!(s.state, MwState::Bound) {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.contains_ticket(revoke_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        s.state = MwState::Revoking;
        s.revoke_ticket = revoke_ticket;
        self.slots.set(idx, s);
        proof {
            assert forall|j: int|
                #![trigger self.slots@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.slots@.len() implies mw_entry_well_formed(
                self.slots@[j],
                self.ghosts@[j as nat],
                id,
                ver_id,
                node,
                timelines,
                self.tags.issued_spec(),
            ) by {
                if j != idx as int {
                    assert(old(self).slots@[j] == self.slots@[j]);
                }
            }
        }
        Ok(
            RevokeFenceFrame {
                grant_tag: s.grant_tag,
                peer_node: s.peer_node,
                fence_seq: revoke_ticket.seq,
            },
        )
    }

    /// Complete IBTA Option-A unilateral revocation (`Revoking -> Free`) once
    /// `LOCAL_INV` + `dealloc_mw` (`revoke_ticket`) has retired, returning the
    /// linear `FenceRight` to mint `RevokedToken`.
    pub fn complete_revoke(
        &mut self,
        mw_id: MwId,
        timelines: &TimelineTable,
        Ghost(id): Ghost<InstanceId>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(node): Ghost<NodeId>,
    ) -> (r: Result<(SlotId, Tracked<FenceRight>), MonitorError>)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(id, ver_id, node, timelines),
        ensures
            final(self).well_formed(id, ver_id, node, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((sid, fr)) => {
                    &&& final(self).unchanged_except(old(self), mw_id)
                    &&& old(self).valid_mw_id(mw_id)
                    &&& old(self).entry_spec(mw_id).state == MwState::Revoking
                    &&& old(self).entry_spec(mw_id).slot == sid
                    &&& final(self).entry_spec(mw_id).state == MwState::Free
                    &&& fr@.instance_id() == id
                    &&& Some(fr@) == old(self).ghost_spec(mw_id).fence_right
                    &&& Some(fr@.share()) == old(self).ghost_spec(mw_id).share
                },
            },
    {
        let idx = mw_id.0 as usize;
        if idx >= self.slots.len() {
            return Err(MonitorError::InvalidGrant);
        }
        let mut s = self.slots[idx];
        if !matches!(s.state, MwState::Revoking) {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.is_retired(s.revoke_ticket) {
            return Err(MonitorError::WouldConflict);
        }
        let sid = s.slot;
        s.state = MwState::Free;
        s.bind_ticket = Ticket::NONE;
        s.revoke_ticket = Ticket::NONE;
        self.slots.set(idx, s);
        let tracked out_fr: FenceRight;
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked old_g = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            out_fr = old_g.fence_right.tracked_unwrap();
            let tracked empty_g = MwGhost {
                share: None,
                fence_right: None,
                source_cert: None,
                version_binding: None,
            };
            self.ghosts.borrow_mut().tracked_insert(idx as nat, empty_g);
            assert forall|j: int|
                #![trigger self.slots@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.slots@.len() implies mw_entry_well_formed(
                self.slots@[j],
                self.ghosts@[j as nat],
                id,
                ver_id,
                node,
                timelines,
                self.tags.issued_spec(),
            ) by {
                if j != idx as int {
                    assert(old(self).slots@[j] == self.slots@[j]);
                    assert(old(self).ghosts@[j as nat] == self.ghosts@[j as nat]);
                }
            }
        }
        Ok((sid, Tracked(out_fr)))
    }
}

// ---------------------------------------------------------------------------
// PullTable: Remote SubRange & Multi-Shard AssembledShards Pull Tracking
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PullId(pub u32);

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PullState {
    Free = 0,
    Active = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PullEntry {
    pub state: PullState,
    pub dst_slot: SlotId,
    pub dst_generation: u64,
    pub expected_bytes: u64,
    pub assembled_bytes: u64,
    pub shard_count: u32,
    pub last_ticket: Ticket,
}

pub tracked struct PullGhost {
    pub tracked version_binding: Option<VersionBinding>,
    pub ghost shards: Seq<ShardPiece>,
    pub ghost dst_ref: Option<SlotRef>,
}

pub open spec fn pull_entry_well_formed(
    e: PullEntry,
    g: PullGhost,
    ver_id: InstanceId,
    timelines: &TimelineTable,
) -> bool {
    match e.state {
        PullState::Free => g.version_binding is None,
        PullState::Active => {
            &&& e.expected_bytes > 0
            &&& e.assembled_bytes <= e.expected_bytes
            &&& timelines.valid_ticket(e.last_ticket)
            &&& g.shards.len() == e.shard_count
            &&& g.version_binding matches Some(vb) && vb.instance_id() == ver_id && vb.value().len()
                == e.expected_bytes
            &&& g.dst_ref matches Some(d) && d.is_full() && d.slot_len == e.expected_bytes
            &&& (e.shard_count == 0 ==> e.assembled_bytes == 0)
            &&& (e.shard_count > 0 ==> {
                &&& g.shards[0].dst_offset == 0
                &&& g.shards.last().dst_offset + g.shards.last().source_slot.sub_len
                    == e.assembled_bytes
                &&& forall|p: int|
                    0 <= p < g.shards.len() ==> (#[trigger] g.shards[p]).dst_offset
                        + g.shards[p].source_slot.sub_len <= e.assembled_bytes
                &&& forall|p: int, q: int|
                    0 <= p && q == p + 1 && q < g.shards.len() ==> (
                    #[trigger] g.shards[p]).dst_offset + g.shards[p].source_slot.sub_len == (
                    #[trigger] g.shards[q]).dst_offset
            })
        },
    }
}

pub struct PullTable {
    entries: Vec<PullEntry>,
    ghosts: Tracked<Map<nat, PullGhost>>,
}

impl PullTable {
    pub closed spec fn len_spec(&self) -> nat {
        self.entries@.len()
    }

    pub open spec fn valid_pull_id(&self, id: PullId) -> bool {
        (id.0 as nat) < self.len_spec()
    }

    pub closed spec fn entry_spec(&self, id: PullId) -> PullEntry {
        self.entries@[id.0 as int]
    }

    pub closed spec fn ghost_spec(&self, id: PullId) -> PullGhost {
        self.ghosts@[id.0 as nat]
    }

    pub closed spec fn well_formed(&self, ver_id: InstanceId, timelines: &TimelineTable) -> bool {
        &&& self.entries@.len() <= MAX_PULL_SLOTS
        &&& forall|i: nat| i < self.entries@.len() <==> #[trigger] self.ghosts@.contains_key(i)
        &&& forall|i: int|
            #![trigger self.entries@[i]]
            #![trigger self.ghosts@[i as nat]]
            0 <= i < self.entries@.len() ==> pull_entry_well_formed(
                self.entries@[i],
                self.ghosts@[i as nat],
                ver_id,
                timelines,
            )
    }

    pub proof fn lemma_preserve_timelines_monotone(
        &self,
        ver_id: InstanceId,
        before: &TimelineTable,
        after: &TimelineTable,
    )
        requires
            self.well_formed(ver_id, before),
            timelines_monotone(before, after),
        ensures
            self.well_formed(ver_id, after),
    {
        assert forall|i: int|
            #![trigger self.entries@[i]]
            #![trigger self.ghosts@[i as nat]]
            0 <= i < self.entries@.len() implies pull_entry_well_formed(
            self.entries@[i],
            self.ghosts@[i as nat],
            ver_id,
            after,
        ) by {
            let e = self.entries@[i];
            if e.state == PullState::Active {
                lemma_monotone_preserves_ticket(before, after, e.last_ticket);
            }
        }
    }

    pub fn new() -> (t: Self)
        ensures
            t.len_spec() == 0,
            forall|ver_id: InstanceId, tl: &TimelineTable| #[trigger] t.well_formed(ver_id, tl),
    {
        Self { entries: Vec::new(), ghosts: Tracked(Map::tracked_empty()) }
    }

    fn find_free_pull(&self) -> (idx: usize)
        ensures
            idx <= self.entries@.len(),
            idx < self.entries@.len() ==> self.entries@[idx as int].state == PullState::Free,
    {
        let len = self.entries.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.entries@.len(),
            decreases len - i,
        {
            if matches!(self.entries[i].state, PullState::Free) {
                return i;
            }
            i += 1;
        }
        len
    }

    pub fn start_pull(
        &mut self,
        dst_slot: SlotId,
        dst_generation: u64,
        expected_bytes: u64,
        Tracked(version_binding): Tracked<VersionBinding>,
        Ghost(dst_ref): Ghost<SlotRef>,
        Ghost(ver_id): Ghost<InstanceId>,
        Ghost(timelines): Ghost<&TimelineTable>,
    ) -> (r: Result<PullId, MonitorError>)
        requires
            old(self).well_formed(ver_id, timelines),
            version_binding.instance_id() == ver_id,
            version_binding.value().len() == expected_bytes,
            dst_ref.is_full(),
            dst_ref.slot_len == expected_bytes,
        ensures
            final(self).well_formed(ver_id, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(pid) => final(self).valid_pull_id(pid) && final(self).entry_spec(pid).state
                    == PullState::Active && final(self).entry_spec(pid).dst_slot == dst_slot
                    && final(self).entry_spec(pid).expected_bytes == expected_bytes,
            },
    {
        if expected_bytes == 0 {
            return Err(MonitorError::InvalidRange);
        }
        let len = self.entries.len();
        let idx = self.find_free_pull();
        if idx == len && len >= MAX_PULL_SLOTS {
            return Err(MonitorError::CapacityExhausted);
        }
        let entry = PullEntry {
            state: PullState::Active,
            dst_slot,
            dst_generation,
            expected_bytes,
            assembled_bytes: 0,
            shard_count: 0,
            last_ticket: Ticket::NONE,
        };
        if idx < len {
            self.entries.set(idx, entry);
        } else {
            self.entries.push(entry);
        }
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked pg = PullGhost {
                version_binding: Some(version_binding),
                shards: Seq::empty(),
                dst_ref: Some(dst_ref),
            };
            self.ghosts.borrow_mut().tracked_insert(idx as nat, pg);
            assert forall|j: int|
                #![trigger self.entries@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.entries@.len() implies pull_entry_well_formed(
                self.entries@[j],
                self.ghosts@[j as nat],
                ver_id,
                timelines,
            ) by {
                if j != idx as int {
                    assert(old(self).entries@[j] == self.entries@[j]);
                    assert(old(self).ghosts@[j as nat] == self.ghosts@[j as nat]);
                }
            }
        }
        Ok(PullId(idx as u32))
    }

    pub fn record_shard(
        &mut self,
        pull_id: PullId,
        dst_offset: u64,
        byte_len: u64,
        read_ticket: Ticket,
        Ghost(piece): Ghost<ShardPiece>,
        timelines: &TimelineTable,
        Ghost(ver_id): Ghost<InstanceId>,
    ) -> (r: Result<(), MonitorError>)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(ver_id, timelines),
            piece.dst_offset == dst_offset,
            piece.source_slot.sub_len == byte_len,
        ensures
            final(self).well_formed(ver_id, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok(()) => final(self).valid_pull_id(pull_id) && final(self).entry_spec(
                    pull_id,
                ).assembled_bytes == old(self).entry_spec(pull_id).assembled_bytes + byte_len
                    && final(self).entry_spec(pull_id).shard_count == old(self).entry_spec(
                    pull_id,
                ).shard_count + 1,
            },
    {
        let idx = pull_id.0 as usize;
        if idx >= self.entries.len() {
            return Err(MonitorError::InvalidGrant);
        }
        let mut e = self.entries[idx];
        if !matches!(e.state, PullState::Active) {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.contains_ticket(read_ticket) {
            return Err(MonitorError::InvalidTicket);
        }
        if byte_len == 0 || dst_offset != e.assembled_bytes || byte_len > e.expected_bytes
            - e.assembled_bytes || e.shard_count == u32::MAX {
            return Err(MonitorError::InvalidRange);
        }
        e.assembled_bytes = e.assembled_bytes + byte_len;
        e.shard_count = e.shard_count + 1;
        e.last_ticket = read_ticket;
        self.entries.set(idx, e);
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked mut pg = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            pg.shards = pg.shards.push(piece);
            self.ghosts.borrow_mut().tracked_insert(idx as nat, pg);
            assert forall|j: int|
                #![trigger self.entries@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.entries@.len() implies pull_entry_well_formed(
                self.entries@[j],
                self.ghosts@[j as nat],
                ver_id,
                timelines,
            ) by {
                if j != idx as int {
                    assert(old(self).entries@[j] == self.entries@[j]);
                    assert(old(self).ghosts@[j as nat] == self.ghosts@[j as nat]);
                }
            }
        }
        Ok(())
    }

    pub fn complete_pull(
        &mut self,
        pull_id: PullId,
        timelines: &TimelineTable,
        Ghost(ver_id): Ghost<InstanceId>,
    ) -> (r: Result<
        (SlotId, u64, Ticket, u32, Tracked<VersionBinding>, Ghost<Seq<ShardPiece>>),
        MonitorError,
    >)
        requires
            timelines.bounds_ok(),
            old(self).well_formed(ver_id, timelines),
        ensures
            final(self).well_formed(ver_id, timelines),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((dst, dgen, tk, count, vb, shards)) => {
                    &&& old(self).valid_pull_id(pull_id)
                    &&& old(self).entry_spec(pull_id).state == PullState::Active
                    &&& final(self).entry_spec(pull_id).state == PullState::Free
                    &&& dst == old(self).entry_spec(pull_id).dst_slot
                    &&& dgen == old(self).entry_spec(pull_id).dst_generation
                    &&& tk == old(self).entry_spec(pull_id).last_ticket
                    &&& timelines.retired(tk)
                    &&& count > 0
                    &&& vb@.instance_id() == ver_id
                    &&& shards@.len() == count
                    &&& crate::provenance::shards_contiguous(
                        old(self).ghost_spec(pull_id).dst_ref.unwrap(),
                        shards@,
                    )
                },
            },
    {
        let idx = pull_id.0 as usize;
        if idx >= self.entries.len() {
            return Err(MonitorError::InvalidGrant);
        }
        let mut e = self.entries[idx];
        if !matches!(e.state, PullState::Active) {
            return Err(MonitorError::InvalidState);
        }
        if e.shard_count == 0 || e.assembled_bytes != e.expected_bytes {
            return Err(MonitorError::InvalidState);
        }
        if !timelines.is_retired(e.last_ticket) {
            return Err(MonitorError::WouldConflict);
        }
        let dst = e.dst_slot;
        let dgen = e.dst_generation;
        let tk = e.last_ticket;
        let count = e.shard_count;
        e.state = PullState::Free;
        e.last_ticket = Ticket::NONE;
        self.entries.set(idx, e);
        let tracked out_vb: VersionBinding;
        let ghost out_shards: Seq<ShardPiece>;
        proof {
            broadcast use vstd::map::group_map_lemmas;

            let tracked old_pg = self.ghosts.borrow_mut().tracked_remove(idx as nat);
            out_vb = old_pg.version_binding.tracked_unwrap();
            out_shards = old_pg.shards;
            let tracked empty_pg = PullGhost {
                version_binding: None,
                shards: Seq::empty(),
                dst_ref: None,
            };
            self.ghosts.borrow_mut().tracked_insert(idx as nat, empty_pg);
            assert forall|j: int|
                #![trigger self.entries@[j]]
                #![trigger self.ghosts@[j as nat]]
                0 <= j < self.entries@.len() implies pull_entry_well_formed(
                self.entries@[j],
                self.ghosts@[j as nat],
                ver_id,
                timelines,
            ) by {
                if j != idx as int {
                    assert(old(self).entries@[j] == self.entries@[j]);
                    assert(old(self).ghosts@[j as nat] == self.ghosts@[j as nat]);
                }
            }
        }
        Ok((dst, dgen, tk, count, Tracked(out_vb), Ghost(out_shards)))
    }
}

} // verus!
