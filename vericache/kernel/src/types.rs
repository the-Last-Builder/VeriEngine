//! Core domain identifiers, slot states, ticket values, and error types.
use vstd::prelude::*;

verus! {

pub const MAX_TIMELINES: usize = 256;

pub const WINDOW_CAPACITY: u64 = 64;

pub const MAX_TICKET_SEQ: u64 = u64::MAX - WINDOW_CAPACITY - 1;

pub const MAX_ARENAS: usize = 256;

pub const MAX_TIERS: usize = 256;

pub const MAX_SLABS: usize = 256;

pub const MAX_SLOTS: usize = 1_048_576;

pub const MAX_FENCES: usize = 65_536;

pub const MAX_MW_SLOTS: usize = 65_536;

pub const MAX_PULL_SLOTS: usize = 65_536;

pub const INLINE_READ_TICKETS: usize = 4;

pub const FLAG_READ_OVERFLOW: u8 = 1;

pub const STATE_EMPTY: u8 = 0;

pub const STATE_MUTABLE: u8 = 1;

pub const STATE_SEALING: u8 = 2;

pub const STATE_PUBLISHED: u8 = 3;

pub const STATE_DRAINING: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenantId(pub u32);

impl TenantId {
    pub const DEFAULT: Self = Self(0);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaId(pub u16);

impl ArenaId {
    pub const DEFAULT: Self = Self(0);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierId(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierKind {
    Gpu,
    Dram,
    Nvme,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectKey(pub [u8; 32]);

impl ObjectKey {
    pub fn same_key(&self, other: &Self) -> (eq: bool)
        ensures
            eq == (*self == *other),
    {
        let mut i: usize = 0;
        while i < 32
            invariant
                i <= 32,
                forall|j: int| 0 <= j < i ==> self.0@[j] == other.0@[j],
            decreases 32 - i,
        {
            if self.0[i] != other.0[i] {
                assert(self.0@[i as int] != other.0@[i as int]);
                return false;
            }
            i += 1;
        }
        assert(self.0 =~= other.0);
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopedKey {
    pub tenant: TenantId,
    pub arena: ArenaId,
    pub key: ObjectKey,
}

impl ScopedKey {
    pub fn new(tenant: TenantId, arena: ArenaId, key: ObjectKey) -> (k: Self)
        ensures
            k == (ScopedKey { tenant, arena, key }),
    {
        ScopedKey { tenant, arena, key }
    }

    pub fn zero() -> (k: Self)
        ensures
            k.tenant == TenantId::DEFAULT,
            k.arena == ArenaId::DEFAULT,
    {
        ScopedKey { tenant: TenantId::DEFAULT, arena: ArenaId::DEFAULT, key: ObjectKey([0u8;32]) }
    }

    pub fn same_scoped_key(&self, other: &Self) -> (eq: bool)
        ensures
            eq == (*self == *other),
    {
        self.tenant.0 == other.tenant.0 && self.arena.0 == other.arena.0 && self.key.same_key(
            &other.key,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VersionId(pub u64);

impl VersionId {
    pub const NONE: Self = Self(0);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub timeline: u16,
    pub seq: u64,
}

impl Ticket {
    pub const NONE: Self = Self { timeline: 0, seq: 0 };

    pub open spec fn is_none_spec(self) -> bool {
        self.seq == 0 && self.timeline == 0
    }

    pub fn is_none(&self) -> (b: bool)
        ensures
            b == (*self == Ticket::NONE),
    {
        self.timeline == 0 && self.seq == 0
    }

    pub fn is_some(&self) -> (b: bool)
        ensures
            b == (*self != Ticket::NONE),
    {
        !self.is_none()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubRange {
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl SubRange {
    pub open spec fn well_formed(self, capacity: u64) -> bool {
        self.byte_offset <= capacity && self.byte_len <= capacity - self.byte_offset
    }

    pub fn full(capacity: u64) -> (r: Self)
        ensures
            r.byte_offset == 0,
            r.byte_len == capacity,
            r.well_formed(capacity),
    {
        SubRange { byte_offset: 0, byte_len: capacity }
    }

    pub fn is_valid_for(&self, capacity: u64) -> (ok: bool)
        ensures
            ok == self.well_formed(capacity),
    {
        self.byte_offset <= capacity && self.byte_len <= capacity - self.byte_offset
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabId(pub u16);

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    Empty = 0,
    Mutable = 1,
    Sealing = 2,
    Published = 3,
    Draining = 4,
}

impl SlotState {
    pub open spec fn to_u8_spec(self) -> u8 {
        match self {
            SlotState::Empty => STATE_EMPTY,
            SlotState::Mutable => STATE_MUTABLE,
            SlotState::Sealing => STATE_SEALING,
            SlotState::Published => STATE_PUBLISHED,
            SlotState::Draining => STATE_DRAINING,
        }
    }

    pub fn as_u8(self) -> (v: u8)
        ensures
            v == self.to_u8_spec(),
    {
        match self {
            SlotState::Empty => STATE_EMPTY,
            SlotState::Mutable => STATE_MUTABLE,
            SlotState::Sealing => STATE_SEALING,
            SlotState::Published => STATE_PUBLISHED,
            SlotState::Draining => STATE_DRAINING,
        }
    }

    pub fn from_u8(v: u8) -> (r: Option<Self>)
        ensures
            match r {
                Some(s) => s.to_u8_spec() == v,
                None => v > STATE_DRAINING,
            },
    {
        if v == STATE_EMPTY {
            Some(SlotState::Empty)
        } else if v == STATE_MUTABLE {
            Some(SlotState::Mutable)
        } else if v == STATE_SEALING {
            Some(SlotState::Sealing)
        } else if v == STATE_PUBLISHED {
            Some(SlotState::Published)
        } else if v == STATE_DRAINING {
            Some(SlotState::Draining)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitorError {
    InvalidArgument,
    NotFound,
    AlreadyExists,
    InvalidState,
    InvalidTicket,
    InvalidFence,
    InvalidTimeline,
    InvalidArena,
    InvalidTier,
    InvalidSlot,
    InvalidSlab,
    InvalidRange,
    CapacityExhausted,
    SequenceExhausted,
    WouldConflict,
    SlotInUse,
    SlotNotReclaimable,
    TenantMismatch,
    InvalidGrant,
    WireDecodeError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaDescriptor {
    pub id: ArenaId,
    pub slot_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierDescriptor {
    pub id: TierId,
    pub arena: ArenaId,
    pub kind: TierKind,
    pub device_id: u32,
    pub slot_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierStats {
    pub total_slots: u32,
    pub empty_slots: u32,
    pub mutable_slots: u32,
    pub sealing_slots: u32,
    pub published_slots: u32,
    pub draining_slots: u32,
}

} // verus!
