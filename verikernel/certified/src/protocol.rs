//! Shared ownership for canonical warpgroup pipelines. Register facts describe a generic
//! iteration: a shared address has the form `region + offset + slot * stride`.
use super::spec_sem::aligned_bytes;
use super::sym_int::tma_align;
use super::types::*;
#[cfg(verus_only)]
use super::{spec_sem::spec_aligned_bytes, sym_int::spec_tma_align};
use crate::concurrency::*;
use crate::swizzle::check_swizzle_layout;
#[cfg(verus_only)]
use crate::swizzle::swizzle_geometry_valid;
use vstd::prelude::*;

verus! {

/// The generic loop iteration uses the slot register as its symbolic stage identifier.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SmemSliceState {
    Uninit,
    ProducerWriting { stage: u32 },
    InFlightTma { mbar_region: u32, stage: u32 },
    ConsumerReadable { epoch_step: u32 },
    InFlightWgmma { group_depth: u32 },
    EpilogueOwned,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct VerifiedTileView {
    pub slice: StageSliceWitness,
    pub producer_verified: bool,
    pub consumer_verified: bool,
}

#[derive(PartialEq, Eq, Debug)]
pub struct ProtocolCertificate {
    pub drf_proved: bool,
    pub ring_stages: u32,
    pub q_loaded: bool,
    pub tile_views: Vec<VerifiedTileView>,
    pub epilogue_fenced: bool,
    pub bulk_drained: bool,
}

fn failure(site: u32, code: RejectCode) -> CheckRejection {
    let domain = match code {
        RejectCode::InvalidTensorMap
        | RejectCode::SharedOutOfBounds
        | RejectCode::SharedAlignmentViolation
        | RejectCode::SharedDataRace
        | RejectCode::SharedUninitRead
        | RejectCode::SwizzleLayoutMismatch => CheckDomain::Memory,
        RejectCode::FragmentCoordMismatch
        | RejectCode::ReductionCoverageDuplicate => CheckDomain::Functional,
        _ => CheckDomain::Sync,
    };
    reject(RejectVerdict::Fail, domain, site, code)
}

spec fn spec_wide(a: u32, b: u32) -> u64 {
    (a * b) as u64
}

fn wide(a: u32, b: u32) -> (res: u64)
    ensures
        res <= u64::MAX - u32::MAX as u64,
        res == a * b,
    returns
        spec_wide(a, b),
{
    assert(0 <= a * b <= u64::MAX - u32::MAX as u64) by (nonlinear_arith);
    a as u64 * b as u64
}

// A compact, disjoint numbering of 16-byte shared-memory chunks for the epilogue write set.
#[derive(Copy, Clone)]
struct Region {
    static_base: u32,
    bytes: u32,
    align: u32,
    dynamic: bool,
    first: u32,
}

#[derive(Copy, Clone)]
struct Regions {
    found: Option<Region>,
    static_bytes: u32,
    chunks: u32,
    has_extern: bool,
    valid: bool,
}

spec fn spec_extend_regions(r: Regions, d: &CoreSharedDecl, dynamic: u32, id: u32) -> Regions {
    let size = if d.is_extern {
        dynamic as u64
    } else {
        spec_wide(d.elem_bytes, d.count)
    };
    let bytes = if size <= 262144 {
        size as u32
    } else {
        0
    };
    let first = if r.chunks <= 16384 {
        r.chunks
    } else {
        0
    };
    let selected = d.region_id == id;
    let base = spec_aligned_bytes(r.static_bytes as int, d.align_bytes);
    let end = if d.is_extern {
        r.static_bytes as int
    } else {
        base + bytes
    };
    Regions {
        static_bytes: end as u32,
        found: if selected {
            Some(
                Region {
                    static_base: base as u32,
                    bytes,
                    align: d.align_bytes,
                    dynamic: d.is_extern,
                    first,
                },
            )
        } else {
            r.found
        },
        chunks: (first + (bytes + 15) / 16) as u32,
        has_extern: r.has_extern || d.is_extern,
        valid: r.valid && d.align_bytes > 0 && end <= u32::MAX as u64 && bytes > 0 && r.chunks
            <= 16384 && (!selected || r.found.is_none()) && (!d.is_extern || !r.has_extern)
            && match d.elem_kind {
            SharedElemKind::B8 => d.elem_bytes == 1,
            SharedElemKind::B64 => d.elem_bytes == 8,
            _ => d.elem_bytes == 4,
        },
    }
}

fn extend_regions(r: Regions, d: &CoreSharedDecl, dynamic: u32, id: u32) -> Regions
    returns
        spec_extend_regions(r, d, dynamic, id),
{
    let size = if d.is_extern {
        dynamic as u64
    } else {
        wide(d.elem_bytes, d.count)
    };
    let bytes = if size <= 262144 {
        size as u32
    } else {
        0
    };
    let first = if r.chunks <= 16384 {
        r.chunks
    } else {
        0
    };
    let selected = d.region_id == id;
    let base = aligned_bytes(r.static_bytes, d.align_bytes);
    let end = if d.is_extern {
        r.static_bytes as u64
    } else {
        base + bytes as u64
    };
    Regions {
        static_bytes: end as u32,
        found: if selected {
            Some(
                Region {
                    static_base: base as u32,
                    bytes,
                    align: d.align_bytes,
                    dynamic: d.is_extern,
                    first,
                },
            )
        } else {
            r.found
        },
        chunks: first + (bytes + 15) / 16,
        has_extern: r.has_extern || d.is_extern,
        valid: r.valid && d.align_bytes > 0 && end <= u32::MAX as u64 && bytes > 0 && r.chunks
            <= 16384 && (!selected || r.found.is_none()) && (!d.is_extern || !r.has_extern)
            && match d.elem_kind {
            SharedElemKind::B8 => d.elem_bytes == 1,
            SharedElemKind::B64 => d.elem_bytes == 8,
            _ => d.elem_bytes == 4,
        },
    }
}

spec fn spec_regions(l: &CoreLaunch, id: u32, n: nat) -> Regions
    decreases n,
{
    if n == 0 {
        Regions { found: None, static_bytes: 0, chunks: 0, has_extern: false, valid: true }
    } else {
        spec_extend_regions(
            spec_regions(l, id, (n - 1) as nat),
            &l.shared_regions@[n - 1],
            l.dynamic_smem_bytes,
            id,
        )
    }
}

spec fn spec_region(l: &CoreLaunch, id: u32) -> Option<Region> {
    ({
        let r = spec_regions(l, id, l.shared_regions@.len());
        if r.valid && r.chunks <= 16384 {
            r.found
        } else {
            None
        }
    })
}

fn region(l: &CoreLaunch, id: u32) -> Option<Region>
    returns
        spec_region(l, id),
{
    let mut r = Regions { found: None, static_bytes: 0, chunks: 0, has_extern: false, valid: true };
    let mut i = 0usize;
    while i < l.shared_regions.len()
        invariant
            i <= l.shared_regions.len(),
            r == spec_regions(l, id, i as nat),
        decreases l.shared_regions.len() - i,
    {
        r = extend_regions(r, &l.shared_regions[i], l.dynamic_smem_bytes, id);
        i += 1;
    }
    if r.valid && r.chunks <= 16384 {
        r.found
    } else {
        None
    }
}

spec fn spec_barrier_array(l: &CoreLaunch, id: u32, count: u32) -> bool {
    match spec_region(l, id) {
        Some(r) => !r.dynamic && r.align >= 16 && r.align % 16 == 0 && r.bytes / 8 >= count,
        None => false,
    }
}

fn barrier_array(l: &CoreLaunch, id: u32, count: u32) -> bool
    returns
        spec_barrier_array(l, id, count),
{
    match region(l, id) {
        Some(r) => !r.dynamic && r.align >= 16 && r.align % 16 == 0 && r.bytes / 8 >= count,
        None => false,
    }
}

spec fn spec_alignment(k: SwizzleKind) -> u32 {
    match k {
        SwizzleKind::Xor128B => 128u32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor32B => 32,
        _ => 16,
    }
}

fn alignment(k: SwizzleKind) -> u32
    returns
        spec_alignment(k),
{
    match k {
        SwizzleKind::Xor128B => 128u32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor32B => 32,
        _ => 16,
    }
}

spec fn spec_offset(s: StageSliceWitness, slot: u32) -> u64 {
    (s.base_offset + slot * s.stage_stride) as u64
}

fn offset(s: StageSliceWitness, slot: u32) -> u64
    returns
        spec_offset(s, slot),
{
    s.base_offset as u64 + wide(slot, s.stage_stride)
}

spec fn spec_separate(a: StageSliceWitness, i: u32, b: StageSliceWitness, j: u32) -> bool {
    a.smem_region_id != b.smem_region_id || spec_offset(a, i) + a.tile_bytes <= spec_offset(b, j)
        || spec_offset(b, j) + b.tile_bytes <= spec_offset(a, i)
}

fn separate(a: StageSliceWitness, i: u32, b: StageSliceWitness, j: u32) -> bool
    returns
        spec_separate(a, i, b, j),
{
    a.smem_region_id != b.smem_region_id || (offset(a, i) <= offset(b, j) && offset(b, j) - offset(
        a,
        i,
    ) >= a.tile_bytes as u64) || (offset(b, j) <= offset(a, i) && offset(a, i) - offset(b, j)
        >= b.tile_bytes as u64)
}

spec fn disjoint(a: StageSliceWitness, n: u32, b: StageSliceWitness, m: u32) -> bool {
    forall|i: u32, j: u32| i < n && j < m ==> #[trigger] spec_separate(a, i, b, j)
}

fn check_disjoint(a: StageSliceWitness, n: u32, b: StageSliceWitness, m: u32) -> (ok: bool)
    ensures
        ok ==> disjoint(a, n, b, m),
{
    let mut i = 0u32;
    while i < n
        invariant
            forall|k: u32, j: u32| k < i && j < m ==> #[trigger] spec_separate(a, k, b, j),
        decreases n - i,
    {
        let mut j = 0u32;
        while j < m
            invariant
                forall|k: u32| k < j ==> #[trigger] spec_separate(a, i, b, k),
            decreases m - j,
        {
            if !separate(a, i, b, j) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

spec fn slice_valid(l: &CoreLaunch, s: StageSliceWitness, n: u32) -> bool {
    let align = spec_alignment(s.swizzle);
    &&& s.tile_bytes == s.logical_rows * (s.logical_cols * 2)
    &&& swizzle_geometry_valid(s.swizzle, s.logical_rows as int, s.logical_cols * 2)
    &&& s.base_offset % align == 0
    &&& n == 1 || (s.stage_stride % align == 0 && s.stage_stride >= s.tile_bytes)
    &&& match spec_region(l, s.smem_region_id) {
        Some(r) => r.align >= align && r.align % align == 0 && spec_offset(s, (n - 1) as u32)
            + s.tile_bytes <= r.bytes,
        None => false,
    }
}

fn check_slice(l: &CoreLaunch, s: StageSliceWitness, n: u32) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> slice_valid(l, s, n),
{
    let align = alignment(s.swizzle);
    let r = match region(l, s.smem_region_id) {
        Some(r) => r,
        None => return Err(failure(0, RejectCode::SharedOutOfBounds)),
    };
    if n == 0 || s.tile_bytes == 0 || s.tile_bytes > r.bytes || offset(s, n - 1) > (r.bytes
        - s.tile_bytes) as u64 {
        return Err(failure(0, RejectCode::SharedOutOfBounds));
    }
    if n > 1 && s.stage_stride < s.tile_bytes {
        return Err(failure(0, RejectCode::SharedDataRace));
    }
    if align == 0 || r.align < align || r.align % align != 0 || s.base_offset % align != 0 || (n > 1
        && s.stage_stride % align != 0) {
        return Err(failure(0, RejectCode::SharedAlignmentViolation));
    }
    if s.logical_cols > 131072 {
        return Err(failure(0, RejectCode::SwizzleLayoutMismatch));
    }
    let row = s.logical_cols * 2;
    if wide(s.logical_rows, row) != s.tile_bytes as u64 || check_swizzle_layout(
        s.swizzle,
        s.logical_rows,
        row,
        0,
    ).is_err() {
        return Err(failure(0, RejectCode::SwizzleLayoutMismatch));
    }
    Ok(())
}

pub open spec fn tx_sum(s: Seq<StageSliceWitness>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        tx_sum(s, (n - 1) as nat) + s[n - 1].tile_bytes
    }
}

spec fn tiles_valid(
    l: &CoreLaunch,
    r: &RingChannelWitness,
    s: Seq<StageSliceWitness>,
    n: u32,
    tx: u32,
) -> bool {
    &&& s.len() > 0 && tx_sum(s, s.len()) == tx
    &&& forall|i: int|
        0 <= i < s.len() ==> slice_valid(l, #[trigger] s[i], n) && s[i].smem_region_id
            != r.full_mb_region && s[i].smem_region_id != r.empty_mb_region
    &&& forall|i: int, j: int|
        0 <= j < i < s.len() ==> disjoint(#[trigger] s[i], n, #[trigger] s[j], n)
}

fn check_tiles(
    l: &CoreLaunch,
    r: &RingChannelWitness,
    s: &Vec<StageSliceWitness>,
    n: u32,
    tx: u32,
) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> tiles_valid(l, r, s@, n, tx),
{
    let mut i = 0usize;
    let mut sum = 0u32;
    while i < s.len()
        invariant
            i <= s.len(),
            sum == tx_sum(s@, i as nat),
            forall|k: int|
                0 <= k < i ==> slice_valid(l, #[trigger] s@[k], n) && s@[k].smem_region_id
                    != r.full_mb_region && s@[k].smem_region_id != r.empty_mb_region,
            forall|k: int, j: int|
                0 <= j < k < i ==> disjoint(#[trigger] s@[k], n, #[trigger] s@[j], n),
        decreases s.len() - i,
    {
        let a = s[i];
        check_slice(l, a, n)?;
        if a.smem_region_id == r.full_mb_region || a.smem_region_id == r.empty_mb_region {
            return Err(failure(0, RejectCode::SharedDataRace));
        }
        let mut j = 0usize;
        while j < i
            invariant
                i < s.len(),
                forall|k: int| 0 <= k < j ==> disjoint(a, n, #[trigger] s@[k], n),
            decreases i - j,
        {
            if !check_disjoint(a, n, s[j], n) {
                return Err(failure(0, RejectCode::SharedDataRace));
            }
            j += 1;
        }
        if a.tile_bytes > u32::MAX - sum {
            return Err(failure(0, RejectCode::MbarrierTxBytesMismatch));
        }
        sum += a.tile_bytes;
        i += 1;
    }
    if sum != tx || i == 0 {
        return Err(failure(0, RejectCode::MbarrierTxBytesMismatch));
    }
    Ok(())
}

pub closed spec fn spec_ring_layout(l: &CoreLaunch, r: &RingChannelWitness) -> bool {
    &&& r.n_stages > 0 && r.full_mb_region != r.empty_mb_region
    &&& spec_barrier_array(l, r.full_mb_region, r.n_stages) && spec_barrier_array(
        l,
        r.empty_mb_region,
        r.n_stages,
    )
    &&& l.block[1] == 1 && l.block[2] == 1 && l.block[0] == r.consumer_threads + 128
    &&& r.consumer_threads > 0 && r.consumer_threads % 128 == 0 && l.block[0] <= 1024
    &&& tiles_valid(l, r, r.slices@, r.n_stages, r.stage_tx_bytes)
}

pub fn check_ring_layout(launch: &CoreLaunch, ring: &RingChannelWitness) -> (res: Result<
    (),
    CheckRejection,
>)
    ensures
        res is Ok ==> spec_ring_layout(launch, ring),
{
    if ring.n_stages == 0 || ring.full_mb_region == ring.empty_mb_region || !barrier_array(
        launch,
        ring.full_mb_region,
        ring.n_stages,
    ) || !barrier_array(launch, ring.empty_mb_region, ring.n_stages) || launch.block[1] != 1
        || launch.block[2] != 1 || launch.block[0] > 1024 || ring.consumer_threads == 0
        || ring.consumer_threads > 896 || ring.consumer_threads % 128 != 0 || launch.block[0]
        != ring.consumer_threads + 128 {
        return Err(failure(0, RejectCode::MbarrierProtocolViolation));
    }
    check_tiles(launch, ring, &ring.slices, ring.n_stages, ring.stage_tx_bytes)
}

type Query<'a> = Option<(u32, u32, &'a Vec<StageSliceWitness>)>;

spec fn query_valid(l: &CoreLaunch, r: &RingChannelWitness, q: Query) -> bool {
    match q {
        None => true,
        Some((id, tx, s)) => {
            &&& id != r.full_mb_region && id != r.empty_mb_region && spec_barrier_array(l, id, 1)
            &&& tiles_valid(l, r, s@, 1, tx)
            &&& forall|i: int| 0 <= i < s.len() ==> (#[trigger] s@[i]).smem_region_id != id
            &&& forall|j: int|
                0 <= j < r.slices.len() ==> (#[trigger] r.slices@[j]).smem_region_id != id
            &&& forall|i: int, j: int|
                0 <= i < s.len() && 0 <= j < r.slices.len() ==> disjoint(
                    #[trigger] s@[i],
                    1,
                    #[trigger] r.slices@[j],
                    r.n_stages,
                )
        },
    }
}

fn check_query(l: &CoreLaunch, r: &RingChannelWitness, q: Query) -> (res: Result<
    (),
    CheckRejection,
>)
    ensures
        res is Ok ==> query_valid(l, r, q),
{
    if let Some((id, tx, s)) = q {
        if id == r.full_mb_region || id == r.empty_mb_region || !barrier_array(l, id, 1) {
            return Err(failure(0, RejectCode::MbarrierProtocolViolation));
        }
        check_tiles(l, r, s, 1, tx)?;
        let mut i = 0usize;
        while i < s.len()
            invariant
                i <= s.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] s@[k]).smem_region_id != id,
                i > 0 ==> forall|j: int|
                    0 <= j < r.slices.len() ==> (#[trigger] r.slices@[j]).smem_region_id != id,
                forall|k: int, j: int|
                    0 <= k < i && 0 <= j < r.slices.len() ==> disjoint(
                        #[trigger] s@[k],
                        1,
                        #[trigger] r.slices@[j],
                        r.n_stages,
                    ),
            decreases s.len() - i,
        {
            if s[i].smem_region_id == id {
                return Err(failure(0, RejectCode::SharedDataRace));
            }
            let mut j = 0usize;
            while j < r.slices.len()
                invariant
                    i < s.len(),
                    forall|k: int|
                        0 <= k < j ==> (#[trigger] r.slices@[k]).smem_region_id != id && disjoint(
                            s@[i as int],
                            1,
                            r.slices@[k],
                            r.n_stages,
                        ),
                decreases r.slices.len() - j,
            {
                if r.slices[j].smem_region_id == id || !check_disjoint(
                    s[i],
                    1,
                    r.slices[j],
                    r.n_stages,
                ) {
                    return Err(failure(0, RejectCode::SharedDataRace));
                }
                j += 1;
            }
            i += 1;
        }
    }
    Ok(())
}

// The producer elects thread zero. The remaining complete warpgroups each submit 128 arrivals.
pub open spec fn partition_valid(
    l: &CoreLaunch,
    r: &RingChannelWitness,
    p: u32,
    w: &Vec<u32>,
) -> bool {
    &&& p == 0 && w.len() * 128 == r.consumer_threads && l.block[0] == (w.len() + 1) * 128
    &&& forall|k: int| 0 <= k < w.len() ==> 1 <= #[trigger] w@[k] <= w.len()
    &&& forall|j: int, k: int| 0 <= j < k < w.len() ==> #[trigger] w@[j] != #[trigger] w@[k]
}

fn partition(l: &CoreLaunch, r: &RingChannelWitness, p: u32, w: &Vec<u32>) -> (ok: bool)
    ensures
        ok ==> partition_valid(l, r, p, w),
{
    if p != 0 || w.len() > 7 || w.len() as u32 * 128 != r.consumer_threads || l.block[0] != (
    w.len() as u32 + 1) * 128 {
        return false;
    }
    let mut counts = Vec::new();
    let mut i = 0usize;
    while i < w.len()
        invariant
            i <= w.len() <= 7,
            forall|k: int| 0 <= k < i ==> 1 <= #[trigger] w@[k] <= w.len(),
            forall|j: int, k: int| 0 <= j < k < i ==> #[trigger] w@[j] != #[trigger] w@[k],
        decreases w.len() - i,
    {
        if w[i] == 0 || w[i] > w.len() as u32 {
            return false;
        }
        let mut j = 0usize;
        while j < i
            invariant
                i < w.len(),
                forall|k: int| 0 <= k < j ==> #[trigger] w@[k] != w@[i as int],
            decreases i - j,
        {
            if w[j] == w[i] {
                return false;
            }
            j += 1;
        }
        counts.push(128u32);
        i += 1;
    }
    check_named_barrier_partition(1, l.block[0], r.consumer_threads, &counts, true)
}

#[derive(Copy,Clone)]
struct Pipeline<'a> {
    launch: &'a CoreLaunch,
    ring: &'a RingChannelWitness,
    query: Query<'a>,
    wgmma: bool,
}

#[derive(Copy,Clone)]
struct Address {
    // Lane-derived offsets are permitted for matrix traffic, never for barrier or descriptor bases.
    varying: bool,
    region: u32,
    offset: u32,
    stride: u32,
}

#[derive(Copy,Clone)]
enum Value {
    Free,
    Unknown,
    Uniform,
    UniformOffset(u32, u32),
    IvOffset(u32),
    Tid,
    Group,
    Number(u32),
    Literal(u32),
    Initial(u32),
    ThreadZero,
    Producer,
    Consumers,
    FirstGroup,
    Slot,
    Parity,
    Next,
    Wrap,
    Flipped,
    Scaled(u32),
    Shared(Address),
    Units(Address),
    Masked(Address),
    Low(Address),
    Descriptor(Address),
    Tensor(u32),
}

#[derive(Copy,Clone,PartialEq,Eq)]
enum Scope {
    Root,
    Init,
    Query,
    Producer,
    Consumer,
    ProduceLoop,
    ConsumeLoop,
    Load,
    Mask,
    Reuse,
    Export,
}

#[derive(Copy,Clone)]
struct Fact {
    scope: Scope,
    branch: u32,
    value: Value,
}

#[derive(Copy,Clone,PartialEq,Eq)]
enum Progress {
    Start,
    Init,
    Released,
    JoinInit,
    Query,
    QueryLoad,
    QueryWait,
    Split,
    Producer,
    WaitEmpty,
    Claim,
    Expect,
    Loading,
    ProduceAdvance,
    ProducerDone,
    Consumer,
    WaitFull,
    Reading,
    ConsumeAdvance,
    ConsumerDone,
    Joined,
    Reuse,
    Writing,
    Written,
    Proxy,
    Fenced,
    Export,
    Storing { buf: u32 },
    Committed,
    Drained,
    Done,
}

#[derive(Copy,Clone)]
struct Control {
    scope: Scope,
    progress: Progress,
    ownership: SmemSliceState,
    count: usize,
    branch: u32,
    limit: u32,
    step: u32,
    slot: u32,
    parity: u32,
    iv: u32,
    advanced: u32,
    elected_loop: bool,
    fence: bool,
    issued: bool,
    read: bool,
    wrote: bool,
}

spec fn spec_start() -> Control {
    Control {
        scope: Scope::Root,
        progress: Progress::Start,
        ownership: SmemSliceState::Uninit,
        count: 0,
        branch: 0,
        limit: 0,
        step: 0,
        slot: 0,
        parity: 0,
        iv: 0,
        advanced: 0,
        elected_loop: false,
        fence: false,
        issued: false,
        read: false,
        wrote: false,
    }
}

fn start() -> Control
    returns
        spec_start(),
{
    Control {
        scope: Scope::Root,
        progress: Progress::Start,
        ownership: SmemSliceState::Uninit,
        count: 0,
        branch: 0,
        limit: 0,
        step: 0,
        slot: 0,
        parity: 0,
        iv: 0,
        advanced: 0,
        elected_loop: false,
        fence: false,
        issued: false,
        read: false,
        wrote: false,
    }
}

spec fn spec_accessible(from: Scope, to: Scope) -> bool {
    match from {
        Scope::Root => true,
        Scope::Producer => matches!(to, Scope::Producer | Scope::ProduceLoop | Scope::Load),
        Scope::Consumer => matches!(to, Scope::Consumer | Scope::ConsumeLoop | Scope::Mask),
        Scope::ProduceLoop => matches!(to, Scope::ProduceLoop | Scope::Load),
        Scope::ConsumeLoop => matches!(to, Scope::ConsumeLoop | Scope::Mask),
        Scope::Init => matches!(to, Scope::Init),
        Scope::Query => matches!(to, Scope::Query),
        Scope::Load => matches!(to, Scope::Load),
        Scope::Mask => false,
        Scope::Reuse => matches!(to, Scope::Reuse),
        Scope::Export => matches!(to, Scope::Export),
    }
}

fn accessible(from: Scope, to: Scope) -> bool
    returns
        spec_accessible(from, to),
{
    match from {
        Scope::Root => true,
        Scope::Producer => matches!(to, Scope::Producer | Scope::ProduceLoop | Scope::Load),
        Scope::Consumer => matches!(to, Scope::Consumer | Scope::ConsumeLoop | Scope::Mask),
        Scope::ProduceLoop => matches!(to, Scope::ProduceLoop | Scope::Load),
        Scope::ConsumeLoop => matches!(to, Scope::ConsumeLoop | Scope::Mask),
        Scope::Init => matches!(to, Scope::Init),
        Scope::Query => matches!(to, Scope::Query),
        Scope::Load => matches!(to, Scope::Load),
        Scope::Mask => false,
        Scope::Reuse => matches!(to, Scope::Reuse),
        Scope::Export => matches!(to, Scope::Export),
    }
}

spec fn spec_key(id: u32, bank: u32) -> usize {
    if id < 4096 && bank < 3 {
        (bank * 4096 + id) as usize
    } else {
        12288usize
    }
}

fn key(id: u32, bank: u32) -> usize
    returns
        spec_key(id, bank),
{
    if id < 4096 && bank < 3 {
        (bank * 4096 + id) as usize
    } else {
        12288usize
    }
}

spec fn spec_item<T: Copy>(v: &Vec<T>, i: usize) -> T {
    v@[i as int]
}

fn item<T: Copy>(v: &Vec<T>, i: usize) -> T
    requires
        i < v.len(),
    returns
        spec_item(v, i),
{
    v[i]
}

spec fn spec_get(regs: &Vec<Fact>, c: Control, id: u32, bank: u32) -> Value {
    let i = spec_key(id, bank);
    if i < regs.len() {
        let fact = spec_item(regs, i);
        if !spec_accessible(fact.scope, c.scope) || (fact.branch != 0 && fact.branch != c.branch)
            || (matches!(c.progress,Progress::ConsumerDone | Progress::ProducerDone) && bank == 0
            && (id == c.slot || id == c.parity || id == c.iv)) {
            Value::Unknown
        } else if bank == 0
            && matches!(c.scope,Scope::ProduceLoop | Scope::Load | Scope::ConsumeLoop | Scope::Mask) {
            if id == c.slot {
                Value::Slot
            } else if id == c.parity {
                Value::Parity
            } else if id == c.iv {
                Value::IvOffset(0)
            } else {
                fact.value
            }
        } else {
            fact.value
        }
    } else {
        Value::Unknown
    }
}

fn get(regs: &Vec<Fact>, c: Control, id: u32, bank: u32) -> Value
    returns
        spec_get(regs, c, id, bank),
{
    let i = key(id, bank);
    if i < regs.len() {
        let fact = item(regs, i);
        if !accessible(fact.scope, c.scope) || (fact.branch != 0 && fact.branch != c.branch) || (
        matches!(c.progress,Progress::ConsumerDone | Progress::ProducerDone) && bank == 0 && (id
            == c.slot || id == c.parity || id == c.iv)) {
            Value::Unknown
        } else if bank == 0
            && matches!(c.scope,Scope::ProduceLoop | Scope::Load | Scope::ConsumeLoop | Scope::Mask) {
            if id == c.slot {
                Value::Slot
            } else if id == c.parity {
                Value::Parity
            } else if id == c.iv {
                Value::IvOffset(0)
            } else {
                fact.value
            }
        } else {
            fact.value
        }
    } else {
        Value::Unknown
    }
}

spec fn spec_arg(regs: &Vec<Fact>, c: Control, op: U32Operand) -> Value {
    match op {
        U32Operand::Imm { val } => Value::Number(val),
        U32Operand::Reg { reg } => spec_get(regs, c, reg.id, 0),
    }
}

fn arg(regs: &Vec<Fact>, c: Control, op: U32Operand) -> Value
    returns
        spec_arg(regs, c, op),
{
    match op {
        U32Operand::Imm { val } => Value::Number(val),
        U32Operand::Reg { reg } => get(regs, c, reg.id, 0),
    }
}

spec fn spec_number(v: Value, tid: u32) -> Value {
    match v {
        Value::Tid => Value::Number(tid),
        Value::Group => Value::Number(tid / 128),
        _ => v,
    }
}

fn number(v: Value, tid: u32) -> Value
    returns
        spec_number(v, tid),
{
    match v {
        Value::Tid => Value::Number(tid),
        Value::Group => Value::Number(tid / 128),
        _ => v,
    }
}

spec fn spec_uniform(v: Value) -> bool {
    matches!(v,Value::Uniform | Value::UniformOffset(..) | Value::Literal(_))
}

fn uniform(v: Value) -> bool
    returns
        spec_uniform(v),
{
    matches!(v,Value::Uniform | Value::UniformOffset(..) | Value::Literal(_))
}

spec fn spec_add(a: Value, b: Value, immediate: bool, src: u32) -> Value {
    match (a, b) {
        (Value::Slot, Value::Number(1)) if immediate => Value::Next,
        (V::IvOffset(k), V::Number(d)) if immediate && d <= u32::MAX - k => V::IvOffset(
            (k + d) as u32,
        ),
        (V::Uniform, V::Number(d)) if immediate => V::UniformOffset(src, d),
        (V::UniformOffset(root, k), V::Number(d)) if immediate && d <= u32::MAX
            - k => V::UniformOffset(root, (k + d) as u32),
        (Value::Shared(x), Value::Scaled(s)) if x.stride == 0 => Value::Shared(
            Address { stride: s, ..x },
        ),
        (Value::Shared(x), Value::Number(d)) if d <= u32::MAX - x.offset => Value::Shared(
            Address { offset: (x.offset + d) as u32, varying: x.varying || !immediate, ..x },
        ),
        (Value::Number(x), Value::Number(y)) if y <= u32::MAX - x => Value::Number((x + y) as u32),
        _ => if spec_uniform(a) && (immediate || spec_uniform(b)) {
            Value::Uniform
        } else {
            Value::Unknown
        },
    }
}

fn add(a: Value, b: Value, immediate: bool, src: u32) -> Value
    returns
        spec_add(a, b, immediate, src),
{
    match (a, b) {
        (Value::Slot, Value::Number(1)) if immediate => Value::Next,
        (V::IvOffset(k), V::Number(d)) if immediate && d <= u32::MAX - k => V::IvOffset(k + d),
        (V::Uniform, V::Number(d)) if immediate => V::UniformOffset(src, d),
        (V::UniformOffset(root, k), V::Number(d)) if immediate && d <= u32::MAX
            - k => V::UniformOffset(root, k + d),
        (Value::Shared(x), Value::Scaled(s)) if x.stride == 0 => Value::Shared(
            Address { stride: s, ..x },
        ),
        (Value::Shared(x), Value::Number(d)) if d <= u32::MAX - x.offset => Value::Shared(
            Address { offset: x.offset + d, varying: x.varying || !immediate, ..x },
        ),
        (Value::Number(x), Value::Number(y)) if y <= u32::MAX - x => Value::Number(x + y),
        _ => if uniform(a) && (immediate || uniform(b)) {
            Value::Uniform
        } else {
            Value::Unknown
        },
    }
}

spec fn spec_scale(a: Value, b: u32) -> Value {
    match a {
        Value::Slot => Value::Scaled(b),
        Value::Number(n) if spec_wide(n, b) <= u32::MAX as u64 => Value::Number(
            spec_wide(n, b) as u32,
        ),
        Value::Uniform | Value::UniformOffset(..) => Value::Uniform,
        _ => Value::Unknown,
    }
}

fn scale(a: Value, b: u32) -> Value
    returns
        spec_scale(a, b),
{
    match a {
        Value::Slot => Value::Scaled(b),
        Value::Number(n) if wide(n, b) <= u32::MAX as u64 => Value::Number(wide(n, b) as u32),
        Value::Uniform | Value::UniformOffset(..) => Value::Uniform,
        _ => Value::Unknown,
    }
}

spec fn spec_shift_right(a: Value, s: u32, tid: u32) -> Value {
    match (a, s) {
        (Value::Tid, 7) => Value::Group,
        (Value::Shared(x), 4) if x.offset % 16 == 0 => Value::Units(x),
        _ => match spec_number(a, tid) {
            Value::Number(n) if s < 32 => Value::Number(n >> s),
            Value::Uniform | Value::UniformOffset(..) => Value::Uniform,
            _ => Value::Unknown,
        },
    }
}

fn shift_right(a: Value, s: u32, tid: u32) -> Value
    returns
        spec_shift_right(a, s, tid),
{
    match (a, s) {
        (Value::Tid, 7) => Value::Group,
        (Value::Shared(x), 4) if x.offset % 16 == 0 => Value::Units(x),
        _ => match number(a, tid) {
            Value::Number(n) if s < 32 => Value::Number(n >> s),
            Value::Uniform | Value::UniformOffset(..) => Value::Uniform,
            _ => Value::Unknown,
        },
    }
}

spec fn spec_xor(l: &CoreLaunch, a: Value, b: Value) -> Value {
    match (a, b) {
        (Value::Parity, Value::Number(1)) => Value::Flipped,
        (Value::Shared(x), Value::Number(mask)) if mask < 128 && x.stride % 128 == 0
            && matches!(spec_region(l,x.region),Some(r) if r.align%128==0) => Value::Shared(
            Address { offset: x.offset ^ mask, varying: true, ..x },
        ),
        (Value::Number(x), Value::Number(y)) => Value::Number(x ^ y),
        _ => Value::Unknown,
    }
}

fn xor(l: &CoreLaunch, a: Value, b: Value) -> Value
    returns
        spec_xor(l, a, b),
{
    match (a, b) {
        (Value::Parity, Value::Number(1)) => Value::Flipped,
        (Value::Shared(x), Value::Number(mask)) if mask < 128 && x.stride % 128 == 0
            && matches!(region(l,x.region),Some(r) if r.align%128==0) => Value::Shared(
            Address { offset: x.offset ^ mask, varying: true, ..x },
        ),
        (Value::Number(x), Value::Number(y)) => Value::Number(x ^ y),
        _ => Value::Unknown,
    }
}

spec fn spec_predicate(a: Value, op: CmpOp, b: Value, n: u32) -> Value {
    match (a, op, b) {
        (Value::Tid, CmpOp::Eq, Value::Number(0)) => Value::ThreadZero,
        (Value::Group, CmpOp::Eq, Value::Number(0)) => Value::Producer,
        (Value::Group, CmpOp::Eq, Value::Number(1)) => Value::FirstGroup,
        (Value::Group, CmpOp::Ne, Value::Number(0)) => Value::Consumers,
        (Value::Next, CmpOp::Eq, Value::Number(k)) if k == n => Value::Wrap,
        _ => Value::Unknown,
    }
}

fn predicate(a: Value, op: CmpOp, b: Value, n: u32) -> Value
    returns
        spec_predicate(a, op, b, n),
{
    match (a, op, b) {
        (Value::Tid, CmpOp::Eq, Value::Number(0)) => Value::ThreadZero,
        (Value::Group, CmpOp::Eq, Value::Number(0)) => Value::Producer,
        (Value::Group, CmpOp::Eq, Value::Number(1)) => Value::FirstGroup,
        (Value::Group, CmpOp::Ne, Value::Number(0)) => Value::Consumers,
        (Value::Next, CmpOp::Eq, Value::Number(k)) if k == n => Value::Wrap,
        _ => Value::Unknown,
    }
}

// The protocol grammar distinguishes the two possible joins: consumers may finish into
// private static output tiles, or wait for the whole CTA before overwriting the arena.
#[derive(Copy,Clone)]
enum Effect {
    Go(Control),
    Bind(usize, Value),
    Read(Control, usize, usize),
    Access(Control, Address, u32, Address, u32, bool),
    Transfer(u32, u32, usize, Value, Option<(Value, Option<Origin>)>),
    Loaded(Control, Origin),
    Write(Control, usize),
    Export(Control, usize, usize),
    Reject(RejectCode),
}

use Effect::*;
use Progress as P;
use Value as V;
use KernelInst as I;

spec fn spec_begin_if(p: Pipeline, c: Control, guard: Value, alternate: bool) -> Effect {
    match (c.scope, c.progress, guard, alternate) {
        (Scope::Root, P::Start, V::ThreadZero, false) => Go(
            Control { scope: Scope::Init, progress: P::Init, ..c },
        ),
        (Scope::Root, P::Query, V::ThreadZero, false) => Go(
            Control { scope: Scope::Query, count: 0, ..c },
        ),
        (Scope::Root, P::Split, V::Producer, true) => Go(
            Control { scope: Scope::Producer, progress: P::Producer, ..c },
        ),
        (Scope::Producer, P::Producer, V::ThreadZero, false) if !c.elected_loop => Go(
            Control { elected_loop: true, ..c },
        ),
        (Scope::ProduceLoop, P::Claim, V::ThreadZero, false) => Go(
            Control { scope: Scope::Load, progress: P::Expect, ..c },
        ),
        (Scope::Consumer, P::Consumer, V::FirstGroup, true) if c.branch == 0
            && p.ring.consumer_threads == 256 => Go(Control { branch: 1, ..c }),
        (Scope::ConsumeLoop, P::Reading, _, false) if !c.fence
            && matches!(c.ownership,SmemSliceState::ConsumerReadable{..}) => Go(
            Control { scope: Scope::Mask, ..c },
        ),
        (Scope::Root, P::Reuse, V::Consumers, false) => Go(
            Control { scope: Scope::Reuse, progress: P::Writing, ..c },
        ),
        (Scope::Root, P::Fenced, V::ThreadZero, false) => Go(
            Control { scope: Scope::Export, progress: P::Export, ..c },
        ),
        (Scope::Root, P::Joined, V::Consumers, _) => Reject(RejectCode::SharedDataRace),
        (_, _, V::ThreadZero, _) => Reject(RejectCode::MissingAsyncProxyFence),
        _ => Reject(RejectCode::UniformBarrierDivergence),
    }
}

fn begin_if(p: Pipeline, c: Control, guard: Value, alternate: bool) -> Effect
    returns
        spec_begin_if(p, c, guard, alternate),
{
    match (c.scope, c.progress, guard, alternate) {
        (Scope::Root, P::Start, V::ThreadZero, false) => Go(
            Control { scope: Scope::Init, progress: P::Init, ..c },
        ),
        (Scope::Root, P::Query, V::ThreadZero, false) => Go(
            Control { scope: Scope::Query, count: 0, ..c },
        ),
        (Scope::Root, P::Split, V::Producer, true) => Go(
            Control { scope: Scope::Producer, progress: P::Producer, ..c },
        ),
        (Scope::Producer, P::Producer, V::ThreadZero, false) if !c.elected_loop => Go(
            Control { elected_loop: true, ..c },
        ),
        (Scope::ProduceLoop, P::Claim, V::ThreadZero, false) => Go(
            Control { scope: Scope::Load, progress: P::Expect, ..c },
        ),
        (Scope::Consumer, P::Consumer, V::FirstGroup, true) if c.branch == 0
            && p.ring.consumer_threads == 256 => Go(Control { branch: 1, ..c }),
        (Scope::ConsumeLoop, P::Reading, _, false) if !c.fence
            && matches!(c.ownership,SmemSliceState::ConsumerReadable{..}) => Go(
            Control { scope: Scope::Mask, ..c },
        ),
        (Scope::Root, P::Reuse, V::Consumers, false) => Go(
            Control { scope: Scope::Reuse, progress: P::Writing, ..c },
        ),
        (Scope::Root, P::Fenced, V::ThreadZero, false) => Go(
            Control { scope: Scope::Export, progress: P::Export, ..c },
        ),
        (Scope::Root, P::Joined, V::Consumers, _) => Reject(RejectCode::SharedDataRace),
        (_, _, V::ThreadZero, _) => Reject(RejectCode::MissingAsyncProxyFence),
        _ => Reject(RejectCode::UniformBarrierDivergence),
    }
}

spec fn spec_alternate(c: Control) -> Effect {
    match (c.scope, c.progress) {
        (Scope::Producer, P::ProducerDone) => Go(
            Control { scope: Scope::Consumer, progress: P::Consumer, ..c },
        ),
        (Scope::Consumer, P::ConsumerDone) if c.branch == 1 && c.wrote => Go(
            Control { branch: 2, wrote: false, progress: P::Consumer, ..c },
        ),
        _ => Reject(RejectCode::MbarrierProtocolViolation),
    }
}

fn alternate(c: Control) -> Effect
    returns
        spec_alternate(c),
{
    match (c.scope, c.progress) {
        (Scope::Producer, P::ProducerDone) => Go(
            Control { scope: Scope::Consumer, progress: P::Consumer, ..c },
        ),
        (Scope::Consumer, P::ConsumerDone) if c.branch == 1 && c.wrote => Go(
            Control { branch: 2, wrote: false, progress: P::Consumer, ..c },
        ),
        _ => Reject(RejectCode::MbarrierProtocolViolation),
    }
}

spec fn spec_end_if(p: Pipeline, c: Control) -> Effect {
    match (c.scope, c.progress) {
        (Scope::Init, P::Released) => Go(
            Control { scope: Scope::Root, progress: P::JoinInit, ..c },
        ),
        (Scope::Query, P::QueryLoad) if matches!(p.query,Some((_,_,s)) if c.count==s.len()) => Go(
            Control { scope: Scope::Root, progress: P::QueryWait, ..c },
        ),
        (Scope::Producer, P::ProducerDone) if c.elected_loop => Go(
            Control { elected_loop: false, ..c },
        ),
        (Scope::Load, P::Loading) if c.count == p.ring.slices.len() => Go(
            Control { scope: Scope::ProduceLoop, progress: P::ProduceAdvance, ..c },
        ),
        (Scope::Mask, P::Reading) => Go(Control { scope: Scope::ConsumeLoop, ..c }),
        (Scope::Consumer, P::ConsumerDone) if c.branch == 2 && c.wrote => Go(
            Control { branch: 0, ..c },
        ),
        (Scope::Consumer, P::ConsumerDone) if c.branch == 0 => Go(
            Control { scope: Scope::Root, progress: P::Joined, ..c },
        ),
        (Scope::Reuse, P::Writing) if c.wrote => Go(
            Control { scope: Scope::Root, progress: P::Written, ..c },
        ),
        (Scope::Export, P::Drained) => Go(Control { scope: Scope::Root, progress: P::Done, ..c }),
        (Scope::Export, _) => Reject(RejectCode::BulkGroupHazardBeforeWait),
        (Scope::Load, _) | (Scope::Query, _) => Reject(RejectCode::MbarrierTxBytesMismatch),
        _ => Reject(RejectCode::MbarrierProtocolViolation),
    }
}

fn end_if(p: Pipeline, c: Control) -> Effect
    returns
        spec_end_if(p, c),
{
    match (c.scope, c.progress) {
        (Scope::Init, P::Released) => Go(
            Control { scope: Scope::Root, progress: P::JoinInit, ..c },
        ),
        (Scope::Query, P::QueryLoad) if matches!(p.query,Some((_,_,s)) if c.count==s.len()) => Go(
            Control { scope: Scope::Root, progress: P::QueryWait, ..c },
        ),
        (Scope::Producer, P::ProducerDone) if c.elected_loop => Go(
            Control { elected_loop: false, ..c },
        ),
        (Scope::Load, P::Loading) if c.count == p.ring.slices.len() => Go(
            Control { scope: Scope::ProduceLoop, progress: P::ProduceAdvance, ..c },
        ),
        (Scope::Mask, P::Reading) => Go(Control { scope: Scope::ConsumeLoop, ..c }),
        (Scope::Consumer, P::ConsumerDone) if c.branch == 2 && c.wrote => Go(
            Control { branch: 0, ..c },
        ),
        (Scope::Consumer, P::ConsumerDone) if c.branch == 0 => Go(
            Control { scope: Scope::Root, progress: P::Joined, ..c },
        ),
        (Scope::Reuse, P::Writing) if c.wrote => Go(
            Control { scope: Scope::Root, progress: P::Written, ..c },
        ),
        (Scope::Export, P::Drained) => Go(Control { scope: Scope::Root, progress: P::Done, ..c }),
        (Scope::Export, _) => Reject(RejectCode::BulkGroupHazardBeforeWait),
        (Scope::Load, _) | (Scope::Query, _) => Reject(RejectCode::MbarrierTxBytesMismatch),
        _ => Reject(RejectCode::MbarrierProtocolViolation),
    }
}

spec fn spec_selector(body: &Vec<KernelStmt>, n: usize) -> Option<u32> {
    (if n > 0 && n <= body.len() {
        match &body@[body.len() - n] {
            KernelStmt::Inst { inst: I::SelpU32 { dst_r, .. }, .. } => Some(dst_r.id),
            _ => None,
        }
    } else {
        None
    })
}

fn selector(body: &Vec<KernelStmt>, n: usize) -> Option<u32>
    returns
        spec_selector(body, n),
{
    if n > 0 && n <= body.len() {
        match &body[body.len() - n] {
            KernelStmt::Inst { inst: I::SelpU32 { dst_r, .. }, .. } => Some(dst_r.id),
            _ => None,
        }
    } else {
        None
    }
}

spec fn spec_begin_loop(
    regs: &Vec<Fact>,
    c: Control,
    iv: u32,
    limit: u32,
    step: u32,
    pred: u32,
    body: &Vec<KernelStmt>,
) -> Effect {
    let prod = matches!((c.scope,c.progress),(Scope::Producer,P::Producer));
    match (spec_selector(body, 1), spec_selector(body, 2)) {
        (Some(slot), Some(parity)) if prod
            || matches!((c.scope,c.progress),(Scope::Consumer,P::Consumer)) => {
            if slot == parity || slot == iv || parity == iv || slot == limit || parity == limit
                || iv == limit || step == 0 || !matches!(spec_get(regs,c,iv,0),V::Initial(0))
                || !matches!(spec_get(regs,c,pred,2),V::Free) || !spec_uniform(
                spec_get(regs, c, limit, 0),
            ) || matches!(spec_get(regs,c,limit,0),V::Literal(0)) || (!prod && (c.limit != limit
                || c.step != step)) {
                Reject(RejectCode::LoopStepMismatch)
            } else if !matches!(spec_get(regs,c,slot,0),V::Initial(0))
                || !matches!(spec_get(regs,c,parity,0),V::Initial(x) if x==prod as u32) {
                Reject(RejectCode::MbarrierParityMismatch)
            } else {
                Go(
                    Control {
                        scope: if prod {
                            Scope::ProduceLoop
                        } else {
                            Scope::ConsumeLoop
                        },
                        progress: if prod {
                            P::WaitEmpty
                        } else {
                            P::WaitFull
                        },
                        slot,
                        parity,
                        iv,
                        step,
                        limit,
                        advanced: 0,
                        issued: false,
                        read: false,
                        fence: false,
                        ..c
                    },
                )
            }
        },
        _ => Reject(RejectCode::MbarrierParityMismatch),
    }
}

fn begin_loop(
    regs: &Vec<Fact>,
    c: Control,
    iv: u32,
    limit: u32,
    step: u32,
    pred: u32,
    body: &Vec<KernelStmt>,
) -> Effect
    returns
        spec_begin_loop(regs, c, iv, limit, step, pred, body),
{
    let prod = matches!((c.scope,c.progress),(Scope::Producer,P::Producer));
    match (selector(body, 1), selector(body, 2)) {
        (Some(slot), Some(parity)) if prod
            || matches!((c.scope,c.progress),(Scope::Consumer,P::Consumer)) => {
            if slot == parity || slot == iv || parity == iv || slot == limit || parity == limit
                || iv == limit || step == 0 || !matches!(get(regs,c,iv,0),V::Initial(0))
                || !matches!(get(regs,c,pred,2),V::Free) || !uniform(get(regs, c, limit, 0))
                || matches!(get(regs,c,limit,0),V::Literal(0)) || (!prod && (c.limit != limit
                || c.step != step)) {
                Reject(RejectCode::LoopStepMismatch)
            } else if !matches!(get(regs,c,slot,0),V::Initial(0))
                || !matches!(get(regs,c,parity,0),V::Initial(x) if x==prod as u32) {
                Reject(RejectCode::MbarrierParityMismatch)
            } else {
                Go(
                    Control {
                        scope: if prod {
                            Scope::ProduceLoop
                        } else {
                            Scope::ConsumeLoop
                        },
                        progress: if prod {
                            P::WaitEmpty
                        } else {
                            P::WaitFull
                        },
                        slot,
                        parity,
                        iv,
                        step,
                        limit,
                        advanced: 0,
                        issued: false,
                        read: false,
                        fence: false,
                        ..c
                    },
                )
            }
        },
        _ => Reject(RejectCode::MbarrierParityMismatch),
    }
}

spec fn spec_end_loop(c: Control) -> Effect {
    match (c.scope, c.progress, c.advanced) {
        (Scope::ProduceLoop, P::ProduceAdvance, 2) => Go(
            Control { scope: Scope::Producer, progress: P::ProducerDone, ..c },
        ),
        (Scope::ConsumeLoop, P::ConsumeAdvance, 2) => Go(
            Control { scope: Scope::Consumer, progress: P::ConsumerDone, ..c },
        ),
        _ => Reject(RejectCode::MbarrierParityMismatch),
    }
}

fn end_loop(c: Control) -> Effect
    returns
        spec_end_loop(c),
{
    match (c.scope, c.progress, c.advanced) {
        (Scope::ProduceLoop, P::ProduceAdvance, 2) => Go(
            Control { scope: Scope::Producer, progress: P::ProducerDone, ..c },
        ),
        (Scope::ConsumeLoop, P::ConsumeAdvance, 2) => Go(
            Control { scope: Scope::Consumer, progress: P::ConsumerDone, ..c },
        ),
        _ => Reject(RejectCode::MbarrierParityMismatch),
    }
}

spec fn spec_select(
    regs: &Vec<Fact>,
    c: Control,
    dst: u32,
    a: Value,
    b: Value,
    pred: u32,
) -> Effect {
    if matches!(c.progress,P::ProduceAdvance|P::ConsumeAdvance)
        && matches!(spec_get(regs,c,pred,2),V::Wrap) {
        match (a, b, c.advanced) {
            (V::Flipped, V::Parity, 0) if dst == c.parity => Go(Control { advanced: 1, ..c }),
            (V::Number(0), V::Next, 1) if dst == c.slot => Go(Control { advanced: 2, ..c }),
            _ => Reject(RejectCode::MbarrierParityMismatch),
        }
    } else {
        Bind(spec_key(dst, 0), V::Unknown)
    }
}

fn select(regs: &Vec<Fact>, c: Control, dst: u32, a: Value, b: Value, pred: u32) -> Effect
    returns
        spec_select(regs, c, dst, a, b, pred),
{
    if matches!(c.progress,P::ProduceAdvance|P::ConsumeAdvance)
        && matches!(get(regs,c,pred,2),V::Wrap) {
        match (a, b, c.advanced) {
            (V::Flipped, V::Parity, 0) if dst == c.parity => Go(Control { advanced: 1, ..c }),
            (V::Number(0), V::Next, 1) if dst == c.slot => Go(Control { advanced: 2, ..c }),
            _ => Reject(RejectCode::MbarrierParityMismatch),
        }
    } else {
        Bind(key(dst, 0), V::Unknown)
    }
}

spec fn spec_barrier_value(regs: &Vec<Fact>, c: Control, target: MbarTarget) -> Value {
    match target {
        MbarTarget::StaticRegion { region_id } => V::Shared(
            Address { region: region_id, offset: 0, stride: 0, varying: false },
        ),
        MbarTarget::AddrReg { addr } => spec_get(regs, c, addr.id, 0),
    }
}

fn barrier_value(regs: &Vec<Fact>, c: Control, target: MbarTarget) -> Value
    returns
        spec_barrier_value(regs, c, target),
{
    match target {
        MbarTarget::StaticRegion { region_id } => V::Shared(
            Address { region: region_id, offset: 0, stride: 0, varying: false },
        ),
        MbarTarget::AddrReg { addr } => get(regs, c, addr.id, 0),
    }
}

spec fn spec_at(v: Value, id: u32, off: u32, stride: u32) -> bool {
    matches!(v,V::Shared(a) if !a.varying && a.region==id && a.offset==off && a.stride==stride)
}

fn at(v: Value, id: u32, off: u32, stride: u32) -> bool
    returns
        spec_at(v, id, off, stride),
{
    matches!(v,V::Shared(a) if !a.varying && a.region==id && a.offset==off && a.stride==stride)
}

spec fn spec_initialize(p: Pipeline, c: Control, target: Value, expected: u32) -> Effect {
    let q = p.query.is_some();
    if !matches!(c.progress,P::Init) || c.count > 65536 {
        Reject(RejectCode::MbarrierProtocolViolation)
    } else if q && c.count == 0 {
        if matches!(p.query,Some((id,_,_)) if spec_at(target,id,0,0)) && expected == 1 {
            Go(Control { count: 1, ..c })
        } else {
            Reject(RejectCode::MbarrierProtocolViolation)
        }
    } else {
        let idx = c.count - q as u32;
        let full = idx % 2 == 0;
        let id = if full {
            p.ring.full_mb_region
        } else {
            p.ring.empty_mb_region
        };
        let arrivals = if full {
            1u32
        } else {
            p.ring.consumer_threads
        };
        if idx / 2 < p.ring.n_stages && spec_at(target, id, ((idx / 2) * 8) as u32, 0) && arrivals
            == expected {
            Go(Control { count: (c.count + 1) as usize, ..c })
        } else {
            Reject(RejectCode::MbarrierProtocolViolation)
        }
    }
}

fn initialize(p: Pipeline, c: Control, target: Value, expected: u32) -> Effect
    returns
        spec_initialize(p, c, target, expected),
{
    let q = p.query.is_some();
    if !matches!(c.progress,P::Init) || c.count > 65536 {
        Reject(RejectCode::MbarrierProtocolViolation)
    } else if q && c.count == 0 {
        if matches!(p.query,Some((id,_,_)) if at(target,id,0,0)) && expected == 1 {
            Go(Control { count: 1, ..c })
        } else {
            Reject(RejectCode::MbarrierProtocolViolation)
        }
    } else {
        let idx = c.count as u32 - q as u32;
        let full = idx % 2 == 0;
        let id = if full {
            p.ring.full_mb_region
        } else {
            p.ring.empty_mb_region
        };
        let arrivals = if full {
            1u32
        } else {
            p.ring.consumer_threads
        };
        if idx / 2 < p.ring.n_stages && at(target, id, (idx / 2) * 8, 0) && arrivals == expected {
            Go(Control { count: c.count + 1, ..c })
        } else {
            Reject(RejectCode::MbarrierProtocolViolation)
        }
    }
}

spec fn spec_wait(p: Pipeline, c: Control, target: Value, par: ParityOperand) -> Effect {
    let prod = matches!(c.progress,P::WaitEmpty);
    let id = if prod {
        p.ring.empty_mb_region
    } else {
        p.ring.full_mb_region
    };
    if matches!(c.progress,P::QueryWait) && matches!(par,ParityOperand::Imm{val:0})
        && matches!(p.query,Some((q,_,_)) if spec_at(target,q,0,0)) {
        Go(
            Control {
                progress: P::Split,
                ownership: SmemSliceState::ConsumerReadable { epoch_step: 0 },
                ..c
            },
        )
    } else if (prod || matches!(c.progress,P::WaitFull)) && spec_at(target, id, 0, 8)
        && matches!(par,ParityOperand::Reg{reg} if reg.id==c.parity) {
        if prod {
            Go(
                Control {
                    progress: if c.elected_loop {
                        P::Expect
                    } else {
                        P::Claim
                    },
                    count: 0,
                    ownership: SmemSliceState::ProducerWriting { stage: c.slot },
                    ..c
                },
            )
        } else {
            Go(
                Control {
                    progress: P::Reading,
                    ownership: SmemSliceState::ConsumerReadable { epoch_step: 0 },
                    ..c
                },
            )
        }
    } else {
        Reject(RejectCode::MbarrierParityMismatch)
    }
}

fn wait(p: Pipeline, c: Control, target: Value, par: ParityOperand) -> Effect
    returns
        spec_wait(p, c, target, par),
{
    let prod = matches!(c.progress,P::WaitEmpty);
    let id = if prod {
        p.ring.empty_mb_region
    } else {
        p.ring.full_mb_region
    };
    if matches!(c.progress,P::QueryWait) && matches!(par,ParityOperand::Imm{val:0})
        && matches!(p.query,Some((q,_,_)) if at(target,q,0,0)) {
        Go(
            Control {
                progress: P::Split,
                ownership: SmemSliceState::ConsumerReadable { epoch_step: 0 },
                ..c
            },
        )
    } else if (prod || matches!(c.progress,P::WaitFull)) && at(target, id, 0, 8)
        && matches!(par,ParityOperand::Reg{reg} if reg.id==c.parity) {
        if prod {
            Go(
                Control {
                    progress: if c.elected_loop {
                        P::Expect
                    } else {
                        P::Claim
                    },
                    count: 0,
                    ownership: SmemSliceState::ProducerWriting { stage: c.slot },
                    ..c
                },
            )
        } else {
            Go(
                Control {
                    progress: P::Reading,
                    ownership: SmemSliceState::ConsumerReadable { epoch_step: 0 },
                    ..c
                },
            )
        }
    } else {
        Reject(RejectCode::MbarrierParityMismatch)
    }
}

spec fn spec_expect_transfer(p: Pipeline, c: Control, target: Value, bytes: u32) -> Effect {
    match (c.scope, c.progress, p.query) {
        (Scope::Query, P::Query, Some((id, qbytes, _))) if spec_at(target, id, 0, 0) && bytes
            == qbytes => Go(
            Control {
                progress: P::QueryLoad,
                ownership: SmemSliceState::InFlightTma { mbar_region: id, stage: 0 },
                ..c
            },
        ),
        (
            scope,
            P::Expect,
            _,
        ) if matches!((scope, c.elected_loop), (Scope::Load, false) | (Scope::ProduceLoop, true))
            && spec_at(target, p.ring.full_mb_region, 0, 8) && bytes == p.ring.stage_tx_bytes => Go(
            Control {
                progress: P::Loading,
                ownership: SmemSliceState::InFlightTma {
                    mbar_region: p.ring.full_mb_region,
                    stage: c.slot,
                },
                ..c
            },
        ),
        _ => Reject(RejectCode::MbarrierTxBytesMismatch),
    }
}

fn expect_transfer(p: Pipeline, c: Control, target: Value, bytes: u32) -> Effect
    returns
        spec_expect_transfer(p, c, target, bytes),
{
    match (c.scope, c.progress, p.query) {
        (Scope::Query, P::Query, Some((id, qbytes, _))) if at(target, id, 0, 0) && bytes
            == qbytes => Go(
            Control {
                progress: P::QueryLoad,
                ownership: SmemSliceState::InFlightTma { mbar_region: id, stage: 0 },
                ..c
            },
        ),
        (
            scope,
            P::Expect,
            _,
        ) if matches!((scope, c.elected_loop), (Scope::Load, false) | (Scope::ProduceLoop, true))
            && at(target, p.ring.full_mb_region, 0, 8) && bytes == p.ring.stage_tx_bytes => Go(
            Control {
                progress: P::Loading,
                ownership: SmemSliceState::InFlightTma {
                    mbar_region: p.ring.full_mb_region,
                    stage: c.slot,
                },
                ..c
            },
        ),
        _ => Reject(RejectCode::MbarrierTxBytesMismatch),
    }
}

spec fn spec_sync(p: Pipeline, c: Control) -> Effect {
    match (c.scope, c.progress) {
        (Scope::Root, P::JoinInit) => Go(
            Control {
                progress: if p.query.is_none() {
                    P::Split
                } else {
                    P::Query
                },
                ..c
            },
        ),
        (Scope::Root, P::Joined) if !c.wrote => Go(
            Control { progress: P::Reuse, ownership: SmemSliceState::EpilogueOwned, ..c },
        ),
        (Scope::Root, P::Written) | (Scope::Root, P::Joined) => Go(
            Control { progress: P::Proxy, ownership: SmemSliceState::EpilogueOwned, ..c },
        ),
        _ => Reject(RejectCode::UniformBarrierDivergence),
    }
}

fn sync(p: Pipeline, c: Control) -> Effect
    returns
        spec_sync(p, c),
{
    match (c.scope, c.progress) {
        (Scope::Root, P::JoinInit) => Go(
            Control {
                progress: if p.query.is_none() {
                    P::Split
                } else {
                    P::Query
                },
                ..c
            },
        ),
        (Scope::Root, P::Joined) if !c.wrote => Go(
            Control { progress: P::Reuse, ownership: SmemSliceState::EpilogueOwned, ..c },
        ),
        (Scope::Root, P::Written) | (Scope::Root, P::Joined) => Go(
            Control { progress: P::Proxy, ownership: SmemSliceState::EpilogueOwned, ..c },
        ),
        _ => Reject(RejectCode::UniformBarrierDivergence),
    }
}

#[derive(Copy,Clone)]
struct Tensor {
    bytes: u32,
    rank: usize,
    buf: u32,
    align: u32,
}

spec fn box_bytes(dims: Seq<u32>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        2
    } else {
        box_bytes(dims, (n - 1) as nat) * dims[n - 1]
    }
}

fn tensor_shape(d: &CoreTensorMapDecl) -> (res: Option<Tensor>)
    ensures
        res matches Some(t) ==> t.bytes == box_bytes(d.box_dims@, d.box_dims@.len()) && t.buf
            == d.buf_id && t.align == spec_tma_align(d.swizzle) && t.rank == d.box_dims.len(),
{
    if d.box_dims.len() < 2 || d.box_dims.len() > 5 || d.elem_strides.len() != d.box_dims.len() {
        return None;
    }
    let mut i = 0usize;
    let mut bytes = 2u32;
    while i < d.box_dims.len()
        invariant
            i <= d.box_dims.len(),
            d.elem_strides.len() == d.box_dims.len(),
            bytes == box_bytes(d.box_dims@, i as nat),
        decreases d.box_dims.len() - i,
    {
        let dim = d.box_dims[i];
        let size = wide(bytes, dim);
        if size == 0 || size > 262144 || d.elem_strides[i] != 1 {
            return None;
        }
        bytes = size as u32;
        i += 1;
    }
    Some(Tensor { bytes, rank: i, buf: d.buf_id, align: tma_align(d.swizzle) })
}

// Match a tensor-map parameter to its unique launch descriptor before using its box size.
spec fn tensor_binding(l: &CoreLaunch, param: u32, map: u32, t: Tensor) -> bool {
    &&& exists|i: int|
        0 <= i < l.params.len() && (#[trigger] l.params@[i]).param_id == param && l.params@[i].kind
            == (CoreParamKind::TensorMap { map_id: map })
    &&& exists|i: int|
        0 <= i < l.tensor_maps.len() && {
            let d = #[trigger] l.tensor_maps@[i];
            d.map_id == map && t.bytes == box_bytes(d.box_dims@, d.box_dims@.len()) && t.buf
                == d.buf_id && t.align == spec_tma_align(d.swizzle) && t.rank == d.box_dims.len()
        }
}

fn tensor(l: &CoreLaunch, param: u32, map: u32) -> (res: Option<Tensor>)
    ensures
        res matches Some(t) ==> tensor_binding(l, param, map, t),
{
    let mut i = 0usize;
    let mut found = false;
    while i < l.params.len()
        invariant
            found ==> exists|j: int|
                0 <= j < i && j < l.params.len() && (#[trigger] l.params@[j]).param_id == param
                    && l.params@[j].kind == (CoreParamKind::TensorMap { map_id: map }),
        decreases l.params.len() - i,
    {
        let d = &l.params[i];
        if d.param_id == param {
            if found || !matches!(d.kind,CoreParamKind::TensorMap{map_id} if map_id==map) {
                return None;
            }
            found = true;
        }
        i += 1;
    }
    if !found {
        return None;
    }
    let mut j = 0usize;
    let mut out = None;
    while j < l.tensor_maps.len()
        invariant
            out matches Some(t) ==> tensor_binding(l, param, map, t),
            exists|k: int|
                0 <= k < l.params.len() && (#[trigger] l.params@[k]).param_id == param
                    && l.params@[k].kind == (CoreParamKind::TensorMap { map_id: map }),
        decreases l.tensor_maps.len() - j,
    {
        let d = &l.tensor_maps[j];
        if d.map_id == map {
            if out.is_some() {
                return None;
            }
            out = tensor_shape(d);
            if out.is_none() {
                return None;
            }
        }
        j += 1;
    }
    out
}

// Tensor coordinates are fastest-axis first. The reduction coordinate is the
// producer IV plus an immediate. The other axis is literal or relative to a
// single-assignment uniform register, so different registers alone prove nothing.
#[derive(Copy,Clone)]
struct Origin {
    buf: u32,
    reduction: u32,
    base: Option<u32>,
    offset: u32,
}

spec fn spec_origin(p: Pipeline, r: &Vec<Fact>, c: Control, coords: &Vec<Reg32>) -> Option<Origin> {
    let kv = p.query.is_some();
    if !matches!(c.progress, P::Loading) || c.count >= p.ring.slices.len() || coords.len() < 2 {
        None
    } else {
        let s = spec_item(&p.ring.slices, c.count);
        let col = spec_item(coords, 0);
        let row = spec_item(coords, 1);
        let (iv, other, reduction, offset) = if kv {
            (row, col, s.row_offset_in_cta, s.col_offset_in_cta)
        } else {
            (col, row, s.col_offset_in_cta, s.row_offset_in_cta)
        };
        if !matches!((kv, s.role), (true, TileRole::AttnK | TileRole::AttnV) | (false, TileRole::ContractLhs | TileRole::ContractRhs))
            || !matches!(spec_get(r, c, iv.id, 0), V::IvOffset(k) if k == reduction) {
            None
        } else {
            match spec_get(r, c, other.id, 0) {
                V::Literal(k) | V::Initial(k) | V::Number(k) => if k == offset {
                    Some(Origin { buf: s.buf_id, reduction, base: None, offset })
                } else {
                    None
                },
                V::Uniform if offset == 0 => Some(
                    Origin { buf: s.buf_id, reduction, base: Some(other.id), offset },
                ),
                V::UniformOffset(id, k) if k == offset => Some(
                    Origin { buf: s.buf_id, reduction, base: Some(id), offset },
                ),
                _ => None,
            }
        }
    }
}

fn origin(p: Pipeline, r: &Vec<Fact>, c: Control, coords: &Vec<Reg32>) -> Option<Origin>
    returns
        spec_origin(p, r, c, coords),
{
    let kv = p.query.is_some();
    if !matches!(c.progress, P::Loading) || c.count >= p.ring.slices.len() || coords.len() < 2 {
        None
    } else {
        let s = item(&p.ring.slices, c.count);
        let col = item(coords, 0);
        let row = item(coords, 1);
        let (iv, other, reduction, offset) = if kv {
            (row, col, s.row_offset_in_cta, s.col_offset_in_cta)
        } else {
            (col, row, s.col_offset_in_cta, s.row_offset_in_cta)
        };
        if !matches!((kv, s.role), (true, TileRole::AttnK | TileRole::AttnV) | (false, TileRole::ContractLhs | TileRole::ContractRhs))
            || !matches!(get(r, c, iv.id, 0), V::IvOffset(k) if k == reduction) {
            None
        } else {
            match get(r, c, other.id, 0) {
                V::Literal(k) | V::Initial(k) | V::Number(k) => if k == offset {
                    Some(Origin { buf: s.buf_id, reduction, base: None, offset })
                } else {
                    None
                },
                V::Uniform if offset == 0 => Some(
                    Origin { buf: s.buf_id, reduction, base: Some(other.id), offset },
                ),
                V::UniformOffset(id, k) if k == offset => Some(
                    Origin { buf: s.buf_id, reduction, base: Some(id), offset },
                ),
                _ => None,
            }
        }
    }
}

spec fn spec_load(
    c: Control,
    s: &Vec<StageSliceWitness>,
    q: bool,
    origin: Option<Origin>,
    mb: u32,
    map: u32,
    t: Tensor,
    rank: usize,
    dst: Value,
    target: Value,
) -> Effect {
    if c.count < s.len() {
        let a = spec_item(s, c.count);
        if spec_at(
            target,
            mb,
            0,
            if q {
                0u32
            } else {
                8u32
            },
        ) && spec_at(
            dst,
            a.smem_region_id,
            a.base_offset,
            if q {
                0u32
            } else {
                a.stage_stride
            },
        ) && map == a.map_id && t.rank == rank && t.buf == a.buf_id && t.bytes == a.tile_bytes
            && t.align == spec_tma_align(a.swizzle) {
            let next = Control { count: (c.count + 1) as usize, ..c };
            match origin {
                _ if q => Go(next),
                Some(o) if c.elected_loop && next.count == s.len() => Loaded(
                    Control { progress: P::ProduceAdvance, ..next },
                    o,
                ),
                Some(o) => Loaded(next, o),
                None => Reject(RejectCode::FragmentCoordMismatch),
            }
        } else {
            Reject(RejectCode::MbarrierTxBytesMismatch)
        }
    } else {
        Reject(RejectCode::MbarrierTxBytesMismatch)
    }
}

fn load(
    c: Control,
    s: &Vec<StageSliceWitness>,
    q: bool,
    origin: Option<Origin>,
    mb: u32,
    map: u32,
    t: Tensor,
    rank: usize,
    dst: Value,
    target: Value,
) -> Effect
    returns
        spec_load(c, s, q, origin, mb, map, t, rank, dst, target),
{
    if c.count < s.len() {
        let a = item(s, c.count);
        if at(
            target,
            mb,
            0,
            if q {
                0u32
            } else {
                8u32
            },
        ) && at(
            dst,
            a.smem_region_id,
            a.base_offset,
            if q {
                0u32
            } else {
                a.stage_stride
            },
        ) && map == a.map_id && t.rank == rank && t.buf == a.buf_id && t.bytes == a.tile_bytes
            && t.align == tma_align(a.swizzle) {
            let next = Control { count: c.count + 1, ..c };
            match origin {
                _ if q => Go(next),
                Some(o) if c.elected_loop && next.count == s.len() => Loaded(
                    Control { progress: P::ProduceAdvance, ..next },
                    o,
                ),
                Some(o) => Loaded(next, o),
                None => Reject(RejectCode::FragmentCoordMismatch),
            }
        } else {
            Reject(RejectCode::MbarrierTxBytesMismatch)
        }
    } else {
        Reject(RejectCode::MbarrierTxBytesMismatch)
    }
}

spec fn spec_contains(s: StageSliceWitness, a: Address, width: u32, q: bool) -> bool {
    s.smem_region_id == a.region && s.base_offset <= a.offset && a.offset + width <= s.base_offset
        + s.tile_bytes && a.stride == if q {
        0u32
    } else {
        s.stage_stride
    }
}

fn contains(s: StageSliceWitness, a: Address, width: u32, q: bool) -> bool
    returns
        spec_contains(s, a, width, q),
{
    s.smem_region_id == a.region && s.base_offset <= a.offset && width <= s.tile_bytes && a.offset
        - s.base_offset <= s.tile_bytes - width && (if q {
        a.stride == 0
    } else {
        s.stage_stride == a.stride
    })
}

// The static cursor follows declaration order, independently of the compact write set.
// For extern arenas only the declared alignment is guaranteed across launches.
spec fn spec_slab_aligned(r: Region, off: u32, align: u32) -> bool {
    align >= 16 && if r.dynamic {
        r.align >= align && r.align % align == 0 && off % align == 0
    } else {
        (r.static_base + off) % align as int == 0
    }
}

fn slab_aligned(r: Region, off: u32, align: u32) -> bool
    returns
        spec_slab_aligned(r, off, align),
{
    align >= 16 && if r.dynamic {
        r.align >= align && r.align % align == 0 && off % align == 0
    } else {
        (r.static_base as u64 + off as u64) % align as u64 == 0
    }
}

// Matrix loads read 16-byte chunks. WGMMA fetches use the descriptor alignment instead.
spec fn spec_read_aligned(l: &CoreLaunch, s: StageSliceWitness, n: u32, width: u32) -> bool {
    let align = spec_tma_align(s.swizzle);
    width != 16 || (n == 1 || s.stage_stride % align == 0) && match spec_region(
        l,
        s.smem_region_id,
    ) {
        Some(r) => spec_slab_aligned(r, s.base_offset, align),
        None => false,
    }
}

fn read_aligned(l: &CoreLaunch, s: StageSliceWitness, n: u32, width: u32) -> bool
    returns
        spec_read_aligned(l, s, n, width),
{
    let align = tma_align(s.swizzle);
    width != 16 || (n == 1 || s.stage_stride % align == 0) && match region(l, s.smem_region_id) {
        Some(r) => slab_aligned(r, s.base_offset, align),
        None => false,
    }
}

spec fn tile_match(p: Pipeline, a: Address, width: u32, allow_ring: bool, k: usize) -> bool {
    if k < 16384 {
        allow_ring && k < p.ring.slices.len() && (width == 16 || p.ring.slices@[k as int].swizzle
            == SwizzleKind::Xor128B) && spec_contains(p.ring.slices@[k as int], a, width, false)
            && spec_read_aligned(p.launch, p.ring.slices@[k as int], p.ring.n_stages, width)
    } else {
        match p.query {
            Some((_, _, s)) => k - 16384 < s.len() && (width == 16 || s@[k - 16384].swizzle
                == SwizzleKind::Xor128B) && spec_contains(s@[k - 16384], a, width, true)
                && spec_read_aligned(p.launch, s@[k - 16384], 1, width),
            None => false,
        }
    }
}

fn find_tile(p: Pipeline, a: Address, width: u32, allow_ring: bool) -> (res: Result<
    usize,
    RejectCode,
>)
    ensures
        res matches Ok(k) ==> tile_match(p, a, width, allow_ring, k),
{
    if allow_ring {
        let mut i = 0usize;
        while i < p.ring.slices.len() && i < 16384
            invariant
                allow_ring,
            decreases p.ring.slices.len() - i,
        {
            if (width == 16 || matches!(p.ring.slices[i].swizzle,SwizzleKind::Xor128B)) && contains(
                p.ring.slices[i],
                a,
                width,
                false,
            ) {
                if !read_aligned(p.launch, p.ring.slices[i], p.ring.n_stages, width) {
                    return Err(RejectCode::SharedAlignmentViolation);
                }
                return Ok(i);
            }
            i += 1;
        }
    }
    if let Some((_, _, s)) = p.query {
        let mut i = 0usize;
        while i < s.len() && i < 16384
            invariant
                p.query matches Some((_, _, q)) && q == s,
            decreases s.len() - i,
        {
            if (width == 16 || matches!(s[i].swizzle,SwizzleKind::Xor128B)) && contains(
                s[i],
                a,
                width,
                true,
            ) {
                if !read_aligned(p.launch, s[i], 1, width) {
                    return Err(RejectCode::SharedAlignmentViolation);
                }
                return Ok(i + 16384);
            }
            i += 1;
        }
    }
    Err(RejectCode::SharedUninitRead)
}

spec fn spec_active(c: Control, tid: u32) -> bool {
    tid >= 128 && (c.branch == 0 || c.branch == tid / 128)
}

fn active(c: Control, tid: u32) -> bool
    returns
        spec_active(c, tid),
{
    tid >= 128 && (c.branch == 0 || c.branch == tid / 128)
}

spec fn spec_output_chunk(p: Pipeline, c: Control, tid: u32, v: Value) -> Effect {
    match v {
        V::Shared(a) if a.stride == 0 && a.offset % 16 == 0 && a.region != p.ring.full_mb_region
            && a.region != p.ring.empty_mb_region
            && !matches!(p.query,Some((q,_,_)) if q==a.region) => {
            match spec_region(p.launch, a.region) {
                Some(r) if r.align >= 16 && r.first < 16384 && a.offset / 16 < r.bytes / 16 && (
                matches!(c.progress,P::Writing) || (matches!(c.progress,P::ConsumerDone)
                    && !r.dynamic && spec_unused_region(&p.ring.slices, a.region)
                    && !matches!(p.query,Some((_,_,s)) if !spec_unused_region(s,a.region)))) => {
                    let updated = Control { wrote: true, ..c };
                    if spec_active(c, tid) {
                        Write(updated, (r.first + a.offset / 16) as usize)
                    } else {
                        Go(updated)
                    }
                },
                _ => Reject(RejectCode::SharedDataRace),
            }
        },
        _ => Reject(RejectCode::SharedDataRace),
    }
}

fn output_chunk(p: Pipeline, c: Control, tid: u32, v: Value) -> Effect
    returns
        spec_output_chunk(p, c, tid, v),
{
    match v {
        V::Shared(a) if a.stride == 0 && a.offset % 16 == 0 && a.region != p.ring.full_mb_region
            && a.region != p.ring.empty_mb_region
            && !matches!(p.query,Some((q,_,_)) if q==a.region) => {
            match region(p.launch, a.region) {
                Some(r) if r.align >= 16 && r.first < 16384 && a.offset / 16 < r.bytes / 16 && (
                matches!(c.progress,P::Writing) || (matches!(c.progress,P::ConsumerDone)
                    && !r.dynamic && unused_region(&p.ring.slices, a.region)
                    && !matches!(p.query,Some((_,_,s)) if !unused_region(s,a.region)))) => {
                    let updated = Control { wrote: true, ..c };
                    if active(c, tid) {
                        Write(updated, (r.first + a.offset / 16) as usize)
                    } else {
                        Go(updated)
                    }
                },
                _ => Reject(RejectCode::SharedDataRace),
            }
        },
        _ => Reject(RejectCode::SharedDataRace),
    }
}

// Distinct tensor maps may describe the same input buffer.
spec fn spec_not_input(s: &Vec<StageSliceWitness>, map: u32, buf: u32) -> bool {
    forall|i: int| 0 <= i < s.len() ==> (#[trigger] s@[i]).map_id != map && s@[i].buf_id != buf
}

fn not_input(s: &Vec<StageSliceWitness>, map: u32, buf: u32) -> bool
    returns
        spec_not_input(s, map, buf),
{
    let mut i = 0usize;
    while i < s.len()
        invariant
            i <= s.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] s@[j]).map_id != map && s@[j].buf_id != buf,
        decreases s.len() - i,
    {
        if s[i].map_id == map || s[i].buf_id == buf {
            return false;
        }
        i += 1;
    }
    true
}

spec fn spec_store(
    p: Pipeline,
    c: Control,
    tid: u32,
    v: Value,
    map: u32,
    t: Tensor,
    rank: usize,
) -> Effect {
    match v {
        _ if matches!(c.progress,P::Storing{buf} if buf != t.buf) || !spec_not_input(
            &p.ring.slices,
            map,
            t.buf,
        ) || matches!(p.query,Some((_,_,s)) if !spec_not_input(s,map,t.buf)) => Reject(
            RejectCode::InvalidTensorMap,
        ),
        V::Shared(a) if matches!(c.progress,P::Export|P::Storing{..}) && a.stride == 0 && t.bytes
            % 16 == 0 && t.rank == rank => {
            match spec_region(p.launch, a.region) {
                Some(r) if !spec_slab_aligned(r, a.offset, t.align) => Reject(
                    RejectCode::SharedAlignmentViolation,
                ),
                Some(r) if r.align >= 16 && r.first < 16384 && t.bytes <= r.bytes && a.offset
                    <= r.bytes - t.bytes => {
                    let next = Control { progress: P::Storing { buf: t.buf }, ..c };
                    if tid == 0 {
                        Export(next, (r.first + a.offset / 16) as usize, (t.bytes / 16) as usize)
                    } else {
                        Go(next)
                    }
                },
                _ => Reject(RejectCode::SharedOutOfBounds),
            }
        },
        _ => Reject(RejectCode::MissingAsyncProxyFence),
    }
}

fn store(p: Pipeline, c: Control, tid: u32, v: Value, map: u32, t: Tensor, rank: usize) -> Effect
    returns
        spec_store(p, c, tid, v, map, t, rank),
{
    match v {
        _ if matches!(c.progress,P::Storing{buf} if buf != t.buf) || !not_input(
            &p.ring.slices,
            map,
            t.buf,
        ) || matches!(p.query,Some((_,_,s)) if !not_input(s,map,t.buf)) => Reject(
            RejectCode::InvalidTensorMap,
        ),
        V::Shared(a) if matches!(c.progress,P::Export|P::Storing{..}) && a.stride == 0 && t.bytes
            % 16 == 0 && t.rank == rank => {
            match region(p.launch, a.region) {
                Some(r) if !slab_aligned(r, a.offset, t.align) => Reject(
                    RejectCode::SharedAlignmentViolation,
                ),
                Some(r) if r.align >= 16 && r.first < 16384 && t.bytes <= r.bytes && a.offset
                    <= r.bytes - t.bytes => {
                    let next = Control { progress: P::Storing { buf: t.buf }, ..c };
                    if tid == 0 {
                        Export(next, (r.first + a.offset / 16) as usize, (t.bytes / 16) as usize)
                    } else {
                        Go(next)
                    }
                },
                _ => Reject(RejectCode::SharedOutOfBounds),
            }
        },
        _ => Reject(RejectCode::MissingAsyncProxyFence),
    }
}

spec fn spec_descriptor(v: Value, delta: u64) -> Value {
    match v {
        V::Descriptor(a) if delta < 16384 && a.offset < 262144 => V::Descriptor(
            Address { offset: (a.offset + delta * 16) as u32, ..a },
        ),
        _ => V::Unknown,
    }
}

fn descriptor(v: Value, delta: u64) -> Value
    returns
        spec_descriptor(v, delta),
{
    match v {
        V::Descriptor(a) if delta < 16384 && a.offset < 262144 => V::Descriptor(
            Address { offset: a.offset + delta as u32 * 16, ..a },
        ),
        _ => V::Unknown,
    }
}

spec fn spec_async_instruction(p: Pipeline, c: Control, inst: &KernelInst) -> Effect {
    if !p.wgmma || !matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading)) {
        Reject(RejectCode::WgmmaHazardBeforeWait)
    } else {
        match (inst, c.ownership) {
            (I::WgmmaFence, SmemSliceState::ConsumerReadable { .. }) if !c.fence => Go(
                Control { fence: true, ..c },
            ),
            (I::WgmmaCommitGroup, SmemSliceState::InFlightWgmma { group_depth: 0 }) => Go(
                Control { ownership: SmemSliceState::InFlightWgmma { group_depth: 1 }, ..c },
            ),
            (
                I::WgmmaWaitGroup { max_pending: 0 },
                SmemSliceState::InFlightWgmma { group_depth: 1 },
            ) => Go(
                Control {
                    ownership: SmemSliceState::ConsumerReadable { epoch_step: 0 },
                    fence: false,
                    issued: true,
                    ..c
                },
            ),
            _ => Reject(RejectCode::WgmmaHazardBeforeWait),
        }
    }
}

fn async_instruction(p: Pipeline, c: Control, inst: &KernelInst) -> Effect
    returns
        spec_async_instruction(p, c, inst),
{
    if !p.wgmma || !matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading)) {
        Reject(RejectCode::WgmmaHazardBeforeWait)
    } else {
        match (inst, c.ownership) {
            (I::WgmmaFence, SmemSliceState::ConsumerReadable { .. }) if !c.fence => Go(
                Control { fence: true, ..c },
            ),
            (I::WgmmaCommitGroup, SmemSliceState::InFlightWgmma { group_depth: 0 }) => Go(
                Control { ownership: SmemSliceState::InFlightWgmma { group_depth: 1 }, ..c },
            ),
            (
                I::WgmmaWaitGroup { max_pending: 0 },
                SmemSliceState::InFlightWgmma { group_depth: 1 },
            ) => Go(
                Control {
                    ownership: SmemSliceState::ConsumerReadable { epoch_step: 0 },
                    fence: false,
                    issued: true,
                    ..c
                },
            ),
            _ => Reject(RejectCode::WgmmaHazardBeforeWait),
        }
    }
}

spec fn spec_wgmma_drained_before_arrive(p: Pipeline, c: Control) -> bool {
    !c.fence && c.issued == p.wgmma && c.ownership is ConsumerReadable
}

spec fn spec_release(p: Pipeline, c: Control, v: Value) -> Effect {
    if matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading)) && spec_at(
        v,
        p.ring.empty_mb_region,
        0,
        8,
    ) && c.read && spec_wgmma_drained_before_arrive(p, c) {
        Go(Control { progress: P::ConsumeAdvance, ownership: SmemSliceState::Uninit, ..c })
    } else {
        Reject(RejectCode::WgmmaHazardBeforeWait)
    }
}

fn release(p: Pipeline, c: Control, v: Value) -> Effect
    returns
        spec_release(p, c, v),
{
    if matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading)) && at(
        v,
        p.ring.empty_mb_region,
        0,
        8,
    ) && c.read && !c.fence && c.issued == p.wgmma
        && matches!(c.ownership,SmemSliceState::ConsumerReadable{..}) {
        Go(Control { progress: P::ConsumeAdvance, ownership: SmemSliceState::Uninit, ..c })
    } else {
        Reject(RejectCode::WgmmaHazardBeforeWait)
    }
}

spec fn avoids(s: Seq<StageSliceWitness>, id: u32, n: nat) -> bool
    decreases n,
{
    n == 0 || (avoids(s, id, (n - 1) as nat) && s[n - 1].smem_region_id != id)
}

spec fn spec_unused_region(s: &Vec<StageSliceWitness>, id: u32) -> bool {
    avoids(s@, id, s@.len())
}

fn unused_region(s: &Vec<StageSliceWitness>, id: u32) -> bool
    returns
        spec_unused_region(s, id),
{
    let mut i = 0usize;
    let mut ok = true;
    while i < s.len()
        invariant
            i <= s.len(),
            ok == avoids(s@, id, i as nat),
        decreases s.len() - i,
    {
        ok = ok && s[i].smem_region_id != id;
        i += 1;
    }
    ok
}

spec fn spec_matrix_read(c: Control, addr: Value, free: bool) -> Effect {
    let ring = matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading));
    match addr {
        V::Shared(a) if a.offset % 16 == 0 && free && !c.fence && (ring
            || matches!((c.scope,c.progress),(Scope::Consumer,P::Consumer))) => Access(
            Control { read: ring, ..c },
            a,
            16,
            a,
            16,
            ring,
        ),
        _ => Reject(RejectCode::SharedUninitRead),
    }
}

fn matrix_read(c: Control, addr: Value, free: bool) -> Effect
    returns
        spec_matrix_read(c, addr, free),
{
    let ring = matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading));
    match addr {
        V::Shared(a) if a.offset % 16 == 0 && free && !c.fence && (ring
            || matches!((c.scope,c.progress),(Scope::Consumer,P::Consumer))) => Access(
            Control { read: ring, ..c },
            a,
            16,
            a,
            16,
            ring,
        ),
        _ => Reject(RejectCode::SharedUninitRead),
    }
}

spec fn spec_issue(
    p: Pipeline,
    c: Control,
    left: Value,
    right: Value,
    n: u32,
    transpose: bool,
) -> Effect {
    if p.wgmma && c.fence && matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading)) && n
        >= 8 && n % 8 == 0 && n <= 256
        && matches!(c.ownership,SmemSliceState::ConsumerReadable{..}|SmemSliceState::InFlightWgmma{group_depth:0}) {
        let next = Control {
            ownership: SmemSliceState::InFlightWgmma { group_depth: 0 },
            read: true,
            ..c
        };
        match (left, right) {
            (V::Descriptor(a), V::Descriptor(b)) if !transpose && a.offset % 128 <= 96 && b.offset
                % 128 <= 96 => Access(next, a, 8096, b, ((n - 1) * 128 + 32) as u32, true),
            (V::Unknown, V::Descriptor(b)) if transpose && n <= 64 && b.offset % 128 == 0 => Access(
                next,
                b,
                2048,
                b,
                2048,
                true,
            ),
            _ => Reject(RejectCode::SharedUninitRead),
        }
    } else {
        Reject(RejectCode::WgmmaHazardBeforeWait)
    }
}

fn issue(p: Pipeline, c: Control, left: Value, right: Value, n: u32, transpose: bool) -> Effect
    returns
        spec_issue(p, c, left, right, n, transpose),
{
    if p.wgmma && c.fence && matches!((c.scope,c.progress),(Scope::ConsumeLoop,P::Reading)) && n
        >= 8 && n % 8 == 0 && n <= 256
        && matches!(c.ownership,SmemSliceState::ConsumerReadable{..}|SmemSliceState::InFlightWgmma{group_depth:0}) {
        let next = Control {
            ownership: SmemSliceState::InFlightWgmma { group_depth: 0 },
            read: true,
            ..c
        };
        match (left, right) {
            (V::Descriptor(a), V::Descriptor(b)) if !transpose && a.offset % 128 <= 96 && b.offset
                % 128 <= 96 => Access(next, a, 63 * 128 + 32, b, (n - 1) * 128 + 32, true),
            (V::Unknown, V::Descriptor(b)) if transpose && n <= 64 && b.offset % 128 == 0 => Access(
                next,
                b,
                16 * 128,
                b,
                16 * 128,
                true,
            ),
            _ => Reject(RejectCode::SharedUninitRead),
        }
    } else {
        Reject(RejectCode::WgmmaHazardBeforeWait)
    }
}

spec fn spec_transfer(
    p: Pipeline,
    c: Control,
    tid: u32,
    map: u32,
    t: Tensor,
    rank: usize,
    v: Value,
    mb: Option<(Value, Option<Origin>)>,
) -> Effect {
    match (c.progress, mb, p.query) {
        (P::QueryLoad, Some((target, _)), Some((id, _, s))) => spec_load(
            c,
            s,
            true,
            None,
            id,
            map,
            t,
            rank,
            v,
            target,
        ),
        (P::Loading, Some((target, origin)), _) => spec_load(
            c,
            &p.ring.slices,
            false,
            origin,
            p.ring.full_mb_region,
            map,
            t,
            rank,
            v,
            target,
        ),
        (_, None, _) => spec_store(p, c, tid, v, map, t, rank),
        _ => Reject(RejectCode::MbarrierProtocolViolation),
    }
}

fn transfer(
    p: Pipeline,
    c: Control,
    tid: u32,
    map: u32,
    t: Tensor,
    rank: usize,
    v: Value,
    mb: Option<(Value, Option<Origin>)>,
) -> Effect
    returns
        spec_transfer(p, c, tid, map, t, rank, v, mb),
{
    match (c.progress, mb, p.query) {
        (P::QueryLoad, Some((target, _)), Some((id, _, s))) => load(
            c,
            s,
            true,
            None,
            id,
            map,
            t,
            rank,
            v,
            target,
        ),
        (P::Loading, Some((target, origin)), _) => load(
            c,
            &p.ring.slices,
            false,
            origin,
            p.ring.full_mb_region,
            map,
            t,
            rank,
            v,
            target,
        ),
        (_, None, _) => store(p, c, tid, v, map, t, rank),
        _ => Reject(RejectCode::MbarrierProtocolViolation),
    }
}

spec fn resolved(p: Pipeline, c: Control, tid: u32, request: Effect, result: Effect) -> bool {
    match request {
        Access(next, a, x, b, y, allow) => exists|i: usize, j: usize|
            tile_match(p, a, x, allow, i) && tile_match(p, b, y, allow, j) && result
                == if spec_active(c, tid) {
                Read(next, i, j)
            } else {
                Go(next)
            },
        Transfer(param, map, rank, v, mb) => exists|t: Tensor| #[trigger]
            tensor_binding(p.launch, param, map, t) && result == spec_transfer(
                p,
                c,
                tid,
                map,
                t,
                rank,
                v,
                mb,
            ),
        _ => result == request,
    }
}

fn resolve(p: Pipeline, c: Control, tid: u32, request: Effect) -> (res: Result<Effect, RejectCode>)
    ensures
        res matches Ok(e) ==> resolved(p, c, tid, request, e),
{
    match request {
        Access(next, a, x, b, y, allow) => {
            let i = find_tile(p, a, x, allow)?;
            let j = find_tile(p, b, y, allow)?;
            Ok(
                if active(c, tid) {
                    Read(next, i, j)
                } else {
                    Go(next)
                },
            )
        },
        Transfer(param, map, rank, v, mb) => match tensor(p.launch, param, map) {
            Some(t) => Ok(transfer(p, c, tid, map, t, rank, v, mb)),
            None => Err(RejectCode::InvalidTensorMap),
        },
        _ => Ok(request),
    }
}

spec fn spec_free(r: &Vec<Fact>, id: u32) -> bool {
    let i = spec_key(id, 0);
    i < r.len() && matches!(spec_item(r,i).value,V::Free)
}

fn free(r: &Vec<Fact>, id: u32) -> bool
    returns
        spec_free(r, id),
{
    let i = key(id, 0);
    i < r.len() && matches!(item(r,i).value,V::Free)
}

spec fn spec_scalar(p: Pipeline, r: &Vec<Fact>, c: Control, tid: u32, inst: &KernelInst) -> Effect {
    match inst {
        I::ReadSpecial { dst_r, reg } => Bind(
            spec_key(dst_r.id, 0),
            match reg {
                SpecialReg::TidX => V::Tid,
                SpecialReg::LaneId => V::Number(tid % 32),
                _ => V::Uniform,
            },
        ),
        I::LoadParamU32 { dst_r, .. } => Bind(spec_key(dst_r.id, 0), V::Uniform),
        I::MovU32 { dst_r, src_u32 } => Bind(
            spec_key(dst_r.id, 0),
            match (src_u32, c.scope) {
                (U32Operand::Imm { val }, Scope::Root) => V::Literal(*val),
                (U32Operand::Imm { val }, Scope::Producer)
                | (U32Operand::Imm { val }, Scope::Consumer) => V::Initial(*val),
                _ => spec_arg(r, c, *src_u32),
            },
        ),
        I::SmemBase { dst_r, region_id } => Bind(
            spec_key(dst_r.id, 0),
            V::Shared(Address { region: *region_id, offset: 0, stride: 0, varying: false }),
        ),
        I::AddU32 { dst_r, lhs_r, rhs_u32 } => Bind(
            spec_key(dst_r.id, 0),
            spec_add(
                spec_get(r, c, lhs_r.id, 0),
                spec_arg(r, c, *rhs_u32),
                matches!(rhs_u32,U32Operand::Imm{..}),
                lhs_r.id,
            ),
        ),
        I::SubU32 { dst_r, lhs_r, rhs_u32 } => Bind(
            spec_key(dst_r.id, 0),
            if matches!(spec_get(r,c,lhs_r.id,0),V::Uniform | V::UniformOffset(..)) && spec_uniform(
                spec_arg(r, c, *rhs_u32),
            ) {
                V::Uniform
            } else {
                V::Unknown
            },
        ),
        I::MinU32 { dst_r, lhs_r, rhs_r } => Bind(
            spec_key(dst_r.id, 0),
            if matches!(spec_get(r,c,lhs_r.id,0),V::Uniform | V::UniformOffset(..))
                && matches!(spec_get(r,c,rhs_r.id,0),V::Uniform | V::UniformOffset(..)) {
                V::Uniform
            } else {
                V::Unknown
            },
        ),
        I::ShlB32 { dst_r, src_r, shift } if *shift < 32 => Bind(
            spec_key(dst_r.id, 0),
            spec_scale(spec_number(spec_get(r, c, src_r.id, 0), tid), 1u32 << *shift),
        ),
        I::ShrU32 { dst_r, src_r, shift } if *shift < 32 => Bind(
            spec_key(dst_r.id, 0),
            spec_shift_right(spec_get(r, c, src_r.id, 0), *shift, tid),
        ),
        I::AndB32 { dst_r, src_r, mask } => Bind(
            spec_key(dst_r.id, 0),
            match spec_number(spec_get(r, c, src_r.id, 0), tid) {
                V::Number(x) => V::Number(x & *mask),
                V::Units(a) if *mask == 0x3fff => V::Masked(a),
                _ => V::Unknown,
            },
        ),
        I::XorB32 { dst_r, lhs_r, rhs_u32 } => Bind(
            spec_key(dst_r.id, 0),
            spec_xor(p.launch, spec_get(r, c, lhs_r.id, 0), spec_arg(r, c, *rhs_u32)),
        ),
        I::MulLoU32 { dst_r, lhs_r, rhs_u32 } => Bind(
            spec_key(dst_r.id, 0),
            match rhs_u32 {
                U32Operand::Imm { val } => spec_scale(spec_get(r, c, lhs_r.id, 0), *val),
                _ => V::Unknown,
            },
        ),
        I::MadLoU32 { dst_r, a_r, b_u32, c_r } => Bind(
            spec_key(dst_r.id, 0),
            match b_u32 {
                U32Operand::Imm { val } => spec_add(
                    spec_get(r, c, c_r.id, 0),
                    spec_scale(spec_get(r, c, a_r.id, 0), *val),
                    false,
                    c_r.id,
                ),
                _ => V::Unknown,
            },
        ),
        I::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => Bind(
            spec_key(dst_p.id, 2),
            match rhs_u32 {
                U32Operand::Imm { val } => spec_predicate(
                    spec_get(r, c, lhs_r.id, 0),
                    *op,
                    V::Number(*val),
                    p.ring.n_stages,
                ),
                _ => V::Unknown,
            },
        ),
        I::SelpU32 { dst_r, a_u32, b_u32, pred } => spec_select(
            r,
            c,
            dst_r.id,
            spec_arg(r, c, *a_u32),
            spec_arg(r, c, *b_u32),
            pred.id,
        ),
        I::CvtRnBf16x2F32 { dst_r, .. } => Bind(spec_key(dst_r.id, 0), V::Unknown),
        I::LoadParamTensorMap { dst_rd, param_id } => Bind(
            spec_key(dst_rd.id, 1),
            V::Tensor(*param_id),
        ),
        I::CvtU64U32 { dst_rd, src_r } => Bind(
            spec_key(dst_rd.id, 1),
            match spec_get(r, c, src_r.id, 0) {
                V::Masked(a) => V::Low(a),
                _ => V::Unknown,
            },
        ),
        I::OrB64Imm { dst_rd, src_rd, imm64 } => Bind(
            spec_key(dst_rd.id, 1),
            match spec_get(r, c, src_rd.id, 1) {
                V::Low(a) if !a.varying && a.offset % 128 == 0 && a.stride % 128 == 0 && *imm64
                    == 0x4000004000010000 => V::Descriptor(a),
                _ => V::Unknown,
            },
        ),
        I::AddU64Imm { dst_rd, lhs_rd, imm64 } => Bind(
            spec_key(dst_rd.id, 1),
            spec_descriptor(spec_get(r, c, lhs_rd.id, 1), *imm64),
        ),
        I::LoadParamU64 { dst_rd, .. }
        | I::AddU64 { dst_rd, .. }
        | I::MulWideU32 { dst_rd, .. } => Bind(spec_key(dst_rd.id, 1), V::Unknown),
        I::MovF32 { .. }
        | I::AddF32 { .. }
        | I::SubF32 { .. }
        | I::MulF32 { .. }
        | I::FmaRnF32 { .. }
        | I::MaxF32 { .. }
        | I::SelpF32 { .. }
        | I::Ex2ApproxF32 { .. }
        | I::RcpApproxFtzF32 { .. }
        | I::ShflSyncBflyF32 { .. }
        | I::LdGlobalF32 { .. }
        | I::StGlobalF32 { .. }
        | I::LdGlobalBf16ToF32 { .. }
        | I::StGlobalF32AsBf16 { .. }
        | I::MmaSyncBf16M16N8K16 { .. } => if c.fence {
            Reject(RejectCode::WgmmaHazardBeforeWait)
        } else {
            Go(c)
        },
        I::SetMaxNReg { .. } if !c.elected_loop
            && matches!(c.progress,P::Producer|P::Consumer) => Go(c),
        _ => Reject(RejectCode::UnsupportedInstructionPattern),
    }
}

fn scalar(p: Pipeline, r: &Vec<Fact>, c: Control, tid: u32, inst: &KernelInst) -> Effect
    returns
        spec_scalar(p, r, c, tid, inst),
{
    match inst {
        I::ReadSpecial { dst_r, reg } => Bind(
            key(dst_r.id, 0),
            match reg {
                SpecialReg::TidX => V::Tid,
                SpecialReg::LaneId => V::Number(tid % 32),
                _ => V::Uniform,
            },
        ),
        I::LoadParamU32 { dst_r, .. } => Bind(key(dst_r.id, 0), V::Uniform),
        I::MovU32 { dst_r, src_u32 } => Bind(
            key(dst_r.id, 0),
            match (src_u32, c.scope) {
                (U32Operand::Imm { val }, Scope::Root) => V::Literal(*val),
                (U32Operand::Imm { val }, Scope::Producer)
                | (U32Operand::Imm { val }, Scope::Consumer) => V::Initial(*val),
                _ => arg(r, c, *src_u32),
            },
        ),
        I::SmemBase { dst_r, region_id } => Bind(
            key(dst_r.id, 0),
            V::Shared(Address { region: *region_id, offset: 0, stride: 0, varying: false }),
        ),
        I::AddU32 { dst_r, lhs_r, rhs_u32 } => Bind(
            key(dst_r.id, 0),
            add(
                get(r, c, lhs_r.id, 0),
                arg(r, c, *rhs_u32),
                matches!(rhs_u32,U32Operand::Imm{..}),
                lhs_r.id,
            ),
        ),
        I::SubU32 { dst_r, lhs_r, rhs_u32 } => Bind(
            key(dst_r.id, 0),
            if matches!(get(r,c,lhs_r.id,0),V::Uniform | V::UniformOffset(..)) && uniform(
                arg(r, c, *rhs_u32),
            ) {
                V::Uniform
            } else {
                V::Unknown
            },
        ),
        I::MinU32 { dst_r, lhs_r, rhs_r } => Bind(
            key(dst_r.id, 0),
            if matches!(get(r,c,lhs_r.id,0),V::Uniform | V::UniformOffset(..))
                && matches!(get(r,c,rhs_r.id,0),V::Uniform | V::UniformOffset(..)) {
                V::Uniform
            } else {
                V::Unknown
            },
        ),
        I::ShlB32 { dst_r, src_r, shift } if *shift < 32 => Bind(
            key(dst_r.id, 0),
            scale(number(get(r, c, src_r.id, 0), tid), 1u32 << *shift),
        ),
        I::ShrU32 { dst_r, src_r, shift } if *shift < 32 => Bind(
            key(dst_r.id, 0),
            shift_right(get(r, c, src_r.id, 0), *shift, tid),
        ),
        I::AndB32 { dst_r, src_r, mask } => Bind(
            key(dst_r.id, 0),
            match number(get(r, c, src_r.id, 0), tid) {
                V::Number(x) => V::Number(x & *mask),
                V::Units(a) if *mask == 0x3fff => V::Masked(a),
                _ => V::Unknown,
            },
        ),
        I::XorB32 { dst_r, lhs_r, rhs_u32 } => Bind(
            key(dst_r.id, 0),
            xor(p.launch, get(r, c, lhs_r.id, 0), arg(r, c, *rhs_u32)),
        ),
        I::MulLoU32 { dst_r, lhs_r, rhs_u32 } => Bind(
            key(dst_r.id, 0),
            match rhs_u32 {
                U32Operand::Imm { val } => scale(get(r, c, lhs_r.id, 0), *val),
                _ => V::Unknown,
            },
        ),
        I::MadLoU32 { dst_r, a_r, b_u32, c_r } => Bind(
            key(dst_r.id, 0),
            match b_u32 {
                U32Operand::Imm { val } => add(
                    get(r, c, c_r.id, 0),
                    scale(get(r, c, a_r.id, 0), *val),
                    false,
                    c_r.id,
                ),
                _ => V::Unknown,
            },
        ),
        I::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => Bind(
            key(dst_p.id, 2),
            match rhs_u32 {
                U32Operand::Imm { val } => predicate(
                    get(r, c, lhs_r.id, 0),
                    *op,
                    V::Number(*val),
                    p.ring.n_stages,
                ),
                _ => V::Unknown,
            },
        ),
        I::SelpU32 { dst_r, a_u32, b_u32, pred } => select(
            r,
            c,
            dst_r.id,
            arg(r, c, *a_u32),
            arg(r, c, *b_u32),
            pred.id,
        ),
        I::CvtRnBf16x2F32 { dst_r, .. } => Bind(key(dst_r.id, 0), V::Unknown),
        I::LoadParamTensorMap { dst_rd, param_id } => Bind(key(dst_rd.id, 1), V::Tensor(*param_id)),
        I::CvtU64U32 { dst_rd, src_r } => Bind(
            key(dst_rd.id, 1),
            match get(r, c, src_r.id, 0) {
                V::Masked(a) => V::Low(a),
                _ => V::Unknown,
            },
        ),
        I::OrB64Imm { dst_rd, src_rd, imm64 } => Bind(
            key(dst_rd.id, 1),
            match get(r, c, src_rd.id, 1) {
                V::Low(a) if !a.varying && a.offset % 128 == 0 && a.stride % 128 == 0 && *imm64
                    == 0x4000004000010000 => V::Descriptor(a),
                _ => V::Unknown,
            },
        ),
        I::AddU64Imm { dst_rd, lhs_rd, imm64 } => Bind(
            key(dst_rd.id, 1),
            descriptor(get(r, c, lhs_rd.id, 1), *imm64),
        ),
        I::LoadParamU64 { dst_rd, .. }
        | I::AddU64 { dst_rd, .. }
        | I::MulWideU32 { dst_rd, .. } => Bind(key(dst_rd.id, 1), V::Unknown),
        I::MovF32 { .. }
        | I::AddF32 { .. }
        | I::SubF32 { .. }
        | I::MulF32 { .. }
        | I::FmaRnF32 { .. }
        | I::MaxF32 { .. }
        | I::SelpF32 { .. }
        | I::Ex2ApproxF32 { .. }
        | I::RcpApproxFtzF32 { .. }
        | I::ShflSyncBflyF32 { .. }
        | I::LdGlobalF32 { .. }
        | I::StGlobalF32 { .. }
        | I::LdGlobalBf16ToF32 { .. }
        | I::StGlobalF32AsBf16 { .. }
        | I::MmaSyncBf16M16N8K16 { .. } => if c.fence {
            Reject(RejectCode::WgmmaHazardBeforeWait)
        } else {
            Go(c)
        },
        I::SetMaxNReg { .. } if !c.elected_loop
            && matches!(c.progress,P::Producer|P::Consumer) => Go(c),
        _ => Reject(RejectCode::UnsupportedInstructionPattern),
    }
}

spec fn spec_instruction(
    p: Pipeline,
    r: &Vec<Fact>,
    c: Control,
    tid: u32,
    inst: &KernelInst,
) -> Effect {
    match inst {
        I::CvtRnBf16x2F32 { .. } if c.fence => Reject(RejectCode::WgmmaHazardBeforeWait),
        I::MbarrierInit { target, expected_arrivals } => spec_initialize(
            p,
            c,
            spec_barrier_value(r, c, *target),
            *expected_arrivals,
        ),
        I::FenceMbarrierInitReleaseCluster if matches!(c.progress,P::Init) && p.ring.n_stages
            <= 32768 && c.count == p.ring.n_stages as usize * 2 + p.query.is_some() as usize => Go(
            Control { progress: P::Released, ..c },
        ),
        I::BarSync => spec_sync(p, c),
        I::MbarrierWaitParity {
            target,
            parity,
            pred,
        } if matches!(spec_get(r,c,pred.id,2),V::Free) => spec_wait(
            p,
            c,
            spec_barrier_value(r, c, *target),
            *parity,
        ),
        I::MbarrierArriveExpectTx { target, tx_bytes } => spec_expect_transfer(
            p,
            c,
            spec_barrier_value(r, c, *target),
            *tx_bytes,
        ),
        I::MbarrierArrive { target } => spec_release(p, c, spec_barrier_value(r, c, *target)),
        I::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => match spec_get(
            r,
            c,
            desc_rd.id,
            1,
        ) {
            V::Tensor(param) => Transfer(
                param,
                *map_id,
                coords.len(),
                spec_get(r, c, dst_smem.id, 0),
                Some((spec_barrier_value(r, c, *mbar), spec_origin(p, r, c, coords))),
            ),
            _ => Reject(RejectCode::InvalidTensorMap),
        },
        I::LdMatrixX4B16 { addr_r, dst_r4, .. } => spec_matrix_read(
            c,
            spec_get(r, c, addr_r.id, 0),
            spec_free(r, dst_r4[0].id) && spec_free(r, dst_r4[1].id) && spec_free(r, dst_r4[2].id)
                && spec_free(r, dst_r4[3].id),
        ),
        I::WgmmaFence | I::WgmmaCommitGroup | I::WgmmaWaitGroup { .. } => spec_async_instruction(
            p,
            c,
            inst,
        ),
        I::WgmmaMmaAsyncSsBf16 {
            desc_a,
            desc_b,
            n_dim,
            trans_a: false,
            trans_b: false,
            ..
        } => spec_issue(
            p,
            c,
            spec_get(r, c, desc_a.id, 1),
            spec_get(r, c, desc_b.id, 1),
            *n_dim,
            false,
        ),
        I::WgmmaMmaAsyncRsBf16 { desc_b, n_dim, trans_b: true, .. } => spec_issue(
            p,
            c,
            V::Unknown,
            spec_get(r, c, desc_b.id, 1),
            *n_dim,
            true,
        ),
        I::StMatrixX4B16 { addr_r, .. } => spec_output_chunk(
            p,
            c,
            tid,
            spec_get(r, c, addr_r.id, 0),
        ),
        I::FenceProxyAsyncSharedCta if matches!(c.progress,P::Proxy) => Go(
            Control { progress: P::Fenced, ..c },
        ),
        I::TmaStoreS2G { map_id, desc_rd, src_smem, coords } => match spec_get(
            r,
            c,
            desc_rd.id,
            1,
        ) {
            V::Tensor(param) => Transfer(
                param,
                *map_id,
                coords.len(),
                spec_get(r, c, src_smem.id, 0),
                None,
            ),
            _ => Reject(RejectCode::InvalidTensorMap),
        },
        I::BulkCommitGroup if matches!(c.progress,P::Storing{..}) => Go(
            Control { progress: P::Committed, ..c },
        ),
        I::BulkWaitGroup {
            max_pending: 0,
            read_only: false,
        } if matches!(c.progress,P::Committed) => Go(Control { progress: P::Drained, ..c }),
        I::BulkWaitGroup { .. } | I::BulkCommitGroup => Reject(
            RejectCode::BulkGroupHazardBeforeWait,
        ),
        _ => spec_scalar(p, r, c, tid, inst),
    }
}

fn instruction(p: Pipeline, r: &Vec<Fact>, c: Control, tid: u32, inst: &KernelInst) -> Effect
    returns
        spec_instruction(p, r, c, tid, inst),
{
    match inst {
        I::CvtRnBf16x2F32 { .. } if c.fence => Reject(RejectCode::WgmmaHazardBeforeWait),
        I::MbarrierInit { target, expected_arrivals } => initialize(
            p,
            c,
            barrier_value(r, c, *target),
            *expected_arrivals,
        ),
        I::FenceMbarrierInitReleaseCluster if matches!(c.progress,P::Init) && p.ring.n_stages
            <= 32768 && c.count == p.ring.n_stages as usize * 2 + p.query.is_some() as usize => Go(
            Control { progress: P::Released, ..c },
        ),
        I::BarSync => sync(p, c),
        I::MbarrierWaitParity {
            target,
            parity,
            pred,
        } if matches!(get(r,c,pred.id,2),V::Free) => wait(
            p,
            c,
            barrier_value(r, c, *target),
            *parity,
        ),
        I::MbarrierArriveExpectTx { target, tx_bytes } => expect_transfer(
            p,
            c,
            barrier_value(r, c, *target),
            *tx_bytes,
        ),
        I::MbarrierArrive { target } => release(p, c, barrier_value(r, c, *target)),
        I::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => match get(
            r,
            c,
            desc_rd.id,
            1,
        ) {
            V::Tensor(param) => Transfer(
                param,
                *map_id,
                coords.len(),
                get(r, c, dst_smem.id, 0),
                Some((barrier_value(r, c, *mbar), origin(p, r, c, coords))),
            ),
            _ => Reject(RejectCode::InvalidTensorMap),
        },
        I::LdMatrixX4B16 { addr_r, dst_r4, .. } => matrix_read(
            c,
            get(r, c, addr_r.id, 0),
            free(r, dst_r4[0].id) && free(r, dst_r4[1].id) && free(r, dst_r4[2].id) && free(
                r,
                dst_r4[3].id,
            ),
        ),
        I::WgmmaFence | I::WgmmaCommitGroup | I::WgmmaWaitGroup { .. } => async_instruction(
            p,
            c,
            inst,
        ),
        I::WgmmaMmaAsyncSsBf16 {
            desc_a,
            desc_b,
            n_dim,
            trans_a: false,
            trans_b: false,
            ..
        } => issue(p, c, get(r, c, desc_a.id, 1), get(r, c, desc_b.id, 1), *n_dim, false),
        I::WgmmaMmaAsyncRsBf16 { desc_b, n_dim, trans_b: true, .. } => issue(
            p,
            c,
            V::Unknown,
            get(r, c, desc_b.id, 1),
            *n_dim,
            true,
        ),
        I::StMatrixX4B16 { addr_r, .. } => output_chunk(p, c, tid, get(r, c, addr_r.id, 0)),
        I::FenceProxyAsyncSharedCta if matches!(c.progress,P::Proxy) => Go(
            Control { progress: P::Fenced, ..c },
        ),
        I::TmaStoreS2G { map_id, desc_rd, src_smem, coords } => match get(r, c, desc_rd.id, 1) {
            V::Tensor(param) => Transfer(
                param,
                *map_id,
                coords.len(),
                get(r, c, src_smem.id, 0),
                None,
            ),
            _ => Reject(RejectCode::InvalidTensorMap),
        },
        I::BulkCommitGroup if matches!(c.progress,P::Storing{..}) => Go(
            Control { progress: P::Committed, ..c },
        ),
        I::BulkWaitGroup {
            max_pending: 0,
            read_only: false,
        } if matches!(c.progress,P::Committed) => Go(Control { progress: P::Drained, ..c }),
        I::BulkWaitGroup { .. } | I::BulkCommitGroup => Reject(
            RejectCode::BulkGroupHazardBeforeWait,
        ),
        _ => scalar(p, r, c, tid, inst),
    }
}

struct Coverage {
    consumed: Vec<bool>,
    written: Vec<bool>,
}

struct Machine {
    origins: Vec<Origin>,
    c: Control,
    regs: Vec<Fact>,
    coverage: Coverage,
}

spec fn spec_assignable(c: Control, i: usize, old: Fact, v: Value) -> bool {
    let in_loop = matches!(c.scope,Scope::ProduceLoop|Scope::ConsumeLoop|Scope::Load|Scope::Mask);
    (!in_loop || (i != c.slot as usize && i != c.parity as usize && i != c.iv as usize)) && match (
        old.value,
        v,
    ) {
        (V::Free, _) | (V::Unknown, V::Unknown) => true,
        (
            V::Number(0),
            V::Flipped,
        ) => matches!((old.scope,c.scope),(Scope::ProduceLoop,Scope::ProduceLoop)|(Scope::ConsumeLoop,Scope::ConsumeLoop))
            && old.branch == c.branch,
        _ => false,
    }
}

fn assignable(c: Control, i: usize, old: Fact, v: Value) -> bool
    returns
        spec_assignable(c, i, old, v),
{
    let in_loop = matches!(c.scope,Scope::ProduceLoop|Scope::ConsumeLoop|Scope::Load|Scope::Mask);
    (!in_loop || (i != c.slot as usize && i != c.parity as usize && i != c.iv as usize)) && match (
        old.value,
        v,
    ) {
        (V::Free, _) | (V::Unknown, V::Unknown) => true,
        (
            V::Number(0),
            V::Flipped,
        ) => matches!((old.scope,c.scope),(Scope::ProduceLoop,Scope::ProduceLoop)|(Scope::ConsumeLoop,Scope::ConsumeLoop))
            && old.branch == c.branch,
        _ => false,
    }
}

spec fn distinct(a: Origin, b: Origin) -> bool {
    a.buf != b.buf || a.reduction != b.reduction || (a.base == b.base && a.offset != b.offset)
}

spec fn effect_applied(m: Machine, e: Effect, out: Machine) -> bool {
    &&& !(e is Loaded) ==> out.origins == m.origins
    &&& match e {
        Loaded(c, o) => {
            &&& out.c == c && out.regs == m.regs && out.coverage == m.coverage
            &&& out.origins@ == m.origins@.push(o)
            &&& forall|j: int| 0 <= j < m.origins.len() ==> distinct(o, #[trigger] m.origins@[j])
        },
        Go(c) => out.c == c && out.regs == m.regs && out.coverage == m.coverage,
        Bind(i, v) => {
            &&& i < m.regs.len() && spec_assignable(m.c, i, m.regs@[i as int], v)
            &&& out.regs@ == m.regs@.update(
                i as int,
                Fact { value: v, scope: m.c.scope, branch: m.c.branch },
            )
            &&& out.c == m.c && out.coverage == m.coverage
        },
        Read(c, i, j) => {
            &&& i < m.coverage.consumed.len() && j < m.coverage.consumed.len()
            &&& out.c == c && out.regs == m.regs && out.coverage.written == m.coverage.written
            &&& out.coverage.consumed@ == m.coverage.consumed@.update(i as int, true).update(
                j as int,
                true,
            )
        },
        Write(c, i) => {
            &&& i < m.coverage.written.len() && !m.coverage.written@[i as int]
            &&& out.c == c && out.regs == m.regs && out.coverage.consumed == m.coverage.consumed
            &&& out.coverage.written@ == m.coverage.written@.update(i as int, true)
        },
        Export(c, i, n) => {
            &&& out.c == c && out.regs == m.regs && out.coverage == m.coverage
            &&& i + n <= m.coverage.written.len()
            &&& forall|k: int| i <= k < i + n ==> #[trigger] m.coverage.written@[k]
        },
        _ => false,
    }
}

fn apply(m: &mut Machine, e: Effect) -> (res: Result<(), RejectCode>)
    ensures
        res is Ok ==> effect_applied(*old(m), e, *final(m)),
        res is Ok ==> final(m).regs.len() == old(m).regs.len(),
        res is Ok ==> final(m).coverage.written.len() == old(m).coverage.written.len(),
{
    match e {
        Go(c) => m.c = c,
        Loaded(c, o) => {
            let mut i = 0usize;
            while i < m.origins.len()
                invariant
                    forall|j: int| 0 <= j < i ==> distinct(o, #[trigger] m.origins@[j]),
                decreases m.origins.len() - i,
            {
                let prev = m.origins[i];
                if o.buf == prev.buf && o.reduction == prev.reduction && (o.base != prev.base
                    || o.offset == prev.offset) {
                    return Err(RejectCode::ReductionCoverageDuplicate);
                }
                i += 1;
            }
            m.origins.push(o);
            m.c = c;
        },
        Bind(i, v) => {
            if i >= m.regs.len() || !assignable(m.c, i, m.regs[i], v) {
                return Err(RejectCode::MbarrierParityMismatch);
            }
            m.regs.set(i, Fact { value: v, scope: m.c.scope, branch: m.c.branch });
        },
        Read(c, i, j) => {
            if i >= m.coverage.consumed.len() || j >= m.coverage.consumed.len() {
                return Err(RejectCode::SharedUninitRead);
            }
            m.coverage.consumed.set(i, true);
            m.coverage.consumed.set(j, true);
            m.c = c;
        },
        Write(c, i) => {
            if i >= m.coverage.written.len() || m.coverage.written[i] {
                return Err(RejectCode::SharedDataRace);
            }
            m.coverage.written.set(i, true);
            m.c = c;
        },
        Export(c, i, n) => {
            if i > m.coverage.written.len() || n > m.coverage.written.len() - i {
                return Err(RejectCode::SharedOutOfBounds);
            }
            let mut j = i;
            while j < i + n
                invariant
                    i + n <= m.coverage.written.len(),
                    forall|k: int| i <= k < j ==> #[trigger] m.coverage.written@[k],
                decreases i + n - j,
            {
                if !m.coverage.written[j] {
                    return Err(RejectCode::SharedUninitRead);
                }
                j += 1;
            }
            m.c = c;
        },
        Reject(code) => return Err(code),
        _ => return Err(RejectCode::UnsupportedInstructionPattern),
    }
    Ok(())
}

#[verifier::opaque]
spec fn event(p: Pipeline, tid: u32, m: Machine, request: Effect, out: Machine) -> bool {
    exists|e: Effect| #[trigger] resolved(p, m.c, tid, request, e) && effect_applied(m, e, out)
}

fn advance(p: Pipeline, tid: u32, m: &mut Machine, request: Effect, site: u32) -> (res: Result<
    (),
    CheckRejection,
>)
    ensures
        res is Ok ==> event(p, tid, *old(m), request, *final(m)),
        res is Ok ==> final(m).regs.len() == old(m).regs.len(),
        res is Ok ==> final(m).coverage.written.len() == old(m).coverage.written.len(),
{
    let e = match resolve(p, m.c, tid, request) {
        Ok(e) => e,
        Err(code) => return Err(failure(site, code)),
    };
    match apply(m, e) {
        Ok(()) => {
            proof {
                reveal(event);
            }
            Ok(())
        },
        Err(code) => Err(failure(site, code)),
    }
}

spec fn intermediate(m: Machine) -> bool {
    m.regs.len() == 12288 && m.coverage.written.len() == 16384
}

// A successful walk witnesses an ordered trace over the actual structured program. There
// is no search for a subsequence: every instruction and both branch bodies must transition.
spec fn trace(
    p: Pipeline,
    tid: u32,
    b: &Vec<KernelStmt>,
    depth: nat,
    n: nat,
    s: Machine,
    t: Machine,
) -> bool
    decreases depth, n + 1,
{
    if n == 0 {
        s == t
    } else {
        exists|m: Machine| #[trigger]
            intermediate(m) && trace(p, tid, b, depth, (n - 1) as nat, s, m) && statement(
                p,
                tid,
                &b@[n - 1],
                depth,
                m,
                t,
            )
    }
}

spec fn statement(
    p: Pipeline,
    tid: u32,
    stmt: &KernelStmt,
    depth: nat,
    s: Machine,
    t: Machine,
) -> bool
    decreases depth, 0nat,
{
    depth > 0 && match stmt {
        KernelStmt::Inst { inst, .. } => event(
            p,
            tid,
            s,
            spec_instruction(p, &s.regs, s.c, tid, inst),
            t,
        ),
        KernelStmt::If { cond, then_body, else_body, .. } => {
            let enter = spec_begin_if(
                p,
                s.c,
                spec_get(&s.regs, s.c, cond.id, 2),
                else_body.len() > 0,
            );
            exists|a: Machine, b: Machine, d: Machine| #[trigger]
                intermediate(a) && #[trigger] intermediate(b) && #[trigger] intermediate(d)
                    && event(p, tid, s, enter, a) && trace(
                    p,
                    tid,
                    then_body,
                    (depth - 1) as nat,
                    then_body@.len(),
                    a,
                    b,
                ) && (if else_body.len() == 0 {
                    b == d
                } else {
                    exists|u: Machine| #[trigger]
                        event(p, tid, b, spec_alternate(b.c), u) && trace(
                            p,
                            tid,
                            else_body,
                            (depth - 1) as nat,
                            else_body@.len(),
                            u,
                            d,
                        )
                }) && event(p, tid, d, spec_end_if(p, d.c), t)
        },
        KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body, .. } => {
            let enter = spec_begin_loop(&s.regs, s.c, iv.id, limit.id, *step, cond_pred.id, body);
            exists|a: Machine, b: Machine| #[trigger]
                intermediate(a) && #[trigger] intermediate(b) && event(p, tid, s, enter, a)
                    && trace(p, tid, body, (depth - 1) as nat, body@.len(), a, b) && event(
                    p,
                    tid,
                    b,
                    spec_end_loop(b.c),
                    t,
                )
        },
    }
}

fn walk(p: Pipeline, tid: u32, b: &Vec<KernelStmt>, depth: u32, m: &mut Machine) -> (res: Result<
    (),
    CheckRejection,
>)
    requires
        intermediate(*old(m)),
    ensures
        res is Ok ==> intermediate(*final(m)),
        res is Ok ==> trace(p, tid, b, depth as nat, b@.len(), *old(m), *final(m)),
    decreases depth, 1nat,
{
    let mut i = 0usize;
    while i < b.len()
        invariant
            i <= b.len(),
            intermediate(*m),
            trace(p, tid, b, depth as nat, i as nat, *old(m), *m),
        decreases b.len() - i,
    {
        let ghost prev = *m;
        assert(intermediate(prev));
        visit(p, tid, &b[i], depth, m)?;
        assert(trace(p, tid, b, depth as nat, (i + 1) as nat, *old(m), *m));
        i += 1;
    }
    Ok(())
}

fn visit(p: Pipeline, tid: u32, stmt: &KernelStmt, depth: u32, m: &mut Machine) -> (res: Result<
    (),
    CheckRejection,
>)
    requires
        intermediate(*old(m)),
    ensures
        res is Ok ==> intermediate(*final(m)),
        res is Ok ==> statement(p, tid, stmt, depth as nat, *old(m), *final(m)),
    decreases depth, 0nat,
{
    if depth == 0 {
        return Err(failure(0, RejectCode::UnsupportedInstructionPattern));
    }
    match stmt {
        KernelStmt::Inst { site_id, inst } => {
            let e = instruction(p, &m.regs, m.c, tid, inst);
            advance(p, tid, m, e, *site_id)?;
            assert(statement(p, tid, stmt, depth as nat, *old(m), *m));
        },
        KernelStmt::If { site_id, cond, then_body, else_body } => {
            let e = begin_if(p, m.c, get(&m.regs, m.c, cond.id, 2), !else_body.is_empty());
            advance(p, tid, m, e, *site_id)?;
            let ghost a = *m;
            walk(p, tid, then_body, depth - 1, m)?;
            let ghost b = *m;
            if !else_body.is_empty() {
                let alt = alternate(m.c);
                advance(p, tid, m, alt, *site_id)?;
                walk(p, tid, else_body, depth - 1, m)?;
                assert(exists|u: Machine| #[trigger]
                    event(p, tid, b, spec_alternate(b.c), u) && trace(
                        p,
                        tid,
                        else_body,
                        (depth - 1) as nat,
                        else_body@.len(),
                        u,
                        *m,
                    ));
            }
            let ghost d = *m;
            assert(intermediate(a) && intermediate(b) && intermediate(d));
            let exit = end_if(p, m.c);
            advance(p, tid, m, exit, *site_id)?;
            assert(statement(p, tid, stmt, depth as nat, *old(m), *m));
        },
        KernelStmt::WhileLtU32 { site_id, iv, limit, step, cond_pred, body, .. } => {
            let e = begin_loop(&m.regs, m.c, iv.id, limit.id, *step, cond_pred.id, body);
            advance(p, tid, m, e, *site_id)?;
            assert(intermediate(*m));
            walk(p, tid, body, depth - 1, m)?;
            assert(intermediate(*m));
            let exit = end_loop(m.c);
            advance(p, tid, m, exit, *site_id)?;
        },
    }
    Ok(())
}

spec fn spec_epilogue_fenced_and_drained(c: Control) -> bool {
    c.progress == P::Done && c.ownership == SmemSliceState::EpilogueOwned
}

// Replay both sides with concrete lane coordinates and symbolic slot/parity. Thread zero
// runs last so its bulk reads can be checked against the union of the consumer writes.
spec fn lane(p: Pipeline, b: &Vec<KernelStmt>, tid: u32, prev: Coverage, next: Coverage) -> bool {
    exists|s: Machine, t: Machine| #[trigger]
        trace(p, tid, b, 8, b@.len(), s, t) && {
            &&& s.origins.len() == 0 && s.coverage == prev && t.coverage == next && s.c
                == spec_start() && intermediate(s)
            &&& forall|k: int| 0 <= k < s.regs.len() ==> (#[trigger] s.regs@[k]).value == V::Free
            &&& spec_epilogue_fenced_and_drained(t.c)
        }
}

spec fn participants(p: Pipeline, b: &Vec<KernelStmt>, n: nat, out: Coverage) -> bool
    decreases n,
{
    if n == 0 {
        (forall|i: int| 0 <= i < out.consumed.len() ==> !#[trigger] out.consumed@[i]) && (forall|
            i: int,
        |
            0 <= i < out.written.len() ==> !#[trigger] out.written@[i])
    } else {
        exists|prev: Coverage| #[trigger]
            prev.written@.len() == 16384 && lane(p, b, (127 + n) as u32, prev, out) && participants(
                p,
                b,
                (n - 1) as nat,
                prev,
            )
    }
}

fn filled<T: Copy>(n: usize, value: T) -> (v: Vec<T>)
    ensures
        v.len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] v@[i] == value,
{
    let mut v = Vec::new();
    while v.len() < n
        invariant
            v.len() <= n,
            forall|i: int| 0 <= i < v.len() ==> #[trigger] v@[i] == value,
        decreases n - v.len(),
    {
        v.push(value);
    }
    v
}

fn check_lane(p: Pipeline, b: &Vec<KernelStmt>, tid: u32, prev: Coverage) -> (res: Result<
    Coverage,
    CheckRejection,
>)
    requires
        prev.written.len() == 16384,
    ensures
        res matches Ok(out) ==> lane(p, b, tid, prev, out) && out.written.len() == 16384,
{
    let regs = filled(12288, Fact { scope: Scope::Root, branch: 0, value: V::Free });
    let mut m = Machine { origins: Vec::new(), regs, c: start(), coverage: prev };
    let ghost s = m;
    walk(p, tid, b, 8, &mut m)?;
    if !matches!(m.c.progress,P::Done) || !matches!(m.c.ownership,SmemSliceState::EpilogueOwned) {
        return Err(failure(0, RejectCode::BulkGroupHazardBeforeWait));
    }
    assert(forall|i: int| 0 <= i < s.regs.len() ==> (#[trigger] s.regs@[i]).value == V::Free);
    Ok(m.coverage)
}

spec fn complete_trace(p: Pipeline, b: &Vec<KernelStmt>, out: Coverage) -> bool {
    exists|prev: Coverage| #[trigger]
        lane(p, b, 0, prev, out) && participants(p, b, p.ring.consumer_threads as nat, prev)
}

fn check_trace(p: Pipeline, b: &Vec<KernelStmt>) -> (res: Result<Coverage, CheckRejection>)
    ensures
        res matches Ok(out) ==> complete_trace(p, b, out),
{
    if p.ring.consumer_threads > 896 {
        return Err(failure(0, RejectCode::InvalidBlockDims));
    }
    let mut coverage = Coverage { written: filled(16384, false), consumed: filled(32768, false) };
    let mut i = 0u32;
    while i < p.ring.consumer_threads
        invariant
            i <= p.ring.consumer_threads <= 896,
            coverage.written@.len() == 16384,
            participants(p, b, i as nat, coverage),
        decreases p.ring.consumer_threads - i,
    {
        let ghost prev = coverage;
        coverage = check_lane(p, b, 128 + i, coverage)?;
        i += 1;
        assert(lane(p, b, (127 + i) as u32, prev, coverage));
        assert(participants(p, b, i as nat, coverage));
    }
    check_lane(p, b, 0, coverage)
}

spec fn view_prefix(
    s: &Vec<StageSliceWitness>,
    views: &Vec<VerifiedTileView>,
    consumed: &Vec<bool>,
    base: usize,
    first: usize,
    n: nat,
) -> bool {
    forall|i: int|
        0 <= i < n ==> (#[trigger] views@[first + i]).slice == s@[i] && views@[first
            + i].producer_verified && views@[first + i].consumer_verified && base + i
            < consumed.len() && consumed@[base + i]
}

fn append_views(
    s: &Vec<StageSliceWitness>,
    views: &mut Vec<VerifiedTileView>,
    consumed: &Vec<bool>,
    base: usize,
) -> (res: Result<u32, CheckRejection>)
    ensures
        res matches Ok(bytes) ==> bytes == tx_sum(s@, s@.len()),
        res is Ok ==> final(views).len() == old(views).len() + s.len() && view_prefix(
            s,
            final(views),
            consumed,
            base,
            old(views).len(),
            s@.len(),
        ),
        res is Ok ==> forall|k: int|
            0 <= k < old(views).len() ==> #[trigger] final(views)@[k] == old(views)@[k],
{
    if base > 16384 || s.len() > 16384 {
        return Err(failure(0, RejectCode::SharedOutOfBounds));
    }
    let mut i = 0usize;
    let mut sum = 0u32;
    while i < s.len()
        invariant
            base <= 16384,
            sum == tx_sum(s@, i as nat),
            i <= s.len() <= 16384,
            views.len() == old(views).len() + i,
            view_prefix(s, views, consumed, base, old(views).len(), i as nat),
            forall|k: int| 0 <= k < old(views).len() ==> #[trigger] views@[k] == old(views)@[k],
        decreases s.len() - i,
    {
        if base + i >= consumed.len() || !consumed[base + i] {
            return Err(failure(0, RejectCode::WitnessMismatch));
        }
        if u32::MAX - sum < s[i].tile_bytes {
            return Err(failure(0, RejectCode::MbarrierTxBytesMismatch));
        }
        sum += s[i].tile_bytes;
        views.push(
            VerifiedTileView { slice: s[i], producer_verified: true, consumer_verified: true },
        );
        i += 1;
    }
    Ok(sum)
}

pub open spec fn spec_epoch(
    id: u32,
    arrivals: u32,
    submitted: u32,
    bytes: u32,
    total: u32,
    parity: u8,
) -> MbarrierEpoch {
    MbarrierEpoch {
        mb_id: id,
        initialized: true,
        fenced: true,
        active_parity: parity,
        waited_parity: parity,
        expected_arrivals: arrivals,
        submitted_arrivals: submitted,
        expected_tx_bytes: bytes,
        submitted_tx_bytes: total,
    }
}

fn epoch(
    id: u32,
    arrivals: u32,
    submitted: u32,
    bytes: u32,
    total: u32,
    parity: u8,
) -> MbarrierEpoch
    returns
        spec_epoch(id, arrivals, submitted, bytes, total, parity),
{
    MbarrierEpoch {
        mb_id: id,
        initialized: true,
        fenced: true,
        active_parity: parity,
        waited_parity: parity,
        expected_arrivals: arrivals,
        submitted_arrivals: submitted,
        expected_tx_bytes: bytes,
        submitted_tx_bytes: total,
    }
}

pub open spec fn spec_wraps(n: nat) -> bool {
    forall|i: nat| #[trigger]
        mbarrier_ring_slot(i + n, n) == mbarrier_ring_slot(i, n) && mbarrier_ring_phase(i + n, n)
            != mbarrier_ring_phase(i, n)
}

pub open spec fn spec_mbarrier_epochs_sound(
    r: &RingChannelWitness,
    consumers: &Vec<u32>,
    q: Query,
) -> bool {
    &&& spec_mbarrier_progress(
        spec_epoch(
            r.full_mb_region,
            1,
            1,
            r.stage_tx_bytes,
            tx_sum(r.slices@, r.slices@.len()) as u32,
            0,
        ),
    )
    &&& spec_mbarrier_progress(
        spec_epoch(r.empty_mb_region, r.consumer_threads, (consumers.len() * 128) as u32, 0, 0, 1),
    )
    &&& match q {
        Some((id, bytes, s)) => spec_mbarrier_progress(
            spec_epoch(id, 1, 1, bytes, tx_sum(s@, s@.len()) as u32, 0),
        ),
        None => true,
    }
}

pub closed spec fn spec_handoff(
    prog: &KernelProgram,
    l: &CoreLaunch,
    r: &RingChannelWitness,
    wgmma: bool,
    q: Query,
    views: &Vec<VerifiedTileView>,
) -> bool {
    let p = Pipeline { launch: l, ring: r, wgmma, query: q };
    &&& query_valid(l, r, q)
    &&& exists|out: Coverage| #[trigger]
        complete_trace(p, &prog.body, out) && view_prefix(
            &r.slices,
            views,
            &out.consumed,
            0,
            0,
            r.slices@.len(),
        ) && match q {
            None => views.len() == r.slices.len(),
            Some((_, _, s)) => views.len() == r.slices.len() + s.len() && view_prefix(
                s,
                views,
                &out.consumed,
                16384,
                r.slices.len(),
                s@.len(),
            ),
        }
}

/// Soundness is relative to the supplied IR, not a free-standing witness or a set of flags.
pub open spec fn spec_ring_protocol_sound(
    prog: &KernelProgram,
    launch: &CoreLaunch,
    ring: &RingChannelWitness,
    producer_wg: u32,
    consumer_wgs: &Vec<u32>,
    uses_wgmma: bool,
    q_mb_opt: Query,
    cert: &ProtocolCertificate,
) -> bool {
    &&& spec_ring_layout(launch, ring)
    &&& partition_valid(launch, ring, producer_wg, consumer_wgs)
    &&& spec_wraps(ring.n_stages as nat)
    &&& spec_mbarrier_epochs_sound(ring, consumer_wgs, q_mb_opt)
    &&& spec_handoff(prog, launch, ring, uses_wgmma, q_mb_opt, &cert.tile_views)
    &&& cert.drf_proved && cert.ring_stages == ring.n_stages && cert.q_loaded == q_mb_opt.is_some()
        && cert.epilogue_fenced && cert.bulk_drained
}

pub fn check_protocol_on_program(
    prog: &KernelProgram,
    launch: &CoreLaunch,
    ring: &RingChannelWitness,
    producer_wg: u32,
    consumer_wgs: &Vec<u32>,
    uses_wgmma: bool,
    q_mb_opt: Option<(u32, u32, &Vec<StageSliceWitness>)>,
) -> (res: Result<ProtocolCertificate, CheckRejection>)
    ensures
        res matches Ok(cert) ==> spec_ring_protocol_sound(
            prog,
            launch,
            ring,
            producer_wg,
            consumer_wgs,
            uses_wgmma,
            q_mb_opt,
            &cert,
        ),
{
    check_ring_layout(launch, ring)?;
    check_query(launch, ring, q_mb_opt)?;
    if !partition(launch, ring, producer_wg, consumer_wgs) {
        return Err(failure(0, RejectCode::UniformBarrierDivergence));
    }
    proof {
        let n = ring.n_stages as nat;
        assert forall|i: nat| #[trigger]
            mbarrier_ring_slot(i + n, n) == mbarrier_ring_slot(i, n) && mbarrier_ring_phase(
                i + n,
                n,
            ) != mbarrier_ring_phase(i, n) by {
            lemma_mbarrier_ring_slot_phase_alternates(i, n);
        }
    }
    let p = Pipeline { launch, ring, query: q_mb_opt, wgmma: uses_wgmma };
    let out = check_trace(p, &prog.body)?;
    let mut views = Vec::new();
    let total = append_views(&ring.slices, &mut views, &out.consumed, 0)?;
    if !check_mbarrier_epoch_progress(
        &epoch(ring.full_mb_region, 1, 1, ring.stage_tx_bytes, total, 0),
    ) || !check_mbarrier_epoch_progress(
        &epoch(
            ring.empty_mb_region,
            ring.consumer_threads,
            consumer_wgs.len() as u32 * 128,
            0,
            0,
            1,
        ),
    ) {
        return Err(failure(0, RejectCode::MbarrierProtocolViolation));
    }
    if let Some((id, bytes, s)) = q_mb_opt {
        let q_total = append_views(s, &mut views, &out.consumed, 16384)?;
        if !check_mbarrier_epoch_progress(&epoch(id, 1, 1, bytes, q_total, 0)) {
            return Err(failure(0, RejectCode::MbarrierProtocolViolation));
        }
    }
    assert(view_prefix(&ring.slices, &views, &out.consumed, 0, 0, ring.slices@.len()));
    Ok(
        ProtocolCertificate {
            drf_proved: true,
            ring_stages: ring.n_stages,
            q_loaded: q_mb_opt.is_some(),
            tile_views: views,
            epilogue_fenced: true,
            bulk_drained: true,
        },
    )
}

// Elementwise programs have no shared ownership handoff. Only a uniform prefix may
// synchronize; after a conditional exit or a split there can be no further rendezvous.
spec fn spec_scalar_only(inst: &KernelInst) -> bool {
    matches!(inst,I::LoadParamU32{..}|I::LoadParamU64{..}|I::ReadSpecial{..}|I::MovU32{..}|I::MovF32{..}|
        I::AddU32{..}|I::SubU32{..}|I::MulLoU32{..}|I::MadLoU32{..}|I::MinU32{..}|I::ShlB32{..}|I::ShrU32{..}|
        I::AndB32{..}|I::XorB32{..}|I::SelpU32{..}|I::CvtU64U32{..}|I::OrB64Imm{..}|I::AddU64{..}|I::AddU64Imm{..}|I::MulWideU32{..}|
        I::SetpU32{..}|I::AddF32{..}|I::SubF32{..}|I::MulF32{..}|
        I::FmaRnF32{..}|I::MaxF32{..}|I::SelpF32{..}|I::Ex2ApproxF32{..}|I::RcpApproxFtzF32{..}|I::CvtRnBf16x2F32{..}|
        I::LdGlobalF32{..}|I::StGlobalF32{..}|I::LdGlobalBf16ToF32{..}|I::StGlobalF32AsBf16{..})
}

fn scalar_only(inst: &KernelInst) -> bool
    returns
        spec_scalar_only(inst),
{
    matches!(inst,I::LoadParamU32{..}|I::LoadParamU64{..}|I::ReadSpecial{..}|I::MovU32{..}|I::MovF32{..}|
        I::AddU32{..}|I::SubU32{..}|I::MulLoU32{..}|I::MadLoU32{..}|I::MinU32{..}|I::ShlB32{..}|I::ShrU32{..}|
        I::AndB32{..}|I::XorB32{..}|I::SelpU32{..}|I::CvtU64U32{..}|I::OrB64Imm{..}|I::AddU64{..}|I::AddU64Imm{..}|I::MulWideU32{..}|
        I::SetpU32{..}|I::AddF32{..}|I::SubF32{..}|I::MulF32{..}|
        I::FmaRnF32{..}|I::MaxF32{..}|I::SelpF32{..}|I::Ex2ApproxF32{..}|I::RcpApproxFtzF32{..}|I::CvtRnBf16x2F32{..}|
        I::LdGlobalF32{..}|I::StGlobalF32{..}|I::LdGlobalBf16ToF32{..}|I::StGlobalF32AsBf16{..})
}

spec fn simple(b: &Vec<KernelStmt>, depth: nat, top: bool, n: nat) -> bool
    decreases depth, n,
{
    n == 0 || (depth > 0 && simple(b, depth, top, (n - 1) as nat) && match &b@[n - 1] {
        KernelStmt::Inst { inst, .. } => spec_scalar_only(inst) || (inst == I::BarSync && top
            && forall|j: int| 0 <= j < n - 1 ==> #[trigger] straight(&b@[j])),
        KernelStmt::If { then_body, else_body, .. } => simple(
            then_body,
            (depth - 1) as nat,
            false,
            then_body@.len(),
        ) && simple(else_body, (depth - 1) as nat, false, else_body@.len()),
        KernelStmt::WhileLtU32 { body, step, .. } => *step > 0 && simple(
            body,
            (depth - 1) as nat,
            false,
            body@.len(),
        ),
    })
}

spec fn straight(stmt: &KernelStmt) -> bool {
    matches!(stmt,KernelStmt::Inst{..})
}

spec fn store_free(b: &Vec<KernelStmt>, depth: nat, n: nat) -> bool
    decreases depth, n,
{
    n == 0 || (depth > 0 && store_free(b, depth, (n - 1) as nat) && match &b@[n - 1] {
        KernelStmt::Inst {
            inst,
            ..
        } => !matches!(inst, I::StGlobalF32 { .. } | I::StGlobalF32AsBf16 { .. }),
        KernelStmt::If { then_body, else_body, .. } => store_free(
            then_body,
            (depth - 1) as nat,
            then_body@.len(),
        ) && store_free(else_body, (depth - 1) as nat, else_body@.len()),
        KernelStmt::WhileLtU32 { body, .. } => store_free(body, (depth - 1) as nat, body@.len()),
    })
}

fn check_simple(b: &Vec<KernelStmt>, depth: u32, top: bool) -> (res: Result<bool, CheckRejection>)
    ensures
        res is Ok ==> simple(b, depth as nat, top, b@.len()),
        res matches Ok(no_stores) ==> no_stores == store_free(b, depth as nat, b@.len()),
    decreases depth,
{
    if depth == 0 {
        return Err(failure(0, RejectCode::UnsupportedInstructionPattern));
    }
    let mut i = 0usize;
    let mut uniform_prefix = top;
    let mut no_stores = true;
    while i < b.len()
        invariant
            i <= b.len(),
            depth > 0,
            simple(b, depth as nat, top, i as nat),
            no_stores == store_free(b, depth as nat, i as nat),
            uniform_prefix ==> top && forall|j: int| 0 <= j < i ==> #[trigger] straight(&b@[j]),
        decreases b.len() - i,
    {
        match &b[i] {
            KernelStmt::Inst { inst, site_id } => {
                if matches!(inst,I::BarSync) {
                    if !uniform_prefix {
                        return Err(failure(*site_id, RejectCode::UniformBarrierDivergence));
                    }
                } else if !scalar_only(inst) {
                    let code = match inst {
                        I::LdMatrixX4B16 { .. } => RejectCode::SharedUninitRead,
                        _ => RejectCode::UnsupportedInstructionPattern,
                    };
                    return Err(failure(*site_id, code));
                }
                if matches!(inst, I::StGlobalF32 { .. } | I::StGlobalF32AsBf16 { .. }) {
                    no_stores = false;
                }
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let then_free = check_simple(then_body, depth - 1, false)?;
                let else_free = check_simple(else_body, depth - 1, false)?;
                no_stores = no_stores && then_free && else_free;
                uniform_prefix = false;
            },
            KernelStmt::WhileLtU32 { body, step, site_id, .. } => {
                if *step == 0 {
                    return Err(failure(*site_id, RejectCode::LoopNonTerminating));
                }
                let body_free = check_simple(body, depth - 1, false)?;
                no_stores = no_stores && body_free;
                uniform_prefix = false;
            },
        }
        i += 1;
    }
    Ok(no_stores)
}

pub closed spec fn spec_simple_sync(prog: &KernelProgram) -> bool {
    simple(&prog.body, 32, true, prog.body@.len())
}

pub closed spec fn spec_no_global_stores(prog: &KernelProgram) -> bool {
    store_free(&prog.body, 32, prog.body@.len())
}

// The synchronization walk does not establish disjoint global write addresses.
pub fn check_simple_sync_protocol(prog: &KernelProgram, launch: &CoreLaunch) -> (res: Result<
    ProtocolCertificate,
    CheckRejection,
>)
    ensures
        res matches Ok(c) ==> spec_simple_sync(prog) && c.drf_proved == spec_no_global_stores(prog)
            && c.ring_stages == 0 && !c.q_loaded && c.tile_views.len() == 0 && c.bulk_drained,
{
    if launch.block[0] == 0 || launch.block[0] > 1024 || launch.block[1] != 1 || launch.block[2]
        != 1 {
        return Err(failure(0, RejectCode::InvalidBlockDims));
    }
    let no_stores = check_simple(&prog.body, 32, true)?;
    Ok(
        ProtocolCertificate {
            drf_proved: no_stores,
            ring_stages: 0,
            q_loaded: false,
            tile_views: Vec::new(),
            epilogue_fenced: false,
            bulk_drained: true,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_spec_model::TargetArch;
    use U32Operand::{Imm, Reg};

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn d(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn pred(id: u32) -> Pred {
        Pred { id }
    }
    fn inst(inst: I) -> KernelStmt {
        KernelStmt::Inst { site_id: 1, inst }
    }
    fn branch(id: u32, then_body: Vec<KernelStmt>, else_body: Vec<KernelStmt>) -> KernelStmt {
        KernelStmt::If {
            site_id: 2,
            cond: pred(id),
            then_body,
            else_body,
        }
    }
    fn mov(id: u32, val: u32) -> KernelStmt {
        inst(I::MovU32 {
            dst_r: r(id),
            src_u32: Imm { val },
        })
    }
    fn plus(dst: u32, src: u32, val: u32) -> KernelStmt {
        inst(I::AddU32 {
            dst_r: r(dst),
            lhs_r: r(src),
            rhs_u32: Imm { val },
        })
    }
    fn sum(dst: u32, src: u32, rhs: u32) -> KernelStmt {
        inst(I::AddU32 {
            dst_r: r(dst),
            lhs_r: r(src),
            rhs_u32: Reg { reg: r(rhs) },
        })
    }
    fn shift(dst: u32, src: u32, shift: u32) -> KernelStmt {
        inst(I::ShlB32 {
            dst_r: r(dst),
            src_r: r(src),
            shift,
        })
    }
    fn cmp(id: u32, src: u32, op: CmpOp, val: u32) -> KernelStmt {
        inst(I::SetpU32 {
            dst_p: pred(id),
            op,
            lhs_r: r(src),
            rhs_u32: Imm { val },
        })
    }
    fn base(id: u32, region_id: u32) -> KernelStmt {
        inst(I::SmemBase {
            dst_r: r(id),
            region_id,
        })
    }
    fn mb(id: u32) -> MbarTarget {
        MbarTarget::AddrReg { addr: r(id) }
    }
    fn load_tile(map_id: u32, dst: u32, mbar: MbarTarget, coords: [Reg32; 2]) -> KernelStmt {
        inst(I::TmaLoadG2S {
            map_id,
            desc_rd: d(map_id),
            dst_smem: r(dst),
            coords: coords.to_vec(),
            mbar,
        })
    }
    fn descriptor(body: &mut Vec<KernelStmt>, i: u32, addr: u32) {
        body.extend([
            inst(I::ShrU32 {
                dst_r: r(i),
                src_r: r(addr),
                shift: 4,
            }),
            inst(I::AndB32 {
                dst_r: r(i + 1),
                src_r: r(i),
                mask: 0x3fff,
            }),
            inst(I::CvtU64U32 {
                dst_rd: d(i),
                src_r: r(i + 1),
            }),
            inst(I::OrB64Imm {
                dst_rd: d(i + 1),
                src_rd: d(i),
                imm64: 0x4000004000010000,
            }),
        ]);
    }
    fn output(i: u32, region: u32, private: bool) -> Vec<KernelStmt> {
        let (mask, count, pitch) = if private {
            (127, 4, 2048)
        } else {
            (255, 2, 4096)
        };
        let mut body = vec![
            base(i, region),
            inst(I::AndB32 {
                dst_r: r(i + 1),
                src_r: r(0),
                mask,
            }),
            shift(i + 2, i + 1, 4),
            sum(i + 3, i, i + 2),
        ];
        for j in 0..count {
            body.push(plus(i + 4 + j, i + 3, j * pitch));
            body.push(inst(I::StMatrixX4B16 {
                addr_r: r(i + 4 + j),
                vals_r4: [r(0); 4],
                trans: false,
            }));
        }
        body
    }

    fn arm(i: u32, n: u32, producer: bool, wgmma: bool, q: bool) -> Vec<KernelStmt> {
        let mut arm = vec![mov(i, 0), mov(i + 1, 0), mov(i + 2, u32::from(producer))];
        let st = i + 1;
        let par = i + 2;
        let full = mb(i + 4);
        let empty = mb(i + 5);
        let mut body = vec![
            shift(i + 3, st, 3),
            sum(i + 4, 2, i + 3),
            sum(i + 5, 3, i + 3),
            inst(I::MbarrierWaitParity {
                target: if producer { empty } else { full },
                parity: ParityOperand::Reg { reg: r(par) },
                pred: pred(i + 1),
            }),
        ];
        let mut addresses = vec![
            shift(i + 6, st, 14),
            sum(i + 7, 4, i + 6),
            plus(i + 8, i + 7, 8192),
        ];
        if producer {
            let coords = if q { [r(7), r(i)] } else { [r(i), r(7)] };
            addresses.extend([
                inst(I::MbarrierArriveExpectTx {
                    target: full,
                    tx_bytes: 16384,
                }),
                load_tile(0, i + 7, full, coords),
                load_tile(1, i + 8, full, coords),
            ]);
            body.push(branch(0, addresses, vec![]));
        } else {
            body.extend(addresses);
            if wgmma {
                descriptor(&mut body, i + 9, i + 7);
                descriptor(&mut body, i + 11, i + 8);
                if q {
                    descriptor(&mut body, i + 13, 6);
                }
                body.push(inst(I::WgmmaFence));
                for left in [i + 10, i + 14].into_iter().take(if q { 2 } else { 1 }) {
                    body.push(inst(I::WgmmaMmaAsyncSsBf16 {
                        d_regs: (0..32).map(|id| RegF32 { id }).collect(),
                        desc_a: d(left),
                        desc_b: d(i + 12),
                        n_dim: 64,
                        scale_d: true,
                        trans_a: false,
                        trans_b: false,
                    }));
                }
                body.extend([
                    inst(I::WgmmaCommitGroup),
                    inst(I::WgmmaWaitGroup { max_pending: 0 }),
                ]);
            } else {
                for (index, addr) in [i + 7, i + 8, 6]
                    .into_iter()
                    .take(if q { 3 } else { 2 })
                    .enumerate()
                {
                    let dst = 200 + index as u32 * 4;
                    body.push(inst(I::LdMatrixX4B16 {
                        dst_r4: [r(dst), r(dst + 1), r(dst + 2), r(dst + 3)],
                        addr_r: r(addr),
                        trans: false,
                    }));
                }
                body.push(inst(I::MmaSyncBf16M16N8K16 {
                    d_f4: [RegF32 { id: 0 }; 4],
                    a_r4: [r(200), r(201), r(202), r(203)],
                    b_r2: [r(204), r(205)],
                    c_f4: [RegF32 { id: 0 }; 4],
                }));
            }
            body.push(inst(I::MbarrierArrive { target: empty }));
        }
        let next = i + 15;
        let flip = i + 16;
        body.extend([
            plus(next, st, 1),
            cmp(i + 2, next, CmpOp::Eq, n),
            mov(flip, 0),
            inst(I::XorB32 {
                dst_r: r(flip),
                lhs_r: r(par),
                rhs_u32: Imm { val: 1 },
            }),
            inst(I::SelpU32 {
                dst_r: r(par),
                a_u32: Reg { reg: r(flip) },
                b_u32: Reg { reg: r(par) },
                pred: pred(i + 2),
            }),
            inst(I::SelpU32 {
                dst_r: r(st),
                a_u32: Imm { val: 0 },
                b_u32: Reg { reg: r(next) },
                pred: pred(i + 2),
            }),
        ]);
        arm.push(KernelStmt::WhileLtU32 {
            site_id: 3,
            iv: r(i),
            limit: r(5),
            step: 64,
            cond_pred: pred(i),
            loop_state_u32: vec![r(st), r(par)],
            loop_state_f32: vec![],
            body,
        });
        if wgmma && !producer {
            arm.extend(output(i + 17, if i == 70 { 5 } else { 6 }, true));
        }
        arm
    }

    fn program(body: Vec<KernelStmt>) -> KernelProgram {
        KernelProgram {
            reg_r_count: 256,
            reg_rd_count: 160,
            reg_f_count: 32,
            reg_h_count: 0,
            reg_p_count: 128,
            body,
        }
    }
    fn pipeline(n: u32, wgmma: bool, q: bool) -> KernelProgram {
        let mut body = vec![
            inst(I::ReadSpecial {
                dst_r: r(0),
                reg: SpecialReg::TidX,
            }),
            inst(I::ShrU32 {
                dst_r: r(1),
                src_r: r(0),
                shift: 7,
            }),
            cmp(0, 0, CmpOp::Eq, 0),
            cmp(1, 1, CmpOp::Eq, 0),
            cmp(2, 1, CmpOp::Eq, 1),
            cmp(3, 1, CmpOp::Ne, 0),
            base(2, 1),
            base(3, 2),
            base(4, 0),
            inst(I::LoadParamU32 {
                dst_r: r(5),
                param_id: 4,
            }),
            plus(6, 4, n * 16384),
            mov(7, 0),
        ];
        for id in 0..4 {
            body.push(inst(I::LoadParamTensorMap {
                dst_rd: d(id),
                param_id: id,
            }));
        }
        let mut init = vec![];
        let query = MbarTarget::StaticRegion { region_id: 3 };
        if q {
            init.push(inst(I::MbarrierInit {
                target: query,
                expected_arrivals: 1,
            }));
        }
        for slot in 0..n {
            let a = 10 + 2 * slot;
            init.extend([
                plus(a, 2, slot * 8),
                plus(a + 1, 3, slot * 8),
                inst(I::MbarrierInit {
                    target: mb(a),
                    expected_arrivals: 1,
                }),
                inst(I::MbarrierInit {
                    target: mb(a + 1),
                    expected_arrivals: 256,
                }),
            ]);
        }
        init.push(inst(I::FenceMbarrierInitReleaseCluster));
        body.extend([branch(0, init, vec![]), inst(I::BarSync)]);
        if q {
            body.push(branch(
                0,
                vec![
                    inst(I::MbarrierArriveExpectTx {
                        target: query,
                        tx_bytes: 8192,
                    }),
                    load_tile(2, 6, query, [r(7), r(7)]),
                ],
                vec![],
            ));
            body.push(inst(I::MbarrierWaitParity {
                target: query,
                parity: ParityOperand::Imm { val: 0 },
                pred: pred(4),
            }));
        }
        let consumers = if wgmma {
            vec![branch(
                2,
                arm(70, n, false, true, q),
                arm(100, n, false, true, q),
            )]
        } else {
            arm(70, n, false, false, q)
        };
        body.extend([
            branch(1, arm(40, n, true, wgmma, q), consumers),
            inst(I::BarSync),
        ]);
        if !wgmma {
            body.extend([branch(3, output(140, 0, false), vec![]), inst(I::BarSync)]);
        }
        body.push(inst(I::FenceProxyAsyncSharedCta));
        let mut stores = vec![];
        for region in if wgmma { vec![5, 6] } else { vec![0] } {
            stores.push(base(150 + region, region));
            stores.push(inst(I::TmaStoreS2G {
                map_id: 3,
                desc_rd: d(3),
                coords: vec![r(0), r(0)],
                src_smem: r(150 + region),
            }));
        }
        stores.extend([
            inst(I::BulkCommitGroup),
            inst(I::BulkWaitGroup {
                max_pending: 0,
                read_only: false,
            }),
        ]);
        body.push(branch(0, stores, vec![]));
        program(body)
    }

    fn launch(n: u32, wgmma: bool) -> CoreLaunch {
        let shared_regions = [0, 4, 5, 6, 1, 2, 3]
            .into_iter()
            .map(|id| {
                let mb = (1..=3).contains(&id);
                CoreSharedDecl {
                    region_id: id,
                    name: vec![b's', b'0' + id as u8],
                    align_bytes: if mb {
                        16
                    } else if id == 0 && !wgmma {
                        1024
                    } else {
                        128
                    },
                    elem_bytes: if mb { 8 } else { 1 },
                    count: match id {
                        0 => 0,
                        1 | 2 => n,
                        3 => 1,
                        _ => 8192,
                    },
                    is_extern: id == 0,
                    elem_kind: if mb {
                        SharedElemKind::B64
                    } else {
                        SharedElemKind::B8
                    },
                }
            })
            .collect();
        let tensor_maps = (0..4)
            .map(|map_id| CoreTensorMapDecl {
                map_id,
                buf_id: map_id,
                box_dims: vec![64, 64],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor128B,
                oob_zero: true,
            })
            .collect();
        let params = (0..5)
            .map(|param_id| CoreParamDecl {
                param_id,
                name: vec![b'p', b'0' + param_id as u8],
                kind: if param_id == 4 {
                    CoreParamKind::ScalarDim { dim_id: 0 }
                } else {
                    CoreParamKind::TensorMap { map_id: param_id }
                },
            })
            .collect();
        CoreLaunch {
            entry_name: b"compute".to_vec(),
            target_arch: if wgmma {
                TargetArch::Sm90a
            } else {
                TargetArch::Sm120a
            },
            block: [384, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 24584 + 16 * n,
            dynamic_smem_bytes: n * 16384 + 8192,
            max_smem_limit: 131072,
            maxnreg: None,
            params,
            tensor_maps,
            shared_regions,
        }
    }
    fn slice(map_id: u32, base_offset: u32, role: TileRole) -> StageSliceWitness {
        StageSliceWitness {
            smem_region_id: 0,
            base_offset,
            stage_stride: if map_id == 2 { 0 } else { 16384 },
            tile_bytes: 8192,
            map_id,
            buf_id: map_id,
            swizzle: SwizzleKind::Xor128B,
            role,
            logical_rows: 64,
            logical_cols: 64,
            row_offset_in_cta: 0,
            col_offset_in_cta: 0,
        }
    }
    fn ring(n: u32) -> RingChannelWitness {
        RingChannelWitness {
            full_mb_region: 1,
            empty_mb_region: 2,
            n_stages: n,
            consumer_threads: 256,
            stage_tx_bytes: 16384,
            slices: vec![
                slice(0, 0, TileRole::ContractLhs),
                slice(1, 8192, TileRole::ContractRhs),
            ],
        }
    }
    fn check(
        prog: &KernelProgram,
        n: u32,
        wgmma: bool,
        q: bool,
    ) -> Result<ProtocolCertificate, CheckRejection> {
        let mut channel = ring(n);
        if q {
            channel.slices[0].role = TileRole::AttnK;
            channel.slices[1].role = TileRole::AttnV;
        }
        let query = vec![slice(2, n * 16384, TileRole::AttnQ)];
        check_protocol_on_program(
            prog,
            &launch(n, wgmma),
            &channel,
            0,
            &vec![1, 2],
            wgmma,
            q.then_some((3, 8192, &query)),
        )
    }
    #[test]
    fn producer_consumer_handoff_and_bulk_store() {
        for n in [2, 3] {
            for wgmma in [false, true] {
                for q in [false, true] {
                    let cert = check(&pipeline(n, wgmma, q), n, wgmma, q).unwrap();
                    assert!(cert.drf_proved && cert.bulk_drained && cert.epilogue_fenced);
                    assert_eq!((cert.ring_stages, cert.q_loaded), (n, q));
                    assert_eq!(cert.tile_views.len(), 2 + usize::from(q));
                    assert!(cert
                        .tile_views
                        .iter()
                        .all(|v| v.producer_verified && v.consumer_verified));
                }
            }
        }
    }
    fn change(b: &mut [KernelStmt], f: impl Fn(&mut I) -> bool + Copy) -> bool {
        b.iter_mut().any(|x| match x {
            KernelStmt::Inst { inst, .. } => f(inst),
            KernelStmt::If {
                then_body,
                else_body,
                ..
            } => change(then_body, f) || change(else_body, f),
            KernelStmt::WhileLtU32 { body, .. } => change(body, f),
        })
    }
    fn defect(wgmma: bool, q: bool, f: fn(&mut I) -> bool) {
        let mut prog = pipeline(3, wgmma, q);
        assert!(change(&mut prog.body, f));
        assert!(check(&prog, 3, wgmma, q).is_err());
    }
    fn redirect_store(prog: &mut KernelProgram, dst: u32) {
        assert!(change(&mut prog.body, |i| match i {
            I::TmaStoreS2G {
                map_id, desc_rd, ..
            } => {
                *map_id = dst;
                *desc_rd = d(dst);
                true
            }
            _ => false,
        }));
    }

    #[test]
    fn bulk_stores_reject_input_maps_and_buffer_aliases() {
        let invalid = reject(
            RejectVerdict::Fail,
            CheckDomain::Memory,
            1,
            RejectCode::InvalidTensorMap,
        );
        for q in [false, true] {
            for dst in 0..(2 + u32::from(q)) {
                let mut prog = pipeline(2, false, q);
                redirect_store(&mut prog, dst);
                assert_eq!(check(&prog, 2, false, q).unwrap_err(), invalid);
            }
        }
        let prog = pipeline(2, false, false);
        let mut l = launch(2, false);
        l.tensor_maps[3].buf_id = 1;
        assert_eq!(
            check_protocol_on_program(&prog, &l, &ring(2), 0, &vec![1, 2], false, None)
                .unwrap_err(),
            invalid
        );
    }

    #[test]
    fn bulk_stores_may_use_multiple_maps_only_for_one_output_buffer() {
        let mut prog = pipeline(2, true, false);
        redirect_store(&mut prog, 2);
        let mut l = launch(2, true);
        let run = |l: &CoreLaunch| {
            check_protocol_on_program(&prog, l, &ring(2), 0, &vec![1, 2], true, None)
        };
        assert_eq!(
            run(&l).unwrap_err(),
            reject(
                RejectVerdict::Fail,
                CheckDomain::Memory,
                1,
                RejectCode::InvalidTensorMap
            )
        );
        l.tensor_maps[2].buf_id = 3;
        assert!(run(&l).is_ok());
    }

    #[test]
    fn software_matrix_reads_and_bulk_stores_require_aligned_slabs() {
        let prog = pipeline(2, false, false);
        let mut l = launch(2, false);
        let mut channel = ring(2);
        let run = |l: &CoreLaunch, channel: &RingChannelWitness| {
            check_protocol_on_program(&prog, l, channel, 0, &vec![1, 2], false, None)
        };
        for (swizzle, align, cols) in [
            (SwizzleKind::Xor32B, 256, 16),
            (SwizzleKind::Xor64B, 512, 32),
            (SwizzleKind::Xor128B, 1024, 64),
        ] {
            for s in &mut channel.slices {
                s.swizzle = swizzle;
                s.logical_cols = cols;
                s.logical_rows = 4096 / cols;
            }
            for map in &mut l.tensor_maps {
                map.swizzle = swizzle;
                map.box_dims = vec![cols, 4096 / cols];
            }
            l.shared_regions[0].align_bytes = align / 2;
            assert_eq!(
                run(&l, &channel).unwrap_err().code,
                RejectCode::SharedAlignmentViolation
            );
            l.shared_regions[0].align_bytes = align;
            assert!(run(&l, &channel).is_ok());
            let mut s = channel.slices[0];
            s.base_offset = align / 2;
            assert!(!read_aligned(&l, s, 2, 16));
            s.base_offset = 0;
            s.stage_stride += align / 2;
            assert!(!read_aligned(&l, s, 2, 16));
            if align < 1024 {
                l.tensor_maps[3].swizzle = SwizzleKind::Xor128B;
                l.tensor_maps[3].box_dims = vec![64, 64];
                assert_eq!(
                    run(&l, &channel).unwrap_err().code,
                    RejectCode::SharedAlignmentViolation
                );
            }
        }
    }

    #[test]
    fn descriptor_inputs_use_row_alignment_but_static_outputs_use_physical_placement() {
        let prog = pipeline(2, true, false);
        let mut l = launch(2, true);
        let run = |l: &CoreLaunch| {
            check_protocol_on_program(&prog, l, &ring(2), 0, &vec![1, 2], true, None)
        };
        assert_eq!(l.shared_regions[0].align_bytes, 128);
        assert!(run(&l).is_ok());
        l.shared_regions[1].count += 128;
        l.static_smem_bytes += 128;
        assert_eq!(
            run(&l).unwrap_err().code,
            RejectCode::SharedAlignmentViolation
        );
    }

    fn elected_pipeline(wgmma: bool, q: bool) -> KernelProgram {
        let mut prog = pipeline(2, wgmma, q);
        let producer = prog
            .body
            .iter_mut()
            .find_map(|s| match s {
                KernelStmt::If {
                    cond, then_body, ..
                } if cond.id == 1 => Some(then_body),
                _ => None,
            })
            .unwrap();
        let mut elected = std::mem::take(producer);
        let Some(KernelStmt::WhileLtU32 { body, .. }) = elected.last_mut() else {
            panic!("missing producer loop");
        };
        let index = body
            .iter()
            .position(|s| matches!(s, KernelStmt::If { cond, .. } if cond.id == 0))
            .unwrap();
        let KernelStmt::If { then_body, .. } = body.remove(index) else {
            panic!("missing elected load");
        };
        body.splice(index..index, then_body);
        if wgmma {
            producer.push(inst(I::SetMaxNReg {
                regs: 40,
                is_inc: false,
            }));
        }
        producer.push(branch(0, elected, vec![]));
        prog
    }

    #[test]
    fn elected_producer_loop_requires_alternating_parity() {
        for wgmma in [false, true] {
            for q in [false, true] {
                let mut prog = elected_pipeline(wgmma, q);
                assert!(check(&prog, 2, wgmma, q).is_ok());
                assert!(change(&mut prog.body, |i| match i {
                    I::SelpU32 {
                        dst_r,
                        a_u32,
                        b_u32,
                        ..
                    } if dst_r.id == 42 => {
                        *a_u32 = *b_u32;
                        true
                    }
                    _ => false,
                }));
                assert_eq!(
                    check(&prog, 2, wgmma, q).unwrap_err().code,
                    RejectCode::MbarrierParityMismatch
                );
            }
        }
    }

    #[test]
    fn elected_producer_loop_checks_transfer_bytes_and_reduction_axis() {
        for q in [false, true] {
            let mut prog = elected_pipeline(false, q);
            assert!(change(&mut prog.body, |i| match i {
                I::MbarrierArriveExpectTx { tx_bytes, .. } if *tx_bytes == 16384 => {
                    *tx_bytes /= 2;
                    true
                }
                _ => false,
            }));
            assert_eq!(
                check(&prog, 2, false, q).unwrap_err().code,
                RejectCode::MbarrierTxBytesMismatch
            );
            let mut prog = elected_pipeline(false, q);
            assert!(change(&mut prog.body, |i| match i {
                I::TmaLoadG2S {
                    map_id: 1, coords, ..
                } => {
                    coords.swap(0, 1);
                    true
                }
                _ => false,
            }));
            assert_eq!(
                check(&prog, 2, false, q).unwrap_err().code,
                RejectCode::FragmentCoordMismatch
            );
        }
    }

    #[test]
    fn producer_reduction_coordinate_tracks_the_correct_induction_axis() {
        for q in [false, true] {
            let mut prog = pipeline(2, false, q);
            assert!(change(&mut prog.body, |inst| match inst {
                I::TmaLoadG2S {
                    map_id: 0, coords, ..
                } => {
                    coords.swap(0, 1);
                    true
                }
                _ => false,
            }));
            assert_eq!(
                check(&prog, 2, false, q).unwrap_err().code,
                RejectCode::FragmentCoordMismatch
            );
            assert!(change(&mut prog.body, |inst| match inst {
                I::TmaLoadG2S {
                    map_id: 0, coords, ..
                } => {
                    coords.fill(r(7));
                    true
                }
                _ => false,
            }));
            assert_eq!(
                check(&prog, 2, false, q).unwrap_err().code,
                RejectCode::FragmentCoordMismatch
            );
        }
    }

    #[test]
    fn producer_rejects_identical_global_rectangles_across_map_and_register_ids() {
        let mut prog = pipeline(2, false, false);
        let mut l = launch(2, false);
        let mut channel = ring(2);
        l.tensor_maps[1].buf_id = 0;
        channel.slices[1].buf_id = 0;
        channel.slices[1].role = TileRole::ContractLhs;
        let run = |prog: &KernelProgram, channel: &RingChannelWitness| {
            check_protocol_on_program(prog, &l, channel, 0, &vec![1, 2], false, None)
        };
        prog.body.insert(0, mov(8, 0));
        assert!(change(&mut prog.body, |inst| match inst {
            I::TmaLoadG2S {
                map_id: 1, coords, ..
            } => {
                coords[1] = r(8);
                true
            }
            _ => false,
        }));
        assert_eq!(
            run(&prog, &channel).unwrap_err().code,
            RejectCode::ReductionCoverageDuplicate
        );
        channel.slices[1].row_offset_in_cta = 64;
        assert_eq!(
            run(&prog, &channel).unwrap_err().code,
            RejectCode::FragmentCoordMismatch
        );
        prog.body[0] = mov(8, 64);
        assert!(run(&prog, &channel).is_ok());
        prog.body.remove(0);
        let index = prog.body.iter().position(|s| *s == mov(7, 0)).unwrap();
        prog.body[index] = inst(I::ReadSpecial {
            dst_r: r(7),
            reg: SpecialReg::CtaIdY,
        });
        prog.body.insert(index + 1, plus(8, 7, 64));
        assert!(run(&prog, &channel).is_ok());
    }

    #[test]
    fn stale_stage_wrong_stride_and_parity_overwrite() {
        defect(false, false, |i| match i {
            I::MovU32 { dst_r, src_u32 } if dst_r.id == 42 => {
                *src_u32 = Imm { val: 0 };
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::MovU32 { dst_r, src_u32 } if dst_r.id == 102 => {
                *src_u32 = Imm { val: 1 };
                true
            }
            _ => false,
        });
        defect(false, false, |i| match i {
            I::XorB32 { dst_r, .. } => {
                *i = I::MovU32 {
                    dst_r: *dst_r,
                    src_u32: Imm { val: 0 },
                };
                true
            }
            _ => false,
        });
        defect(false, false, |i| match i {
            I::ShlB32 { dst_r, shift, .. } if dst_r.id == 76 => {
                *shift = 13;
                true
            }
            _ => false,
        });
        defect(false, false, |i| match i {
            I::SetpU32 { dst_p, rhs_u32, .. } if dst_p.id == 42 => {
                *rhs_u32 = Imm { val: 2 };
                true
            }
            _ => false,
        });
    }
    #[test]
    fn rejects_incomplete_barrier_and_tma_epochs() {
        defect(false, false, |i| match i {
            I::MbarrierInit {
                expected_arrivals, ..
            } if *expected_arrivals == 256 => {
                *expected_arrivals = 128;
                true
            }
            _ => false,
        });
        defect(false, false, |i| match i {
            I::FenceMbarrierInitReleaseCluster => {
                *i = I::BarSync;
                true
            }
            _ => false,
        });
        for q in [false, true] {
            defect(false, q, |i| match i {
                I::MbarrierArriveExpectTx { tx_bytes, .. } => {
                    *tx_bytes -= 16;
                    true
                }
                _ => false,
            });
            defect(false, q, |i| match i {
                I::TmaLoadG2S { dst_smem, .. } => {
                    *dst_smem = r(4);
                    true
                }
                _ => false,
            });
        }
        defect(true, true, |i| match i {
            I::MbarrierWaitParity {
                parity: ParityOperand::Imm { val },
                ..
            } => {
                *val = 1;
                true
            }
            _ => false,
        });
    }
    #[test]
    fn rejects_early_release_and_unfenced_stores() {
        defect(true, false, |i| match i {
            I::WgmmaWaitGroup { .. } => {
                *i = I::MbarrierArrive { target: mb(75) };
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::WgmmaWaitGroup { max_pending } => {
                *max_pending = 1;
                true
            }
            _ => false,
        });
        let mut prog = pipeline(2, false, false);
        let split = prog
            .body
            .iter()
            .position(|x| matches!(x,KernelStmt::If{cond,..} if cond.id==1))
            .unwrap();
        prog.body.remove(split + 1);
        assert!(check(&prog, 2, false, false).is_err());
        defect(false, false, |i| match i {
            I::FenceProxyAsyncSharedCta => {
                *i = I::MovU32 {
                    dst_r: r(240),
                    src_u32: Imm { val: 0 },
                };
                true
            }
            _ => false,
        });
        defect(false, false, |i| match i {
            I::BulkWaitGroup { read_only, .. } => {
                *read_only = true;
                true
            }
            _ => false,
        });
        let mut prog = pipeline(2, true, false);
        if let Some(KernelStmt::If { then_body, .. }) = prog.body.last_mut() {
            then_body.pop();
        }
        assert!(check(&prog, 2, true, false).is_err());
    }
    #[test]
    fn rejects_invalid_guards_descriptors_and_group_boundaries() {
        defect(false, false, |i| match i {
            I::SetpU32 { dst_p, rhs_u32, .. } if dst_p.id == 0 => {
                *rhs_u32 = Imm { val: 1 };
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::WgmmaMmaAsyncSsBf16 { desc_b, .. } => {
                *desc_b = d(1);
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::WgmmaFence => {
                *i = I::MovU32 {
                    dst_r: r(241),
                    src_u32: Imm { val: 0 },
                };
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::WgmmaCommitGroup => {
                *i = I::MovU32 {
                    dst_r: r(241),
                    src_u32: Imm { val: 0 },
                };
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::BulkWaitGroup { max_pending, .. } => {
                *max_pending = 1;
                true
            }
            _ => false,
        });
        defect(false, false, |i| match i {
            I::AndB32 { mask, .. } if *mask == 255 => {
                *mask = 127;
                true
            }
            _ => false,
        });
        defect(true, false, |i| match i {
            I::SmemBase { region_id, .. } if *region_id == 5 => {
                *region_id = 0;
                true
            }
            _ => false,
        });
    }

    #[test]
    fn rejects_missing_cta_joins_and_out_of_bounds_boxes() {
        for position in 0..3 {
            let mut prog = pipeline(2, false, true);
            let pos = prog
                .body
                .iter()
                .enumerate()
                .filter(|(_, stmt)| {
                    matches!(
                        stmt,
                        KernelStmt::Inst {
                            inst: I::BarSync,
                            ..
                        }
                    )
                })
                .nth(position)
                .unwrap()
                .0;
            prog.body.remove(pos);
            assert!(check(&prog, 2, false, true).is_err());
        }
        let mut l = launch(3, false);
        l.dynamic_smem_bytes = 3 * 16384 - 1;
        assert!(check_ring_layout(&l, &ring(3)).is_err());
        l = launch(3, false);
        l.shared_regions[4].align_bytes = 8;
        assert!(check_ring_layout(&l, &ring(3)).is_err());
        l = launch(3, false);
        l.tensor_maps[0].box_dims[1] = 128;
        assert!(check_protocol_on_program(
            &pipeline(3, false, false),
            &l,
            &ring(3),
            0,
            &vec![1, 2],
            false,
            None
        )
        .is_err());
    }

    #[test]
    fn rejects_aliases_and_wrong_consumer_partition() {
        let l = launch(3, false);
        let mut channel = ring(3);
        for offset in [0, 16384, 128, 8193] {
            channel.slices[1].base_offset = offset;
            assert!(check_ring_layout(&l, &channel).is_err());
        }
        channel = ring(3);
        channel.consumer_threads = 128;
        assert!(check_ring_layout(&l, &channel).is_err());
        assert!(check_protocol_on_program(
            &pipeline(3, false, false),
            &l,
            &ring(3),
            0,
            &vec![1, 1],
            false,
            None
        )
        .is_err());
        let query = vec![slice(2, 8192, TileRole::AttnQ)];
        assert!(check_protocol_on_program(
            &pipeline(3, false, true),
            &l,
            &ring(3),
            0,
            &vec![1, 2],
            false,
            Some((3, 8192, &query))
        )
        .is_err());
    }
    #[test]
    fn simple_sync_does_not_certify_global_store_race_freedom() {
        let l = launch(2, false);
        let store = inst(I::StGlobalF32 {
            addr_rd: d(0),
            val_f: RegF32 { id: 0 },
        });
        let nested = KernelStmt::WhileLtU32 {
            site_id: 3,
            iv: r(0),
            limit: r(1),
            step: 1,
            cond_pred: pred(1),
            loop_state_u32: vec![],
            loop_state_f32: vec![],
            body: vec![inst(I::StGlobalF32AsBf16 {
                addr_rd: d(0),
                tmp_h: Reg16 { id: 0 },
                val_f: RegF32 { id: 0 },
            })],
        };
        for body in [
            vec![store, mov(1, 0)],
            vec![branch(0, vec![], vec![nested])],
        ] {
            assert!(
                !check_simple_sync_protocol(&program(body), &l)
                    .unwrap()
                    .drf_proved
            );
        }
    }

    #[test]
    fn elementwise_has_no_shared_or_async_access() {
        let l = launch(2, false);
        assert!(
            check_simple_sync_protocol(&program(vec![inst(I::BarSync), mov(1, 0)]), &l)
                .unwrap()
                .drf_proved
        );
        for body in [
            vec![branch(0, vec![inst(I::BarSync)], vec![])],
            vec![branch(0, vec![], vec![]), inst(I::BarSync)],
            vec![inst(I::LdMatrixX4B16 {
                dst_r4: [r(1); 4],
                trans: false,
                addr_r: r(0),
            })],
            vec![inst(I::BulkCommitGroup)],
            vec![inst(I::WgmmaFence)],
        ] {
            assert!(check_simple_sync_protocol(&program(body), &l).is_err());
        }
    }
}
