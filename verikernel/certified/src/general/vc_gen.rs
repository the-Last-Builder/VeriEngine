//! Verus-verified structured executable certified verification-condition generator operating
//! directly over `CoreProgram` (`Vec<CoreStmt>`) and `LaunchContract`.
#[cfg(verus_only)]
use super::validation::is_do_while_body_guard;
use super::validation::{
    check_cross_rank_barrier_progress, check_mma_collective, synthesize_do_while_body_guard,
    CrossRankBarrierEpoch,
};
use crate::concurrency::{
    check_mbarrier_epoch_progress, check_named_barrier_partition, MbarrierEpoch,
};
use crate::general::ir::{
    dup_linear_exprs, dup_opt_linear_cmp, dup_opt_linear_expr, dup_u32_pairs, duplicate_guards,
    exprs_structural_eq, AddrWidth, ArithObligation, AtomicOp, AtomicScope, BranchCond,
    BufferContract, BufferViewKind, CacheHint, CheckDomain, CmpOp, CoreInst, CoreStmt,
    CrossRankSyncKind, DType, GeneralLoopKind, GlobalStoreMode, LaunchContract, LinearCmp,
    LinearExpr, LoopBound, MmaKind, ParityMode, SharedHazardKind, SharedRegionContract,
    SharedWriteSpec, SwizzleKind, SyncChannelContract, TargetArch, TensorMapContract,
    TmaGlobalSpan, VarScope, Violation, ViolationKind, WgmmaKind, WgmmaOperandA,
};
#[cfg(verus_only)]
use crate::general::ir::{
    exprs_eq, guards_eq, linear_expr_eq, loop_bound_eq, loop_bound_valid, opt_linear_expr_eq,
};
use crate::lifting::check_shfl_collective;
use crate::profile::{target_supports_setmaxnreg, target_supports_wgmma};
use crate::swizzle::check_swizzle_layout;
use vstd::prelude::*;

verus! {

/// Fail-closed parity state for a single `mbarrier` object.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum MbarrierParityState {
    Exact(u8),
    Toggled,
}

/// Byte-level shared-memory access footprint tracked for spatial disjointness obligations.
#[derive(PartialEq, Eq, Debug)]
struct SharedFootprint {
    site_id: u32,
    region_id: u32,
    byte_offset: LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    swizzle_row: Option<LinearExpr>,
    guards: Vec<LinearCmp>,
    is_cluster: bool,
    atomic_op: Option<AtomicOp>,
}

/// Recorded shared-memory write tracked for pairwise WAW disjointness, async proxy readiness,
/// and must-init coverage.
#[derive(PartialEq, Eq, Debug)]
struct PendingWrite {
    region_id: u32,
    is_async: bool,
    owner_mb: Option<u32>,
    atomic_op: Option<AtomicOp>,
    pre_bar_proxy_fenced: bool,
    async_proxy_ready: bool,
    spec: SharedWriteSpec,
}

/// Per-`cp.async` group state uniting writable global sources and MAY/MUST shared write footprints.
#[derive(PartialEq, Eq, Debug)]
struct CpGroup {
    src_bufs: Vec<u32>,
    may_writes: Vec<PendingWrite>,
    must_writes: Vec<PendingWrite>,
}

/// Per-`cp.async.bulk` (`TmaStore`) group state tracking issuer guard, global destinations, and
/// shared source read footprints.
#[derive(PartialEq, Eq, Debug)]
struct BulkGroup {
    issuer_guard: LinearCmp,
    dst_bufs: Vec<u32>,
    may_reads: Vec<SharedFootprint>,
    read_only_waited: bool,
}

/// Per-`mbarrier` CTA/cluster tracking state (counts and tx bytes use overflow-checked arithmetic).
#[derive(PartialEq, Eq, Debug)]
struct MbarrierState {
    mb_id: u32,
    fenced: bool,
    parity: MbarrierParityState,
    expected_arrivals: u32,
    submitted_arrivals: u32,
    expected_tx_bytes: u32,
    submitted_tx_bytes: u32,
    src_bufs: Vec<u32>,
    may_writes: Vec<PendingWrite>,
    must_writes: Vec<PendingWrite>,
}

/// Recorded unified N-D global memory access on a writable buffer for grid-wide DRF discharge.
#[derive(PartialEq, Eq, Debug)]
struct GlobalBoxAccess {
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    dims: Vec<LinearExpr>,
    coords: Vec<LinearExpr>,
    box_dims: Vec<u32>,
    elem_strides: Vec<u32>,
    guards: Vec<LinearCmp>,
    is_cp_async: bool,
    is_bulk_store: bool,
    atomic: Option<(AtomicOp, AtomicScope)>,
    phase_epoch: u32,
    broadcast_rank_axis: bool,
}

/// High-bit tag separating sync-channel `buf_id`s from `OpSpec` global buffer IDs in obligations.
const SYNC_CHANNEL_BUF_ID_TAG: u32 = 0x8000_0000;

/// Per-channel cross-rank `.sys` barrier epoch tracking state.
#[derive(PartialEq, Eq, Debug)]
struct SyncChannelState {
    channel_id: u32,
    cta_coord: LinearExpr,
    max_waited_epoch_step: u32,
    arrived_epoch_step: u32,
    committed_epoch_step: u32,
    arrived_kind: CrossRankSyncKind,
    arrived_scope: AtomicScope,
    arrived_is_release: bool,
    arrived_lanes_match_world: bool,
    arrived_in_elect_one: bool,
    arrived_lane_var_id: Option<u32>,
}

impl SyncChannelState {
    fn duplicate(&self) -> (res: Self) {
        SyncChannelState {
            channel_id: self.channel_id,
            cta_coord: self.cta_coord.duplicate(),
            max_waited_epoch_step: self.max_waited_epoch_step,
            arrived_epoch_step: self.arrived_epoch_step,
            committed_epoch_step: self.committed_epoch_step,
            arrived_kind: self.arrived_kind,
            arrived_scope: self.arrived_scope,
            arrived_is_release: self.arrived_is_release,
            arrived_lanes_match_world: self.arrived_lanes_match_world,
            arrived_in_elect_one: self.arrived_in_elect_one,
            arrived_lane_var_id: self.arrived_lane_var_id,
        }
    }
}

fn dup_opt_lane_world(opt: &Option<(u32, LinearExpr)>) -> (res: Option<(u32, LinearExpr)>) {
    match opt {
        Some((vid, expr)) => Some((*vid, expr.duplicate())),
        None => None,
    }
}

/// Abstract verification state separating per-thread async state (`pdl_waited`, `terminated`,
/// `open_cp`, `cp_fifo`) from CTA-shared/TMA footprint state (`mbs`, `mbarrier_slots`,
/// `open_bulk`, `bulk_fifo`, `phase_reads`, `unbarriered_waits`, `phase_writes`, `waited_writes`,
/// `completed_writes`), cross-rank `.sys` epoch state, and control-flow uniformity flags.
#[derive(PartialEq, Eq, Debug)]
struct AbstractState {
    pdl_waited: bool,
    terminated: bool,
    divergent_return: bool,
    in_world_uniform_ctx: bool,
    in_uniform_ctx: bool,
    in_warpgroup_uniform_ctx: bool,
    in_warp_uniform_ctx: bool,
    in_wg_role_branch: bool,
    in_warp_parallel_world_lanes: Option<(u32, LinearExpr)>,
    active_threads: Option<u32>,
    active_wg_mask: Option<u32>,
    wg_reg_action: Option<bool>,
    in_elect_one: bool,
    elect_outer_cp_active: bool,
    elect_guard: Option<LinearCmp>,
    in_divergent_if: bool,
    open_cp: CpGroup,
    cp_fifo: Vec<CpGroup>,
    open_bulk: Vec<SharedFootprint>,
    open_bulk_bufs: Vec<u32>,
    bulk_fifo: Vec<BulkGroup>,
    wgmma_fenced: bool,
    open_wgmma_reads: Vec<SharedFootprint>,
    wgmma_fifo: Vec<Vec<SharedFootprint>>,
    mbs: Vec<MbarrierState>,
    published_mbs: Vec<MbarrierState>,
    consumed_mb_ids: Vec<u32>,
    wg_loop_waited_rev_mbs: Vec<u32>,
    wg_loop_rel_rev_mbs: Vec<(u32, u32)>,
    wg_req_rev_mbs: Vec<u32>,
    mbarrier_slots: Vec<SharedFootprint>,
    phase_reads: Vec<SharedFootprint>,
    unbarriered_waits: Vec<SharedFootprint>,
    phase_writes: Vec<PendingWrite>,
    waited_writes: Vec<PendingWrite>,
    completed_writes: Vec<PendingWrite>,
    sync_channels: Vec<SyncChannelState>,
    cross_rank_phase: u32,
    cross_rank_entry_synced: bool,
    pending_cross_rank_access: bool,
    pending_post_cta_sync: bool,
    cta_dirty_since_barsync: bool,
    in_flight_remote_puts: bool,
    dirty_multicast_bufs: Vec<u32>,
    dirty_unicast_bufs: Vec<u32>,
}

// --- Pure Specification Predicates ---
pub open spec fn buffer_at(buffers: Seq<BufferContract>, buf_id: u32, idx: int) -> bool {
    0 <= idx < buffers.len() && buffers[idx].buf_id == buf_id
}

pub open spec fn shared_region_at(
    regions: Seq<SharedRegionContract>,
    region_id: u32,
    idx: int,
) -> bool {
    0 <= idx < regions.len() && regions[idx].region_id == region_id
}

pub open spec fn tensor_map_at(maps: Seq<TensorMapContract>, map_id: u32, idx: int) -> bool {
    0 <= idx < maps.len() && maps[idx].map_id == map_id
}

pub open spec fn buffer_ids_unique(buffers: Seq<BufferContract>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < buffers.len() ==> (#[trigger] buffers[i]).buf_id != (
        #[trigger] buffers[j]).buf_id
}

pub open spec fn buffer_dims_non_empty(buffers: Seq<BufferContract>) -> bool {
    forall|i: int|
        0 <= i < buffers.len() ==> (#[trigger] buffers[i]).dims@.len() >= 1 && buffers[i].elem_bytes
            > 0
}

pub open spec fn tensor_maps_match_buffers(
    buffers: Seq<BufferContract>,
    maps: Seq<TensorMapContract>,
) -> bool {
    forall|m: int|
        0 <= m < maps.len() ==> exists|bi: int| #[trigger]
            buffer_at(buffers, (#[trigger] maps[m]).buf_id, bi) && exprs_eq(
                maps[m].dims@,
                buffers[bi].dims@,
            )
}

pub open spec fn writable_params_pairwise_disjoint(launch: &LaunchContract) -> bool {
    forall|i: int, j: int|
        0 <= i < j < launch.entry_params@.len() ==> match (
            (#[trigger] launch.entry_params@[i]).bound_buf_id,
            (#[trigger] launch.entry_params@[j]).bound_buf_id,
        ) {
            (Some(b1), Some(b2)) => (b1 == b2 && launch.entry_params@[i].view_kind
                == launch.entry_params@[j].view_kind) ==> forall|bi: int| #[trigger]
                buffer_at(launch.buffers@, b1, bi) ==> !launch.buffers@[bi].writable,
            _ => true,
        }
}

pub open spec fn launch_contract_valid(launch: &LaunchContract) -> bool {
    launch.block_threads > 0 && launch.block_threads <= 1024 && launch.block_threads % 32 == 0 && (
    launch.static_smem_bytes as int) + (launch.dynamic_smem_bytes as int) <= (
    launch.max_smem_limit as int) && (launch.cluster_ctas <= 8 || launch.non_portable_cluster_optin)
        && buffer_ids_unique(launch.buffers@) && buffer_dims_non_empty(launch.buffers@)
        && tensor_maps_match_buffers(launch.buffers@, launch.tensor_maps@)
        && writable_params_pairwise_disjoint(launch)
}

pub open spec fn vec_u32_contains(v: Seq<u32>, target: u32) -> bool {
    exists|i: int| 0 <= i < v.len() && #[trigger] v[i] == target
}

pub open spec fn spec_slice_box_dims(rank: int, width_elems: u32) -> Seq<u32> {
    Seq::new(
        rank as nat,
        |i: int|
            if i == 0 {
                width_elems
            } else {
                1u32
            },
    )
}

pub open spec fn spec_unit_strides(rank: int) -> Seq<u32> {
    Seq::new(rank as nat, |_i: int| 1u32)
}

spec fn spec_exit_balanced(st: &AbstractState) -> bool {
    st.open_cp.may_writes@.len() == 0 && st.cp_fifo@.len() == 0 && st.open_bulk@.len() == 0
        && st.open_wgmma_reads@.len() == 0 && st.wgmma_fifo@.len() == 0 && (forall|b: int|
        0 <= b < st.bulk_fifo@.len() ==> (#[trigger] st.bulk_fifo@[b]).read_only_waited) && (forall|
        i: int,
    |
        0 <= i < st.mbs@.len() ==> (#[trigger] st.mbs@[i]).expected_tx_bytes == 0
            && st.mbs@[i].submitted_tx_bytes == 0 && st.mbs@[i].submitted_arrivals == 0)
        && st.wg_loop_waited_rev_mbs@.len() == 0 && st.wg_req_rev_mbs@.len() == 0
        && !st.pending_post_cta_sync && !st.pending_cross_rank_access && !st.in_flight_remote_puts
        && st.dirty_multicast_bufs@.len() == 0 && (forall|c: int|
        0 <= c < st.sync_channels@.len() ==> (#[trigger] st.sync_channels@[c]).arrived_epoch_step
            == st.sync_channels@[c].max_waited_epoch_step
            && st.sync_channels@[c].committed_epoch_step
            == st.sync_channels@[c].max_waited_epoch_step)
}

fn build_slice_box(rank: usize, width_elems: u32) -> (res: (Vec<u32>, Vec<u32>))
    requires
        rank >= 1,
    ensures
        res.0@ =~= spec_slice_box_dims(rank as int, width_elems),
        res.1@ =~= spec_unit_strides(rank as int),
{
    let mut box_dims: Vec<u32> = Vec::new();
    let mut elem_strides: Vec<u32> = Vec::new();
    box_dims.push(width_elems);
    elem_strides.push(1);
    let mut d: usize = 1;
    while d < rank
        invariant
            1 <= d <= rank,
            box_dims@.len() == d,
            elem_strides@.len() == d,
            box_dims@[0] == width_elems,
            elem_strides@[0] == 1u32,
            forall|k: int| 1 <= k < d ==> #[trigger] box_dims@[k] == 1u32,
            forall|k: int| 0 <= k < d ==> #[trigger] elem_strides@[k] == 1u32,
        decreases rank - d,
    {
        box_dims.push(1);
        elem_strides.push(1);
        d = d + 1;
    }
    (box_dims, elem_strides)
}

/// Maximum structured control-flow nesting depth accepted by `verikernel-certified`.
pub const MAX_CONTROL_NESTING_DEPTH: usize = 64;

// --- Verified Vector & Footprint Helpers ---
fn vec_u32_dup(v: &Vec<u32>) -> (res: Vec<u32>)
    ensures
        res@ == v@,
{
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == v@[j],
        decreases v@.len() - i,
    {
        out.push(v[i]);
        i = i + 1;
    }
    proof {
        assert(out@ =~= v@);
    }
    out
}

fn vec_u32_has(v: &Vec<u32>, target: u32) -> (res: bool)
    ensures
        res == vec_u32_contains(v@, target),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] v@[j] != target,
        decreases v@.len() - i,
    {
        if v[i] == target {
            return true;
        }
        i = i + 1;
    }
    false
}

fn vec_u32_push_unique(v: &mut Vec<u32>, target: u32)
    ensures
        vec_u32_contains(final(v)@, target),
        forall|x: u32| vec_u32_contains(old(v)@, x) ==> vec_u32_contains(final(v)@, x),
{
    if !vec_u32_has(v, target) {
        let ghost prev = v@;
        v.push(target);
        proof {
            assert(v@[prev.len() as int] == target);
            assert forall|x: u32| #[trigger] vec_u32_contains(prev, x) implies vec_u32_contains(
                v@,
                x,
            ) by {
                let idx = choose|i: int| 0 <= i < prev.len() && prev[i] == x;
                assert(v@[idx] == x);
            }
        }
    }
}

fn vec_u32_union(a: &Vec<u32>, b: &Vec<u32>) -> (res: Vec<u32>) {
    let mut out = vec_u32_dup(a);
    let mut i: usize = 0;
    while i < b.len()
        invariant
            0 <= i <= b@.len(),
        decreases b@.len() - i,
    {
        vec_u32_push_unique(&mut out, b[i]);
        i = i + 1;
    }
    out
}

fn vec_u32_subset(sub: &Vec<u32>, sup: &Vec<u32>) -> (res: bool) {
    let mut i: usize = 0;
    while i < sub.len()
        invariant
            0 <= i <= sub@.len(),
        decreases sub@.len() - i,
    {
        if !vec_u32_has(sup, sub[i]) {
            return false;
        }
        i = i + 1;
    }
    true
}

fn append_guards(dst: &mut Vec<LinearCmp>, src: &Vec<LinearCmp>) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        dst.push(src[i].duplicate());
        i = i + 1;
    }
}

fn atomic_op_eq(a: AtomicOp, b: AtomicOp) -> (res: bool) {
    matches!(
        (a, b),
        (AtomicOp::Add, AtomicOp::Add)
            | (AtomicOp::Min, AtomicOp::Min)
            | (AtomicOp::Max, AtomicOp::Max)
            | (AtomicOp::And, AtomicOp::And)
            | (AtomicOp::Or, AtomicOp::Or)
            | (AtomicOp::Xor, AtomicOp::Xor)
            | (AtomicOp::Exch, AtomicOp::Exch)
            | (AtomicOp::Cas, AtomicOp::Cas)
            | (AtomicOp::Inc, AtomicOp::Inc)
            | (AtomicOp::Dec, AtomicOp::Dec)
    )
}

fn opt_atomic_compatible(a: Option<AtomicOp>, b: Option<AtomicOp>) -> (res: bool) {
    match (a, b) {
        (Some(oa), Some(ob)) => oa.is_commutative() && atomic_op_eq(oa, ob),
        _ => false,
    }
}

fn dup_fp(fp: &SharedFootprint) -> (res: SharedFootprint) {
    SharedFootprint {
        site_id: fp.site_id,
        region_id: fp.region_id,
        byte_offset: fp.byte_offset.duplicate(),
        width_bytes: fp.width_bytes,
        swizzle: fp.swizzle,
        swizzle_row: dup_opt_linear_expr(&fp.swizzle_row),
        guards: duplicate_guards(&fp.guards),
        is_cluster: fp.is_cluster,
        atomic_op: fp.atomic_op,
    }
}

fn dup_fps(fps: &Vec<SharedFootprint>) -> (res: Vec<SharedFootprint>)
    ensures
        res@.len() == fps@.len(),
{
    let mut out: Vec<SharedFootprint> = Vec::new();
    let mut i: usize = 0;
    while i < fps.len()
        invariant
            0 <= i <= fps@.len(),
            out@.len() == i,
        decreases fps@.len() - i,
    {
        out.push(dup_fp(&fps[i]));
        i = i + 1;
    }
    out
}

fn has_fp(fps: &Vec<SharedFootprint>, site_id: u32, region_id: u32) -> (res: bool) {
    let mut i: usize = 0;
    while i < fps.len()
        invariant
            0 <= i <= fps@.len(),
        decreases fps@.len() - i,
    {
        if fps[i].site_id == site_id && fps[i].region_id == region_id {
            return true;
        }
        i = i + 1;
    }
    false
}

fn push_fp_unique(fps: &mut Vec<SharedFootprint>, fp: SharedFootprint) {
    if !has_fp(fps, fp.site_id, fp.region_id) {
        fps.push(fp);
    }
}

fn merge_fps(dst: &mut Vec<SharedFootprint>, src: &Vec<SharedFootprint>) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        push_fp_unique(dst, dup_fp(&src[i]));
        i = i + 1;
    }
}

fn fps_subset(sub: &Vec<SharedFootprint>, sup: &Vec<SharedFootprint>) -> (res: bool) {
    let mut i: usize = 0;
    while i < sub.len()
        invariant
            0 <= i <= sub@.len(),
        decreases sub@.len() - i,
    {
        if !has_fp(sup, sub[i].site_id, sub[i].region_id) {
            return false;
        }
        i = i + 1;
    }
    true
}

fn phase_write_to_fp(pw: &PendingWrite) -> (res: SharedFootprint) {
    SharedFootprint {
        site_id: pw.spec.site_id,
        region_id: pw.region_id,
        byte_offset: pw.spec.byte_offset.duplicate(),
        width_bytes: pw.spec.width_bytes,
        swizzle: pw.spec.swizzle,
        swizzle_row: dup_opt_linear_expr(&pw.spec.swizzle_row),
        guards: duplicate_guards(&pw.spec.guards),
        is_cluster: pw.spec.is_cluster,
        atomic_op: pw.atomic_op,
    }
}

fn dup_phase_write(pw: &PendingWrite) -> (res: PendingWrite) {
    PendingWrite {
        region_id: pw.region_id,
        is_async: pw.is_async,
        owner_mb: pw.owner_mb,
        atomic_op: pw.atomic_op,
        pre_bar_proxy_fenced: pw.pre_bar_proxy_fenced,
        async_proxy_ready: pw.async_proxy_ready,
        spec: pw.spec.duplicate(),
    }
}

fn dup_phase_writes(pws: &Vec<PendingWrite>) -> (res: Vec<PendingWrite>)
    ensures
        res@.len() == pws@.len(),
{
    let mut out: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
            out@.len() == i,
        decreases pws@.len() - i,
    {
        out.push(dup_phase_write(&pws[i]));
        i = i + 1;
    }
    out
}

fn opt_linear_expr_structural_eq(a: &Option<LinearExpr>, b: &Option<LinearExpr>) -> (res: bool) {
    match (a, b) {
        (None, None) => true,
        (Some(ea), Some(eb)) => ea.structural_eq(eb),
        _ => false,
    }
}

fn has_phase_write(
    pws: &Vec<PendingWrite>,
    site_id: u32,
    region_id: u32,
    dest_rank: &Option<LinearExpr>,
) -> (res: bool) {
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if pws[i].spec.site_id == site_id && pws[i].region_id == region_id
            && opt_linear_expr_structural_eq(&pws[i].spec.dest_rank, dest_rank) {
            return true;
        }
        i = i + 1;
    }
    false
}

fn find_phase_write(
    pws: &Vec<PendingWrite>,
    site_id: u32,
    region_id: u32,
    dest_rank: &Option<LinearExpr>,
) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => 0 <= idx < pws@.len(),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if pws[i].spec.site_id == site_id && pws[i].region_id == region_id
            && opt_linear_expr_structural_eq(&pws[i].spec.dest_rank, dest_rank) {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn has_region_write(pws: &Vec<PendingWrite>, region_id: u32) -> (res: bool)
    ensures
        res == (exists|i: int| 0 <= i < pws@.len() && (#[trigger] pws@[i]).region_id == region_id),
{
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] pws@[j]).region_id != region_id,
        decreases pws@.len() - i,
    {
        if pws[i].region_id == region_id {
            return true;
        }
        i = i + 1;
    }
    false
}

fn has_pending_region_write(st: &AbstractState, region_id: u32) -> (res: bool) {
    if has_region_write(&st.phase_writes, region_id) || has_region_write(
        &st.open_cp.may_writes,
        region_id,
    ) {
        return true;
    }
    let mut u: usize = 0;
    while u < st.unbarriered_waits.len()
        invariant
            0 <= u <= st.unbarriered_waits@.len(),
        decreases st.unbarriered_waits@.len() - u,
    {
        if st.unbarriered_waits[u].region_id == region_id {
            return true;
        }
        u = u + 1;
    }
    let mut i: usize = 0;
    while i < st.cp_fifo.len()
        invariant
            0 <= i <= st.cp_fifo@.len(),
        decreases st.cp_fifo@.len() - i,
    {
        if has_region_write(&st.cp_fifo[i].may_writes, region_id) {
            return true;
        }
        i = i + 1;
    }
    let mut m: usize = 0;
    while m < st.mbs.len()
        invariant
            0 <= m <= st.mbs@.len(),
        decreases st.mbs@.len() - m,
    {
        if has_region_write(&st.mbs[m].may_writes, region_id) {
            return true;
        }
        m = m + 1;
    }
    false
}

fn find_phase_write_exact(
    pws: &Vec<PendingWrite>,
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    dest_rank: &Option<LinearExpr>,
) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => 0 <= idx < pws@.len(),
            None => true,
        },
{
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if pws[i].spec.site_id == site_id && pws[i].region_id == region_id
            && pws[i].spec.byte_offset.structural_eq(byte_offset) && opt_linear_expr_structural_eq(
            &pws[i].spec.dest_rank,
            dest_rank,
        ) {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn push_phase_write_exact(pws: &mut Vec<PendingWrite>, pw: PendingWrite) {
    match find_phase_write_exact(
        pws,
        pw.spec.site_id,
        pw.region_id,
        &pw.spec.byte_offset,
        &pw.spec.dest_rank,
    ) {
        Some(idx) => {
            let merged = PendingWrite {
                region_id: pws[idx].region_id,
                is_async: pws[idx].is_async || pw.is_async,
                owner_mb: pws[idx].owner_mb,
                atomic_op: pws[idx].atomic_op,
                pre_bar_proxy_fenced: pws[idx].pre_bar_proxy_fenced && pw.pre_bar_proxy_fenced,
                async_proxy_ready: pws[idx].async_proxy_ready && pw.async_proxy_ready,
                spec: pws[idx].spec.duplicate(),
            };
            pws.set(idx, merged);
        },
        None => {
            pws.push(pw);
        },
    }
}

fn merge_phase_writes_exact(dst: &mut Vec<PendingWrite>, src: &Vec<PendingWrite>) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        push_phase_write_exact(dst, dup_phase_write(&src[i]));
        i = i + 1;
    }
}

fn phase_writes_subset_exact(sub: &Vec<PendingWrite>, sup: &Vec<PendingWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < sub.len()
        invariant
            0 <= i <= sub@.len(),
        decreases sub@.len() - i,
    {
        if find_phase_write_exact(
            sup,
            sub[i].spec.site_id,
            sub[i].region_id,
            &sub[i].spec.byte_offset,
            &sub[i].spec.dest_rank,
        ).is_none() {
            return false;
        }
        i = i + 1;
    }
    true
}

fn must_writes_subset_exact(inv: &Vec<PendingWrite>, after: &Vec<PendingWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < inv.len()
        invariant
            0 <= i <= inv@.len(),
        decreases inv@.len() - i,
    {
        match find_phase_write_exact(
            after,
            inv[i].spec.site_id,
            inv[i].region_id,
            &inv[i].spec.byte_offset,
            &inv[i].spec.dest_rank,
        ) {
            Some(ai) => {
                if inv[i].async_proxy_ready && !after[ai].async_proxy_ready {
                    return false;
                }
                if inv[i].pre_bar_proxy_fenced && !after[ai].pre_bar_proxy_fenced {
                    return false;
                }
            },
            None => return false,
        }
        i = i + 1;
    }
    true
}

fn push_phase_write_unique(pws: &mut Vec<PendingWrite>, pw: PendingWrite) {
    match find_phase_write(pws, pw.spec.site_id, pw.region_id, &pw.spec.dest_rank) {
        Some(idx) => {
            // Preserve the strongest proxy-fenced flag when merging identical sites across branches.
            let merged = PendingWrite {
                region_id: pws[idx].region_id,
                is_async: pws[idx].is_async || pw.is_async,
                owner_mb: pws[idx].owner_mb,
                atomic_op: pws[idx].atomic_op,
                pre_bar_proxy_fenced: pws[idx].pre_bar_proxy_fenced && pw.pre_bar_proxy_fenced,
                async_proxy_ready: pws[idx].async_proxy_ready && pw.async_proxy_ready,
                spec: pws[idx].spec.duplicate(),
            };
            pws.set(idx, merged);
        },
        None => {
            pws.push(pw);
        },
    }
}

fn merge_phase_writes(dst: &mut Vec<PendingWrite>, src: &Vec<PendingWrite>) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        push_phase_write_unique(dst, dup_phase_write(&src[i]));
        i = i + 1;
    }
}

fn promote_waited_on_barrier(completed: &mut Vec<PendingWrite>, waited: &Vec<PendingWrite>) {
    let mut i: usize = 0;
    while i < waited.len()
        invariant
            0 <= i <= waited@.len(),
        decreases waited@.len() - i,
    {
        let w = &waited[i];
        let promoted = PendingWrite {
            region_id: w.region_id,
            is_async: w.is_async,
            owner_mb: None,
            atomic_op: w.atomic_op,
            pre_bar_proxy_fenced: w.pre_bar_proxy_fenced,
            async_proxy_ready: w.async_proxy_ready || w.pre_bar_proxy_fenced,
            spec: w.spec.duplicate(),
        };
        match find_phase_write_exact(
            completed,
            promoted.spec.site_id,
            promoted.region_id,
            &promoted.spec.byte_offset,
            &promoted.spec.dest_rank,
        ) {
            Some(idx) => {
                let upgraded = PendingWrite {
                    region_id: completed[idx].region_id,
                    is_async: completed[idx].is_async,
                    owner_mb: None,
                    atomic_op: completed[idx].atomic_op,
                    pre_bar_proxy_fenced: completed[idx].pre_bar_proxy_fenced
                        || promoted.pre_bar_proxy_fenced,
                    async_proxy_ready: completed[idx].async_proxy_ready
                        || promoted.async_proxy_ready,
                    spec: completed[idx].spec.duplicate(),
                };
                completed.set(idx, upgraded);
            },
            None => completed.push(promoted),
        }
        i = i + 1;
    }
}

fn intersect_phase_writes(a: &Vec<PendingWrite>, b: &Vec<PendingWrite>) -> (res: Vec<
    PendingWrite,
>) {
    let mut out: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        if let Some(bi) = find_phase_write(
            b,
            a[i].spec.site_id,
            a[i].region_id,
            &a[i].spec.dest_rank,
        ) {
            let merged = PendingWrite {
                region_id: a[i].region_id,
                is_async: a[i].is_async,
                owner_mb: a[i].owner_mb,
                atomic_op: a[i].atomic_op,
                pre_bar_proxy_fenced: a[i].pre_bar_proxy_fenced && b[bi].pre_bar_proxy_fenced,
                async_proxy_ready: a[i].async_proxy_ready && b[bi].async_proxy_ready,
                spec: a[i].spec.duplicate(),
            };
            out.push(merged);
        }
        i = i + 1;
    }
    out
}

fn phase_writes_subset(sub: &Vec<PendingWrite>, sup: &Vec<PendingWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < sub.len()
        invariant
            0 <= i <= sub@.len(),
        decreases sub@.len() - i,
    {
        if !has_phase_write(sup, sub[i].spec.site_id, sub[i].region_id, &sub[i].spec.dest_rank) {
            return false;
        }
        i = i + 1;
    }
    true
}

fn must_writes_subset(inv: &Vec<PendingWrite>, after: &Vec<PendingWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < inv.len()
        invariant
            0 <= i <= inv@.len(),
        decreases inv@.len() - i,
    {
        match find_phase_write(
            after,
            inv[i].spec.site_id,
            inv[i].region_id,
            &inv[i].spec.dest_rank,
        ) {
            Some(ai) => {
                if inv[i].async_proxy_ready && !after[ai].async_proxy_ready {
                    return false;
                }
                if inv[i].pre_bar_proxy_fenced && !after[ai].pre_bar_proxy_fenced {
                    return false;
                }
            },
            None => return false,
        }
        i = i + 1;
    }
    true
}

fn collect_region_write_specs(completed: &Vec<PendingWrite>, region_id: u32) -> (res: Vec<
    SharedWriteSpec,
>) {
    let mut out: Vec<SharedWriteSpec> = Vec::new();
    let mut i: usize = 0;
    while i < completed.len()
        invariant
            0 <= i <= completed@.len(),
        decreases completed@.len() - i,
    {
        if completed[i].region_id == region_id {
            out.push(completed[i].spec.duplicate());
        }
        i = i + 1;
    }
    out
}

fn collect_proxy_ready_write_specs(completed: &Vec<PendingWrite>, region_id: u32) -> (res: Vec<
    SharedWriteSpec,
>) {
    let mut out: Vec<SharedWriteSpec> = Vec::new();
    let mut i: usize = 0;
    while i < completed.len()
        invariant
            0 <= i <= completed@.len(),
        decreases completed@.len() - i,
    {
        if completed[i].region_id == region_id && completed[i].async_proxy_ready {
            out.push(completed[i].spec.duplicate());
        }
        i = i + 1;
    }
    out
}

fn mark_completed_proxy_ready(completed: &mut Vec<PendingWrite>) {
    let mut i: usize = 0;
    while i < completed.len()
        invariant
            0 <= i <= completed@.len(),
        decreases completed@.len() - i,
    {
        let w = &completed[i];
        let next = PendingWrite {
            region_id: w.region_id,
            is_async: w.is_async,
            owner_mb: w.owner_mb,
            atomic_op: w.atomic_op,
            pre_bar_proxy_fenced: w.pre_bar_proxy_fenced,
            async_proxy_ready: true,
            spec: w.spec.duplicate(),
        };
        completed.set(i, next);
        i = i + 1;
    }
}

fn mark_pre_bar_proxy_fenced(pws: &mut Vec<PendingWrite>) {
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        let w = &pws[i];
        let next = PendingWrite {
            region_id: w.region_id,
            is_async: w.is_async,
            owner_mb: w.owner_mb,
            atomic_op: w.atomic_op,
            pre_bar_proxy_fenced: true,
            async_proxy_ready: w.async_proxy_ready,
            spec: w.spec.duplicate(),
        };
        pws.set(i, next);
        i = i + 1;
    }
}

fn empty_cp_group() -> (res: CpGroup)
    ensures
        res.may_writes@.len() == 0,
{
    CpGroup { src_bufs: Vec::new(), may_writes: Vec::new(), must_writes: Vec::new() }
}

fn dup_cp_group(grp: &CpGroup) -> (res: CpGroup)
    ensures
        res.may_writes@.len() == grp.may_writes@.len(),
{
    CpGroup {
        src_bufs: vec_u32_dup(&grp.src_bufs),
        may_writes: dup_phase_writes(&grp.may_writes),
        must_writes: dup_phase_writes(&grp.must_writes),
    }
}

fn dup_cp_fifo(fifo: &Vec<CpGroup>) -> (res: Vec<CpGroup>)
    ensures
        res@.len() == fifo@.len(),
{
    let mut out: Vec<CpGroup> = Vec::new();
    let mut i: usize = 0;
    while i < fifo.len()
        invariant
            0 <= i <= fifo@.len(),
            out@.len() == i,
        decreases fifo@.len() - i,
    {
        out.push(dup_cp_group(&fifo[i]));
        i = i + 1;
    }
    out
}

fn dup_bulk_group(grp: &BulkGroup) -> (res: BulkGroup)
    ensures
        res.read_only_waited == grp.read_only_waited,
{
    BulkGroup {
        issuer_guard: grp.issuer_guard.duplicate(),
        dst_bufs: vec_u32_dup(&grp.dst_bufs),
        may_reads: dup_fps(&grp.may_reads),
        read_only_waited: grp.read_only_waited,
    }
}

fn dup_bulk_fifo(fifo: &Vec<BulkGroup>) -> (res: Vec<BulkGroup>)
    ensures
        res@.len() == fifo@.len(),
{
    let mut out: Vec<BulkGroup> = Vec::new();
    let mut i: usize = 0;
    while i < fifo.len()
        invariant
            0 <= i <= fifo@.len(),
            out@.len() == i,
        decreases fifo@.len() - i,
    {
        out.push(dup_bulk_group(&fifo[i]));
        i = i + 1;
    }
    out
}

fn dup_wgmma_fifo(fifo: &Vec<Vec<SharedFootprint>>) -> (res: Vec<Vec<SharedFootprint>>)
    ensures
        res@.len() == fifo@.len(),
{
    let mut out: Vec<Vec<SharedFootprint>> = Vec::new();
    let mut i: usize = 0;
    while i < fifo.len()
        invariant
            0 <= i <= fifo@.len(),
            out@.len() == i,
        decreases fifo@.len() - i,
    {
        out.push(dup_fps(&fifo[i]));
        i = i + 1;
    }
    out
}

fn push_published_mb_unique(dst: &mut Vec<MbarrierState>, mb: MbarrierState) {
    match find_mbarrier(dst, mb.mb_id) {
        Some(idx) => {
            let mut may_writes = dup_phase_writes(&dst[idx].may_writes);
            merge_phase_writes(&mut may_writes, &mb.may_writes);
            let mut must_writes = dup_phase_writes(&dst[idx].must_writes);
            merge_phase_writes(&mut must_writes, &mb.must_writes);
            let src_bufs = vec_u32_union(&dst[idx].src_bufs, &mb.src_bufs);
            dst.set(
                idx,
                MbarrierState {
                    mb_id: mb.mb_id,
                    fenced: dst[idx].fenced && mb.fenced,
                    parity: dst[idx].parity,
                    expected_arrivals: mb.expected_arrivals,
                    submitted_arrivals: mb.submitted_arrivals,
                    expected_tx_bytes: mb.expected_tx_bytes,
                    submitted_tx_bytes: mb.submitted_tx_bytes,
                    src_bufs,
                    may_writes,
                    must_writes,
                },
            );
        },
        None => dst.push(mb),
    }
}

fn merge_published_mbs(dst: &mut Vec<MbarrierState>, src: &Vec<MbarrierState>) {
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
        decreases src@.len() - i,
    {
        let m = &src[i];
        push_published_mb_unique(
            dst,
            MbarrierState {
                mb_id: m.mb_id,
                fenced: m.fenced,
                parity: m.parity,
                expected_arrivals: m.expected_arrivals,
                submitted_arrivals: m.submitted_arrivals,
                expected_tx_bytes: m.expected_tx_bytes,
                submitted_tx_bytes: m.submitted_tx_bytes,
                src_bufs: vec_u32_dup(&m.src_bufs),
                may_writes: dup_phase_writes(&m.may_writes),
                must_writes: dup_phase_writes(&m.must_writes),
            },
        );
        i = i + 1;
    }
}

fn wg_mask_popcount(mask: u32) -> (res: u32)
    ensures
        res <= 16,
{
    let mut cnt: u32 = 0;
    let mut i: u32 = 0;
    while i < 16
        invariant
            0 <= i <= 16,
            cnt <= i,
        decreases 16 - i,
    {
        if ((mask >> i) & 1u32) != 0 {
            cnt = cnt + 1;
        }
        i = i + 1;
    }
    cnt
}

fn wg_mask_threads(mask: u32) -> (res: Option<u32>) {
    let cnt = wg_mask_popcount(mask);
    if cnt > 0 {
        Some(cnt * 128u32)
    } else {
        None
    }
}

fn find_rev_mb_count(v: &Vec<(u32, u32)>, mb_id: u32) -> (res: Option<u32>) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i].0 == mb_id {
            return Some(v[i].1);
        }
        i = i + 1;
    }
    None
}

fn set_rev_mb_count(v: &mut Vec<(u32, u32)>, mb_id: u32, count: u32) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i].0 == mb_id {
            let keep = if count < v[i].1 {
                count
            } else {
                v[i].1
            };
            v.set(i, (mb_id, keep));
            return;
        }
        i = i + 1;
    }
    v.push((mb_id, count));
}

fn intersect_rev_mb_counts(a: &Vec<(u32, u32)>, b: &Vec<(u32, u32)>) -> (res: Vec<(u32, u32)>) {
    let mut out: Vec<(u32, u32)> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        let (id, ca) = a[i];
        if let Some(cb) = find_rev_mb_count(b, id) {
            let mn = if ca <= cb {
                ca
            } else {
                cb
            };
            if mn > 0 {
                out.push((id, mn));
            }
        }
        i = i + 1;
    }
    out
}

fn sum_rev_mb_counts(a: &Vec<(u32, u32)>, b: &Vec<(u32, u32)>) -> (res: Vec<(u32, u32)>) {
    let mut out: Vec<(u32, u32)> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        let (id, ca) = a[i];
        let mut cb: u32 = 0;
        if let Some(v) = find_rev_mb_count(b, id) {
            cb = v;
        }
        let total_u64: u64 = (ca as u64) + (cb as u64);
        let total = if total_u64 > (u32::MAX as u64) {
            u32::MAX
        } else {
            total_u64 as u32
        };
        if total > 0 {
            out.push((id, total));
        }
        i = i + 1;
    }
    let mut j: usize = 0;
    while j < b.len()
        invariant
            0 <= j <= b@.len(),
        decreases b@.len() - j,
    {
        let (id, cb) = b[j];
        if find_rev_mb_count(a, id).is_none() && cb > 0 {
            out.push((id, cb));
        }
        j = j + 1;
    }
    out
}

fn remove_u32_id(v: &Vec<u32>, target: u32) -> (res: Vec<u32>) {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i] != target {
            out.push(v[i]);
        }
        i = i + 1;
    }
    out
}

fn remove_rev_mb_id(v: &Vec<(u32, u32)>, target: u32) -> (res: Vec<(u32, u32)>) {
    let mut out: Vec<(u32, u32)> = Vec::new();
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i].0 != target {
            out.push(v[i]);
        }
        i = i + 1;
    }
    out
}

/// Retires per-iteration warp-specialized ring mbarriers at a loop back-edge inside a warpgroup
/// role branch:
/// 1. Producer `full_mb` payloads are published and reset ONLY if this loop body waited on at least
///    one reverse-pressure `empty_mb` (`ToggleInverted`), preserving rejection of unthrottled rings.
/// 2. Consumer reverse-pressure `empty_mb` arrivals (zero tx bytes, zero shared writes) are retired
///    into `wg_loop_rel_rev_mbs` and reset so the consumer loop is inductive across iterations.
fn retire_wg_loop_mbarriers(st: &mut AbstractState) {
    if !st.in_wg_role_branch {
        return;
    }
    let has_rev_wait = !st.wg_loop_waited_rev_mbs.is_empty();
    let mut wi: usize = 0;
    while wi < st.wg_loop_waited_rev_mbs.len()
        invariant
            0 <= wi <= st.wg_loop_waited_rev_mbs@.len(),
        decreases st.wg_loop_waited_rev_mbs@.len() - wi,
    {
        let rev_id = st.wg_loop_waited_rev_mbs[wi];
        vec_u32_push_unique(&mut st.wg_req_rev_mbs, rev_id);
        wi = wi + 1;
    }
    st.wg_loop_waited_rev_mbs = Vec::new();

    let mut i: usize = 0;
    while i < st.mbs.len()
        invariant
            0 <= i <= st.mbs@.len(),
        decreases st.mbs@.len() - i,
    {
        let mb_id = st.mbs[i].mb_id;
        let exp_arr = st.mbs[i].expected_arrivals;
        let sub_arr = st.mbs[i].submitted_arrivals;
        let exp_tx = st.mbs[i].expected_tx_bytes;
        let sub_tx = st.mbs[i].submitted_tx_bytes;
        let no_writes = st.mbs[i].may_writes.is_empty() && st.mbs[i].must_writes.is_empty();
        if has_rev_wait && exp_arr > 0 && sub_arr == exp_arr && exp_tx == sub_tx && (exp_tx > 0
            || !no_writes) {
            let mb_copy = MbarrierState {
                mb_id,
                fenced: st.mbs[i].fenced,
                parity: st.mbs[i].parity,
                expected_arrivals: exp_arr,
                submitted_arrivals: sub_arr,
                expected_tx_bytes: exp_tx,
                submitted_tx_bytes: sub_tx,
                src_bufs: vec_u32_dup(&st.mbs[i].src_bufs),
                may_writes: dup_phase_writes(&st.mbs[i].may_writes),
                must_writes: dup_phase_writes(&st.mbs[i].must_writes),
            };
            push_published_mb_unique(&mut st.published_mbs, mb_copy);
            st.mbs.set(
                i,
                MbarrierState {
                    mb_id,
                    fenced: st.mbs[i].fenced,
                    parity: st.mbs[i].parity,
                    expected_arrivals: exp_arr,
                    submitted_arrivals: 0,
                    expected_tx_bytes: 0,
                    submitted_tx_bytes: 0,
                    src_bufs: Vec::new(),
                    may_writes: Vec::new(),
                    must_writes: Vec::new(),
                },
            );
            clear_mbarrier_phase_writes(&mut st.phase_writes, mb_id);
        } else if sub_arr > 0 && exp_tx == 0 && sub_tx == 0 && no_writes {
            set_rev_mb_count(&mut st.wg_loop_rel_rev_mbs, mb_id, sub_arr);
            st.mbs.set(
                i,
                MbarrierState {
                    mb_id,
                    fenced: st.mbs[i].fenced,
                    parity: st.mbs[i].parity,
                    expected_arrivals: exp_arr,
                    submitted_arrivals: 0,
                    expected_tx_bytes: 0,
                    submitted_tx_bytes: 0,
                    src_bufs: Vec::new(),
                    may_writes: Vec::new(),
                    must_writes: Vec::new(),
                },
            );
        }
        i = i + 1;
    }
}

/// Collects balanced (`submitted_arrivals == expected_arrivals > 0` and
/// `expected_tx_bytes == submitted_tx_bytes`) producer `mbarrier` payloads inside a
/// warpgroup-role branch into `st.published_mbs` (at most once per `mb_id`), leaving unbalanced
/// mbarriers untouched so mismatches fail closed.
fn collect_published_mbs(st: &mut AbstractState) {
    let mut i: usize = 0;
    while i < st.mbs.len()
        invariant
            0 <= i <= st.mbs@.len(),
        decreases st.mbs@.len() - i,
    {
        let exp_arr = st.mbs[i].expected_arrivals;
        let sub_arr = st.mbs[i].submitted_arrivals;
        let exp = st.mbs[i].expected_tx_bytes;
        let sub = st.mbs[i].submitted_tx_bytes;
        if exp_arr > 0 && sub_arr == exp_arr && exp == sub && find_mbarrier(
            &st.published_mbs,
            st.mbs[i].mb_id,
        ).is_none() {
            let mb_copy = MbarrierState {
                mb_id: st.mbs[i].mb_id,
                fenced: st.mbs[i].fenced,
                parity: st.mbs[i].parity,
                expected_arrivals: exp_arr,
                submitted_arrivals: sub_arr,
                expected_tx_bytes: exp,
                submitted_tx_bytes: sub,
                src_bufs: vec_u32_dup(&st.mbs[i].src_bufs),
                may_writes: dup_phase_writes(&st.mbs[i].may_writes),
                must_writes: dup_phase_writes(&st.mbs[i].must_writes),
            };
            push_published_mb_unique(&mut st.published_mbs, mb_copy);
            st.mbs.set(
                i,
                MbarrierState {
                    mb_id: st.mbs[i].mb_id,
                    fenced: st.mbs[i].fenced,
                    parity: st.mbs[i].parity,
                    expected_arrivals: exp_arr,
                    submitted_arrivals: 0,
                    expected_tx_bytes: 0,
                    submitted_tx_bytes: 0,
                    src_bufs: Vec::new(),
                    may_writes: Vec::new(),
                    must_writes: Vec::new(),
                },
            );
        }
        i = i + 1;
    }
}

fn dup_mbs(mbs: &Vec<MbarrierState>) -> (res: Vec<MbarrierState>)
    ensures
        res@.len() == mbs@.len(),
{
    let mut out: Vec<MbarrierState> = Vec::new();
    let mut i: usize = 0;
    while i < mbs.len()
        invariant
            0 <= i <= mbs@.len(),
            out@.len() == i,
        decreases mbs@.len() - i,
    {
        out.push(
            MbarrierState {
                mb_id: mbs[i].mb_id,
                fenced: mbs[i].fenced,
                parity: mbs[i].parity,
                expected_arrivals: mbs[i].expected_arrivals,
                submitted_arrivals: mbs[i].submitted_arrivals,
                expected_tx_bytes: mbs[i].expected_tx_bytes,
                submitted_tx_bytes: mbs[i].submitted_tx_bytes,
                src_bufs: vec_u32_dup(&mbs[i].src_bufs),
                may_writes: dup_phase_writes(&mbs[i].may_writes),
                must_writes: dup_phase_writes(&mbs[i].must_writes),
            },
        );
        i = i + 1;
    }
    out
}

fn clear_sync_phase_writes(pws: &mut Vec<PendingWrite>) {
    let mut kept: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if pws[i].is_async {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

fn clear_cp_async_phase_writes(pws: &mut Vec<PendingWrite>) {
    let mut kept: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if !(pws[i].is_async && pws[i].owner_mb.is_none()) {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

fn clear_mbarrier_phase_writes(pws: &mut Vec<PendingWrite>, mb_id: u32) {
    let mut kept: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        let keep = match pws[i].owner_mb {
            Some(id) => id != mb_id,
            None => true,
        };
        if keep {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

fn clear_cluster_barrier_phase_writes(pws: &mut Vec<PendingWrite>, mbs: &Vec<MbarrierState>) {
    let mut kept: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        let keep = if !pws[i].is_async {
            false
        } else {
            match pws[i].owner_mb {
                Some(mb_id) => match find_mbarrier(mbs, mb_id) {
                    Some(mi) => !mbs[mi].may_writes.is_empty(),
                    None => false,
                },
                None => true,
            }
        };
        if keep {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

// --- Shared Spatial Disjointness Obligation Emitters ---
fn emit_shared_disjoint_pair(
    site_id: u32,
    hazard: SharedHazardKind,
    cur: &SharedFootprint,
    other: &SharedFootprint,
    require_distinct_threads: bool,
    atomic_same_addr_ok: bool,
    obligations: &mut Vec<ArithObligation>,
)
    ensures
        old(obligations)@.len() <= final(obligations)@.len(),
        forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi],
{
    if cur.region_id == other.region_id {
        obligations.push(
            ArithObligation::SharedAccessDisjoint {
                site_id,
                hazard,
                region_id: cur.region_id,
                byte_offset: cur.byte_offset.duplicate(),
                width_bytes: cur.width_bytes,
                swizzle: cur.swizzle,
                swizzle_row: dup_opt_linear_expr(&cur.swizzle_row),
                guards: duplicate_guards(&cur.guards),
                other_site_id: other.site_id,
                other_byte_offset: other.byte_offset.duplicate(),
                other_width_bytes: other.width_bytes,
                other_swizzle: other.swizzle,
                other_swizzle_row: dup_opt_linear_expr(&other.swizzle_row),
                other_guards: duplicate_guards(&other.guards),
                is_cluster: cur.is_cluster || other.is_cluster,
                require_distinct_threads,
                atomic_same_addr_ok,
            },
        );
    }
}

fn emit_fp_vs_fps(
    site_id: u32,
    hazard: SharedHazardKind,
    cur: &SharedFootprint,
    others: &Vec<SharedFootprint>,
    require_distinct_threads: bool,
    obligations: &mut Vec<ArithObligation>,
)
    ensures
        old(obligations)@.len() <= final(obligations)@.len(),
        forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi],
{
    let ghost init_len = obligations@.len();
    let mut i: usize = 0;
    while i < others.len()
        invariant
            0 <= i <= others@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases others@.len() - i,
    {
        emit_shared_disjoint_pair(
            site_id,
            hazard,
            cur,
            &others[i],
            require_distinct_threads,
            false,
            obligations,
        );
        i = i + 1;
    }
}

fn emit_fp_vs_writes(
    site_id: u32,
    hazard: SharedHazardKind,
    cur: &SharedFootprint,
    cur_is_async: bool,
    writes: &Vec<PendingWrite>,
    allow_atomic_compat: bool,
    force_include_same_thread: bool,
    obligations: &mut Vec<ArithObligation>,
)
    ensures
        old(obligations)@.len() <= final(obligations)@.len(),
        forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi],
{
    let ghost init_len = obligations@.len();
    let mut i: usize = 0;
    while i < writes.len()
        invariant
            0 <= i <= writes@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases writes@.len() - i,
    {
        let pw = &writes[i];
        if pw.region_id == cur.region_id {
            let other = phase_write_to_fp(pw);
            let same_addr_ok = allow_atomic_compat && cur.width_bytes == other.width_bytes
                && opt_atomic_compatible(cur.atomic_op, pw.atomic_op);
            let req_distinct = !force_include_same_thread && !(cur_is_async && pw.is_async);
            emit_shared_disjoint_pair(
                site_id,
                hazard,
                cur,
                &other,
                req_distinct,
                same_addr_ok,
                obligations,
            );
        }
        i = i + 1;
    }
}

/// Checks `cur` against all in-flight async writes (`open_cp` optionally, `cp_fifo`, `mbs`) and
/// optionally in-flight TMA S2G reads (`open_bulk`, non-read-waited `bulk_fifo`), plus
/// `unbarriered_waits` and `mbarrier_slots`.
fn emit_shared_async_and_mbar_hazards(
    site_id: u32,
    cur: &SharedFootprint,
    include_open_cp: bool,
    include_bulk_reads: bool,
    st: &AbstractState,
    obligations: &mut Vec<ArithObligation>,
)
    ensures
        old(obligations)@.len() <= final(obligations)@.len(),
        forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi],
{
    let ghost init_len = obligations@.len();
    if include_open_cp {
        emit_fp_vs_writes(
            site_id,
            SharedHazardKind::InFlightAccess,
            cur,
            false,
            &st.open_cp.may_writes,
            false,
            true,
            obligations,
        );
    }
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases st.cp_fifo@.len() - g,
    {
        emit_fp_vs_writes(
            site_id,
            SharedHazardKind::InFlightAccess,
            cur,
            false,
            &st.cp_fifo[g].may_writes,
            false,
            true,
            obligations,
        );
        g = g + 1;
    }
    let mut m: usize = 0;
    while m < st.mbs.len()
        invariant
            0 <= m <= st.mbs@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases st.mbs@.len() - m,
    {
        emit_fp_vs_writes(
            site_id,
            SharedHazardKind::InFlightAccess,
            cur,
            false,
            &st.mbs[m].may_writes,
            false,
            true,
            obligations,
        );
        m = m + 1;
    }
    if include_bulk_reads {
        emit_fp_vs_fps(
            site_id,
            SharedHazardKind::InFlightAccess,
            cur,
            &st.open_bulk,
            false,
            obligations,
        );
        let mut b: usize = 0;
        while b < st.bulk_fifo.len()
            invariant
                0 <= b <= st.bulk_fifo@.len(),
                init_len <= obligations@.len(),
                forall|oi: int|
                    0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
            decreases st.bulk_fifo@.len() - b,
        {
            if !st.bulk_fifo[b].read_only_waited {
                emit_fp_vs_fps(
                    site_id,
                    SharedHazardKind::InFlightAccess,
                    cur,
                    &st.bulk_fifo[b].may_reads,
                    false,
                    obligations,
                );
            }
            b = b + 1;
        }
        emit_fp_vs_fps(
            site_id,
            SharedHazardKind::InFlightAccess,
            cur,
            &st.open_wgmma_reads,
            false,
            obligations,
        );
        let mut wg: usize = 0;
        while wg < st.wgmma_fifo.len()
            invariant
                0 <= wg <= st.wgmma_fifo@.len(),
                init_len <= obligations@.len(),
                forall|oi: int|
                    0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
            decreases st.wgmma_fifo@.len() - wg,
        {
            emit_fp_vs_fps(
                site_id,
                SharedHazardKind::InFlightAccess,
                cur,
                &st.wgmma_fifo[wg],
                false,
                obligations,
            );
            wg = wg + 1;
        }
    }
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::NeedsBarrier,
        cur,
        &st.unbarriered_waits,
        false,
        obligations,
    );
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::MbarrierOverlap,
        cur,
        &st.mbarrier_slots,
        false,
        obligations,
    );
}

fn emit_cross_branch_disjoint(
    base: &AbstractState,
    then_st: &AbstractState,
    else_st: &AbstractState,
    synced_mb_ids: &Vec<u32>,
    site_id: u32,
    obligations: &mut Vec<ArithObligation>,
)
    ensures
        old(obligations)@.len() <= final(obligations)@.len(),
        forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi],
{
    let ghost init_len = obligations@.len();
    // 1. Write-vs-Write across divergent arms.
    let mut ti: usize = 0;
    while ti < then_st.phase_writes.len()
        invariant
            0 <= ti <= then_st.phase_writes@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases then_st.phase_writes@.len() - ti,
    {
        let wt = &then_st.phase_writes[ti];
        if !has_phase_write(&base.phase_writes, wt.spec.site_id, wt.region_id, &wt.spec.dest_rank) {
            let wt_fp = phase_write_to_fp(wt);
            let mut ei: usize = 0;
            while ei < else_st.phase_writes.len()
                invariant
                    0 <= ei <= else_st.phase_writes@.len(),
                    ti < then_st.phase_writes@.len(),
                    init_len <= obligations@.len(),
                    forall|oi: int|
                        0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
                decreases else_st.phase_writes@.len() - ei,
            {
                let we = &else_st.phase_writes[ei];
                if we.region_id == wt.region_id && !has_phase_write(
                    &base.phase_writes,
                    we.spec.site_id,
                    we.region_id,
                    &we.spec.dest_rank,
                ) {
                    let we_fp = phase_write_to_fp(we);
                    let same_addr_ok = wt.spec.width_bytes == we.spec.width_bytes
                        && opt_atomic_compatible(wt.atomic_op, we.atomic_op);
                    emit_shared_disjoint_pair(
                        site_id,
                        SharedHazardKind::WriteDisjoint,
                        &wt_fp,
                        &we_fp,
                        !(wt.is_async && we.is_async),
                        same_addr_ok,
                        obligations,
                    );
                }
                ei = ei + 1;
            }
            // 2. Then-Write vs Else-Read (DataRace).
            let wt_synced = match wt.owner_mb {
                Some(mb_id) => vec_u32_has(synced_mb_ids, mb_id),
                None => false,
            };
            let mut er: usize = 0;
            while er < else_st.phase_reads.len()
                invariant
                    0 <= er <= else_st.phase_reads@.len(),
                    ti < then_st.phase_writes@.len(),
                    init_len <= obligations@.len(),
                    forall|oi: int|
                        0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
                decreases else_st.phase_reads@.len() - er,
            {
                let re = &else_st.phase_reads[er];
                if !wt_synced && re.region_id == wt.region_id && !has_fp(
                    &base.phase_reads,
                    re.site_id,
                    re.region_id,
                ) {
                    emit_shared_disjoint_pair(
                        site_id,
                        SharedHazardKind::DataRace,
                        &wt_fp,
                        re,
                        true,
                        false,
                        obligations,
                    );
                }
                er = er + 1;
            }
        }
        ti = ti + 1;
    }
    // 3. Else-Write vs Then-Read (DataRace).
    let mut ei2: usize = 0;
    while ei2 < else_st.phase_writes.len()
        invariant
            0 <= ei2 <= else_st.phase_writes@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases else_st.phase_writes@.len() - ei2,
    {
        let we = &else_st.phase_writes[ei2];
        let we_synced = match we.owner_mb {
            Some(mb_id) => vec_u32_has(synced_mb_ids, mb_id),
            None => false,
        };
        if !we_synced && !has_phase_write(
            &base.phase_writes,
            we.spec.site_id,
            we.region_id,
            &we.spec.dest_rank,
        ) {
            let we_fp = phase_write_to_fp(we);
            let mut tr: usize = 0;
            while tr < then_st.phase_reads.len()
                invariant
                    0 <= tr <= then_st.phase_reads@.len(),
                    ei2 < else_st.phase_writes@.len(),
                    init_len <= obligations@.len(),
                    forall|oi: int|
                        0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
                decreases then_st.phase_reads@.len() - tr,
            {
                let rt = &then_st.phase_reads[tr];
                if rt.region_id == we.region_id && !has_fp(
                    &base.phase_reads,
                    rt.site_id,
                    rt.region_id,
                ) {
                    emit_shared_disjoint_pair(
                        site_id,
                        SharedHazardKind::DataRace,
                        &we_fp,
                        rt,
                        true,
                        false,
                        obligations,
                    );
                }
                tr = tr + 1;
            }
        }
        ei2 = ei2 + 1;
    }
}

// --- Unified N-D Global DRF Helpers ---
fn has_global_box(
    gbox: &Vec<GlobalBoxAccess>,
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    phase_epoch: u32,
    broadcast_rank_axis: bool,
) -> (res: bool) {
    let mut i: usize = 0;
    while i < gbox.len()
        invariant
            0 <= i <= gbox@.len(),
        decreases gbox@.len() - i,
    {
        if gbox[i].site_id == site_id && gbox[i].buf_id == buf_id && gbox[i].is_store == is_store
            && gbox[i].phase_epoch == phase_epoch && gbox[i].broadcast_rank_axis
            == broadcast_rank_axis {
            return true;
        }
        i = i + 1;
    }
    false
}

fn dup_gbox(gbox: &Vec<GlobalBoxAccess>) -> (res: Vec<GlobalBoxAccess>) {
    let mut out: Vec<GlobalBoxAccess> = Vec::new();
    let mut i: usize = 0;
    while i < gbox.len()
        invariant
            0 <= i <= gbox@.len(),
        decreases gbox@.len() - i,
    {
        out.push(
            GlobalBoxAccess {
                site_id: gbox[i].site_id,
                buf_id: gbox[i].buf_id,
                is_store: gbox[i].is_store,
                dims: dup_linear_exprs(&gbox[i].dims),
                coords: dup_linear_exprs(&gbox[i].coords),
                box_dims: vec_u32_dup(&gbox[i].box_dims),
                elem_strides: vec_u32_dup(&gbox[i].elem_strides),
                guards: duplicate_guards(&gbox[i].guards),
                is_cp_async: gbox[i].is_cp_async,
                is_bulk_store: gbox[i].is_bulk_store,
                atomic: gbox[i].atomic,
                phase_epoch: gbox[i].phase_epoch,
                broadcast_rank_axis: gbox[i].broadcast_rank_axis,
            },
        );
        i = i + 1;
    }
    out
}

fn dup_sync_channels(chs: &Vec<SyncChannelState>) -> (res: Vec<SyncChannelState>) {
    let mut out: Vec<SyncChannelState> = Vec::new();
    let mut i: usize = 0;
    while i < chs.len()
        invariant
            0 <= i <= chs@.len(),
        decreases chs@.len() - i,
    {
        out.push(chs[i].duplicate());
        i = i + 1;
    }
    out
}

fn find_sync_channel_contract(chs: &Vec<SyncChannelContract>, channel_id: u32) -> (res: Option<
    usize,
>)
    ensures
        match res {
            Some(idx) => idx < chs@.len() && chs@[idx as int].channel_id == channel_id,
            None => true,
        },
{
    let mut i: usize = 0;
    while i < chs.len()
        invariant
            0 <= i <= chs@.len(),
        decreases chs@.len() - i,
    {
        if chs[i].channel_id == channel_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn find_sync_channel_state(chs: &Vec<SyncChannelState>, channel_id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => idx < chs@.len() && chs@[idx as int].channel_id == channel_id,
            None => true,
        },
{
    let mut i: usize = 0;
    while i < chs.len()
        invariant
            0 <= i <= chs@.len(),
        decreases chs@.len() - i,
    {
        if chs[i].channel_id == channel_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn buffer_has_multicast_view(launch: &LaunchContract, buf_id: u32) -> (res: bool) {
    let mut i: usize = 0;
    while i < launch.entry_params.len()
        invariant
            0 <= i <= launch.entry_params@.len(),
        decreases launch.entry_params@.len() - i,
    {
        if matches!(launch.entry_params[i].bound_buf_id, Some(b) if b == buf_id)
            && matches!(
            launch.entry_params[i].view_kind,
            BufferViewKind::Multicast
        ) {
            return true;
        }
        i = i + 1;
    }
    false
}

fn join_sync_channels(a: &Vec<SyncChannelState>, b: &Vec<SyncChannelState>) -> (res: Vec<
    SyncChannelState,
>) {
    let mut out: Vec<SyncChannelState> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        let ca = &a[i];
        match find_sync_channel_state(b, ca.channel_id) {
            Some(bi) => {
                let cb = &b[bi];
                let max_wait = if ca.max_waited_epoch_step >= cb.max_waited_epoch_step {
                    ca.max_waited_epoch_step
                } else {
                    cb.max_waited_epoch_step
                };
                let arr_step = if ca.arrived_epoch_step >= cb.arrived_epoch_step {
                    ca.arrived_epoch_step
                } else {
                    cb.arrived_epoch_step
                };
                let commit_step = if ca.committed_epoch_step == cb.committed_epoch_step
                    && ca.cta_coord.structural_eq(&cb.cta_coord) {
                    ca.committed_epoch_step
                } else {
                    0
                };
                let lane_vid = if ca.arrived_lane_var_id == cb.arrived_lane_var_id {
                    ca.arrived_lane_var_id
                } else {
                    None
                };
                out.push(
                    SyncChannelState {
                        channel_id: ca.channel_id,
                        cta_coord: ca.cta_coord.duplicate(),
                        max_waited_epoch_step: max_wait,
                        arrived_epoch_step: arr_step,
                        committed_epoch_step: commit_step,
                        arrived_kind: ca.arrived_kind,
                        arrived_scope: ca.arrived_scope.min_scope(cb.arrived_scope),
                        arrived_is_release: ca.arrived_is_release && cb.arrived_is_release,
                        arrived_lanes_match_world: ca.arrived_lanes_match_world
                            && cb.arrived_lanes_match_world,
                        arrived_in_elect_one: ca.arrived_in_elect_one && cb.arrived_in_elect_one,
                        arrived_lane_var_id: lane_vid,
                    },
                );
            },
            None => {
                let mut c = ca.duplicate();
                c.committed_epoch_step = 0;
                out.push(c);
            },
        }
        i = i + 1;
    }
    let mut j: usize = 0;
    while j < b.len()
        invariant
            0 <= j <= b@.len(),
        decreases b@.len() - j,
    {
        let cb = &b[j];
        if find_sync_channel_state(a, cb.channel_id).is_none() {
            let mut c = cb.duplicate();
            c.committed_epoch_step = 0;
            out.push(c);
        }
        j = j + 1;
    }
    out
}

fn sync_channels_leq(after: &Vec<SyncChannelState>, inv: &Vec<SyncChannelState>) -> (res: bool) {
    let mut i: usize = 0;
    while i < after.len()
        invariant
            0 <= i <= after@.len(),
        decreases after@.len() - i,
    {
        let ca = &after[i];
        match find_sync_channel_state(inv, ca.channel_id) {
            Some(ii) => {
                let ci = &inv[ii];
                if ca.max_waited_epoch_step != ci.max_waited_epoch_step || ca.arrived_epoch_step
                    != ci.arrived_epoch_step || ca.committed_epoch_step != ci.committed_epoch_step
                    || !ca.cta_coord.structural_eq(&ci.cta_coord) {
                    return false;
                }
            },
            None => return false,
        }
        i = i + 1;
    }
    true
}

fn is_async_src_in_flight(st: &AbstractState, buf_id: u32) -> (res: bool) {
    if vec_u32_has(&st.open_cp.src_bufs, buf_id) {
        return true;
    }
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
        decreases st.cp_fifo@.len() - g,
    {
        if vec_u32_has(&st.cp_fifo[g].src_bufs, buf_id) {
            return true;
        }
        g = g + 1;
    }
    let mut m: usize = 0;
    while m < st.mbs.len()
        invariant
            0 <= m <= st.mbs@.len(),
        decreases st.mbs@.len() - m,
    {
        if vec_u32_has(&st.mbs[m].src_bufs, buf_id) {
            return true;
        }
        m = m + 1;
    }
    false
}

fn is_bulk_dst_in_flight(st: &AbstractState, buf_id: u32) -> (res: bool) {
    if vec_u32_has(&st.open_bulk_bufs, buf_id) {
        return true;
    }
    let mut b: usize = 0;
    while b < st.bulk_fifo.len()
        invariant
            0 <= b <= st.bulk_fifo@.len(),
        decreases st.bulk_fifo@.len() - b,
    {
        if vec_u32_has(&st.bulk_fifo[b].dst_bufs, buf_id) {
            return true;
        }
        b = b + 1;
    }
    false
}

fn global_atomic_compat_scope(
    a: Option<(AtomicOp, AtomicScope)>,
    b: Option<(AtomicOp, AtomicScope)>,
    width_a: u32,
    width_b: u32,
) -> (res: Option<AtomicScope>) {
    if width_a != width_b {
        return None;
    }
    match (a, b) {
        (Some((oa, sa)), Some((ob, sb))) => {
            if oa.is_commutative() && atomic_op_eq(oa, ob) {
                Some(sa.min_scope(sb))
            } else {
                None
            }
        },
        _ => None,
    }
}

fn box_atomic_compat_scope(
    a: Option<(AtomicOp, AtomicScope)>,
    b: Option<(AtomicOp, AtomicScope)>,
    box_dims_a: &Vec<u32>,
    box_dims_b: &Vec<u32>,
) -> (res: Option<AtomicScope>) {
    if box_dims_a.is_empty() || box_dims_a.len() != box_dims_b.len() {
        return None;
    }
    let mut i: usize = 1;
    while i < box_dims_a.len()
        invariant
            1 <= i <= box_dims_a@.len(),
            box_dims_a@.len() == box_dims_b@.len(),
        decreases box_dims_a@.len() - i,
    {
        if box_dims_a[i] != 1 || box_dims_b[i] != 1 {
            return None;
        }
        i = i + 1;
    }
    global_atomic_compat_scope(a, b, box_dims_a[0], box_dims_b[0])
}

fn emit_global_disjoint(
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    dims: &Vec<LinearExpr>,
    coords: &Vec<LinearExpr>,
    box_dims: &Vec<u32>,
    elem_strides: &Vec<u32>,
    guards: &Vec<LinearCmp>,
    cp_src_active: bool,
    bulk_dst_active: bool,
    is_cp_async: bool,
    is_bulk_store: bool,
    atomic: Option<(AtomicOp, AtomicScope)>,
    phase_epoch: u32,
    broadcast_rank_axis: bool,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ghost init_len = obligations@.len();
    if is_store {
        let self_compat = box_atomic_compat_scope(atomic, atomic, box_dims, box_dims);
        obligations.push(
            ArithObligation::GlobalAccessDisjoint {
                site_id,
                buf_id,
                dims: dup_linear_exprs(dims),
                coords: dup_linear_exprs(coords),
                box_dims: vec_u32_dup(box_dims),
                elem_strides: vec_u32_dup(elem_strides),
                guards: duplicate_guards(guards),
                other_site_id: site_id,
                other_coords: dup_linear_exprs(coords),
                other_box_dims: vec_u32_dup(box_dims),
                other_elem_strides: vec_u32_dup(elem_strides),
                other_guards: duplicate_guards(guards),
                is_waw: true,
                require_distinct_threads: true,
                require_distinct_ctas: false,
                broadcast_rank_axis,
                other_broadcast_rank_axis: broadcast_rank_axis,
                atomic_same_addr_scope: self_compat,
            },
        );
    }
    let mut i: usize = 0;
    while i < gbox.len()
        invariant
            0 <= i <= gbox@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases gbox@.len() - i,
    {
        let prev = &gbox[i];
        if prev.buf_id == buf_id && (is_store || prev.is_store) && !(prev.site_id == site_id
            && prev.is_store == is_store && prev.phase_epoch == phase_epoch
            && prev.broadcast_rank_axis == broadcast_rank_axis) {
            if !exprs_structural_eq(&prev.dims, dims) {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::IncompatibleGlobalView,
                        site_id,
                    },
                );
            }
            let same_phase = prev.phase_epoch == phase_epoch;
            let same_thread = same_phase && ((is_store && prev.is_cp_async && cp_src_active) || (
            prev.is_bulk_store && bulk_dst_active));
            let compat = box_atomic_compat_scope(atomic, prev.atomic, box_dims, &prev.box_dims);
            obligations.push(
                ArithObligation::GlobalAccessDisjoint {
                    site_id,
                    buf_id,
                    dims: dup_linear_exprs(dims),
                    coords: dup_linear_exprs(coords),
                    box_dims: vec_u32_dup(box_dims),
                    elem_strides: vec_u32_dup(elem_strides),
                    guards: duplicate_guards(guards),
                    other_site_id: prev.site_id,
                    other_coords: dup_linear_exprs(&prev.coords),
                    other_box_dims: vec_u32_dup(&prev.box_dims),
                    other_elem_strides: vec_u32_dup(&prev.elem_strides),
                    other_guards: duplicate_guards(&prev.guards),
                    is_waw: is_store && prev.is_store,
                    require_distinct_threads: !same_thread,
                    require_distinct_ctas: !same_phase,
                    broadcast_rank_axis,
                    other_broadcast_rank_axis: prev.broadcast_rank_axis,
                    atomic_same_addr_scope: compat,
                },
            );
        }
        i = i + 1;
    }
    if !has_global_box(gbox, site_id, buf_id, is_store, phase_epoch, broadcast_rank_axis) {
        gbox.push(
            GlobalBoxAccess {
                site_id,
                buf_id,
                is_store,
                dims: dup_linear_exprs(dims),
                coords: dup_linear_exprs(coords),
                box_dims: vec_u32_dup(box_dims),
                elem_strides: vec_u32_dup(elem_strides),
                guards: duplicate_guards(guards),
                is_cp_async,
                is_bulk_store,
                atomic,
                phase_epoch,
                broadcast_rank_axis,
            },
        );
    }
    Ok(())
}

// --- Loop Back-Edge Footprint Shifting Helpers ---
fn subst_guards(guards: &Vec<LinearCmp>, var_id: u32, scale: i64, offset: i64) -> (res: Option<
    Vec<LinearCmp>,
>) {
    let mut out: Vec<LinearCmp> = Vec::new();
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            0 <= i <= guards@.len(),
        decreases guards@.len() - i,
    {
        match guards[i].subst_affine(var_id, scale, offset) {
            Some(g) => out.push(g),
            None => return None,
        }
        i = i + 1;
    }
    Some(out)
}

fn rename_guards(guards: &Vec<LinearCmp>, map: &Vec<(u32, u32)>) -> (res: Vec<LinearCmp>) {
    if map.is_empty() {
        return duplicate_guards(guards);
    }
    let mut out: Vec<LinearCmp> = Vec::new();
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            0 <= i <= guards@.len(),
        decreases guards@.len() - i,
    {
        out.push(guards[i].rename_vars(map));
        i = i + 1;
    }
    out
}

fn try_shift_fp_for_backedge(fp: &SharedFootprint, b: &LoopBound, is_entry: bool) -> (res: Option<
    SharedFootprint,
>) {
    let iv_expr = LinearExpr::single_var(b.iv_var_id, b.iv_scope);
    let tag = LinearCmp {
        lhs: iv_expr,
        op: if is_entry {
            CmpOp::Eq
        } else {
            CmpOp::Ne
        },
        rhs: b.init.duplicate(),
    };
    if is_entry {
        let mut out = dup_fp(fp);
        out.guards.push(tag);
        return Some(out);
    }
    let neg_step = match 0i64.checked_sub(b.step) {
        Some(v) => v,
        None => return None,
    };
    let mut byte_off = match fp.byte_offset.subst_affine(b.iv_var_id, 1, neg_step) {
        Some(v) => v,
        None => return None,
    };
    let mut sw_row = match &fp.swizzle_row {
        Some(r) => match r.subst_affine(b.iv_var_id, 1, neg_step) {
            Some(v) => Some(v),
            None => return None,
        },
        None => None,
    };
    let mut gds = match subst_guards(&fp.guards, b.iv_var_id, 1, neg_step) {
        Some(v) => v,
        None => return None,
    };
    if let Some(tv) = b.toggle_var_id {
        byte_off =
        match byte_off.subst_affine(tv, -1, 1) {
            Some(v) => v,
            None => return None,
        };
        sw_row =
        match sw_row {
            Some(r) => match r.subst_affine(tv, -1, 1) {
                Some(v) => Some(v),
                None => return None,
            },
            None => None,
        };
        gds =
        match subst_guards(&gds, tv, -1, 1) {
            Some(v) => v,
            None => return None,
        };
    }
    if !b.stage_var_shifts.is_empty() {
        byte_off = byte_off.rename_vars(&b.stage_var_shifts);
        sw_row =
        match sw_row {
            Some(r) => Some(r.rename_vars(&b.stage_var_shifts)),
            None => None,
        };
        gds = rename_guards(&gds, &b.stage_var_shifts);
    }
    gds.push(tag);
    Some(
        SharedFootprint {
            site_id: fp.site_id,
            region_id: fp.region_id,
            byte_offset: byte_off,
            width_bytes: fp.width_bytes,
            swizzle: fp.swizzle,
            swizzle_row: sw_row,
            guards: gds,
            is_cluster: fp.is_cluster,
            atomic_op: fp.atomic_op,
        },
    )
}

fn try_shift_pw_for_backedge(pw: &PendingWrite, b: &LoopBound, is_entry: bool) -> (res: Option<
    PendingWrite,
>) {
    let fp = phase_write_to_fp(pw);
    let shifted = match try_shift_fp_for_backedge(&fp, b, is_entry) {
        Some(s) => s,
        None => return None,
    };
    Some(
        PendingWrite {
            region_id: pw.region_id,
            is_async: pw.is_async,
            owner_mb: pw.owner_mb,
            atomic_op: pw.atomic_op,
            pre_bar_proxy_fenced: pw.pre_bar_proxy_fenced,
            async_proxy_ready: pw.async_proxy_ready,
            spec: SharedWriteSpec {
                site_id: shifted.site_id,
                byte_offset: shifted.byte_offset,
                width_bytes: shifted.width_bytes,
                swizzle: shifted.swizzle,
                swizzle_row: shifted.swizzle_row,
                guards: shifted.guards,
                is_cluster: shifted.is_cluster,
                dest_rank: dup_opt_linear_expr(&pw.spec.dest_rank),
            },
        },
    )
}

fn shift_must_pws_for_backedge(pws: &Vec<PendingWrite>, b: &LoopBound, is_entry: bool) -> (res: Vec<
    PendingWrite,
>) {
    let mut out: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if let Some(shifted) = try_shift_pw_for_backedge(&pws[i], b, is_entry) {
            out.push(shifted);
        }
        i = i + 1;
    }
    out
}

fn try_shift_pws_for_backedge(pws: &Vec<PendingWrite>, b: &LoopBound, is_entry: bool) -> (res:
    Option<Vec<PendingWrite>>) {
    let mut out: Vec<PendingWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        match try_shift_pw_for_backedge(&pws[i], b, is_entry) {
            Some(shifted) => out.push(shifted),
            None => return None,
        }
        i = i + 1;
    }
    Some(out)
}

fn try_shift_fps_for_backedge(fps: &Vec<SharedFootprint>, b: &LoopBound, is_entry: bool) -> (res:
    Option<Vec<SharedFootprint>>) {
    let mut out: Vec<SharedFootprint> = Vec::new();
    let mut i: usize = 0;
    while i < fps.len()
        invariant
            0 <= i <= fps@.len(),
        decreases fps@.len() - i,
    {
        match try_shift_fp_for_backedge(&fps[i], b, is_entry) {
            Some(shifted) => out.push(shifted),
            None => return None,
        }
        i = i + 1;
    }
    Some(out)
}

fn try_shift_cp_group_for_backedge(cg: &CpGroup, b: &LoopBound, is_entry: bool) -> (res: Option<
    CpGroup,
>) {
    let may_writes = match try_shift_pws_for_backedge(&cg.may_writes, b, is_entry) {
        Some(v) => v,
        None => return None,
    };
    Some(
        CpGroup {
            src_bufs: vec_u32_dup(&cg.src_bufs),
            may_writes,
            must_writes: shift_must_pws_for_backedge(&cg.must_writes, b, is_entry),
        },
    )
}

fn shift_inflight_state(st: &AbstractState, b: &LoopBound, is_entry: bool, site_id: u32) -> (res:
    Result<AbstractState, Violation>) {
    let open_cp = match try_shift_cp_group_for_backedge(&st.open_cp, b, is_entry) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopStateNotInductive,
                    site_id,
                },
            );
        },
    };
    let mut cp_fifo: Vec<CpGroup> = Vec::new();
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
        decreases st.cp_fifo@.len() - g,
    {
        let shifted_grp = match try_shift_cp_group_for_backedge(&st.cp_fifo[g], b, is_entry) {
            Some(v) => v,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::LoopStateNotInductive,
                        site_id,
                    },
                );
            },
        };
        cp_fifo.push(shifted_grp);
        g = g + 1;
    }
    let open_bulk = match try_shift_fps_for_backedge(&st.open_bulk, b, is_entry) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopStateNotInductive,
                    site_id,
                },
            );
        },
    };
    let mut mbs: Vec<MbarrierState> = Vec::new();
    let mut m: usize = 0;
    while m < st.mbs.len()
        invariant
            0 <= m <= st.mbs@.len(),
        decreases st.mbs@.len() - m,
    {
        let may_writes = match try_shift_pws_for_backedge(&st.mbs[m].may_writes, b, is_entry) {
            Some(v) => v,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::LoopStateNotInductive,
                        site_id,
                    },
                );
            },
        };
        mbs.push(
            MbarrierState {
                mb_id: st.mbs[m].mb_id,
                fenced: st.mbs[m].fenced,
                parity: st.mbs[m].parity,
                expected_arrivals: st.mbs[m].expected_arrivals,
                submitted_arrivals: st.mbs[m].submitted_arrivals,
                expected_tx_bytes: st.mbs[m].expected_tx_bytes,
                submitted_tx_bytes: st.mbs[m].submitted_tx_bytes,
                src_bufs: vec_u32_dup(&st.mbs[m].src_bufs),
                may_writes,
                must_writes: shift_must_pws_for_backedge(&st.mbs[m].must_writes, b, is_entry),
            },
        );
        m = m + 1;
    }
    let mut bulk_fifo: Vec<BulkGroup> = Vec::new();
    let mut k: usize = 0;
    while k < st.bulk_fifo.len()
        invariant
            0 <= k <= st.bulk_fifo@.len(),
        decreases st.bulk_fifo@.len() - k,
    {
        let may_reads = match try_shift_fps_for_backedge(&st.bulk_fifo[k].may_reads, b, is_entry) {
            Some(v) => v,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::LoopStateNotInductive,
                        site_id,
                    },
                );
            },
        };
        bulk_fifo.push(
            BulkGroup {
                issuer_guard: st.bulk_fifo[k].issuer_guard.duplicate(),
                dst_bufs: vec_u32_dup(&st.bulk_fifo[k].dst_bufs),
                may_reads,
                read_only_waited: st.bulk_fifo[k].read_only_waited,
            },
        );
        k = k + 1;
    }
    let phase_reads = match try_shift_fps_for_backedge(&st.phase_reads, b, is_entry) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopStateNotInductive,
                    site_id,
                },
            );
        },
    };
    let unbarriered_waits = match try_shift_fps_for_backedge(&st.unbarriered_waits, b, is_entry) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopStateNotInductive,
                    site_id,
                },
            );
        },
    };
    let phase_writes = match try_shift_pws_for_backedge(&st.phase_writes, b, is_entry) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopStateNotInductive,
                    site_id,
                },
            );
        },
    };
    let open_wgmma_reads = match try_shift_fps_for_backedge(&st.open_wgmma_reads, b, is_entry) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopStateNotInductive,
                    site_id,
                },
            );
        },
    };
    let mut wgmma_fifo: Vec<Vec<SharedFootprint>> = Vec::new();
    let mut wk: usize = 0;
    while wk < st.wgmma_fifo.len()
        invariant
            0 <= wk <= st.wgmma_fifo@.len(),
        decreases st.wgmma_fifo@.len() - wk,
    {
        let shifted_w = match try_shift_fps_for_backedge(&st.wgmma_fifo[wk], b, is_entry) {
            Some(v) => v,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::LoopStateNotInductive,
                        site_id,
                    },
                );
            },
        };
        wgmma_fifo.push(shifted_w);
        wk = wk + 1;
    }
    Ok(
        AbstractState {
            pdl_waited: st.pdl_waited,
            terminated: st.terminated,
            divergent_return: st.divergent_return,
            in_world_uniform_ctx: st.in_world_uniform_ctx,
            in_uniform_ctx: st.in_uniform_ctx,
            in_warpgroup_uniform_ctx: st.in_warpgroup_uniform_ctx,
            in_warp_uniform_ctx: st.in_warp_uniform_ctx,
            in_wg_role_branch: st.in_wg_role_branch,
            in_warp_parallel_world_lanes: dup_opt_lane_world(&st.in_warp_parallel_world_lanes),
            active_threads: st.active_threads,
            active_wg_mask: st.active_wg_mask,
            wg_reg_action: st.wg_reg_action,
            in_elect_one: st.in_elect_one,
            elect_outer_cp_active: st.elect_outer_cp_active,
            elect_guard: dup_opt_linear_cmp(&st.elect_guard),
            in_divergent_if: st.in_divergent_if,
            open_cp,
            cp_fifo,
            open_bulk,
            open_bulk_bufs: vec_u32_dup(&st.open_bulk_bufs),
            bulk_fifo,
            wgmma_fenced: st.wgmma_fenced,
            open_wgmma_reads,
            wgmma_fifo,
            mbs,
            published_mbs: dup_mbs(&st.published_mbs),
            consumed_mb_ids: vec_u32_dup(&st.consumed_mb_ids),
            wg_loop_waited_rev_mbs: vec_u32_dup(&st.wg_loop_waited_rev_mbs),
            wg_loop_rel_rev_mbs: dup_u32_pairs(&st.wg_loop_rel_rev_mbs),
            wg_req_rev_mbs: vec_u32_dup(&st.wg_req_rev_mbs),
            mbarrier_slots: dup_fps(&st.mbarrier_slots),
            phase_reads,
            unbarriered_waits,
            phase_writes,
            waited_writes: dup_phase_writes(&st.waited_writes),
            completed_writes: dup_phase_writes(&st.completed_writes),
            sync_channels: dup_sync_channels(&st.sync_channels),
            cross_rank_phase: st.cross_rank_phase,
            cross_rank_entry_synced: st.cross_rank_entry_synced,
            pending_cross_rank_access: st.pending_cross_rank_access,
            pending_post_cta_sync: st.pending_post_cta_sync,
            cta_dirty_since_barsync: st.cta_dirty_since_barsync,
            in_flight_remote_puts: st.in_flight_remote_puts,
            dirty_multicast_bufs: vec_u32_dup(&st.dirty_multicast_bufs),
            dirty_unicast_bufs: vec_u32_dup(&st.dirty_unicast_bufs),
        },
    )
}

// --- Abstract State Lifecycle & Lattice ---
impl AbstractState {
    fn initial(block_threads: u32) -> (res: Self)
        ensures
            !res.pdl_waited,
            !res.terminated,
            !res.divergent_return,
            res.in_world_uniform_ctx,
            res.in_uniform_ctx,
            res.in_warpgroup_uniform_ctx,
            res.in_warp_uniform_ctx,
            !res.in_wg_role_branch,
            !res.in_elect_one,
            !res.in_divergent_if,
            spec_exit_balanced(&res),
    {
        let active_wg_mask = if block_threads >= 128 && block_threads % 128 == 0 && (block_threads
            / 128) <= 16 {
            let n_wg = block_threads / 128;
            let mut m: u32 = 0;
            let mut w: u32 = 0;
            while w < n_wg
                invariant
                    0 <= w <= n_wg,
                    n_wg <= 16,
                decreases n_wg - w,
            {
                m = m | (1u32 << w);
                w = w + 1;
            }
            Some(m)
        } else {
            None
        };
        AbstractState {
            pdl_waited: false,
            terminated: false,
            divergent_return: false,
            in_world_uniform_ctx: true,
            in_uniform_ctx: true,
            in_warpgroup_uniform_ctx: true,
            in_warp_uniform_ctx: true,
            in_wg_role_branch: false,
            in_warp_parallel_world_lanes: None,
            active_threads: Some(block_threads),
            active_wg_mask,
            wg_reg_action: None,
            in_elect_one: false,
            elect_outer_cp_active: false,
            elect_guard: None,
            in_divergent_if: false,
            open_cp: empty_cp_group(),
            cp_fifo: Vec::new(),
            open_bulk: Vec::new(),
            open_bulk_bufs: Vec::new(),
            bulk_fifo: Vec::new(),
            wgmma_fenced: false,
            open_wgmma_reads: Vec::new(),
            wgmma_fifo: Vec::new(),
            mbs: Vec::new(),
            published_mbs: Vec::new(),
            consumed_mb_ids: Vec::new(),
            wg_loop_waited_rev_mbs: Vec::new(),
            wg_loop_rel_rev_mbs: Vec::new(),
            wg_req_rev_mbs: Vec::new(),
            mbarrier_slots: Vec::new(),
            phase_reads: Vec::new(),
            unbarriered_waits: Vec::new(),
            phase_writes: Vec::new(),
            waited_writes: Vec::new(),
            completed_writes: Vec::new(),
            sync_channels: Vec::new(),
            cross_rank_phase: 0,
            cross_rank_entry_synced: false,
            pending_cross_rank_access: false,
            pending_post_cta_sync: false,
            cta_dirty_since_barsync: false,
            in_flight_remote_puts: false,
            dirty_multicast_bufs: Vec::new(),
            dirty_unicast_bufs: Vec::new(),
        }
    }

    fn duplicate(&self) -> (res: Self) {
        AbstractState {
            pdl_waited: self.pdl_waited,
            terminated: self.terminated,
            divergent_return: self.divergent_return,
            in_world_uniform_ctx: self.in_world_uniform_ctx,
            in_uniform_ctx: self.in_uniform_ctx,
            in_warpgroup_uniform_ctx: self.in_warpgroup_uniform_ctx,
            in_warp_uniform_ctx: self.in_warp_uniform_ctx,
            in_wg_role_branch: self.in_wg_role_branch,
            in_warp_parallel_world_lanes: dup_opt_lane_world(&self.in_warp_parallel_world_lanes),
            active_threads: self.active_threads,
            active_wg_mask: self.active_wg_mask,
            wg_reg_action: self.wg_reg_action,
            in_elect_one: self.in_elect_one,
            elect_outer_cp_active: self.elect_outer_cp_active,
            elect_guard: dup_opt_linear_cmp(&self.elect_guard),
            in_divergent_if: self.in_divergent_if,
            open_cp: dup_cp_group(&self.open_cp),
            cp_fifo: dup_cp_fifo(&self.cp_fifo),
            open_bulk: dup_fps(&self.open_bulk),
            open_bulk_bufs: vec_u32_dup(&self.open_bulk_bufs),
            bulk_fifo: dup_bulk_fifo(&self.bulk_fifo),
            wgmma_fenced: self.wgmma_fenced,
            open_wgmma_reads: dup_fps(&self.open_wgmma_reads),
            wgmma_fifo: dup_wgmma_fifo(&self.wgmma_fifo),
            mbs: dup_mbs(&self.mbs),
            published_mbs: dup_mbs(&self.published_mbs),
            consumed_mb_ids: vec_u32_dup(&self.consumed_mb_ids),
            wg_loop_waited_rev_mbs: vec_u32_dup(&self.wg_loop_waited_rev_mbs),
            wg_loop_rel_rev_mbs: dup_u32_pairs(&self.wg_loop_rel_rev_mbs),
            wg_req_rev_mbs: vec_u32_dup(&self.wg_req_rev_mbs),
            mbarrier_slots: dup_fps(&self.mbarrier_slots),
            phase_reads: dup_fps(&self.phase_reads),
            unbarriered_waits: dup_fps(&self.unbarriered_waits),
            phase_writes: dup_phase_writes(&self.phase_writes),
            waited_writes: dup_phase_writes(&self.waited_writes),
            completed_writes: dup_phase_writes(&self.completed_writes),
            sync_channels: dup_sync_channels(&self.sync_channels),
            cross_rank_phase: self.cross_rank_phase,
            cross_rank_entry_synced: self.cross_rank_entry_synced,
            pending_cross_rank_access: self.pending_cross_rank_access,
            pending_post_cta_sync: self.pending_post_cta_sync,
            cta_dirty_since_barsync: self.cta_dirty_since_barsync,
            in_flight_remote_puts: self.in_flight_remote_puts,
            dirty_multicast_bufs: vec_u32_dup(&self.dirty_multicast_bufs),
            dirty_unicast_bufs: vec_u32_dup(&self.dirty_unicast_bufs),
        }
    }
}

pub(super) fn find_buffer(buffers: &Vec<BufferContract>, buf_id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => buffer_at(buffers@, buf_id, idx as int),
            None => forall|j: int|
                0 <= j < buffers@.len() ==> (#[trigger] buffers@[j]).buf_id != buf_id,
        },
{
    let mut i: usize = 0;
    while i < buffers.len()
        invariant
            0 <= i <= buffers@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] buffers@[j]).buf_id != buf_id,
        decreases buffers@.len() - i,
    {
        if buffers[i].buf_id == buf_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn find_shared_region(regions: &Vec<SharedRegionContract>, region_id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => shared_region_at(regions@, region_id, idx as int),
            None => forall|j: int|
                0 <= j < regions@.len() ==> (#[trigger] regions@[j]).region_id != region_id,
        },
{
    let mut i: usize = 0;
    while i < regions.len()
        invariant
            0 <= i <= regions@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] regions@[j]).region_id != region_id,
        decreases regions@.len() - i,
    {
        if regions[i].region_id == region_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn find_tensor_map(maps: &Vec<TensorMapContract>, map_id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => tensor_map_at(maps@, map_id, idx as int),
            None => forall|j: int| 0 <= j < maps@.len() ==> (#[trigger] maps@[j]).map_id != map_id,
        },
{
    let mut i: usize = 0;
    while i < maps.len()
        invariant
            0 <= i <= maps@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] maps@[j]).map_id != map_id,
        decreases maps@.len() - i,
    {
        if maps[i].map_id == map_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn find_mbarrier(mbs: &Vec<MbarrierState>, mb_id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => 0 <= idx < mbs@.len() && mbs@[idx as int].mb_id == mb_id,
            None => forall|j: int| 0 <= j < mbs@.len() ==> (#[trigger] mbs@[j]).mb_id != mb_id,
        },
{
    let mut i: usize = 0;
    while i < mbs.len()
        invariant
            0 <= i <= mbs@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] mbs@[j]).mb_id != mb_id,
        decreases mbs@.len() - i,
    {
        if mbs[i].mb_id == mb_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn join_cp_group(a: &CpGroup, b: &CpGroup, merge_linear_writes: bool) -> (res: CpGroup) {
    let src_bufs = vec_u32_union(&a.src_bufs, &b.src_bufs);
    let mut may_writes = dup_phase_writes(&a.may_writes);
    merge_phase_writes_exact(&mut may_writes, &b.may_writes);
    let must_writes = if merge_linear_writes {
        let mut out = dup_phase_writes(&a.must_writes);
        merge_phase_writes_exact(&mut out, &b.must_writes);
        out
    } else {
        intersect_phase_writes(&a.must_writes, &b.must_writes)
    };
    CpGroup { src_bufs, may_writes, must_writes }
}

fn join_bulk_group(a: &BulkGroup, b: &BulkGroup) -> (res: BulkGroup) {
    let dst_bufs = vec_u32_union(&a.dst_bufs, &b.dst_bufs);
    let mut may_reads = dup_fps(&a.may_reads);
    merge_fps(&mut may_reads, &b.may_reads);
    BulkGroup {
        issuer_guard: a.issuer_guard.duplicate(),
        dst_bufs,
        may_reads,
        read_only_waited: a.read_only_waited && b.read_only_waited,
    }
}

fn join_mbs(
    a_mbs: &Vec<MbarrierState>,
    b_mbs: &Vec<MbarrierState>,
    merge_linear_writes: bool,
) -> (res: Vec<MbarrierState>) {
    let mut mbs: Vec<MbarrierState> = Vec::new();
    let mut m: usize = 0;
    while m < a_mbs.len()
        invariant
            0 <= m <= a_mbs@.len(),
        decreases a_mbs@.len() - m,
    {
        let ma = &a_mbs[m];
        if let Some(bi) = find_mbarrier(b_mbs, ma.mb_id) {
            let mb = &b_mbs[bi];
            let parity = match (ma.parity, mb.parity) {
                (MbarrierParityState::Exact(pa), MbarrierParityState::Exact(pb)) => {
                    if pa == pb {
                        MbarrierParityState::Exact(pa)
                    } else {
                        MbarrierParityState::Toggled
                    }
                },
                _ => MbarrierParityState::Toggled,
            };
            let mut may_writes = dup_phase_writes(&ma.may_writes);
            merge_phase_writes(&mut may_writes, &mb.may_writes);
            let must_writes = if merge_linear_writes {
                let mut out = dup_phase_writes(&ma.must_writes);
                merge_phase_writes(&mut out, &mb.must_writes);
                out
            } else {
                intersect_phase_writes(&ma.must_writes, &mb.must_writes)
            };
            mbs.push(
                MbarrierState {
                    mb_id: ma.mb_id,
                    fenced: ma.fenced && mb.fenced,
                    parity,
                    expected_arrivals: if ma.expected_arrivals >= mb.expected_arrivals {
                        ma.expected_arrivals
                    } else {
                        mb.expected_arrivals
                    },
                    submitted_arrivals: if ma.submitted_arrivals >= mb.submitted_arrivals {
                        ma.submitted_arrivals
                    } else {
                        mb.submitted_arrivals
                    },
                    expected_tx_bytes: if ma.expected_tx_bytes >= mb.expected_tx_bytes {
                        ma.expected_tx_bytes
                    } else {
                        mb.expected_tx_bytes
                    },
                    submitted_tx_bytes: if ma.submitted_tx_bytes <= mb.submitted_tx_bytes {
                        ma.submitted_tx_bytes
                    } else {
                        mb.submitted_tx_bytes
                    },
                    src_bufs: vec_u32_union(&ma.src_bufs, &mb.src_bufs),
                    may_writes,
                    must_writes,
                },
            );
        }
        m = m + 1;
    }
    mbs
}

/// Joins two surviving branch states (`merge_linear_writes = true` preserves guard-qualified write
/// sets across exact single-linear `If` branches; `merge_cp_must = true` preserves guard-partitioned
/// `cp_fifo` must-writes across loop entry/back-edge joins while still intersecting `completed_writes`).
fn join_states_with_cp_must(
    a: &AbstractState,
    b: &AbstractState,
    merge_linear_writes: bool,
    merge_cp_must: bool,
) -> (res: AbstractState)
    ensures
        res.pdl_waited == (a.pdl_waited && b.pdl_waited),
        res.in_uniform_ctx == (a.in_uniform_ctx && b.in_uniform_ctx),
{
    let open_cp = join_cp_group(&a.open_cp, &b.open_cp, merge_linear_writes);

    let mut cp_fifo: Vec<CpGroup> = Vec::new();
    let max_len = if a.cp_fifo.len() >= b.cp_fifo.len() {
        a.cp_fifo.len()
    } else {
        b.cp_fifo.len()
    };
    let mut g: usize = 0;
    while g < max_len
        invariant
            0 <= g <= max_len,
            max_len == a.cp_fifo@.len() || max_len == b.cp_fifo@.len(),
            max_len >= a.cp_fifo@.len(),
            max_len >= b.cp_fifo@.len(),
        decreases max_len - g,
    {
        let merge_g = merge_linear_writes || merge_cp_must;
        if g < a.cp_fifo.len() && g < b.cp_fifo.len() {
            cp_fifo.push(join_cp_group(&a.cp_fifo[g], &b.cp_fifo[g], merge_g));
        } else if g < a.cp_fifo.len() {
            let empty = empty_cp_group();
            cp_fifo.push(join_cp_group(&a.cp_fifo[g], &empty, merge_g));
        } else {
            let empty = empty_cp_group();
            cp_fifo.push(join_cp_group(&empty, &b.cp_fifo[g], merge_g));
        }
        g = g + 1;
    }

    let mut open_bulk = dup_fps(&a.open_bulk);
    merge_fps(&mut open_bulk, &b.open_bulk);
    let open_bulk_bufs = vec_u32_union(&a.open_bulk_bufs, &b.open_bulk_bufs);

    let mut bulk_fifo: Vec<BulkGroup> = Vec::new();
    let max_b = if a.bulk_fifo.len() >= b.bulk_fifo.len() {
        a.bulk_fifo.len()
    } else {
        b.bulk_fifo.len()
    };
    let mut bi: usize = 0;
    while bi < max_b
        invariant
            0 <= bi <= max_b,
            max_b == a.bulk_fifo@.len() || max_b == b.bulk_fifo@.len(),
            max_b >= a.bulk_fifo@.len(),
            max_b >= b.bulk_fifo@.len(),
        decreases max_b - bi,
    {
        if bi < a.bulk_fifo.len() && bi < b.bulk_fifo.len() {
            bulk_fifo.push(join_bulk_group(&a.bulk_fifo[bi], &b.bulk_fifo[bi]));
        } else if bi < a.bulk_fifo.len() {
            bulk_fifo.push(dup_bulk_group(&a.bulk_fifo[bi]));
        } else {
            bulk_fifo.push(dup_bulk_group(&b.bulk_fifo[bi]));
        }
        bi = bi + 1;
    }

    let mbs = join_mbs(&a.mbs, &b.mbs, merge_linear_writes);
    let mut published_mbs = dup_mbs(&a.published_mbs);
    merge_published_mbs(&mut published_mbs, &b.published_mbs);
    let consumed_mb_ids = vec_u32_union(&a.consumed_mb_ids, &b.consumed_mb_ids);
    let wg_loop_waited_rev_mbs = vec_u32_union(
        &a.wg_loop_waited_rev_mbs,
        &b.wg_loop_waited_rev_mbs,
    );
    let wg_loop_rel_rev_mbs = intersect_rev_mb_counts(
        &a.wg_loop_rel_rev_mbs,
        &b.wg_loop_rel_rev_mbs,
    );
    let wg_req_rev_mbs = vec_u32_union(&a.wg_req_rev_mbs, &b.wg_req_rev_mbs);

    let mut open_wgmma_reads = dup_fps(&a.open_wgmma_reads);
    merge_fps(&mut open_wgmma_reads, &b.open_wgmma_reads);
    let mut wgmma_fifo: Vec<Vec<SharedFootprint>> = Vec::new();
    let max_w = if a.wgmma_fifo.len() >= b.wgmma_fifo.len() {
        a.wgmma_fifo.len()
    } else {
        b.wgmma_fifo.len()
    };
    let mut wi: usize = 0;
    while wi < max_w
        invariant
            0 <= wi <= max_w,
            max_w == a.wgmma_fifo@.len() || max_w == b.wgmma_fifo@.len(),
            max_w >= a.wgmma_fifo@.len(),
            max_w >= b.wgmma_fifo@.len(),
        decreases max_w - wi,
    {
        if wi < a.wgmma_fifo.len() && wi < b.wgmma_fifo.len() {
            let mut merged_w = dup_fps(&a.wgmma_fifo[wi]);
            merge_fps(&mut merged_w, &b.wgmma_fifo[wi]);
            wgmma_fifo.push(merged_w);
        } else if wi < a.wgmma_fifo.len() {
            wgmma_fifo.push(dup_fps(&a.wgmma_fifo[wi]));
        } else {
            wgmma_fifo.push(dup_fps(&b.wgmma_fifo[wi]));
        }
        wi = wi + 1;
    }

    let mut mbarrier_slots = dup_fps(&a.mbarrier_slots);
    merge_fps(&mut mbarrier_slots, &b.mbarrier_slots);
    let mut phase_reads = dup_fps(&a.phase_reads);
    merge_fps(&mut phase_reads, &b.phase_reads);
    let mut unbarriered_waits = dup_fps(&a.unbarriered_waits);
    merge_fps(&mut unbarriered_waits, &b.unbarriered_waits);
    let mut phase_writes = dup_phase_writes(&a.phase_writes);
    merge_phase_writes(&mut phase_writes, &b.phase_writes);

    let waited_writes = if merge_linear_writes {
        let mut out = dup_phase_writes(&a.waited_writes);
        merge_phase_writes(&mut out, &b.waited_writes);
        out
    } else {
        intersect_phase_writes(&a.waited_writes, &b.waited_writes)
    };
    let completed_writes = if merge_linear_writes {
        let mut out = dup_phase_writes(&a.completed_writes);
        merge_phase_writes(&mut out, &b.completed_writes);
        out
    } else {
        intersect_phase_writes(&a.completed_writes, &b.completed_writes)
    };

    let elect_guard = match (&a.elect_guard, &b.elect_guard) {
        (Some(ga), Some(gb)) => {
            if ga.structural_eq(gb) {
                Some(ga.duplicate())
            } else {
                None
            }
        },
        _ => None,
    };

    let active_threads = match (a.active_threads, b.active_threads) {
        (Some(ta), Some(tb)) if ta == tb => Some(ta),
        _ => None,
    };
    let active_wg_mask = match (a.active_wg_mask, b.active_wg_mask) {
        (Some(ma), Some(mb)) if ma == mb => Some(ma),
        _ => None,
    };
    let wg_reg_action = match (a.wg_reg_action, b.wg_reg_action) {
        (Some(ra), Some(rb)) if ra == rb => Some(ra),
        _ => None,
    };

    let in_warp_parallel_world_lanes = match (
        &a.in_warp_parallel_world_lanes,
        &b.in_warp_parallel_world_lanes,
    ) {
        (Some((va, la)), Some((vb, lb))) if *va == *vb && la.structural_eq(lb) => {
            Some((*va, la.duplicate()))
        },
        _ => None,
    };
    let sync_channels = join_sync_channels(&a.sync_channels, &b.sync_channels);
    let cross_rank_phase = if a.cross_rank_phase >= b.cross_rank_phase {
        a.cross_rank_phase
    } else {
        b.cross_rank_phase
    };
    let dirty_multicast_bufs = vec_u32_union(&a.dirty_multicast_bufs, &b.dirty_multicast_bufs);
    let dirty_unicast_bufs = vec_u32_union(&a.dirty_unicast_bufs, &b.dirty_unicast_bufs);

    AbstractState {
        pdl_waited: a.pdl_waited && b.pdl_waited,
        terminated: a.terminated && b.terminated,
        divergent_return: a.divergent_return || b.divergent_return,
        in_world_uniform_ctx: a.in_world_uniform_ctx && b.in_world_uniform_ctx,
        in_uniform_ctx: a.in_uniform_ctx && b.in_uniform_ctx,
        in_warpgroup_uniform_ctx: a.in_warpgroup_uniform_ctx && b.in_warpgroup_uniform_ctx,
        in_warp_uniform_ctx: a.in_warp_uniform_ctx && b.in_warp_uniform_ctx,
        in_wg_role_branch: a.in_wg_role_branch || b.in_wg_role_branch,
        in_warp_parallel_world_lanes,
        active_threads,
        active_wg_mask,
        wg_reg_action,
        in_elect_one: a.in_elect_one && b.in_elect_one,
        elect_outer_cp_active: a.elect_outer_cp_active || b.elect_outer_cp_active,
        elect_guard,
        in_divergent_if: a.in_divergent_if || b.in_divergent_if,
        open_cp,
        cp_fifo,
        open_bulk,
        open_bulk_bufs,
        bulk_fifo,
        wgmma_fenced: a.wgmma_fenced && b.wgmma_fenced,
        open_wgmma_reads,
        wgmma_fifo,
        mbs,
        published_mbs,
        consumed_mb_ids,
        wg_loop_waited_rev_mbs,
        wg_loop_rel_rev_mbs,
        wg_req_rev_mbs,
        mbarrier_slots,
        phase_reads,
        unbarriered_waits,
        phase_writes,
        waited_writes,
        completed_writes,
        sync_channels,
        cross_rank_phase,
        cross_rank_entry_synced: a.cross_rank_entry_synced && b.cross_rank_entry_synced,
        pending_cross_rank_access: a.pending_cross_rank_access || b.pending_cross_rank_access,
        pending_post_cta_sync: a.pending_post_cta_sync || b.pending_post_cta_sync,
        cta_dirty_since_barsync: a.cta_dirty_since_barsync || b.cta_dirty_since_barsync,
        in_flight_remote_puts: a.in_flight_remote_puts || b.in_flight_remote_puts,
        dirty_multicast_bufs,
        dirty_unicast_bufs,
    }
}

fn join_states(a: &AbstractState, b: &AbstractState, merge_linear_writes: bool) -> (res:
    AbstractState)
    ensures
        res.pdl_waited == (a.pdl_waited && b.pdl_waited),
        res.in_uniform_ctx == (a.in_uniform_ctx && b.in_uniform_ctx),
{
    join_states_with_cp_must(a, b, merge_linear_writes, false)
}

fn cp_group_leq(after: &CpGroup, inv: &CpGroup) -> (res: bool) {
    vec_u32_subset(&after.src_bufs, &inv.src_bufs) && phase_writes_subset_exact(
        &after.may_writes,
        &inv.may_writes,
    ) && must_writes_subset_exact(&inv.must_writes, &after.must_writes)
}

fn cp_group_eq(a: &CpGroup, b: &CpGroup) -> (res: bool) {
    cp_group_leq(a, b) && cp_group_leq(b, a)
}

fn cp_fifo_eq(a: &Vec<CpGroup>, b: &Vec<CpGroup>) -> (res: bool) {
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
        decreases a@.len() - i,
    {
        if !cp_group_eq(&a[i], &b[i]) {
            return false;
        }
        i = i + 1;
    }
    true
}

fn bulk_group_leq(after: &BulkGroup, inv: &BulkGroup) -> (res: bool) {
    after.issuer_guard.structural_eq(&inv.issuer_guard) && vec_u32_subset(
        &after.dst_bufs,
        &inv.dst_bufs,
    ) && fps_subset(&after.may_reads, &inv.may_reads) && (!inv.read_only_waited
        || after.read_only_waited)
}

/// Checks whether `after <= inv` (inductive loop fixed-point check: MAY hazard footprints do not
/// grow, MUST write/proxy guarantees do not shrink, and mbarrier/FIFO states remain balanced).
fn state_leq(after: &AbstractState, inv: &AbstractState) -> (res: bool) {
    if inv.pdl_waited && !after.pdl_waited {
        return false;
    }
    if inv.in_world_uniform_ctx && !after.in_world_uniform_ctx {
        return false;
    }
    if inv.in_uniform_ctx && !after.in_uniform_ctx {
        return false;
    }
    if inv.in_warpgroup_uniform_ctx && !after.in_warpgroup_uniform_ctx {
        return false;
    }
    if inv.in_warp_uniform_ctx && !after.in_warp_uniform_ctx {
        return false;
    }
    if let Some(inv_t) = inv.active_threads {
        if !matches!(after.active_threads, Some(at) if at == inv_t) {
            return false;
        }
    }
    if let Some(inv_m) = inv.active_wg_mask {
        if !matches!(after.active_wg_mask, Some(am) if am == inv_m) {
            return false;
        }
    }
    if let Some(inv_r) = inv.wg_reg_action {
        if !matches!(after.wg_reg_action, Some(ar) if ar == inv_r) {
            return false;
        }
    }
    if inv.wgmma_fenced && !after.wgmma_fenced {
        return false;
    }
    if !fps_subset(&after.open_wgmma_reads, &inv.open_wgmma_reads) || after.wgmma_fifo.len()
        > inv.wgmma_fifo.len() {
        return false;
    }
    let mut wg: usize = 0;
    while wg < after.wgmma_fifo.len()
        invariant
            0 <= wg <= after.wgmma_fifo@.len(),
            after.wgmma_fifo@.len() <= inv.wgmma_fifo@.len(),
        decreases after.wgmma_fifo@.len() - wg,
    {
        if !fps_subset(&after.wgmma_fifo[wg], &inv.wgmma_fifo[wg]) {
            return false;
        }
        wg = wg + 1;
    }
    if after.divergent_return && !inv.divergent_return {
        return false;
    }
    if !cp_group_leq(&after.open_cp, &inv.open_cp) {
        return false;
    }
    if after.cp_fifo.len() > inv.cp_fifo.len() {
        return false;
    }
    let mut g: usize = 0;
    while g < after.cp_fifo.len()
        invariant
            0 <= g <= after.cp_fifo@.len(),
            after.cp_fifo@.len() <= inv.cp_fifo@.len(),
        decreases after.cp_fifo@.len() - g,
    {
        if !cp_group_leq(&after.cp_fifo[g], &inv.cp_fifo[g]) {
            return false;
        }
        g = g + 1;
    }
    if !fps_subset(&after.open_bulk, &inv.open_bulk) || !vec_u32_subset(
        &after.open_bulk_bufs,
        &inv.open_bulk_bufs,
    ) || after.bulk_fifo.len() > inv.bulk_fifo.len() {
        return false;
    }
    let mut b: usize = 0;
    while b < after.bulk_fifo.len()
        invariant
            0 <= b <= after.bulk_fifo@.len(),
            after.bulk_fifo@.len() <= inv.bulk_fifo@.len(),
        decreases after.bulk_fifo@.len() - b,
    {
        if !bulk_group_leq(&after.bulk_fifo[b], &inv.bulk_fifo[b]) {
            return false;
        }
        b = b + 1;
    }
    let mut m: usize = 0;
    while m < after.mbs.len()
        invariant
            0 <= m <= after.mbs@.len(),
        decreases after.mbs@.len() - m,
    {
        let ma = &after.mbs[m];
        match find_mbarrier(&inv.mbs, ma.mb_id) {
            Some(ii) => {
                let mi = &inv.mbs[ii];
                if (mi.fenced && !ma.fenced) || ma.expected_arrivals != mi.expected_arrivals
                    || ma.submitted_arrivals != mi.submitted_arrivals || ma.expected_tx_bytes
                    != mi.expected_tx_bytes || ma.submitted_tx_bytes != mi.submitted_tx_bytes
                    || !vec_u32_subset(&ma.src_bufs, &mi.src_bufs) || !phase_writes_subset(
                    &ma.may_writes,
                    &mi.may_writes,
                ) || !must_writes_subset(&mi.must_writes, &ma.must_writes) {
                    return false;
                }
                match (ma.parity, mi.parity) {
                    (MbarrierParityState::Exact(pa), MbarrierParityState::Exact(pi)) => {
                        if pa != pi {
                            return false;
                        }
                    },
                    (MbarrierParityState::Toggled, MbarrierParityState::Exact(_)) => {
                        return false;
                    },
                    _ => {},
                }
            },
            None => {
                if ma.submitted_arrivals != 0 || ma.expected_tx_bytes != 0 || ma.submitted_tx_bytes
                    != 0 || !ma.src_bufs.is_empty() || !ma.may_writes.is_empty() {
                    return false;
                }
            },
        }
        m = m + 1;
    }
    if !fps_subset(&after.mbarrier_slots, &inv.mbarrier_slots) || !fps_subset(
        &after.phase_reads,
        &inv.phase_reads,
    ) || !fps_subset(&after.unbarriered_waits, &inv.unbarriered_waits) || !phase_writes_subset(
        &after.phase_writes,
        &inv.phase_writes,
    ) || !must_writes_subset(&inv.waited_writes, &after.waited_writes) || !must_writes_subset(
        &inv.completed_writes,
        &after.completed_writes,
    ) || !vec_u32_subset(&after.wg_loop_waited_rev_mbs, &inv.wg_loop_waited_rev_mbs)
        || !vec_u32_subset(&after.wg_req_rev_mbs, &inv.wg_req_rev_mbs) {
        return false;
    }
    let mut rm: usize = 0;
    while rm < inv.wg_loop_rel_rev_mbs.len()
        invariant
            0 <= rm <= inv.wg_loop_rel_rev_mbs@.len(),
        decreases inv.wg_loop_rel_rev_mbs@.len() - rm,
    {
        let (mb_id, cnt) = inv.wg_loop_rel_rev_mbs[rm];
        if !matches!(find_rev_mb_count(&after.wg_loop_rel_rev_mbs, mb_id), Some(ac) if ac == cnt) {
            return false;
        }
        rm = rm + 1;
    }
    if (inv.cross_rank_entry_synced && !after.cross_rank_entry_synced) || (
    after.pending_cross_rank_access && !inv.pending_cross_rank_access) || (
    after.pending_post_cta_sync && !inv.pending_post_cta_sync) || (after.cta_dirty_since_barsync
        && !inv.cta_dirty_since_barsync) || (after.in_flight_remote_puts
        && !inv.in_flight_remote_puts) || after.cross_rank_phase != inv.cross_rank_phase
        || !vec_u32_subset(&after.dirty_multicast_bufs, &inv.dirty_multicast_bufs)
        || !vec_u32_subset(&after.dirty_unicast_bufs, &inv.dirty_unicast_bufs)
        || !sync_channels_leq(&after.sync_channels, &inv.sync_channels) {
        return false;
    }
    true
}

/// Checks exit invariants: empty `cp.async` open/FIFO queues, drained TMA bulk-store source reads,
/// zero pending `mbarrier` tx bytes, and completed cross-rank `.sys` barriers, alias fences,
/// async remote puts, and monotonic step-epoch commits.
fn check_exit_balance(st: &AbstractState, site_id: u32) -> (res: Result<(), Violation>)
    ensures
        res is Ok <==> spec_exit_balanced(st),
{
    if !st.open_cp.may_writes.is_empty() || !st.cp_fifo.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CpAsyncUnbalancedOnExit,
                site_id,
            },
        );
    }
    if !st.open_bulk.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BulkAsyncUnbalancedOnExit,
                site_id,
            },
        );
    }
    if !st.open_wgmma_reads.is_empty() || !st.wgmma_fifo.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::WgmmaUnbalancedOnExit,
                site_id,
            },
        );
    }
    let mut b: usize = 0;
    while b < st.bulk_fifo.len()
        invariant
            0 <= b <= st.bulk_fifo@.len(),
            forall|k: int| 0 <= k < b ==> (#[trigger] st.bulk_fifo@[k]).read_only_waited,
        decreases st.bulk_fifo@.len() - b,
    {
        if !st.bulk_fifo[b].read_only_waited {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::BulkAsyncUnbalancedOnExit,
                    site_id,
                },
            );
        }
        b = b + 1;
    }
    let mut i: usize = 0;
    while i < st.mbs.len()
        invariant
            0 <= i <= st.mbs@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] st.mbs@[k]).expected_tx_bytes == 0
                    && st.mbs@[k].submitted_tx_bytes == 0 && st.mbs@[k].submitted_arrivals == 0,
        decreases st.mbs@.len() - i,
    {
        if st.mbs[i].expected_tx_bytes != 0 || st.mbs[i].submitted_tx_bytes != 0
            || st.mbs[i].submitted_arrivals != 0 {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUnbalancedOnExit,
                    site_id,
                },
            );
        }
        i = i + 1;
    }
    if !st.wg_loop_waited_rev_mbs.is_empty() || !st.wg_req_rev_mbs.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    if st.pending_post_cta_sync {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierMissingPostCtaSync,
                site_id,
            },
        );
    }
    if st.in_flight_remote_puts {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::UnflushedAsyncRemoteWrite,
                site_id,
            },
        );
    }
    if st.pending_cross_rank_access {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::UnsynchronizedCrossRankAccessOnExit,
                site_id,
            },
        );
    }
    if !st.dirty_multicast_bufs.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MissingProxyAliasFence,
                site_id,
            },
        );
    }
    let mut c: usize = 0;
    while c < st.sync_channels.len()
        invariant
            0 <= c <= st.sync_channels@.len(),
            forall|k: int|
                0 <= k < c ==> (#[trigger] st.sync_channels@[k]).arrived_epoch_step
                    == st.sync_channels@[k].max_waited_epoch_step
                    && st.sync_channels@[k].committed_epoch_step
                    == st.sync_channels@[k].max_waited_epoch_step,
        decreases st.sync_channels@.len() - c,
    {
        let ch = &st.sync_channels[c];
        if ch.arrived_epoch_step != ch.max_waited_epoch_step {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::CrossRankEpochAlias,
                    site_id,
                },
            );
        }
        if ch.committed_epoch_step != ch.max_waited_epoch_step {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MissingOrMismatchedEpochCommit,
                    site_id,
                },
            );
        }
        c = c + 1;
    }
    Ok(())
}

// --- Static Launch Contract Validators ---
fn check_buffer_contracts(launch: &LaunchContract) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (buffer_ids_unique(launch.buffers@) && buffer_dims_non_empty(
            launch.buffers@,
        )),
{
    let mut i: usize = 0;
    while i < launch.buffers.len()
        invariant
            0 <= i <= launch.buffers@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] launch.buffers@[k]).dims@.len() >= 1
                    && launch.buffers@[k].elem_bytes > 0,
            forall|a: int, b: int|
                0 <= a < b < i ==> (#[trigger] launch.buffers@[a]).buf_id != (
                #[trigger] launch.buffers@[b]).buf_id,
        decreases launch.buffers@.len() - i,
    {
        let bc = &launch.buffers[i];
        if bc.dims.is_empty() || bc.elem_bytes == 0 {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::IncompatibleGlobalView,
                    site_id: 0,
                },
            );
        }
        let mut j: usize = 0;
        while j < i
            invariant
                0 <= j <= i,
                i < launch.buffers@.len(),
                bc.buf_id == launch.buffers@[i as int].buf_id,
                forall|a: int|
                    0 <= a < j ==> (#[trigger] launch.buffers@[a]).buf_id
                        != launch.buffers@[i as int].buf_id,
            decreases i - j,
        {
            if launch.buffers[j].buf_id == bc.buf_id {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::DuplicateBufferId,
                        site_id: 0,
                    },
                );
            }
            j = j + 1;
        }
        i = i + 1;
    }
    Ok(())
}

fn view_kind_eq(a: BufferViewKind, b: BufferViewKind) -> (res: bool)
    ensures
        res == (a == b),
{
    matches!(
        (a, b),
        (BufferViewKind::DefaultOrLocal, BufferViewKind::DefaultOrLocal)
            | (BufferViewKind::PeerTable, BufferViewKind::PeerTable)
            | (BufferViewKind::Multicast, BufferViewKind::Multicast)
    )
}

fn check_entry_param_contracts(launch: &LaunchContract) -> (res: Result<(), Violation>)
    requires
        buffer_ids_unique(launch.buffers@),
    ensures
        res is Ok ==> writable_params_pairwise_disjoint(launch),
{
    let mut has_peer_view = false;
    let mut has_multicast_view = false;
    let mut i: usize = 0;
    while i < launch.entry_params.len()
        invariant
            0 <= i <= launch.entry_params@.len(),
            buffer_ids_unique(launch.buffers@),
            forall|a: int, b: int|
                0 <= a < b < i ==> match (
                    (#[trigger] launch.entry_params@[a]).bound_buf_id,
                    (#[trigger] launch.entry_params@[b]).bound_buf_id,
                ) {
                    (Some(b1), Some(b2)) => (b1 == b2 && launch.entry_params@[a].view_kind
                        == launch.entry_params@[b].view_kind) ==> forall|bi: int| #[trigger]
                        buffer_at(launch.buffers@, b1, bi) ==> !launch.buffers@[bi].writable,
                    _ => true,
                },
        decreases launch.entry_params@.len() - i,
    {
        let vk = launch.entry_params[i].view_kind;
        if matches!(vk, BufferViewKind::PeerTable) {
            has_peer_view = true;
        }
        if matches!(vk, BufferViewKind::Multicast) {
            has_multicast_view = true;
        }
        if let Some(bid) = launch.entry_params[i].bound_buf_id {
            let bi = match find_buffer(&launch.buffers, bid) {
                Some(idx) => idx,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownBufferParam,
                            site_id: 0,
                        },
                    );
                },
            };
            if launch.buffers[bi].writable {
                let mut j: usize = 0;
                while j < i
                    invariant
                        0 <= j <= i,
                        i < launch.entry_params@.len(),
                        buffer_ids_unique(launch.buffers@),
                        launch.entry_params@[i as int].bound_buf_id == Some(bid),
                        launch.entry_params@[i as int].view_kind == vk,
                        buffer_at(launch.buffers@, bid, bi as int),
                        launch.buffers@[bi as int].writable,
                        forall|a: int|
                            0 <= a < j ==> !((#[trigger] launch.entry_params@[a]).bound_buf_id
                                == Some(bid) && launch.entry_params@[a].view_kind == vk),
                    decreases i - j,
                {
                    if let Some(prev_bid) = launch.entry_params[j].bound_buf_id {
                        if prev_bid == bid && view_kind_eq(launch.entry_params[j].view_kind, vk) {
                            return Err(
                                Violation {
                                    domain: CheckDomain::Contract,
                                    kind: ViolationKind::WritableBufferAlias,
                                    site_id: 0,
                                },
                            );
                        }
                    }
                    j = j + 1;
                }
            } else {
                proof {
                    assert forall|bi2: int| #[trigger]
                        buffer_at(
                            launch.buffers@,
                            bid,
                            bi2,
                        ) implies !launch.buffers@[bi2].writable by {
                        if bi2 < bi as int {
                            assert(launch.buffers@[bi2].buf_id
                                != launch.buffers@[bi as int].buf_id);
                        } else if (bi as int) < bi2 {
                            assert(launch.buffers@[bi as int].buf_id
                                != launch.buffers@[bi2].buf_id);
                        }
                    }
                }
            }
        }
        i = i + 1;
    }
    if launch.sync_channels.len() > 1 {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::UnknownBufferParam,
                site_id: 0,
            },
        );
    }
    let mut c: usize = 0;
    while c < launch.sync_channels.len()
        invariant
            0 <= c <= launch.sync_channels@.len(),
        decreases launch.sync_channels@.len() - c,
    {
        if launch.sync_channels[c].max_ctas == 0 {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::IncompatibleGlobalView,
                    site_id: 0,
                },
            );
        }
        if launch.sync_channels[c].uses_multicast {
            has_multicast_view = true;
            if !matches!(launch.target_sm,TargetArch::Sm90a) {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::MultimemRequiresSm90a,
                        site_id: 0,
                    },
                );
            }
        } else {
            has_peer_view = true;
        }
        c = c + 1;
    }
    if has_peer_view && has_multicast_view {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::MixedPeerAndMulticastViews,
                site_id: 0,
            },
        );
    }
    Ok(())
}

fn check_shared_region_contracts(launch: &LaunchContract) -> (res: Result<(), Violation>) {
    let mut static_sum: u64 = 0;
    let mut dyn_count: u32 = 0;
    let mut i: usize = 0;
    while i < launch.shared_regions.len()
        invariant
            0 <= i <= launch.shared_regions@.len(),
        decreases launch.shared_regions@.len() - i,
    {
        let r = launch.shared_regions[i];
        if r.align_bytes == 0 || (r.align_bytes & (r.align_bytes - 1)) != 0 || r.size_bytes
            > launch.max_smem_limit {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::SharedMemoryExceedsLimit,
                    site_id: 0,
                },
            );
        }
        let mut j: usize = 0;
        while j < i
            invariant
                0 <= j <= i,
                i < launch.shared_regions@.len(),
            decreases i - j,
        {
            if launch.shared_regions[j].region_id == r.region_id {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::UnknownSharedRegion,
                        site_id: 0,
                    },
                );
            }
            j = j + 1;
        }
        if r.is_dynamic {
            if dyn_count > 0 || r.size_bytes != launch.dynamic_smem_bytes {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::SharedMemoryExceedsLimit,
                        site_id: 0,
                    },
                );
            }
            dyn_count = dyn_count + 1;
        } else {
            static_sum =
            match static_sum.checked_add(r.size_bytes as u64) {
                Some(v) => v,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::SharedMemoryExceedsLimit,
                            site_id: 0,
                        },
                    );
                },
            };
        }
        i = i + 1;
    }
    if static_sum > (launch.static_smem_bytes as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::SharedMemoryExceedsLimit,
                site_id: 0,
            },
        );
    }
    Ok(())
}

fn tma_swizzle_align_bytes(sw: SwizzleKind) -> (res: Option<u32>) {
    match sw {
        SwizzleKind::Linear => Some(16),
        SwizzleKind::Xor32B => Some(32),
        SwizzleKind::Xor64B => Some(64),
        SwizzleKind::Xor128B => Some(128),
        SwizzleKind::Pad16B => None,
    }
}

fn check_tensor_map_contracts(launch: &LaunchContract) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> tensor_maps_match_buffers(launch.buffers@, launch.tensor_maps@),
{
    let mut i: usize = 0;
    while i < launch.tensor_maps.len()
        invariant
            0 <= i <= launch.tensor_maps@.len(),
            forall|m: int|
                0 <= m < i ==> exists|bi: int| #[trigger]
                    buffer_at(launch.buffers@, (#[trigger] launch.tensor_maps@[m]).buf_id, bi)
                        && exprs_eq(launch.tensor_maps@[m].dims@, launch.buffers@[bi].dims@),
        decreases launch.tensor_maps@.len() - i,
    {
        let tm = &launch.tensor_maps[i];
        let mut j: usize = 0;
        while j < i
            invariant
                0 <= j <= i,
                i < launch.tensor_maps@.len(),
            decreases i - j,
        {
            if launch.tensor_maps[j].map_id == tm.map_id {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id: 0,
                    },
                );
            }
            j = j + 1;
        }
        let bi = match find_buffer(&launch.buffers, tm.buf_id) {
            Some(idx) => idx,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::UnknownBufferParam,
                        site_id: 0,
                    },
                );
            },
        };
        if !exprs_structural_eq(&tm.dims, &launch.buffers[bi].dims) {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::IncompatibleGlobalView,
                    site_id: 0,
                },
            );
        }
        let rank = tm.dims.len();
        if rank == 0 || rank > 5 || tm.box_dims.len() != rank || tm.elem_strides.len() != rank
            || tm.elem_bytes == 0 || tm.elem_bytes > 16 {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::InvalidTmaDescriptor,
                    site_id: 0,
                },
            );
        }
        let sw_align = match tma_swizzle_align_bytes(tm.swizzle) {
            Some(a) => a,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id: 0,
                    },
                );
            },
        };
        if tm.box_dims[0] == 0 || tm.box_dims[0] > 256 {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::InvalidTmaDescriptor,
                    site_id: 0,
                },
            );
        }
        let inner_bytes = match (tm.box_dims[0] as u64).checked_mul(tm.elem_bytes as u64) {
            Some(v) => v,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id: 0,
                    },
                );
            },
        };
        if inner_bytes == 0 || inner_bytes % 16 != 0 {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::InvalidTmaDescriptor,
                    site_id: 0,
                },
            );
        }
        if !matches!(tm.swizzle, SwizzleKind::Linear) && inner_bytes > (sw_align as u64) {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::InvalidTmaDescriptor,
                    site_id: 0,
                },
            );
        }
        let mut expected_elems: u64 = 1;
        let mut d: usize = 0;
        while d < rank
            invariant
                0 <= d <= rank,
                rank == tm.box_dims@.len(),
                rank == tm.elem_strides@.len(),
            decreases rank - d,
        {
            let bd = tm.box_dims[d];
            let es = tm.elem_strides[d];
            if bd == 0 || bd > 256 || es == 0 || es > 8 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id: 0,
                    },
                );
            }
            let axis_elems: u64 = ((bd as u64) + (es as u64) - 1) / (es as u64);
            expected_elems =
            match expected_elems.checked_mul(axis_elems) {
                Some(v) => v,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::InvalidTmaDescriptor,
                            site_id: 0,
                        },
                    );
                },
            };
            d = d + 1;
        }
        let expected_bytes = match expected_elems.checked_mul(tm.elem_bytes as u64) {
            Some(v) => v,
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id: 0,
                    },
                );
            },
        };
        if expected_bytes == 0 || expected_bytes % 16 != 0 || expected_bytes != (
        tm.tile_bytes as u64) {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::InvalidTmaDescriptor,
                    site_id: 0,
                },
            );
        }
        i = i + 1;
    }
    Ok(())
}

spec fn spec_global_access_payload(
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    coords: &Vec<LinearExpr>,
    width_elems: u32,
    addr_width: AddrWidth,
    slot_expr: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: Seq<LinearCmp>,
    n: int,
    new_obs: Seq<ArithObligation>,
) -> bool {
    exists|bi: int| #[trigger]
        buffer_at(launch.buffers@, buf_id, bi) && (!is_store || launch.buffers@[bi].writable)
            && launch.buffers@[bi].dims@.len() >= 1 && coords@.len()
            == launch.buffers@[bi].dims@.len() && {
            let need_null = is_store && launch.buffers@[bi].null_slot_protected;
            let g_idx = if need_null {
                n + 1
            } else {
                n
            };
            (!need_null || (new_obs.len() >= n + 2 && match (slot_expr, new_obs[n]) {
                (
                    Some(se),
                    ArithObligation::NullSlotExcluded {
                        site_id: s,
                        buf_id: b,
                        slot_expr: out_se,
                        guards: g,
                    },
                ) => s == site_id && b == buf_id && linear_expr_eq(out_se, *se) && guards_eq(
                    g@,
                    guards,
                ),
                _ => false,
            })) && new_obs.len() >= g_idx + 1 && match new_obs[g_idx] {
                ArithObligation::GlobalInBounds {
                    site_id: s,
                    buf_id: b,
                    dims: ds,
                    coords: cs,
                    box_dims: bd,
                    elem_strides: es,
                    guards: g,
                } => s == site_id && b == buf_id && exprs_eq(ds@, launch.buffers@[bi].dims@)
                    && exprs_eq(cs@, coords@) && bd@ =~= spec_slice_box_dims(
                    launch.buffers@[bi].dims@.len() as int,
                    width_elems,
                ) && es@ =~= spec_unit_strides(launch.buffers@[bi].dims@.len() as int) && guards_eq(
                    g@,
                    guards,
                ),
                _ => false,
            } && (!matches!(addr_width, AddrWidth::U32Offset) || (new_obs.len() >= g_idx + 2
                && match new_obs[g_idx + 1] {
                ArithObligation::U32OffsetNoOverflow {
                    site_id: s,
                    buf_id: b,
                    coords: cs,
                    dims: ds,
                    width_elems: w,
                    elem_bytes: eb,
                    guards: g,
                } => s == site_id && b == buf_id && exprs_eq(cs@, coords@) && exprs_eq(
                    ds@,
                    launch.buffers@[bi].dims@,
                ) && w == width_elems && eb == launch.buffers@[bi].elem_bytes && guards_eq(
                    g@,
                    guards,
                ),
                _ => false,
            }))
        }
}

spec fn spec_shared_write_payload(
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    launch: &LaunchContract,
    guards: Seq<LinearCmp>,
    n: int,
    new_obs: Seq<ArithObligation>,
) -> bool {
    exists|ri: int| #[trigger]
        shared_region_at(launch.shared_regions@, region_id, ri) && new_obs.len() >= n + 2 && match (
            new_obs[n],
            new_obs[n + 1],
        ) {
            (
                ArithObligation::SharedInBounds {
                    site_id: s1,
                    region_id: r1,
                    byte_offset: o1,
                    width_bytes: w1,
                    smem_limit: lim,
                    guards: g1,
                },
                ArithObligation::SharedAccessDisjoint {
                    site_id: s2,
                    hazard: SharedHazardKind::WriteDisjoint,
                    region_id: r2,
                    byte_offset: o2,
                    width_bytes: w2,
                    guards: g2,
                    other_byte_offset: oo2,
                    other_width_bytes: ow2,
                    other_guards: og2,
                    ..
                },
            ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                == width_bytes && lim == launch.shared_regions@[ri].size_bytes && guards_eq(
                g1@,
                guards,
            ) && s2 == site_id && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2
                == width_bytes && guards_eq(g2@, guards) && linear_expr_eq(oo2, *byte_offset) && ow2
                == width_bytes && guards_eq(og2@, guards),
            _ => false,
        }
}

spec fn spec_guards_with_opt(guards: Seq<LinearCmp>, opt: Option<LinearCmp>) -> Seq<LinearCmp> {
    match opt {
        Some(g) => guards.push(g),
        None => guards,
    }
}

fn duplicate_guards_with_opt(guards: &Vec<LinearCmp>, opt: &Option<LinearCmp>) -> (res: Vec<
    LinearCmp,
>)
    ensures
        guards_eq(res@, spec_guards_with_opt(guards@, *opt)),
{
    let mut out = duplicate_guards(guards);
    if let Some(g) = opt {
        out.push(g.duplicate());
    }
    out
}

// --- Instruction & Structured Statement Verification ---
/// Exact payload-fidelity predicate: every obligation emitted by `check_inst` carries the exact
/// expressions, bounds, and accumulated `guards` of `inst` and `launch`.
spec fn inst_emits_exact_payloads(
    site_id: u32,
    inst: &CoreInst,
    launch: &LaunchContract,
    guards: Seq<LinearCmp>,
    old_obs: Seq<ArithObligation>,
    new_obs: Seq<ArithObligation>,
) -> bool {
    let n: int = old_obs.len() as int;
    match inst {
        CoreInst::GlobalLoad { buf_id, coords, width_elems, addr_width, .. } => {
            spec_global_access_payload(
                site_id,
                *buf_id,
                false,
                coords,
                *width_elems,
                *addr_width,
                &None,
                launch,
                guards,
                n,
                new_obs,
            )
        },
        CoreInst::GlobalStore { buf_id, coords, width_elems, addr_width, slot_expr, .. } => {
            spec_global_access_payload(
                site_id,
                *buf_id,
                true,
                coords,
                *width_elems,
                *addr_width,
                slot_expr,
                launch,
                guards,
                n,
                new_obs,
            )
        },
        CoreInst::SharedLoad { region_id, byte_offset, width_bytes, swizzle, swizzle_row } => {
            exists|ri: int| #[trigger]
                shared_region_at(launch.shared_regions@, *region_id, ri) && new_obs.len() >= n + 2
                    && match (new_obs[n], new_obs[n + 1]) {
                    (
                        ArithObligation::SharedInBounds {
                            site_id: s1,
                            region_id: r1,
                            byte_offset: o1,
                            width_bytes: w1,
                            smem_limit: lim,
                            guards: g1,
                        },
                        ArithObligation::SharedReadInitialized {
                            site_id: s2,
                            region_id: r2,
                            byte_offset: o2,
                            width_bytes: w2,
                            swizzle: sw2,
                            swizzle_row: sr2,
                            addr_lanes: al2,
                            guards: g2,
                            ..
                        },
                    ) => s1 == site_id && r1 == *region_id && linear_expr_eq(o1, *byte_offset) && w1
                        == *width_bytes && lim == launch.shared_regions@[ri].size_bytes
                        && guards_eq(g1@, guards) && s2 == site_id && r2 == *region_id
                        && linear_expr_eq(o2, *byte_offset) && w2 == *width_bytes && sw2 == *swizzle
                        && opt_linear_expr_eq(sr2, *swizzle_row) && al2 is None && guards_eq(
                        g2@,
                        guards,
                    ),
                    _ => false,
                }
        },
        CoreInst::LdMatrix {
            region_id,
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            addr_lanes,
            ..
        } => {
            exists|ri: int| #[trigger]
                shared_region_at(launch.shared_regions@, *region_id, ri) && new_obs.len() >= n + 2
                    && match (new_obs[n], new_obs[n + 1]) {
                    (
                        ArithObligation::SharedInBounds {
                            site_id: s1,
                            region_id: r1,
                            byte_offset: o1,
                            width_bytes: w1,
                            smem_limit: lim,
                            guards: g1,
                        },
                        ArithObligation::SharedReadInitialized {
                            site_id: s2,
                            region_id: r2,
                            byte_offset: o2,
                            width_bytes: w2,
                            swizzle: sw2,
                            swizzle_row: sr2,
                            addr_lanes: al2,
                            guards: g2,
                            ..
                        },
                    ) => s1 == site_id && r1 == *region_id && linear_expr_eq(o1, *byte_offset) && w1
                        == *width_bytes && lim == launch.shared_regions@[ri].size_bytes
                        && guards_eq(g1@, guards) && s2 == site_id && r2 == *region_id
                        && linear_expr_eq(o2, *byte_offset) && w2 == *width_bytes && sw2 == *swizzle
                        && opt_linear_expr_eq(sr2, *swizzle_row) && al2 == Some(*addr_lanes)
                        && guards_eq(g2@, guards),
                    _ => false,
                }
        },
        CoreInst::SharedStore { region_id, byte_offset, width_bytes, .. } => {
            spec_shared_write_payload(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                launch,
                guards,
                n,
                new_obs,
            )
        },
        CoreInst::StMatrix { region_id, byte_offset, width_bytes, .. } => {
            spec_shared_write_payload(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                launch,
                guards,
                n,
                new_obs,
            )
        },
        CoreInst::ClusterStoreAsync { region_id, byte_offset, width_bytes, .. } => {
            spec_shared_write_payload(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                launch,
                guards,
                n,
                new_obs,
            )
        },
        CoreInst::SharedAtomic { region_id, byte_offset, width_bytes, .. } => {
            exists|ri: int| #[trigger]
                shared_region_at(launch.shared_regions@, *region_id, ri) && new_obs.len() >= n + 3
                    && match (new_obs[n], new_obs[n + 1], new_obs[n + 2]) {
                    (
                        ArithObligation::SharedInBounds {
                            site_id: s1,
                            region_id: r1,
                            byte_offset: o1,
                            width_bytes: w1,
                            smem_limit: lim,
                            guards: g1,
                        },
                        ArithObligation::SharedReadInitialized {
                            site_id: s2,
                            region_id: r2,
                            byte_offset: o2,
                            width_bytes: w2,
                            guards: g2,
                            ..
                        },
                        ArithObligation::SharedAccessDisjoint {
                            site_id: s3,
                            hazard: SharedHazardKind::WriteDisjoint,
                            region_id: r3,
                            byte_offset: o3,
                            width_bytes: w3,
                            guards: g3,
                            ..
                        },
                    ) => s1 == site_id && r1 == *region_id && linear_expr_eq(o1, *byte_offset) && w1
                        == *width_bytes && lim == launch.shared_regions@[ri].size_bytes
                        && guards_eq(g1@, guards) && s2 == site_id && r2 == *region_id
                        && linear_expr_eq(o2, *byte_offset) && w2 == *width_bytes && guards_eq(
                        g2@,
                        guards,
                    ) && s3 == site_id && r3 == *region_id && linear_expr_eq(o3, *byte_offset) && w3
                        == *width_bytes && guards_eq(g3@, guards),
                    _ => false,
                }
        },
        CoreInst::CpAsync {
            buf_id,
            src_coords,
            width_elems,
            addr_width,
            src_guard,
            dst_region_id,
            dst_byte_offset,
            dst_width_bytes,
            ..
        } => {
            spec_global_access_payload(
                site_id,
                *buf_id,
                false,
                src_coords,
                *width_elems,
                *addr_width,
                &None,
                launch,
                spec_guards_with_opt(guards, *src_guard),
                n,
                new_obs,
            ) && (exists|ri: int, s_idx: int| #[trigger]
                shared_region_at(launch.shared_regions@, *dst_region_id, ri) && n < s_idx && s_idx
                    + 2 <= new_obs.len() && match (#[trigger] new_obs[s_idx], new_obs[s_idx + 1]) {
                    (
                        ArithObligation::SharedInBounds {
                            site_id: s1,
                            region_id: r1,
                            byte_offset: o1,
                            width_bytes: w1,
                            smem_limit: lim,
                            guards: g1,
                        },
                        ArithObligation::SharedAccessDisjoint {
                            site_id: s2,
                            hazard: SharedHazardKind::WriteDisjoint,
                            region_id: r2,
                            byte_offset: o2,
                            width_bytes: w2,
                            guards: g2,
                            other_byte_offset: oo2,
                            other_width_bytes: ow2,
                            other_guards: og2,
                            ..
                        },
                    ) => s1 == site_id && r1 == *dst_region_id && linear_expr_eq(
                        o1,
                        *dst_byte_offset,
                    ) && w1 == *dst_width_bytes && lim == launch.shared_regions@[ri].size_bytes
                        && guards_eq(g1@, guards) && s2 == site_id && r2 == *dst_region_id
                        && linear_expr_eq(o2, *dst_byte_offset) && w2 == *dst_width_bytes
                        && guards_eq(g2@, guards) && linear_expr_eq(oo2, *dst_byte_offset) && ow2
                        == *dst_width_bytes && guards_eq(og2@, guards),
                    _ => false,
                })
        },
        CoreInst::MmaSync { kind, sfa_row_expr, sfb_col_expr, .. } => {
            !kind.requires_sm120a() || (new_obs.len() == n + 1 && match new_obs[n] {
                ArithObligation::MmaScaleMapping {
                    site_id: s,
                    kind: k,
                    sfa_row_expr: a,
                    sfb_col_expr: b,
                    guards: g,
                } => s == site_id && k == *kind && linear_expr_eq(a, *sfa_row_expr)
                    && linear_expr_eq(b, *sfb_col_expr) && guards_eq(g@, guards),
                _ => false,
            })
        },
        CoreInst::ClusterRankCheck { target_rank } => {
            let cc: u32 = if launch.cluster_ctas == 0 {
                1u32
            } else {
                launch.cluster_ctas
            };
            new_obs.len() == n + 1 && match new_obs[n] {
                ArithObligation::ClusterRankInBounds {
                    site_id: s,
                    dest_rank: r,
                    cluster_ctas: c,
                    guards: g,
                } => s == site_id && linear_expr_eq(r, *target_rank) && c == cc && guards_eq(
                    g@,
                    guards,
                ),
                _ => false,
            }
        },
        CoreInst::Int32Check { check_expr, signed } => {
            new_obs.len() == n + 1 && match new_obs[n] {
                ArithObligation::Int32NoOverflow { site_id: s, expr: e, signed: sg, guards: g } => s
                    == site_id && linear_expr_eq(e, *check_expr) && sg == *signed && guards_eq(
                    g@,
                    guards,
                ),
                _ => false,
            }
        },
        _ => true,
    }
}

spec fn loop_emits_exact_payload(
    site_id: u32,
    loop_kind: GeneralLoopKind,
    bound: &LoopBound,
    guards: Seq<LinearCmp>,
    old_obs: Seq<ArithObligation>,
    new_obs: Seq<ArithObligation>,
) -> bool {
    let n: int = old_obs.len() as int;
    new_obs.len() == n + 1 && match new_obs[n] {
        ArithObligation::LoopTerminates { site_id: s, loop_kind: k, bound: b, guards: g } => s
            == site_id && k == loop_kind && loop_bound_eq(b, *bound) && guards_eq(g@, guards),
        _ => false,
    }
}

pub(super) fn validate_do_while_body_guard(b: &LoopBound, bg: &LinearCmp) -> (res: bool)
    ensures
        res ==> is_do_while_body_guard(*b, *bg),
{
    match synthesize_do_while_body_guard(b) {
        Some(expected) => bg.structural_eq(&expected),
        None => false,
    }
}

/// Spun-off Verus-verified loop termination validator and VC emitter.
fn check_loop_termination(
    site_id: u32,
    kind: GeneralLoopKind,
    bound: &Option<LoopBound>,
    guards: &Vec<LinearCmp>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (match bound {
            Some(b) => loop_bound_valid(b) && old(obligations)@.len() <= final(obligations)@.len()
                && (forall|oi: int|
                0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                    obligations,
                )@[oi]) && loop_emits_exact_payload(
                site_id,
                kind,
                b,
                guards@,
                old(obligations)@,
                final(obligations)@,
            ),
            None => false,
        }),
{
    let b = match bound {
        Some(b) => b,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopTerminationUnproved,
                    site_id,
                },
            );
        },
    };
    if b.iv_coeff <= 0 || b.step == 0 || b.min_repr > b.max_repr || matches!(b.op, CmpOp::Eq)
        || !b.bound.free_of_var(b.iv_var_id) || !b.init.free_of_var(b.iv_var_id) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::LoopTerminationUnproved,
                site_id,
            },
        );
    }
    if let Some(bg) = &b.body_guard {
        if !matches!(kind, GeneralLoopKind::DoWhile) || !validate_do_while_body_guard(b, bg) {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::LoopTerminationUnproved,
                    site_id,
                },
            );
        }
    }
    obligations.push(
        ArithObligation::LoopTerminates {
            site_id,
            loop_kind: kind,
            bound: b.duplicate(),
            guards: duplicate_guards(guards),
        },
    );
    Ok(())
}

// --- Factored Per-Instruction Verification Helpers ---
fn check_global_access_inst(
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    coords: &Vec<LinearExpr>,
    width_elems: u32,
    addr_width: AddrWidth,
    cache_hint: CacheHint,
    atomic: Option<(AtomicOp, AtomicScope)>,
    slot_expr: &Option<LinearExpr>,
    is_cp_async: bool,
    is_bulk_store: bool,
    is_multimem_reduce: bool,
    store_mode: GlobalStoreMode,
    is_cross_rank: bool,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (final(st).mbs@ == old(st).mbs@ && old(obligations)@.len()
            <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && spec_global_access_payload(
            site_id,
            buf_id,
            is_store,
            coords,
            width_elems,
            addr_width,
            slot_expr,
            launch,
            guards@,
            old(obligations)@.len() as int,
            final(obligations)@,
        )),
{
    if st.pending_post_cta_sync {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierMissingPostCtaSync,
                site_id,
            },
        );
    }
    let uses_multimem = is_multimem_reduce || matches!(store_mode, GlobalStoreMode::Multicast);
    if uses_multimem {
        if !matches!(launch.target_sm,TargetArch::Sm90a) {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::MultimemRequiresSm90a,
                    site_id,
                },
            );
        }
        if !buffer_has_multicast_view(launch, buf_id) {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::MultimemRequiresMulticastView,
                    site_id,
                },
            );
        }
        if vec_u32_has(&st.dirty_unicast_bufs, buf_id) {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MissingProxyAliasFence,
                    site_id,
                },
            );
        }
    } else if vec_u32_has(&st.dirty_multicast_bufs, buf_id) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MissingProxyAliasFence,
                site_id,
            },
        );
    }
    let cross_rank_op = is_cross_rank || uses_multimem
        || matches!(store_mode, GlobalStoreMode::AsyncRemotePut);
    if cross_rank_op && launch.world_size.is_some() && !st.cross_rank_entry_synced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::UnsynchronizedCrossRankAccessOnEntry,
                site_id,
            },
        );
    }
    if matches!(cache_hint, CacheHint::L2EvictFirst) && launch.cuda_minor_version < 4 {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::UnsafeL2CacheHintPreCuda134,
                site_id,
            },
        );
    }
    let bi = match find_buffer(&launch.buffers, buf_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownBufferParam,
                    site_id,
                },
            );
        },
    };
    let bc = &launch.buffers[bi];
    if bc.dims.is_empty() || coords.len() != bc.dims.len() || width_elems == 0 {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::IncompatibleGlobalView,
                site_id,
            },
        );
    }
    if is_store && !bc.writable {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::ReadOnlyBufferWrite,
                site_id,
            },
        );
    }
    if (!is_store || atomic.is_some()) && launch.pdl_enabled && bc.pdl_dependent && !st.pdl_waited {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::PdlReadBeforeWait,
                site_id,
            },
        );
    }
    if is_store && bc.null_slot_protected {
        match slot_expr {
            Some(se) => {
                obligations.push(
                    ArithObligation::NullSlotExcluded {
                        site_id,
                        buf_id,
                        slot_expr: se.duplicate(),
                        guards: duplicate_guards(guards),
                    },
                );
            },
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::MissingNullSlotExpression,
                        site_id,
                    },
                );
            },
        }
    }
    let (box_dims, elem_strides) = build_slice_box(bc.dims.len(), width_elems);
    obligations.push(
        ArithObligation::GlobalInBounds {
            site_id,
            buf_id,
            dims: dup_linear_exprs(&bc.dims),
            coords: dup_linear_exprs(coords),
            box_dims: vec_u32_dup(&box_dims),
            elem_strides: vec_u32_dup(&elem_strides),
            guards: duplicate_guards(guards),
        },
    );
    if matches!(addr_width, AddrWidth::U32Offset) {
        obligations.push(
            ArithObligation::U32OffsetNoOverflow {
                site_id,
                buf_id,
                coords: dup_linear_exprs(coords),
                dims: dup_linear_exprs(&bc.dims),
                width_elems,
                elem_bytes: bc.elem_bytes,
                guards: duplicate_guards(guards),
            },
        );
    }
    if bc.writable {
        let cp_active = is_async_src_in_flight(st, buf_id);
        let bulk_active = is_bulk_dst_in_flight(st, buf_id);
        emit_global_disjoint(
            site_id,
            buf_id,
            is_store,
            &bc.dims,
            coords,
            &box_dims,
            &elem_strides,
            guards,
            cp_active,
            bulk_active,
            is_cp_async,
            is_bulk_store,
            atomic,
            st.cross_rank_phase,
            uses_multimem,
            gbox,
            obligations,
        )?;
    }
    st.cta_dirty_since_barsync = true;
    if cross_rank_op && launch.world_size.is_some() {
        st.pending_cross_rank_access = true;
    }
    if is_store {
        match store_mode {
            GlobalStoreMode::Multicast => {
                vec_u32_push_unique(&mut st.dirty_multicast_bufs, buf_id);
            },
            GlobalStoreMode::AsyncRemotePut => {
                st.in_flight_remote_puts = true;
            },
            GlobalStoreMode::Unicast => {
                if buffer_has_multicast_view(launch, buf_id) {
                    vec_u32_push_unique(&mut st.dirty_unicast_bufs, buf_id);
                }
            },
        }
    }
    Ok(())
}

fn check_shared_load_or_ldmatrix_inst(
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    addr_lanes: Option<u32>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() + 2 <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|ri: int| #[trigger]
            shared_region_at(launch.shared_regions@, region_id, ri) && match (
                final(obligations)@[old(obligations)@.len() as int],
                final(obligations)@[old(obligations)@.len() as int + 1],
            ) {
                (
                    ArithObligation::SharedInBounds {
                        site_id: s1,
                        region_id: r1,
                        byte_offset: o1,
                        width_bytes: w1,
                        smem_limit: lim,
                        guards: g1,
                    },
                    ArithObligation::SharedReadInitialized {
                        site_id: s2,
                        region_id: r2,
                        byte_offset: o2,
                        width_bytes: w2,
                        swizzle: sw2,
                        swizzle_row: sr2,
                        addr_lanes: al2,
                        guards: g2,
                        ..
                    },
                ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                    == width_bytes && lim == launch.shared_regions@[ri].size_bytes && guards_eq(
                    g1@,
                    guards@,
                ) && s2 == site_id && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == width_bytes && sw2 == swizzle && opt_linear_expr_eq(sr2, *swizzle_row) && al2
                    == addr_lanes && guards_eq(g2@, guards@),
                _ => false,
            })),
{
    let ri = match find_shared_region(&launch.shared_regions, region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    if !has_region_write(&st.completed_writes, region_id) && !has_pending_region_write(
        st,
        region_id,
    ) {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::SharedMemoryUninitializedRead,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let writers = collect_region_write_specs(&st.completed_writes, region_id);
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedReadInitialized {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            addr_lanes,
            guards: duplicate_guards(guards),
            writers,
        },
    );
    let cur_fp = SharedFootprint {
        site_id,
        region_id,
        byte_offset: byte_offset.duplicate(),
        width_bytes,
        swizzle,
        swizzle_row: dup_opt_linear_expr(swizzle_row),
        guards: duplicate_guards(guards),
        is_cluster: false,
        atomic_op: None,
    };
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, false, st, obligations);
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        false,
        &st.phase_writes,
        false,
        false,
        obligations,
    );
    push_fp_unique(&mut st.phase_reads, cur_fp);
    st.wgmma_fenced = false;
    Ok(())
}

fn check_shared_store_inst(
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() + 2 <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|ri: int| #[trigger]
            shared_region_at(launch.shared_regions@, region_id, ri) && match (
                final(obligations)@[old(obligations)@.len() as int],
                final(obligations)@[old(obligations)@.len() as int + 1],
            ) {
                (
                    ArithObligation::SharedInBounds {
                        site_id: s1,
                        region_id: r1,
                        byte_offset: o1,
                        width_bytes: w1,
                        smem_limit: lim,
                        guards: g1,
                    },
                    ArithObligation::SharedAccessDisjoint {
                        site_id: s2,
                        hazard: SharedHazardKind::WriteDisjoint,
                        region_id: r2,
                        byte_offset: o2,
                        width_bytes: w2,
                        guards: g2,
                        other_byte_offset: oo2,
                        other_width_bytes: ow2,
                        other_guards: og2,
                        ..
                    },
                ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                    == width_bytes && lim == launch.shared_regions@[ri].size_bytes && guards_eq(
                    g1@,
                    guards@,
                ) && s2 == site_id && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == width_bytes && guards_eq(g2@, guards@) && linear_expr_eq(oo2, *byte_offset)
                    && ow2 == width_bytes && guards_eq(og2@, guards@),
                _ => false,
            })),
{
    let ri = match find_shared_region(&launch.shared_regions, region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    let smem_limit = launch.shared_regions[ri].size_bytes;
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedAccessDisjoint {
            site_id,
            hazard: SharedHazardKind::WriteDisjoint,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            guards: duplicate_guards(guards),
            other_site_id: site_id,
            other_byte_offset: byte_offset.duplicate(),
            other_width_bytes: width_bytes,
            other_swizzle: swizzle,
            other_swizzle_row: dup_opt_linear_expr(swizzle_row),
            other_guards: duplicate_guards(guards),
            is_cluster: false,
            require_distinct_threads: true,
            atomic_same_addr_ok: false,
        },
    );
    let cur_pw = PendingWrite {
        region_id,
        is_async: false,
        owner_mb: None,
        atomic_op: None,
        pre_bar_proxy_fenced: false,
        async_proxy_ready: false,
        spec: SharedWriteSpec {
            site_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            guards: duplicate_guards(guards),
            is_cluster: false,
            dest_rank: None,
        },
    };
    let cur_fp = phase_write_to_fp(&cur_pw);
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, true, st, obligations);
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        &st.phase_reads,
        true,
        obligations,
    );
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::WriteDisjoint,
        &cur_fp,
        false,
        &st.phase_writes,
        false,
        false,
        obligations,
    );
    push_phase_write_unique(&mut st.waited_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
    st.wgmma_fenced = false;
    Ok(())
}

fn check_shared_atomic_inst(
    site_id: u32,
    region_id: u32,
    op: AtomicOp,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() + 3 <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|ri: int| #[trigger]
            shared_region_at(launch.shared_regions@, region_id, ri) && match (
                final(obligations)@[old(obligations)@.len() as int],
                final(obligations)@[old(obligations)@.len() as int + 1],
                final(obligations)@[old(obligations)@.len() as int + 2],
            ) {
                (
                    ArithObligation::SharedInBounds {
                        site_id: s1,
                        region_id: r1,
                        byte_offset: o1,
                        width_bytes: w1,
                        smem_limit: lim,
                        guards: g1,
                    },
                    ArithObligation::SharedReadInitialized {
                        site_id: s2,
                        region_id: r2,
                        byte_offset: o2,
                        width_bytes: w2,
                        guards: g2,
                        ..
                    },
                    ArithObligation::SharedAccessDisjoint {
                        site_id: s3,
                        hazard: SharedHazardKind::WriteDisjoint,
                        region_id: r3,
                        byte_offset: o3,
                        width_bytes: w3,
                        guards: g3,
                        ..
                    },
                ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                    == width_bytes && lim == launch.shared_regions@[ri].size_bytes && guards_eq(
                    g1@,
                    guards@,
                ) && s2 == site_id && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == width_bytes && guards_eq(g2@, guards@) && s3 == site_id && r3 == region_id
                    && linear_expr_eq(o3, *byte_offset) && w3 == width_bytes && guards_eq(
                    g3@,
                    guards@,
                ),
                _ => false,
            })),
{
    let ri = match find_shared_region(&launch.shared_regions, region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    if !has_region_write(&st.completed_writes, region_id) && !has_pending_region_write(
        st,
        region_id,
    ) {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::SharedMemoryUninitializedRead,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let writers = collect_region_write_specs(&st.completed_writes, region_id);
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedReadInitialized {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            addr_lanes: None,
            guards: duplicate_guards(guards),
            writers,
        },
    );
    obligations.push(
        ArithObligation::SharedAccessDisjoint {
            site_id,
            hazard: SharedHazardKind::WriteDisjoint,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            guards: duplicate_guards(guards),
            other_site_id: site_id,
            other_byte_offset: byte_offset.duplicate(),
            other_width_bytes: width_bytes,
            other_swizzle: SwizzleKind::Linear,
            other_swizzle_row: None,
            other_guards: duplicate_guards(guards),
            is_cluster: false,
            require_distinct_threads: true,
            atomic_same_addr_ok: op.is_commutative(),
        },
    );
    let cur_pw = PendingWrite {
        region_id,
        is_async: false,
        owner_mb: None,
        atomic_op: Some(op),
        pre_bar_proxy_fenced: false,
        async_proxy_ready: false,
        spec: SharedWriteSpec {
            site_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            guards: duplicate_guards(guards),
            is_cluster: false,
            dest_rank: None,
        },
    };
    let cur_fp = phase_write_to_fp(&cur_pw);
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, true, st, obligations);
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        &st.phase_reads,
        true,
        obligations,
    );
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::WriteDisjoint,
        &cur_fp,
        false,
        &st.phase_writes,
        true,
        false,
        obligations,
    );
    push_phase_write_unique(&mut st.waited_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
    st.wgmma_fenced = false;
    Ok(())
}

fn check_cluster_store_async_inst(
    site_id: u32,
    region_id: u32,
    mb_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    dest_rank: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() + 2 <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|ri: int| #[trigger]
            shared_region_at(launch.shared_regions@, region_id, ri) && match (
                final(obligations)@[old(obligations)@.len() as int],
                final(obligations)@[old(obligations)@.len() as int + 1],
            ) {
                (
                    ArithObligation::SharedInBounds {
                        site_id: s1,
                        region_id: r1,
                        byte_offset: o1,
                        width_bytes: w1,
                        smem_limit: lim,
                        guards: g1,
                    },
                    ArithObligation::SharedAccessDisjoint {
                        site_id: s2,
                        hazard: SharedHazardKind::WriteDisjoint,
                        region_id: r2,
                        byte_offset: o2,
                        width_bytes: w2,
                        guards: g2,
                        other_byte_offset: oo2,
                        other_width_bytes: ow2,
                        other_guards: og2,
                        ..
                    },
                ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                    == width_bytes && lim == launch.shared_regions@[ri].size_bytes && guards_eq(
                    g1@,
                    guards@,
                ) && s2 == site_id && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == width_bytes && guards_eq(g2@, guards@) && linear_expr_eq(oo2, *byte_offset)
                    && ow2 == width_bytes && guards_eq(og2@, guards@),
                _ => false,
            })),
{
    if !st.in_warp_uniform_ctx && !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
                site_id,
            },
        );
    }
    let act = match st.active_threads {
        Some(a) if a > 0 => a,
        _ => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierMutationInDivergentBranch,
                    site_id,
                },
            );
        },
    };
    let ri = match find_shared_region(&launch.shared_regions, region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    let mi = match find_mbarrier(&st.mbs, mb_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUninitialized,
                    site_id,
                },
            );
        },
    };
    if !st.mbs[mi].fenced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMissingInitFence,
                site_id,
            },
        );
    }
    let tx_delta_u64 = match (width_bytes as u64).checked_mul(act as u64) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierTxBytesOverflow,
                    site_id,
                },
            );
        },
    };
    if tx_delta_u64 > (u32::MAX as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    let tx_delta: u32 = tx_delta_u64 as u32;
    if st.mbs[mi].submitted_tx_bytes > u32::MAX - tx_delta {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let cur_pw = PendingWrite {
        region_id,
        is_async: true,
        owner_mb: Some(mb_id),
        atomic_op: None,
        pre_bar_proxy_fenced: true,
        async_proxy_ready: true,
        spec: SharedWriteSpec {
            site_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            guards: duplicate_guards(guards),
            is_cluster: true,
            dest_rank: dup_opt_linear_expr(dest_rank),
        },
    };
    let cur_fp = phase_write_to_fp(&cur_pw);
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedAccessDisjoint {
            site_id,
            hazard: SharedHazardKind::WriteDisjoint,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            guards: duplicate_guards(guards),
            other_site_id: site_id,
            other_byte_offset: byte_offset.duplicate(),
            other_width_bytes: width_bytes,
            other_swizzle: swizzle,
            other_swizzle_row: dup_opt_linear_expr(swizzle_row),
            other_guards: duplicate_guards(guards),
            is_cluster: true,
            require_distinct_threads: true,
            atomic_same_addr_ok: false,
        },
    );
    if let Some(rank_expr) = dest_rank {
        let cluster_ctas = if launch.cluster_ctas == 0 {
            1u32
        } else {
            launch.cluster_ctas
        };
        obligations.push(
            ArithObligation::ClusterRankInBounds {
                site_id,
                dest_rank: rank_expr.duplicate(),
                cluster_ctas,
                guards: duplicate_guards(guards),
            },
        );
    }
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, true, st, obligations);
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        &st.phase_reads,
        false,
        obligations,
    );
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::WriteDisjoint,
        &cur_fp,
        true,
        &st.phase_writes,
        false,
        false,
        obligations,
    );
    let next_sub = st.mbs[mi].submitted_tx_bytes + tx_delta;
    let mut may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
    push_phase_write_unique(&mut may_writes, dup_phase_write(&cur_pw));
    let mut must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
    push_phase_write_unique(&mut must_writes, dup_phase_write(&cur_pw));
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: st.mbs[mi].parity,
            expected_arrivals: st.mbs[mi].expected_arrivals,
            submitted_arrivals: st.mbs[mi].submitted_arrivals,
            expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
            submitted_tx_bytes: next_sub,
            src_bufs: vec_u32_dup(&st.mbs[mi].src_bufs),
            may_writes,
            must_writes,
        },
    );
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
    st.wgmma_fenced = false;
    Ok(())
}

proof fn lemma_guards_eq_trans(a: Seq<LinearCmp>, b: Seq<LinearCmp>, c: Seq<LinearCmp>)
    requires
        guards_eq(a, b),
        guards_eq(b, c),
    ensures
        guards_eq(a, c),
{
    assert forall|i: int| 0 <= i < a.len() implies crate::general::ir::linear_cmp_eq(
        #[trigger] a[i],
        c[i],
    ) by {
        assert(crate::general::ir::linear_cmp_eq(a[i], b[i]));
        assert(crate::general::ir::linear_cmp_eq(b[i], c[i]));
    }
}

proof fn lemma_extend_global_access_payload(
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    coords: &Vec<LinearExpr>,
    width_elems: u32,
    addr_width: AddrWidth,
    slot_expr: &Option<LinearExpr>,
    launch: &LaunchContract,
    g1: Seq<LinearCmp>,
    g2: Seq<LinearCmp>,
    n: int,
    mid_obs: Seq<ArithObligation>,
    final_obs: Seq<ArithObligation>,
)
    requires
        spec_global_access_payload(
            site_id,
            buf_id,
            is_store,
            coords,
            width_elems,
            addr_width,
            slot_expr,
            launch,
            g1,
            n,
            mid_obs,
        ),
        guards_eq(g1, g2),
        0 <= n <= mid_obs.len() <= final_obs.len(),
        forall|oi: int| 0 <= oi < mid_obs.len() ==> #[trigger] final_obs[oi] == mid_obs[oi],
    ensures
        spec_global_access_payload(
            site_id,
            buf_id,
            is_store,
            coords,
            width_elems,
            addr_width,
            slot_expr,
            launch,
            g2,
            n,
            final_obs,
        ),
        n < mid_obs.len(),
{
    let bi = choose|b_i: int| #[trigger]
        buffer_at(launch.buffers@, buf_id, b_i) && (!is_store || launch.buffers@[b_i].writable)
            && launch.buffers@[b_i].dims@.len() >= 1 && coords@.len()
            == launch.buffers@[b_i].dims@.len() && {
            let need_null = is_store && launch.buffers@[b_i].null_slot_protected;
            let g_idx = if need_null {
                n + 1
            } else {
                n
            };
            (!need_null || (mid_obs.len() >= n + 2 && match (slot_expr, mid_obs[n]) {
                (
                    Some(se),
                    ArithObligation::NullSlotExcluded {
                        site_id: s,
                        buf_id: b,
                        slot_expr: out_se,
                        guards: g,
                    },
                ) => s == site_id && b == buf_id && linear_expr_eq(out_se, *se) && guards_eq(
                    g@,
                    g1,
                ),
                _ => false,
            })) && mid_obs.len() >= g_idx + 1 && match mid_obs[g_idx] {
                ArithObligation::GlobalInBounds {
                    site_id: s,
                    buf_id: b,
                    dims: ds,
                    coords: cs,
                    box_dims: bd,
                    elem_strides: es,
                    guards: g,
                } => s == site_id && b == buf_id && exprs_eq(ds@, launch.buffers@[b_i].dims@)
                    && exprs_eq(cs@, coords@) && bd@ =~= spec_slice_box_dims(
                    launch.buffers@[b_i].dims@.len() as int,
                    width_elems,
                ) && es@ =~= spec_unit_strides(launch.buffers@[b_i].dims@.len() as int)
                    && guards_eq(g@, g1),
                _ => false,
            } && (!matches!(addr_width, AddrWidth::U32Offset) || (mid_obs.len() >= g_idx + 2
                && match mid_obs[g_idx + 1] {
                ArithObligation::U32OffsetNoOverflow {
                    site_id: s,
                    buf_id: b,
                    coords: cs,
                    dims: ds,
                    width_elems: w,
                    elem_bytes: eb,
                    guards: g,
                } => s == site_id && b == buf_id && exprs_eq(cs@, coords@) && exprs_eq(
                    ds@,
                    launch.buffers@[b_i].dims@,
                ) && w == width_elems && eb == launch.buffers@[b_i].elem_bytes && guards_eq(g@, g1),
                _ => false,
            }))
        };
    let need_null = is_store && launch.buffers@[bi].null_slot_protected;
    let g_idx = if need_null {
        n + 1
    } else {
        n
    };
    if need_null {
        assert(final_obs[n] == mid_obs[n]);
        if let ArithObligation::NullSlotExcluded { guards: g, .. } = mid_obs[n] {
            lemma_guards_eq_trans(g@, g1, g2);
        }
    }
    assert(final_obs[g_idx] == mid_obs[g_idx]);
    if let ArithObligation::GlobalInBounds { guards: g, .. } = mid_obs[g_idx] {
        lemma_guards_eq_trans(g@, g1, g2);
    }
    if matches!(addr_width, AddrWidth::U32Offset) {
        assert(final_obs[g_idx + 1] == mid_obs[g_idx + 1]);
        if let ArithObligation::U32OffsetNoOverflow { guards: g, .. } = mid_obs[g_idx + 1] {
            lemma_guards_eq_trans(g@, g1, g2);
        }
    }
    assert(buffer_at(launch.buffers@, buf_id, bi));
}

fn check_cp_async_inst(
    site_id: u32,
    buf_id: u32,
    src_coords: &Vec<LinearExpr>,
    width_elems: u32,
    addr_width: AddrWidth,
    src_guard: &Option<LinearCmp>,
    dst_region_id: u32,
    dst_byte_offset: &LinearExpr,
    dst_width_bytes: u32,
    dst_swizzle: SwizzleKind,
    dst_swizzle_row: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (final(st).mbs@ == old(st).mbs@ && old(obligations)@.len()
            <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && spec_global_access_payload(
            site_id,
            buf_id,
            false,
            src_coords,
            width_elems,
            addr_width,
            &None,
            launch,
            spec_guards_with_opt(guards@, *src_guard),
            old(obligations)@.len() as int,
            final(obligations)@,
        ) && (exists|ri: int, s_idx: int| #[trigger]
            shared_region_at(launch.shared_regions@, dst_region_id, ri) && (old(
                obligations,
            )@.len() as int) < s_idx && s_idx + 2 <= final(obligations)@.len() && match (#[trigger]
                final(obligations)@[s_idx],
                final(obligations)@[s_idx + 1],
            ) {
                (
                    ArithObligation::SharedInBounds {
                        site_id: s1,
                        region_id: r1,
                        byte_offset: o1,
                        width_bytes: w1,
                        smem_limit: lim,
                        guards: g1,
                    },
                    ArithObligation::SharedAccessDisjoint {
                        site_id: s2,
                        hazard: SharedHazardKind::WriteDisjoint,
                        region_id: r2,
                        byte_offset: o2,
                        width_bytes: w2,
                        guards: g2,
                        other_byte_offset: oo2,
                        other_width_bytes: ow2,
                        other_guards: og2,
                        ..
                    },
                ) => s1 == site_id && r1 == dst_region_id && linear_expr_eq(o1, *dst_byte_offset)
                    && w1 == dst_width_bytes && lim == launch.shared_regions@[ri].size_bytes
                    && guards_eq(g1@, guards@) && s2 == site_id && r2 == dst_region_id
                    && linear_expr_eq(o2, *dst_byte_offset) && w2 == dst_width_bytes && guards_eq(
                    g2@,
                    guards@,
                ) && linear_expr_eq(oo2, *dst_byte_offset) && ow2 == dst_width_bytes && guards_eq(
                    og2@,
                    guards@,
                ),
                _ => false,
            })),
{
    let bi = match find_buffer(&launch.buffers, buf_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownBufferParam,
                    site_id,
                },
            );
        },
    };
    let ri = match find_shared_region(&launch.shared_regions, dst_region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    let ghost init_len: int = obligations@.len() as int;
    let src_guards = duplicate_guards_with_opt(guards, src_guard);
    check_global_access_inst(
        site_id,
        buf_id,
        false,
        src_coords,
        width_elems,
        addr_width,
        CacheHint::None,
        None,
        &None,
        true,
        false,
        false,
        GlobalStoreMode::Unicast,
        false,
        launch,
        &src_guards,
        st,
        gbox,
        obligations,
    )?;
    let ghost mid_obs = obligations@;
    let ghost s_idx: int = obligations@.len() as int;
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let cur_pw = PendingWrite {
        region_id: dst_region_id,
        is_async: true,
        owner_mb: None,
        atomic_op: None,
        pre_bar_proxy_fenced: false,
        async_proxy_ready: false,
        spec: SharedWriteSpec {
            site_id,
            byte_offset: dst_byte_offset.duplicate(),
            width_bytes: dst_width_bytes,
            swizzle: dst_swizzle,
            swizzle_row: dup_opt_linear_expr(dst_swizzle_row),
            guards: duplicate_guards(guards),
            is_cluster: false,
            dest_rank: None,
        },
    };
    let cur_fp = phase_write_to_fp(&cur_pw);
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id: dst_region_id,
            byte_offset: dst_byte_offset.duplicate(),
            width_bytes: dst_width_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedAccessDisjoint {
            site_id,
            hazard: SharedHazardKind::WriteDisjoint,
            region_id: dst_region_id,
            byte_offset: dst_byte_offset.duplicate(),
            width_bytes: dst_width_bytes,
            swizzle: dst_swizzle,
            swizzle_row: dup_opt_linear_expr(dst_swizzle_row),
            guards: duplicate_guards(guards),
            other_site_id: site_id,
            other_byte_offset: dst_byte_offset.duplicate(),
            other_width_bytes: dst_width_bytes,
            other_swizzle: dst_swizzle,
            other_swizzle_row: dup_opt_linear_expr(dst_swizzle_row),
            other_guards: duplicate_guards(guards),
            is_cluster: false,
            require_distinct_threads: true,
            atomic_same_addr_ok: false,
        },
    );
    let ghost obs_s = obligations@;
    // Cooperative cp.asyncs in the same open group are checked via `phase_writes`; committed
    // `cp_fifo`, `mbs`, `open_bulk`, `bulk_fifo`, `unbarriered_waits`, and `phase_reads` must be disjoint.
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, false, true, st, obligations);
    let ghost obs_1 = obligations@;
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        &st.phase_reads,
        false,
        obligations,
    );
    let ghost obs_2 = obligations@;
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::WriteDisjoint,
        &cur_fp,
        true,
        &st.phase_writes,
        false,
        false,
        obligations,
    );
    if launch.buffers[bi].writable {
        vec_u32_push_unique(&mut st.open_cp.src_bufs, buf_id);
    }
    push_phase_write_unique(&mut st.open_cp.may_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.open_cp.must_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
    st.wgmma_fenced = false;
    proof {
        assert(obs_s[s_idx] == obs_1[s_idx]);
        assert(obs_1[s_idx] == obs_2[s_idx]);
        assert(obs_2[s_idx] == obligations@[s_idx]);
        assert(obs_s[s_idx + 1] == obs_1[s_idx + 1]);
        assert(obs_1[s_idx + 1] == obs_2[s_idx + 1]);
        assert(obs_2[s_idx + 1] == obligations@[s_idx + 1]);
        assert forall|oi: int| 0 <= oi < mid_obs.len() implies #[trigger] obligations@[oi]
            == mid_obs[oi] by {
            assert(obs_s[oi] == mid_obs[oi]);
            assert(obs_1[oi] == obs_s[oi]);
            assert(obs_2[oi] == obs_1[oi]);
            assert(obligations@[oi] == obs_2[oi]);
        }
        lemma_extend_global_access_payload(
            site_id,
            buf_id,
            false,
            src_coords,
            width_elems,
            addr_width,
            &None,
            launch,
            src_guards@,
            spec_guards_with_opt(guards@, *src_guard),
            init_len,
            mid_obs,
            obligations@,
        );
        assert(shared_region_at(launch.shared_regions@, dst_region_id, ri as int));
    }
    Ok(())
}

fn check_tma_load_inst(
    site_id: u32,
    span: &TmaGlobalSpan,
    dst_region_id: u32,
    dst_byte_offset: &LinearExpr,
    mb_id: u32,
    is_cluster: bool,
    dest_rank: &Option<LinearExpr>,
    multicast_mask: Option<u32>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    if !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::TmaRequiresElectOne,
                site_id,
            },
        );
    }
    if let Some(mask) = multicast_mask {
        let mask_in_bounds = mask != 0 && (launch.cluster_ctas >= 32 || (mask
            >> launch.cluster_ctas) == 0);
        if !matches!(launch.target_sm,TargetArch::Sm90a) || launch.cluster_ctas <= 1
            || !mask_in_bounds {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::TmaMulticastRequiresSm90aCluster,
                    site_id,
                },
            );
        }
    }
    let ri = match find_shared_region(&launch.shared_regions, dst_region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    let mi = match find_mbarrier(&st.mbs, mb_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUninitialized,
                    site_id,
                },
            );
        },
    };
    if (is_cluster || launch.cluster_ctas > 1) && !st.mbs[mi].fenced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMissingInitFence,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let (src_buf_id, bytes, align_bytes) = match span {
        TmaGlobalSpan::Linear { buf_id, coords, width_elems, addr_width, transfer_bytes } => {
            let bi = match find_buffer(&launch.buffers, *buf_id) {
                Some(i) => i,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownBufferParam,
                            site_id,
                        },
                    );
                },
            };
            let expected_bytes = (*width_elems as u64).checked_mul(
                launch.buffers[bi].elem_bytes as u64,
            );
            let width_matches = match expected_bytes {
                Some(eb) => eb == (*transfer_bytes as u64),
                None => false,
            };
            if *transfer_bytes == 0 || *transfer_bytes % 16 != 0 || !width_matches {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id,
                    },
                );
            }
            check_global_access_inst(
                site_id,
                *buf_id,
                false,
                coords,
                *width_elems,
                *addr_width,
                CacheHint::None,
                None,
                &None,
                true,
                false,
                false,
                GlobalStoreMode::Unicast,
                false,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
            (*buf_id, *transfer_bytes, 16u32)
        },
        TmaGlobalSpan::TensorMap { map_id, coords } => {
            let ti = match find_tensor_map(&launch.tensor_maps, *map_id) {
                Some(i) => i,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownTensorMap,
                            site_id,
                        },
                    );
                },
            };
            let tm = &launch.tensor_maps[ti];
            if coords.len() != tm.dims.len() || tm.box_dims.len() != tm.dims.len()
                || tm.elem_strides.len() != tm.dims.len() {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id,
                    },
                );
            }
            let bi = match find_buffer(&launch.buffers, tm.buf_id) {
                Some(i) => i,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownBufferParam,
                            site_id,
                        },
                    );
                },
            };
            if launch.pdl_enabled && launch.buffers[bi].pdl_dependent && !st.pdl_waited {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::PdlReadBeforeWait,
                        site_id,
                    },
                );
            }
            let sw_align = match tma_swizzle_align_bytes(tm.swizzle) {
                Some(a) => a,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::InvalidTmaDescriptor,
                            site_id,
                        },
                    );
                },
            };
            if !tm.oob_zero_fill {
                obligations.push(
                    ArithObligation::GlobalInBounds {
                        site_id,
                        buf_id: tm.buf_id,
                        dims: dup_linear_exprs(&tm.dims),
                        coords: dup_linear_exprs(coords),
                        box_dims: vec_u32_dup(&tm.box_dims),
                        elem_strides: vec_u32_dup(&tm.elem_strides),
                        guards: duplicate_guards(guards),
                    },
                );
            }
            if launch.buffers[bi].writable {
                let cp_active = is_async_src_in_flight(st, tm.buf_id);
                let bulk_active = is_bulk_dst_in_flight(st, tm.buf_id);
                emit_global_disjoint(
                    site_id,
                    tm.buf_id,
                    false,
                    &tm.dims,
                    coords,
                    &tm.box_dims,
                    &tm.elem_strides,
                    guards,
                    cp_active,
                    bulk_active,
                    true,
                    false,
                    None,
                    st.cross_rank_phase,
                    false,
                    gbox,
                    obligations,
                )?;
            }
            (tm.buf_id, tm.tile_bytes, sw_align)
        },
    };
    if st.mbs[mi].submitted_tx_bytes > u32::MAX - bytes {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    obligations.push(
        ArithObligation::TmaAligned {
            site_id,
            expr: dst_byte_offset.duplicate(),
            align_bytes,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id: dst_region_id,
            byte_offset: dst_byte_offset.duplicate(),
            width_bytes: bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    if let Some(rank_expr) = dest_rank {
        let cluster_ctas = if launch.cluster_ctas == 0 {
            1u32
        } else {
            launch.cluster_ctas
        };
        obligations.push(
            ArithObligation::ClusterRankInBounds {
                site_id,
                dest_rank: rank_expr.duplicate(),
                cluster_ctas,
                guards: duplicate_guards(guards),
            },
        );
    }
    // Hardware TMA swizzle is a bijection over `[dst_byte_offset, dst_byte_offset + bytes)` and
    // fills OOB coordinates, so recording a contiguous Linear footprint initializes every byte in
    // the tile for both linear and swizzled downstream `ld.shared` / `ldmatrix` readers.

    let mut may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
    let mut must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
    let mut new_phase_writes: Vec<PendingWrite> = Vec::new();
    if let Some(mask) = multicast_mask {
        let max_r: u32 = if launch.cluster_ctas < 32 {
            launch.cluster_ctas
        } else {
            32
        };
        let mut r: u32 = 0;
        while r < max_r
            invariant
                0 <= r <= max_r,
                max_r <= 32,
                old(obligations)@.len() <= obligations@.len(),
                forall|oi: int|
                    0 <= oi < old(obligations)@.len() ==> #[trigger] obligations@[oi] == old(
                        obligations,
                    )@[oi],
            decreases max_r - r,
        {
            if ((mask >> r) & 1u32) != 0u32 {
                let rank_pw = PendingWrite {
                    region_id: dst_region_id,
                    is_async: true,
                    owner_mb: Some(mb_id),
                    atomic_op: None,
                    pre_bar_proxy_fenced: true,
                    async_proxy_ready: true,
                    spec: SharedWriteSpec {
                        site_id,
                        byte_offset: dst_byte_offset.duplicate(),
                        width_bytes: bytes,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                        guards: duplicate_guards(guards),
                        is_cluster: true,
                        dest_rank: Some(LinearExpr::constant(r as i64)),
                    },
                };
                let rank_fp = phase_write_to_fp(&rank_pw);
                emit_shared_async_and_mbar_hazards(site_id, &rank_fp, true, true, st, obligations);
                emit_fp_vs_fps(
                    site_id,
                    SharedHazardKind::DataRace,
                    &rank_fp,
                    &st.phase_reads,
                    false,
                    obligations,
                );
                emit_fp_vs_writes(
                    site_id,
                    SharedHazardKind::WriteDisjoint,
                    &rank_fp,
                    true,
                    &st.phase_writes,
                    false,
                    false,
                    obligations,
                );
                push_phase_write_unique(&mut may_writes, dup_phase_write(&rank_pw));
                push_phase_write_unique(&mut must_writes, dup_phase_write(&rank_pw));
                new_phase_writes.push(rank_pw);
            }
            r = r + 1;
        }
    } else {
        let cur_pw = PendingWrite {
            region_id: dst_region_id,
            is_async: true,
            owner_mb: Some(mb_id),
            atomic_op: None,
            pre_bar_proxy_fenced: true,
            async_proxy_ready: true,
            spec: SharedWriteSpec {
                site_id,
                byte_offset: dst_byte_offset.duplicate(),
                width_bytes: bytes,
                swizzle: SwizzleKind::Linear,
                swizzle_row: None,
                guards: duplicate_guards(guards),
                is_cluster,
                dest_rank: dup_opt_linear_expr(dest_rank),
            },
        };
        let cur_fp = phase_write_to_fp(&cur_pw);
        emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, true, st, obligations);
        emit_fp_vs_fps(
            site_id,
            SharedHazardKind::DataRace,
            &cur_fp,
            &st.phase_reads,
            false,
            obligations,
        );
        emit_fp_vs_writes(
            site_id,
            SharedHazardKind::WriteDisjoint,
            &cur_fp,
            true,
            &st.phase_writes,
            false,
            false,
            obligations,
        );
        push_phase_write_unique(&mut may_writes, dup_phase_write(&cur_pw));
        push_phase_write_unique(&mut must_writes, dup_phase_write(&cur_pw));
        new_phase_writes.push(cur_pw);
    }
    let next_sub = st.mbs[mi].submitted_tx_bytes + bytes;
    let mut src_bufs = vec_u32_dup(&st.mbs[mi].src_bufs);
    vec_u32_push_unique(&mut src_bufs, src_buf_id);
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: st.mbs[mi].parity,
            expected_arrivals: st.mbs[mi].expected_arrivals,
            submitted_arrivals: st.mbs[mi].submitted_arrivals,
            expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
            submitted_tx_bytes: next_sub,
            src_bufs,
            may_writes,
            must_writes,
        },
    );
    let mut pwi: usize = 0;
    while pwi < new_phase_writes.len()
        invariant
            0 <= pwi <= new_phase_writes@.len(),
        decreases new_phase_writes@.len() - pwi,
    {
        push_phase_write_unique(&mut st.phase_writes, dup_phase_write(&new_phase_writes[pwi]));
        pwi = pwi + 1;
    }
    st.wgmma_fenced = false;
    Ok(())
}

fn check_tma_store_inst(
    site_id: u32,
    span: &TmaGlobalSpan,
    src_region_id: u32,
    src_byte_offset: &LinearExpr,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    if !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::TmaRequiresElectOne,
                site_id,
            },
        );
    }
    let ri = match find_shared_region(&launch.shared_regions, src_region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    if !has_region_write(&st.completed_writes, src_region_id) {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::SharedMemoryUninitializedRead,
                site_id,
            },
        );
    }
    let proxy_writers = collect_proxy_ready_write_specs(&st.completed_writes, src_region_id);
    if proxy_writers.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MissingAsyncProxyFence,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let (dst_buf_id, bytes, align_bytes) = match span {
        TmaGlobalSpan::Linear { buf_id, coords, width_elems, addr_width, transfer_bytes } => {
            let bi = match find_buffer(&launch.buffers, *buf_id) {
                Some(i) => i,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownBufferParam,
                            site_id,
                        },
                    );
                },
            };
            let expected_bytes = (*width_elems as u64).checked_mul(
                launch.buffers[bi].elem_bytes as u64,
            );
            let width_matches = match expected_bytes {
                Some(eb) => eb == (*transfer_bytes as u64),
                None => false,
            };
            if *transfer_bytes == 0 || *transfer_bytes % 16 != 0 || !width_matches {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id,
                    },
                );
            }
            check_global_access_inst(
                site_id,
                *buf_id,
                true,
                coords,
                *width_elems,
                *addr_width,
                CacheHint::None,
                None,
                &None,
                false,
                true,
                false,
                GlobalStoreMode::Unicast,
                false,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
            (*buf_id, *transfer_bytes, 16u32)
        },
        TmaGlobalSpan::TensorMap { map_id, coords } => {
            let ti = match find_tensor_map(&launch.tensor_maps, *map_id) {
                Some(i) => i,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownTensorMap,
                            site_id,
                        },
                    );
                },
            };
            let tm = &launch.tensor_maps[ti];
            if coords.len() != tm.dims.len() || tm.box_dims.len() != tm.dims.len()
                || tm.elem_strides.len() != tm.dims.len() {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id,
                    },
                );
            }
            let bi = match find_buffer(&launch.buffers, tm.buf_id) {
                Some(i) => i,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::UnknownBufferParam,
                            site_id,
                        },
                    );
                },
            };
            if !launch.buffers[bi].writable {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::ReadOnlyBufferWrite,
                        site_id,
                    },
                );
            }
            if launch.buffers[bi].null_slot_protected {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::MissingNullSlotExpression,
                        site_id,
                    },
                );
            }
            let sw_align = match tma_swizzle_align_bytes(tm.swizzle) {
                Some(a) => a,
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::InvalidTmaDescriptor,
                            site_id,
                        },
                    );
                },
            };
            // PTX ISA 8.7 semantics: `TmaLoad` checks `GlobalInBounds` when `!tm.oob_zero_fill`
            // to prevent OOB `nan_request_zero_fma` `NaN` injection into shared memory, whereas
            // `TmaStore` relies on unconditional `CUtensorMap` per-axis hardware `[0, globalDim)`
            // predication/clipping (mirrored in `sim/tma.rs`), paired with `Domain::Functional`
            // (`coverage.rs`) output-completeness verification.
            let cp_active = is_async_src_in_flight(st, tm.buf_id);
            let bulk_active = is_bulk_dst_in_flight(st, tm.buf_id);
            emit_global_disjoint(
                site_id,
                tm.buf_id,
                true,
                &tm.dims,
                coords,
                &tm.box_dims,
                &tm.elem_strides,
                guards,
                cp_active,
                bulk_active,
                false,
                true,
                None,
                st.cross_rank_phase,
                false,
                gbox,
                obligations,
            )?;
            (tm.buf_id, tm.tile_bytes, sw_align)
        },
    };
    obligations.push(
        ArithObligation::TmaAligned {
            site_id,
            expr: src_byte_offset.duplicate(),
            align_bytes,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id: src_region_id,
            byte_offset: src_byte_offset.duplicate(),
            width_bytes: bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedReadInitialized {
            site_id,
            region_id: src_region_id,
            byte_offset: src_byte_offset.duplicate(),
            width_bytes: bytes,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            addr_lanes: None,
            guards: duplicate_guards(guards),
            writers: proxy_writers,
        },
    );
    let cur_fp = SharedFootprint {
        site_id,
        region_id: src_region_id,
        byte_offset: src_byte_offset.duplicate(),
        width_bytes: bytes,
        swizzle: SwizzleKind::Linear,
        swizzle_row: None,
        guards: duplicate_guards(guards),
        is_cluster: false,
        atomic_op: None,
    };
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, false, st, obligations);
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        true,
        &st.phase_writes,
        false,
        true,
        obligations,
    );
    push_fp_unique(&mut st.open_bulk, cur_fp);
    vec_u32_push_unique(&mut st.open_bulk_bufs, dst_buf_id);
    Ok(())
}

fn check_cp_async_wait_group_inst(site_id: u32, max_pending: u32, st: &mut AbstractState) -> (res:
    Result<(), Violation>) {
    let keep = max_pending as usize;
    if st.cp_fifo.len() > keep {
        if st.in_elect_one && st.elect_outer_cp_active {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::ElectOneLeaksCpAsync,
                    site_id,
                },
            );
        }
        let pop_count = st.cp_fifo.len() - keep;
        let mut p: usize = 0;
        while p < pop_count
            invariant
                0 <= p <= pop_count,
                pop_count <= st.cp_fifo@.len(),
            decreases pop_count - p,
        {
            let mut w: usize = 0;
            while w < st.cp_fifo[p].may_writes.len()
                invariant
                    p < pop_count,
                    pop_count <= st.cp_fifo@.len(),
                    0 <= w <= st.cp_fifo@[p as int].may_writes@.len(),
                decreases st.cp_fifo@[p as int].may_writes@.len() - w,
            {
                let fp = phase_write_to_fp(&st.cp_fifo[p].may_writes[w]);
                push_fp_unique(&mut st.unbarriered_waits, fp);
                w = w + 1;
            }
            merge_phase_writes(&mut st.waited_writes, &st.cp_fifo[p].must_writes);
            p = p + 1;
        }
        let mut remaining: Vec<CpGroup> = Vec::new();
        let mut k: usize = pop_count;
        while k < st.cp_fifo.len()
            invariant
                pop_count <= k <= st.cp_fifo@.len(),
            decreases st.cp_fifo@.len() - k,
        {
            remaining.push(dup_cp_group(&st.cp_fifo[k]));
            k = k + 1;
        }
        st.cp_fifo = remaining;
    }
    Ok(())
}

fn check_bulk_wait_group_inst(
    site_id: u32,
    max_pending: u32,
    read_only: bool,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    let keep = max_pending as usize;
    if st.bulk_fifo.len() <= keep {
        return Ok(());
    }
    let pop_count = st.bulk_fifo.len() - keep;
    let mut p: usize = 0;
    while p < pop_count
        invariant
            0 <= p <= pop_count,
            pop_count <= st.bulk_fifo@.len(),
        decreases pop_count - p,
    {
        if st.in_elect_one {
            match &st.elect_guard {
                Some(eg) => {
                    if !eg.structural_eq(&st.bulk_fifo[p].issuer_guard) {
                        return Err(
                            Violation {
                                domain: CheckDomain::Sync,
                                kind: ViolationKind::BulkGroupIssuerMismatch,
                                site_id,
                            },
                        );
                    }
                },
                None => {
                    return Err(
                        Violation {
                            domain: CheckDomain::Sync,
                            kind: ViolationKind::BulkGroupIssuerMismatch,
                            site_id,
                        },
                    );
                },
            }
        } else if !st.in_uniform_ctx {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::BulkGroupIssuerMismatch,
                    site_id,
                },
            );
        }
        merge_fps(&mut st.unbarriered_waits, &st.bulk_fifo[p].may_reads);
        p = p + 1;
    }
    let mut remaining: Vec<BulkGroup> = Vec::new();
    if read_only {
        let mut r: usize = 0;
        while r < pop_count
            invariant
                0 <= r <= pop_count,
                pop_count <= st.bulk_fifo@.len(),
            decreases pop_count - r,
        {
            remaining.push(
                BulkGroup {
                    issuer_guard: st.bulk_fifo[r].issuer_guard.duplicate(),
                    dst_bufs: vec_u32_dup(&st.bulk_fifo[r].dst_bufs),
                    may_reads: Vec::new(),
                    read_only_waited: true,
                },
            );
            r = r + 1;
        }
    }
    let mut k: usize = pop_count;
    while k < st.bulk_fifo.len()
        invariant
            pop_count <= k <= st.bulk_fifo@.len(),
        decreases st.bulk_fifo@.len() - k,
    {
        remaining.push(dup_bulk_group(&st.bulk_fifo[k]));
        k = k + 1;
    }
    st.bulk_fifo = remaining;
    Ok(())
}

fn check_mbarrier_try_wait_inst(
    site_id: u32,
    mb_id: u32,
    parity: ParityMode,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    let mi = match find_mbarrier(&st.mbs, mb_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUninitialized,
                    site_id,
                },
            );
        },
    };
    // Reverse-pressure `ToggleInverted` wait on `empty_mb` inside a warpgroup role branch:
    // phase 0 is immediately ready when waiting on inverted initial parity 1; subsequent passes
    // rely on balanced consumer releases verified at the enclosing warpgroup-partition `If`.
    if matches!(parity, ParityMode::ToggleInverted) {
        if !st.in_wg_role_branch {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierParityMismatch,
                    site_id,
                },
            );
        }
        if launch.cluster_ctas > 1 && !st.mbs[mi].fenced {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierMissingInitFence,
                    site_id,
                },
            );
        }
        if st.mbs[mi].expected_arrivals == 0 || st.mbs[mi].submitted_arrivals != 0
            || st.mbs[mi].expected_tx_bytes != 0 || st.mbs[mi].submitted_tx_bytes != 0 {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUnbalancedOnExit,
                    site_id,
                },
            );
        }
        let mb_src_bufs = vec_u32_dup(&st.mbs[mi].src_bufs);
        let mb_may = dup_phase_writes(&st.mbs[mi].may_writes);
        let mb_must = dup_phase_writes(&st.mbs[mi].must_writes);
        st.mbs.set(
            mi,
            MbarrierState {
                mb_id: st.mbs[mi].mb_id,
                fenced: st.mbs[mi].fenced,
                parity: MbarrierParityState::Toggled,
                expected_arrivals: st.mbs[mi].expected_arrivals,
                submitted_arrivals: 0,
                expected_tx_bytes: 0,
                submitted_tx_bytes: 0,
                src_bufs: mb_src_bufs,
                may_writes: mb_may,
                must_writes: mb_must,
            },
        );
        vec_u32_push_unique(&mut st.wg_loop_waited_rev_mbs, mb_id);
        return Ok(());
    }
    let (active_p, waited_p, next_parity) = match (parity, st.mbs[mi].parity) {
        (ParityMode::Fixed(p), MbarrierParityState::Exact(cur_p)) => {
            if p != cur_p || p > 1 {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierParityMismatch,
                        site_id,
                    },
                );
            }
            (cur_p, p, MbarrierParityState::Exact(1 - p))
        },
        (ParityMode::Fixed(_), MbarrierParityState::Toggled) => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierParityMismatch,
                    site_id,
                },
            );
        },
        (ParityMode::Toggle | ParityMode::ToggleInverted, _) => (
            0u8,
            0u8,
            MbarrierParityState::Toggled,
        ),
    };
    let pub_idx = if st.mbs[mi].submitted_arrivals == 0 && st.mbs[mi].expected_tx_bytes == 0
        && st.mbs[mi].submitted_tx_bytes == 0 && (matches!(parity, ParityMode::Toggle)
        || !vec_u32_has(&st.consumed_mb_ids, mb_id)) {
        find_mbarrier(&st.published_mbs, mb_id)
    } else {
        None
    };
    let (src_fenced, src_exp_arr, src_sub_arr, src_exp_tx, src_sub_tx) = match pub_idx {
        Some(pi) => (
            st.published_mbs[pi].fenced,
            st.published_mbs[pi].expected_arrivals,
            st.published_mbs[pi].submitted_arrivals,
            st.published_mbs[pi].expected_tx_bytes,
            st.published_mbs[pi].submitted_tx_bytes,
        ),
        None => (
            st.mbs[mi].fenced,
            st.mbs[mi].expected_arrivals,
            st.mbs[mi].submitted_arrivals,
            st.mbs[mi].expected_tx_bytes,
            st.mbs[mi].submitted_tx_bytes,
        ),
    };
    if launch.cluster_ctas > 1 && !src_fenced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMissingInitFence,
                site_id,
            },
        );
    }
    if src_exp_arr == 0 || src_sub_arr != src_exp_arr {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    if src_exp_tx != src_sub_tx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesMismatch,
                site_id,
            },
        );
    }
    let epoch = MbarrierEpoch {
        mb_id,
        initialized: true,
        fenced: if launch.cluster_ctas > 1 {
            src_fenced
        } else {
            true
        },
        active_parity: active_p,
        waited_parity: waited_p,
        expected_arrivals: src_exp_arr,
        submitted_arrivals: src_sub_arr,
        expected_tx_bytes: src_exp_tx,
        submitted_tx_bytes: src_sub_tx,
    };
    if !check_mbarrier_epoch_progress(&epoch) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    let mut retired_may = dup_phase_writes(&st.mbs[mi].may_writes);
    let mut retired_must = dup_phase_writes(&st.mbs[mi].must_writes);
    let mut from_published_channel = false;
    if let Some(pi) = pub_idx {
        merge_phase_writes(&mut retired_may, &st.published_mbs[pi].may_writes);
        merge_phase_writes(&mut retired_must, &st.published_mbs[pi].must_writes);
        vec_u32_push_unique(&mut st.consumed_mb_ids, mb_id);
        from_published_channel = true;
    }
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: next_parity,
            expected_arrivals: st.mbs[mi].expected_arrivals,
            submitted_arrivals: 0,
            expected_tx_bytes: 0,
            submitted_tx_bytes: 0,
            src_bufs: Vec::new(),
            may_writes: Vec::new(),
            must_writes: Vec::new(),
        },
    );
    clear_mbarrier_phase_writes(&mut st.phase_writes, mb_id);
    if st.in_uniform_ctx || (from_published_channel && st.in_warpgroup_uniform_ctx) {
        promote_waited_on_barrier(&mut st.completed_writes, &retired_must);
    } else {
        let mut wi: usize = 0;
        while wi < retired_may.len()
            invariant
                0 <= wi <= retired_may@.len(),
            decreases retired_may@.len() - wi,
        {
            push_fp_unique(&mut st.unbarriered_waits, phase_write_to_fp(&retired_may[wi]));
            wi = wi + 1;
        }
        merge_phase_writes(&mut st.waited_writes, &retired_must);
    }
    st.wgmma_fenced = false;
    Ok(())
}

fn check_mbarrier_init_inst(
    site_id: u32,
    mb_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    span_bytes: u32,
    expected_arrivals: u32,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    if !st.in_warp_uniform_ctx && !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
                site_id,
            },
        );
    }
    if expected_arrivals == 0 || expected_arrivals > launch.block_threads {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    let ri = match find_shared_region(&launch.shared_regions, region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    let smem_limit = launch.shared_regions[ri].size_bytes;
    if let Some(mi) = find_mbarrier(&st.mbs, mb_id) {
        if st.mbs[mi].submitted_arrivals != 0 || st.mbs[mi].expected_tx_bytes != 0
            || st.mbs[mi].submitted_tx_bytes != 0 || !st.mbs[mi].may_writes.is_empty()
            || !st.mbs[mi].src_bufs.is_empty() {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUnbalancedOnExit,
                    site_id,
                },
            );
        }
    }
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes: span_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    let slot_fp = SharedFootprint {
        site_id,
        region_id,
        byte_offset: byte_offset.duplicate(),
        width_bytes: span_bytes,
        swizzle: SwizzleKind::Linear,
        swizzle_row: None,
        guards: duplicate_guards(guards),
        is_cluster: false,
        atomic_op: None,
    };
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::MbarrierOverlap,
        &slot_fp,
        &st.phase_reads,
        false,
        obligations,
    );
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::MbarrierOverlap,
        &slot_fp,
        false,
        &st.phase_writes,
        false,
        true,
        obligations,
    );
    emit_shared_async_and_mbar_hazards(site_id, &slot_fp, true, true, st, obligations);
    push_fp_unique(&mut st.mbarrier_slots, slot_fp);
    let fresh = MbarrierState {
        mb_id,
        fenced: false,
        parity: MbarrierParityState::Exact(0),
        expected_arrivals,
        submitted_arrivals: 0,
        expected_tx_bytes: 0,
        submitted_tx_bytes: 0,
        src_bufs: Vec::new(),
        may_writes: Vec::new(),
        must_writes: Vec::new(),
    };
    match find_mbarrier(&st.mbs, mb_id) {
        Some(mi) => st.mbs.set(mi, fresh),
        None => st.mbs.push(fresh),
    }
    Ok(())
}

fn check_mbarrier_init_fence_inst(st: &mut AbstractState) {
    let mut mi: usize = 0;
    while mi < st.mbs.len()
        invariant
            0 <= mi <= st.mbs@.len(),
        decreases st.mbs@.len() - mi,
    {
        let src_bufs = vec_u32_dup(&st.mbs[mi].src_bufs);
        let may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
        let must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
        st.mbs.set(
            mi,
            MbarrierState {
                mb_id: st.mbs[mi].mb_id,
                fenced: true,
                parity: st.mbs[mi].parity,
                expected_arrivals: st.mbs[mi].expected_arrivals,
                submitted_arrivals: st.mbs[mi].submitted_arrivals,
                expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
                submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
                src_bufs,
                may_writes,
                must_writes,
            },
        );
        mi = mi + 1;
    }
}

fn check_mbarrier_arrive_expect_tx_inst(
    site_id: u32,
    mb_id: u32,
    tx_bytes: u32,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    if !st.in_warp_uniform_ctx && !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
                site_id,
            },
        );
    }
    let act = match st.active_threads {
        Some(a) if a > 0 => a,
        _ => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierMutationInDivergentBranch,
                    site_id,
                },
            );
        },
    };
    let mi = match find_mbarrier(&st.mbs, mb_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUninitialized,
                    site_id,
                },
            );
        },
    };
    if launch.cluster_ctas > 1 && !st.mbs[mi].fenced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMissingInitFence,
                site_id,
            },
        );
    }
    let next_arr_u64: u64 = (st.mbs[mi].submitted_arrivals as u64) + (act as u64);
    if next_arr_u64 > (st.mbs[mi].expected_arrivals as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    let next_arr: u32 = next_arr_u64 as u32;
    let tx_delta_u64 = match (tx_bytes as u64).checked_mul(act as u64) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierTxBytesOverflow,
                    site_id,
                },
            );
        },
    };
    if tx_delta_u64 > (u32::MAX as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    let tx_delta: u32 = tx_delta_u64 as u32;
    if st.mbs[mi].expected_tx_bytes > u32::MAX - tx_delta {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    let next_exp = st.mbs[mi].expected_tx_bytes + tx_delta;
    let src_bufs = vec_u32_dup(&st.mbs[mi].src_bufs);
    let may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
    let must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: st.mbs[mi].parity,
            expected_arrivals: st.mbs[mi].expected_arrivals,
            submitted_arrivals: next_arr,
            expected_tx_bytes: next_exp,
            submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
            src_bufs,
            may_writes,
            must_writes,
        },
    );
    Ok(())
}

fn check_mbarrier_arrive_inst(
    site_id: u32,
    mb_id: u32,
    count: u32,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    if count == 0 || (!st.in_warp_uniform_ctx && !st.in_elect_one) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
                site_id,
            },
        );
    }
    if st.in_wg_role_branch && (!st.open_wgmma_reads.is_empty() || !st.wgmma_fifo.is_empty()) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierArriveBeforeWgmmaWait,
                site_id,
            },
        );
    }
    let act = match st.active_threads {
        Some(a) if a > 0 => a,
        _ => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierMutationInDivergentBranch,
                    site_id,
                },
            );
        },
    };
    let mi = match find_mbarrier(&st.mbs, mb_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUninitialized,
                    site_id,
                },
            );
        },
    };
    if launch.cluster_ctas > 1 && !st.mbs[mi].fenced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMissingInitFence,
                site_id,
            },
        );
    }
    let delta_u64 = match (count as u64).checked_mul(act as u64) {
        Some(v) => v,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MbarrierUnbalancedOnExit,
                    site_id,
                },
            );
        },
    };
    if delta_u64 > (u32::MAX as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    let next_arr_u64: u64 = (st.mbs[mi].submitted_arrivals as u64) + delta_u64;
    if next_arr_u64 > (st.mbs[mi].expected_arrivals as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierUnbalancedOnExit,
                site_id,
            },
        );
    }
    let next_arr: u32 = next_arr_u64 as u32;
    let src_bufs = vec_u32_dup(&st.mbs[mi].src_bufs);
    let may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
    let must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: st.mbs[mi].parity,
            expected_arrivals: st.mbs[mi].expected_arrivals,
            submitted_arrivals: next_arr,
            expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
            submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
            src_bufs,
            may_writes,
            must_writes,
        },
    );
    Ok(())
}

fn check_named_bar_inst(
    site_id: u32,
    bar_id: u32,
    thread_count: u32,
    is_sync: bool,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    if !st.in_warp_uniform_ctx || (thread_count % 128 == 0 && !st.in_warpgroup_uniform_ctx) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BarrierDivergence,
                site_id,
            },
        );
    }
    if bar_id == 0 || bar_id >= 16 || thread_count == 0 || thread_count > launch.block_threads
        || thread_count % 32 != 0 {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::InvalidNamedBarrier,
                site_id,
            },
        );
    }
    let act = match st.active_threads {
        Some(a) => a,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::BarrierDivergence,
                    site_id,
                },
            );
        },
    };
    let mut parts: Vec<u32> = Vec::new();
    parts.push(act);
    if !check_named_barrier_partition(
        bar_id,
        launch.block_threads,
        thread_count,
        &parts,
        st.in_warp_uniform_ctx,
    ) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::InvalidNamedBarrier,
                site_id,
            },
        );
    }
    if is_sync {
        st.wgmma_fenced = false;
        // Partial-CTA named barriers synchronize only their participating subset and MUST NOT
        // clear CTA-wide `phase_reads`/`phase_writes` needed to catch cross-warpgroup races.
        if st.in_uniform_ctx && thread_count == launch.block_threads {
            st.phase_reads.clear();
            st.unbarriered_waits.clear();
            clear_sync_phase_writes(&mut st.phase_writes);
            promote_waited_on_barrier(&mut st.completed_writes, &st.waited_writes);
            st.waited_writes.clear();
        }
    }
    Ok(())
}

fn check_setmaxnreg_inst(
    site_id: u32,
    regs: u32,
    is_inc: bool,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    let regs_too_low = regs < 24;
    if !target_supports_setmaxnreg(launch.target_sm) || launch.block_threads < 128
        || launch.block_threads % 128 != 0 || regs_too_low || regs > 256 || regs % 8 != 0 {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::InvalidSetMaxNReg,
                site_id,
            },
        );
    }
    if !st.in_warpgroup_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BarrierDivergence,
                site_id,
            },
        );
    }
    if let Some(prev_inc) = st.wg_reg_action {
        if prev_inc != is_inc {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::InvalidSetMaxNReg,
                    site_id,
                },
            );
        }
    }
    st.wg_reg_action = Some(is_inc);
    Ok(())
}

fn check_wgmma_smem_operand(
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ri = match find_shared_region(&launch.shared_regions, region_id) {
        Some(i) => i,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownSharedRegion,
                    site_id,
                },
            );
        },
    };
    if !has_region_write(&st.completed_writes, region_id) {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::SharedMemoryUninitializedRead,
                site_id,
            },
        );
    }
    let proxy_writers = collect_proxy_ready_write_specs(&st.completed_writes, region_id);
    if proxy_writers.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MissingAsyncProxyFence,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    obligations.push(
        ArithObligation::SharedInBounds {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            smem_limit,
            guards: duplicate_guards(guards),
        },
    );
    obligations.push(
        ArithObligation::SharedReadInitialized {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            addr_lanes: None,
            guards: duplicate_guards(guards),
            writers: proxy_writers,
        },
    );
    let cur_fp = SharedFootprint {
        site_id,
        region_id,
        byte_offset: byte_offset.duplicate(),
        width_bytes,
        swizzle,
        swizzle_row: dup_opt_linear_expr(swizzle_row),
        guards: duplicate_guards(guards),
        is_cluster: false,
        atomic_op: None,
    };
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, true, false, st, obligations);
    emit_fp_vs_writes(
        site_id,
        SharedHazardKind::DataRace,
        &cur_fp,
        false,
        &st.phase_writes,
        false,
        false,
        obligations,
    );
    push_fp_unique(&mut st.open_wgmma_reads, cur_fp);
    Ok(())
}

fn check_wgmma_mma_async_inst(
    site_id: u32,
    kind: WgmmaKind,
    acc_dtype: DType,
    op_a: &WgmmaOperandA,
    b_region_id: u32,
    b_byte_offset: &LinearExpr,
    b_width_bytes: u32,
    b_swizzle: SwizzleKind,
    b_swizzle_row: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    if !target_supports_wgmma(launch.target_sm) {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::WgmmaRequiresSm90a,
                site_id,
            },
        );
    }
    if launch.block_threads < 128 || launch.block_threads % 128 != 0 {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::InvalidBlockThreads,
                site_id,
            },
        );
    }
    if !st.in_warpgroup_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BarrierDivergence,
                site_id,
            },
        );
    }
    if !kind.is_valid_shape() || !kind.acc_dtype_valid(acc_dtype) {
        return Err(
            Violation {
                domain: CheckDomain::Numerics,
                kind: ViolationKind::InvalidMmaAccumulatorDtype,
                site_id,
            },
        );
    }
    if !st.wgmma_fenced {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::WgmmaMissingFence,
                site_id,
            },
        );
    }
    if let WgmmaOperandA::Shared { region_id, byte_offset, width_bytes, swizzle, swizzle_row } =
        op_a {
        check_wgmma_smem_operand(
            site_id,
            *region_id,
            byte_offset,
            *width_bytes,
            *swizzle,
            swizzle_row,
            launch,
            guards,
            st,
            obligations,
        )?;
    }
    check_wgmma_smem_operand(
        site_id,
        b_region_id,
        b_byte_offset,
        b_width_bytes,
        b_swizzle,
        b_swizzle_row,
        launch,
        guards,
        st,
        obligations,
    )?;
    Ok(())
}

fn check_wgmma_commit_group_inst(
    site_id: u32,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    if !target_supports_wgmma(launch.target_sm) {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::WgmmaRequiresSm90a,
                site_id,
            },
        );
    }
    if !st.in_warpgroup_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BarrierDivergence,
                site_id,
            },
        );
    }
    if !st.open_wgmma_reads.is_empty() {
        let grp = dup_fps(&st.open_wgmma_reads);
        st.open_wgmma_reads.clear();
        st.wgmma_fifo.push(grp);
    }
    Ok(())
}

fn check_wgmma_wait_group_inst(
    site_id: u32,
    max_pending: u32,
    launch: &LaunchContract,
    st: &mut AbstractState,
) -> (res: Result<(), Violation>) {
    if !target_supports_wgmma(launch.target_sm) {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::WgmmaRequiresSm90a,
                site_id,
            },
        );
    }
    if !st.in_warpgroup_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BarrierDivergence,
                site_id,
            },
        );
    }
    let keep: usize = max_pending as usize;
    if st.wgmma_fifo.len() > keep {
        let drop_cnt = st.wgmma_fifo.len() - keep;
        let mut kept: Vec<Vec<SharedFootprint>> = Vec::new();
        let mut i: usize = drop_cnt;
        while i < st.wgmma_fifo.len()
            invariant
                drop_cnt <= i <= st.wgmma_fifo@.len(),
            decreases st.wgmma_fifo@.len() - i,
        {
            kept.push(dup_fps(&st.wgmma_fifo[i]));
            i = i + 1;
        }
        st.wgmma_fifo = kept;
    }
    st.wgmma_fenced = false;
    Ok(())
}

fn check_bulk_commit_inst(site_id: u32, st: &mut AbstractState) -> (res: Result<(), Violation>) {
    if !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::TmaRequiresElectOne,
                site_id,
            },
        );
    }
    if !st.open_bulk.is_empty() {
        let issuer = match &st.elect_guard {
            Some(g) => g.duplicate(),
            None => {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BulkGroupIssuerMismatch,
                        site_id,
                    },
                );
            },
        };
        let grp = BulkGroup {
            issuer_guard: issuer,
            dst_bufs: vec_u32_dup(&st.open_bulk_bufs),
            may_reads: dup_fps(&st.open_bulk),
            read_only_waited: false,
        };
        st.open_bulk.clear();
        st.open_bulk_bufs.clear();
        st.bulk_fifo.push(grp);
    }
    Ok(())
}

fn check_barrier_inst(site_id: u32, is_cluster_wait: bool, st: &mut AbstractState) -> (res: Result<
    (),
    Violation,
>) {
    if !st.in_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::BarrierDivergence,
                site_id,
            },
        );
    }
    st.phase_reads.clear();
    st.unbarriered_waits.clear();
    if is_cluster_wait {
        clear_cluster_barrier_phase_writes(&mut st.phase_writes, &st.mbs);
    } else {
        clear_sync_phase_writes(&mut st.phase_writes);
    }
    promote_waited_on_barrier(&mut st.completed_writes, &st.waited_writes);
    st.waited_writes.clear();
    st.wgmma_fenced = false;
    st.pending_post_cta_sync = false;
    st.cta_dirty_since_barsync = false;
    Ok(())
}

fn check_cross_rank_arrive_inst(
    site_id: u32,
    channel_id: u32,
    kind: CrossRankSyncKind,
    cta_coord: &LinearExpr,
    scope: AtomicScope,
    is_release: bool,
    epoch_step: u32,
    active_lanes: &Option<LinearExpr>,
    lane_var_id: Option<u32>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ci = match find_sync_channel_contract(&launch.sync_channels, channel_id) {
        Some(idx) => idx,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownBufferParam,
                    site_id,
                },
            );
        },
    };
    let ch_decl = launch.sync_channels[ci];
    if st.in_flight_remote_puts {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::UnflushedAsyncRemoteWrite,
                site_id,
            },
        );
    }
    if launch.block_threads > 1 && st.cta_dirty_since_barsync {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierMissingPreCtaSync,
                site_id,
            },
        );
    }
    if !matches!(scope, AtomicScope::Sys) || !is_release {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankSyncRequiresSysReleaseAcquire,
                site_id,
            },
        );
    }
    if !st.in_world_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierDivergence,
                site_id,
            },
        );
    }
    let lanes_match_world = match (
        &launch.world_size,
        &st.in_warp_parallel_world_lanes,
        active_lanes,
        lane_var_id,
    ) {
        (Some(ws), Some((ctx_vid, ctx_l)), Some(al), Some(inst_vid)) => {
            *ctx_vid == inst_vid && ws.structural_eq(ctx_l) && ws.structural_eq(al)
        },
        _ => false,
    };
    match kind {
        CrossRankSyncKind::WarpParallelMailbox => {
            if !lanes_match_world || ch_decl.uses_multicast {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierDivergence,
                        site_id,
                    },
                );
            }
        },
        CrossRankSyncKind::ElectedMulticastCounter => {
            if !matches!(launch.target_sm,TargetArch::Sm90a) {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::MultimemRequiresSm90a,
                        site_id,
                    },
                );
            }
            if !st.in_elect_one || !ch_decl.uses_multicast {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierDivergence,
                        site_id,
                    },
                );
            }
        },
    }
    let ch_buf_id: u32 = SYNC_CHANNEL_BUF_ID_TAG | channel_id;
    // Emit `0 <= cta_coord < max_ctas` bounds proof for the sync channel arrays.
    let mut dims_1d: Vec<LinearExpr> = Vec::new();
    dims_1d.push(LinearExpr::constant(ch_decl.max_ctas as i64));
    let mut coords_1d: Vec<LinearExpr> = Vec::new();
    coords_1d.push(cta_coord.duplicate());
    let (box_dims, elem_strides) = build_slice_box(1, 1);
    obligations.push(
        ArithObligation::GlobalInBounds {
            site_id,
            buf_id: ch_buf_id,
            dims: dims_1d,
            coords: coords_1d,
            box_dims,
            elem_strides,
            guards: duplicate_guards(guards),
        },
    );
    match find_sync_channel_state(&st.sync_channels, channel_id) {
        Some(si) => {
            let prev = st.sync_channels[si].duplicate();
            if !cta_coord.structural_eq(&prev.cta_coord) {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierDivergence,
                        site_id,
                    },
                );
            }
            if epoch_step <= prev.max_waited_epoch_step || prev.arrived_epoch_step
                != prev.max_waited_epoch_step {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankEpochAlias,
                        site_id,
                    },
                );
            }
            st.sync_channels.set(
                si,
                SyncChannelState {
                    channel_id,
                    cta_coord: prev.cta_coord,
                    max_waited_epoch_step: prev.max_waited_epoch_step,
                    arrived_epoch_step: epoch_step,
                    committed_epoch_step: prev.committed_epoch_step,
                    arrived_kind: kind,
                    arrived_scope: scope,
                    arrived_is_release: is_release,
                    arrived_lanes_match_world: lanes_match_world,
                    arrived_in_elect_one: st.in_elect_one,
                    arrived_lane_var_id: lane_var_id,
                },
            );
        },
        None => {
            if epoch_step == 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankEpochAlias,
                        site_id,
                    },
                );
            }
            // Prove CTA-injectivity `(ctaid != ctaid_g2) ==> cta_coord != cta_coord_g2` so
            // distinct CTAs on a rank can never collide on the same sync channel slot.

            let mut disj_dims: Vec<LinearExpr> = Vec::new();
            disj_dims.push(LinearExpr::constant(ch_decl.max_ctas as i64));
            let mut disj_c1: Vec<LinearExpr> = Vec::new();
            disj_c1.push(cta_coord.duplicate());
            let mut disj_c2: Vec<LinearExpr> = Vec::new();
            disj_c2.push(cta_coord.duplicate());
            let (disj_b1, disj_s1) = build_slice_box(1, 1);
            let (disj_b2, disj_s2) = build_slice_box(1, 1);
            obligations.push(
                ArithObligation::GlobalAccessDisjoint {
                    site_id,
                    buf_id: ch_buf_id,
                    dims: disj_dims,
                    coords: disj_c1,
                    box_dims: disj_b1,
                    elem_strides: disj_s1,
                    guards: duplicate_guards(guards),
                    other_site_id: site_id,
                    other_coords: disj_c2,
                    other_box_dims: disj_b2,
                    other_elem_strides: disj_s2,
                    other_guards: duplicate_guards(guards),
                    is_waw: true,
                    require_distinct_threads: false,
                    require_distinct_ctas: true,
                    broadcast_rank_axis: false,
                    other_broadcast_rank_axis: false,
                    atomic_same_addr_scope: None,
                },
            );
            st.sync_channels.push(
                SyncChannelState {
                    channel_id,
                    cta_coord: cta_coord.duplicate(),
                    max_waited_epoch_step: 0,
                    arrived_epoch_step: epoch_step,
                    committed_epoch_step: 0,
                    arrived_kind: kind,
                    arrived_scope: scope,
                    arrived_is_release: is_release,
                    arrived_lanes_match_world: lanes_match_world,
                    arrived_in_elect_one: st.in_elect_one,
                    arrived_lane_var_id: lane_var_id,
                },
            );
        },
    }
    Ok(())
}

fn check_cross_rank_wait_inst(
    site_id: u32,
    channel_id: u32,
    kind: CrossRankSyncKind,
    cta_coord: &LinearExpr,
    scope: AtomicScope,
    is_acquire: bool,
    epoch_step: u32,
    active_lanes: &Option<LinearExpr>,
    lane_var_id: Option<u32>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ci = match find_sync_channel_contract(&launch.sync_channels, channel_id) {
        Some(idx) => idx,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownBufferParam,
                    site_id,
                },
            );
        },
    };
    let ch_decl = launch.sync_channels[ci];
    if !matches!(scope, AtomicScope::Sys) || !is_acquire {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankSyncRequiresSysReleaseAcquire,
                site_id,
            },
        );
    }
    if !st.in_world_uniform_ctx {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierDivergence,
                site_id,
            },
        );
    }
    let si = match find_sync_channel_state(&st.sync_channels, channel_id) {
        Some(idx) => idx,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::CrossRankEpochAlias,
                    site_id,
                },
            );
        },
    };
    let prev = st.sync_channels[si].duplicate();
    if !cta_coord.structural_eq(&prev.cta_coord) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierDivergence,
                site_id,
            },
        );
    }
    let lanes_match_world = match (
        &launch.world_size,
        &st.in_warp_parallel_world_lanes,
        active_lanes,
        lane_var_id,
    ) {
        (Some(ws), Some((ctx_vid, ctx_l)), Some(al), Some(inst_vid)) => {
            *ctx_vid == inst_vid && prev.arrived_lane_var_id == Some(inst_vid) && ws.structural_eq(
                ctx_l,
            ) && ws.structural_eq(al)
        },
        _ => false,
    };
    let ep = CrossRankBarrierEpoch {
        kind,
        target_sm: launch.target_sm,
        world_uniform: st.in_world_uniform_ctx,
        scope: prev.arrived_scope.min_scope(scope),
        is_release: prev.arrived_is_release,
        is_acquire,
        prev_epoch_step: prev.max_waited_epoch_step,
        arrived_step: prev.arrived_epoch_step,
        waited_step: epoch_step,
        lanes_match_world: prev.arrived_lanes_match_world && lanes_match_world,
        in_elect_one: prev.arrived_in_elect_one && st.in_elect_one,
        uses_multicast_channel: ch_decl.uses_multicast,
    };
    let kind_matches =
        matches!(
        (prev.arrived_kind, kind),
        (CrossRankSyncKind::WarpParallelMailbox, CrossRankSyncKind::WarpParallelMailbox)
            | (
                CrossRankSyncKind::ElectedMulticastCounter,
                CrossRankSyncKind::ElectedMulticastCounter,
            )
    );
    if !kind_matches || !check_cross_rank_barrier_progress(&ep) {
        let viol_kind = if epoch_step <= prev.max_waited_epoch_step || prev.arrived_epoch_step
            != epoch_step {
            ViolationKind::CrossRankEpochAlias
        } else {
            ViolationKind::CrossRankBarrierDivergence
        };
        return Err(Violation { domain: CheckDomain::Sync, kind: viol_kind, site_id });
    }
    let ch_buf_id: u32 = SYNC_CHANNEL_BUF_ID_TAG | channel_id;
    let mut dims_1d: Vec<LinearExpr> = Vec::new();
    dims_1d.push(LinearExpr::constant(ch_decl.max_ctas as i64));
    let mut coords_1d: Vec<LinearExpr> = Vec::new();
    coords_1d.push(cta_coord.duplicate());
    let (box_dims, elem_strides) = build_slice_box(1, 1);
    obligations.push(
        ArithObligation::GlobalInBounds {
            site_id,
            buf_id: ch_buf_id,
            dims: dims_1d,
            coords: coords_1d,
            box_dims,
            elem_strides,
            guards: duplicate_guards(guards),
        },
    );
    if matches!(kind, CrossRankSyncKind::WarpParallelMailbox) {
        if let (Some(ws), Some(lane_vid)) = (&launch.world_size, lane_var_id) {
            let mut w_dims: Vec<LinearExpr> = Vec::new();
            w_dims.push(ws.duplicate());
            let mut l_coords: Vec<LinearExpr> = Vec::new();
            l_coords.push(LinearExpr::single_var(lane_vid, VarScope::ThreadLocal));
            let (lb, ls) = build_slice_box(1, 1);
            obligations.push(
                ArithObligation::GlobalInBounds {
                    site_id,
                    buf_id: ch_buf_id,
                    dims: w_dims,
                    coords: l_coords,
                    box_dims: lb,
                    elem_strides: ls,
                    guards: duplicate_guards(guards),
                },
            );
        }
    }
    st.sync_channels.set(si, SyncChannelState { max_waited_epoch_step: epoch_step, ..prev });
    st.cross_rank_entry_synced = true;
    st.pending_cross_rank_access = false;
    if launch.block_threads > 1 {
        st.pending_post_cta_sync = true;
    }
    if st.cross_rank_phase < u32::MAX {
        st.cross_rank_phase = st.cross_rank_phase + 1;
    }
    Ok(())
}

fn check_step_epoch_commit_inst(
    site_id: u32,
    channel_id: u32,
    cta_coord: &LinearExpr,
    epoch_step: u32,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ci = match find_sync_channel_contract(&launch.sync_channels, channel_id) {
        Some(idx) => idx,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownBufferParam,
                    site_id,
                },
            );
        },
    };
    let ch_decl = launch.sync_channels[ci];
    if !st.in_world_uniform_ctx || (!st.in_elect_one && !st.in_uniform_ctx) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierDivergence,
                site_id,
            },
        );
    }
    let si = match find_sync_channel_state(&st.sync_channels, channel_id) {
        Some(idx) => idx,
        None => {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::MissingOrMismatchedEpochCommit,
                    site_id,
                },
            );
        },
    };
    let prev = st.sync_channels[si].duplicate();
    if !cta_coord.structural_eq(&prev.cta_coord) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CrossRankBarrierDivergence,
                site_id,
            },
        );
    }
    if epoch_step == 0 || epoch_step != prev.max_waited_epoch_step {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MissingOrMismatchedEpochCommit,
                site_id,
            },
        );
    }
    let ch_buf_id: u32 = SYNC_CHANNEL_BUF_ID_TAG | channel_id;
    let mut dims_1d: Vec<LinearExpr> = Vec::new();
    dims_1d.push(LinearExpr::constant(ch_decl.max_ctas as i64));
    let mut coords_1d: Vec<LinearExpr> = Vec::new();
    coords_1d.push(cta_coord.duplicate());
    let (box_dims, elem_strides) = build_slice_box(1, 1);
    obligations.push(
        ArithObligation::GlobalInBounds {
            site_id,
            buf_id: ch_buf_id,
            dims: dims_1d,
            coords: coords_1d,
            box_dims,
            elem_strides,
            guards: duplicate_guards(guards),
        },
    );
    st.sync_channels.set(si, SyncChannelState { committed_epoch_step: epoch_step, ..prev });
    Ok(())
}

fn check_mma_sync_inst(
    site_id: u32,
    kind: MmaKind,
    membermask: u32,
    active_lanes_mask: u32,
    acc_dtype: DType,
    sfa_row_expr: &LinearExpr,
    sfb_col_expr: &LinearExpr,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (!kind.requires_sm120a() || (final(obligations)@.len() == old(
            obligations,
        )@.len() + 1 && match final(obligations)@[old(obligations)@.len() as int] {
            ArithObligation::MmaScaleMapping {
                site_id: s,
                kind: k,
                sfa_row_expr: a,
                sfb_col_expr: b,
                guards: g,
            } => s == site_id && k == kind && linear_expr_eq(a, *sfa_row_expr) && linear_expr_eq(
                b,
                *sfb_col_expr,
            ) && guards_eq(g@, guards@),
            _ => false,
        }))),
{
    if kind.needs_sm120a() && !matches!(launch.target_sm, TargetArch::Sm120a) {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::BlockScaledMmaRequiresSm120a,
                site_id,
            },
        );
    }
    check_mma_collective(kind, membermask, active_lanes_mask, acc_dtype, site_id)?;
    if kind.needs_sm120a() {
        obligations.push(
            ArithObligation::MmaScaleMapping {
                site_id,
                kind,
                sfa_row_expr: sfa_row_expr.duplicate(),
                sfb_col_expr: sfb_col_expr.duplicate(),
                guards: duplicate_guards(guards),
            },
        );
    }
    Ok(())
}

spec fn is_memory_transfer_inst(inst: &CoreInst) -> bool {
    matches!(
        inst,
        CoreInst::GlobalLoad { .. }
            | CoreInst::GlobalStore { .. }
            | CoreInst::SharedLoad { .. }
            | CoreInst::SharedStore { .. }
            | CoreInst::StMatrix { .. }
            | CoreInst::SharedAtomic { .. }
            | CoreInst::ClusterStoreAsync { .. }
            | CoreInst::CpAsync { .. }
            | CoreInst::CpAsyncCommit
            | CoreInst::CpAsyncWaitGroup { .. }
            | CoreInst::TmaLoad { .. }
            | CoreInst::TmaStore { .. }
            | CoreInst::BulkCommit
            | CoreInst::BulkWaitGroup { .. }
    )
}

fn check_memory_transfer_inst(
    site_id: u32,
    inst: &CoreInst,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    requires
        !old(st).terminated,
        is_memory_transfer_inst(inst),
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && inst_emits_exact_payloads(
            site_id,
            inst,
            launch,
            guards@,
            old(obligations)@,
            final(obligations)@,
        )),
{
    match inst {
        CoreInst::GlobalLoad {
            buf_id,
            coords,
            width_elems,
            addr_width,
            cache_hint,
            is_multimem_reduce,
            is_cross_rank,
        } => {
            check_global_access_inst(
                site_id,
                *buf_id,
                false,
                coords,
                *width_elems,
                *addr_width,
                *cache_hint,
                None,
                &None,
                false,
                false,
                *is_multimem_reduce,
                GlobalStoreMode::Unicast,
                *is_cross_rank,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
            st.wgmma_fenced = false;
        },
        CoreInst::GlobalStore {
            buf_id,
            coords,
            width_elems,
            addr_width,
            atomic,
            slot_expr,
            store_mode,
            is_cross_rank,
        } => {
            check_global_access_inst(
                site_id,
                *buf_id,
                true,
                coords,
                *width_elems,
                *addr_width,
                CacheHint::None,
                *atomic,
                slot_expr,
                false,
                false,
                false,
                *store_mode,
                *is_cross_rank,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
        },
        CoreInst::SharedLoad { region_id, byte_offset, width_bytes, swizzle, swizzle_row } => {
            check_shared_load_or_ldmatrix_inst(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                None,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::SharedStore { region_id, byte_offset, width_bytes, swizzle, swizzle_row } => {
            check_shared_store_inst(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::SharedAtomic { region_id, op, byte_offset, width_bytes } => {
            check_shared_atomic_inst(
                site_id,
                *region_id,
                *op,
                byte_offset,
                *width_bytes,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::ClusterStoreAsync {
            region_id,
            mb_id,
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            dest_rank,
        } => {
            check_cluster_store_async_inst(
                site_id,
                *region_id,
                *mb_id,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                dest_rank,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::CpAsync {
            buf_id,
            src_coords,
            width_elems,
            addr_width,
            src_guard,
            dst_region_id,
            dst_byte_offset,
            dst_width_bytes,
            dst_swizzle,
            dst_swizzle_row,
        } => {
            check_cp_async_inst(
                site_id,
                *buf_id,
                src_coords,
                *width_elems,
                *addr_width,
                src_guard,
                *dst_region_id,
                dst_byte_offset,
                *dst_width_bytes,
                *dst_swizzle,
                dst_swizzle_row,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
        },
        CoreInst::CpAsyncCommit => {
            if st.in_elect_one && st.elect_outer_cp_active {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::ElectOneLeaksCpAsync,
                        site_id,
                    },
                );
            }
            if !st.open_cp.may_writes.is_empty() {
                let grp = dup_cp_group(&st.open_cp);
                st.open_cp = empty_cp_group();
                st.cp_fifo.push(grp);
            }
            clear_cp_async_phase_writes(&mut st.phase_writes);
        },
        CoreInst::CpAsyncWaitGroup { max_pending } => {
            check_cp_async_wait_group_inst(site_id, *max_pending, st)?;
        },
        CoreInst::StMatrix {
            region_id,
            byte_offset,
            width_bytes,
            membermask,
            active_lanes_mask,
            swizzle,
            swizzle_row,
            tile_rows,
            row_bytes,
        } => {
            if *membermask != *active_lanes_mask || *membermask != 0xffff_ffffu32 {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CollectiveMaskMismatch,
                        site_id,
                    },
                );
            }
            if check_swizzle_layout(*swizzle, *tile_rows, *row_bytes, site_id).is_err() {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::InvalidSwizzleGeometry,
                        site_id,
                    },
                );
            }
            check_shared_store_inst(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::TmaLoad {
            span,
            dst_region_id,
            dst_byte_offset,
            mb_id,
            is_cluster,
            dest_rank,
            multicast_mask,
        } => {
            check_tma_load_inst(
                site_id,
                span,
                *dst_region_id,
                dst_byte_offset,
                *mb_id,
                *is_cluster,
                dest_rank,
                *multicast_mask,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
        },
        CoreInst::TmaStore { span, src_region_id, src_byte_offset } => {
            check_tma_store_inst(
                site_id,
                span,
                *src_region_id,
                src_byte_offset,
                launch,
                guards,
                st,
                gbox,
                obligations,
            )?;
        },
        CoreInst::BulkCommit => {
            check_bulk_commit_inst(site_id, st)?;
        },
        CoreInst::BulkWaitGroup { max_pending, read_only } => {
            check_bulk_wait_group_inst(site_id, *max_pending, *read_only, st)?;
        },
        _ => {},
    }
    Ok(())
}

fn check_sync_compute_inst(
    site_id: u32,
    inst: &CoreInst,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    requires
        !old(st).terminated,
        !is_memory_transfer_inst(inst),
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && inst_emits_exact_payloads(
            site_id,
            inst,
            launch,
            guards@,
            old(obligations)@,
            final(obligations)@,
        )),
{
    match inst {
        CoreInst::GridDepWait => {
            st.pdl_waited = true;
        },
        CoreInst::ClusterRankCheck { target_rank } => {
            let cluster_ctas = if launch.cluster_ctas == 0 {
                1u32
            } else {
                launch.cluster_ctas
            };
            obligations.push(
                ArithObligation::ClusterRankInBounds {
                    site_id,
                    dest_rank: target_rank.duplicate(),
                    cluster_ctas,
                    guards: duplicate_guards(guards),
                },
            );
        },
        CoreInst::Int32Check { check_expr, signed } => {
            obligations.push(
                ArithObligation::Int32NoOverflow {
                    site_id,
                    expr: check_expr.duplicate(),
                    signed: *signed,
                    guards: duplicate_guards(guards),
                },
            );
        },
        CoreInst::ForbiddenTcgen05 => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::ForbiddenTcgen05OnSm120,
                    site_id,
                },
            );
        },
        CoreInst::ForbiddenSm100aTma => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::ForbiddenSm100aTmaOnSm120,
                    site_id,
                },
            );
        },
        CoreInst::ForbiddenDynamicAlloca => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::ForbiddenDynamicAlloca,
                    site_id,
                },
            );
        },
        CoreInst::ForbiddenGenericPointer => {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::GenericPointerAmbiguity,
                    site_id,
                },
            );
        },
        CoreInst::FenceProxyAsyncShared => {
            if st.in_uniform_ctx || st.in_warpgroup_uniform_ctx {
                mark_completed_proxy_ready(&mut st.completed_writes);
                mark_pre_bar_proxy_fenced(&mut st.phase_writes);
                mark_pre_bar_proxy_fenced(&mut st.waited_writes);
            } else if st.in_elect_one {
                mark_completed_proxy_ready(&mut st.completed_writes);
            }
        },
        CoreInst::FenceProxyAlias => {
            if !st.in_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierDivergence,
                        site_id,
                    },
                );
            }
            if st.pending_post_cta_sync {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierMissingPostCtaSync,
                        site_id,
                    },
                );
            }
            if launch.block_threads > 1 && st.cta_dirty_since_barsync {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierMissingPreCtaSync,
                        site_id,
                    },
                );
            }
            st.dirty_unicast_bufs.clear();
            if !st.pending_cross_rank_access {
                st.dirty_multicast_bufs.clear();
            }
        },
        CoreInst::RemotePutWait => {
            if !st.in_world_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CrossRankBarrierDivergence,
                        site_id,
                    },
                );
            }
            st.in_flight_remote_puts = false;
        },
        CoreInst::AuxTableLoad { table_id, index, len } => {
            let mut dims_1d: Vec<LinearExpr> = Vec::new();
            dims_1d.push(len.duplicate());
            let mut coords_1d: Vec<LinearExpr> = Vec::new();
            coords_1d.push(index.duplicate());
            let (box_dims, elem_strides) = build_slice_box(1, 1);
            obligations.push(
                ArithObligation::GlobalInBounds {
                    site_id,
                    buf_id: *table_id,
                    dims: dims_1d,
                    coords: coords_1d,
                    box_dims,
                    elem_strides,
                    guards: duplicate_guards(guards),
                },
            );
        },
        CoreInst::CrossRankArrive {
            channel_id,
            sync_kind,
            cta_coord,
            scope,
            is_release,
            epoch_step,
            active_lanes,
            lane_var_id,
        } => {
            check_cross_rank_arrive_inst(
                site_id,
                *channel_id,
                *sync_kind,
                cta_coord,
                *scope,
                *is_release,
                *epoch_step,
                active_lanes,
                *lane_var_id,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::CrossRankWait {
            channel_id,
            sync_kind,
            cta_coord,
            scope,
            is_acquire,
            epoch_step,
            active_lanes,
            lane_var_id,
        } => {
            check_cross_rank_wait_inst(
                site_id,
                *channel_id,
                *sync_kind,
                cta_coord,
                *scope,
                *is_acquire,
                *epoch_step,
                active_lanes,
                *lane_var_id,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::StepEpochCommit { channel_id, cta_coord, epoch_step } => {
            check_step_epoch_commit_inst(
                site_id,
                *channel_id,
                cta_coord,
                *epoch_step,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::BarSync => {
            check_barrier_inst(site_id, false, st)?;
        },
        CoreInst::NamedBarSync { bar_id, thread_count } => {
            check_named_bar_inst(site_id, *bar_id, *thread_count, true, launch, st)?;
        },
        CoreInst::NamedBarArrive { bar_id, thread_count } => {
            check_named_bar_inst(site_id, *bar_id, *thread_count, false, launch, st)?;
        },
        CoreInst::SetMaxNReg { regs, is_inc } => {
            check_setmaxnreg_inst(site_id, *regs, *is_inc, launch, st)?;
        },
        CoreInst::ClusterBarrierWait => {
            check_barrier_inst(site_id, true, st)?;
        },
        CoreInst::ClusterBarrierArrive => {
            if !st.in_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BarrierDivergence,
                        site_id,
                    },
                );
            }
        },
        CoreInst::MbarrierInit { mb_id, region_id, byte_offset, span_bytes, expected_arrivals } => {
            check_mbarrier_init_inst(
                site_id,
                *mb_id,
                *region_id,
                byte_offset,
                *span_bytes,
                *expected_arrivals,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::MbarrierInitFence => {
            check_mbarrier_init_fence_inst(st);
        },
        CoreInst::MbarrierArrive { mb_id, count } => {
            check_mbarrier_arrive_inst(site_id, *mb_id, *count, launch, st)?;
        },
        CoreInst::MbarrierArriveExpectTx { mb_id, tx_bytes } => {
            check_mbarrier_arrive_expect_tx_inst(site_id, *mb_id, *tx_bytes, launch, st)?;
        },
        CoreInst::MbarrierTryWait { mb_id, parity } => {
            check_mbarrier_try_wait_inst(site_id, *mb_id, *parity, launch, st)?;
        },
        CoreInst::ShflSync { membermask, active_lanes_mask, subwarp_width } => {
            if check_shfl_collective(
                *membermask,
                *active_lanes_mask,
                *subwarp_width,
                site_id,
            ).is_err() {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::ShuffleMaskMismatch,
                        site_id,
                    },
                );
            }
        },
        CoreInst::LdMatrix {
            region_id,
            byte_offset,
            width_bytes,
            membermask,
            active_lanes_mask,
            swizzle,
            swizzle_row,
            tile_rows,
            row_bytes,
            addr_lanes,
        } => {
            if *membermask != *active_lanes_mask || *membermask != 0xffff_ffffu32 {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::CollectiveMaskMismatch,
                        site_id,
                    },
                );
            }
            if check_swizzle_layout(*swizzle, *tile_rows, *row_bytes, site_id).is_err() {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::InvalidSwizzleGeometry,
                        site_id,
                    },
                );
            }
            check_shared_load_or_ldmatrix_inst(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                Some(*addr_lanes),
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::MmaSync {
            kind,
            membermask,
            active_lanes_mask,
            acc_dtype,
            sfa_row_expr,
            sfb_col_expr,
        } => {
            check_mma_sync_inst(
                site_id,
                *kind,
                *membermask,
                *active_lanes_mask,
                *acc_dtype,
                sfa_row_expr,
                sfb_col_expr,
                launch,
                guards,
                obligations,
            )?;
        },
        CoreInst::WgmmaFence => {
            if !target_supports_wgmma(launch.target_sm) {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::WgmmaRequiresSm90a,
                        site_id,
                    },
                );
            }
            if !st.in_warpgroup_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BarrierDivergence,
                        site_id,
                    },
                );
            }
            st.wgmma_fenced = true;
        },
        CoreInst::WgmmaMmaAsync {
            wgmma_kind,
            acc_dtype,
            op_a,
            b_region_id,
            b_byte_offset,
            b_width_bytes,
            b_swizzle,
            b_swizzle_row,
        } => {
            check_wgmma_mma_async_inst(
                site_id,
                *wgmma_kind,
                *acc_dtype,
                op_a,
                *b_region_id,
                b_byte_offset,
                *b_width_bytes,
                *b_swizzle,
                b_swizzle_row,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::WgmmaCommitGroup => {
            check_wgmma_commit_group_inst(site_id, launch, st)?;
        },
        CoreInst::WgmmaWaitGroup { max_pending } => {
            check_wgmma_wait_group_inst(site_id, *max_pending, launch, st)?;
        },
        CoreInst::Return => {
            if st.in_elect_one {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BarrierDivergence,
                        site_id,
                    },
                );
            }
            check_exit_balance(st, site_id)?;
            if !st.in_uniform_ctx {
                st.divergent_return = true;
            }
            st.terminated = true;
        },
        _ => {},
    }
    Ok(())
}

fn check_inst(
    site_id: u32,
    inst: &CoreInst,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (old(st).terminated || inst_emits_exact_payloads(
            site_id,
            inst,
            launch,
            guards@,
            old(obligations)@,
            final(obligations)@,
        ))),
{
    if st.terminated {
        return Ok(());
    }
    match inst {
        CoreInst::GlobalLoad { .. }
        | CoreInst::GlobalStore { .. }
        | CoreInst::SharedLoad { .. }
        | CoreInst::SharedStore { .. }
        | CoreInst::StMatrix { .. }
        | CoreInst::SharedAtomic { .. }
        | CoreInst::ClusterStoreAsync { .. }
        | CoreInst::CpAsync { .. }
        | CoreInst::CpAsyncCommit
        | CoreInst::CpAsyncWaitGroup { .. }
        | CoreInst::TmaLoad { .. }
        | CoreInst::TmaStore { .. }
        | CoreInst::BulkCommit
        | CoreInst::BulkWaitGroup { .. } => {
            check_memory_transfer_inst(site_id, inst, launch, guards, st, gbox, obligations)
        },
        _ => check_sync_compute_inst(site_id, inst, launch, guards, st, obligations),
    }
}

fn extract_unit_var_const_cmp(cmp: &LinearCmp) -> (res: Option<(u32, VarScope, CmpOp, i64)>) {
    if cmp.lhs.terms.len() == 1 && cmp.lhs.terms[0].coeff == 1 && cmp.lhs.constant == 0
        && cmp.rhs.terms.is_empty() {
        return Some((cmp.lhs.terms[0].var_id, cmp.lhs.terms[0].scope, cmp.op, cmp.rhs.constant));
    }
    if cmp.rhs.terms.len() == 1 && cmp.rhs.terms[0].coeff == 1 && cmp.rhs.constant == 0
        && cmp.lhs.terms.is_empty() {
        let flipped = match cmp.op {
            CmpOp::Eq => CmpOp::Eq,
            CmpOp::Ne => CmpOp::Ne,
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
        };
        return Some((cmp.rhs.terms[0].var_id, cmp.rhs.terms[0].scope, flipped, cmp.lhs.constant));
    }
    None
}

fn partition_active_threads(
    cond: &BranchCond,
    base_active: Option<u32>,
    base_wg_mask: Option<u32>,
    launch: &LaunchContract,
) -> (res: (Option<u32>, Option<u32>, Option<u32>, Option<u32>)) {
    if cond.is_cta_uniform() {
        return (base_active, base_active, base_wg_mask, base_wg_mask);
    }
    if !cond.is_exact_single_linear() || cond.when_true.len() != 1 {
        return (None, None, None, None);
    }
    let (var_id, scope, op, k) = match extract_unit_var_const_cmp(&cond.when_true[0]) {
        Some(v) => v,
        None => return (None, None, None, None),
    };
    if matches!(launch.warpgroup_id_var, Some(v) if v == var_id)
        && matches!(
        scope,
        VarScope::WarpgroupUniform
    ) {
        if let Some(mask) = base_wg_mask {
            if launch.block_threads >= 128 && launch.block_threads % 128 == 0 && (
            launch.block_threads / 128) <= 16 {
                let num_wgs = launch.block_threads / 128;
                let mut then_mask: u32 = 0;
                let mut else_mask: u32 = 0;
                let mut w: u32 = 0;
                while w < num_wgs
                    invariant
                        0 <= w <= num_wgs,
                        num_wgs <= 16,
                    decreases num_wgs - w,
                {
                    let bit = 1u32 << w;
                    if (mask & bit) != 0 {
                        let wi = w as i64;
                        let holds = match op {
                            CmpOp::Eq => wi == k,
                            CmpOp::Ne => wi != k,
                            CmpOp::Lt => wi < k,
                            CmpOp::Le => wi <= k,
                            CmpOp::Gt => wi > k,
                            CmpOp::Ge => wi >= k,
                        };
                        if holds {
                            then_mask = then_mask | bit;
                        } else {
                            else_mask = else_mask | bit;
                        }
                    }
                    w = w + 1;
                }
                if then_mask != 0 && else_mask != 0 {
                    return (
                        wg_mask_threads(then_mask),
                        wg_mask_threads(else_mask),
                        Some(then_mask),
                        Some(else_mask),
                    );
                }
            }
        }
        return (None, None, None, None);
    }
    let full = match base_active {
        Some(a) if a == launch.block_threads => a,
        _ => return (None, None, None, None),
    };
    let (group_size, num_groups) = if matches!(launch.warp_id_var, Some(v) if v == var_id)
        && matches!(
        scope,
        VarScope::WarpUniform
    ) && full >= 32 && full % 32
        == 0 {
        (32u32, full / 32)
    } else {
        return (None, None, None, None);
    };
    if num_groups < 2 {
        return (None, None, None, None);
    }
    let ng = num_groups as i64;
    let (ta, ea) = match op {
        CmpOp::Eq => {
            if 0 <= k && k < ng {
                (Some(group_size), Some(full - group_size))
            } else {
                (None, None)
            }
        },
        CmpOp::Ne => {
            if 0 <= k && k < ng {
                (Some(full - group_size), Some(group_size))
            } else {
                (None, None)
            }
        },
        CmpOp::Lt => {
            if 1 <= k && k < ng {
                match (k as u64).checked_mul(group_size as u64) {
                    Some(t_u64) if t_u64 > 0 && t_u64 < (full as u64) => {
                        let t = t_u64 as u32;
                        (Some(t), Some(full - t))
                    },
                    _ => (None, None),
                }
            } else {
                (None, None)
            }
        },
        CmpOp::Le => {
            if 0 <= k && k < ng - 1 {
                match ((k + 1) as u64).checked_mul(group_size as u64) {
                    Some(t_u64) if t_u64 > 0 && t_u64 < (full as u64) => {
                        let t = t_u64 as u32;
                        (Some(t), Some(full - t))
                    },
                    _ => (None, None),
                }
            } else {
                (None, None)
            }
        },
        CmpOp::Ge => {
            if 1 <= k && k < ng {
                match (k as u64).checked_mul(group_size as u64) {
                    Some(f_u64) if f_u64 > 0 && f_u64 < (full as u64) => {
                        let f = f_u64 as u32;
                        (Some(full - f), Some(f))
                    },
                    _ => (None, None),
                }
            } else {
                (None, None)
            }
        },
        CmpOp::Gt => {
            if 0 <= k && k < ng - 1 {
                match ((k + 1) as u64).checked_mul(group_size as u64) {
                    Some(f_u64) if f_u64 > 0 && f_u64 < (full as u64) => {
                        let f = f_u64 as u32;
                        (Some(full - f), Some(f))
                    },
                    _ => (None, None),
                }
            } else {
                (None, None)
            }
        },
    };
    (ta, ea, None, None)
}

fn make_wg_branch_states(
    cond: &BranchCond,
    base_st: &AbstractState,
    launch: &LaunchContract,
) -> (res: (AbstractState, AbstractState)) {
    let mut then_st = base_st.duplicate();
    let mut else_st = base_st.duplicate();
    then_st.in_world_uniform_ctx = false;
    else_st.in_world_uniform_ctx = false;
    then_st.in_warp_parallel_world_lanes = None;
    else_st.in_warp_parallel_world_lanes = None;
    then_st.in_uniform_ctx = false;
    else_st.in_uniform_ctx = false;
    then_st.in_divergent_if = true;
    else_st.in_divergent_if = true;
    then_st.in_wg_role_branch = true;
    else_st.in_wg_role_branch = true;
    let (then_act, else_act, then_wg_mask, else_wg_mask) = partition_active_threads(
        cond,
        base_st.active_threads,
        base_st.active_wg_mask,
        launch,
    );
    then_st.active_threads = then_act;
    else_st.active_threads = else_act;
    then_st.active_wg_mask = then_wg_mask;
    else_st.active_wg_mask = else_wg_mask;
    (then_st, else_st)
}

/// Detects the canonical SPMD warp-parallel lane guard `0 <= tid < W` (`else_body` empty,
/// `residual_scope == WorldUniform`, `when_true == [tid < W]`) used by `WarpParallelMailbox`
/// cross-rank barriers across `W` NVLink peers.
fn detect_warp_parallel_world_lanes(cond: &BranchCond, launch: &LaunchContract) -> (res: Option<
    (u32, LinearExpr),
>) {
    let ws = match &launch.world_size {
        Some(w) => w,
        None => return None,
    };
    if !matches!(cond.residual_scope, VarScope::WorldUniform) || cond.when_true.len() != 1 {
        return None;
    }
    let cmp = &cond.when_true[0];
    if !matches!(cmp.op, CmpOp::Lt) || cmp.lhs.constant != 0 || cmp.lhs.terms.len() != 1 {
        return None;
    }
    let t = cmp.lhs.terms[0];
    if t.coeff != 1 || !matches!(t.scope, VarScope::ThreadLocal) {
        return None;
    }
    if !cmp.rhs.is_world_uniform() || !cmp.rhs.structural_eq(ws) {
        return None;
    }
    Some((t.var_id, ws.duplicate()))
}

fn collect_newly_published_mbs(seed: &Vec<MbarrierState>, after: &Vec<MbarrierState>) -> (res: Vec<
    MbarrierState,
>) {
    let mut out: Vec<MbarrierState> = Vec::new();
    let mut i: usize = 0;
    while i < after.len()
        invariant
            0 <= i <= after@.len(),
        decreases after@.len() - i,
    {
        let m = &after[i];
        if find_mbarrier(seed, m.mb_id).is_none() {
            push_published_mb_unique(
                &mut out,
                MbarrierState {
                    mb_id: m.mb_id,
                    fenced: m.fenced,
                    parity: m.parity,
                    expected_arrivals: m.expected_arrivals,
                    submitted_arrivals: m.submitted_arrivals,
                    expected_tx_bytes: m.expected_tx_bytes,
                    submitted_tx_bytes: m.submitted_tx_bytes,
                    src_bufs: vec_u32_dup(&m.src_bufs),
                    may_writes: dup_phase_writes(&m.may_writes),
                    must_writes: dup_phase_writes(&m.must_writes),
                },
            );
        }
        i = i + 1;
    }
    out
}

fn collect_newly_published_mb_ids(seed: &Vec<MbarrierState>, after: &Vec<MbarrierState>) -> (res:
    Vec<u32>) {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < after.len()
        invariant
            0 <= i <= after@.len(),
        decreases after@.len() - i,
    {
        let mb_id = after[i].mb_id;
        if find_mbarrier(seed, mb_id).is_none() {
            vec_u32_push_unique(&mut out, mb_id);
        }
        i = i + 1;
    }
    out
}

/// Pass 1 over a flattened warpgroup-partition `If` tree: visits every leaf arm once in `O(N)`
/// time and records the balanced `mbarrier` channels newly published by each leaf.
fn discover_wg_partition_arms(
    stmts: &Vec<CoreStmt>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    base_st: &AbstractState,
    gbox: &Vec<GlobalBoxAccess>,
    fuel: usize,
    out_pub: &mut Vec<Vec<MbarrierState>>,
) -> (res: Result<(), Violation>)
    decreases fuel, 2usize,
{
    if stmts.len() == 1 && base_st.in_warpgroup_uniform_ctx {
        if let CoreStmt::If { site_id, cond, then_body, else_body } = &stmts[0] {
            if cond.is_warpgroup_uniform() && !cond.is_cta_uniform() {
                if fuel == 0 {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::ControlNestingDepthExceeded,
                            site_id: *site_id,
                        },
                    );
                }
                let mut then_guards = duplicate_guards(guards);
                append_guards(&mut then_guards, &cond.when_true);
                let mut else_guards = duplicate_guards(guards);
                append_guards(&mut else_guards, &cond.when_false);
                let (then_st, else_st) = make_wg_branch_states(cond, base_st, launch);
                discover_wg_partition_arms(
                    then_body,
                    launch,
                    &then_guards,
                    &then_st,
                    gbox,
                    fuel - 1,
                    out_pub,
                )?;
                discover_wg_partition_arms(
                    else_body,
                    launch,
                    &else_guards,
                    &else_st,
                    gbox,
                    fuel - 1,
                    out_pub,
                )?;
                return Ok(());
            }
        }
    }
    let mut leaf_guards = duplicate_guards(guards);
    let mut leaf_st = base_st.duplicate();
    let mut leaf_gbox = dup_gbox(gbox);
    let mut leaf_obs: Vec<ArithObligation> = Vec::new();
    let disc_res = check_block(
        stmts,
        launch,
        &mut leaf_guards,
        &mut leaf_st,
        &mut leaf_gbox,
        &mut leaf_obs,
        fuel,
    );
    if disc_res.is_ok() {
        collect_published_mbs(&mut leaf_st);
        out_pub.push(collect_newly_published_mbs(&base_st.published_mbs, &leaf_st.published_mbs));
    } else {
        out_pub.push(Vec::new());
    }
    Ok(())
}

/// Pass 2 over a flattened warpgroup-partition `If` tree: visits every leaf arm once in `O(N)`
/// time, seeding leaf `i` with `union_{j != i} arm_published[j]` so self-consumption is
/// impossible by construction and arbitrary producer/consumer ordering is supported.
fn verify_wg_partition_arms(
    stmts: &Vec<CoreStmt>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    base_st: &AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
    fuel: usize,
    arm_published: &Vec<Vec<MbarrierState>>,
    arm_idx: &mut usize,
    out_states: &mut Vec<AbstractState>,
    out_new_pub: &mut Vec<Vec<u32>>,
    all_exact_linear: &mut bool,
) -> (res: Result<(), Violation>)
    decreases fuel, 2usize,
{
    if stmts.len() == 1 && base_st.in_warpgroup_uniform_ctx {
        if let CoreStmt::If { site_id, cond, then_body, else_body } = &stmts[0] {
            if cond.is_warpgroup_uniform() && !cond.is_cta_uniform() {
                if fuel == 0 {
                    return Err(
                        Violation {
                            domain: CheckDomain::Contract,
                            kind: ViolationKind::ControlNestingDepthExceeded,
                            site_id: *site_id,
                        },
                    );
                }
                *all_exact_linear = *all_exact_linear && cond.is_exact_single_linear();
                let mut then_guards = duplicate_guards(guards);
                append_guards(&mut then_guards, &cond.when_true);
                let mut else_guards = duplicate_guards(guards);
                append_guards(&mut else_guards, &cond.when_false);
                let (then_st, else_st) = make_wg_branch_states(cond, base_st, launch);
                verify_wg_partition_arms(
                    then_body,
                    launch,
                    &then_guards,
                    &then_st,
                    gbox,
                    obligations,
                    fuel - 1,
                    arm_published,
                    arm_idx,
                    out_states,
                    out_new_pub,
                    all_exact_linear,
                )?;
                verify_wg_partition_arms(
                    else_body,
                    launch,
                    &else_guards,
                    &else_st,
                    gbox,
                    obligations,
                    fuel - 1,
                    arm_published,
                    arm_idx,
                    out_states,
                    out_new_pub,
                    all_exact_linear,
                )?;
                return Ok(());
            }
        }
    }
    let my_idx = *arm_idx;
    *arm_idx = my_idx.saturating_add(1);
    let mut leaf_guards = duplicate_guards(guards);
    let mut leaf_st = base_st.duplicate();
    let mut j: usize = 0;
    while j < arm_published.len()
        invariant
            0 <= j <= arm_published@.len(),
        decreases arm_published@.len() - j,
    {
        if j != my_idx {
            merge_published_mbs(&mut leaf_st.published_mbs, &arm_published[j]);
        }
        j = j + 1;
    }
    let seed_mbs = dup_mbs(&leaf_st.published_mbs);
    check_block(stmts, launch, &mut leaf_guards, &mut leaf_st, gbox, obligations, fuel)?;
    collect_published_mbs(&mut leaf_st);
    let new_pub = collect_newly_published_mb_ids(&seed_mbs, &leaf_st.published_mbs);
    out_new_pub.push(new_pub);
    out_states.push(leaf_st);
    Ok(())
}

/// Verifies a top-level warpgroup-partition `If` (and any chained `else if` warpgroup splits)
/// in two linear `O(N)` passes across all `K >= 2` flattened arms.
fn check_top_wg_partition_if(
    site_id: u32,
    cond: &BranchCond,
    then_body: &Vec<CoreStmt>,
    else_body: &Vec<CoreStmt>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
    fuel: usize,
) -> (res: Result<(), Violation>)
    decreases fuel, 3usize,
{
    let base_st = st.duplicate();
    let mut then_guards = duplicate_guards(guards);
    append_guards(&mut then_guards, &cond.when_true);
    let mut else_guards = duplicate_guards(guards);
    append_guards(&mut else_guards, &cond.when_false);
    let (then_st, else_st) = make_wg_branch_states(cond, &base_st, launch);

    // Pass 1: discover per-arm published mbarriers once per leaf arm.
    let mut arm_published: Vec<Vec<MbarrierState>> = Vec::new();
    discover_wg_partition_arms(
        then_body,
        launch,
        &then_guards,
        &then_st,
        gbox,
        fuel,
        &mut arm_published,
    )?;
    discover_wg_partition_arms(
        else_body,
        launch,
        &else_guards,
        &else_st,
        gbox,
        fuel,
        &mut arm_published,
    )?;

    // Pass 2: verify every leaf arm seeded with all sibling arms' published channels.
    let mut arm_states: Vec<AbstractState> = Vec::new();
    let mut arm_new_pub: Vec<Vec<u32>> = Vec::new();
    let mut arm_idx: usize = 0;
    let mut all_exact_linear = cond.is_exact_single_linear();
    verify_wg_partition_arms(
        then_body,
        launch,
        &then_guards,
        &then_st,
        gbox,
        obligations,
        fuel,
        &arm_published,
        &mut arm_idx,
        &mut arm_states,
        &mut arm_new_pub,
        &mut all_exact_linear,
    )?;
    verify_wg_partition_arms(
        else_body,
        launch,
        &else_guards,
        &else_st,
        gbox,
        obligations,
        fuel,
        &arm_published,
        &mut arm_idx,
        &mut arm_states,
        &mut arm_new_pub,
        &mut all_exact_linear,
    )?;

    let mut synced_mb_ids: Vec<u32> = Vec::new();
    let mut satisfied_rev_mbs: Vec<u32> = Vec::new();

    // 1. Every newly published mbarrier in arm `i` must be consumed by at least one arm `j != i`.
    let n_arms = arm_states.len();
    let mut i: usize = 0;
    while i < n_arms && i < arm_new_pub.len()
        invariant
            0 <= i <= n_arms,
            n_arms == arm_states@.len(),
        decreases n_arms - i,
    {
        let mut p: usize = 0;
        while p < arm_new_pub[i].len()
            invariant
                0 <= p <= arm_new_pub@[i as int]@.len(),
                0 <= i < arm_new_pub@.len(),
                n_arms == arm_states@.len(),
            decreases arm_new_pub@[i as int]@.len() - p,
        {
            let mb_id = arm_new_pub[i][p];
            let mut consumed_by_other = false;
            let mut j: usize = 0;
            while j < n_arms
                invariant
                    0 <= j <= n_arms,
                    n_arms == arm_states@.len(),
                decreases n_arms - j,
            {
                if j != i && vec_u32_has(&arm_states[j].consumed_mb_ids, mb_id) {
                    consumed_by_other = true;
                }
                j = j + 1;
            }
            if consumed_by_other {
                vec_u32_push_unique(&mut synced_mb_ids, mb_id);
            } else {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierUnbalancedOnExit,
                        site_id,
                    },
                );
            }
            p = p + 1;
        }
        i = i + 1;
    }

    // 2. Every reverse-pressure `empty_mb` required by arm `i` must match exact summed releases
    //    across all complementary arms `j != i` (works for any producer/consumer ordering).
    let mut ri: usize = 0;
    while ri < n_arms
        invariant
            0 <= ri <= n_arms,
            n_arms == arm_states@.len(),
        decreases n_arms - ri,
    {
        let mut r: usize = 0;
        while r < arm_states[ri].wg_req_rev_mbs.len()
            invariant
                0 <= r <= arm_states@[ri as int].wg_req_rev_mbs@.len(),
                0 <= ri < n_arms,
                n_arms == arm_states@.len(),
            decreases arm_states@[ri as int].wg_req_rev_mbs@.len() - r,
        {
            let rev_mb = arm_states[ri].wg_req_rev_mbs[r];
            let exp_opt = match find_mbarrier(&base_st.mbs, rev_mb) {
                Some(bi) if base_st.mbs[bi].expected_arrivals > 0 => {
                    Some(base_st.mbs[bi].expected_arrivals)
                },
                _ => None,
            };
            let mut total_rel: u64 = 0;
            let mut overflowed = false;
            let mut rj: usize = 0;
            while rj < n_arms
                invariant
                    0 <= rj <= n_arms,
                    n_arms == arm_states@.len(),
                decreases n_arms - rj,
            {
                if rj != ri {
                    if let Some(c) = find_rev_mb_count(
                        &arm_states[rj].wg_loop_rel_rev_mbs,
                        rev_mb,
                    ) {
                        match total_rel.checked_add(c as u64) {
                            Some(s) => {
                                total_rel = s;
                            },
                            None => {
                                overflowed = true;
                            },
                        }
                    }
                }
                rj = rj + 1;
            }
            if !overflowed && matches!(exp_opt, Some(e) if total_rel == (e as u64)) {
                vec_u32_push_unique(&mut satisfied_rev_mbs, rev_mb);
            } else {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierUnbalancedOnExit,
                        site_id,
                    },
                );
            }
            r = r + 1;
        }
        ri = ri + 1;
    }

    // 3. Pairwise cross-branch shared-memory disjointness across all `(i, j)` with `i < j`.
    let mut pi: usize = 0;
    while pi < n_arms
        invariant
            0 <= pi <= n_arms,
            n_arms == arm_states@.len(),
        decreases n_arms - pi,
    {
        let mut pj: usize = pi + 1;
        while pj < n_arms
            invariant
                pi < pj <= n_arms,
                0 <= pi < n_arms,
                n_arms == arm_states@.len(),
            decreases n_arms - pj,
        {
            emit_cross_branch_disjoint(
                &base_st,
                &arm_states[pi],
                &arm_states[pj],
                &synced_mb_ids,
                site_id,
                obligations,
            );
            pj = pj + 1;
        }
        pi = pi + 1;
    }

    // 4. Join all non-terminated arms, preserving divergent-return monotonicity on partial exits.
    let merge_linear = all_exact_linear;
    let mut any_terminated = false;
    let mut any_div_ret = base_st.divergent_return;
    let mut joined_opt: Option<AbstractState> = None;
    let mut ji: usize = 0;
    while ji < n_arms
        invariant
            0 <= ji <= n_arms,
            n_arms == arm_states@.len(),
        decreases n_arms - ji,
    {
        let arm = &arm_states[ji];
        if arm.divergent_return {
            any_div_ret = true;
        }
        if arm.terminated {
            any_terminated = true;
        } else {
            joined_opt =
            match joined_opt {
                None => Some(arm.duplicate()),
                Some(acc) => Some(join_states(&acc, arm, merge_linear)),
            };
        }
        ji = ji + 1;
    }

    match joined_opt {
        None => {
            st.terminated = true;
            st.divergent_return = any_div_ret;
        },
        Some(mut joined) => {
            let final_div_ret = any_div_ret || any_terminated;
            joined.divergent_return = final_div_ret;
            joined.in_world_uniform_ctx = base_st.in_world_uniform_ctx && !final_div_ret;
            joined.in_warp_parallel_world_lanes = dup_opt_lane_world(
                &base_st.in_warp_parallel_world_lanes,
            );
            joined.in_uniform_ctx = base_st.in_uniform_ctx && !final_div_ret;
            joined.in_warpgroup_uniform_ctx = base_st.in_warpgroup_uniform_ctx && !final_div_ret;
            joined.in_warp_uniform_ctx = base_st.in_warp_uniform_ctx && !final_div_ret;
            joined.in_wg_role_branch = base_st.in_wg_role_branch;
            joined.in_divergent_if = base_st.in_divergent_if;
            joined.active_threads = if final_div_ret {
                None
            } else {
                base_st.active_threads
            };
            joined.active_wg_mask = if final_div_ret {
                None
            } else {
                base_st.active_wg_mask
            };
            joined.wg_reg_action = base_st.wg_reg_action;
            let mut rem_req = joined.wg_req_rev_mbs;
            let mut rem_rel = joined.wg_loop_rel_rev_mbs;
            let mut si: usize = 0;
            while si < satisfied_rev_mbs.len()
                invariant
                    0 <= si <= satisfied_rev_mbs@.len(),
                decreases satisfied_rev_mbs@.len() - si,
            {
                let done_id = satisfied_rev_mbs[si];
                rem_req = remove_u32_id(&rem_req, done_id);
                rem_rel = remove_rev_mb_id(&rem_rel, done_id);
                si = si + 1;
            }
            joined.wg_req_rev_mbs = rem_req;
            joined.wg_loop_rel_rev_mbs = rem_rel;
            *st = joined;
        },
    }
    Ok(())
}

fn check_block(
    stmts: &Vec<CoreStmt>,
    launch: &LaunchContract,
    guards: &mut Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
    fuel: usize,
) -> (res: Result<(), Violation>)
    decreases fuel, 1usize,
{
    let mut i: usize = 0;
    while i < stmts.len()
        invariant
            0 <= i <= stmts@.len(),
        decreases stmts@.len() - i,
    {
        check_stmt(&stmts[i], launch, guards, st, gbox, obligations, fuel)?;
        i = i + 1;
    }
    Ok(())
}

fn check_stmt(
    stmt: &CoreStmt,
    launch: &LaunchContract,
    guards: &mut Vec<LinearCmp>,
    st: &mut AbstractState,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
    fuel: usize,
) -> (res: Result<(), Violation>)
    decreases fuel, 0usize,
{
    if st.terminated {
        return Ok(());
    }
    match stmt {
        CoreStmt::Inst { site_id, inst } => {
            check_inst(*site_id, inst, launch, guards, st, gbox, obligations)
        },
        CoreStmt::ElectOne { site_id, guard, body } => {
            if fuel == 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::ControlNestingDepthExceeded,
                        site_id: *site_id,
                    },
                );
            }
            if !st.in_warp_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::ElectOneRequiresUniformContext,
                        site_id: *site_id,
                    },
                );
            }
            obligations.push(
                ArithObligation::ElectOneUnique {
                    site_id: *site_id,
                    guard: guard.duplicate(),
                    guards: duplicate_guards(guards),
                },
            );
            let mut inner_guards = duplicate_guards(guards);
            inner_guards.push(guard.duplicate());
            let outer_cp_active = !st.open_cp.may_writes.is_empty() || !st.cp_fifo.is_empty();
            let mut inner_st = AbstractState {
                pdl_waited: st.pdl_waited,
                terminated: false,
                divergent_return: st.divergent_return,
                in_world_uniform_ctx: st.in_world_uniform_ctx && st.in_uniform_ctx,
                in_uniform_ctx: false,
                in_warpgroup_uniform_ctx: false,
                in_warp_uniform_ctx: false,
                in_wg_role_branch: st.in_wg_role_branch,
                in_warp_parallel_world_lanes: None,
                active_threads: Some(1u32),
                active_wg_mask: None,
                wg_reg_action: st.wg_reg_action,
                in_elect_one: true,
                elect_outer_cp_active: outer_cp_active,
                elect_guard: Some(guard.duplicate()),
                in_divergent_if: st.in_divergent_if,
                open_cp: dup_cp_group(&st.open_cp),
                cp_fifo: dup_cp_fifo(&st.cp_fifo),
                open_bulk: dup_fps(&st.open_bulk),
                open_bulk_bufs: vec_u32_dup(&st.open_bulk_bufs),
                bulk_fifo: dup_bulk_fifo(&st.bulk_fifo),
                wgmma_fenced: st.wgmma_fenced,
                open_wgmma_reads: dup_fps(&st.open_wgmma_reads),
                wgmma_fifo: dup_wgmma_fifo(&st.wgmma_fifo),
                mbs: dup_mbs(&st.mbs),
                published_mbs: dup_mbs(&st.published_mbs),
                consumed_mb_ids: vec_u32_dup(&st.consumed_mb_ids),
                wg_loop_waited_rev_mbs: vec_u32_dup(&st.wg_loop_waited_rev_mbs),
                wg_loop_rel_rev_mbs: dup_u32_pairs(&st.wg_loop_rel_rev_mbs),
                wg_req_rev_mbs: vec_u32_dup(&st.wg_req_rev_mbs),
                mbarrier_slots: dup_fps(&st.mbarrier_slots),
                phase_reads: dup_fps(&st.phase_reads),
                unbarriered_waits: dup_fps(&st.unbarriered_waits),
                phase_writes: dup_phase_writes(&st.phase_writes),
                waited_writes: dup_phase_writes(&st.waited_writes),
                completed_writes: dup_phase_writes(&st.completed_writes),
                sync_channels: dup_sync_channels(&st.sync_channels),
                cross_rank_phase: st.cross_rank_phase,
                cross_rank_entry_synced: st.cross_rank_entry_synced,
                pending_cross_rank_access: st.pending_cross_rank_access,
                pending_post_cta_sync: st.pending_post_cta_sync,
                cta_dirty_since_barsync: st.cta_dirty_since_barsync,
                in_flight_remote_puts: st.in_flight_remote_puts,
                dirty_multicast_bufs: vec_u32_dup(&st.dirty_multicast_bufs),
                dirty_unicast_bufs: vec_u32_dup(&st.dirty_unicast_bufs),
            };
            check_block(
                body,
                launch,
                &mut inner_guards,
                &mut inner_st,
                gbox,
                obligations,
                fuel - 1,
            )?;
            if inner_st.terminated {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BarrierDivergence,
                        site_id: *site_id,
                    },
                );
            }
            if !cp_group_eq(&inner_st.open_cp, &st.open_cp) || !cp_fifo_eq(
                &inner_st.cp_fifo,
                &st.cp_fifo,
            ) {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::ElectOneLeaksCpAsync,
                        site_id: *site_id,
                    },
                );
            }
            if !inner_st.open_bulk.is_empty() {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BulkAsyncUnbalancedOnExit,
                        site_id: *site_id,
                    },
                );
            }
            st.bulk_fifo = inner_st.bulk_fifo;
            st.mbs = inner_st.mbs;
            st.published_mbs = inner_st.published_mbs;
            st.consumed_mb_ids = inner_st.consumed_mb_ids;
            st.wg_loop_waited_rev_mbs = inner_st.wg_loop_waited_rev_mbs;
            st.wg_loop_rel_rev_mbs = inner_st.wg_loop_rel_rev_mbs;
            st.wg_req_rev_mbs = inner_st.wg_req_rev_mbs;
            st.mbarrier_slots = inner_st.mbarrier_slots;
            st.phase_reads = inner_st.phase_reads;
            st.unbarriered_waits = inner_st.unbarriered_waits;
            st.phase_writes = inner_st.phase_writes;
            st.wgmma_fenced = inner_st.wgmma_fenced;
            st.sync_channels = inner_st.sync_channels;
            st.cross_rank_phase = inner_st.cross_rank_phase;
            st.cross_rank_entry_synced = inner_st.cross_rank_entry_synced;
            st.pending_cross_rank_access = inner_st.pending_cross_rank_access;
            st.pending_post_cta_sync = inner_st.pending_post_cta_sync;
            st.cta_dirty_since_barsync = inner_st.cta_dirty_since_barsync;
            st.in_flight_remote_puts = inner_st.in_flight_remote_puts;
            st.dirty_multicast_bufs = inner_st.dirty_multicast_bufs;
            st.dirty_unicast_bufs = inner_st.dirty_unicast_bufs;
            merge_phase_writes(&mut st.waited_writes, &inner_st.waited_writes);
            Ok(())
        },
        CoreStmt::If { site_id, cond, then_body, else_body } => {
            if fuel == 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::ControlNestingDepthExceeded,
                        site_id: *site_id,
                    },
                );
            }
            let cond_world_uniform = cond.is_world_uniform();
            let cond_uniform = cond.is_cta_uniform();
            let cond_wg_uniform = cond.is_warpgroup_uniform();
            let cond_warp_uniform = cond.is_warp_uniform();
            let is_wg_partition = cond_wg_uniform && !cond_uniform && st.in_warpgroup_uniform_ctx;
            if is_wg_partition && !st.in_wg_role_branch {
                return check_top_wg_partition_if(
                    *site_id,
                    cond,
                    then_body,
                    else_body,
                    launch,
                    guards,
                    st,
                    gbox,
                    obligations,
                    fuel - 1,
                );
            }
            let base_st = st.duplicate();
            let warp_parallel_lanes = if base_st.in_uniform_ctx && base_st.in_world_uniform_ctx
                && else_body.is_empty() {
                detect_warp_parallel_world_lanes(cond, launch)
            } else {
                None
            };

            let mut then_guards = duplicate_guards(guards);
            append_guards(&mut then_guards, &cond.when_true);
            let mut else_guards = duplicate_guards(guards);
            append_guards(&mut else_guards, &cond.when_false);

            let mut then_st = st.duplicate();
            let mut else_st = st.duplicate();
            if !cond_world_uniform {
                if let Some((lane_vid, lanes)) = &warp_parallel_lanes {
                    then_st.in_world_uniform_ctx = true;
                    then_st.in_warp_parallel_world_lanes = Some((*lane_vid, lanes.duplicate()));
                } else {
                    then_st.in_world_uniform_ctx = false;
                    then_st.in_warp_parallel_world_lanes = None;
                }
                else_st.in_world_uniform_ctx = false;
                else_st.in_warp_parallel_world_lanes = None;
            }
            if !cond_uniform {
                then_st.in_uniform_ctx = false;
                else_st.in_uniform_ctx = false;
                then_st.in_divergent_if = true;
                else_st.in_divergent_if = true;
            }
            if !cond_wg_uniform {
                then_st.in_warpgroup_uniform_ctx = false;
                else_st.in_warpgroup_uniform_ctx = false;
            }
            if !cond_warp_uniform {
                then_st.in_warp_uniform_ctx = false;
                else_st.in_warp_uniform_ctx = false;
            }
            if is_wg_partition {
                then_st.in_wg_role_branch = true;
                else_st.in_wg_role_branch = true;
            }
            let (then_act, else_act, then_wg_mask, else_wg_mask) = partition_active_threads(
                cond,
                base_st.active_threads,
                base_st.active_wg_mask,
                launch,
            );
            then_st.active_threads = then_act;
            else_st.active_threads = else_act;
            then_st.active_wg_mask = then_wg_mask;
            else_st.active_wg_mask = else_wg_mask;
            let synced_mb_ids: Vec<u32> = Vec::new();
            check_block(
                then_body,
                launch,
                &mut then_guards,
                &mut then_st,
                gbox,
                obligations,
                fuel - 1,
            )?;
            if is_wg_partition {
                collect_published_mbs(&mut then_st);
            }
            check_block(
                else_body,
                launch,
                &mut else_guards,
                &mut else_st,
                gbox,
                obligations,
                fuel - 1,
            )?;
            if is_wg_partition {
                collect_published_mbs(&mut else_st);
            }
            if !cond_uniform {
                emit_cross_branch_disjoint(
                    &base_st,
                    &then_st,
                    &else_st,
                    &synced_mb_ids,
                    *site_id,
                    obligations,
                );
            }
            if then_st.terminated && else_st.terminated {
                st.terminated = true;
                st.divergent_return = base_st.divergent_return || then_st.divergent_return
                    || else_st.divergent_return;
            } else if then_st.terminated && !else_st.terminated {
                let any_div_ret = base_st.divergent_return || then_st.divergent_return
                    || else_st.divergent_return || !cond_uniform;
                let kept_act = if else_st.divergent_return {
                    None
                } else {
                    else_st.active_threads
                };
                *st = else_st;
                st.divergent_return = any_div_ret;
                st.in_world_uniform_ctx = base_st.in_world_uniform_ctx && cond_world_uniform
                    && !any_div_ret;
                st.in_warp_parallel_world_lanes = None;
                st.in_uniform_ctx = base_st.in_uniform_ctx && cond_uniform && !any_div_ret;
                st.in_warpgroup_uniform_ctx = base_st.in_warpgroup_uniform_ctx && cond_wg_uniform;
                st.in_warp_uniform_ctx = base_st.in_warp_uniform_ctx && cond_warp_uniform;
                st.in_wg_role_branch = base_st.in_wg_role_branch;
                st.in_divergent_if = base_st.in_divergent_if;
                st.active_threads = kept_act;
                append_guards(guards, &cond.when_false);
            } else if !then_st.terminated && else_st.terminated {
                let any_div_ret = base_st.divergent_return || then_st.divergent_return
                    || else_st.divergent_return || !cond_uniform;
                let kept_act = if then_st.divergent_return {
                    None
                } else {
                    then_st.active_threads
                };
                *st = then_st;
                st.divergent_return = any_div_ret;
                st.in_world_uniform_ctx = base_st.in_world_uniform_ctx && cond_world_uniform
                    && !any_div_ret;
                st.in_warp_parallel_world_lanes = None;
                st.in_uniform_ctx = base_st.in_uniform_ctx && cond_uniform && !any_div_ret;
                st.in_warpgroup_uniform_ctx = base_st.in_warpgroup_uniform_ctx && cond_wg_uniform;
                st.in_warp_uniform_ctx = base_st.in_warp_uniform_ctx && cond_warp_uniform;
                st.in_wg_role_branch = base_st.in_wg_role_branch;
                st.in_divergent_if = base_st.in_divergent_if;
                st.active_threads = kept_act;
                append_guards(guards, &cond.when_true);
            } else {
                let merge_linear = cond.is_exact_single_linear();
                let mut joined = join_states(&then_st, &else_st, merge_linear);
                if warp_parallel_lanes.is_some() && else_body.is_empty() && !then_st.terminated {
                    joined.sync_channels = dup_sync_channels(&then_st.sync_channels);
                    joined.cross_rank_phase = then_st.cross_rank_phase;
                    joined.cross_rank_entry_synced = then_st.cross_rank_entry_synced;
                    joined.pending_cross_rank_access = then_st.pending_cross_rank_access;
                    joined.pending_post_cta_sync = then_st.pending_post_cta_sync;
                    joined.in_flight_remote_puts = then_st.in_flight_remote_puts;
                    joined.dirty_multicast_bufs = vec_u32_dup(&then_st.dirty_multicast_bufs);
                    joined.dirty_unicast_bufs = vec_u32_dup(&then_st.dirty_unicast_bufs);
                }
                joined.in_world_uniform_ctx = base_st.in_world_uniform_ctx
                    && !joined.divergent_return;
                joined.in_warp_parallel_world_lanes = dup_opt_lane_world(
                    &base_st.in_warp_parallel_world_lanes,
                );
                joined.in_uniform_ctx = base_st.in_uniform_ctx && !joined.divergent_return;
                joined.in_warpgroup_uniform_ctx = base_st.in_warpgroup_uniform_ctx
                    && !joined.divergent_return;
                joined.in_warp_uniform_ctx = base_st.in_warp_uniform_ctx
                    && !joined.divergent_return;
                joined.in_wg_role_branch = base_st.in_wg_role_branch;
                joined.in_divergent_if = base_st.in_divergent_if;
                joined.active_threads = if joined.divergent_return {
                    None
                } else {
                    base_st.active_threads
                };
                joined.active_wg_mask = if joined.divergent_return {
                    None
                } else {
                    base_st.active_wg_mask
                };
                joined.wg_reg_action = base_st.wg_reg_action;
                if is_wg_partition {
                    joined.wg_loop_rel_rev_mbs = sum_rev_mb_counts(
                        &then_st.wg_loop_rel_rev_mbs,
                        &else_st.wg_loop_rel_rev_mbs,
                    );
                }
                *st = joined;
            }
            Ok(())
        },
        CoreStmt::Loop { site_id, loop_kind, cond, bound, body } => {
            if fuel == 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::ControlNestingDepthExceeded,
                        site_id: *site_id,
                    },
                );
            }
            check_loop_termination(*site_id, *loop_kind, bound, guards, obligations)?;
            let cond_world_uniform = cond.is_world_uniform() && match bound {
                Some(b) => matches!(b.iv_scope, VarScope::WorldUniform)
                    && b.bound.is_world_uniform() && b.init.is_world_uniform(),
                None => false,
            };
            let cond_uniform = cond.is_cta_uniform();
            let cond_wg_uniform = cond.is_warpgroup_uniform();
            let cond_warp_uniform = cond.is_warp_uniform();
            let pre_st = st.duplicate();

            // Bounded discovery passes (1 for non-pipelined/2-stage loops, up to `D <= 8` for
            // `D`-deep `cp.async` / `mbarrier` rings) propagate guard-partitioned shifted
            // footprints to a syntactic fixed point before the single obligation-emitting pass.
            let ring_depth = if pre_st.cp_fifo.len() >= pre_st.wgmma_fifo.len() {
                pre_st.cp_fifo.len()
            } else {
                pre_st.wgmma_fifo.len()
            };
            let k_passes: usize = match ring_depth {
                0 => 1usize,
                1..=8 => ring_depth,
                _ => 8usize,
            };
            let pre_entry = match bound {
                Some(b) => shift_inflight_state(&pre_st, b, true, *site_id)?,
                None => pre_st.duplicate(),
            };
            let mut inv_st = pre_entry.duplicate();
            let mut pass: usize = 0;
            while pass < k_passes
                invariant
                    fuel > 0,
                    0 <= pass <= k_passes,
                decreases k_passes - pass,
            {
                let mut body_guards_d = duplicate_guards(guards);
                match loop_kind {
                    GeneralLoopKind::While => append_guards(&mut body_guards_d, &cond.when_true),
                    GeneralLoopKind::DoWhile => {
                        if let Some(b) = bound {
                            if let Some(bg) = &b.body_guard {
                                body_guards_d.push(bg.duplicate());
                            }
                        }
                    },
                }
                let mut st_disc = if pass == 0 {
                    pre_st.duplicate()
                } else {
                    inv_st.duplicate()
                };
                st_disc.wg_loop_waited_rev_mbs = Vec::new();
                st_disc.wg_loop_rel_rev_mbs = Vec::new();
                let keep_wg_act = cond_uniform || (cond_wg_uniform && pre_st.in_wg_role_branch
                    && pre_st.active_wg_mask.is_some() && pre_st.active_threads.is_some());
                if !cond_world_uniform {
                    st_disc.in_world_uniform_ctx = false;
                    st_disc.in_warp_parallel_world_lanes = None;
                }
                if !cond_uniform {
                    st_disc.in_uniform_ctx = false;
                    st_disc.in_divergent_if = true;
                    if !keep_wg_act {
                        st_disc.active_threads = None;
                        st_disc.active_wg_mask = None;
                    }
                }
                if !cond_wg_uniform {
                    st_disc.in_warpgroup_uniform_ctx = false;
                }
                if !cond_warp_uniform {
                    st_disc.in_warp_uniform_ctx = false;
                }
                let mut disc_gbox = dup_gbox(gbox);
                let mut disc_obs: Vec<ArithObligation> = Vec::new();
                check_block(
                    body,
                    launch,
                    &mut body_guards_d,
                    &mut st_disc,
                    &mut disc_gbox,
                    &mut disc_obs,
                    fuel - 1,
                )?;
                retire_wg_loop_mbarriers(&mut st_disc);
                inv_st =
                match bound {
                    Some(b) => {
                        let disc_s = shift_inflight_state(&st_disc, b, false, *site_id)?;
                        join_states_with_cp_must(&inv_st, &disc_s, false, true)
                    },
                    None => join_states(&inv_st, &st_disc, false),
                };
                inv_st.in_world_uniform_ctx = pre_st.in_world_uniform_ctx && cond_world_uniform
                    && !inv_st.divergent_return;
                inv_st.in_warp_parallel_world_lanes = None;
                inv_st.in_uniform_ctx = pre_st.in_uniform_ctx && cond_uniform
                    && !inv_st.divergent_return;
                inv_st.in_warpgroup_uniform_ctx = pre_st.in_warpgroup_uniform_ctx && cond_wg_uniform
                    && !inv_st.divergent_return;
                inv_st.in_warp_uniform_ctx = pre_st.in_warp_uniform_ctx && cond_warp_uniform
                    && !inv_st.divergent_return;
                inv_st.in_divergent_if = pre_st.in_divergent_if || !cond_uniform;
                inv_st.active_threads = if !keep_wg_act || inv_st.divergent_return {
                    None
                } else {
                    pre_st.active_threads
                };
                inv_st.active_wg_mask = if !keep_wg_act || inv_st.divergent_return {
                    None
                } else {
                    pre_st.active_wg_mask
                };
                pass = pass + 1;
            }

            let mut body_guards_2 = duplicate_guards(guards);
            match loop_kind {
                GeneralLoopKind::While => append_guards(&mut body_guards_2, &cond.when_true),
                GeneralLoopKind::DoWhile => {
                    if let Some(b) = bound {
                        if let Some(bg) = &b.body_guard {
                            body_guards_2.push(bg.duplicate());
                        }
                    }
                },
            }
            let mut st_pass2 = inv_st.duplicate();
            st_pass2.wg_loop_waited_rev_mbs = Vec::new();
            st_pass2.wg_loop_rel_rev_mbs = Vec::new();
            check_block(
                body,
                launch,
                &mut body_guards_2,
                &mut st_pass2,
                gbox,
                obligations,
                fuel - 1,
            )?;
            retire_wg_loop_mbarriers(&mut st_pass2);
            let check_after = match bound {
                Some(b) => {
                    let shifted_after = shift_inflight_state(&st_pass2, b, false, *site_id)?;
                    join_states_with_cp_must(&pre_entry, &shifted_after, false, true)
                },
                None => st_pass2.duplicate(),
            };
            if !state_leq(&check_after, &inv_st) {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::LoopStateNotInductive,
                        site_id: *site_id,
                    },
                );
            }
            match loop_kind {
                GeneralLoopKind::While => {
                    let any_div_ret = pre_st.divergent_return || inv_st.divergent_return
                        || st_pass2.divergent_return;
                    inv_st.divergent_return = any_div_ret;
                    inv_st.in_world_uniform_ctx = pre_st.in_world_uniform_ctx && !any_div_ret;
                    inv_st.in_warp_parallel_world_lanes = dup_opt_lane_world(
                        &pre_st.in_warp_parallel_world_lanes,
                    );
                    inv_st.in_uniform_ctx = pre_st.in_uniform_ctx && !any_div_ret;
                    inv_st.in_warpgroup_uniform_ctx = pre_st.in_warpgroup_uniform_ctx
                        && !any_div_ret;
                    inv_st.in_warp_uniform_ctx = pre_st.in_warp_uniform_ctx && !any_div_ret;
                    inv_st.in_divergent_if = pre_st.in_divergent_if;
                    inv_st.active_threads = if any_div_ret {
                        None
                    } else {
                        pre_st.active_threads
                    };
                    inv_st.active_wg_mask = if any_div_ret {
                        None
                    } else {
                        pre_st.active_wg_mask
                    };
                    merge_published_mbs(&mut inv_st.published_mbs, &st_pass2.published_mbs);
                    inv_st.consumed_mb_ids = vec_u32_union(
                        &inv_st.consumed_mb_ids,
                        &st_pass2.consumed_mb_ids,
                    );
                    inv_st.wg_req_rev_mbs = vec_u32_union(
                        &inv_st.wg_req_rev_mbs,
                        &st_pass2.wg_req_rev_mbs,
                    );
                    inv_st.wg_loop_rel_rev_mbs = dup_u32_pairs(&st_pass2.wg_loop_rel_rev_mbs);
                    *st = inv_st;
                },
                GeneralLoopKind::DoWhile => {
                    let any_div_ret = pre_st.divergent_return || st_pass2.divergent_return;
                    st_pass2.divergent_return = any_div_ret;
                    if !st_pass2.terminated {
                        st_pass2.in_world_uniform_ctx = pre_st.in_world_uniform_ctx && !any_div_ret;
                        st_pass2.in_warp_parallel_world_lanes = dup_opt_lane_world(
                            &pre_st.in_warp_parallel_world_lanes,
                        );
                        st_pass2.in_uniform_ctx = pre_st.in_uniform_ctx && !any_div_ret;
                        st_pass2.in_warpgroup_uniform_ctx = pre_st.in_warpgroup_uniform_ctx
                            && !any_div_ret;
                        st_pass2.in_warp_uniform_ctx = pre_st.in_warp_uniform_ctx && !any_div_ret;
                        st_pass2.in_divergent_if = pre_st.in_divergent_if;
                        st_pass2.active_threads = if any_div_ret {
                            None
                        } else {
                            pre_st.active_threads
                        };
                        st_pass2.active_wg_mask = if any_div_ret {
                            None
                        } else {
                            pre_st.active_wg_mask
                        };
                    }
                    *st = st_pass2;
                },
            }
            Ok(())
        },
    }
}

/// Top-level Verus-verified certified VC generator.
///
/// Consumes structured `CoreProgram` and `LaunchContract` directly:
/// - Validates static launch geometry (`block_threads`, `smem`, `buffers`, `entry_params`,
///   `shared_regions`, `tensor_maps`, `cluster`), target ISA, PDL wait-dominance (including atomic
///   RMWs), framing, `null_slot`, byte-denominated swizzle conflict-freedom, footprint-level
///   pipelined `cp.async` FIFO, TMA G2S/S2G + `fence.proxy.async` + `bulk_group` ownership,
///   per-`mbarrier` parity/tx/fence/slot balance, CTA/cross-branch shared DRF, shared
///   must-initialization, commutative global/shared atomics, unified grid-wide N-D global DRF,
///   `While`/`DoWhile` loop termination, ITS masks, and MMA accumulator precision.
/// - Emits certified `ArithObligation`s with exact expression & guard fidelity for arithmetic replay.
pub fn emit_verified_obligations(body: &Vec<CoreStmt>, launch: &LaunchContract) -> (res: Result<
    Vec<ArithObligation>,
    Violation,
>)
    ensures
        res is Ok ==> launch_contract_valid(launch),
        res is Ok ==> writable_params_pairwise_disjoint(launch),
{
    if launch.block_threads == 0 || launch.block_threads > 1024 || launch.block_threads % 32 != 0 {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::InvalidBlockThreads,
                site_id: 0,
            },
        );
    }
    let total_smem: u64 = (launch.static_smem_bytes as u64) + (launch.dynamic_smem_bytes as u64);
    if total_smem > (launch.max_smem_limit as u64) {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::SharedMemoryExceedsLimit,
                site_id: 0,
            },
        );
    }
    if launch.cluster_ctas > 8 && !launch.non_portable_cluster_optin {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::ClusterExceedsPortableLimit,
                site_id: 0,
            },
        );
    }
    check_buffer_contracts(launch)?;
    check_entry_param_contracts(launch)?;
    check_shared_region_contracts(launch)?;
    check_tensor_map_contracts(launch)?;

    let mut st = AbstractState::initial(launch.block_threads);
    let mut guards: Vec<LinearCmp> = Vec::new();
    let mut gbox: Vec<GlobalBoxAccess> = Vec::new();
    let mut obligations: Vec<ArithObligation> = Vec::new();

    check_block(
        body,
        launch,
        &mut guards,
        &mut st,
        &mut gbox,
        &mut obligations,
        MAX_CONTROL_NESTING_DEPTH,
    )?;
    if !st.terminated {
        check_exit_balance(&st, 0)?;
    }
    Ok(obligations)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::general::ir::{
        AtomicOp, AtomicScope, CmpOp, DType, EntryParamContract, GeneralLoopKind, LinearExpr,
        LoopBound, MmaKind, SharedHazardKind, SharedRegionContract, SwizzleKind, TensorMapContract,
        TmaGlobalSpan, VarScope,
    };

    struct BodyFixture {
        body: Vec<CoreStmt>,
    }

    fn sample_launch(pdl: bool, cluster_ctas: u32) -> LaunchContract {
        LaunchContract {
            target_sm: TargetArch::Sm120a,
            cuda_minor_version: 0,
            block_threads: 256,
            static_smem_bytes: 32768,
            dynamic_smem_bytes: 16384,
            max_smem_limit: 98304,
            cluster_ctas,
            non_portable_cluster_optin: cluster_ctas > 8,
            pdl_enabled: pdl,
            buffers: vec![
                BufferContract {
                    buf_id: 0,
                    writable: false,
                    pdl_dependent: pdl,
                    null_slot_protected: false,
                    elem_bytes: 2,
                    dims: vec![
                        LinearExpr::constant(128),
                        LinearExpr::single_var(10, VarScope::CtaUniform),
                    ],
                },
                BufferContract {
                    buf_id: 1,
                    writable: true,
                    pdl_dependent: false,
                    null_slot_protected: true,
                    elem_bytes: 2,
                    dims: vec![
                        LinearExpr::constant(128),
                        LinearExpr::single_var(10, VarScope::CtaUniform),
                    ],
                },
                BufferContract {
                    buf_id: 2,
                    writable: true,
                    pdl_dependent: false,
                    null_slot_protected: false,
                    elem_bytes: 2,
                    dims: vec![LinearExpr::constant(64), LinearExpr::constant(64)],
                },
            ],
            entry_params: vec![
                EntryParamContract {
                    param_idx: 0,
                    bound_buf_id: Some(0),
                    is_tensor_map: false,
                    view_kind: BufferViewKind::DefaultOrLocal,
                },
                EntryParamContract {
                    param_idx: 1,
                    bound_buf_id: Some(1),
                    is_tensor_map: false,
                    view_kind: BufferViewKind::DefaultOrLocal,
                },
                EntryParamContract {
                    param_idx: 2,
                    bound_buf_id: Some(2),
                    is_tensor_map: true,
                    view_kind: BufferViewKind::DefaultOrLocal,
                },
            ],
            shared_regions: vec![
                SharedRegionContract {
                    region_id: 0,
                    size_bytes: 16384,
                    align_bytes: 128,
                    is_dynamic: true,
                },
                SharedRegionContract {
                    region_id: 1,
                    size_bytes: 16384,
                    align_bytes: 128,
                    is_dynamic: false,
                },
                SharedRegionContract {
                    region_id: 2,
                    size_bytes: 16384,
                    align_bytes: 16,
                    is_dynamic: false,
                },
            ],
            tensor_maps: vec![TensorMapContract {
                map_id: 0,
                buf_id: 2,
                elem_bytes: 2,
                dims: vec![LinearExpr::constant(64), LinearExpr::constant(64)],
                box_dims: vec![64, 32],
                elem_strides: vec![1, 1],
                tile_bytes: 4096,
                swizzle: SwizzleKind::Xor128B,
                oob_zero_fill: true,
            }],
            warpgroup_id_var: Some(100),
            warp_id_var: Some(101),
            world_size: None,
            rank_var: None,
            sync_channels: Vec::new(),
        }
    }

    #[test]
    fn double_buffered_cp_async_in_single_extern_smem_emits_footprint_hazards() {
        let launch = sample_launch(false, 1);
        let prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 8,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Xor128B,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(1)],
                        width_elems: 8,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(4096),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Xor128B,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 1 },
                },
                CoreStmt::Inst {
                    site_id: 6,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 7,
                    inst: CoreInst::LdMatrix {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        membermask: 0xffff_ffff,
                        active_lanes_mask: 0xffff_ffff,
                        swizzle: SwizzleKind::Xor128B,
                        swizzle_row: None,
                        tile_rows: 16,
                        row_bytes: 128,
                        addr_lanes: 32,
                    },
                },
                CoreStmt::Inst {
                    site_id: 8,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
                CoreStmt::Inst {
                    site_id: 9,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::LdMatrix {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(4096),
                        width_bytes: 16,
                        membermask: 0xffff_ffff,
                        active_lanes_mask: 0xffff_ffff,
                        swizzle: SwizzleKind::Xor128B,
                        swizzle_row: None,
                        tile_rows: 16,
                        row_bytes: 128,
                        addr_lanes: 32,
                    },
                },
                CoreStmt::Inst {
                    site_id: 11,
                    inst: CoreInst::Return,
                },
            ],
        };
        let obs =
            emit_verified_obligations(&prog.body, &launch).expect("single extern smem ping-pong");
        // Site 7 (stage 0 at offset 0) checks InFlightAccess disjointness against stage 1 (offset 4096).
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::SharedAccessDisjoint {
                site_id: 7,
                hazard: SharedHazardKind::InFlightAccess,
                other_site_id: 3,
                ..
            }
        )));
    }

    #[test]
    fn cp_async_wait_group_zero_without_bar_sync_emits_needs_barrier_obligation() {
        let launch = sample_launch(false, 1);
        let prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 8,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
                CoreStmt::Inst {
                    site_id: 6,
                    inst: CoreInst::SharedLoad {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&prog.body, &launch).expect("emits NeedsBarrier VC");
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::SharedAccessDisjoint {
                site_id: 6,
                hazard: SharedHazardKind::NeedsBarrier,
                other_site_id: 3,
                ..
            }
        )));
    }

    #[test]
    fn tma_g2s_proxy_fence_s2g_and_missing_fence_rejection() {
        let launch = sample_launch(false, 1);
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let missing_fence = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: tid_eq_0.duplicate(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 4,
                            inst: CoreInst::TmaStore {
                                span: TmaGlobalSpan::TensorMap {
                                    map_id: 0,
                                    coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                                },
                                src_region_id: 0,
                                src_byte_offset: LinearExpr::constant(0),
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 5,
                            inst: CoreInst::BulkCommit,
                        },
                        CoreStmt::Inst {
                            site_id: 6,
                            inst: CoreInst::BulkWaitGroup {
                                max_pending: 0,
                                read_only: true,
                            },
                        },
                    ],
                },
            ],
        };
        assert_eq!(
            emit_verified_obligations(&missing_fence.body, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::MissingAsyncProxyFence
        );

        // Adding CTA-uniform `FenceProxyAsyncShared` before `BarSync` satisfies TMA S2G.
        let mut with_fence = missing_fence;
        with_fence.body.insert(
            1,
            CoreStmt::Inst {
                site_id: 10,
                inst: CoreInst::FenceProxyAsyncShared,
            },
        );
        let obs =
            emit_verified_obligations(&with_fence.body, &launch).expect("fenced TMA S2G passes");
        assert!(obs
            .iter()
            .any(|o| matches!(o, ArithObligation::GlobalAccessDisjoint { site_id: 4, .. })));
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::TmaAligned {
                site_id: 4,
                align_bytes: 128,
                ..
            }
        )));
    }

    #[test]
    fn do_while_pdl_wait_and_shared_atomic_inductive_loop() {
        let launch = sample_launch(true, 1);
        let iv_bound = LoopBound {
            iv_var_id: 50,
            iv_scope: VarScope::CtaUniform,
            iv_coeff: 1,
            op: CmpOp::Ne,
            bound: LinearExpr::constant(0),
            init: LinearExpr::constant(-1),
            step: 1,
            min_repr: i32::MIN as i64,
            max_repr: i32::MAX as i64,
            body_guard: Some(LinearCmp {
                lhs: LinearExpr::single_var(50, VarScope::CtaUniform),
                op: CmpOp::Le,
                rhs: LinearExpr::constant(0),
            }),
            toggle_var_id: None,
            stage_var_shifts: Vec::new(),
        };
        let prog = BodyFixture {
            body: vec![
                // Fenced PDL opaque-zero do-while loop establishes `pdl_waited = true`.
                CoreStmt::Loop {
                    site_id: 1,
                    loop_kind: GeneralLoopKind::DoWhile,
                    cond: BranchCond::opaque_cta_uniform(),
                    bound: Some(iv_bound.duplicate()),
                    body: vec![CoreStmt::Inst {
                        site_id: 2,
                        inst: CoreInst::GridDepWait,
                    }],
                },
                // Post-loop PDL-dependent load succeeds because `DoWhile` ran >= 1 time!
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::GlobalLoad {
                        buf_id: 0,
                        coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        cache_hint: CacheHint::None,
                        is_multimem_reduce: false,
                        is_cross_rank: false,
                    },
                },
                // Zero-init shared histogram, bar.sync, then shared atomic in a loop.
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Loop {
                    site_id: 6,
                    loop_kind: GeneralLoopKind::DoWhile,
                    cond: BranchCond::opaque_cta_uniform(),
                    bound: Some(iv_bound),
                    body: vec![CoreStmt::Inst {
                        site_id: 7,
                        inst: CoreInst::SharedAtomic {
                            region_id: 0,
                            op: AtomicOp::Add,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 4,
                        },
                    }],
                },
                CoreStmt::Inst {
                    site_id: 8,
                    inst: CoreInst::GlobalStore {
                        buf_id: 2,
                        coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 1,
                        addr_width: AddrWidth::U64Offset,
                        atomic: Some((AtomicOp::Add, AtomicScope::Gpu)),
                        slot_expr: None,
                        store_mode: GlobalStoreMode::Unicast,
                        is_cross_rank: false,
                    },
                },
                CoreStmt::Inst {
                    site_id: 9,
                    inst: CoreInst::Return,
                },
            ],
        };
        let obs =
            emit_verified_obligations(&prog.body, &launch).expect("do-while PDL + atomics pass");
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::SharedAccessDisjoint {
                site_id: 7,
                hazard: SharedHazardKind::WriteDisjoint,
                atomic_same_addr_ok: true,
                ..
            }
        )));
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::GlobalAccessDisjoint {
                site_id: 8,
                atomic_same_addr_scope: Some(AtomicScope::Gpu),
                ..
            }
        )));
    }

    #[test]
    fn three_stage_cp_async_ring_pipeline_inductive_fixed_point() {
        let launch = sample_launch(false, 1);
        // Closed 3-cycle: s0 (read) -> s1 (write) -> s2 (in-flight) -> s0.
        let s0 = 100u32;
        let s1 = 101u32;
        let s2 = 102u32;
        let stage_off = |vid: u32| LinearExpr {
            terms: vec![crate::general::ir::LinearTerm {
                coeff: 4096,
                var_id: vid,
                scope: VarScope::CtaUniform,
            }],
            constant: 0,
        };
        let iv_bound = LoopBound {
            iv_var_id: 50,
            iv_scope: VarScope::CtaUniform,
            iv_coeff: 1,
            op: CmpOp::Lt,
            bound: LinearExpr::constant(8),
            init: LinearExpr::constant(0),
            step: 1,
            min_repr: 0,
            max_repr: u32::MAX as i64,
            body_guard: None,
            toggle_var_id: None,
            stage_var_shifts: vec![(s0, s1), (s1, s2), (s2, s0)],
        };
        let prog = BodyFixture {
            body: vec![
                // Prologue: prefetch stage 0 & stage 1 (`cp_fifo.len() == 2`).
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(4), LinearExpr::constant(0)],
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(4096),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Loop {
                    site_id: 5,
                    loop_kind: GeneralLoopKind::While,
                    cond: BranchCond::linear(LinearCmp {
                        lhs: LinearExpr::single_var(50, VarScope::CtaUniform),
                        op: CmpOp::Lt,
                        rhs: LinearExpr::constant(8),
                    }),
                    bound: Some(iv_bound),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 6,
                            inst: CoreInst::CpAsyncWaitGroup { max_pending: 1 },
                        },
                        CoreStmt::Inst {
                            site_id: 7,
                            inst: CoreInst::BarSync,
                        },
                        // Consume stage `s0`.
                        CoreStmt::Inst {
                            site_id: 8,
                            inst: CoreInst::SharedLoad {
                                region_id: 0,
                                byte_offset: stage_off(s0),
                                width_bytes: 16,
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 9,
                            inst: CoreInst::BarSync,
                        },
                        // Prefetch stage `s1`.
                        CoreStmt::Inst {
                            site_id: 10,
                            inst: CoreInst::CpAsync {
                                buf_id: 0,
                                src_coords: vec![LinearExpr::constant(8), LinearExpr::constant(0)],
                                width_elems: 4,
                                addr_width: AddrWidth::U64Offset,
                                src_guard: None,
                                dst_region_id: 0,
                                dst_byte_offset: stage_off(s1),
                                dst_width_bytes: 16,
                                dst_swizzle: SwizzleKind::Linear,
                                dst_swizzle_row: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 11,
                            inst: CoreInst::CpAsyncCommit,
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 12,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
                CoreStmt::Inst {
                    site_id: 13,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 14,
                    inst: CoreInst::Return,
                },
            ],
        };
        let obs = emit_verified_obligations(&prog.body, &launch)
            .expect("3-stage ring cp.async pipeline must reach inductive fixed point");
        // Verify `SharedReadInitialized` at site 8 sees all 3 guard-partitioned writers (sites 1, 3, 10)
        // with site 10 shifted back by 2 iterations (`s1 -> s2 -> s0`!).
        let init_ob = obs
            .iter()
            .find_map(|o| match o {
                ArithObligation::SharedReadInitialized {
                    site_id: 8,
                    writers,
                    ..
                } => Some(writers),
                _ => None,
            })
            .expect("SharedReadInitialized emitted at site 8");
        assert!(init_ob.iter().any(|w| w.site_id == 1));
        assert!(init_ob.iter().any(|w| w.site_id == 3));
        assert!(
            init_ob
                .iter()
                .any(|w| w.site_id == 10 && w.byte_offset.structural_eq(&stage_off(s0))),
            "loop cp.async writer must shift back 2 stages (s1 -> s2 -> s0) into read stage s0!"
        );
    }

    #[test]
    fn duplicate_buffer_id_and_writable_alias_rejected_while_readonly_alias_allowed() {
        let empty_prog = BodyFixture { body: Vec::new() };

        // Duplicate BufferContract.buf_id -> DuplicateBufferId.
        let mut dup_launch = sample_launch(false, 1);
        dup_launch.buffers.push(BufferContract {
            buf_id: 0,
            writable: false,
            pdl_dependent: false,
            null_slot_protected: false,
            elem_bytes: 4,
            dims: vec![LinearExpr::constant(16)],
        });
        let err = emit_verified_obligations(&empty_prog.body, &dup_launch)
            .expect_err("duplicate buf_id must fail closed");
        assert_eq!(err.domain, CheckDomain::Contract);
        assert_eq!(err.kind, ViolationKind::DuplicateBufferId);

        // Two entry params aliasing writable buf_id 2 (pointer + tensor_map) -> WritableBufferAlias.
        let mut alias_launch = sample_launch(false, 1);
        alias_launch.entry_params.push(EntryParamContract {
            param_idx: 3,
            bound_buf_id: Some(2),
            is_tensor_map: false,
            view_kind: BufferViewKind::DefaultOrLocal,
        });
        let err = emit_verified_obligations(&empty_prog.body, &alias_launch)
            .expect_err("writable buffer alias across entry params must fail closed");
        assert_eq!(err.domain, CheckDomain::Contract);
        assert_eq!(err.kind, ViolationKind::WritableBufferAlias);

        // Two entry params aliasing read-only buf_id 0 -> allowed.
        let mut ro_alias = sample_launch(false, 1);
        ro_alias.entry_params.push(EntryParamContract {
            param_idx: 3,
            bound_buf_id: Some(0),
            is_tensor_map: false,
            view_kind: BufferViewKind::DefaultOrLocal,
        });
        emit_verified_obligations(&empty_prog.body, &ro_alias)
            .expect("aliasing a read-only buffer across entry params is safe");
    }

    #[test]
    fn nd_u32_offset_overflow_and_atomic_pdl_wait_dominance_enforced() {
        // 3D writable pdl_dependent buffer (`[32, 4, 8]`, `elem_bytes = 4`).
        let mut launch = sample_launch(true, 1);
        launch.buffers.push(BufferContract {
            buf_id: 3,
            writable: true,
            pdl_dependent: true,
            null_slot_protected: false,
            elem_bytes: 4,
            dims: vec![
                LinearExpr::constant(32),
                LinearExpr::constant(4),
                LinearExpr::constant(8),
            ],
        });

        // Atomic RMW on a PDL-dependent buffer before GridDepWait MUST fail PdlReadBeforeWait.
        let prog_atomic_pdl = BodyFixture {
            body: vec![CoreStmt::Inst {
                site_id: 1,
                inst: CoreInst::GlobalStore {
                    buf_id: 3,
                    coords: vec![
                        LinearExpr::constant(0),
                        LinearExpr::constant(0),
                        LinearExpr::constant(0),
                    ],
                    width_elems: 1,
                    addr_width: AddrWidth::U32Offset,
                    atomic: Some((AtomicOp::Add, AtomicScope::Gpu)),
                    slot_expr: None,
                    store_mode: GlobalStoreMode::Unicast,
                    is_cross_rank: false,
                },
            }],
        };
        let err = emit_verified_obligations(&prog_atomic_pdl.body, &launch)
            .expect_err("atomic RMW on PDL-dependent buffer before wait must fail");
        assert_eq!(err.domain, CheckDomain::Contract);
        assert_eq!(err.kind, ViolationKind::PdlReadBeforeWait);
        assert_eq!(err.site_id, 1);

        // After GridDepWait, 3D U32Offset load and atomic store BOTH emit N-D U32OffsetNoOverflow.
        let prog_after_wait = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::GridDepWait,
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::GlobalLoad {
                        buf_id: 3,
                        coords: vec![
                            LinearExpr::constant(0),
                            LinearExpr::constant(1),
                            LinearExpr::constant(2),
                        ],
                        width_elems: 4,
                        addr_width: AddrWidth::U32Offset,
                        cache_hint: CacheHint::None,
                        is_multimem_reduce: false,
                        is_cross_rank: false,
                    },
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::GlobalStore {
                        buf_id: 3,
                        coords: vec![
                            LinearExpr::constant(4),
                            LinearExpr::constant(1),
                            LinearExpr::constant(2),
                        ],
                        width_elems: 1,
                        addr_width: AddrWidth::U32Offset,
                        atomic: Some((AtomicOp::Add, AtomicScope::Gpu)),
                        slot_expr: None,
                        store_mode: GlobalStoreMode::Unicast,
                        is_cross_rank: false,
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&prog_after_wait.body, &launch)
            .expect("3D U32Offset accesses after GridDepWait succeed");
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::U32OffsetNoOverflow {
                site_id: 2,
                buf_id: 3,
                width_elems: 4,
                elem_bytes: 4,
                dims,
                coords,
                ..
            } if dims.len() == 3 && coords.len() == 3
        )));
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::U32OffsetNoOverflow {
                site_id: 3,
                buf_id: 3,
                width_elems: 1,
                elem_bytes: 4,
                dims,
                coords,
                ..
            } if dims.len() == 3 && coords.len() == 3
        )));
    }

    #[test]
    fn elect_one_rejects_early_return_and_tracks_outer_cp_async_hazards() {
        let launch = sample_launch(false, 1);
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };

        // (a) Single-thread early Return inside ElectOne must be rejected.
        let prog_ret = BodyFixture {
            body: vec![CoreStmt::ElectOne {
                site_id: 1,
                guard: tid_eq_0.duplicate(),
                body: vec![CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::Return,
                }],
            }],
        };
        let err = emit_verified_obligations(&prog_ret.body, &launch)
            .expect_err("Return inside ElectOne must fail closed");
        assert_eq!(err.domain, CheckDomain::Sync);
        assert_eq!(err.kind, ViolationKind::BarrierDivergence);
        assert_eq!(err.site_id, 2);

        // (b) SharedStore & GlobalStore inside ElectOne must check against outer in-flight cp.async.
        let prog_race = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::CpAsync {
                        buf_id: 2,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 8,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: tid_eq_0.duplicate(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 4,
                            inst: CoreInst::SharedStore {
                                region_id: 0,
                                byte_offset: LinearExpr::constant(0),
                                width_bytes: 16,
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 5,
                            inst: CoreInst::GlobalStore {
                                buf_id: 2,
                                coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                                width_elems: 8,
                                addr_width: AddrWidth::U64Offset,
                                atomic: None,
                                slot_expr: None,
                                store_mode: GlobalStoreMode::Unicast,
                                is_cross_rank: false,
                            },
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 6,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
                CoreStmt::Inst {
                    site_id: 7,
                    inst: CoreInst::BarSync,
                },
            ],
        };
        let obs = emit_verified_obligations(&prog_race.body, &launch)
            .expect("emits hazard obligations against outer cp.async");
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::SharedAccessDisjoint {
                    site_id: 4,
                    other_site_id: 1,
                    hazard: SharedHazardKind::InFlightAccess,
                    require_distinct_threads: false,
                    ..
                }
            )),
            "SharedStore inside ElectOne must detect outer in-flight cp.async overlap"
        );
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::GlobalAccessDisjoint {
                    site_id: 5,
                    other_site_id: 1,
                    require_distinct_threads: false,
                    ..
                }
            )),
            "GlobalStore inside ElectOne must detect outer in-flight cp.async source hazard"
        );

        // (c) Draining an outer cp.async group inside ElectOne must be rejected.
        let prog_drain = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 8,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: tid_eq_0,
                    body: vec![CoreStmt::Inst {
                        site_id: 4,
                        inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                    }],
                },
            ],
        };
        let err_drain = emit_verified_obligations(&prog_drain.body, &launch)
            .expect_err("draining outer cp.async inside ElectOne must fail closed");
        assert_eq!(err_drain.kind, ViolationKind::ElectOneLeaksCpAsync);
    }

    #[test]
    fn tma_linear_enforces_width_elem_bytes_consistency() {
        let launch = sample_launch(false, 1);
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };

        // buf_id 0 has elem_bytes = 2; width_elems = 4 => 8 bytes != transfer_bytes 16.
        let bad_load = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::MbarrierInit {
                        mb_id: 0,
                        region_id: 2,
                        byte_offset: LinearExpr::constant(0),
                        span_bytes: 8,
                        expected_arrivals: 256,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::MbarrierArriveExpectTx {
                        mb_id: 0,
                        tx_bytes: 16,
                    },
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: tid_eq_0.duplicate(),
                    body: vec![CoreStmt::Inst {
                        site_id: 4,
                        inst: CoreInst::TmaLoad {
                            span: TmaGlobalSpan::Linear {
                                buf_id: 0,
                                coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                                width_elems: 4,
                                addr_width: AddrWidth::U64Offset,
                                transfer_bytes: 16,
                            },
                            dst_region_id: 0,
                            dst_byte_offset: LinearExpr::constant(0),
                            mb_id: 0,
                            is_cluster: false,
                            dest_rank: None,
                            multicast_mask: None,
                        },
                    }],
                },
            ],
        };
        let err_load = emit_verified_obligations(&bad_load.body, &launch)
            .expect_err("mismatched TmaLoad Linear byte width must fail closed");
        assert_eq!(err_load.kind, ViolationKind::InvalidTmaDescriptor);
        assert_eq!(err_load.site_id, 4);

        // buf_id 2 has elem_bytes = 2; width_elems = 4 => 8 bytes != transfer_bytes 16.
        let bad_store = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::FenceProxyAsyncShared,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::ElectOne {
                    site_id: 4,
                    guard: tid_eq_0,
                    body: vec![CoreStmt::Inst {
                        site_id: 5,
                        inst: CoreInst::TmaStore {
                            span: TmaGlobalSpan::Linear {
                                buf_id: 2,
                                coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                                width_elems: 4,
                                addr_width: AddrWidth::U64Offset,
                                transfer_bytes: 16,
                            },
                            src_region_id: 0,
                            src_byte_offset: LinearExpr::constant(0),
                        },
                    }],
                },
            ],
        };
        let err_store = emit_verified_obligations(&bad_store.body, &launch)
            .expect_err("mismatched TmaStore Linear byte width must fail closed");
        assert_eq!(err_store.kind, ViolationKind::InvalidTmaDescriptor);
        assert_eq!(err_store.site_id, 5);
    }

    #[test]
    fn tma_load_then_global_store_emits_same_thread_hazard_until_mbarrier_wait() {
        let launch = sample_launch(false, 1);
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        // TensorMap 0 targets writable buf_id 2 (tile_bytes = 4096).
        let prog = BodyFixture {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 100,
                    guard: tid_eq_0.duplicate(),
                    body: vec![CoreStmt::Inst {
                        site_id: 1,
                        inst: CoreInst::MbarrierInit {
                            mb_id: 0,
                            region_id: 2,
                            byte_offset: LinearExpr::constant(0),
                            span_bytes: 8,
                            expected_arrivals: 1,
                        },
                    }],
                },
                CoreStmt::Inst {
                    site_id: 101,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: tid_eq_0,
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 2,
                            inst: CoreInst::MbarrierArriveExpectTx {
                                mb_id: 0,
                                tx_bytes: 4096,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 4,
                            inst: CoreInst::TmaLoad {
                                span: TmaGlobalSpan::TensorMap {
                                    map_id: 0,
                                    coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                                },
                                dst_region_id: 0,
                                dst_byte_offset: LinearExpr::constant(0),
                                mb_id: 0,
                                is_cluster: false,
                                dest_rank: None,
                                multicast_mask: None,
                            },
                        },
                    ],
                },
                // GlobalStore BEFORE mbarrier.try_wait: same-thread async hazard (`require_distinct_threads == false`).
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::GlobalStore {
                        buf_id: 2,
                        coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        atomic: None,
                        slot_expr: None,
                        store_mode: GlobalStoreMode::Unicast,
                        is_cross_rank: false,
                    },
                },
                CoreStmt::Inst {
                    site_id: 6,
                    inst: CoreInst::MbarrierTryWait {
                        mb_id: 0,
                        parity: ParityMode::Fixed(0),
                    },
                },
                // GlobalStore AFTER mbarrier.try_wait: async source retired (`require_distinct_threads == true`).
                CoreStmt::Inst {
                    site_id: 7,
                    inst: CoreInst::GlobalStore {
                        buf_id: 2,
                        coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        atomic: None,
                        slot_expr: None,
                        store_mode: GlobalStoreMode::Unicast,
                        is_cross_rank: false,
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&prog.body, &launch)
            .expect("TmaLoad + GlobalStore emits obligations");
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::GlobalAccessDisjoint {
                    site_id: 5,
                    other_site_id: 4,
                    buf_id: 2,
                    require_distinct_threads: false,
                    ..
                }
            )),
            "GlobalStore before mbarrier.try_wait must emit same-thread hazard against TmaLoad"
        );
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::GlobalAccessDisjoint {
                    site_id: 7,
                    other_site_id: 4,
                    buf_id: 2,
                    require_distinct_threads: true,
                    ..
                }
            )),
            "GlobalStore after mbarrier.try_wait should only require cross-thread disjointness"
        );
    }

    #[test]
    fn loop_backedge_shifts_phase_reads_and_fails_closed_on_overflow() {
        let launch = sample_launch(false, 1);
        let iv_id = 50u32;
        let toggle_id = 60u32;
        let stage_cur = LinearExpr {
            terms: vec![crate::general::ir::LinearTerm {
                coeff: 16,
                var_id: toggle_id,
                scope: VarScope::CtaUniform,
            }],
            constant: 0,
        };
        let stage_prev = LinearExpr {
            terms: vec![crate::general::ir::LinearTerm {
                coeff: -16,
                var_id: toggle_id,
                scope: VarScope::CtaUniform,
            }],
            constant: 16,
        };

        // Buggy 2-stage loop: writes `stage_prev` (16*(1 - toggle)) without a barrier after
        // the previous iteration read `stage_cur` (16*toggle -> shifted to 16*(1 - toggle)).
        let iv_bound = LoopBound {
            iv_var_id: iv_id,
            iv_scope: VarScope::CtaUniform,
            iv_coeff: 1,
            op: CmpOp::Lt,
            bound: LinearExpr::constant(4),
            init: LinearExpr::constant(0),
            step: 1,
            min_repr: 0,
            max_repr: u32::MAX as i64,
            body_guard: None,
            toggle_var_id: Some(toggle_id),
            stage_var_shifts: Vec::new(),
        };
        let prog_war = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 32,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Loop {
                    site_id: 3,
                    loop_kind: GeneralLoopKind::While,
                    cond: BranchCond::linear(LinearCmp {
                        lhs: LinearExpr::single_var(iv_id, VarScope::CtaUniform),
                        op: CmpOp::Lt,
                        rhs: LinearExpr::constant(4),
                    }),
                    bound: Some(iv_bound),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 4,
                            inst: CoreInst::SharedStore {
                                region_id: 0,
                                byte_offset: stage_prev.duplicate(),
                                width_bytes: 16,
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 5,
                            inst: CoreInst::BarSync,
                        },
                        CoreStmt::Inst {
                            site_id: 6,
                            inst: CoreInst::SharedLoad {
                                region_id: 0,
                                byte_offset: stage_cur.duplicate(),
                                width_bytes: 16,
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                            },
                        },
                    ],
                },
            ],
        };
        let obs = emit_verified_obligations(&prog_war.body, &launch)
            .expect("emits cross-iteration WAR obligation");
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::SharedAccessDisjoint {
                    site_id: 4,
                    other_site_id: 6,
                    hazard: SharedHazardKind::DataRace,
                    byte_offset,
                    other_byte_offset,
                    ..
                } if byte_offset.structural_eq(&stage_prev)
                    && other_byte_offset.structural_eq(&stage_prev)
            )),
            "shifted phase_reads must detect cross-iteration WAR at identical stage offset"
        );

        // Overflowing back-edge shift (`step == i64::MIN`) must fail closed with LoopStateNotInductive.
        let overflow_bound = LoopBound {
            iv_var_id: iv_id,
            iv_scope: VarScope::CtaUniform,
            iv_coeff: 1,
            op: CmpOp::Gt,
            bound: LinearExpr::constant(0),
            init: LinearExpr::constant(1),
            step: i64::MIN,
            min_repr: i64::MIN,
            max_repr: i64::MAX,
            body_guard: None,
            toggle_var_id: None,
            stage_var_shifts: Vec::new(),
        };
        let prog_overflow = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Loop {
                    site_id: 3,
                    loop_kind: GeneralLoopKind::While,
                    cond: BranchCond::linear(LinearCmp {
                        lhs: LinearExpr::single_var(iv_id, VarScope::CtaUniform),
                        op: CmpOp::Gt,
                        rhs: LinearExpr::constant(0),
                    }),
                    bound: Some(overflow_bound),
                    body: vec![CoreStmt::Inst {
                        site_id: 4,
                        inst: CoreInst::SharedLoad {
                            region_id: 0,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 16,
                            swizzle: SwizzleKind::Linear,
                            swizzle_row: None,
                        },
                    }],
                },
            ],
        };
        let err_ovf = emit_verified_obligations(&prog_overflow.body, &launch)
            .expect_err("overflow in back-edge shift must fail closed");
        assert_eq!(err_ovf.kind, ViolationKind::LoopStateNotInductive);
    }

    #[test]
    fn nested_divergent_if_and_loop_returns_reject_subsequent_barrier() {
        let launch = sample_launch(false, 1);
        let tid = 1u32;

        // Nested divergent early return: `if (tid < 16) { if (tid < 8) { ret; } } bar.sync 0;`
        let nested_prog = BodyFixture {
            body: vec![
                CoreStmt::If {
                    site_id: 1,
                    cond: BranchCond::linear(LinearCmp {
                        lhs: LinearExpr::single_var(tid, VarScope::ThreadLocal),
                        op: CmpOp::Lt,
                        rhs: LinearExpr::constant(16),
                    }),
                    then_body: vec![CoreStmt::If {
                        site_id: 2,
                        cond: BranchCond::linear(LinearCmp {
                            lhs: LinearExpr::single_var(tid, VarScope::ThreadLocal),
                            op: CmpOp::Lt,
                            rhs: LinearExpr::constant(8),
                        }),
                        then_body: vec![CoreStmt::Inst {
                            site_id: 3,
                            inst: CoreInst::Return,
                        }],
                        else_body: Vec::new(),
                    }],
                    else_body: Vec::new(),
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::BarSync,
                },
            ],
        };
        let err_nested = emit_verified_obligations(&nested_prog.body, &launch)
            .expect_err("nested divergent return before bar.sync must fail closed");
        assert_eq!(err_nested.kind, ViolationKind::BarrierDivergence);
        assert_eq!(err_nested.site_id, 4);

        // Divergent return inside a while loop: `while (tid < 16) { if (tid == 0) { ret; } } bar.sync 0;`
        let loop_prog = BodyFixture {
            body: vec![
                CoreStmt::Loop {
                    site_id: 10,
                    loop_kind: GeneralLoopKind::While,
                    cond: BranchCond::linear(LinearCmp {
                        lhs: LinearExpr::single_var(tid, VarScope::ThreadLocal),
                        op: CmpOp::Lt,
                        rhs: LinearExpr::constant(16),
                    }),
                    bound: Some(LoopBound {
                        iv_var_id: tid,
                        iv_scope: VarScope::ThreadLocal,
                        iv_coeff: 1,
                        op: CmpOp::Lt,
                        bound: LinearExpr::constant(16),
                        init: LinearExpr::constant(0),
                        step: 1,
                        min_repr: 0,
                        max_repr: u32::MAX as i64,
                        body_guard: None,
                        toggle_var_id: None,
                        stage_var_shifts: Vec::new(),
                    }),
                    body: vec![CoreStmt::If {
                        site_id: 11,
                        cond: BranchCond::linear(LinearCmp {
                            lhs: LinearExpr::single_var(tid, VarScope::ThreadLocal),
                            op: CmpOp::Eq,
                            rhs: LinearExpr::constant(0),
                        }),
                        then_body: vec![CoreStmt::Inst {
                            site_id: 12,
                            inst: CoreInst::Return,
                        }],
                        else_body: Vec::new(),
                    }],
                },
                CoreStmt::Inst {
                    site_id: 13,
                    inst: CoreInst::BarSync,
                },
            ],
        };
        let err_loop = emit_verified_obligations(&loop_prog.body, &launch)
            .expect_err("divergent return inside loop before bar.sync must fail closed");
        assert_eq!(err_loop.kind, ViolationKind::BarrierDivergence);
        assert_eq!(err_loop.site_id, 13);
    }

    #[test]
    fn elect_one_async_proxy_fence_does_not_leak_to_separate_elect_one() {
        let launch = sample_launch(false, 1);
        let elect_guard = LinearCmp {
            lhs: LinearExpr::single_var(1, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let make_tma_store = || CoreInst::TmaStore {
            span: TmaGlobalSpan::Linear {
                buf_id: 2,
                coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                width_elems: 8,
                addr_width: AddrWidth::U64Offset,
                transfer_bytes: 16,
            },
            src_region_id: 0,
            src_byte_offset: LinearExpr::constant(0),
        };

        // Separate ElectOne blocks: fence in block 1 must NOT authorize TmaStore in block 2.
        let leaky_prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: elect_guard.duplicate(),
                    body: vec![CoreStmt::Inst {
                        site_id: 4,
                        inst: CoreInst::FenceProxyAsyncShared,
                    }],
                },
                CoreStmt::ElectOne {
                    site_id: 5,
                    guard: elect_guard.duplicate(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 6,
                            inst: make_tma_store(),
                        },
                        CoreStmt::Inst {
                            site_id: 7,
                            inst: CoreInst::BulkCommit,
                        },
                        CoreStmt::Inst {
                            site_id: 8,
                            inst: CoreInst::BulkWaitGroup {
                                max_pending: 0,
                                read_only: false,
                            },
                        },
                    ],
                },
            ],
        };
        let err_leak = emit_verified_obligations(&leaky_prog.body, &launch)
            .expect_err("proxy fence in one ElectOne must not leak to another ElectOne");
        assert_eq!(err_leak.kind, ViolationKind::MissingAsyncProxyFence);
        assert_eq!(err_leak.site_id, 6);

        // Same ElectOne block: FenceProxyAsyncShared followed by TmaStore must succeed.
        let scoped_prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::ElectOne {
                    site_id: 3,
                    guard: elect_guard,
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 4,
                            inst: CoreInst::FenceProxyAsyncShared,
                        },
                        CoreStmt::Inst {
                            site_id: 6,
                            inst: make_tma_store(),
                        },
                        CoreStmt::Inst {
                            site_id: 7,
                            inst: CoreInst::BulkCommit,
                        },
                        CoreStmt::Inst {
                            site_id: 8,
                            inst: CoreInst::BulkWaitGroup {
                                max_pending: 0,
                                read_only: false,
                            },
                        },
                    ],
                },
            ],
        };
        emit_verified_obligations(&scoped_prog.body, &launch)
            .expect("proxy fence and TmaStore in the same ElectOne must pass");
    }

    #[test]
    fn reinitializing_pending_mbarrier_is_rejected() {
        let launch = sample_launch(false, 1);
        let prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::MbarrierInit {
                        mb_id: 0,
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        span_bytes: 8,
                        expected_arrivals: 256,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::MbarrierInitFence,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::MbarrierArriveExpectTx {
                        mb_id: 0,
                        tx_bytes: 16,
                    },
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::MbarrierInit {
                        mb_id: 0,
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        span_bytes: 8,
                        expected_arrivals: 256,
                    },
                },
            ],
        };
        let err = emit_verified_obligations(&prog.body, &launch)
            .expect_err("re-initializing an in-flight mbarrier before try_wait must fail");
        assert_eq!(err.kind, ViolationKind::MbarrierUnbalancedOnExit);
        assert_eq!(err.site_id, 4);

        // `state_leq` must enforce `fenced` monotonicity (`inv.fenced && !after.fenced => false`).
        let mut inv_fenced = AbstractState::initial(256);
        inv_fenced.mbs.push(MbarrierState {
            mb_id: 0,
            fenced: true,
            parity: MbarrierParityState::Exact(0),
            expected_arrivals: 1,
            submitted_arrivals: 0,
            expected_tx_bytes: 0,
            submitted_tx_bytes: 0,
            src_bufs: Vec::new(),
            may_writes: Vec::new(),
            must_writes: Vec::new(),
        });
        let mut after_unfenced = inv_fenced.duplicate();
        after_unfenced.mbs[0].fenced = false;
        assert!(
            !state_leq(&after_unfenced, &inv_fenced),
            "unfenced post-loop mbarrier must not satisfy fenced loop invariant"
        );
    }

    #[test]
    fn cluster_store_async_emits_phase_read_and_cp_async_hazards() {
        let launch = sample_launch(false, 2);
        let prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::MbarrierInit {
                        mb_id: 0,
                        region_id: 0,
                        byte_offset: LinearExpr::constant(256),
                        span_bytes: 8,
                        expected_arrivals: 256,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::MbarrierInitFence,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::BarSync,
                },
                // Live shared load in current phase (`phase_reads`).
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::SharedLoad {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                // Committed in-flight `cp.async` (`cp_fifo`).
                CoreStmt::Inst {
                    site_id: 6,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        src_guard: None,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(64),
                        dst_width_bytes: 16,
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 7,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 8,
                    inst: CoreInst::MbarrierArriveExpectTx {
                        mb_id: 0,
                        tx_bytes: 4,
                    },
                },
                // ClusterStoreAsync racing against both `phase_reads` (site 5) and `cp_fifo` (site 6).
                CoreStmt::Inst {
                    site_id: 9,
                    inst: CoreInst::ClusterStoreAsync {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                        mb_id: 0,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                        dest_rank: Some(LinearExpr::constant(1)),
                    },
                },
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::MbarrierTryWait {
                        mb_id: 0,
                        parity: ParityMode::Fixed(0),
                    },
                },
                CoreStmt::Inst {
                    site_id: 11,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
            ],
        };
        let obs = emit_verified_obligations(&prog.body, &launch)
            .expect("ClusterStoreAsync emits shared read and cp.async hazard obligations");
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::SharedAccessDisjoint {
                    site_id: 9,
                    other_site_id: 5,
                    hazard: SharedHazardKind::DataRace,
                    ..
                }
            )),
            "ClusterStoreAsync must emit DataRace hazard against live phase_reads"
        );
        assert!(
            obs.iter().any(|o| matches!(
                o,
                ArithObligation::SharedAccessDisjoint {
                    site_id: 9,
                    other_site_id: 6,
                    hazard: SharedHazardKind::InFlightAccess,
                    ..
                }
            )),
            "ClusterStoreAsync must emit InFlightAccess hazard against committed cp.async"
        );
    }

    #[test]
    fn hopper_wgmma_warp_specialized_producer_consumer_and_negative_gates() {
        use crate::general::ir::{WgmmaInputKind, WgmmaKind, WgmmaOperandA};

        let mut launch = sample_launch(false, 2);
        launch.target_sm = TargetArch::Sm90a;
        launch.block_threads = 256; // 2 warpgroups: WG0 producer, WG1 consumer

        let wg_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(100, VarScope::WarpgroupUniform),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let wg_kind = WgmmaKind {
            n_dim: 64,
            input: WgmmaInputKind::Bf16,
        };

        // 1. Valid warp-specialized Sm90a kernel: TMA multicast producer in WG0, wgmma + stmatrix consumer in WG1.
        let valid_prog = BodyFixture {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 1,
                    guard: tid_eq_0.duplicate(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 2,
                            inst: CoreInst::MbarrierInit {
                                mb_id: 0,
                                region_id: 2,
                                byte_offset: LinearExpr::constant(0),
                                span_bytes: 8,
                                expected_arrivals: 1,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 3,
                            inst: CoreInst::MbarrierInitFence,
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::If {
                    site_id: 5,
                    cond: BranchCond::linear(wg_eq_0.duplicate()),
                    then_body: vec![
                        CoreStmt::Inst {
                            site_id: 6,
                            inst: CoreInst::SetMaxNReg {
                                regs: 40,
                                is_inc: false,
                            },
                        },
                        CoreStmt::ElectOne {
                            site_id: 7,
                            guard: tid_eq_0.duplicate(),
                            body: vec![
                                CoreStmt::Inst {
                                    site_id: 8,
                                    inst: CoreInst::MbarrierArriveExpectTx {
                                        mb_id: 0,
                                        tx_bytes: 4096,
                                    },
                                },
                                CoreStmt::Inst {
                                    site_id: 9,
                                    inst: CoreInst::TmaLoad {
                                        span: TmaGlobalSpan::TensorMap {
                                            map_id: 0,
                                            coords: vec![
                                                LinearExpr::constant(0),
                                                LinearExpr::constant(0),
                                            ],
                                        },
                                        dst_region_id: 0,
                                        dst_byte_offset: LinearExpr::constant(0),
                                        mb_id: 0,
                                        is_cluster: true,
                                        dest_rank: None,
                                        multicast_mask: Some(0b11),
                                    },
                                },
                            ],
                        },
                    ],
                    else_body: vec![
                        CoreStmt::Inst {
                            site_id: 10,
                            inst: CoreInst::SetMaxNReg {
                                regs: 232,
                                is_inc: true,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 11,
                            inst: CoreInst::MbarrierTryWait {
                                mb_id: 0,
                                parity: ParityMode::Fixed(0),
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 12,
                            inst: CoreInst::WgmmaFence,
                        },
                        CoreStmt::Inst {
                            site_id: 13,
                            inst: CoreInst::WgmmaMmaAsync {
                                wgmma_kind: wg_kind,
                                acc_dtype: DType::F32,
                                op_a: WgmmaOperandA::Shared {
                                    region_id: 0,
                                    byte_offset: LinearExpr::constant(0),
                                    width_bytes: 2048,
                                    swizzle: SwizzleKind::Xor128B,
                                    swizzle_row: None,
                                },
                                b_region_id: 0,
                                b_byte_offset: LinearExpr::constant(2048),
                                b_width_bytes: 2048,
                                b_swizzle: SwizzleKind::Xor128B,
                                b_swizzle_row: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 14,
                            inst: CoreInst::WgmmaCommitGroup,
                        },
                        CoreStmt::Inst {
                            site_id: 15,
                            inst: CoreInst::WgmmaWaitGroup { max_pending: 0 },
                        },
                        CoreStmt::Inst {
                            site_id: 16,
                            inst: CoreInst::NamedBarSync {
                                bar_id: 1,
                                thread_count: 128,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 17,
                            inst: CoreInst::StMatrix {
                                region_id: 1,
                                byte_offset: LinearExpr::constant(0),
                                width_bytes: 16,
                                membermask: 0xffff_ffff,
                                active_lanes_mask: 0xffff_ffff,
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                                tile_rows: 8,
                                row_bytes: 16,
                            },
                        },
                    ],
                },
            ],
        };
        emit_verified_obligations(&valid_prog.body, &launch)
            .expect("valid warp-specialized Sm90a wgmma + multicast + stmatrix must pass");

        // 2. Same program on Sm120a must fail closed (TMA multicast & wgmma require Sm90a).
        let mut sm120_launch = sample_launch(false, 2);
        sm120_launch.target_sm = TargetArch::Sm120a;
        sm120_launch.block_threads = 256;
        let err_arch = emit_verified_obligations(&valid_prog.body, &sm120_launch)
            .expect_err("TMA multicast on Sm120a must be rejected");
        assert_eq!(
            err_arch.kind,
            ViolationKind::TmaMulticastRequiresSm90aCluster
        );

        // 3. Consumer forgetting MbarrierTryWait must fail closed (UninitializedRead / Unbalanced).
        let mut no_wait_prog = BodyFixture {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 1,
                    guard: tid_eq_0.duplicate(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 2,
                            inst: CoreInst::MbarrierInit {
                                mb_id: 0,
                                region_id: 2,
                                byte_offset: LinearExpr::constant(0),
                                span_bytes: 8,
                                expected_arrivals: 1,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 3,
                            inst: CoreInst::MbarrierInitFence,
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::If {
                    site_id: 5,
                    cond: BranchCond::linear(wg_eq_0),
                    then_body: vec![CoreStmt::ElectOne {
                        site_id: 7,
                        guard: tid_eq_0,
                        body: vec![
                            CoreStmt::Inst {
                                site_id: 8,
                                inst: CoreInst::MbarrierArriveExpectTx {
                                    mb_id: 0,
                                    tx_bytes: 4096,
                                },
                            },
                            CoreStmt::Inst {
                                site_id: 9,
                                inst: CoreInst::TmaLoad {
                                    span: TmaGlobalSpan::TensorMap {
                                        map_id: 0,
                                        coords: vec![
                                            LinearExpr::constant(0),
                                            LinearExpr::constant(0),
                                        ],
                                    },
                                    dst_region_id: 0,
                                    dst_byte_offset: LinearExpr::constant(0),
                                    mb_id: 0,
                                    is_cluster: false,
                                    dest_rank: None,
                                    multicast_mask: None,
                                },
                            },
                        ],
                    }],
                    else_body: vec![],
                },
            ],
        };
        let err_unwaited = emit_verified_obligations(&no_wait_prog.body, &launch)
            .expect_err("published mbarrier unconsumed by peer warpgroup must fail closed");
        assert_eq!(err_unwaited.kind, ViolationKind::MbarrierUnbalancedOnExit);

        // 4. Full-CTA BarSync inside warpgroup-partitioned branch must still fail closed.
        no_wait_prog.body.pop();
        no_wait_prog.body.push(CoreStmt::If {
            site_id: 20,
            cond: BranchCond::linear(LinearCmp {
                lhs: LinearExpr::single_var(100, VarScope::WarpgroupUniform),
                op: CmpOp::Eq,
                rhs: LinearExpr::constant(0),
            }),
            then_body: vec![CoreStmt::Inst {
                site_id: 21,
                inst: CoreInst::BarSync,
            }],
            else_body: vec![],
        });
        let err_bar = emit_verified_obligations(&no_wait_prog.body, &launch)
            .expect_err("full-CTA BarSync inside warpgroup branch must fail closed");
        assert_eq!(err_bar.kind, ViolationKind::BarrierDivergence);
    }

    #[test]
    fn partial_named_barrier_and_concurrency_soundness_gates() {
        use crate::general::ir::{WgmmaInputKind, WgmmaKind, WgmmaOperandA};

        let mut launch_2wg = sample_launch(false, 1);
        launch_2wg.target_sm = TargetArch::Sm90a;
        launch_2wg.block_threads = 256;

        let wg_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(100, VarScope::WarpgroupUniform),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };

        // A. Partial `NamedBarSync(1, 128)` inside WG0 MUST NOT clear CTA-wide `phase_writes`:
        //    concurrent WG1 `SharedLoad [0]` must still emit a `DataRace` obligation at offset 0.
        let race_prog = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::If {
                    site_id: 3,
                    cond: BranchCond::linear(wg_eq_0.duplicate()),
                    then_body: vec![
                        CoreStmt::Inst {
                            site_id: 4,
                            inst: CoreInst::SharedStore {
                                region_id: 0,
                                byte_offset: LinearExpr::constant(0),
                                width_bytes: 16,
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 5,
                            inst: CoreInst::NamedBarSync {
                                bar_id: 1,
                                thread_count: 128,
                            },
                        },
                    ],
                    else_body: vec![CoreStmt::Inst {
                        site_id: 6,
                        inst: CoreInst::SharedLoad {
                            region_id: 0,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 16,
                            swizzle: SwizzleKind::Linear,
                            swizzle_row: None,
                        },
                    }],
                },
            ],
        };
        let obs_race = emit_verified_obligations(&race_prog.body, &launch_2wg)
            .expect("partial named barrier must emit cross-WG DataRace VC");
        assert!(
            obs_race.iter().any(|o| matches!(
                o,
                ArithObligation::SharedAccessDisjoint {
                    hazard: SharedHazardKind::DataRace,
                    region_id: 0,
                    other_site_id: 6,
                    ..
                }
            )),
            "partial NamedBarSync(1, 128) in WG0 must not hide cross-WG DataRace against WG1 load"
        );

        // B. 384-thread 3-WG `if (wg < 1)` partitioning: WG0 = 128 producer, WG1..2 = 256 consumer
        //    with `bar.sync 1, 256` MUST pass.
        let mut launch_3wg = sample_launch(false, 1);
        launch_3wg.target_sm = TargetArch::Sm90a;
        launch_3wg.block_threads = 384;
        let wg_lt_1 = LinearCmp {
            lhs: LinearExpr::single_var(100, VarScope::WarpgroupUniform),
            op: CmpOp::Lt,
            rhs: LinearExpr::constant(1),
        };
        let prog_3wg = BodyFixture {
            body: vec![CoreStmt::If {
                site_id: 10,
                cond: BranchCond::linear(wg_lt_1),
                then_body: vec![
                    CoreStmt::Inst {
                        site_id: 11,
                        inst: CoreInst::SetMaxNReg {
                            regs: 40,
                            is_inc: false,
                        },
                    },
                    CoreStmt::Inst {
                        site_id: 12,
                        inst: CoreInst::NamedBarSync {
                            bar_id: 2,
                            thread_count: 128,
                        },
                    },
                ],
                else_body: vec![
                    CoreStmt::Inst {
                        site_id: 13,
                        inst: CoreInst::SetMaxNReg {
                            regs: 168,
                            is_inc: true,
                        },
                    },
                    CoreStmt::Inst {
                        site_id: 14,
                        inst: CoreInst::NamedBarSync {
                            bar_id: 1,
                            thread_count: 256,
                        },
                    },
                ],
            }],
        };
        emit_verified_obligations(&prog_3wg.body, &launch_3wg)
            .expect("384-thread 3-WG partition with 256-thread consumer NamedBarSync must pass");

        // C. `mbarrier.init [mb], 128` with only 1 arrival (`ElectOne`) MUST fail at `try_wait`.
        let under_arrive = BodyFixture {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 20,
                    guard: tid_eq_0.duplicate(),
                    body: vec![CoreStmt::Inst {
                        site_id: 21,
                        inst: CoreInst::MbarrierInit {
                            mb_id: 0,
                            region_id: 2,
                            byte_offset: LinearExpr::constant(0),
                            span_bytes: 8,
                            expected_arrivals: 128,
                        },
                    }],
                },
                CoreStmt::Inst {
                    site_id: 22,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::ElectOne {
                    site_id: 23,
                    guard: tid_eq_0.duplicate(),
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 24,
                            inst: CoreInst::MbarrierArriveExpectTx {
                                mb_id: 0,
                                tx_bytes: 4096,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 25,
                            inst: CoreInst::TmaLoad {
                                span: TmaGlobalSpan::TensorMap {
                                    map_id: 0,
                                    coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                                },
                                dst_region_id: 0,
                                dst_byte_offset: LinearExpr::constant(0),
                                mb_id: 0,
                                is_cluster: false,
                                dest_rank: None,
                                multicast_mask: None,
                            },
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 26,
                    inst: CoreInst::MbarrierTryWait {
                        mb_id: 0,
                        parity: ParityMode::Fixed(0),
                    },
                },
            ],
        };
        let err_under = emit_verified_obligations(&under_arrive.body, &launch_2wg)
            .expect_err("under-arrived mbarrier must fail closed");
        assert_eq!(err_under.kind, ViolationKind::MbarrierUnbalancedOnExit);
        assert_eq!(err_under.site_id, 26);

        // D. `wgmma_fenced` resets on `WgmmaWaitGroup` (while back-to-back fenced `WgmmaMmaAsync` passes).
        let mut launch_1wg = sample_launch(false, 1);
        launch_1wg.target_sm = TargetArch::Sm90a;
        launch_1wg.block_threads = 128;
        let wg_kind = WgmmaKind {
            n_dim: 64,
            input: WgmmaInputKind::Bf16,
        };
        let mk_wgmma = |sid: u32| CoreStmt::Inst {
            site_id: sid,
            inst: CoreInst::WgmmaMmaAsync {
                wgmma_kind: wg_kind,
                acc_dtype: DType::F32,
                op_a: WgmmaOperandA::Registers,
                b_region_id: 0,
                b_byte_offset: LinearExpr::constant(0),
                b_width_bytes: 2048,
                b_swizzle: SwizzleKind::Xor128B,
                b_swizzle_row: None,
            },
        };
        let pipelined_ok = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 30,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 2048,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 31,
                    inst: CoreInst::FenceProxyAsyncShared,
                },
                CoreStmt::Inst {
                    site_id: 32,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 33,
                    inst: CoreInst::WgmmaFence,
                },
                mk_wgmma(34),
                mk_wgmma(35),
                CoreStmt::Inst {
                    site_id: 36,
                    inst: CoreInst::WgmmaCommitGroup,
                },
                CoreStmt::Inst {
                    site_id: 37,
                    inst: CoreInst::WgmmaWaitGroup { max_pending: 0 },
                },
            ],
        };
        emit_verified_obligations(&pipelined_ok.body, &launch_1wg)
            .expect("back-to-back WgmmaMmaAsync within one fenced group must pass");

        let mut missing_second_fence = pipelined_ok;
        missing_second_fence.body.push(mk_wgmma(38));
        missing_second_fence.body.push(CoreStmt::Inst {
            site_id: 39,
            inst: CoreInst::WgmmaCommitGroup,
        });
        missing_second_fence.body.push(CoreStmt::Inst {
            site_id: 40,
            inst: CoreInst::WgmmaWaitGroup { max_pending: 0 },
        });
        let err_fence = emit_verified_obligations(&missing_second_fence.body, &launch_1wg)
            .expect_err("WgmmaMmaAsync after WgmmaWaitGroup without re-fencing must fail");
        assert_eq!(err_fence.kind, ViolationKind::WgmmaMissingFence);
        assert_eq!(err_fence.site_id, 38);

        // E. Contradictory `SetMaxNReg` `inc` then `dec` in the same warpgroup branch must fail.
        let bad_reg = BodyFixture {
            body: vec![
                CoreStmt::Inst {
                    site_id: 50,
                    inst: CoreInst::SetMaxNReg {
                        regs: 168,
                        is_inc: true,
                    },
                },
                CoreStmt::Inst {
                    site_id: 51,
                    inst: CoreInst::SetMaxNReg {
                        regs: 40,
                        is_inc: false,
                    },
                },
            ],
        };
        let err_reg = emit_verified_obligations(&bad_reg.body, &launch_1wg)
            .expect_err("contradictory SetMaxNReg inc then dec must fail closed");
        assert_eq!(err_reg.kind, ViolationKind::InvalidSetMaxNReg);
        assert_eq!(err_reg.site_id, 51);
    }

    #[test]
    fn multi_wg_looped_mbarrier_ring_and_negative_gates() {
        use crate::general::ir::WgmmaInputKind;

        let mut launch_3wg = sample_launch(false, 1);
        launch_3wg.target_sm = TargetArch::Sm90a;
        launch_3wg.block_threads = 384;
        launch_3wg.warpgroup_id_var = Some(100);
        launch_3wg.tensor_maps = vec![TensorMapContract {
            map_id: 0,
            buf_id: 2,
            elem_bytes: 2,
            dims: vec![LinearExpr::constant(64), LinearExpr::constant(64)],
            box_dims: vec![64, 64],
            elem_strides: vec![1, 1],
            tile_bytes: 8192,
            swizzle: SwizzleKind::Linear,
            oob_zero_fill: false,
        }];
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let wg_eq = |k: i64| LinearCmp {
            lhs: LinearExpr::single_var(100, VarScope::WarpgroupUniform),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(k),
        };
        let mk_loop_bound = || LoopBound {
            iv_var_id: 200,
            iv_scope: VarScope::CtaUniform,
            iv_coeff: 1,
            op: CmpOp::Lt,
            bound: LinearExpr::constant(4),
            init: LinearExpr::constant(0),
            step: 1,
            min_repr: 0,
            max_repr: 1024,
            body_guard: None,
            toggle_var_id: None,
            stage_var_shifts: Vec::new(),
        };
        let loop_cond = || {
            BranchCond::linear(LinearCmp {
                lhs: LinearExpr::single_var(200, VarScope::CtaUniform),
                op: CmpOp::Lt,
                rhs: LinearExpr::constant(4),
            })
        };
        let mk_consumer_loop = |base_site: u32, wait_wgmma: bool, arrive_empty: bool| {
            let mut body = vec![
                CoreStmt::Inst {
                    site_id: base_site,
                    inst: CoreInst::MbarrierTryWait {
                        mb_id: 0,
                        parity: ParityMode::Toggle,
                    },
                },
                CoreStmt::Inst {
                    site_id: base_site + 1,
                    inst: CoreInst::WgmmaFence,
                },
                CoreStmt::Inst {
                    site_id: base_site + 2,
                    inst: CoreInst::WgmmaMmaAsync {
                        wgmma_kind: WgmmaKind {
                            n_dim: 64,
                            input: WgmmaInputKind::Bf16,
                        },
                        acc_dtype: DType::F32,
                        op_a: WgmmaOperandA::Shared {
                            region_id: 0,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 8192,
                            swizzle: SwizzleKind::Linear,
                            swizzle_row: None,
                        },
                        b_region_id: 0,
                        b_byte_offset: LinearExpr::constant(0),
                        b_width_bytes: 8192,
                        b_swizzle: SwizzleKind::Linear,
                        b_swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: base_site + 3,
                    inst: CoreInst::WgmmaCommitGroup,
                },
            ];
            if wait_wgmma {
                body.push(CoreStmt::Inst {
                    site_id: base_site + 4,
                    inst: CoreInst::WgmmaWaitGroup { max_pending: 0 },
                });
            }
            if arrive_empty {
                body.push(CoreStmt::Inst {
                    site_id: base_site + 5,
                    inst: CoreInst::MbarrierArrive { mb_id: 1, count: 1 },
                });
            }
            if !wait_wgmma {
                body.push(CoreStmt::Inst {
                    site_id: base_site + 6,
                    inst: CoreInst::WgmmaWaitGroup { max_pending: 0 },
                });
            }
            CoreStmt::Loop {
                site_id: base_site + 10,
                loop_kind: GeneralLoopKind::While,
                cond: loop_cond(),
                bound: Some(mk_loop_bound()),
                body,
            }
        };
        let build_3wg_prog = |prod_wait_empty: bool, wg1_wait_wgmma: bool, wg2_arrive: bool| {
            let mut prod_body = Vec::new();
            if prod_wait_empty {
                prod_body.push(CoreStmt::Inst {
                    site_id: 20,
                    inst: CoreInst::MbarrierTryWait {
                        mb_id: 1,
                        parity: ParityMode::ToggleInverted,
                    },
                });
            }
            prod_body.push(CoreStmt::ElectOne {
                site_id: 21,
                guard: tid_eq_0.duplicate(),
                body: vec![
                    CoreStmt::Inst {
                        site_id: 22,
                        inst: CoreInst::MbarrierArriveExpectTx {
                            mb_id: 0,
                            tx_bytes: 8192,
                        },
                    },
                    CoreStmt::Inst {
                        site_id: 23,
                        inst: CoreInst::TmaLoad {
                            span: TmaGlobalSpan::TensorMap {
                                map_id: 0,
                                coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                            },
                            dst_region_id: 0,
                            dst_byte_offset: LinearExpr::constant(0),
                            mb_id: 0,
                            is_cluster: false,
                            dest_rank: None,
                            multicast_mask: None,
                        },
                    },
                ],
            });
            BodyFixture {
                body: vec![
                    CoreStmt::ElectOne {
                        site_id: 1,
                        guard: tid_eq_0.duplicate(),
                        body: vec![
                            CoreStmt::Inst {
                                site_id: 2,
                                inst: CoreInst::MbarrierInit {
                                    mb_id: 0,
                                    region_id: 2,
                                    byte_offset: LinearExpr::constant(0),
                                    span_bytes: 8,
                                    expected_arrivals: 1,
                                },
                            },
                            CoreStmt::Inst {
                                site_id: 3,
                                inst: CoreInst::MbarrierInit {
                                    mb_id: 1,
                                    region_id: 2,
                                    byte_offset: LinearExpr::constant(64),
                                    span_bytes: 8,
                                    expected_arrivals: 256,
                                },
                            },
                        ],
                    },
                    CoreStmt::Inst {
                        site_id: 4,
                        inst: CoreInst::BarSync,
                    },
                    CoreStmt::If {
                        site_id: 10,
                        cond: BranchCond::linear(wg_eq(0)),
                        then_body: vec![CoreStmt::Loop {
                            site_id: 19,
                            loop_kind: GeneralLoopKind::While,
                            cond: loop_cond(),
                            bound: Some(mk_loop_bound()),
                            body: prod_body,
                        }],
                        else_body: vec![CoreStmt::If {
                            site_id: 30,
                            cond: BranchCond::linear(wg_eq(1)),
                            then_body: vec![mk_consumer_loop(40, wg1_wait_wgmma, true)],
                            else_body: vec![mk_consumer_loop(60, true, wg2_arrive)],
                        }],
                    },
                ],
            }
        };

        // 1. Valid 3-WG looped producer/2-consumer mbarrier ring passes.
        emit_verified_obligations(&build_3wg_prog(true, true, true).body, &launch_3wg)
            .expect("valid 3-WG looped warp-specialized mbarrier ring must pass");

        // 2. Negative gate 1: Producer missing `ToggleInverted` empty_mb wait must fail.
        let err_no_empty =
            emit_verified_obligations(&build_3wg_prog(false, true, true).body, &launch_3wg)
                .expect_err("producer loop without empty_mb feedback must be rejected");
        assert!(matches!(
            err_no_empty.kind,
            ViolationKind::MbarrierUnbalancedOnExit | ViolationKind::LoopStateNotInductive
        ));

        // 3. Negative gate 2: Consumer signaling empty_mb before wgmma.wait_group 0 must fail.
        let err_early_rel =
            emit_verified_obligations(&build_3wg_prog(true, false, true).body, &launch_3wg)
                .expect_err("consumer empty_mb arrive before wgmma.wait_group 0 must be rejected");
        assert_eq!(
            err_early_rel.kind,
            ViolationKind::MbarrierArriveBeforeWgmmaWait
        );

        // 4. Negative gate 3: Only 1 of 2 consumer WGs arriving (128 != 256) must fail.
        let err_partial =
            emit_verified_obligations(&build_3wg_prog(true, true, false).body, &launch_3wg)
                .expect_err("only 1 of 2 consumer WGs arriving (128 != 256) must be rejected");
        assert_eq!(err_partial.kind, ViolationKind::MbarrierUnbalancedOnExit);

        // 5. Middle-producer 3-WG order (`wg==0` consumer1, `wg==1` producer, `wg==2` consumer2)
        //    must sum releases across both non-adjacent consumers (`128 + 128 == 256`) and pass,
        //    while rejecting partial release (`128 != 256`).
        let build_mid_prod = |wg2_arrive: bool| {
            let mut base = build_3wg_prog(true, true, wg2_arrive);
            let CoreStmt::If {
                then_body: prod_arm,
                else_body,
                ..
            } = base.body.pop().unwrap()
            else {
                panic!("expected outer If");
            };
            let CoreStmt::If {
                then_body: cons1_arm,
                else_body: cons2_arm,
                ..
            } = else_body.into_iter().next().unwrap()
            else {
                panic!("expected inner If");
            };
            base.body.push(CoreStmt::If {
                site_id: 10,
                cond: BranchCond::linear(wg_eq(0)),
                then_body: cons1_arm,
                else_body: vec![CoreStmt::If {
                    site_id: 30,
                    cond: BranchCond::linear(wg_eq(1)),
                    then_body: prod_arm,
                    else_body: cons2_arm,
                }],
            });
            base
        };
        emit_verified_obligations(&build_mid_prod(true).body, &launch_3wg)
            .expect("middle-producer 3-WG order must sum both consumers and pass");
        let err_mid_partial = emit_verified_obligations(&build_mid_prod(false).body, &launch_3wg)
            .expect_err("middle-producer 3-WG with only 128/256 consumer arrivals must fail");
        assert_eq!(
            err_mid_partial.kind,
            ViolationKind::MbarrierUnbalancedOnExit
        );

        // 6. Shared 256-thread (2-WG) consumer arm (`wg == 0` producer, `else` 256-thread consumer
        //    arriving once per thread = 256) must preserve active_threads=256 inside its loop.
        let mut shared_2wg = build_3wg_prog(true, true, true);
        let CoreStmt::If {
            then_body: prod_arm,
            ..
        } = shared_2wg.body.pop().unwrap()
        else {
            panic!("expected outer If");
        };
        shared_2wg.body.push(CoreStmt::If {
            site_id: 10,
            cond: BranchCond::linear(wg_eq(0)),
            then_body: prod_arm,
            else_body: vec![mk_consumer_loop(40, true, true)],
        });
        emit_verified_obligations(&shared_2wg.body, &launch_3wg)
            .expect("256-thread 2-WG shared consumer loop must preserve active_threads=256");
    }

    #[test]
    fn multigpu_cross_rank_barriers_multimem_alias_and_remote_put_invariants() {
        let mut mc_launch = LaunchContract {
            target_sm: TargetArch::Sm90a,
            cuda_minor_version: 0,
            block_threads: 256,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 49_152,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl_enabled: false,
            buffers: vec![
                BufferContract {
                    buf_id: 0,
                    writable: false,
                    pdl_dependent: false,
                    null_slot_protected: false,
                    elem_bytes: 2,
                    dims: vec![LinearExpr::constant(1024), LinearExpr::constant(8)],
                },
                BufferContract {
                    buf_id: 1,
                    writable: true,
                    pdl_dependent: false,
                    null_slot_protected: false,
                    elem_bytes: 2,
                    dims: vec![LinearExpr::constant(1024), LinearExpr::constant(8)],
                },
            ],
            entry_params: vec![
                EntryParamContract {
                    param_idx: 0,
                    bound_buf_id: Some(0),
                    is_tensor_map: false,
                    view_kind: BufferViewKind::Multicast,
                },
                EntryParamContract {
                    param_idx: 1,
                    bound_buf_id: Some(1),
                    is_tensor_map: false,
                    view_kind: BufferViewKind::Multicast,
                },
                EntryParamContract {
                    param_idx: 2,
                    bound_buf_id: Some(1),
                    is_tensor_map: false,
                    view_kind: BufferViewKind::DefaultOrLocal,
                },
            ],
            shared_regions: Vec::new(),
            tensor_maps: Vec::new(),
            warpgroup_id_var: None,
            warp_id_var: None,
            world_size: Some(LinearExpr::constant(8)),
            rank_var: Some(20),
            sync_channels: vec![SyncChannelContract {
                channel_id: 0,
                max_ctas: 64,
                uses_multicast: true,
            }],
        };

        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let cta_x = LinearExpr::single_var(1, VarScope::WorldUniform);

        let build_nvls_prog =
            |include_exit_bar: bool, include_alias_fence: bool, include_commit: bool| {
                let mut body = vec![
                    CoreStmt::ElectOne {
                        site_id: 1,
                        guard: tid_eq_0.duplicate(),
                        body: vec![
                            CoreStmt::Inst {
                                site_id: 2,
                                inst: CoreInst::CrossRankArrive {
                                    channel_id: 0,
                                    sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                                    cta_coord: cta_x.duplicate(),
                                    scope: AtomicScope::Sys,
                                    is_release: true,
                                    epoch_step: 1,
                                    active_lanes: None,
                                    lane_var_id: None,
                                },
                            },
                            CoreStmt::Inst {
                                site_id: 3,
                                inst: CoreInst::CrossRankWait {
                                    channel_id: 0,
                                    sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                                    cta_coord: cta_x.duplicate(),
                                    scope: AtomicScope::Sys,
                                    is_acquire: true,
                                    epoch_step: 1,
                                    active_lanes: None,
                                    lane_var_id: None,
                                },
                            },
                        ],
                    },
                    CoreStmt::Inst {
                        site_id: 4,
                        inst: CoreInst::BarSync,
                    },
                    CoreStmt::Inst {
                        site_id: 5,
                        inst: CoreInst::GlobalLoad {
                            buf_id: 0,
                            coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                            width_elems: 8,
                            addr_width: AddrWidth::U64Offset,
                            cache_hint: CacheHint::None,
                            is_multimem_reduce: true,
                            is_cross_rank: true,
                        },
                    },
                    CoreStmt::Inst {
                        site_id: 6,
                        inst: CoreInst::GlobalStore {
                            buf_id: 1,
                            coords: vec![LinearExpr::constant(0), LinearExpr::constant(0)],
                            width_elems: 8,
                            addr_width: AddrWidth::U64Offset,
                            atomic: None,
                            slot_expr: None,
                            store_mode: GlobalStoreMode::Multicast,
                            is_cross_rank: true,
                        },
                    },
                ];
                if include_exit_bar {
                    body.push(CoreStmt::Inst {
                        site_id: 7,
                        inst: CoreInst::BarSync,
                    });
                    let mut exit_elect = vec![
                        CoreStmt::Inst {
                            site_id: 8,
                            inst: CoreInst::CrossRankArrive {
                                channel_id: 0,
                                sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                                cta_coord: cta_x.duplicate(),
                                scope: AtomicScope::Sys,
                                is_release: true,
                                epoch_step: 2,
                                active_lanes: None,
                                lane_var_id: None,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 9,
                            inst: CoreInst::CrossRankWait {
                                channel_id: 0,
                                sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                                cta_coord: cta_x.duplicate(),
                                scope: AtomicScope::Sys,
                                is_acquire: true,
                                epoch_step: 2,
                                active_lanes: None,
                                lane_var_id: None,
                            },
                        },
                    ];
                    if include_commit {
                        exit_elect.push(CoreStmt::Inst {
                            site_id: 10,
                            inst: CoreInst::StepEpochCommit {
                                channel_id: 0,
                                cta_coord: cta_x.duplicate(),
                                epoch_step: 2,
                            },
                        });
                    }
                    body.push(CoreStmt::ElectOne {
                        site_id: 11,
                        guard: tid_eq_0.duplicate(),
                        body: exit_elect,
                    });
                    body.push(CoreStmt::Inst {
                        site_id: 12,
                        inst: CoreInst::BarSync,
                    });
                }
                if include_alias_fence {
                    body.push(CoreStmt::Inst {
                        site_id: 13,
                        inst: CoreInst::FenceProxyAlias,
                    });
                }
                body.push(CoreStmt::Inst {
                    site_id: 14,
                    inst: CoreInst::Return,
                });
                BodyFixture { body }
            };

        let obs = emit_verified_obligations(&build_nvls_prog(true, true, true).body, &mc_launch)
            .expect("valid NVLS multimem kernel passes");
        assert!(obs.iter().any(|o| matches!(
            o,
            ArithObligation::GlobalAccessDisjoint {
                site_id: 6,
                broadcast_rank_axis: true,
                ..
            }
        )));

        assert_eq!(
            emit_verified_obligations(&build_nvls_prog(false, true, true).body, &mc_launch)
                .unwrap_err()
                .kind,
            ViolationKind::CrossRankBarrierMissingPreCtaSync
        );
        assert_eq!(
            emit_verified_obligations(&build_nvls_prog(false, false, true).body, &mc_launch)
                .unwrap_err()
                .kind,
            ViolationKind::UnsynchronizedCrossRankAccessOnExit
        );
        assert_eq!(
            emit_verified_obligations(&build_nvls_prog(true, false, true).body, &mc_launch)
                .unwrap_err()
                .kind,
            ViolationKind::MissingProxyAliasFence
        );
        assert_eq!(
            emit_verified_obligations(&build_nvls_prog(true, true, false).body, &mc_launch)
                .unwrap_err()
                .kind,
            ViolationKind::MissingOrMismatchedEpochCommit
        );

        // Rank-divergent cross-rank barrier (`if (rank == 0)`) must fail closed.
        let rank_div = BodyFixture {
            body: vec![CoreStmt::If {
                site_id: 20,
                cond: BranchCond::linear(LinearCmp {
                    lhs: LinearExpr::single_var(20, VarScope::CtaUniform),
                    op: CmpOp::Eq,
                    rhs: LinearExpr::constant(0),
                }),
                then_body: vec![CoreStmt::ElectOne {
                    site_id: 21,
                    guard: tid_eq_0.duplicate(),
                    body: vec![CoreStmt::Inst {
                        site_id: 22,
                        inst: CoreInst::CrossRankArrive {
                            channel_id: 0,
                            sync_kind: CrossRankSyncKind::ElectedMulticastCounter,
                            cta_coord: cta_x.duplicate(),
                            scope: AtomicScope::Sys,
                            is_release: true,
                            epoch_step: 1,
                            active_lanes: None,
                            lane_var_id: None,
                        },
                    }],
                }],
                else_body: Vec::new(),
            }],
        };
        assert_eq!(
            emit_verified_obligations(&rank_div.body, &mc_launch)
                .unwrap_err()
                .kind,
            ViolationKind::CrossRankBarrierDivergence
        );

        // Mixing PeerTable and Multicast in one entry must fail closed.
        mc_launch.entry_params.push(EntryParamContract {
            param_idx: 3,
            bound_buf_id: Some(0),
            is_tensor_map: false,
            view_kind: BufferViewKind::PeerTable,
        });
        assert_eq!(
            emit_verified_obligations(&build_nvls_prog(true, true, true).body, &mc_launch)
                .unwrap_err()
                .kind,
            ViolationKind::MixedPeerAndMulticastViews
        );
    }
}
