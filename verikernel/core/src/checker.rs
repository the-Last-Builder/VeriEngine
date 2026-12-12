//! Verus-verified structured executable certified verification-condition generator operating
//! directly over `CoreProgram` (`Vec<CoreStmt>`) and `LaunchContract`.
use crate::ir::{
    dup_linear_exprs, dup_opt_linear_cmp, dup_opt_linear_expr, duplicate_guards, AddrWidth,
    ArithObligation, AtomicOp, AtomicScope, BranchCond, BufferContract, CacheHint, CheckDomain,
    CmpOp, CoreInst, CoreProgram, CoreStmt, DType, LaunchContract, LinearCmp, LinearExpr,
    LinearTerm, LoopBound, LoopKind, MmaKind, ParityMode, SharedHazardKind, SharedRegionContract,
    SharedWriteSpec, SwizzleKind, TargetArch, TensorMapContract, TmaGlobalSpan, VarScope,
    Violation, ViolationKind,
};
#[cfg(verus_only)]
use crate::ir::{guards_eq, linear_expr_eq, loop_bound_eq, loop_bound_valid, opt_linear_expr_eq};
use crate::lifting::{check_mma_collective, check_shfl_collective};
use crate::swizzle::check_swizzle_layout;
use vstd::prelude::*;

verus! {

/// Fail-closed parity state for a single `mbarrier` object.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MbarrierParityState {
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
struct PhaseWrite {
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
    may_writes: Vec<PhaseWrite>,
    must_writes: Vec<PhaseWrite>,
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

/// Per-`mbarrier` CTA/cluster tracking state (tx counts use checked non-saturating arithmetic).
#[derive(PartialEq, Eq, Debug)]
struct MbarrierState {
    mb_id: u32,
    fenced: bool,
    parity: MbarrierParityState,
    expected_tx_bytes: u32,
    submitted_tx_bytes: u32,
    may_writes: Vec<PhaseWrite>,
    must_writes: Vec<PhaseWrite>,
}

/// Recorded 2D global memory access on a writable buffer for grid-wide DRF discharge.
#[derive(PartialEq, Eq, Debug)]
struct GlobalAccess {
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    row: LinearExpr,
    col: LinearExpr,
    width_elems: u32,
    guards: Vec<LinearCmp>,
    is_cp_async: bool,
    atomic: Option<(AtomicOp, AtomicScope)>,
}

/// Recorded N-D tensor-map TMA global box access on a writable buffer for grid-wide DRF discharge.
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
    atomic: Option<(AtomicOp, AtomicScope)>,
}

/// Abstract verification state separating per-thread async state (`pdl_waited`, `terminated`,
/// `open_cp`, `cp_fifo`) from CTA-shared/TMA footprint state (`mbs`, `mbarrier_slots`,
/// `open_bulk`, `bulk_fifo`, `phase_reads`, `unbarriered_waits`, `phase_writes`, `waited_writes`,
/// `completed_writes`) and control-flow uniformity flags.
#[derive(PartialEq, Eq, Debug)]
struct AbstractState {
    pdl_waited: bool,
    terminated: bool,
    in_uniform_ctx: bool,
    in_elect_one: bool,
    elect_guard: Option<LinearCmp>,
    in_divergent_if: bool,
    open_cp: CpGroup,
    cp_fifo: Vec<CpGroup>,
    open_bulk: Vec<SharedFootprint>,
    open_bulk_bufs: Vec<u32>,
    bulk_fifo: Vec<BulkGroup>,
    mbs: Vec<MbarrierState>,
    mbarrier_slots: Vec<SharedFootprint>,
    phase_reads: Vec<SharedFootprint>,
    unbarriered_waits: Vec<SharedFootprint>,
    phase_writes: Vec<PhaseWrite>,
    waited_writes: Vec<PhaseWrite>,
    completed_writes: Vec<PhaseWrite>,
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

pub open spec fn launch_contract_valid(launch: &LaunchContract) -> bool {
    launch.block_threads > 0 && launch.block_threads <= 1024 && launch.block_threads % 32 == 0 && (
    launch.static_smem_bytes as int) + (launch.dynamic_smem_bytes as int) <= (
    launch.max_smem_limit as int) && (launch.cluster_ctas <= 8 || launch.non_portable_cluster_optin)
}

pub open spec fn vec_u32_contains(v: Seq<u32>, target: u32) -> bool {
    exists|i: int| 0 <= i < v.len() && #[trigger] v[i] == target
}

spec fn spec_region_has_completed_write(st: &AbstractState, region_id: u32) -> bool {
    exists|i: int|
        0 <= i < st.completed_writes@.len() && (#[trigger] st.completed_writes@[i]).region_id
            == region_id
}

spec fn spec_exit_balanced(st: &AbstractState) -> bool {
    st.open_cp.may_writes@.len() == 0 && st.cp_fifo@.len() == 0 && st.open_bulk@.len() == 0 && (
    forall|b: int| 0 <= b < st.bulk_fifo@.len() ==> (#[trigger] st.bulk_fifo@[b]).read_only_waited)
        && (forall|i: int|
        0 <= i < st.mbs@.len() ==> (#[trigger] st.mbs@[i]).expected_tx_bytes == 0
            && st.mbs@[i].submitted_tx_bytes == 0)
}

/// Maximum structured control-flow nesting depth accepted by `verikernel-core`.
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

fn phase_write_to_fp(pw: &PhaseWrite) -> (res: SharedFootprint) {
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

fn dup_phase_write(pw: &PhaseWrite) -> (res: PhaseWrite) {
    PhaseWrite {
        region_id: pw.region_id,
        is_async: pw.is_async,
        owner_mb: pw.owner_mb,
        atomic_op: pw.atomic_op,
        pre_bar_proxy_fenced: pw.pre_bar_proxy_fenced,
        async_proxy_ready: pw.async_proxy_ready,
        spec: pw.spec.duplicate(),
    }
}

fn dup_phase_writes(pws: &Vec<PhaseWrite>) -> (res: Vec<PhaseWrite>)
    ensures
        res@.len() == pws@.len(),
{
    let mut out: Vec<PhaseWrite> = Vec::new();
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

fn has_phase_write(pws: &Vec<PhaseWrite>, site_id: u32, region_id: u32) -> (res: bool) {
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if pws[i].spec.site_id == site_id && pws[i].region_id == region_id {
            return true;
        }
        i = i + 1;
    }
    false
}

fn find_phase_write(pws: &Vec<PhaseWrite>, site_id: u32, region_id: u32) -> (res: Option<usize>)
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
        if pws[i].spec.site_id == site_id && pws[i].region_id == region_id {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn has_region_write(pws: &Vec<PhaseWrite>, region_id: u32) -> (res: bool)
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
    pws: &Vec<PhaseWrite>,
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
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
            && pws[i].spec.byte_offset.structural_eq(byte_offset) {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

fn push_phase_write_exact(pws: &mut Vec<PhaseWrite>, pw: PhaseWrite) {
    match find_phase_write_exact(pws, pw.spec.site_id, pw.region_id, &pw.spec.byte_offset) {
        Some(idx) => {
            let merged = PhaseWrite {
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

fn merge_phase_writes_exact(dst: &mut Vec<PhaseWrite>, src: &Vec<PhaseWrite>) {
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

fn phase_writes_subset_exact(sub: &Vec<PhaseWrite>, sup: &Vec<PhaseWrite>) -> (res: bool) {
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
        ).is_none() {
            return false;
        }
        i = i + 1;
    }
    true
}

fn must_writes_subset_exact(inv: &Vec<PhaseWrite>, after: &Vec<PhaseWrite>) -> (res: bool) {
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

fn push_phase_write_unique(pws: &mut Vec<PhaseWrite>, pw: PhaseWrite) {
    match find_phase_write(pws, pw.spec.site_id, pw.region_id) {
        Some(idx) => {
            // Preserve the strongest proxy-fenced flag when merging identical sites across branches.
            let merged = PhaseWrite {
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

fn merge_phase_writes(dst: &mut Vec<PhaseWrite>, src: &Vec<PhaseWrite>) {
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

fn promote_waited_on_barrier(completed: &mut Vec<PhaseWrite>, waited: &Vec<PhaseWrite>) {
    let mut i: usize = 0;
    while i < waited.len()
        invariant
            0 <= i <= waited@.len(),
        decreases waited@.len() - i,
    {
        let w = &waited[i];
        let promoted = PhaseWrite {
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
        ) {
            Some(idx) => {
                let upgraded = PhaseWrite {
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

fn intersect_phase_writes(a: &Vec<PhaseWrite>, b: &Vec<PhaseWrite>) -> (res: Vec<PhaseWrite>) {
    let mut out: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        if let Some(bi) = find_phase_write(b, a[i].spec.site_id, a[i].region_id) {
            let merged = PhaseWrite {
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

fn phase_writes_subset(sub: &Vec<PhaseWrite>, sup: &Vec<PhaseWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < sub.len()
        invariant
            0 <= i <= sub@.len(),
        decreases sub@.len() - i,
    {
        if !has_phase_write(sup, sub[i].spec.site_id, sub[i].region_id) {
            return false;
        }
        i = i + 1;
    }
    true
}

fn must_writes_subset(inv: &Vec<PhaseWrite>, after: &Vec<PhaseWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < inv.len()
        invariant
            0 <= i <= inv@.len(),
        decreases inv@.len() - i,
    {
        match find_phase_write(after, inv[i].spec.site_id, inv[i].region_id) {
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

fn collect_region_write_specs(completed: &Vec<PhaseWrite>, region_id: u32) -> (res: Vec<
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

fn collect_proxy_ready_write_specs(completed: &Vec<PhaseWrite>, region_id: u32) -> (res: Vec<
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

fn mark_completed_proxy_ready(completed: &mut Vec<PhaseWrite>) {
    let mut i: usize = 0;
    while i < completed.len()
        invariant
            0 <= i <= completed@.len(),
        decreases completed@.len() - i,
    {
        let w = &completed[i];
        let next = PhaseWrite {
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

fn mark_pre_bar_proxy_fenced(pws: &mut Vec<PhaseWrite>) {
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        let w = &pws[i];
        let next = PhaseWrite {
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
                expected_tx_bytes: mbs[i].expected_tx_bytes,
                submitted_tx_bytes: mbs[i].submitted_tx_bytes,
                may_writes: dup_phase_writes(&mbs[i].may_writes),
                must_writes: dup_phase_writes(&mbs[i].must_writes),
            },
        );
        i = i + 1;
    }
    out
}

fn clear_sync_phase_writes(pws: &mut Vec<PhaseWrite>) {
    let mut kept: Vec<PhaseWrite> = Vec::new();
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

fn clear_cp_async_phase_writes(pws: &mut Vec<PhaseWrite>) {
    let mut kept: Vec<PhaseWrite> = Vec::new();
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

fn clear_mbarrier_phase_writes(pws: &mut Vec<PhaseWrite>, mb_id: u32) {
    let mut kept: Vec<PhaseWrite> = Vec::new();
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

fn clear_cluster_barrier_phase_writes(pws: &mut Vec<PhaseWrite>, mbs: &Vec<MbarrierState>) {
    let mut kept: Vec<PhaseWrite> = Vec::new();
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
    writes: &Vec<PhaseWrite>,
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
        if !has_phase_write(&base.phase_writes, wt.spec.site_id, wt.region_id) {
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
                if re.region_id == wt.region_id && !has_fp(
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
        if !has_phase_write(&base.phase_writes, we.spec.site_id, we.region_id) {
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

// --- Global DRF Helpers (2D & N-D TMA Box) ---
fn has_global_access(gas: &Vec<GlobalAccess>, site_id: u32, buf_id: u32, is_store: bool) -> (res:
    bool) {
    let mut i: usize = 0;
    while i < gas.len()
        invariant
            0 <= i <= gas@.len(),
        decreases gas@.len() - i,
    {
        if gas[i].site_id == site_id && gas[i].buf_id == buf_id && gas[i].is_store == is_store {
            return true;
        }
        i = i + 1;
    }
    false
}

fn has_global_box(gbox: &Vec<GlobalBoxAccess>, site_id: u32, buf_id: u32, is_store: bool) -> (res:
    bool) {
    let mut i: usize = 0;
    while i < gbox.len()
        invariant
            0 <= i <= gbox@.len(),
        decreases gbox@.len() - i,
    {
        if gbox[i].site_id == site_id && gbox[i].buf_id == buf_id && gbox[i].is_store == is_store {
            return true;
        }
        i = i + 1;
    }
    false
}

fn is_cp_src_in_flight(st: &AbstractState, buf_id: u32) -> (res: bool) {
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

fn emit_2d_vs_gbox(
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    guards: &Vec<LinearCmp>,
    bulk_dst_active: bool,
    atomic: Option<(AtomicOp, AtomicScope)>,
    gbox: &Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ghost init_len = obligations@.len();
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
        if prev.buf_id == buf_id && (is_store || prev.is_store) {
            if prev.dims.len() != 2 {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::IncompatibleGlobalView,
                        site_id,
                    },
                );
            }
            let mut coords: Vec<LinearExpr> = Vec::new();
            coords.push(col.duplicate());
            coords.push(row.duplicate());
            let mut bdims: Vec<u32> = Vec::new();
            bdims.push(width_elems);
            bdims.push(1);
            let mut est: Vec<u32> = Vec::new();
            est.push(1);
            est.push(1);
            let same_thread_hazard = prev.is_store && bulk_dst_active;
            let compat = box_atomic_compat_scope(atomic, prev.atomic, &bdims, &prev.box_dims);
            obligations.push(
                ArithObligation::GlobalBoxDisjoint {
                    site_id,
                    buf_id,
                    dims: dup_linear_exprs(&prev.dims),
                    coords,
                    box_dims: bdims,
                    elem_strides: est,
                    guards: duplicate_guards(guards),
                    other_site_id: prev.site_id,
                    other_coords: dup_linear_exprs(&prev.coords),
                    other_box_dims: vec_u32_dup(&prev.box_dims),
                    other_elem_strides: vec_u32_dup(&prev.elem_strides),
                    other_guards: duplicate_guards(&prev.guards),
                    is_waw: is_store && prev.is_store,
                    require_distinct_threads: !same_thread_hazard,
                    atomic_same_addr_scope: compat,
                },
            );
        }
        i = i + 1;
    }
    Ok(())
}

fn emit_global_store_disjoint(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    guards: &Vec<LinearCmp>,
    cp_src_active: bool,
    bulk_dst_active: bool,
    atomic: Option<(AtomicOp, AtomicScope)>,
    gas: &mut Vec<GlobalAccess>,
    gbox: &Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ghost init_len = obligations@.len();
    let self_atomic_scope = global_atomic_compat_scope(atomic, atomic, width_elems, width_elems);
    obligations.push(
        ArithObligation::GlobalAccessDisjoint {
            site_id,
            buf_id,
            row: row.duplicate(),
            col: col.duplicate(),
            width_elems,
            guards: duplicate_guards(guards),
            other_site_id: site_id,
            other_row: row.duplicate(),
            other_col: col.duplicate(),
            other_width_elems: width_elems,
            other_guards: duplicate_guards(guards),
            is_waw: true,
            require_distinct_threads: true,
            atomic_same_addr_scope: self_atomic_scope,
        },
    );
    let mut i: usize = 0;
    while i < gas.len()
        invariant
            0 <= i <= gas@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases gas@.len() - i,
    {
        let prev = &gas[i];
        if prev.buf_id == buf_id && !(prev.site_id == site_id && prev.is_store) {
            let same_thread_async_hazard = prev.is_cp_async && cp_src_active;
            let compat = global_atomic_compat_scope(
                atomic,
                prev.atomic,
                width_elems,
                prev.width_elems,
            );
            obligations.push(
                ArithObligation::GlobalAccessDisjoint {
                    site_id,
                    buf_id,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems,
                    guards: duplicate_guards(guards),
                    other_site_id: prev.site_id,
                    other_row: prev.row.duplicate(),
                    other_col: prev.col.duplicate(),
                    other_width_elems: prev.width_elems,
                    other_guards: duplicate_guards(&prev.guards),
                    is_waw: prev.is_store,
                    require_distinct_threads: !same_thread_async_hazard,
                    atomic_same_addr_scope: compat,
                },
            );
        }
        i = i + 1;
    }
    emit_2d_vs_gbox(
        site_id,
        buf_id,
        true,
        row,
        col,
        width_elems,
        guards,
        bulk_dst_active,
        atomic,
        gbox,
        obligations,
    )?;
    if !has_global_access(gas, site_id, buf_id, true) {
        gas.push(
            GlobalAccess {
                site_id,
                buf_id,
                is_store: true,
                row: row.duplicate(),
                col: col.duplicate(),
                width_elems,
                guards: duplicate_guards(guards),
                is_cp_async: false,
                atomic,
            },
        );
    }
    Ok(())
}

fn emit_global_load_disjoint(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    guards: &Vec<LinearCmp>,
    is_cp_async: bool,
    bulk_dst_active: bool,
    gas: &mut Vec<GlobalAccess>,
    gbox: &Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
{
    let ghost init_len = obligations@.len();
    let mut i: usize = 0;
    while i < gas.len()
        invariant
            0 <= i <= gas@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases gas@.len() - i,
    {
        let prev = &gas[i];
        if prev.buf_id == buf_id && prev.is_store {
            obligations.push(
                ArithObligation::GlobalAccessDisjoint {
                    site_id,
                    buf_id,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems,
                    guards: duplicate_guards(guards),
                    other_site_id: prev.site_id,
                    other_row: prev.row.duplicate(),
                    other_col: prev.col.duplicate(),
                    other_width_elems: prev.width_elems,
                    other_guards: duplicate_guards(&prev.guards),
                    is_waw: false,
                    require_distinct_threads: true,
                    atomic_same_addr_scope: None,
                },
            );
        }
        i = i + 1;
    }
    emit_2d_vs_gbox(
        site_id,
        buf_id,
        false,
        row,
        col,
        width_elems,
        guards,
        bulk_dst_active,
        None,
        gbox,
        obligations,
    )?;
    if !has_global_access(gas, site_id, buf_id, false) {
        gas.push(
            GlobalAccess {
                site_id,
                buf_id,
                is_store: false,
                row: row.duplicate(),
                col: col.duplicate(),
                width_elems,
                guards: duplicate_guards(guards),
                is_cp_async,
                atomic: None,
            },
        );
    }
    Ok(())
}

fn emit_global_box_disjoint(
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
    atomic: Option<(AtomicOp, AtomicScope)>,
    gas: &Vec<GlobalAccess>,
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
            ArithObligation::GlobalBoxDisjoint {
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
            && prev.is_store == is_store) {
            if prev.dims.len() != dims.len() {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::IncompatibleGlobalView,
                        site_id,
                    },
                );
            }
            let same_thread = !is_store && prev.is_store && bulk_dst_active;
            let compat = box_atomic_compat_scope(atomic, prev.atomic, box_dims, &prev.box_dims);
            obligations.push(
                ArithObligation::GlobalBoxDisjoint {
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
                    atomic_same_addr_scope: compat,
                },
            );
        }
        i = i + 1;
    }
    let mut j: usize = 0;
    while j < gas.len()
        invariant
            0 <= j <= gas@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases gas@.len() - j,
    {
        let prev = &gas[j];
        if prev.buf_id == buf_id && (is_store || prev.is_store) {
            if dims.len() != 2 {
                return Err(
                    Violation {
                        domain: CheckDomain::Memory,
                        kind: ViolationKind::IncompatibleGlobalView,
                        site_id,
                    },
                );
            }
            let mut ocoords: Vec<LinearExpr> = Vec::new();
            ocoords.push(prev.col.duplicate());
            ocoords.push(prev.row.duplicate());
            let mut obdims: Vec<u32> = Vec::new();
            obdims.push(prev.width_elems);
            obdims.push(1);
            let mut oest: Vec<u32> = Vec::new();
            oest.push(1);
            oest.push(1);
            let same_thread = is_store && prev.is_cp_async && cp_src_active;
            let compat = box_atomic_compat_scope(atomic, prev.atomic, box_dims, &obdims);
            obligations.push(
                ArithObligation::GlobalBoxDisjoint {
                    site_id,
                    buf_id,
                    dims: dup_linear_exprs(dims),
                    coords: dup_linear_exprs(coords),
                    box_dims: vec_u32_dup(box_dims),
                    elem_strides: vec_u32_dup(elem_strides),
                    guards: duplicate_guards(guards),
                    other_site_id: prev.site_id,
                    other_coords: ocoords,
                    other_box_dims: obdims,
                    other_elem_strides: oest,
                    other_guards: duplicate_guards(&prev.guards),
                    is_waw: is_store && prev.is_store,
                    require_distinct_threads: !same_thread,
                    atomic_same_addr_scope: compat,
                },
            );
        }
        j = j + 1;
    }
    if !has_global_box(gbox, site_id, buf_id, is_store) {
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
                atomic,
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

fn shift_fp_for_backedge(fp: &SharedFootprint, b: &LoopBound, is_entry: bool) -> (res:
    SharedFootprint) {
    match try_shift_fp_for_backedge(fp, b, is_entry) {
        Some(s) => s,
        None => dup_fp(fp),
    }
}

fn shift_pw_for_backedge(pw: &PhaseWrite, b: &LoopBound, is_entry: bool) -> (res: PhaseWrite) {
    let fp = phase_write_to_fp(pw);
    let shifted = shift_fp_for_backedge(&fp, b, is_entry);
    PhaseWrite {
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
    }
}

fn shift_must_pws_for_backedge(pws: &Vec<PhaseWrite>, b: &LoopBound, is_entry: bool) -> (res: Vec<
    PhaseWrite,
>) {
    let mut out: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        let pw = &pws[i];
        let fp = phase_write_to_fp(pw);
        if let Some(shifted) = try_shift_fp_for_backedge(&fp, b, is_entry) {
            out.push(
                PhaseWrite {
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
            );
        }
        i = i + 1;
    }
    out
}

fn shift_pws_for_backedge(pws: &Vec<PhaseWrite>, b: &LoopBound, is_entry: bool) -> (res: Vec<
    PhaseWrite,
>) {
    let mut out: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        out.push(shift_pw_for_backedge(&pws[i], b, is_entry));
        i = i + 1;
    }
    out
}

fn shift_fps_for_backedge(fps: &Vec<SharedFootprint>, b: &LoopBound, is_entry: bool) -> (res: Vec<
    SharedFootprint,
>) {
    let mut out: Vec<SharedFootprint> = Vec::new();
    let mut i: usize = 0;
    while i < fps.len()
        invariant
            0 <= i <= fps@.len(),
        decreases fps@.len() - i,
    {
        out.push(shift_fp_for_backedge(&fps[i], b, is_entry));
        i = i + 1;
    }
    out
}

fn shift_inflight_state(st: &AbstractState, b: &LoopBound, is_entry: bool) -> (res: AbstractState) {
    let mut cp_fifo: Vec<CpGroup> = Vec::new();
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
        decreases st.cp_fifo@.len() - g,
    {
        cp_fifo.push(
            CpGroup {
                src_bufs: vec_u32_dup(&st.cp_fifo[g].src_bufs),
                may_writes: shift_pws_for_backedge(&st.cp_fifo[g].may_writes, b, is_entry),
                must_writes: shift_must_pws_for_backedge(&st.cp_fifo[g].must_writes, b, is_entry),
            },
        );
        g = g + 1;
    }
    let mut mbs: Vec<MbarrierState> = Vec::new();
    let mut m: usize = 0;
    while m < st.mbs.len()
        invariant
            0 <= m <= st.mbs@.len(),
        decreases st.mbs@.len() - m,
    {
        mbs.push(
            MbarrierState {
                mb_id: st.mbs[m].mb_id,
                fenced: st.mbs[m].fenced,
                parity: st.mbs[m].parity,
                expected_tx_bytes: st.mbs[m].expected_tx_bytes,
                submitted_tx_bytes: st.mbs[m].submitted_tx_bytes,
                may_writes: shift_pws_for_backedge(&st.mbs[m].may_writes, b, is_entry),
                must_writes: dup_phase_writes(&st.mbs[m].must_writes),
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
        bulk_fifo.push(
            BulkGroup {
                issuer_guard: st.bulk_fifo[k].issuer_guard.duplicate(),
                dst_bufs: vec_u32_dup(&st.bulk_fifo[k].dst_bufs),
                may_reads: shift_fps_for_backedge(&st.bulk_fifo[k].may_reads, b, is_entry),
                read_only_waited: st.bulk_fifo[k].read_only_waited,
            },
        );
        k = k + 1;
    }
    AbstractState {
        pdl_waited: st.pdl_waited,
        terminated: st.terminated,
        in_uniform_ctx: st.in_uniform_ctx,
        in_elect_one: st.in_elect_one,
        elect_guard: dup_opt_linear_cmp(&st.elect_guard),
        in_divergent_if: st.in_divergent_if,
        open_cp: dup_cp_group(&st.open_cp),
        cp_fifo,
        open_bulk: dup_fps(&st.open_bulk),
        open_bulk_bufs: vec_u32_dup(&st.open_bulk_bufs),
        bulk_fifo,
        mbs,
        mbarrier_slots: dup_fps(&st.mbarrier_slots),
        phase_reads: dup_fps(&st.phase_reads),
        unbarriered_waits: dup_fps(&st.unbarriered_waits),
        phase_writes: shift_pws_for_backedge(&st.phase_writes, b, is_entry),
        waited_writes: dup_phase_writes(&st.waited_writes),
        completed_writes: dup_phase_writes(&st.completed_writes),
    }
}

// --- Abstract State Lifecycle & Lattice ---
impl AbstractState {
    fn initial() -> (res: Self)
        ensures
            !res.pdl_waited,
            !res.terminated,
            res.in_uniform_ctx,
            !res.in_elect_one,
            !res.in_divergent_if,
            spec_exit_balanced(&res),
    {
        AbstractState {
            pdl_waited: false,
            terminated: false,
            in_uniform_ctx: true,
            in_elect_one: false,
            elect_guard: None,
            in_divergent_if: false,
            open_cp: empty_cp_group(),
            cp_fifo: Vec::new(),
            open_bulk: Vec::new(),
            open_bulk_bufs: Vec::new(),
            bulk_fifo: Vec::new(),
            mbs: Vec::new(),
            mbarrier_slots: Vec::new(),
            phase_reads: Vec::new(),
            unbarriered_waits: Vec::new(),
            phase_writes: Vec::new(),
            waited_writes: Vec::new(),
            completed_writes: Vec::new(),
        }
    }

    fn duplicate(&self) -> (res: Self) {
        AbstractState {
            pdl_waited: self.pdl_waited,
            terminated: self.terminated,
            in_uniform_ctx: self.in_uniform_ctx,
            in_elect_one: self.in_elect_one,
            elect_guard: dup_opt_linear_cmp(&self.elect_guard),
            in_divergent_if: self.in_divergent_if,
            open_cp: dup_cp_group(&self.open_cp),
            cp_fifo: dup_cp_fifo(&self.cp_fifo),
            open_bulk: dup_fps(&self.open_bulk),
            open_bulk_bufs: vec_u32_dup(&self.open_bulk_bufs),
            bulk_fifo: dup_bulk_fifo(&self.bulk_fifo),
            mbs: dup_mbs(&self.mbs),
            mbarrier_slots: dup_fps(&self.mbarrier_slots),
            phase_reads: dup_fps(&self.phase_reads),
            unbarriered_waits: dup_fps(&self.unbarriered_waits),
            phase_writes: dup_phase_writes(&self.phase_writes),
            waited_writes: dup_phase_writes(&self.waited_writes),
            completed_writes: dup_phase_writes(&self.completed_writes),
        }
    }
}

fn find_buffer(buffers: &Vec<BufferContract>, buf_id: u32) -> (res: Option<usize>)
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

    AbstractState {
        pdl_waited: a.pdl_waited && b.pdl_waited,
        terminated: a.terminated && b.terminated,
        in_uniform_ctx: a.in_uniform_ctx && b.in_uniform_ctx,
        in_elect_one: a.in_elect_one && b.in_elect_one,
        elect_guard,
        in_divergent_if: a.in_divergent_if || b.in_divergent_if,
        open_cp,
        cp_fifo,
        open_bulk,
        open_bulk_bufs,
        bulk_fifo,
        mbs,
        mbarrier_slots,
        phase_reads,
        unbarriered_waits,
        phase_writes,
        waited_writes,
        completed_writes,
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
    if inv.in_uniform_ctx && !after.in_uniform_ctx {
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
                if ma.expected_tx_bytes != mi.expected_tx_bytes || ma.submitted_tx_bytes
                    != mi.submitted_tx_bytes || !phase_writes_subset(&ma.may_writes, &mi.may_writes)
                    || !must_writes_subset(&mi.must_writes, &ma.must_writes) {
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
                if ma.expected_tx_bytes != 0 || ma.submitted_tx_bytes != 0
                    || !ma.may_writes.is_empty() {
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
    ) {
        return false;
    }
    true
}

/// Checks exit invariants: empty `cp.async` open/FIFO queues, drained TMA bulk-store source reads,
/// and zero pending `mbarrier` tx bytes.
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
                    && st.mbs@[k].submitted_tx_bytes == 0,
        decreases st.mbs@.len() - i,
    {
        if st.mbs[i].expected_tx_bytes != 0 || st.mbs[i].submitted_tx_bytes != 0 {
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
    Ok(())
}

// --- Static Launch Contract Validators ---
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

fn check_tensor_map_contracts(launch: &LaunchContract) -> (res: Result<(), Violation>) {
    let mut i: usize = 0;
    while i < launch.tensor_maps.len()
        invariant
            0 <= i <= launch.tensor_maps@.len(),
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
        if find_buffer(&launch.buffers, tm.buf_id).is_none() {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnknownBufferParam,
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

spec fn spec_global_write_payload(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    slot_expr: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: Seq<LinearCmp>,
    n: int,
    new_obs: Seq<ArithObligation>,
) -> bool {
    exists|bi: int| #[trigger]
        buffer_at(launch.buffers@, buf_id, bi) && launch.buffers@[bi].writable && {
            let g_idx = if launch.buffers@[bi].null_slot_protected {
                n + 1
            } else {
                n
            };
            (!launch.buffers@[bi].null_slot_protected || (new_obs.len() >= n + 2 && match (
                slot_expr,
                new_obs[n],
            ) {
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
                ArithObligation::GlobalInBounds2D {
                    site_id: s,
                    buf_id: b,
                    row: r,
                    col: c,
                    width_elems: w,
                    dim_rows: dr,
                    dim_cols: dc,
                    guards: g,
                } => s == site_id && b == buf_id && linear_expr_eq(r, *row) && linear_expr_eq(
                    c,
                    *col,
                ) && w == width_elems && linear_expr_eq(dr, launch.buffers@[bi].dim_rows)
                    && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(g@, guards),
                _ => false,
            }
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
        CoreInst::GlobalLoad { buf_id, row, col, width_elems, addr_width, .. } => {
            exists|bi: int| #[trigger]
                buffer_at(launch.buffers@, *buf_id, bi) && new_obs.len() >= n + 1
                    && match new_obs[n] {
                    ArithObligation::GlobalInBounds2D {
                        site_id: s,
                        buf_id: b,
                        row: r,
                        col: c,
                        width_elems: w,
                        dim_rows: dr,
                        dim_cols: dc,
                        guards: g,
                    } => s == site_id && b == *buf_id && linear_expr_eq(r, *row) && linear_expr_eq(
                        c,
                        *col,
                    ) && w == *width_elems && linear_expr_eq(dr, launch.buffers@[bi].dim_rows)
                        && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(
                        g@,
                        guards,
                    ),
                    _ => false,
                } && (!matches!(*addr_width, AddrWidth::U32Offset) || (new_obs.len() >= n + 2
                    && match new_obs[n + 1] {
                    ArithObligation::U32OffsetNoOverflow {
                        site_id: s,
                        buf_id: b,
                        row: r,
                        col: c,
                        width_elems: w,
                        dim_cols: dc,
                        guards: g,
                    } => s == site_id && b == *buf_id && linear_expr_eq(r, *row) && linear_expr_eq(
                        c,
                        *col,
                    ) && w == *width_elems && linear_expr_eq(dc, launch.buffers@[bi].dim_cols)
                        && guards_eq(g@, guards),
                    _ => false,
                }))
        },
        CoreInst::GlobalStore { buf_id, row, col, width_elems, slot_expr, .. } => {
            spec_global_write_payload(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
                slot_expr,
                launch,
                guards,
                n,
                new_obs,
            )
        },
        CoreInst::GlobalAtomic { buf_id, row, col, width_elems, slot_expr, .. } => {
            spec_global_write_payload(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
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
            src_row,
            src_col,
            width_elems,
            addr_width,
            src_guard,
            dst_region_id,
            dst_byte_offset,
            dst_width_bytes,
            ..
        } => {
            exists|bi: int| #[trigger]
                buffer_at(launch.buffers@, *buf_id, bi) && (exists|ri: int| #[trigger]
                    shared_region_at(launch.shared_regions@, *dst_region_id, ri) && {
                        let s_idx = if matches!(*addr_width, AddrWidth::U32Offset) {
                            n + 2
                        } else {
                            n + 1
                        };
                        new_obs.len() >= s_idx + 2 && match new_obs[n] {
                            ArithObligation::GlobalInBounds2D {
                                site_id: s,
                                buf_id: b,
                                row: r,
                                col: c,
                                width_elems: w,
                                dim_rows: dr,
                                dim_cols: dc,
                                guards: g,
                            } => s == site_id && b == *buf_id && linear_expr_eq(r, *src_row)
                                && linear_expr_eq(c, *src_col) && w == *width_elems
                                && linear_expr_eq(dr, launch.buffers@[bi].dim_rows)
                                && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(
                                g@,
                                spec_guards_with_opt(guards, *src_guard),
                            ),
                            _ => false,
                        } && match (new_obs[s_idx], new_obs[s_idx + 1]) {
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
                            ) && w1 == *dst_width_bytes && lim
                                == launch.shared_regions@[ri].size_bytes && guards_eq(g1@, guards)
                                && s2 == site_id && r2 == *dst_region_id && linear_expr_eq(
                                o2,
                                *dst_byte_offset,
                            ) && w2 == *dst_width_bytes && guards_eq(g2@, guards) && linear_expr_eq(
                                oo2,
                                *dst_byte_offset,
                            ) && ow2 == *dst_width_bytes && guards_eq(og2@, guards),
                            _ => false,
                        }
                    })
        },
        CoreInst::MmaSync { kind, lane_expr, sfa_row_expr, sfb_col_expr, .. } => {
            !kind.requires_sm120a() || (new_obs.len() == n + 1 && match new_obs[n] {
                ArithObligation::MmaScaleMapping {
                    site_id: s,
                    kind: k,
                    lane_expr: l,
                    sfa_row_expr: a,
                    sfb_col_expr: b,
                    guards: g,
                } => s == site_id && k == *kind && linear_expr_eq(l, *lane_expr) && linear_expr_eq(
                    a,
                    *sfa_row_expr,
                ) && linear_expr_eq(b, *sfb_col_expr) && guards_eq(g@, guards),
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
    loop_kind: LoopKind,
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

fn validate_do_while_body_guard(b: &LoopBound, bg: &LinearCmp) -> (res: bool) {
    let mut lhs_terms: Vec<LinearTerm> = Vec::new();
    lhs_terms.push(LinearTerm { coeff: b.iv_coeff, var_id: b.iv_var_id, scope: b.iv_scope });
    let expected_lhs = LinearExpr { terms: lhs_terms, constant: 0 };
    if !bg.lhs.structural_eq(&expected_lhs) {
        return false;
    }
    if matches!(b.op, CmpOp::Ne) {
        let expected_op = if b.step > 0 {
            CmpOp::Le
        } else {
            CmpOp::Ge
        };
        let op_ok =
            matches!(
            (bg.op, expected_op),
            (CmpOp::Le, CmpOp::Le) | (CmpOp::Ge, CmpOp::Ge)
        );
        op_ok && bg.rhs.structural_eq(&b.bound)
    } else {
        let shift = match b.iv_coeff.checked_mul(b.step) {
            Some(v) => v,
            None => return false,
        };
        let shifted_const = match b.bound.constant.checked_add(shift) {
            Some(v) => v,
            None => return false,
        };
        let mut rhs_terms: Vec<LinearTerm> = Vec::new();
        let mut i: usize = 0;
        while i < b.bound.terms.len()
            invariant
                0 <= i <= b.bound.terms@.len(),
            decreases b.bound.terms@.len() - i,
        {
            rhs_terms.push(b.bound.terms[i]);
            i = i + 1;
        }
        let expected_rhs = LinearExpr { terms: rhs_terms, constant: shifted_const };
        let op_ok =
            matches!(
            (bg.op, b.op),
            (CmpOp::Lt, CmpOp::Lt)
                | (CmpOp::Le, CmpOp::Le)
                | (CmpOp::Gt, CmpOp::Gt)
                | (CmpOp::Ge, CmpOp::Ge)
        );
        op_ok && bg.rhs.structural_eq(&expected_rhs)
    }
}

/// Spun-off Verus-verified loop termination validator and VC emitter.
fn check_loop_termination(
    site_id: u32,
    kind: LoopKind,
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
        if !matches!(kind, LoopKind::DoWhile) || !validate_do_while_body_guard(b, bg) {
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

// --- Factored Per-Instruction Verification Helpers (Isolated CVC5 Spinoffs) ---
fn check_global_load_inst(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    addr_width: AddrWidth,
    cache_hint: CacheHint,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &AbstractState,
    gas: &mut Vec<GlobalAccess>,
    gbox: &Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|bi: int| #[trigger]
            buffer_at(launch.buffers@, buf_id, bi) && final(obligations)@.len() >= old(
                obligations,
            )@.len() + 1 && match final(obligations)@[old(obligations)@.len() as int] {
                ArithObligation::GlobalInBounds2D {
                    site_id: s,
                    buf_id: b,
                    row: r,
                    col: c,
                    width_elems: w,
                    dim_rows: dr,
                    dim_cols: dc,
                    guards: g,
                } => s == site_id && b == buf_id && linear_expr_eq(r, *row) && linear_expr_eq(
                    c,
                    *col,
                ) && w == width_elems && linear_expr_eq(dr, launch.buffers@[bi].dim_rows)
                    && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(g@, guards@),
                _ => false,
            } && (!matches!(addr_width, AddrWidth::U32Offset) || (final(obligations)@.len() >= old(
                obligations,
            )@.len() + 2 && match final(obligations)@[old(obligations)@.len() as int + 1] {
                ArithObligation::U32OffsetNoOverflow {
                    site_id: s,
                    buf_id: b,
                    row: r,
                    col: c,
                    width_elems: w,
                    dim_cols: dc,
                    guards: g,
                } => s == site_id && b == buf_id && linear_expr_eq(r, *row) && linear_expr_eq(
                    c,
                    *col,
                ) && w == width_elems && linear_expr_eq(dc, launch.buffers@[bi].dim_cols)
                    && guards_eq(g@, guards@),
                _ => false,
            })))),
{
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
    if launch.pdl_enabled && launch.buffers[bi].pdl_dependent && !st.pdl_waited {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::PdlReadBeforeWait,
                site_id,
            },
        );
    }
    obligations.push(
        ArithObligation::GlobalInBounds2D {
            site_id,
            buf_id,
            row: row.duplicate(),
            col: col.duplicate(),
            width_elems,
            dim_rows: launch.buffers[bi].dim_rows.duplicate(),
            dim_cols: launch.buffers[bi].dim_cols.duplicate(),
            guards: duplicate_guards(guards),
        },
    );
    if matches!(addr_width, AddrWidth::U32Offset) {
        obligations.push(
            ArithObligation::U32OffsetNoOverflow {
                site_id,
                buf_id,
                row: row.duplicate(),
                col: col.duplicate(),
                width_elems,
                dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                guards: duplicate_guards(guards),
            },
        );
    }
    if launch.buffers[bi].writable {
        let bulk_active = is_bulk_dst_in_flight(st, buf_id);
        emit_global_load_disjoint(
            site_id,
            buf_id,
            row,
            col,
            width_elems,
            guards,
            false,
            bulk_active,
            gas,
            gbox,
            obligations,
        )?;
    }
    Ok(())
}

fn check_global_write_or_atomic_inst(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    addr_width: AddrWidth,
    slot_expr: &Option<LinearExpr>,
    atomic: Option<(AtomicOp, AtomicScope)>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &AbstractState,
    gas: &mut Vec<GlobalAccess>,
    gbox: &Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|bi: int| #[trigger]
            buffer_at(launch.buffers@, buf_id, bi) && launch.buffers@[bi].writable && {
                let n: int = old(obligations)@.len() as int;
                let g_idx = if launch.buffers@[bi].null_slot_protected {
                    n + 1
                } else {
                    n
                };
                (!launch.buffers@[bi].null_slot_protected || (final(obligations)@.len() >= n + 2
                    && match (slot_expr, final(obligations)@[n]) {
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
                        guards@,
                    ),
                    _ => false,
                })) && final(obligations)@.len() >= g_idx + 1 && match final(obligations)@[g_idx] {
                    ArithObligation::GlobalInBounds2D {
                        site_id: s,
                        buf_id: b,
                        row: r,
                        col: c,
                        width_elems: w,
                        dim_rows: dr,
                        dim_cols: dc,
                        guards: g,
                    } => s == site_id && b == buf_id && linear_expr_eq(r, *row) && linear_expr_eq(
                        c,
                        *col,
                    ) && w == width_elems && linear_expr_eq(dr, launch.buffers@[bi].dim_rows)
                        && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(
                        g@,
                        guards@,
                    ),
                    _ => false,
                }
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
    if !launch.buffers[bi].writable {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::ReadOnlyBufferWrite,
                site_id,
            },
        );
    }
    if atomic.is_some() && launch.pdl_enabled && launch.buffers[bi].pdl_dependent
        && !st.pdl_waited {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::PdlReadBeforeWait,
                site_id,
            },
        );
    }
    if launch.buffers[bi].null_slot_protected {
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
    obligations.push(
        ArithObligation::GlobalInBounds2D {
            site_id,
            buf_id,
            row: row.duplicate(),
            col: col.duplicate(),
            width_elems,
            dim_rows: launch.buffers[bi].dim_rows.duplicate(),
            dim_cols: launch.buffers[bi].dim_cols.duplicate(),
            guards: duplicate_guards(guards),
        },
    );
    if matches!(addr_width, AddrWidth::U32Offset) {
        obligations.push(
            ArithObligation::U32OffsetNoOverflow {
                site_id,
                buf_id,
                row: row.duplicate(),
                col: col.duplicate(),
                width_elems,
                dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                guards: duplicate_guards(guards),
            },
        );
    }
    let cp_src_active = is_cp_src_in_flight(st, buf_id);
    let bulk_dst_active = is_bulk_dst_in_flight(st, buf_id);
    emit_global_store_disjoint(
        site_id,
        buf_id,
        row,
        col,
        width_elems,
        guards,
        cp_src_active,
        bulk_dst_active,
        atomic,
        gas,
        gbox,
        obligations,
    )?;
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
    let cur_pw = PhaseWrite {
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
    let cur_pw = PhaseWrite {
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
    if st.in_divergent_if && !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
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
    if st.mbs[mi].submitted_tx_bytes > u32::MAX - width_bytes {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let cur_pw = PhaseWrite {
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
    emit_fp_vs_fps(
        site_id,
        SharedHazardKind::MbarrierOverlap,
        &cur_fp,
        &st.mbarrier_slots,
        false,
        obligations,
    );
    let next_sub = st.mbs[mi].submitted_tx_bytes + width_bytes;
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
            expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
            submitted_tx_bytes: next_sub,
            may_writes,
            must_writes,
        },
    );
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
    Ok(())
}

fn check_cp_async_inst(
    site_id: u32,
    buf_id: u32,
    src_row: &LinearExpr,
    src_col: &LinearExpr,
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
    gas: &mut Vec<GlobalAccess>,
    gbox: &Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|bi: int| #[trigger]
            buffer_at(launch.buffers@, buf_id, bi) && (exists|ri: int| #[trigger]
                shared_region_at(launch.shared_regions@, dst_region_id, ri) && {
                    let n: int = old(obligations)@.len() as int;
                    let s_idx = if matches!(addr_width, AddrWidth::U32Offset) {
                        n + 2
                    } else {
                        n + 1
                    };
                    final(obligations)@.len() >= s_idx + 2 && match final(obligations)@[n] {
                        ArithObligation::GlobalInBounds2D {
                            site_id: s,
                            buf_id: b,
                            row: r,
                            col: c,
                            width_elems: w,
                            dim_rows: dr,
                            dim_cols: dc,
                            guards: g,
                        } => s == site_id && b == buf_id && linear_expr_eq(r, *src_row)
                            && linear_expr_eq(c, *src_col) && w == width_elems && linear_expr_eq(
                            dr,
                            launch.buffers@[bi].dim_rows,
                        ) && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(
                            g@,
                            spec_guards_with_opt(guards@, *src_guard),
                        ),
                        _ => false,
                    } && match (final(obligations)@[s_idx], final(obligations)@[s_idx + 1]) {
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
                        ) => s1 == site_id && r1 == dst_region_id && linear_expr_eq(
                            o1,
                            *dst_byte_offset,
                        ) && w1 == dst_width_bytes && lim == launch.shared_regions@[ri].size_bytes
                            && guards_eq(g1@, guards@) && s2 == site_id && r2 == dst_region_id
                            && linear_expr_eq(o2, *dst_byte_offset) && w2 == dst_width_bytes
                            && guards_eq(g2@, guards@) && linear_expr_eq(oo2, *dst_byte_offset)
                            && ow2 == dst_width_bytes && guards_eq(og2@, guards@),
                        _ => false,
                    }
                }))),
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
    if launch.pdl_enabled && launch.buffers[bi].pdl_dependent && !st.pdl_waited {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::PdlReadBeforeWait,
                site_id,
            },
        );
    }
    let smem_limit = launch.shared_regions[ri].size_bytes;
    let cur_pw = PhaseWrite {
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
    let src_guards = duplicate_guards_with_opt(guards, src_guard);
    obligations.push(
        ArithObligation::GlobalInBounds2D {
            site_id,
            buf_id,
            row: src_row.duplicate(),
            col: src_col.duplicate(),
            width_elems,
            dim_rows: launch.buffers[bi].dim_rows.duplicate(),
            dim_cols: launch.buffers[bi].dim_cols.duplicate(),
            guards: duplicate_guards(&src_guards),
        },
    );
    if matches!(addr_width, AddrWidth::U32Offset) {
        obligations.push(
            ArithObligation::U32OffsetNoOverflow {
                site_id,
                buf_id,
                row: src_row.duplicate(),
                col: src_col.duplicate(),
                width_elems,
                dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                guards: duplicate_guards(&src_guards),
            },
        );
    }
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
    // Cooperative cp.asyncs in the same open group are checked via `phase_writes`; committed
    // `cp_fifo`, `mbs`, `open_bulk`, `bulk_fifo`, `unbarriered_waits`, and `phase_reads` must be disjoint.
    emit_shared_async_and_mbar_hazards(site_id, &cur_fp, false, true, st, obligations);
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
    if launch.buffers[bi].writable {
        vec_u32_push_unique(&mut st.open_cp.src_bufs, buf_id);
        let bulk_active = is_bulk_dst_in_flight(st, buf_id);
        emit_global_load_disjoint(
            site_id,
            buf_id,
            src_row,
            src_col,
            width_elems,
            &src_guards,
            true,
            bulk_active,
            gas,
            gbox,
            obligations,
        )?;
    }
    push_phase_write_unique(&mut st.open_cp.may_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.open_cp.must_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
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
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gas: &mut Vec<GlobalAccess>,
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
    let (bytes, align_bytes) = match span {
        TmaGlobalSpan::Linear { buf_id, row, col, width_elems, addr_width, transfer_bytes } => {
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
            if launch.pdl_enabled && launch.buffers[bi].pdl_dependent && !st.pdl_waited {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::PdlReadBeforeWait,
                        site_id,
                    },
                );
            }
            if *transfer_bytes == 0 || *transfer_bytes % 16 != 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id,
                    },
                );
            }
            obligations.push(
                ArithObligation::GlobalInBounds2D {
                    site_id,
                    buf_id: *buf_id,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems: *width_elems,
                    dim_rows: launch.buffers[bi].dim_rows.duplicate(),
                    dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                    guards: duplicate_guards(guards),
                },
            );
            if matches!(*addr_width, AddrWidth::U32Offset) {
                obligations.push(
                    ArithObligation::U32OffsetNoOverflow {
                        site_id,
                        buf_id: *buf_id,
                        row: row.duplicate(),
                        col: col.duplicate(),
                        width_elems: *width_elems,
                        dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                        guards: duplicate_guards(guards),
                    },
                );
            }
            if launch.buffers[bi].writable {
                let bulk_active = is_bulk_dst_in_flight(st, *buf_id);
                emit_global_load_disjoint(
                    site_id,
                    *buf_id,
                    row,
                    col,
                    *width_elems,
                    guards,
                    true,
                    bulk_active,
                    gas,
                    gbox,
                    obligations,
                )?;
            }
            (*transfer_bytes, 16u32)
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
                    ArithObligation::GlobalBoxInBounds {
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
                let cp_active = is_cp_src_in_flight(st, tm.buf_id);
                let bulk_active = is_bulk_dst_in_flight(st, tm.buf_id);
                emit_global_box_disjoint(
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
                    None,
                    gas,
                    gbox,
                    obligations,
                )?;
            }
            (tm.tile_bytes, sw_align)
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

    let cur_pw = PhaseWrite {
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
    let next_sub = st.mbs[mi].submitted_tx_bytes + bytes;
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
            expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
            submitted_tx_bytes: next_sub,
            may_writes,
            must_writes,
        },
    );
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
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
    gas: &mut Vec<GlobalAccess>,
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
        TmaGlobalSpan::Linear { buf_id, row, col, width_elems, addr_width, transfer_bytes } => {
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
            if *transfer_bytes == 0 || *transfer_bytes % 16 != 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::InvalidTmaDescriptor,
                        site_id,
                    },
                );
            }
            obligations.push(
                ArithObligation::GlobalInBounds2D {
                    site_id,
                    buf_id: *buf_id,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems: *width_elems,
                    dim_rows: launch.buffers[bi].dim_rows.duplicate(),
                    dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                    guards: duplicate_guards(guards),
                },
            );
            if matches!(*addr_width, AddrWidth::U32Offset) {
                obligations.push(
                    ArithObligation::U32OffsetNoOverflow {
                        site_id,
                        buf_id: *buf_id,
                        row: row.duplicate(),
                        col: col.duplicate(),
                        width_elems: *width_elems,
                        dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                        guards: duplicate_guards(guards),
                    },
                );
            }
            let cp_active = is_cp_src_in_flight(st, *buf_id);
            let bulk_active = is_bulk_dst_in_flight(st, *buf_id);
            emit_global_store_disjoint(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
                guards,
                cp_active,
                bulk_active,
                None,
                gas,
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
            let cp_active = is_cp_src_in_flight(st, tm.buf_id);
            let bulk_active = is_bulk_dst_in_flight(st, tm.buf_id);
            emit_global_box_disjoint(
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
                None,
                gas,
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

fn check_cp_async_wait_group_inst(max_pending: u32, st: &mut AbstractState) {
    let keep = max_pending as usize;
    if st.cp_fifo.len() > keep {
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
    let next_parity = match (parity, st.mbs[mi].parity) {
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
            MbarrierParityState::Exact(1 - p)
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
        (ParityMode::Toggle, _) => MbarrierParityState::Toggled,
    };
    if st.mbs[mi].expected_tx_bytes != st.mbs[mi].submitted_tx_bytes {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesMismatch,
                site_id,
            },
        );
    }
    let retired_may = dup_phase_writes(&st.mbs[mi].may_writes);
    let retired_must = dup_phase_writes(&st.mbs[mi].must_writes);
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: next_parity,
            expected_tx_bytes: 0,
            submitted_tx_bytes: 0,
            may_writes: Vec::new(),
            must_writes: Vec::new(),
        },
    );
    clear_mbarrier_phase_writes(&mut st.phase_writes, mb_id);
    if st.in_uniform_ctx {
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
    Ok(())
}

fn check_mbarrier_init_inst(
    site_id: u32,
    mb_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    span_bytes: u32,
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
    if st.in_divergent_if && !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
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
        expected_tx_bytes: 0,
        submitted_tx_bytes: 0,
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
        let may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
        let must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
        st.mbs.set(
            mi,
            MbarrierState {
                mb_id: st.mbs[mi].mb_id,
                fenced: true,
                parity: st.mbs[mi].parity,
                expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
                submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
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
    if st.in_divergent_if && !st.in_elect_one {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierMutationInDivergentBranch,
                site_id,
            },
        );
    }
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
    if st.mbs[mi].expected_tx_bytes > u32::MAX - tx_bytes {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::MbarrierTxBytesOverflow,
                site_id,
            },
        );
    }
    let next_exp = st.mbs[mi].expected_tx_bytes + tx_bytes;
    let may_writes = dup_phase_writes(&st.mbs[mi].may_writes);
    let must_writes = dup_phase_writes(&st.mbs[mi].must_writes);
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: st.mbs[mi].parity,
            expected_tx_bytes: next_exp,
            submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
            may_writes,
            must_writes,
        },
    );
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
    Ok(())
}

fn check_mma_sync_inst(
    site_id: u32,
    kind: MmaKind,
    membermask: u32,
    active_lanes_mask: u32,
    acc_dtype: DType,
    lane_expr: &LinearExpr,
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
                lane_expr: l,
                sfa_row_expr: a,
                sfb_col_expr: b,
                guards: g,
            } => s == site_id && k == kind && linear_expr_eq(l, *lane_expr) && linear_expr_eq(
                a,
                *sfa_row_expr,
            ) && linear_expr_eq(b, *sfb_col_expr) && guards_eq(g@, guards@),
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
                lane_expr: lane_expr.duplicate(),
                sfa_row_expr: sfa_row_expr.duplicate(),
                sfb_col_expr: sfb_col_expr.duplicate(),
                guards: duplicate_guards(guards),
            },
        );
    }
    Ok(())
}

fn check_global_nd_inst(
    site_id: u32,
    buf_id: u32,
    is_store: bool,
    dims: &Vec<LinearExpr>,
    coords: &Vec<LinearExpr>,
    width_elems: u32,
    addr_width: AddrWidth,
    cache_hint: CacheHint,
    atomic: Option<(AtomicOp, AtomicScope)>,
    slot_expr: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &AbstractState,
    gas: &Vec<GlobalAccess>,
    gbox: &mut Vec<GlobalBoxAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi])),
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
    if dims.is_empty() || coords.len() != dims.len() || width_elems == 0 {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::IncompatibleGlobalView,
                site_id,
            },
        );
    }
    if matches!(addr_width, AddrWidth::U32Offset) && dims.len() > 2 {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::IncompatibleGlobalView,
                site_id,
            },
        );
    }
    if is_store {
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
    } else {
        if matches!(cache_hint, CacheHint::L2EvictFirst) && launch.cuda_minor_version < 4 {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::UnsafeL2CacheHintPreCuda134,
                    site_id,
                },
            );
        }
        if launch.pdl_enabled && launch.buffers[bi].pdl_dependent && !st.pdl_waited {
            return Err(
                Violation {
                    domain: CheckDomain::Contract,
                    kind: ViolationKind::PdlReadBeforeWait,
                    site_id,
                },
            );
        }
    }
    let mut box_dims: Vec<u32> = Vec::new();
    let mut elem_strides: Vec<u32> = Vec::new();
    box_dims.push(width_elems);
    elem_strides.push(1);
    let mut d: usize = 1;
    while d < dims.len()
        invariant
            1 <= d <= dims@.len(),
            box_dims@.len() == d,
            elem_strides@.len() == d,
        decreases dims@.len() - d,
    {
        box_dims.push(1);
        elem_strides.push(1);
        d = d + 1;
    }
    obligations.push(
        ArithObligation::GlobalBoxInBounds {
            site_id,
            buf_id,
            dims: dup_linear_exprs(dims),
            coords: dup_linear_exprs(coords),
            box_dims: vec_u32_dup(&box_dims),
            elem_strides: vec_u32_dup(&elem_strides),
            guards: duplicate_guards(guards),
        },
    );
    if launch.buffers[bi].writable {
        let cp_active = is_cp_src_in_flight(st, buf_id);
        let bulk_active = is_bulk_dst_in_flight(st, buf_id);
        emit_global_box_disjoint(
            site_id,
            buf_id,
            is_store,
            dims,
            coords,
            &box_dims,
            &elem_strides,
            guards,
            cp_active,
            bulk_active,
            atomic,
            gas,
            gbox,
            obligations,
        )?;
    }
    Ok(())
}

spec fn is_memory_transfer_inst(inst: &CoreInst) -> bool {
    matches!(
        inst,
        CoreInst::GlobalLoad { .. }
            | CoreInst::GlobalStore { .. }
            | CoreInst::GlobalAtomic { .. }
            | CoreInst::GlobalLoadNd { .. }
            | CoreInst::GlobalStoreNd { .. }
            | CoreInst::SharedLoad { .. }
            | CoreInst::SharedStore { .. }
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
    gas: &mut Vec<GlobalAccess>,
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
        CoreInst::GlobalLoad { buf_id, row, col, width_elems, addr_width, cache_hint } => {
            check_global_load_inst(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
                *addr_width,
                *cache_hint,
                launch,
                guards,
                st,
                gas,
                gbox,
                obligations,
            )?;
        },
        CoreInst::GlobalStore { buf_id, row, col, width_elems, addr_width, slot_expr } => {
            check_global_write_or_atomic_inst(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
                *addr_width,
                slot_expr,
                None,
                launch,
                guards,
                st,
                gas,
                gbox,
                obligations,
            )?;
        },
        CoreInst::GlobalAtomic {
            buf_id,
            op,
            scope,
            row,
            col,
            width_elems,
            addr_width,
            slot_expr,
        } => {
            check_global_write_or_atomic_inst(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
                *addr_width,
                slot_expr,
                Some((*op, *scope)),
                launch,
                guards,
                st,
                gas,
                gbox,
                obligations,
            )?;
        },
        CoreInst::GlobalLoadNd { buf_id, dims, coords, width_elems, addr_width, cache_hint } => {
            check_global_nd_inst(
                site_id,
                *buf_id,
                false,
                dims,
                coords,
                *width_elems,
                *addr_width,
                *cache_hint,
                None,
                &None,
                launch,
                guards,
                st,
                gas,
                gbox,
                obligations,
            )?;
        },
        CoreInst::GlobalStoreNd {
            buf_id,
            dims,
            coords,
            width_elems,
            addr_width,
            nd_atomic,
            slot_expr,
        } => {
            check_global_nd_inst(
                site_id,
                *buf_id,
                true,
                dims,
                coords,
                *width_elems,
                *addr_width,
                CacheHint::None,
                *nd_atomic,
                slot_expr,
                launch,
                guards,
                st,
                gas,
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
            src_row,
            src_col,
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
                src_row,
                src_col,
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
                gas,
                gbox,
                obligations,
            )?;
        },
        CoreInst::CpAsyncCommit => {
            if !st.open_cp.may_writes.is_empty() {
                let grp = dup_cp_group(&st.open_cp);
                st.open_cp = empty_cp_group();
                st.cp_fifo.push(grp);
            }
            clear_cp_async_phase_writes(&mut st.phase_writes);
        },
        CoreInst::CpAsyncWaitGroup { max_pending } => {
            check_cp_async_wait_group_inst(*max_pending, st);
        },
        CoreInst::TmaLoad {
            span,
            dst_region_id,
            dst_byte_offset,
            mb_id,
            is_cluster,
            dest_rank,
        } => {
            check_tma_load_inst(
                site_id,
                span,
                *dst_region_id,
                dst_byte_offset,
                *mb_id,
                *is_cluster,
                dest_rank,
                launch,
                guards,
                st,
                gas,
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
                gas,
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
            if st.in_uniform_ctx {
                mark_completed_proxy_ready(&mut st.completed_writes);
                mark_pre_bar_proxy_fenced(&mut st.phase_writes);
                mark_pre_bar_proxy_fenced(&mut st.waited_writes);
            } else if st.in_elect_one {
                mark_completed_proxy_ready(&mut st.completed_writes);
            }
        },
        CoreInst::BarSync => {
            check_barrier_inst(site_id, false, st)?;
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
        CoreInst::MbarrierInit { mb_id, region_id, byte_offset, span_bytes } => {
            check_mbarrier_init_inst(
                site_id,
                *mb_id,
                *region_id,
                byte_offset,
                *span_bytes,
                launch,
                guards,
                st,
                obligations,
            )?;
        },
        CoreInst::MbarrierInitFence => {
            check_mbarrier_init_fence_inst(st);
        },
        CoreInst::MbarrierArriveExpectTx { mb_id, tx_bytes } => {
            check_mbarrier_arrive_expect_tx_inst(site_id, *mb_id, *tx_bytes, launch, st)?;
        },
        CoreInst::MbarrierTryWait { mb_id, parity } => {
            check_mbarrier_try_wait_inst(site_id, *mb_id, *parity, st)?;
        },
        CoreInst::ShflSync { membermask, active_lanes_mask, subwarp_width } => {
            check_shfl_collective(*membermask, *active_lanes_mask, *subwarp_width, site_id)?;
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
            check_swizzle_layout(*swizzle, *tile_rows, *row_bytes, site_id)?;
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
            lane_expr,
            sfa_row_expr,
            sfb_col_expr,
        } => {
            check_mma_sync_inst(
                site_id,
                *kind,
                *membermask,
                *active_lanes_mask,
                *acc_dtype,
                lane_expr,
                sfa_row_expr,
                sfb_col_expr,
                launch,
                guards,
                obligations,
            )?;
        },
        CoreInst::Return => {
            check_exit_balance(st, site_id)?;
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
    gas: &mut Vec<GlobalAccess>,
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
        | CoreInst::GlobalAtomic { .. }
        | CoreInst::GlobalLoadNd { .. }
        | CoreInst::GlobalStoreNd { .. }
        | CoreInst::SharedLoad { .. }
        | CoreInst::SharedStore { .. }
        | CoreInst::SharedAtomic { .. }
        | CoreInst::ClusterStoreAsync { .. }
        | CoreInst::CpAsync { .. }
        | CoreInst::CpAsyncCommit
        | CoreInst::CpAsyncWaitGroup { .. }
        | CoreInst::TmaLoad { .. }
        | CoreInst::TmaStore { .. }
        | CoreInst::BulkCommit
        | CoreInst::BulkWaitGroup { .. } => {
            check_memory_transfer_inst(site_id, inst, launch, guards, st, gas, gbox, obligations)
        },
        _ => check_sync_compute_inst(site_id, inst, launch, guards, st, obligations),
    }
}

fn check_block(
    stmts: &Vec<CoreStmt>,
    launch: &LaunchContract,
    guards: &mut Vec<LinearCmp>,
    st: &mut AbstractState,
    gas: &mut Vec<GlobalAccess>,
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
        check_stmt(&stmts[i], launch, guards, st, gas, gbox, obligations, fuel)?;
        i = i + 1;
    }
    Ok(())
}

fn check_stmt(
    stmt: &CoreStmt,
    launch: &LaunchContract,
    guards: &mut Vec<LinearCmp>,
    st: &mut AbstractState,
    gas: &mut Vec<GlobalAccess>,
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
            check_inst(*site_id, inst, launch, guards, st, gas, gbox, obligations)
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
            if !st.in_uniform_ctx {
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
            let mut inner_st = AbstractState {
                pdl_waited: st.pdl_waited,
                terminated: false,
                in_uniform_ctx: false,
                in_elect_one: true,
                elect_guard: Some(guard.duplicate()),
                in_divergent_if: st.in_divergent_if,
                open_cp: empty_cp_group(),
                cp_fifo: Vec::new(),
                open_bulk: Vec::new(),
                open_bulk_bufs: Vec::new(),
                bulk_fifo: dup_bulk_fifo(&st.bulk_fifo),
                mbs: dup_mbs(&st.mbs),
                mbarrier_slots: dup_fps(&st.mbarrier_slots),
                phase_reads: dup_fps(&st.phase_reads),
                unbarriered_waits: dup_fps(&st.unbarriered_waits),
                phase_writes: dup_phase_writes(&st.phase_writes),
                waited_writes: dup_phase_writes(&st.waited_writes),
                completed_writes: dup_phase_writes(&st.completed_writes),
            };
            check_block(
                body,
                launch,
                &mut inner_guards,
                &mut inner_st,
                gas,
                gbox,
                obligations,
                fuel - 1,
            )?;
            if !inner_st.open_cp.may_writes.is_empty() || !inner_st.cp_fifo.is_empty() {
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
            st.mbarrier_slots = inner_st.mbarrier_slots;
            st.phase_reads = inner_st.phase_reads;
            st.unbarriered_waits = inner_st.unbarriered_waits;
            st.phase_writes = inner_st.phase_writes;
            merge_phase_writes(&mut st.waited_writes, &inner_st.waited_writes);
            st.completed_writes = inner_st.completed_writes;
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
            let cond_uniform = cond.is_cta_uniform();
            let base_st = st.duplicate();

            let mut then_guards = duplicate_guards(guards);
            append_guards(&mut then_guards, &cond.when_true);
            let mut else_guards = duplicate_guards(guards);
            append_guards(&mut else_guards, &cond.when_false);

            let mut then_st = st.duplicate();
            let mut else_st = st.duplicate();
            if !cond_uniform {
                then_st.in_uniform_ctx = false;
                else_st.in_uniform_ctx = false;
                then_st.in_divergent_if = true;
                else_st.in_divergent_if = true;
            }
            check_block(
                then_body,
                launch,
                &mut then_guards,
                &mut then_st,
                gas,
                gbox,
                obligations,
                fuel - 1,
            )?;
            check_block(
                else_body,
                launch,
                &mut else_guards,
                &mut else_st,
                gas,
                gbox,
                obligations,
                fuel - 1,
            )?;

            if !cond_uniform {
                emit_cross_branch_disjoint(&base_st, &then_st, &else_st, *site_id, obligations);
            }
            if then_st.terminated && else_st.terminated {
                st.terminated = true;
            } else if then_st.terminated && !else_st.terminated {
                *st = else_st;
                st.in_uniform_ctx = base_st.in_uniform_ctx && cond_uniform;
                st.in_divergent_if = base_st.in_divergent_if;
                append_guards(guards, &cond.when_false);
            } else if !then_st.terminated && else_st.terminated {
                *st = then_st;
                st.in_uniform_ctx = base_st.in_uniform_ctx && cond_uniform;
                st.in_divergent_if = base_st.in_divergent_if;
                append_guards(guards, &cond.when_true);
            } else {
                let merge_linear = cond.is_exact_single_linear();
                let mut joined = join_states(&then_st, &else_st, merge_linear);
                joined.in_uniform_ctx = base_st.in_uniform_ctx;
                joined.in_divergent_if = base_st.in_divergent_if;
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
            let cond_uniform = cond.is_cta_uniform();
            let pre_st = st.duplicate();

            // Bounded discovery passes (1 for non-pipelined/2-stage loops, up to `D <= 4` for
            // `D`-deep `cp.async` FIFOs) propagate guard-partitioned shifted footprints to a
            // syntactic fixed point before the single obligation-emitting verification pass.
            let k_passes: usize = if pre_st.cp_fifo.len() > 4 {
                4usize
            } else if pre_st.cp_fifo.len() <= 1 {
                1usize
            } else {
                pre_st.cp_fifo.len()
            };
            let pre_entry = match bound {
                Some(b) => shift_inflight_state(&pre_st, b, true),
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
                    LoopKind::While => append_guards(&mut body_guards_d, &cond.when_true),
                    LoopKind::DoWhile => {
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
                if !cond_uniform {
                    st_disc.in_uniform_ctx = false;
                    st_disc.in_divergent_if = true;
                }
                let mut disc_obs: Vec<ArithObligation> = Vec::new();
                check_block(
                    body,
                    launch,
                    &mut body_guards_d,
                    &mut st_disc,
                    gas,
                    gbox,
                    &mut disc_obs,
                    fuel - 1,
                )?;
                inv_st =
                match bound {
                    Some(b) => {
                        let disc_s = shift_inflight_state(&st_disc, b, false);
                        join_states_with_cp_must(&inv_st, &disc_s, false, true)
                    },
                    None => join_states(&inv_st, &st_disc, false),
                };
                inv_st.in_uniform_ctx = pre_st.in_uniform_ctx && cond_uniform;
                inv_st.in_divergent_if = pre_st.in_divergent_if || !cond_uniform;
                pass = pass + 1;
            }

            let mut body_guards_2 = duplicate_guards(guards);
            match loop_kind {
                LoopKind::While => append_guards(&mut body_guards_2, &cond.when_true),
                LoopKind::DoWhile => {
                    if let Some(b) = bound {
                        if let Some(bg) = &b.body_guard {
                            body_guards_2.push(bg.duplicate());
                        }
                    }
                },
            }
            let mut st_pass2 = inv_st.duplicate();
            check_block(
                body,
                launch,
                &mut body_guards_2,
                &mut st_pass2,
                gas,
                gbox,
                obligations,
                fuel - 1,
            )?;
            let check_after = match bound {
                Some(b) => {
                    let shifted_after = shift_inflight_state(&st_pass2, b, false);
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
                LoopKind::While => {
                    inv_st.in_uniform_ctx = pre_st.in_uniform_ctx;
                    inv_st.in_divergent_if = pre_st.in_divergent_if;
                    *st = inv_st;
                },
                LoopKind::DoWhile => {
                    if !st_pass2.terminated {
                        st_pass2.in_uniform_ctx = pre_st.in_uniform_ctx;
                        st_pass2.in_divergent_if = pre_st.in_divergent_if;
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
/// - Validates static launch geometry (`block_threads`, `smem`, `shared_regions`, `tensor_maps`,
///   `cluster`), target ISA, PDL wait-dominance, framing, `null_slot`, byte-denominated swizzle
///   conflict-freedom, footprint-level pipelined `cp.async` FIFO, TMA G2S/S2G + `fence.proxy.async`
///   + `bulk_group` ownership, per-`mbarrier` parity/tx/fence/slot balance, CTA/cross-branch shared
///   DRF, shared must-initialization, commutative global/shared atomics, grid-wide 2D/box global
///   DRF, `While`/`DoWhile` loop termination, ITS masks, and MMA accumulator precision.
/// - Emits certified `ArithObligation`s with exact expression & guard fidelity for dual-SMT
///   (`Z3 ∧ CVC5`) discharge.
pub fn emit_verified_obligations(prog: &CoreProgram, launch: &LaunchContract) -> (res: Result<
    Vec<ArithObligation>,
    Violation,
>)
    ensures
        res is Ok ==> launch_contract_valid(launch),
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
    check_shared_region_contracts(launch)?;
    check_tensor_map_contracts(launch)?;

    let mut st = AbstractState::initial();
    let mut guards: Vec<LinearCmp> = Vec::new();
    let mut gas: Vec<GlobalAccess> = Vec::new();
    let mut gbox: Vec<GlobalBoxAccess> = Vec::new();
    let mut obligations: Vec<ArithObligation> = Vec::new();

    check_block(
        &prog.body,
        launch,
        &mut guards,
        &mut st,
        &mut gas,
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
    use crate::ir::{
        AtomicOp, AtomicScope, CmpOp, DType, LinearExpr, LoopBound, LoopKind, MmaKind,
        SharedHazardKind, SharedRegionContract, SwizzleKind, TensorMapContract, TmaGlobalSpan,
        VarScope,
    };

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
                    dim_rows: LinearExpr::single_var(10, VarScope::CtaUniform),
                    dim_cols: LinearExpr::constant(128),
                },
                BufferContract {
                    buf_id: 1,
                    writable: true,
                    pdl_dependent: false,
                    null_slot_protected: true,
                    dim_rows: LinearExpr::single_var(10, VarScope::CtaUniform),
                    dim_cols: LinearExpr::constant(128),
                },
                BufferContract {
                    buf_id: 2,
                    writable: true,
                    pdl_dependent: false,
                    null_slot_protected: false,
                    dim_rows: LinearExpr::constant(64),
                    dim_cols: LinearExpr::constant(64),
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
        }
    }

    #[test]
    fn double_buffered_cp_async_in_single_extern_smem_emits_footprint_hazards() {
        let launch = sample_launch(false, 1);
        let prog = CoreProgram {
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_row: LinearExpr::constant(0),
                        src_col: LinearExpr::constant(0),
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
                        src_row: LinearExpr::constant(1),
                        src_col: LinearExpr::constant(0),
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
        let obs = emit_verified_obligations(&prog, &launch).expect("single extern smem ping-pong");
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
        let prog = CoreProgram {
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
                        src_row: LinearExpr::constant(0),
                        src_col: LinearExpr::constant(0),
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
        let obs = emit_verified_obligations(&prog, &launch).expect("emits NeedsBarrier VC");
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
        let missing_fence = CoreProgram {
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
            emit_verified_obligations(&missing_fence, &launch)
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
        let obs = emit_verified_obligations(&with_fence, &launch).expect("fenced TMA S2G passes");
        assert!(obs
            .iter()
            .any(|o| matches!(o, ArithObligation::GlobalBoxDisjoint { site_id: 4, .. })));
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
        let prog = CoreProgram {
            body: vec![
                // Fenced PDL opaque-zero do-while loop establishes `pdl_waited = true`.
                CoreStmt::Loop {
                    site_id: 1,
                    loop_kind: LoopKind::DoWhile,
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
                        row: LinearExpr::constant(0),
                        col: LinearExpr::constant(0),
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        cache_hint: CacheHint::None,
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
                    loop_kind: LoopKind::DoWhile,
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
                    inst: CoreInst::GlobalAtomic {
                        buf_id: 2,
                        op: AtomicOp::Add,
                        scope: AtomicScope::Gpu,
                        row: LinearExpr::constant(0),
                        col: LinearExpr::constant(0),
                        width_elems: 1,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 9,
                    inst: CoreInst::Return,
                },
            ],
        };
        let obs = emit_verified_obligations(&prog, &launch).expect("do-while PDL + atomics pass");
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
            terms: vec![crate::ir::LinearTerm {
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
        let prog = CoreProgram {
            body: vec![
                // Prologue: prefetch stage 0 & stage 1 (`cp_fifo.len() == 2`).
                CoreStmt::Inst {
                    site_id: 1,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_row: LinearExpr::constant(0),
                        src_col: LinearExpr::constant(0),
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
                        src_row: LinearExpr::constant(0),
                        src_col: LinearExpr::constant(4),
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
                    loop_kind: LoopKind::While,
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
                                src_row: LinearExpr::constant(0),
                                src_col: LinearExpr::constant(8),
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
        let obs = emit_verified_obligations(&prog, &launch)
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
}
