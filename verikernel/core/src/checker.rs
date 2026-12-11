//! Verus-verified structured executable certified verification-condition generator operating
//! directly over `CoreProgram` (`Vec<CoreStmt>`) and `LaunchContract`.
use crate::ir::{
    duplicate_guards, AddrWidth, ArithObligation, BranchCond, BufferContract, CacheHint,
    CheckDomain, CoreInst, CoreProgram, CoreStmt, LaunchContract, LinearCmp, LinearExpr,
    ParityMode, TargetArch, Violation, ViolationKind,
};
#[cfg(verus_only)]
use crate::ir::{guards_eq, linear_expr_eq};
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

/// Per-`mbarrier` CTA/cluster tracking state (tx counts use checked non-saturating arithmetic).
#[derive(PartialEq, Eq, Debug)]
struct MbarrierState {
    mb_id: u32,
    fenced: bool,
    parity: MbarrierParityState,
    expected_tx_bytes: u32,
    submitted_tx_bytes: u32,
    owned_regions: Vec<u32>,
}

/// Per-region CTA shared-memory phase state (in-flight DMA state is derived from `cp_fifo`/`mbs`,
/// never duplicated here).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct RegionState {
    region_id: u32,
    phase_read: bool,
    sync_written: bool,
    wait_needs_barrier: bool,
}

/// Recorded shared-memory write in the current synchronization phase for pairwise WAW
/// disjointness checks (kept flat on `AbstractState` so `RegionState` remains `Copy`).
#[derive(PartialEq, Eq, Debug)]
struct PhaseWrite {
    site_id: u32,
    region_id: u32,
    byte_offset: LinearExpr,
    width_bytes: u32,
    guards: Vec<LinearCmp>,
    is_cluster: bool,
    is_async: bool,
}

/// Abstract verification state separating per-thread state (`pdl_waited`, `terminated`, `open_cp`,
/// `cp_fifo`) from CTA-shared state (`mbs`, `regions`, `phase_writes`) and control-flow uniformity flags.
#[derive(PartialEq, Eq, Debug)]
struct AbstractState {
    pdl_waited: bool,
    terminated: bool,
    in_uniform_ctx: bool,
    in_elect_one: bool,
    in_divergent_if: bool,
    open_cp: Vec<u32>,
    cp_fifo: Vec<Vec<u32>>,
    mbs: Vec<MbarrierState>,
    regions: Vec<RegionState>,
    phase_writes: Vec<PhaseWrite>,
}

// --- Pure Specification Predicates ---
pub open spec fn buffer_at(buffers: Seq<BufferContract>, buf_id: u32, idx: int) -> bool {
    0 <= idx < buffers.len() && buffers[idx].buf_id == buf_id
}

pub open spec fn launch_contract_valid(launch: &LaunchContract) -> bool {
    launch.block_threads > 0 && launch.block_threads <= 1024 && launch.block_threads % 32 == 0 && (
    launch.static_smem_bytes as int) + (launch.dynamic_smem_bytes as int) <= (
    launch.max_smem_limit as int) && (launch.cluster_ctas <= 8 || launch.non_portable_cluster_optin)
}

pub open spec fn vec_u32_contains(v: Seq<u32>, target: u32) -> bool {
    exists|i: int| 0 <= i < v.len() && #[trigger] v[i] == target
}

spec fn spec_is_cp_in_flight(st: &AbstractState, region_id: u32) -> bool {
    vec_u32_contains(st.open_cp@, region_id) || exists|g: int|
        0 <= g < st.cp_fifo@.len() && vec_u32_contains((#[trigger] st.cp_fifo@[g])@, region_id)
}

spec fn spec_is_mb_in_flight(st: &AbstractState, region_id: u32) -> bool {
    exists|i: int|
        0 <= i < st.mbs@.len() && vec_u32_contains(
            (#[trigger] st.mbs@[i]).owned_regions@,
            region_id,
        )
}

spec fn spec_exit_balanced(st: &AbstractState) -> bool {
    st.open_cp@.len() == 0 && st.cp_fifo@.len() == 0 && (forall|i: int|
        0 <= i < st.mbs@.len() ==> (#[trigger] st.mbs@[i]).expected_tx_bytes == 0
            && st.mbs@[i].submitted_tx_bytes == 0)
}

/// Maximum structured control-flow nesting depth accepted by `verikernel-core`.
pub const MAX_CONTROL_NESTING_DEPTH: usize = 64;

// --- Verified State & Vector Helpers ---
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
            assert(v@[v@.len() - 1] == target);
            assert forall|x: u32| #[trigger] vec_u32_contains(prev, x) implies vec_u32_contains(
                v@,
                x,
            ) by {
                let idx = choose|k: int| 0 <= k < prev.len() && #[trigger] prev[k] == x;
                assert(v@[idx] == x);
            }
        }
    }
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

fn dup_cp_fifo(fifo: &Vec<Vec<u32>>) -> (res: Vec<Vec<u32>>)
    ensures
        res@.len() == fifo@.len(),
        forall|i: int| 0 <= i < fifo@.len() ==> (#[trigger] res@[i])@ == fifo@[i]@,
{
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut i: usize = 0;
    while i < fifo.len()
        invariant
            0 <= i <= fifo@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] out@[j])@ == fifo@[j]@,
        decreases fifo@.len() - i,
    {
        out.push(vec_u32_dup(&fifo[i]));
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
                owned_regions: vec_u32_dup(&mbs[i].owned_regions),
            },
        );
        i = i + 1;
    }
    out
}

fn dup_regions(regions: &Vec<RegionState>) -> (res: Vec<RegionState>)
    ensures
        res@ == regions@,
{
    let mut out: Vec<RegionState> = Vec::new();
    let mut i: usize = 0;
    while i < regions.len()
        invariant
            0 <= i <= regions@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == regions@[j],
        decreases regions@.len() - i,
    {
        out.push(regions[i]);
        i = i + 1;
    }
    proof {
        assert(out@ =~= regions@);
    }
    out
}

fn dup_phase_write(pw: &PhaseWrite) -> (res: PhaseWrite) {
    PhaseWrite {
        site_id: pw.site_id,
        region_id: pw.region_id,
        byte_offset: pw.byte_offset.duplicate(),
        width_bytes: pw.width_bytes,
        guards: duplicate_guards(&pw.guards),
        is_cluster: pw.is_cluster,
        is_async: pw.is_async,
    }
}

fn dup_phase_writes(pws: &Vec<PhaseWrite>) -> (res: Vec<PhaseWrite>) {
    let mut out: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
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
        if pws[i].site_id == site_id && pws[i].region_id == region_id {
            return true;
        }
        i = i + 1;
    }
    false
}

fn push_phase_write_unique(pws: &mut Vec<PhaseWrite>, pw: PhaseWrite) {
    if !has_phase_write(pws, pw.site_id, pw.region_id) {
        pws.push(pw);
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

fn phase_writes_subset(sub: &Vec<PhaseWrite>, sup: &Vec<PhaseWrite>) -> (res: bool) {
    let mut i: usize = 0;
    while i < sub.len()
        invariant
            0 <= i <= sub@.len(),
        decreases sub@.len() - i,
    {
        if !has_phase_write(sup, sub[i].site_id, sub[i].region_id) {
            return false;
        }
        i = i + 1;
    }
    true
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
        } else if pws[i].is_cluster {
            is_region_owned_by_mbs(mbs, pws[i].region_id)
        } else {
            true
        };
        if keep {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

fn is_region_owned_by_mbs(mbs: &Vec<MbarrierState>, region_id: u32) -> (res: bool) {
    let mut i: usize = 0;
    while i < mbs.len()
        invariant
            0 <= i <= mbs@.len(),
        decreases mbs@.len() - i,
    {
        if vec_u32_has(&mbs[i].owned_regions, region_id) {
            return true;
        }
        i = i + 1;
    }
    false
}

fn clear_cp_async_phase_writes(pws: &mut Vec<PhaseWrite>) {
    let mut kept: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if !(pws[i].is_async && !pws[i].is_cluster) {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

fn clear_mbarrier_region_phase_writes(pws: &mut Vec<PhaseWrite>, region_id: u32) {
    let mut kept: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < pws.len()
        invariant
            0 <= i <= pws@.len(),
        decreases pws@.len() - i,
    {
        if !(pws[i].is_cluster && pws[i].region_id == region_id) {
            kept.push(dup_phase_write(&pws[i]));
        }
        i = i + 1;
    }
    *pws = kept;
}

fn emit_pairwise_write_disjoint(
    cur: &PhaseWrite,
    existing: &Vec<PhaseWrite>,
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
    while i < existing.len()
        invariant
            0 <= i <= existing@.len(),
            init_len <= obligations@.len(),
            forall|oi: int|
                0 <= oi < init_len ==> #[trigger] obligations@[oi] == old(obligations)@[oi],
        decreases existing@.len() - i,
    {
        let pw = &existing[i];
        if pw.region_id == cur.region_id {
            obligations.push(
                ArithObligation::SharedWriteDisjoint {
                    site_id: cur.site_id,
                    region_id: cur.region_id,
                    byte_offset: cur.byte_offset.duplicate(),
                    width_bytes: cur.width_bytes,
                    guards: duplicate_guards(&cur.guards),
                    other_byte_offset: pw.byte_offset.duplicate(),
                    other_width_bytes: pw.width_bytes,
                    other_guards: duplicate_guards(&pw.guards),
                    is_cluster: cur.is_cluster || pw.is_cluster,
                    require_distinct_threads: !(cur.is_async && pw.is_async),
                },
            );
        }
        i = i + 1;
    }
}

fn emit_cross_branch_write_disjoint(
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
        if !has_phase_write(&base.phase_writes, wt.site_id, wt.region_id) {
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
                    we.site_id,
                    we.region_id,
                ) {
                    obligations.push(
                        ArithObligation::SharedWriteDisjoint {
                            site_id,
                            region_id: wt.region_id,
                            byte_offset: wt.byte_offset.duplicate(),
                            width_bytes: wt.width_bytes,
                            guards: duplicate_guards(&wt.guards),
                            other_byte_offset: we.byte_offset.duplicate(),
                            other_width_bytes: we.width_bytes,
                            other_guards: duplicate_guards(&we.guards),
                            is_cluster: wt.is_cluster || we.is_cluster,
                            require_distinct_threads: !(wt.is_async && we.is_async),
                        },
                    );
                }
                ei = ei + 1;
            }
        }
        ti = ti + 1;
    }
}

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
            in_divergent_if: false,
            open_cp: Vec::new(),
            cp_fifo: Vec::new(),
            mbs: Vec::new(),
            regions: Vec::new(),
            phase_writes: Vec::new(),
        }
    }

    fn duplicate(&self) -> (res: Self) {
        AbstractState {
            pdl_waited: self.pdl_waited,
            terminated: self.terminated,
            in_uniform_ctx: self.in_uniform_ctx,
            in_elect_one: self.in_elect_one,
            in_divergent_if: self.in_divergent_if,
            open_cp: vec_u32_dup(&self.open_cp),
            cp_fifo: dup_cp_fifo(&self.cp_fifo),
            mbs: dup_mbs(&self.mbs),
            regions: dup_regions(&self.regions),
            phase_writes: dup_phase_writes(&self.phase_writes),
        }
    }
}

fn is_cp_in_flight(st: &AbstractState, region_id: u32) -> (res: bool)
    ensures
        res == spec_is_cp_in_flight(st, region_id),
{
    if vec_u32_has(&st.open_cp, region_id) {
        return true;
    }
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
            !vec_u32_contains(st.open_cp@, region_id),
            forall|k: int|
                0 <= k < g ==> !vec_u32_contains((#[trigger] st.cp_fifo@[k])@, region_id),
        decreases st.cp_fifo@.len() - g,
    {
        if vec_u32_has(&st.cp_fifo[g], region_id) {
            return true;
        }
        g = g + 1;
    }
    false
}

fn is_mb_in_flight(st: &AbstractState, region_id: u32) -> (res: bool)
    ensures
        res == spec_is_mb_in_flight(st, region_id),
{
    let mut i: usize = 0;
    while i < st.mbs.len()
        invariant
            0 <= i <= st.mbs@.len(),
            forall|k: int|
                0 <= k < i ==> !vec_u32_contains((#[trigger] st.mbs@[k]).owned_regions@, region_id),
        decreases st.mbs@.len() - i,
    {
        if vec_u32_has(&st.mbs[i].owned_regions, region_id) {
            return true;
        }
        i = i + 1;
    }
    false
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

fn find_region(regions: &Vec<RegionState>, region_id: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(idx) => 0 <= idx < regions@.len() && regions@[idx as int].region_id == region_id,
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

fn set_region_wait_needs_barrier(regions: &mut Vec<RegionState>, region_id: u32) {
    match find_region(regions, region_id) {
        Some(i) => {
            let cur = regions[i];
            regions.set(
                i,
                RegionState {
                    region_id,
                    phase_read: cur.phase_read,
                    sync_written: cur.sync_written,
                    wait_needs_barrier: true,
                },
            );
        },
        None => {
            regions.push(
                RegionState {
                    region_id,
                    phase_read: false,
                    sync_written: false,
                    wait_needs_barrier: true,
                },
            );
        },
    }
}

fn clean_region(regions: &mut Vec<RegionState>, region_id: u32) {
    if let Some(i) = find_region(regions, region_id) {
        regions.set(
            i,
            RegionState {
                region_id,
                phase_read: false,
                sync_written: false,
                wait_needs_barrier: false,
            },
        );
    }
}

fn clear_all_barrier_regions(regions: &mut Vec<RegionState>) {
    let mut i: usize = 0;
    while i < regions.len()
        invariant
            0 <= i <= regions@.len(),
        decreases regions@.len() - i,
    {
        let rid = regions[i].region_id;
        regions.set(
            i,
            RegionState {
                region_id: rid,
                phase_read: false,
                sync_written: false,
                wait_needs_barrier: false,
            },
        );
        i = i + 1;
    }
}

/// Checks shared-memory read legality (neither in-flight async/mbarrier, nor awaiting CTA barrier,
/// nor written synchronously in the current phase) and marks `phase_read = true`.
fn check_shared_read(st: &mut AbstractState, region_id: u32, site_id: u32) -> (res: Result<
    (),
    Violation,
>)
    ensures
        res is Ok ==> (!spec_is_cp_in_flight(old(st), region_id) && !spec_is_mb_in_flight(
            old(st),
            region_id,
        )),
{
    if is_cp_in_flight(st, region_id) || is_mb_in_flight(st, region_id) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::SharedMemoryInFlightAccess,
                site_id,
            },
        );
    }
    match find_region(&st.regions, region_id) {
        Some(i) => {
            let cur = st.regions[i];
            if cur.wait_needs_barrier {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::SharedMemoryNeedsBarrier,
                        site_id,
                    },
                );
            }
            if cur.sync_written {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::SharedMemoryDataRace,
                        site_id,
                    },
                );
            }
            st.regions.set(
                i,
                RegionState {
                    region_id,
                    phase_read: true,
                    sync_written: false,
                    wait_needs_barrier: false,
                },
            );
        },
        None => {
            st.regions.push(
                RegionState {
                    region_id,
                    phase_read: true,
                    sync_written: false,
                    wait_needs_barrier: false,
                },
            );
        },
    }
    Ok(())
}

/// Checks cooperative shared-memory write legality (forbids writing in-flight, awaiting-barrier,
/// or phase-read regions [WAR]; allows multiple cooperative writes in the same fill phase while
/// emitting `SharedWriteDisjoint` for dual-SMT verification).
fn check_shared_write(st: &mut AbstractState, region_id: u32, site_id: u32) -> (res: Result<
    (),
    Violation,
>)
    ensures
        res is Ok ==> (!spec_is_cp_in_flight(old(st), region_id) && !spec_is_mb_in_flight(
            old(st),
            region_id,
        )),
{
    if is_cp_in_flight(st, region_id) || is_mb_in_flight(st, region_id) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::SharedMemoryInFlightAccess,
                site_id,
            },
        );
    }
    match find_region(&st.regions, region_id) {
        Some(i) => {
            let cur = st.regions[i];
            if cur.wait_needs_barrier {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::SharedMemoryNeedsBarrier,
                        site_id,
                    },
                );
            }
            if cur.phase_read {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::SharedMemoryDataRace,
                        site_id,
                    },
                );
            }
            st.regions.set(
                i,
                RegionState {
                    region_id,
                    phase_read: false,
                    sync_written: true,
                    wait_needs_barrier: false,
                },
            );
        },
        None => {
            st.regions.push(
                RegionState {
                    region_id,
                    phase_read: false,
                    sync_written: true,
                    wait_needs_barrier: false,
                },
            );
        },
    }
    Ok(())
}

fn is_cp_fifo_in_flight(st: &AbstractState, region_id: u32) -> (res: bool) {
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
        decreases st.cp_fifo@.len() - g,
    {
        if vec_u32_has(&st.cp_fifo[g], region_id) {
            return true;
        }
        g = g + 1;
    }
    false
}

/// Checks whether a region can safely accept a new `cp.async` staging write (permits multiple
/// cooperative `cp.async`s into the same open group, rejects committed in-flight `cp_fifo`,
/// WAR against `phase_read`, WAW against `sync_written`, or active `mbarrier` / awaiting-barrier state).
fn check_cp_async_target(st: &AbstractState, region_id: u32, site_id: u32) -> (res: Result<
    (),
    Violation,
>)
    ensures
        res is Ok ==> !spec_is_mb_in_flight(st, region_id),
{
    if is_mb_in_flight(st, region_id) || is_cp_fifo_in_flight(st, region_id) {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::SharedMemoryInFlightAccess,
                site_id,
            },
        );
    }
    if let Some(i) = find_region(&st.regions, region_id) {
        let cur = st.regions[i];
        if cur.wait_needs_barrier {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::SharedMemoryNeedsBarrier,
                    site_id,
                },
            );
        }
        if cur.phase_read || cur.sync_written {
            return Err(
                Violation {
                    domain: CheckDomain::Sync,
                    kind: ViolationKind::SharedMemoryDataRace,
                    site_id,
                },
            );
        }
    }
    Ok(())
}

/// Checks concurrent SPMD cross-branch shared-memory races between `then` and `else` of a
/// non-uniform `If` (if one branch wrote a region while the sibling read or wrote it without an
/// intervening barrier, fail closed!).
fn check_cross_branch_regions(
    base: &AbstractState,
    a: &AbstractState,
    b: &AbstractState,
    site_id: u32,
) -> (res: Result<(), Violation>) {
    let mut i: usize = 0;
    while i < a.regions.len()
        invariant
            0 <= i <= a.regions@.len(),
        decreases a.regions@.len() - i,
    {
        let ra = a.regions[i];
        let base_read = match find_region(&base.regions, ra.region_id) {
            Some(bi) => base.regions[bi].phase_read,
            None => false,
        };
        let base_written = match find_region(&base.regions, ra.region_id) {
            Some(bi) => base.regions[bi].sync_written,
            None => false,
        };
        let a_new_read = ra.phase_read && !base_read;
        let a_new_write = ra.sync_written && !base_written;
        if let Some(bj) = find_region(&b.regions, ra.region_id) {
            let rb = b.regions[bj];
            let b_new_read = rb.phase_read && !base_read;
            let b_new_write = rb.sync_written && !base_written;
            if (a_new_write && b_new_read) || (b_new_write && a_new_read) {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::SharedMemoryDataRace,
                        site_id,
                    },
                );
            }
        }
        i = i + 1;
    }
    Ok(())
}

/// Joins two surviving branch states conservatively (`pdl_waited = a && b`, `regions = union`,
/// `cp_fifo`/`mbs` merged conservatively).
fn join_states(a: &AbstractState, b: &AbstractState) -> (res: AbstractState)
    ensures
        res.pdl_waited == (a.pdl_waited && b.pdl_waited),
        res.in_uniform_ctx == (a.in_uniform_ctx && b.in_uniform_ctx),
{
    let mut regions = dup_regions(&a.regions);
    let mut i: usize = 0;
    while i < b.regions.len()
        invariant
            0 <= i <= b.regions@.len(),
        decreases b.regions@.len() - i,
    {
        let rb = b.regions[i];
        match find_region(&regions, rb.region_id) {
            Some(idx) => {
                let ra = regions[idx];
                regions.set(
                    idx,
                    RegionState {
                        region_id: rb.region_id,
                        phase_read: ra.phase_read || rb.phase_read,
                        sync_written: ra.sync_written || rb.sync_written,
                        wait_needs_barrier: ra.wait_needs_barrier || rb.wait_needs_barrier,
                    },
                );
            },
            None => {
                regions.push(rb);
            },
        }
        i = i + 1;
    }

    let mut open_cp = vec_u32_dup(&a.open_cp);
    let mut j: usize = 0;
    while j < b.open_cp.len()
        invariant
            0 <= j <= b.open_cp@.len(),
        decreases b.open_cp@.len() - j,
    {
        vec_u32_push_unique(&mut open_cp, b.open_cp[j]);
        j = j + 1;
    }

    // Keep the deeper cp.async FIFO queue (and union regions at overlapping indices).
    let mut cp_fifo = if a.cp_fifo.len() >= b.cp_fifo.len() {
        dup_cp_fifo(&a.cp_fifo)
    } else {
        dup_cp_fifo(&b.cp_fifo)
    };
    let shorter = if a.cp_fifo.len() < b.cp_fifo.len() {
        &a.cp_fifo
    } else {
        &b.cp_fifo
    };
    let mut g: usize = 0;
    while g < shorter.len()
        invariant
            0 <= g <= shorter@.len(),
            shorter@.len() <= cp_fifo@.len(),
        decreases shorter@.len() - g,
    {
        let mut cur = vec_u32_dup(&cp_fifo[g]);
        let mut r: usize = 0;
        while r < shorter[g].len()
            invariant
                g < shorter@.len(),
                0 <= r <= shorter@[g as int]@.len(),
            decreases shorter@[g as int]@.len() - r,
        {
            vec_u32_push_unique(&mut cur, shorter[g][r]);
            r = r + 1;
        }
        cp_fifo.set(g, cur);
        g = g + 1;
    }

    // Join mbarrier state conservatively: keep barriers present in BOTH branches (preserving
    // fenced only if fenced in both, parity Exact only if identical in both else Toggled).
    let mut mbs: Vec<MbarrierState> = Vec::new();
    let mut m: usize = 0;
    while m < a.mbs.len()
        invariant
            0 <= m <= a.mbs@.len(),
        decreases a.mbs@.len() - m,
    {
        let ma = &a.mbs[m];
        if let Some(bi) = find_mbarrier(&b.mbs, ma.mb_id) {
            let mb = &b.mbs[bi];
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
            let mut owned = vec_u32_dup(&ma.owned_regions);
            let mut oi: usize = 0;
            while oi < mb.owned_regions.len()
                invariant
                    0 <= oi <= mb.owned_regions@.len(),
                decreases mb.owned_regions@.len() - oi,
            {
                vec_u32_push_unique(&mut owned, mb.owned_regions[oi]);
                oi = oi + 1;
            }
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
                    owned_regions: owned,
                },
            );
        }
        m = m + 1;
    }

    let mut phase_writes = dup_phase_writes(&a.phase_writes);
    merge_phase_writes(&mut phase_writes, &b.phase_writes);

    AbstractState {
        pdl_waited: a.pdl_waited && b.pdl_waited,
        terminated: a.terminated && b.terminated,
        in_uniform_ctx: a.in_uniform_ctx && b.in_uniform_ctx,
        in_elect_one: a.in_elect_one && b.in_elect_one,
        in_divergent_if: a.in_divergent_if || b.in_divergent_if,
        open_cp,
        cp_fifo,
        mbs,
        regions,
        phase_writes,
    }
}

/// Checks whether `after <= inv` (inductive loop fixed-point check: no FIFO growth, no weaker
/// PDL guarantee, no new region flags or unbalanced mbarrier states).
fn state_leq(after: &AbstractState, inv: &AbstractState) -> (res: bool) {
    if inv.pdl_waited && !after.pdl_waited {
        return false;
    }
    if inv.in_uniform_ctx && !after.in_uniform_ctx {
        return false;
    }
    if !vec_u32_subset(&after.open_cp, &inv.open_cp) {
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
        if !vec_u32_subset(&after.cp_fifo[g], &inv.cp_fifo[g]) {
            return false;
        }
        g = g + 1;
    }
    let mut r: usize = 0;
    while r < after.regions.len()
        invariant
            0 <= r <= after.regions@.len(),
        decreases after.regions@.len() - r,
    {
        let ra = after.regions[r];
        match find_region(&inv.regions, ra.region_id) {
            Some(ii) => {
                let ri = inv.regions[ii];
                if (ra.phase_read && !ri.phase_read) || (ra.sync_written && !ri.sync_written) || (
                ra.wait_needs_barrier && !ri.wait_needs_barrier) {
                    return false;
                }
            },
            None => {
                if ra.phase_read || ra.sync_written || ra.wait_needs_barrier {
                    return false;
                }
            },
        }
        r = r + 1;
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
                    != mi.submitted_tx_bytes || !vec_u32_subset(
                    &ma.owned_regions,
                    &mi.owned_regions,
                ) {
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
                    || !ma.owned_regions.is_empty() {
                    return false;
                }
            },
        }
        m = m + 1;
    }
    if !phase_writes_subset(&after.phase_writes, &inv.phase_writes) {
        return false;
    }
    true
}

/// Checks exit invariants: empty `cp.async` open/FIFO queues and zero pending `mbarrier` tx bytes.
fn check_exit_balance(st: &AbstractState, site_id: u32) -> (res: Result<(), Violation>)
    ensures
        res is Ok <==> spec_exit_balanced(st),
{
    if !st.open_cp.is_empty() || !st.cp_fifo.is_empty() {
        return Err(
            Violation {
                domain: CheckDomain::Sync,
                kind: ViolationKind::CpAsyncUnbalancedOnExit,
                site_id,
            },
        );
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
            exists|bi: int| #[trigger]
                buffer_at(launch.buffers@, *buf_id, bi) && launch.buffers@[bi].writable && {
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
                        ) => s == site_id && b == *buf_id && linear_expr_eq(out_se, *se)
                            && guards_eq(g@, guards),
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
                        } => s == site_id && b == *buf_id && linear_expr_eq(r, *row)
                            && linear_expr_eq(c, *col) && w == *width_elems && linear_expr_eq(
                            dr,
                            launch.buffers@[bi].dim_rows,
                        ) && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(
                            g@,
                            guards,
                        ),
                        _ => false,
                    }
                }
        },
        CoreInst::SharedLoad { region_id, byte_offset, width_bytes }
        | CoreInst::LdMatrix { region_id, byte_offset, width_bytes, .. } => {
            new_obs.len() == n + 1 && match new_obs[n] {
                ArithObligation::SharedInBounds {
                    site_id: s,
                    region_id: rid,
                    byte_offset: off,
                    width_bytes: wb,
                    smem_limit: lim,
                    guards: g,
                } => s == site_id && rid == *region_id && linear_expr_eq(off, *byte_offset) && wb
                    == *width_bytes && lim == launch.max_smem_limit && guards_eq(g@, guards),
                _ => false,
            }
        },
        CoreInst::SharedStore { region_id, byte_offset, width_bytes }
        | CoreInst::ClusterStoreAsync { region_id, byte_offset, width_bytes, .. } => {
            new_obs.len() >= n + 2 && match (new_obs[n], new_obs[n + 1]) {
                (
                    ArithObligation::SharedInBounds {
                        site_id: s1,
                        region_id: r1,
                        byte_offset: o1,
                        width_bytes: w1,
                        smem_limit: lim,
                        guards: g1,
                    },
                    ArithObligation::SharedWriteDisjoint {
                        site_id: s2,
                        region_id: r2,
                        byte_offset: o2,
                        width_bytes: w2,
                        guards: g2,
                        other_byte_offset: oo2,
                        other_width_bytes: ow2,
                        other_guards: og2,
                        ..
                    },
                ) => s1 == site_id && r1 == *region_id && linear_expr_eq(o1, *byte_offset) && w1
                    == *width_bytes && lim == launch.max_smem_limit && guards_eq(g1@, guards) && s2
                    == site_id && r2 == *region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == *width_bytes && guards_eq(g2@, guards) && linear_expr_eq(oo2, *byte_offset)
                    && ow2 == *width_bytes && guards_eq(og2@, guards),
                _ => false,
            }
        },
        CoreInst::CpAsync {
            buf_id,
            src_row,
            src_col,
            width_elems,
            addr_width,
            dst_region_id,
            dst_byte_offset,
            dst_width_bytes,
        } => {
            exists|bi: int| #[trigger]
                buffer_at(launch.buffers@, *buf_id, bi) && {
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
                            && linear_expr_eq(c, *src_col) && w == *width_elems && linear_expr_eq(
                            dr,
                            launch.buffers@[bi].dim_rows,
                        ) && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(
                            g@,
                            guards,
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
                            ArithObligation::SharedWriteDisjoint {
                                site_id: s2,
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
                        ) && w1 == *dst_width_bytes && lim == launch.max_smem_limit && guards_eq(
                            g1@,
                            guards,
                        ) && s2 == site_id && r2 == *dst_region_id && linear_expr_eq(
                            o2,
                            *dst_byte_offset,
                        ) && w2 == *dst_width_bytes && guards_eq(g2@, guards) && linear_expr_eq(
                            oo2,
                            *dst_byte_offset,
                        ) && ow2 == *dst_width_bytes && guards_eq(og2@, guards),
                        _ => false,
                    }
                }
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
        _ => true,
    }
}

fn check_inst(
    site_id: u32,
    inst: &CoreInst,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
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
    let smem_limit = launch.max_smem_limit;
    match inst {
        CoreInst::GridDepWait => {
            st.pdl_waited = true;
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
        CoreInst::GlobalLoad { buf_id, row, col, width_elems, addr_width, cache_hint } => {
            if matches!(cache_hint, CacheHint::L2EvictFirst) && launch.cuda_minor_version < 4 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::UnsafeL2CacheHintPreCuda134,
                        site_id,
                    },
                );
            }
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
            if matches!(addr_width, AddrWidth::U32Offset) {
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
        },
        CoreInst::GlobalStore { buf_id, row, col, width_elems, addr_width, slot_expr } => {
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
                match slot_expr {
                    Some(se) => {
                        obligations.push(
                            ArithObligation::NullSlotExcluded {
                                site_id,
                                buf_id: *buf_id,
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
                    buf_id: *buf_id,
                    row: row.duplicate(),
                    col: col.duplicate(),
                    width_elems: *width_elems,
                    dim_rows: launch.buffers[bi].dim_rows.duplicate(),
                    dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                    guards: duplicate_guards(guards),
                },
            );
            if matches!(addr_width, AddrWidth::U32Offset) {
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
        },
        CoreInst::SharedLoad { region_id, byte_offset, width_bytes } => {
            check_shared_read(st, *region_id, site_id)?;
            obligations.push(
                ArithObligation::SharedInBounds {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    smem_limit,
                    guards: duplicate_guards(guards),
                },
            );
        },
        CoreInst::SharedStore { region_id, byte_offset, width_bytes } => {
            check_shared_write(st, *region_id, site_id)?;
            obligations.push(
                ArithObligation::SharedInBounds {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    smem_limit,
                    guards: duplicate_guards(guards),
                },
            );
            obligations.push(
                ArithObligation::SharedWriteDisjoint {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    guards: duplicate_guards(guards),
                    other_byte_offset: byte_offset.duplicate(),
                    other_width_bytes: *width_bytes,
                    other_guards: duplicate_guards(guards),
                    is_cluster: false,
                    require_distinct_threads: true,
                },
            );
            let cur_pw = PhaseWrite {
                site_id,
                region_id: *region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes: *width_bytes,
                guards: duplicate_guards(guards),
                is_cluster: false,
                is_async: false,
            };
            emit_pairwise_write_disjoint(&cur_pw, &st.phase_writes, obligations);
            push_phase_write_unique(&mut st.phase_writes, cur_pw);
        },
        CoreInst::ClusterStoreAsync { region_id, mb_id, byte_offset, width_bytes } => {
            if st.in_divergent_if && !st.in_elect_one {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierMutationInDivergentBranch,
                        site_id,
                    },
                );
            }
            let mi = match find_mbarrier(&st.mbs, *mb_id) {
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
            if st.mbs[mi].submitted_tx_bytes > u32::MAX - *width_bytes {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierTxBytesOverflow,
                        site_id,
                    },
                );
            }
            let next_sub = st.mbs[mi].submitted_tx_bytes + *width_bytes;
            let mut owned = vec_u32_dup(&st.mbs[mi].owned_regions);
            vec_u32_push_unique(&mut owned, *region_id);
            st.mbs.set(
                mi,
                MbarrierState {
                    mb_id: st.mbs[mi].mb_id,
                    fenced: st.mbs[mi].fenced,
                    parity: st.mbs[mi].parity,
                    expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
                    submitted_tx_bytes: next_sub,
                    owned_regions: owned,
                },
            );
            obligations.push(
                ArithObligation::SharedInBounds {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    smem_limit,
                    guards: duplicate_guards(guards),
                },
            );
            obligations.push(
                ArithObligation::SharedWriteDisjoint {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    guards: duplicate_guards(guards),
                    other_byte_offset: byte_offset.duplicate(),
                    other_width_bytes: *width_bytes,
                    other_guards: duplicate_guards(guards),
                    is_cluster: true,
                    require_distinct_threads: true,
                },
            );
            let cur_pw = PhaseWrite {
                site_id,
                region_id: *region_id,
                byte_offset: byte_offset.duplicate(),
                width_bytes: *width_bytes,
                guards: duplicate_guards(guards),
                is_cluster: true,
                is_async: true,
            };
            emit_pairwise_write_disjoint(&cur_pw, &st.phase_writes, obligations);
            push_phase_write_unique(&mut st.phase_writes, cur_pw);
        },
        CoreInst::CpAsync {
            buf_id,
            src_row,
            src_col,
            width_elems,
            addr_width,
            dst_region_id,
            dst_byte_offset,
            dst_width_bytes,
        } => {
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
            check_cp_async_target(st, *dst_region_id, site_id)?;
            vec_u32_push_unique(&mut st.open_cp, *dst_region_id);
            obligations.push(
                ArithObligation::GlobalInBounds2D {
                    site_id,
                    buf_id: *buf_id,
                    row: src_row.duplicate(),
                    col: src_col.duplicate(),
                    width_elems: *width_elems,
                    dim_rows: launch.buffers[bi].dim_rows.duplicate(),
                    dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                    guards: duplicate_guards(guards),
                },
            );
            if matches!(addr_width, AddrWidth::U32Offset) {
                obligations.push(
                    ArithObligation::U32OffsetNoOverflow {
                        site_id,
                        buf_id: *buf_id,
                        row: src_row.duplicate(),
                        col: src_col.duplicate(),
                        width_elems: *width_elems,
                        dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                        guards: duplicate_guards(guards),
                    },
                );
            }
            obligations.push(
                ArithObligation::SharedInBounds {
                    site_id,
                    region_id: *dst_region_id,
                    byte_offset: dst_byte_offset.duplicate(),
                    width_bytes: *dst_width_bytes,
                    smem_limit,
                    guards: duplicate_guards(guards),
                },
            );
            obligations.push(
                ArithObligation::SharedWriteDisjoint {
                    site_id,
                    region_id: *dst_region_id,
                    byte_offset: dst_byte_offset.duplicate(),
                    width_bytes: *dst_width_bytes,
                    guards: duplicate_guards(guards),
                    other_byte_offset: dst_byte_offset.duplicate(),
                    other_width_bytes: *dst_width_bytes,
                    other_guards: duplicate_guards(guards),
                    is_cluster: false,
                    require_distinct_threads: true,
                },
            );
            let cur_pw = PhaseWrite {
                site_id,
                region_id: *dst_region_id,
                byte_offset: dst_byte_offset.duplicate(),
                width_bytes: *dst_width_bytes,
                guards: duplicate_guards(guards),
                is_cluster: false,
                is_async: true,
            };
            emit_pairwise_write_disjoint(&cur_pw, &st.phase_writes, obligations);
            push_phase_write_unique(&mut st.phase_writes, cur_pw);
        },
        CoreInst::CpAsyncCommit => {
            if !st.open_cp.is_empty() {
                let grp = vec_u32_dup(&st.open_cp);
                st.open_cp.clear();
                st.cp_fifo.push(grp);
            }
            clear_cp_async_phase_writes(&mut st.phase_writes);
        },
        CoreInst::CpAsyncWaitGroup { max_pending } => {
            let keep = *max_pending as usize;
            if st.cp_fifo.len() > keep {
                let pop_count = st.cp_fifo.len() - keep;
                let mut popped_regions: Vec<u32> = Vec::new();
                let mut p: usize = 0;
                while p < pop_count
                    invariant
                        0 <= p <= pop_count,
                        pop_count <= st.cp_fifo@.len(),
                    decreases pop_count - p,
                {
                    let mut r: usize = 0;
                    while r < st.cp_fifo[p].len()
                        invariant
                            p < pop_count,
                            pop_count <= st.cp_fifo@.len(),
                            0 <= r <= st.cp_fifo@[p as int]@.len(),
                        decreases st.cp_fifo@[p as int]@.len() - r,
                    {
                        vec_u32_push_unique(&mut popped_regions, st.cp_fifo[p][r]);
                        r = r + 1;
                    }
                    p = p + 1;
                }
                let mut remaining: Vec<Vec<u32>> = Vec::new();
                let mut k: usize = pop_count;
                while k < st.cp_fifo.len()
                    invariant
                        pop_count <= k <= st.cp_fifo@.len(),
                    decreases st.cp_fifo@.len() - k,
                {
                    remaining.push(vec_u32_dup(&st.cp_fifo[k]));
                    k = k + 1;
                }
                st.cp_fifo = remaining;
                // Only transition popped regions that are NOT still in-flight in a newer group.
                let mut pi: usize = 0;
                while pi < popped_regions.len()
                    invariant
                        0 <= pi <= popped_regions@.len(),
                    decreases popped_regions@.len() - pi,
                {
                    let rid = popped_regions[pi];
                    if !is_cp_in_flight(st, rid) {
                        set_region_wait_needs_barrier(&mut st.regions, rid);
                    }
                    pi = pi + 1;
                }
            }
        },
        CoreInst::BarSync => {
            if !st.in_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BarrierDivergence,
                        site_id,
                    },
                );
            }
            // Retires `WaitCompletedNeedsBarrier` and sync phase flags while preserving in-flight
            // `cp_fifo` and `mbarrier` regions untouched.

            clear_all_barrier_regions(&mut st.regions);
            clear_sync_phase_writes(&mut st.phase_writes);
        },
        CoreInst::ClusterBarrierWait => {
            if !st.in_uniform_ctx {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::BarrierDivergence,
                        site_id,
                    },
                );
            }
            clear_all_barrier_regions(&mut st.regions);
            clear_cluster_barrier_phase_writes(&mut st.phase_writes, &st.mbs);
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
        CoreInst::MbarrierInit { mb_id } => {
            if st.in_divergent_if && !st.in_elect_one {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierMutationInDivergentBranch,
                        site_id,
                    },
                );
            }
            let fresh = MbarrierState {
                mb_id: *mb_id,
                fenced: false,
                parity: MbarrierParityState::Exact(0),
                expected_tx_bytes: 0,
                submitted_tx_bytes: 0,
                owned_regions: Vec::new(),
            };
            match find_mbarrier(&st.mbs, *mb_id) {
                Some(mi) => st.mbs.set(mi, fresh),
                None => st.mbs.push(fresh),
            }
        },
        CoreInst::MbarrierInitFence => {
            let mut mi: usize = 0;
            while mi < st.mbs.len()
                invariant
                    0 <= mi <= st.mbs@.len(),
                decreases st.mbs@.len() - mi,
            {
                let owned = vec_u32_dup(&st.mbs[mi].owned_regions);
                st.mbs.set(
                    mi,
                    MbarrierState {
                        mb_id: st.mbs[mi].mb_id,
                        fenced: true,
                        parity: st.mbs[mi].parity,
                        expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
                        submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
                        owned_regions: owned,
                    },
                );
                mi = mi + 1;
            }
        },
        CoreInst::MbarrierArriveExpectTx { mb_id, tx_bytes } => {
            if st.in_divergent_if && !st.in_elect_one {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierMutationInDivergentBranch,
                        site_id,
                    },
                );
            }
            let mi = match find_mbarrier(&st.mbs, *mb_id) {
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
            if st.mbs[mi].expected_tx_bytes > u32::MAX - *tx_bytes {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::MbarrierTxBytesOverflow,
                        site_id,
                    },
                );
            }
            let next_exp = st.mbs[mi].expected_tx_bytes + *tx_bytes;
            let owned = vec_u32_dup(&st.mbs[mi].owned_regions);
            st.mbs.set(
                mi,
                MbarrierState {
                    mb_id: st.mbs[mi].mb_id,
                    fenced: st.mbs[mi].fenced,
                    parity: st.mbs[mi].parity,
                    expected_tx_bytes: next_exp,
                    submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
                    owned_regions: owned,
                },
            );
        },
        CoreInst::MbarrierTryWait { mb_id, parity } => {
            let mi = match find_mbarrier(&st.mbs, *mb_id) {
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
            let next_parity = match (*parity, st.mbs[mi].parity) {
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
            let retired_regions = vec_u32_dup(&st.mbs[mi].owned_regions);
            st.mbs.set(
                mi,
                MbarrierState {
                    mb_id: st.mbs[mi].mb_id,
                    fenced: st.mbs[mi].fenced,
                    parity: next_parity,
                    expected_tx_bytes: 0,
                    submitted_tx_bytes: 0,
                    owned_regions: Vec::new(),
                },
            );
            // Retire ONLY regions owned by `mb_id`: uniform try_wait cleans CTA-wide;
            // non-uniform try_wait marks `wait_needs_barrier` requiring a subsequent `bar.sync`.
            let mut ri: usize = 0;
            while ri < retired_regions.len()
                invariant
                    0 <= ri <= retired_regions@.len(),
                decreases retired_regions@.len() - ri,
            {
                let rid = retired_regions[ri];
                if !is_mb_in_flight(st, rid) {
                    clear_mbarrier_region_phase_writes(&mut st.phase_writes, rid);
                    if st.in_uniform_ctx {
                        clean_region(&mut st.regions, rid);
                    } else {
                        set_region_wait_needs_barrier(&mut st.regions, rid);
                    }
                }
                ri = ri + 1;
            }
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
            check_swizzle_layout(*swizzle, *tile_rows, *row_bytes, site_id)?;
            check_shared_read(st, *region_id, site_id)?;
            obligations.push(
                ArithObligation::SharedInBounds {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    smem_limit,
                    guards: duplicate_guards(guards),
                },
            );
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
            if kind.needs_sm120a() && !matches!(launch.target_sm, TargetArch::Sm120a) {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::BlockScaledMmaRequiresSm120a,
                        site_id,
                    },
                );
            }
            check_mma_collective(*kind, *membermask, *active_lanes_mask, *acc_dtype, site_id)?;
            if kind.needs_sm120a() {
                obligations.push(
                    ArithObligation::MmaScaleMapping {
                        site_id,
                        kind: *kind,
                        lane_expr: lane_expr.duplicate(),
                        sfa_row_expr: sfa_row_expr.duplicate(),
                        sfb_col_expr: sfb_col_expr.duplicate(),
                        guards: duplicate_guards(guards),
                    },
                );
            }
        },
        CoreInst::Return => {
            check_exit_balance(st, site_id)?;
            st.terminated = true;
        },
    }
    Ok(())
}

fn check_block(
    stmts: &Vec<CoreStmt>,
    launch: &LaunchContract,
    guards: &mut Vec<LinearCmp>,
    st: &mut AbstractState,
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
        check_stmt(&stmts[i], launch, guards, st, obligations, fuel)?;
        i = i + 1;
    }
    Ok(())
}

fn check_stmt(
    stmt: &CoreStmt,
    launch: &LaunchContract,
    guards: &mut Vec<LinearCmp>,
    st: &mut AbstractState,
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
            check_inst(*site_id, inst, launch, guards, st, obligations)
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
                in_divergent_if: st.in_divergent_if,
                open_cp: Vec::new(),
                cp_fifo: Vec::new(),
                mbs: dup_mbs(&st.mbs),
                regions: dup_regions(&st.regions),
                phase_writes: dup_phase_writes(&st.phase_writes),
            };
            check_block(body, launch, &mut inner_guards, &mut inner_st, obligations, fuel - 1)?;
            if !inner_st.open_cp.is_empty() || !inner_st.cp_fifo.is_empty() {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::ElectOneLeaksCpAsync,
                        site_id: *site_id,
                    },
                );
            }
            // Merge ONLY CTA-shared `mbs`, `regions`, and `phase_writes`; per-thread `pdl_waited`/`cp_fifo` do not leak.

            st.mbs = inner_st.mbs;
            st.regions = inner_st.regions;
            merge_phase_writes(&mut st.phase_writes, &inner_st.phase_writes);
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
            let mut else_guards = duplicate_guards(guards);
            match cond {
                BranchCond::Linear(cmp) => {
                    then_guards.push(cmp.duplicate());
                    else_guards.push(cmp.negated());
                },
                BranchCond::OpaqueNonUniform => {},
            }

            let mut then_st = st.duplicate();
            let mut else_st = st.duplicate();
            if !cond_uniform {
                then_st.in_uniform_ctx = false;
                else_st.in_uniform_ctx = false;
                then_st.in_divergent_if = true;
                else_st.in_divergent_if = true;
            }
            check_block(then_body, launch, &mut then_guards, &mut then_st, obligations, fuel - 1)?;
            check_block(else_body, launch, &mut else_guards, &mut else_st, obligations, fuel - 1)?;

            if !cond_uniform {
                check_cross_branch_regions(&base_st, &then_st, &else_st, *site_id)?;
                emit_cross_branch_write_disjoint(
                    &base_st,
                    &then_st,
                    &else_st,
                    *site_id,
                    obligations,
                );
            }
            if then_st.terminated && else_st.terminated {
                st.terminated = true;
            } else if then_st.terminated && !else_st.terminated {
                // Early return in `then`: remaining threads satisfy `!cond` and lose uniformity if divergent.
                *st = else_st;
                st.in_uniform_ctx = base_st.in_uniform_ctx && cond_uniform;
                st.in_divergent_if = base_st.in_divergent_if;
                if let BranchCond::Linear(cmp) = cond {
                    guards.push(cmp.negated());
                }
            } else if !then_st.terminated && else_st.terminated {
                *st = then_st;
                st.in_uniform_ctx = base_st.in_uniform_ctx && cond_uniform;
                st.in_divergent_if = base_st.in_divergent_if;
                if let BranchCond::Linear(cmp) = cond {
                    guards.push(cmp.duplicate());
                }
            } else {
                let mut joined = join_states(&then_st, &else_st);
                joined.in_uniform_ctx = base_st.in_uniform_ctx;
                joined.in_divergent_if = base_st.in_divergent_if;
                *st = joined;
            }
            Ok(())
        },
        CoreStmt::Loop { site_id, cond, body } => {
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
            let pre_st = st.duplicate();

            let mut body_guards_1 = duplicate_guards(guards);
            if let BranchCond::Linear(cmp) = cond {
                body_guards_1.push(cmp.duplicate());
            }
            let mut st_pass1 = st.duplicate();
            if !cond_uniform {
                st_pass1.in_uniform_ctx = false;
                st_pass1.in_divergent_if = true;
            }
            check_block(body, launch, &mut body_guards_1, &mut st_pass1, obligations, fuel - 1)?;

            let mut inv_st = join_states(&pre_st, &st_pass1);
            inv_st.in_uniform_ctx = pre_st.in_uniform_ctx && cond_uniform;
            inv_st.in_divergent_if = pre_st.in_divergent_if || !cond_uniform;

            // Second pass validates that `inv_st` is an inductive fixed point (`st_pass2 <= inv_st`).
            let mut body_guards_2 = duplicate_guards(guards);
            if let BranchCond::Linear(cmp) = cond {
                body_guards_2.push(cmp.duplicate());
            }
            let mut st_pass2 = inv_st.duplicate();
            check_block(body, launch, &mut body_guards_2, &mut st_pass2, obligations, fuel - 1)?;
            if !state_leq(&st_pass2, &inv_st) {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::LoopStateNotInductive,
                        site_id: *site_id,
                    },
                );
            }
            inv_st.in_uniform_ctx = pre_st.in_uniform_ctx;
            inv_st.in_divergent_if = pre_st.in_divergent_if;
            *st = inv_st;
            Ok(())
        },
    }
}

/// Top-level Verus-verified certified VC generator.
///
/// Consumes structured `CoreProgram` and `LaunchContract` directly:
/// - Validates static launch geometry (`block_threads`, `smem`, `cluster`), target ISA, PDL
///   wait-dominance, framing, `null_slot`, byte-denominated swizzle conflict-freedom, pipelined
///   `cp.async` FIFO, per-`mbarrier` parity/tx/fence balance, CTA/cross-branch DRF, ITS masks,
///   and MMA accumulator precision.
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
    let mut st = AbstractState::initial();
    let mut guards: Vec<LinearCmp> = Vec::new();
    let mut obligations: Vec<ArithObligation> = Vec::new();

    check_block(
        &prog.body,
        launch,
        &mut guards,
        &mut st,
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
    use crate::ir::{CmpOp, DType, LinearExpr, MmaKind, SwizzleKind, VarScope};

    fn sample_launch(pdl: bool, cluster_ctas: u32) -> LaunchContract {
        LaunchContract {
            target_sm: TargetArch::Sm120a,
            cuda_minor_version: 0,
            block_threads: 256,
            static_smem_bytes: 0,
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
            ],
        }
    }

    #[test]
    fn double_buffered_cp_async_ping_pong_passes_and_protects_in_flight_stage() {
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
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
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
                        dst_region_id: 1,
                        dst_byte_offset: LinearExpr::constant(2048),
                        dst_width_bytes: 16,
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
                        tile_rows: 16,
                        row_bytes: 128,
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
                        region_id: 1,
                        byte_offset: LinearExpr::constant(2048),
                        width_bytes: 16,
                        membermask: 0xffff_ffff,
                        active_lanes_mask: 0xffff_ffff,
                        swizzle: SwizzleKind::Xor128B,
                        tile_rows: 16,
                        row_bytes: 128,
                    },
                },
                CoreStmt::Inst {
                    site_id: 11,
                    inst: CoreInst::Return,
                },
            ],
        };
        let obs = emit_verified_obligations(&prog, &launch).expect("valid ping-pong should pass");
        assert!(obs.len() >= 8);

        // Reading stage 1 right after wait_group 1 + bar.sync MUST fail (still in-flight!).
        let mut bad = prog;
        bad.body[6] = CoreStmt::Inst {
            site_id: 7,
            inst: CoreInst::SharedLoad {
                region_id: 1,
                byte_offset: LinearExpr::constant(2048),
                width_bytes: 16,
            },
        };
        let err = emit_verified_obligations(&bad, &launch).unwrap_err();
        assert_eq!(err.kind, ViolationKind::SharedMemoryInFlightAccess);
    }

    #[test]
    fn cp_async_wait_group_zero_without_bar_sync_is_rejected() {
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
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                    },
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::SharedLoad {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                    },
                },
            ],
        };
        let err = emit_verified_obligations(&prog, &launch).unwrap_err();
        assert_eq!(err.kind, ViolationKind::SharedMemoryNeedsBarrier);
    }

    #[test]
    fn elect_one_mbarrier_cluster_protocol_passes() {
        let launch = sample_launch(false, 16);
        let tid_eq_0 = LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Eq,
            rhs: LinearExpr::constant(0),
        };
        let prog = CoreProgram {
            body: vec![
                CoreStmt::ElectOne {
                    site_id: 1,
                    guard: tid_eq_0.duplicate(),
                    body: vec![CoreStmt::Inst {
                        site_id: 2,
                        inst: CoreInst::MbarrierInit { mb_id: 0 },
                    }],
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::MbarrierInitFence,
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::ClusterBarrierArrive,
                },
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::ClusterBarrierWait,
                },
                CoreStmt::ElectOne {
                    site_id: 6,
                    guard: tid_eq_0,
                    body: vec![
                        CoreStmt::Inst {
                            site_id: 7,
                            inst: CoreInst::MbarrierArriveExpectTx {
                                mb_id: 0,
                                tx_bytes: 16,
                            },
                        },
                        CoreStmt::Inst {
                            site_id: 8,
                            inst: CoreInst::ClusterStoreAsync {
                                region_id: 2,
                                mb_id: 0,
                                byte_offset: LinearExpr::constant(0),
                                width_bytes: 16,
                            },
                        },
                    ],
                },
                CoreStmt::Inst {
                    site_id: 9,
                    inst: CoreInst::MbarrierTryWait {
                        mb_id: 0,
                        parity: ParityMode::Fixed(0),
                    },
                },
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::SharedLoad {
                        region_id: 2,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 16,
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&prog, &launch).expect("valid cluster mbarrier passes");
        assert!(obs
            .iter()
            .any(|o| matches!(o, ArithObligation::ElectOneUnique { .. })));
    }

    #[test]
    fn divergent_early_return_before_bar_sync_is_rejected() {
        let launch = sample_launch(false, 1);
        let tid_ge_n = BranchCond::Linear(LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Ge,
            rhs: LinearExpr::single_var(10, VarScope::CtaUniform),
        });
        let prog = CoreProgram {
            body: vec![
                CoreStmt::If {
                    site_id: 1,
                    cond: tid_ge_n,
                    then_body: vec![CoreStmt::Inst {
                        site_id: 2,
                        inst: CoreInst::Return,
                    }],
                    else_body: vec![],
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::BarSync,
                },
            ],
        };
        let err = emit_verified_obligations(&prog, &launch).unwrap_err();
        assert_eq!(err.kind, ViolationKind::BarrierDivergence);
    }

    #[test]
    fn cross_branch_spmd_shared_race_and_pdl_read_before_wait_are_rejected() {
        let launch = sample_launch(true, 1);
        let div_cond = BranchCond::Linear(LinearCmp {
            lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
            op: CmpOp::Lt,
            rhs: LinearExpr::constant(32),
        });
        let race_prog = CoreProgram {
            body: vec![CoreStmt::If {
                site_id: 1,
                cond: div_cond,
                then_body: vec![CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                    },
                }],
                else_body: vec![CoreStmt::Inst {
                    site_id: 3,
                    inst: CoreInst::SharedLoad {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                    },
                }],
            }],
        };
        assert_eq!(
            emit_verified_obligations(&race_prog, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::SharedMemoryDataRace
        );

        let pdl_bad = CoreProgram {
            body: vec![CoreStmt::Inst {
                site_id: 4,
                inst: CoreInst::GlobalLoad {
                    buf_id: 0,
                    row: LinearExpr::constant(0),
                    col: LinearExpr::constant(0),
                    width_elems: 4,
                    addr_width: AddrWidth::U64Offset,
                    cache_hint: CacheHint::None,
                },
            }],
        };
        assert_eq!(
            emit_verified_obligations(&pdl_bad, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::PdlReadBeforeWait
        );

        let null_slot_bad = CoreProgram {
            body: vec![CoreStmt::Inst {
                site_id: 5,
                inst: CoreInst::GlobalStore {
                    buf_id: 1,
                    row: LinearExpr::constant(0),
                    col: LinearExpr::constant(0),
                    width_elems: 4,
                    addr_width: AddrWidth::U64Offset,
                    slot_expr: None,
                },
            }],
        };
        assert_eq!(
            emit_verified_obligations(&null_slot_bad, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::MissingNullSlotExpression
        );

        let mma_bad = CoreProgram {
            body: vec![CoreStmt::Inst {
                site_id: 6,
                inst: CoreInst::MmaSync {
                    kind: MmaKind::M16N8K32MxFp8,
                    membermask: 0xffff_ffff,
                    active_lanes_mask: 0xffff_ffff,
                    acc_dtype: DType::F16,
                    lane_expr: LinearExpr::constant(0),
                    sfa_row_expr: LinearExpr::constant(0),
                    sfb_col_expr: LinearExpr::constant(0),
                },
            }],
        };
        assert_eq!(
            emit_verified_obligations(&mma_bad, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::InvalidMmaAccumulatorDtype
        );
    }

    #[test]
    fn pairwise_same_phase_and_cross_branch_waw_and_committed_cp_async_overwrite_checked() {
        let launch = sample_launch(false, 1);

        // 1. Two distinct SharedStores in the same phase emit self + pairwise SharedWriteDisjoint.
        let two_stores = CoreProgram {
            body: vec![
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::single_var(0, VarScope::ThreadLocal),
                        width_bytes: 4,
                    },
                },
                CoreStmt::Inst {
                    site_id: 11,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(4),
                        width_bytes: 4,
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&two_stores, &launch).expect("emits pairwise VC");
        let disjoint_obs: Vec<&ArithObligation> = obs
            .iter()
            .filter(|o| matches!(o, ArithObligation::SharedWriteDisjoint { .. }))
            .collect();
        // 1 self for site 10 + 1 self for site 11 + 1 pairwise (site 11 vs site 10) = 3.
        assert_eq!(disjoint_obs.len(), 3);

        // 2. Divergent If cross-branch WAW emits pairwise SharedWriteDisjoint.
        let div_waw = CoreProgram {
            body: vec![CoreStmt::If {
                site_id: 20,
                cond: BranchCond::Linear(LinearCmp {
                    lhs: LinearExpr::single_var(0, VarScope::ThreadLocal),
                    op: CmpOp::Lt,
                    rhs: LinearExpr::constant(16),
                }),
                then_body: vec![CoreStmt::Inst {
                    site_id: 21,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                    },
                }],
                else_body: vec![CoreStmt::Inst {
                    site_id: 22,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                    },
                }],
            }],
        };
        let obs_waw = emit_verified_obligations(&div_waw, &launch).expect("emits cross-branch VC");
        let cross_waw = obs_waw
            .iter()
            .filter(|o| matches!(o, ArithObligation::SharedWriteDisjoint { site_id: 20, .. }))
            .count();
        assert_eq!(cross_waw, 1);

        // 3. Issuing a second cp.async into a region already committed in cp_fifo MUST fail.
        let cp_overwrite = CoreProgram {
            body: vec![
                CoreStmt::Inst {
                    site_id: 30,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_row: LinearExpr::constant(0),
                        src_col: LinearExpr::constant(0),
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                    },
                },
                CoreStmt::Inst {
                    site_id: 31,
                    inst: CoreInst::CpAsyncCommit,
                },
                CoreStmt::Inst {
                    site_id: 32,
                    inst: CoreInst::CpAsync {
                        buf_id: 0,
                        src_row: LinearExpr::constant(1),
                        src_col: LinearExpr::constant(0),
                        width_elems: 4,
                        addr_width: AddrWidth::U64Offset,
                        dst_region_id: 0,
                        dst_byte_offset: LinearExpr::constant(0),
                        dst_width_bytes: 16,
                    },
                },
            ],
        };
        assert_eq!(
            emit_verified_obligations(&cp_overwrite, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::SharedMemoryInFlightAccess
        );
    }
}
