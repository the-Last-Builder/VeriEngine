//! Verus-verified structured executable certified verification-condition generator operating
//! directly over `CoreProgram` (`Vec<CoreStmt>`) and `LaunchContract`.
use crate::ir::{
    dup_opt_linear_expr, duplicate_guards, AddrWidth, ArithObligation, BranchCond, BufferContract,
    CacheHint, CheckDomain, CmpOp, CoreInst, CoreProgram, CoreStmt, LaunchContract, LinearCmp,
    LinearExpr, LoopBound, ParityMode, SharedWriteSpec, SwizzleKind, TargetArch, Violation,
    ViolationKind,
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

/// Recorded shared-memory write tracked for pairwise WAW disjointness and must-init coverage.
#[derive(PartialEq, Eq, Debug)]
struct PhaseWrite {
    region_id: u32,
    is_async: bool,
    spec: SharedWriteSpec,
}

/// Per-`cp.async` group state uniting in-flight regions, writable global sources, and write specs.
#[derive(PartialEq, Eq, Debug)]
struct CpGroup {
    may_regions: Vec<u32>,
    src_bufs: Vec<u32>,
    writes: Vec<PhaseWrite>,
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
    owned_writes: Vec<PhaseWrite>,
}

/// Per-region CTA shared-memory MAY-hazard phase state.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct RegionState {
    region_id: u32,
    phase_read: bool,
    sync_written: bool,
    wait_needs_barrier: bool,
}

/// Recorded global memory access on a writable buffer for grid-wide DRF discharge.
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
}

/// Abstract verification state separating per-thread state (`pdl_waited`, `terminated`, `open_cp`,
/// `cp_fifo`) from CTA-shared state (`mbs`, `regions`, `phase_writes`, `waited_writes`,
/// `completed_writes`) and control-flow uniformity flags.
#[derive(PartialEq, Eq, Debug)]
struct AbstractState {
    pdl_waited: bool,
    terminated: bool,
    in_uniform_ctx: bool,
    in_elect_one: bool,
    in_divergent_if: bool,
    open_cp: CpGroup,
    cp_fifo: Vec<CpGroup>,
    mbs: Vec<MbarrierState>,
    regions: Vec<RegionState>,
    phase_writes: Vec<PhaseWrite>,
    waited_writes: Vec<PhaseWrite>,
    completed_writes: Vec<PhaseWrite>,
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
    vec_u32_contains(st.open_cp.may_regions@, region_id) || exists|g: int|
        0 <= g < st.cp_fifo@.len() && vec_u32_contains(
            (#[trigger] st.cp_fifo@[g]).may_regions@,
            region_id,
        )
}

spec fn spec_is_mb_in_flight(st: &AbstractState, region_id: u32) -> bool {
    exists|i: int|
        0 <= i < st.mbs@.len() && vec_u32_contains(
            (#[trigger] st.mbs@[i]).owned_regions@,
            region_id,
        )
}

spec fn spec_region_has_completed_write(st: &AbstractState, region_id: u32) -> bool {
    exists|i: int|
        0 <= i < st.completed_writes@.len() && (#[trigger] st.completed_writes@[i]).region_id
            == region_id
}

spec fn spec_exit_balanced(st: &AbstractState) -> bool {
    st.open_cp.may_regions@.len() == 0 && st.cp_fifo@.len() == 0 && (forall|i: int|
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
            assert(v@[prev.len() as int] == target);
            assert forall|x: u32| vec_u32_contains(prev, x) implies vec_u32_contains(v@, x) by {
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

fn dup_phase_write(pw: &PhaseWrite) -> (res: PhaseWrite) {
    PhaseWrite { region_id: pw.region_id, is_async: pw.is_async, spec: pw.spec.duplicate() }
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
        if pws[i].spec.site_id == site_id && pws[i].region_id == region_id {
            return true;
        }
        i = i + 1;
    }
    false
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

fn push_phase_write_unique(pws: &mut Vec<PhaseWrite>, pw: PhaseWrite) {
    if !has_phase_write(pws, pw.spec.site_id, pw.region_id) {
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

fn intersect_phase_writes(a: &Vec<PhaseWrite>, b: &Vec<PhaseWrite>) -> (res: Vec<PhaseWrite>) {
    let mut out: Vec<PhaseWrite> = Vec::new();
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
        decreases a@.len() - i,
    {
        if has_phase_write(b, a[i].spec.site_id, a[i].region_id) {
            push_phase_write_unique(&mut out, dup_phase_write(&a[i]));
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

fn empty_cp_group() -> (res: CpGroup)
    ensures
        res.may_regions@.len() == 0,
{
    CpGroup { may_regions: Vec::new(), src_bufs: Vec::new(), writes: Vec::new() }
}

fn dup_cp_group(grp: &CpGroup) -> (res: CpGroup)
    ensures
        res.may_regions@ == grp.may_regions@,
{
    CpGroup {
        may_regions: vec_u32_dup(&grp.may_regions),
        src_bufs: vec_u32_dup(&grp.src_bufs),
        writes: dup_phase_writes(&grp.writes),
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
                owned_writes: dup_phase_writes(&mbs[i].owned_writes),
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
        if pws[i].is_async && (!pws[i].spec.is_cluster || is_region_owned_by_mbs(
            mbs,
            pws[i].region_id,
        )) {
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
        if !(pws[i].is_async && !pws[i].spec.is_cluster) {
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
        if !(pws[i].spec.is_cluster && pws[i].region_id == region_id) {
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
                    site_id: cur.spec.site_id,
                    region_id: cur.region_id,
                    byte_offset: cur.spec.byte_offset.duplicate(),
                    width_bytes: cur.spec.width_bytes,
                    swizzle: cur.spec.swizzle,
                    swizzle_row: dup_opt_linear_expr(&cur.spec.swizzle_row),
                    guards: duplicate_guards(&cur.spec.guards),
                    other_byte_offset: pw.spec.byte_offset.duplicate(),
                    other_width_bytes: pw.spec.width_bytes,
                    other_swizzle: pw.spec.swizzle,
                    other_swizzle_row: dup_opt_linear_expr(&pw.spec.swizzle_row),
                    other_guards: duplicate_guards(&pw.spec.guards),
                    is_cluster: cur.spec.is_cluster || pw.spec.is_cluster,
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
        if !has_phase_write(&base.phase_writes, wt.spec.site_id, wt.region_id) {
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
                    obligations.push(
                        ArithObligation::SharedWriteDisjoint {
                            site_id,
                            region_id: wt.region_id,
                            byte_offset: wt.spec.byte_offset.duplicate(),
                            width_bytes: wt.spec.width_bytes,
                            swizzle: wt.spec.swizzle,
                            swizzle_row: dup_opt_linear_expr(&wt.spec.swizzle_row),
                            guards: duplicate_guards(&wt.spec.guards),
                            other_byte_offset: we.spec.byte_offset.duplicate(),
                            other_width_bytes: we.spec.width_bytes,
                            other_swizzle: we.spec.swizzle,
                            other_swizzle_row: dup_opt_linear_expr(&we.spec.swizzle_row),
                            other_guards: duplicate_guards(&we.spec.guards),
                            is_cluster: wt.spec.is_cluster || we.spec.is_cluster,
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

fn emit_global_store_disjoint(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    guards: &Vec<LinearCmp>,
    cp_src_active: bool,
    gas: &mut Vec<GlobalAccess>,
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
                },
            );
        }
        i = i + 1;
    }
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
            },
        );
    }
}

fn emit_global_load_disjoint(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    guards: &Vec<LinearCmp>,
    is_cp_async: bool,
    gas: &mut Vec<GlobalAccess>,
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
                },
            );
        }
        i = i + 1;
    }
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
            },
        );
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
            open_cp: empty_cp_group(),
            cp_fifo: Vec::new(),
            mbs: Vec::new(),
            regions: Vec::new(),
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
            in_divergent_if: self.in_divergent_if,
            open_cp: dup_cp_group(&self.open_cp),
            cp_fifo: dup_cp_fifo(&self.cp_fifo),
            mbs: dup_mbs(&self.mbs),
            regions: dup_regions(&self.regions),
            phase_writes: dup_phase_writes(&self.phase_writes),
            waited_writes: dup_phase_writes(&self.waited_writes),
            completed_writes: dup_phase_writes(&self.completed_writes),
        }
    }
}

fn is_cp_in_flight(st: &AbstractState, region_id: u32) -> (res: bool)
    ensures
        res == spec_is_cp_in_flight(st, region_id),
{
    if vec_u32_has(&st.open_cp.may_regions, region_id) {
        return true;
    }
    let mut g: usize = 0;
    while g < st.cp_fifo.len()
        invariant
            0 <= g <= st.cp_fifo@.len(),
            !vec_u32_contains(st.open_cp.may_regions@, region_id),
            forall|k: int|
                0 <= k < g ==> !vec_u32_contains(
                    (#[trigger] st.cp_fifo@[k]).may_regions@,
                    region_id,
                ),
        decreases st.cp_fifo@.len() - g,
    {
        if vec_u32_has(&st.cp_fifo[g].may_regions, region_id) {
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

fn clear_mbarrier_region(regions: &mut Vec<RegionState>, region_id: u32) {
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
        let cur = regions[i];
        regions.set(
            i,
            RegionState {
                region_id: cur.region_id,
                phase_read: false,
                sync_written: false,
                wait_needs_barrier: false,
            },
        );
        i = i + 1;
    }
}

/// Checks shared-memory read legality (neither in-flight async/mbarrier, nor awaiting CTA barrier,
/// nor written synchronously in the current phase, AND has at least one completed write in the
/// region) and marks `phase_read = true`.
fn check_shared_read(st: &mut AbstractState, region_id: u32, site_id: u32) -> (res: Result<
    (),
    Violation,
>)
    ensures
        res is Ok ==> (!spec_is_cp_in_flight(old(st), region_id) && !spec_is_mb_in_flight(
            old(st),
            region_id,
        ) && spec_region_has_completed_write(old(st), region_id)),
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
    let reg_idx = find_region(&st.regions, region_id);
    if let Some(i) = reg_idx {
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
    }
    if !has_region_write(&st.completed_writes, region_id) {
        return Err(
            Violation {
                domain: CheckDomain::Memory,
                kind: ViolationKind::SharedMemoryUninitializedRead,
                site_id,
            },
        );
    }
    match reg_idx {
        Some(i) => {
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
        if vec_u32_has(&st.cp_fifo[g].may_regions, region_id) {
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

fn join_cp_group(a: &CpGroup, b: &CpGroup, merge_linear_writes: bool) -> (res: CpGroup) {
    let may_regions = vec_u32_union(&a.may_regions, &b.may_regions);
    let src_bufs = vec_u32_union(&a.src_bufs, &b.src_bufs);
    let writes = if merge_linear_writes {
        let mut out = dup_phase_writes(&a.writes);
        merge_phase_writes(&mut out, &b.writes);
        out
    } else {
        intersect_phase_writes(&a.writes, &b.writes)
    };
    CpGroup { may_regions, src_bufs, writes }
}

fn join_regions(a_regions: &Vec<RegionState>, b_regions: &Vec<RegionState>) -> (res: Vec<
    RegionState,
>) {
    let mut regions: Vec<RegionState> = Vec::new();
    let mut i: usize = 0;
    while i < a_regions.len()
        invariant
            0 <= i <= a_regions@.len(),
        decreases a_regions@.len() - i,
    {
        let ra = a_regions[i];
        match find_region(b_regions, ra.region_id) {
            Some(bi) => {
                let rb = b_regions[bi];
                regions.push(
                    RegionState {
                        region_id: ra.region_id,
                        phase_read: ra.phase_read || rb.phase_read,
                        sync_written: ra.sync_written || rb.sync_written,
                        wait_needs_barrier: ra.wait_needs_barrier || rb.wait_needs_barrier,
                    },
                );
            },
            None => {
                regions.push(ra);
            },
        }
        i = i + 1;
    }
    let mut j: usize = 0;
    while j < b_regions.len()
        invariant
            0 <= j <= b_regions@.len(),
        decreases b_regions@.len() - j,
    {
        let rb = b_regions[j];
        if find_region(&regions, rb.region_id).is_none() {
            regions.push(rb);
        }
        j = j + 1;
    }
    regions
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
            let owned = vec_u32_union(&ma.owned_regions, &mb.owned_regions);
            let owned_writes = if merge_linear_writes {
                let mut out = dup_phase_writes(&ma.owned_writes);
                merge_phase_writes(&mut out, &mb.owned_writes);
                out
            } else {
                intersect_phase_writes(&ma.owned_writes, &mb.owned_writes)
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
                    owned_regions: owned,
                    owned_writes,
                },
            );
        }
        m = m + 1;
    }
    mbs
}

/// Joins two surviving branch states (`merge_linear_writes = true` preserves guard-qualified write
/// sets across linear `If` branches; `false` intersects across opaque branches and loops).
fn join_states(a: &AbstractState, b: &AbstractState, merge_linear_writes: bool) -> (res:
    AbstractState)
    ensures
        res.pdl_waited == (a.pdl_waited && b.pdl_waited),
        res.in_uniform_ctx == (a.in_uniform_ctx && b.in_uniform_ctx),
{
    let regions = join_regions(&a.regions, &b.regions);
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
        if g < a.cp_fifo.len() && g < b.cp_fifo.len() {
            cp_fifo.push(join_cp_group(&a.cp_fifo[g], &b.cp_fifo[g], merge_linear_writes));
        } else if g < a.cp_fifo.len() {
            let empty = empty_cp_group();
            cp_fifo.push(join_cp_group(&a.cp_fifo[g], &empty, merge_linear_writes));
        } else {
            let empty = empty_cp_group();
            cp_fifo.push(join_cp_group(&empty, &b.cp_fifo[g], merge_linear_writes));
        }
        g = g + 1;
    }

    let mbs = join_mbs(&a.mbs, &b.mbs, merge_linear_writes);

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
        waited_writes,
        completed_writes,
    }
}

fn cp_group_leq(after: &CpGroup, inv: &CpGroup) -> (res: bool) {
    vec_u32_subset(&after.may_regions, &inv.may_regions) && vec_u32_subset(
        &after.src_bufs,
        &inv.src_bufs,
    ) && phase_writes_subset(&inv.writes, &after.writes)
}

/// Checks whether `after <= inv` (inductive loop fixed-point check: MAY hazard sets do not grow,
/// completed write guarantees do not shrink, and mbarrier/FIFO states remain balanced).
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
                ) || !phase_writes_subset(&mi.owned_writes, &ma.owned_writes) {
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
    if !phase_writes_subset(&inv.waited_writes, &after.waited_writes) {
        return false;
    }
    if !phase_writes_subset(&inv.completed_writes, &after.completed_writes) {
        return false;
    }
    true
}

/// Checks exit invariants: empty `cp.async` open/FIFO queues and zero pending `mbarrier` tx bytes.
fn check_exit_balance(st: &AbstractState, site_id: u32) -> (res: Result<(), Violation>)
    ensures
        res is Ok <==> spec_exit_balanced(st),
{
    if !st.open_cp.may_regions.is_empty() || !st.cp_fifo.is_empty() {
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
        CoreInst::SharedLoad { region_id, byte_offset, width_bytes, swizzle, swizzle_row } => {
            new_obs.len() == n + 2 && match (new_obs[n], new_obs[n + 1]) {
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
                    == *width_bytes && lim == launch.max_smem_limit && guards_eq(g1@, guards) && s2
                    == site_id && r2 == *region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == *width_bytes && sw2 == *swizzle && opt_linear_expr_eq(sr2, *swizzle_row)
                    && al2 is None && guards_eq(g2@, guards),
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
            new_obs.len() == n + 2 && match (new_obs[n], new_obs[n + 1]) {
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
                    == *width_bytes && lim == launch.max_smem_limit && guards_eq(g1@, guards) && s2
                    == site_id && r2 == *region_id && linear_expr_eq(o2, *byte_offset) && w2
                    == *width_bytes && sw2 == *swizzle && opt_linear_expr_eq(sr2, *swizzle_row)
                    && al2 == Some(*addr_lanes) && guards_eq(g2@, guards),
                _ => false,
            }
        },
        CoreInst::SharedStore { region_id, byte_offset, width_bytes, .. }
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
            ..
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

spec fn loop_emits_exact_payload(
    site_id: u32,
    bound: &LoopBound,
    guards: Seq<LinearCmp>,
    old_obs: Seq<ArithObligation>,
    new_obs: Seq<ArithObligation>,
) -> bool {
    let n: int = old_obs.len() as int;
    new_obs.len() == n + 1 && match new_obs[n] {
        ArithObligation::LoopTerminates { site_id: s, bound: b, guards: g } => s == site_id
            && loop_bound_eq(b, *bound) && guards_eq(g@, guards),
        _ => false,
    }
}

/// Spun-off Verus-verified loop termination validator and VC emitter.
fn check_loop_termination(
    site_id: u32,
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
    obligations.push(
        ArithObligation::LoopTerminates {
            site_id,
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
        emit_global_load_disjoint(
            site_id,
            buf_id,
            row,
            col,
            width_elems,
            guards,
            false,
            gas,
            obligations,
        );
    }
    Ok(())
}

fn check_global_store_inst(
    site_id: u32,
    buf_id: u32,
    row: &LinearExpr,
    col: &LinearExpr,
    width_elems: u32,
    addr_width: AddrWidth,
    slot_expr: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &AbstractState,
    gas: &mut Vec<GlobalAccess>,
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
    emit_global_store_disjoint(
        site_id,
        buf_id,
        row,
        col,
        width_elems,
        guards,
        cp_src_active,
        gas,
        obligations,
    );
    Ok(())
}

fn check_shared_store_inst(
    site_id: u32,
    region_id: u32,
    byte_offset: &LinearExpr,
    width_bytes: u32,
    swizzle: SwizzleKind,
    swizzle_row: &Option<LinearExpr>,
    smem_limit: u32,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() + 2 <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && match (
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
            ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                == width_bytes && lim == smem_limit && guards_eq(g1@, guards@) && s2 == site_id
                && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2 == width_bytes
                && guards_eq(g2@, guards@) && linear_expr_eq(oo2, *byte_offset) && ow2
                == width_bytes && guards_eq(og2@, guards@),
            _ => false,
        }),
{
    check_shared_write(st, region_id, site_id)?;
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
        ArithObligation::SharedWriteDisjoint {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            guards: duplicate_guards(guards),
            other_byte_offset: byte_offset.duplicate(),
            other_width_bytes: width_bytes,
            other_swizzle: swizzle,
            other_swizzle_row: dup_opt_linear_expr(swizzle_row),
            other_guards: duplicate_guards(guards),
            is_cluster: false,
            require_distinct_threads: true,
        },
    );
    let cur_pw = PhaseWrite {
        region_id,
        is_async: false,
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
    emit_pairwise_write_disjoint(&cur_pw, &st.phase_writes, obligations);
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
    smem_limit: u32,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() + 2 <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && match (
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
            ) => s1 == site_id && r1 == region_id && linear_expr_eq(o1, *byte_offset) && w1
                == width_bytes && lim == smem_limit && guards_eq(g1@, guards@) && s2 == site_id
                && r2 == region_id && linear_expr_eq(o2, *byte_offset) && w2 == width_bytes
                && guards_eq(g2@, guards@) && linear_expr_eq(oo2, *byte_offset) && ow2
                == width_bytes && guards_eq(og2@, guards@),
            _ => false,
        }),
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
    let cur_pw = PhaseWrite {
        region_id,
        is_async: true,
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
    let next_sub = st.mbs[mi].submitted_tx_bytes + width_bytes;
    let mut owned = vec_u32_dup(&st.mbs[mi].owned_regions);
    vec_u32_push_unique(&mut owned, region_id);
    let mut owned_writes = dup_phase_writes(&st.mbs[mi].owned_writes);
    push_phase_write_unique(&mut owned_writes, dup_phase_write(&cur_pw));
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: st.mbs[mi].parity,
            expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
            submitted_tx_bytes: next_sub,
            owned_regions: owned,
            owned_writes,
        },
    );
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
        ArithObligation::SharedWriteDisjoint {
            site_id,
            region_id,
            byte_offset: byte_offset.duplicate(),
            width_bytes,
            swizzle,
            swizzle_row: dup_opt_linear_expr(swizzle_row),
            guards: duplicate_guards(guards),
            other_byte_offset: byte_offset.duplicate(),
            other_width_bytes: width_bytes,
            other_swizzle: swizzle,
            other_swizzle_row: dup_opt_linear_expr(swizzle_row),
            other_guards: duplicate_guards(guards),
            is_cluster: true,
            require_distinct_threads: true,
        },
    );
    emit_pairwise_write_disjoint(&cur_pw, &st.phase_writes, obligations);
    push_phase_write_unique(&mut st.waited_writes, dup_phase_write(&cur_pw));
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
    dst_region_id: u32,
    dst_byte_offset: &LinearExpr,
    dst_width_bytes: u32,
    dst_swizzle: SwizzleKind,
    dst_swizzle_row: &Option<LinearExpr>,
    launch: &LaunchContract,
    guards: &Vec<LinearCmp>,
    st: &mut AbstractState,
    gas: &mut Vec<GlobalAccess>,
    obligations: &mut Vec<ArithObligation>,
) -> (res: Result<(), Violation>)
    ensures
        res is Ok ==> (old(obligations)@.len() <= final(obligations)@.len() && (forall|oi: int|
            0 <= oi < old(obligations)@.len() ==> #[trigger] final(obligations)@[oi] == old(
                obligations,
            )@[oi]) && (exists|bi: int| #[trigger]
            buffer_at(launch.buffers@, buf_id, bi) && {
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
                    ) && linear_expr_eq(dc, launch.buffers@[bi].dim_cols) && guards_eq(g@, guards@),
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
                    ) => s1 == site_id && r1 == dst_region_id && linear_expr_eq(
                        o1,
                        *dst_byte_offset,
                    ) && w1 == dst_width_bytes && lim == launch.max_smem_limit && guards_eq(
                        g1@,
                        guards@,
                    ) && s2 == site_id && r2 == dst_region_id && linear_expr_eq(
                        o2,
                        *dst_byte_offset,
                    ) && w2 == dst_width_bytes && guards_eq(g2@, guards@) && linear_expr_eq(
                        oo2,
                        *dst_byte_offset,
                    ) && ow2 == dst_width_bytes && guards_eq(og2@, guards@),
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
    if launch.pdl_enabled && launch.buffers[bi].pdl_dependent && !st.pdl_waited {
        return Err(
            Violation {
                domain: CheckDomain::Contract,
                kind: ViolationKind::PdlReadBeforeWait,
                site_id,
            },
        );
    }
    check_cp_async_target(st, dst_region_id, site_id)?;
    let cur_pw = PhaseWrite {
        region_id: dst_region_id,
        is_async: true,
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
    vec_u32_push_unique(&mut st.open_cp.may_regions, dst_region_id);
    if launch.buffers[bi].writable {
        vec_u32_push_unique(&mut st.open_cp.src_bufs, buf_id);
    }
    push_phase_write_unique(&mut st.open_cp.writes, dup_phase_write(&cur_pw));

    let smem_limit = launch.max_smem_limit;
    obligations.push(
        ArithObligation::GlobalInBounds2D {
            site_id,
            buf_id,
            row: src_row.duplicate(),
            col: src_col.duplicate(),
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
                row: src_row.duplicate(),
                col: src_col.duplicate(),
                width_elems,
                dim_cols: launch.buffers[bi].dim_cols.duplicate(),
                guards: duplicate_guards(guards),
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
        ArithObligation::SharedWriteDisjoint {
            site_id,
            region_id: dst_region_id,
            byte_offset: dst_byte_offset.duplicate(),
            width_bytes: dst_width_bytes,
            swizzle: dst_swizzle,
            swizzle_row: dup_opt_linear_expr(dst_swizzle_row),
            guards: duplicate_guards(guards),
            other_byte_offset: dst_byte_offset.duplicate(),
            other_width_bytes: dst_width_bytes,
            other_swizzle: dst_swizzle,
            other_swizzle_row: dup_opt_linear_expr(dst_swizzle_row),
            other_guards: duplicate_guards(guards),
            is_cluster: false,
            require_distinct_threads: true,
        },
    );
    emit_pairwise_write_disjoint(&cur_pw, &st.phase_writes, obligations);
    push_phase_write_unique(&mut st.waited_writes, dup_phase_write(&cur_pw));
    push_phase_write_unique(&mut st.phase_writes, cur_pw);
    if launch.buffers[bi].writable {
        emit_global_load_disjoint(
            site_id,
            buf_id,
            src_row,
            src_col,
            width_elems,
            guards,
            true,
            gas,
            obligations,
        );
    }
    Ok(())
}

fn check_cp_async_wait_group_inst(max_pending: u32, st: &mut AbstractState) {
    let keep = max_pending as usize;
    if st.cp_fifo.len() > keep {
        let pop_count = st.cp_fifo.len() - keep;
        let mut popped_may: Vec<u32> = Vec::new();
        let mut p: usize = 0;
        while p < pop_count
            invariant
                0 <= p <= pop_count,
                pop_count <= st.cp_fifo@.len(),
            decreases pop_count - p,
        {
            let mut r: usize = 0;
            while r < st.cp_fifo[p].may_regions.len()
                invariant
                    p < pop_count,
                    pop_count <= st.cp_fifo@.len(),
                    0 <= r <= st.cp_fifo@[p as int].may_regions@.len(),
                decreases st.cp_fifo@[p as int].may_regions@.len() - r,
            {
                vec_u32_push_unique(&mut popped_may, st.cp_fifo[p].may_regions[r]);
                r = r + 1;
            }
            merge_phase_writes(&mut st.waited_writes, &st.cp_fifo[p].writes);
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
        let mut pi: usize = 0;
        while pi < popped_may.len()
            invariant
                0 <= pi <= popped_may@.len(),
            decreases popped_may@.len() - pi,
        {
            let rid = popped_may[pi];
            if !is_cp_in_flight(st, rid) {
                set_region_wait_needs_barrier(&mut st.regions, rid);
            }
            pi = pi + 1;
        }
    }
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
    let retired_regions = vec_u32_dup(&st.mbs[mi].owned_regions);
    let retired_writes = dup_phase_writes(&st.mbs[mi].owned_writes);
    st.mbs.set(
        mi,
        MbarrierState {
            mb_id: st.mbs[mi].mb_id,
            fenced: st.mbs[mi].fenced,
            parity: next_parity,
            expected_tx_bytes: 0,
            submitted_tx_bytes: 0,
            owned_regions: Vec::new(),
            owned_writes: Vec::new(),
        },
    );
    if st.in_uniform_ctx {
        merge_phase_writes(&mut st.completed_writes, &retired_writes);
    } else {
        merge_phase_writes(&mut st.waited_writes, &retired_writes);
    }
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
                clear_mbarrier_region(&mut st.regions, rid);
            } else {
                set_region_wait_needs_barrier(&mut st.regions, rid);
            }
        }
        ri = ri + 1;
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
                obligations,
            )?;
        },
        CoreInst::GlobalStore { buf_id, row, col, width_elems, addr_width, slot_expr } => {
            check_global_store_inst(
                site_id,
                *buf_id,
                row,
                col,
                *width_elems,
                *addr_width,
                slot_expr,
                launch,
                guards,
                st,
                gas,
                obligations,
            )?;
        },
        CoreInst::SharedLoad { region_id, byte_offset, width_bytes, swizzle, swizzle_row } => {
            check_shared_read(st, *region_id, site_id)?;
            let writers = collect_region_write_specs(&st.completed_writes, *region_id);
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
                ArithObligation::SharedReadInitialized {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    swizzle: *swizzle,
                    swizzle_row: dup_opt_linear_expr(swizzle_row),
                    addr_lanes: None,
                    guards: duplicate_guards(guards),
                    writers,
                },
            );
        },
        CoreInst::SharedStore { region_id, byte_offset, width_bytes, swizzle, swizzle_row } => {
            check_shared_store_inst(
                site_id,
                *region_id,
                byte_offset,
                *width_bytes,
                *swizzle,
                swizzle_row,
                smem_limit,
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
                smem_limit,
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
                *dst_region_id,
                dst_byte_offset,
                *dst_width_bytes,
                *dst_swizzle,
                dst_swizzle_row,
                launch,
                guards,
                st,
                gas,
                obligations,
            )?;
        },
        CoreInst::CpAsyncCommit => {
            if !st.open_cp.may_regions.is_empty() {
                let grp = dup_cp_group(&st.open_cp);
                st.open_cp = empty_cp_group();
                st.cp_fifo.push(grp);
            }
            clear_cp_async_phase_writes(&mut st.phase_writes);
        },
        CoreInst::CpAsyncWaitGroup { max_pending } => {
            check_cp_async_wait_group_inst(*max_pending, st);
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
            clear_all_barrier_regions(&mut st.regions);
            clear_sync_phase_writes(&mut st.phase_writes);
            merge_phase_writes(&mut st.completed_writes, &st.waited_writes);
            st.waited_writes.clear();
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
            merge_phase_writes(&mut st.completed_writes, &st.waited_writes);
            st.waited_writes.clear();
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
                owned_writes: Vec::new(),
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
                let owned_writes = dup_phase_writes(&st.mbs[mi].owned_writes);
                st.mbs.set(
                    mi,
                    MbarrierState {
                        mb_id: st.mbs[mi].mb_id,
                        fenced: true,
                        parity: st.mbs[mi].parity,
                        expected_tx_bytes: st.mbs[mi].expected_tx_bytes,
                        submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
                        owned_regions: owned,
                        owned_writes,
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
            let owned_writes = dup_phase_writes(&st.mbs[mi].owned_writes);
            st.mbs.set(
                mi,
                MbarrierState {
                    mb_id: st.mbs[mi].mb_id,
                    fenced: st.mbs[mi].fenced,
                    parity: st.mbs[mi].parity,
                    expected_tx_bytes: next_exp,
                    submitted_tx_bytes: st.mbs[mi].submitted_tx_bytes,
                    owned_regions: owned,
                    owned_writes,
                },
            );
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
            check_shared_read(st, *region_id, site_id)?;
            let writers = collect_region_write_specs(&st.completed_writes, *region_id);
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
                ArithObligation::SharedReadInitialized {
                    site_id,
                    region_id: *region_id,
                    byte_offset: byte_offset.duplicate(),
                    width_bytes: *width_bytes,
                    swizzle: *swizzle,
                    swizzle_row: dup_opt_linear_expr(swizzle_row),
                    addr_lanes: Some(*addr_lanes),
                    guards: duplicate_guards(guards),
                    writers,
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
    gas: &mut Vec<GlobalAccess>,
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
        check_stmt(&stmts[i], launch, guards, st, gas, obligations, fuel)?;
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
            check_inst(*site_id, inst, launch, guards, st, gas, obligations)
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
                open_cp: empty_cp_group(),
                cp_fifo: Vec::new(),
                mbs: dup_mbs(&st.mbs),
                regions: dup_regions(&st.regions),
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
                obligations,
                fuel - 1,
            )?;
            if !inner_st.open_cp.may_regions.is_empty() || !inner_st.cp_fifo.is_empty() {
                return Err(
                    Violation {
                        domain: CheckDomain::Sync,
                        kind: ViolationKind::ElectOneLeaksCpAsync,
                        site_id: *site_id,
                    },
                );
            }
            st.mbs = inner_st.mbs;
            st.regions = inner_st.regions;
            merge_phase_writes(&mut st.phase_writes, &inner_st.phase_writes);
            merge_phase_writes(&mut st.waited_writes, &inner_st.waited_writes);
            merge_phase_writes(&mut st.completed_writes, &inner_st.completed_writes);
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
            check_block(
                then_body,
                launch,
                &mut then_guards,
                &mut then_st,
                gas,
                obligations,
                fuel - 1,
            )?;
            check_block(
                else_body,
                launch,
                &mut else_guards,
                &mut else_st,
                gas,
                obligations,
                fuel - 1,
            )?;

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
                let merge_linear = matches!(cond, BranchCond::Linear(_));
                let mut joined = join_states(&then_st, &else_st, merge_linear);
                joined.in_uniform_ctx = base_st.in_uniform_ctx;
                joined.in_divergent_if = base_st.in_divergent_if;
                *st = joined;
            }
            Ok(())
        },
        CoreStmt::Loop { site_id, cond, bound, body } => {
            if fuel == 0 {
                return Err(
                    Violation {
                        domain: CheckDomain::Contract,
                        kind: ViolationKind::ControlNestingDepthExceeded,
                        site_id: *site_id,
                    },
                );
            }
            check_loop_termination(*site_id, bound, guards, obligations)?;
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
            // Discard pass-1 obligations and emit exactly once under the inductive `inv_st`
            // on pass 2 (while preserving `gas` collected on pass 1).

            let mut pass1_obs: Vec<ArithObligation> = Vec::new();
            check_block(
                body,
                launch,
                &mut body_guards_1,
                &mut st_pass1,
                gas,
                &mut pass1_obs,
                fuel - 1,
            )?;

            let mut inv_st = join_states(&pre_st, &st_pass1, false);
            inv_st.in_uniform_ctx = pre_st.in_uniform_ctx && cond_uniform;
            inv_st.in_divergent_if = pre_st.in_divergent_if || !cond_uniform;

            let mut body_guards_2 = duplicate_guards(guards);
            if let BranchCond::Linear(cmp) = cond {
                body_guards_2.push(cmp.duplicate());
            }
            let mut st_pass2 = inv_st.duplicate();
            check_block(
                body,
                launch,
                &mut body_guards_2,
                &mut st_pass2,
                gas,
                obligations,
                fuel - 1,
            )?;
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
///   `cp.async` FIFO, per-`mbarrier` parity/tx/fence balance, CTA/cross-branch shared DRF,
///   shared must-initialization, grid-wide global DRF, loop termination, ITS masks, and MMA
///   accumulator precision.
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
    let mut gas: Vec<GlobalAccess> = Vec::new();
    let mut obligations: Vec<ArithObligation> = Vec::new();

    check_block(
        &prog.body,
        launch,
        &mut guards,
        &mut st,
        &mut gas,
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
                        dst_region_id: 1,
                        dst_byte_offset: LinearExpr::constant(2048),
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
                        region_id: 1,
                        byte_offset: LinearExpr::constant(2048),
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
        let obs = emit_verified_obligations(&prog, &launch).expect("valid ping-pong should pass");
        assert!(obs.len() >= 10);
        assert!(obs
            .iter()
            .any(|o| matches!(o, ArithObligation::SharedReadInitialized { .. })));

        // Reading stage 1 right after wait_group 1 + bar.sync MUST fail (still in-flight!).
        let mut bad = prog;
        bad.body[6] = CoreStmt::Inst {
            site_id: 7,
            inst: CoreInst::SharedLoad {
                region_id: 1,
                byte_offset: LinearExpr::constant(2048),
                width_bytes: 16,
                swizzle: SwizzleKind::Linear,
                swizzle_row: None,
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
                    inst: CoreInst::CpAsyncWaitGroup { max_pending: 0 },
                },
                CoreStmt::Inst {
                    site_id: 4,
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
                                swizzle: SwizzleKind::Linear,
                                swizzle_row: None,
                                dest_rank: None,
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
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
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
            body: vec![
                CoreStmt::Inst {
                    site_id: 100,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 101,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::If {
                    site_id: 1,
                    cond: div_cond,
                    then_body: vec![CoreStmt::Inst {
                        site_id: 2,
                        inst: CoreInst::SharedStore {
                            region_id: 0,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 4,
                            swizzle: SwizzleKind::Linear,
                            swizzle_row: None,
                        },
                    }],
                    else_body: vec![CoreStmt::Inst {
                        site_id: 3,
                        inst: CoreInst::SharedLoad {
                            region_id: 0,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 4,
                            swizzle: SwizzleKind::Linear,
                            swizzle_row: None,
                        },
                    }],
                },
            ],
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

        let two_stores = CoreProgram {
            body: vec![
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::single_var(0, VarScope::ThreadLocal),
                        width_bytes: 4,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 11,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(4),
                        width_bytes: 4,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&two_stores, &launch).expect("emits pairwise VC");
        let disjoint_obs: Vec<&ArithObligation> = obs
            .iter()
            .filter(|o| matches!(o, ArithObligation::SharedWriteDisjoint { .. }))
            .collect();
        assert_eq!(disjoint_obs.len(), 3);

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
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                }],
                else_body: vec![CoreStmt::Inst {
                    site_id: 22,
                    inst: CoreInst::SharedStore {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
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
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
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
                        dst_swizzle: SwizzleKind::Linear,
                        dst_swizzle_row: None,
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

    #[test]
    fn uninitialized_shared_read_global_drf_and_loop_termination_enforced() {
        let launch = sample_launch(false, 1);

        // 1. Reading never-written shared region fails structurally with SharedMemoryUninitializedRead.
        let uninit = CoreProgram {
            body: vec![CoreStmt::Inst {
                site_id: 1,
                inst: CoreInst::SharedLoad {
                    region_id: 0,
                    byte_offset: LinearExpr::constant(0),
                    width_bytes: 4,
                    swizzle: SwizzleKind::Linear,
                    swizzle_row: None,
                },
            }],
        };
        let err = emit_verified_obligations(&uninit, &launch).unwrap_err();
        assert_eq!(err.domain, CheckDomain::Memory);
        assert_eq!(err.kind, ViolationKind::SharedMemoryUninitializedRead);

        // 2. Writing shared memory only in one arm of an opaque If fails structurally on post-branch
        //    read, while a guarded linear If preserves the writer's guard for SharedReadInitialized.
        let half_opaque = CoreProgram {
            body: vec![
                CoreStmt::If {
                    site_id: 2,
                    cond: BranchCond::OpaqueNonUniform,
                    then_body: vec![CoreStmt::Inst {
                        site_id: 3,
                        inst: CoreInst::SharedStore {
                            region_id: 0,
                            byte_offset: LinearExpr::constant(0),
                            width_bytes: 4,
                            swizzle: SwizzleKind::Linear,
                            swizzle_row: None,
                        },
                    }],
                    else_body: vec![],
                },
                CoreStmt::Inst {
                    site_id: 4,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 5,
                    inst: CoreInst::SharedLoad {
                        region_id: 0,
                        byte_offset: LinearExpr::constant(0),
                        width_bytes: 4,
                        swizzle: SwizzleKind::Linear,
                        swizzle_row: None,
                    },
                },
            ],
        };
        assert_eq!(
            emit_verified_obligations(&half_opaque, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::SharedMemoryUninitializedRead
        );

        // 3. Global load + store on writable buffer emits self-WAW + pairwise RAW GlobalAccessDisjoint;
        //    read-only buffer emits zero GlobalAccessDisjoint obligations.
        let global_rmw = CoreProgram {
            body: vec![
                CoreStmt::Inst {
                    site_id: 10,
                    inst: CoreInst::GlobalLoad {
                        buf_id: 0,
                        row: LinearExpr::constant(0),
                        col: LinearExpr::constant(0),
                        width_elems: 1,
                        addr_width: AddrWidth::U64Offset,
                        cache_hint: CacheHint::None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 11,
                    inst: CoreInst::GlobalLoad {
                        buf_id: 1,
                        row: LinearExpr::constant(1),
                        col: LinearExpr::constant(0),
                        width_elems: 1,
                        addr_width: AddrWidth::U64Offset,
                        cache_hint: CacheHint::None,
                    },
                },
                CoreStmt::Inst {
                    site_id: 12,
                    inst: CoreInst::GlobalStore {
                        buf_id: 1,
                        row: LinearExpr::constant(1),
                        col: LinearExpr::constant(0),
                        width_elems: 1,
                        addr_width: AddrWidth::U64Offset,
                        slot_expr: Some(LinearExpr::constant(1)),
                    },
                },
            ],
        };
        let obs = emit_verified_obligations(&global_rmw, &launch).expect("emits global DRF");
        let g_obs: Vec<&ArithObligation> = obs
            .iter()
            .filter(|o| matches!(o, ArithObligation::GlobalAccessDisjoint { .. }))
            .collect();
        assert_eq!(g_obs.len(), 2);

        // 4. Loop without LoopBound fails with LoopTerminationUnproved; valid LoopBound emits LoopTerminates.
        let unproved_loop = CoreProgram {
            body: vec![CoreStmt::Loop {
                site_id: 20,
                cond: BranchCond::OpaqueNonUniform,
                bound: None,
                body: vec![],
            }],
        };
        assert_eq!(
            emit_verified_obligations(&unproved_loop, &launch)
                .unwrap_err()
                .kind,
            ViolationKind::LoopTerminationUnproved
        );

        let bounded_loop = CoreProgram {
            body: vec![CoreStmt::Loop {
                site_id: 21,
                cond: BranchCond::Linear(LinearCmp {
                    lhs: LinearExpr::single_var(5, VarScope::CtaUniform),
                    op: CmpOp::Lt,
                    rhs: LinearExpr::constant(16),
                }),
                bound: Some(LoopBound {
                    iv_var_id: 5,
                    iv_coeff: 1,
                    op: CmpOp::Lt,
                    bound: LinearExpr::constant(16),
                    init: LinearExpr::constant(0),
                    step: 1,
                    min_repr: 0,
                    max_repr: u32::MAX as i64,
                }),
                body: vec![],
            }],
        };
        let loop_obs = emit_verified_obligations(&bounded_loop, &launch).expect("bounded loop ok");
        assert!(loop_obs
            .iter()
            .any(|o| matches!(o, ArithObligation::LoopTerminates { site_id: 21, .. })));
    }
}
