//! CTA shared-memory hazard, vector-clock, `mbarrier`, and asynchronous TMA
//! memory-service state transitions for `satisfaction::general`.
use super::general_contract::*;
use super::*;
use crate::encoding::*;
use crate::fragments::warpgroup as wg;
use crate::hardware::scalar as hw_scalar;
use crate::hardware::tensor::*;
use crate::launch::placement::{self, *};
use crate::launch::*;
use crate::satisfaction::grouped::barrier::transaction::phase;
use crate::warp::descriptor as wgmma_desc;
use crate::warp::matrix as warp_mat;
use crate::warp::product as warp_mma;
use crate::warp::retirement as wgmma_ret;
use crate::warp::rounds;
use crate::warp::shuffle as warp_shfl;
use verimath_model::analysis::*;
use vstd::set_lib::*;

verus! {

pub open spec fn async_service_configured(
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
) -> bool {
    forall|c: int|
        0 <= c < super::general_contract::grid_ctas(l, inp) ==> placement::general_admissible(
            l,
            #[trigger] (svc.placements)(c),
        )
}

pub open spec fn regf32_seq_set(regs: Seq<RegF32>) -> Set<u32>
    decreases regs.len(),
{
    if regs.len() == 0 {
        Set::empty()
    } else {
        regf32_seq_set(regs.drop_last()).insert(regs.last().id)
    }
}

pub open spec fn int_seq_set(xs: Seq<int>) -> Set<int>
    decreases xs.len(),
{
    if xs.len() == 0 {
        Set::empty()
    } else {
        int_seq_set(xs.drop_last()).insert(xs.last())
    }
}

pub open spec fn all_u32_set() -> Set<u32> {
    Set::range(0u32, u32::MAX).insert(u32::MAX)
}

pub open spec fn mark_unfenced_f(unfenced: Seq<Set<u32>>, t: int, inst: KernelInst) -> Seq<
    Set<u32>,
> {
    let wg = t / 128;
    if 0 <= wg < unfenced.len() {
        unfenced.update(
            wg,
            unfenced[wg].union(all_u32_set().filter(|id: u32| inst_touches_f(inst, id))),
        )
    } else {
        unfenced
    }
}

pub open spec fn mark_unfenced_r(unfenced: Seq<Set<u32>>, t: int, inst: KernelInst) -> Seq<
    Set<u32>,
> {
    let wg = t / 128;
    if 0 <= wg < unfenced.len() {
        unfenced.update(
            wg,
            unfenced[wg].union(all_u32_set().filter(|id: u32| inst_touches_r(inst, id))),
        )
    } else {
        unfenced
    }
}

/// An in-flight TMA global-to-shared transfer awaiting byte-credit completion.
pub ghost struct PendingTmaLoad {
    pub issuer: nat,
    pub issue_pc: nat,
    pub map_id: u32,
    pub smem_addr: int,
    pub total_bytes: nat,
    pub remaining_bytes: nat,
    pub mbar_addr: int,
    pub generation: nat,
    pub coords: Seq<int>,
}

/// An in-flight TMA shared-to-global transfer separated into Phase 1
/// (shared-memory read snapshot, waited on by `BulkWaitGroup { read_only: true }`)
/// and Phase 2 (global-memory retirement, waited on by `BulkWaitGroup { read_only: false }`).
pub ghost struct PendingTmaStore {
    pub issuer: nat,
    pub issue_pc: nat,
    pub map_id: u32,
    pub smem_addr: int,
    pub total_bytes: nat,
    pub coords: Seq<int>,
    pub group_id: Option<nat>,
    pub smem_read_done: bool,
    pub snapshot_bytes: Seq<Seq<int>>,
    pub snapshot_ideals: Seq<Cut>,
}

/// An in-flight asynchronous warpgroup MMA whose accumulator results commit
/// only when retired by `WgmmaWaitGroup`.
pub ghost struct PendingWgmma {
    pub warpgroup: nat,
    pub n_dim: u32,
    pub group_id: Option<nat>,
    pub smem_rows: Set<int>,
    pub d_reg_ids: Set<u32>,
    pub a_reg_ids: Set<u32>,
    pub result_words: Seq<Map<u32, int>>,
    pub result_ideals: Seq<Map<u32, Cut>>,
}

pub open spec fn spans_overlap(a: int, alen: nat, b: int, blen: nat) -> bool {
    a < b + blen && b < a + alen
}

pub open spec fn smem_free_of_pending_loads(
    loads: Seq<PendingTmaLoad>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int|
        0 <= i < loads.len() ==> !spans_overlap(
            #[trigger] loads[i].smem_addr,
            loads[i].total_bytes,
            addr,
            bytes,
        )
}

pub open spec fn smem_free_of_unread_stores(
    stores: Seq<PendingTmaStore>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int|
        0 <= i < stores.len() && !(#[trigger] stores[i]).smem_read_done ==> !spans_overlap(
            stores[i].smem_addr,
            stores[i].total_bytes,
            addr,
            bytes,
        )
}

pub open spec fn smem_free_of_pending_wgmma(
    pending: Seq<PendingWgmma>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int, r: int|
        #![trigger pending[i].smem_rows.contains(r)]
        0 <= i < pending.len() && pending[i].smem_rows.contains(r) ==> !spans_overlap(
            r,
            16,
            addr,
            bytes,
        )
}

pub open spec fn wgmma_reg_hazard_free(
    pending: Seq<PendingWgmma>,
    t: int,
    inst: KernelInst,
) -> bool {
    let wg = (t / 128) as nat;
    forall|i: int|
        0 <= i < pending.len() && (#[trigger] pending[i]).warpgroup == wg ==> {
            &&& (forall|id: u32| #[trigger]
                pending[i].d_reg_ids.contains(id) ==> !inst_touches_f(inst, id))
            &&& (forall|id: u32| #[trigger]
                pending[i].a_reg_ids.contains(id) ==> !inst_writes_r(inst, id))
        }
}

pub open spec fn bulk_group_read_done(stores: Seq<PendingTmaStore>, issuer: nat, gid: nat) -> bool {
    forall|i: int|
        0 <= i < stores.len() && (#[trigger] stores[i]).issuer == issuer && stores[i].group_id
            == Some(gid) ==> stores[i].smem_read_done
}

pub open spec fn bulk_group_retired(stores: Seq<PendingTmaStore>, issuer: nat, gid: nat) -> bool {
    forall|i: int|
        0 <= i < stores.len() && (#[trigger] stores[i]).issuer == issuer ==> stores[i].group_id
            != Some(gid)
}

pub open spec fn bulk_wait_ready(
    stores: Seq<PendingTmaStore>,
    issuer: nat,
    next_group: nat,
    max_pending: u32,
    read_only: bool,
) -> bool {
    if read_only {
        forall|gid: nat|
            gid + (max_pending as nat) < next_group ==> #[trigger] bulk_group_read_done(
                stores,
                issuer,
                gid,
            )
    } else {
        forall|gid: nat|
            gid + (max_pending as nat) < next_group ==> #[trigger] bulk_group_retired(
                stores,
                issuer,
                gid,
            )
    }
}

/// Apply one global write event to a thread-local global memory image.
pub open spec fn apply_event_to_mem(mem: Map<int, int>, e: MemoryEvent) -> Map<int, int> {
    if e.is_write {
        Map::new(
            mem.dom().union(set_int_range(e.addr, e.addr + (e.width as int))),
            |a: int|
                if e.addr <= a < e.addr + (e.width as int) {
                    e.bytes[a - e.addr]
                } else {
                    mem[a]
                },
        )
    } else {
        mem
    }
}

pub open spec fn apply_events_to_mem(mem: Map<int, int>, events: Seq<MemoryEvent>) -> Map<int, int>
    decreases events.len(),
{
    if events.len() == 0 {
        mem
    } else {
        apply_event_to_mem(apply_events_to_mem(mem, events.drop_last()), events.last())
    }
}

pub open spec fn vclock_max_two(a: Seq<nat>, b: Seq<nat>) -> Seq<nat> {
    Seq::new(
        a.len(),
        |u: int|
            if a[u] >= b[u] {
                a[u]
            } else {
                b[u]
            },
    )
}

pub open spec fn vclock_join_range(vclock: Seq<Seq<nat>>, lo: int, hi: int, n: nat) -> Seq<nat>
    decreases hi - lo,
{
    if lo >= hi || lo < 0 || hi > vclock.len() {
        Seq::new(n, |_: int| 0nat)
    } else if lo + 1 == hi {
        vclock[lo]
    } else {
        vclock_max_two(vclock_join_range(vclock, lo, hi - 1, n), vclock[hi - 1])
    }
}

pub open spec fn vclock_tick(vc: Seq<nat>, t: int) -> Seq<nat> {
    vc.update(t, vc[t] + 1)
}

pub open spec fn map_max_nat(a: Map<int, nat>, b: Map<int, nat>) -> Map<int, nat> {
    Map::new(
        a.dom().union(b.dom()),
        |k: int|
            if a.dom().contains(k) && b.dom().contains(k) {
                if a[k] >= b[k] {
                    a[k]
                } else {
                    b[k]
                }
            } else if a.dom().contains(k) {
                a[k]
            } else {
                b[k]
            },
    )
}

pub open spec fn tma_acq_join_range(acq: Seq<Map<int, nat>>, lo: int, hi: int) -> Map<int, nat>
    decreases hi - lo,
{
    if lo >= hi || lo < 0 || hi > acq.len() {
        Map::empty()
    } else if lo + 1 == hi {
        acq[lo]
    } else {
        map_max_nat(tma_acq_join_range(acq, lo, hi - 1), acq[hi - 1])
    }
}

pub open spec fn tma_has_acquired(acq: Map<int, nat>, mb: int, epoch: nat) -> bool {
    acq.dom().contains(mb) && acq[mb] > epoch
}

pub open spec fn byte_in_rows16(rows: Set<int>, a: int) -> bool {
    exists|r: int| #[trigger] rows.contains(r) && r <= a < r + 16
}

pub open spec fn record_smem_reads_rows(
    reads: Map<int, Map<nat, nat>>,
    rows: Set<int>,
    reader: nat,
    clk: nat,
) -> Map<int, Map<nat, nat>> {
    Map::new(
        reads.dom().union(set_int_range(0, 4294967296).filter(|a: int| byte_in_rows16(rows, a))),
        |a: int|
            if byte_in_rows16(rows, a) {
                let prev = if reads.dom().contains(a) {
                    reads[a]
                } else {
                    Map::empty()
                };
                prev.insert(reader, clk)
            } else {
                reads[a]
            },
    )
}

/// Project aligned little-endian 16-bit halves from byte-addressed shared memory.
pub open spec fn smem_halves(smem: Map<int, int>) -> Map<int, u16> {
    Map::new(
        smem.dom().filter(
            |a: int| 0 <= a && a % 2 == 0 && a + 2 <= 4294967296 && smem.dom().contains(a + 1),
        ),
        |a: int| (smem[a] + 256 * smem[a + 1]) as u16,
    )
}

pub open spec fn cell_ideal_value(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    global_ideal: Map<int, Cut>,
    b: u32,
    pos: Shape,
) -> Cut {
    let d = buffer_dtype_at(s, b as int);
    let a = cell_address(s, inp, ctx, b, pos);
    if global_ideal.dom().contains(a) {
        global_ideal[a]
    } else {
        Cut::point(d.decode(element::load(d, mem, a)))
    }
}

/// Strict typed lookup of a shared-memory ideal value, forbidding width punning
/// and interior-byte fabrication.
pub open spec fn smem_ideal_typed(
    d: Storage,
    smem_ideal: Map<int, (Storage, Cut)>,
    a: int,
) -> Option<Cut> {
    match smem_ideal.get(a) {
        Some((sd, cut)) if sd == d => Some(cut),
        _ => None,
    }
}

/// Architectural state of one CTA executing a general launch. Every memory
/// event, barrier phase, shared byte, collective result, synchronization edge,
/// and terminal `Ret` traces back to concrete fetched instructions in `kernel_lines(p)`.
pub ghost struct CtaState {
    pub threads: Seq<ThreadState>,
    pub ideal_regs: Seq<Map<u32, Cut>>,
    pub packed_regs: Seq<Map<(u32, int), Cut>>,
    pub events: Seq<Seq<MemoryEvent>>,
    pub smem: Map<int, int>,
    pub smem_ideal: Map<int, (Storage, Cut)>,
    pub smem_last_write: Map<int, (nat, nat)>,
    pub smem_last_reads: Map<int, Map<nat, nat>>,
    pub smem_tma_sync: Map<int, (int, nat)>,
    pub smem_unpublished_generic: Map<int, nat>,
    pub barriers: Map<int, phase::Phase>,
    pub barrier_init_owner: Map<int, nat>,
    pub barrier_released: Map<int, bool>,
    pub barrier_release_clock: Map<int, nat>,
    pub barrier_phase_vclock: Map<(int, nat), Seq<nat>>,
    pub barrier_phase_tma: Map<(int, nat), Map<int, nat>>,
    pub consumer_cursor: Seq<Map<int, nat>>,
    pub vclock: Seq<Seq<nat>>,
    pub tma_acquired: Seq<Map<int, nat>>,
    pub pending_loads: Seq<PendingTmaLoad>,
    pub pending_stores: Seq<PendingTmaStore>,
    pub next_bulk_group: Map<nat, nat>,
    pub pending_wgmmas: Seq<PendingWgmma>,
    pub next_wgmma_group: Seq<nat>,
    pub wgmma_seen_fence: Seq<bool>,
    pub wgmma_unfenced_f: Seq<Set<u32>>,
    pub wgmma_unfenced_r: Seq<Set<u32>>,
    pub mma_ordinal: Seq<nat>,
    pub wgmma_ordinal: Seq<nat>,
    pub bar_epoch: Seq<nat>,
    pub block_branch_history: Seq<Seq<(nat, bool)>>,
    pub warp_branch_history: Seq<Seq<(nat, bool)>>,
    pub wg_branch_history: Seq<Seq<(nat, bool)>>,
    pub global_ideal: Map<int, Cut>,
    pub wg_reg_cap: Map<nat, nat>,
}

pub open spec fn cta_state_shapes(st: CtaState, n: nat) -> bool {
    &&& st.threads.len() == n
    &&& st.ideal_regs.len() == n
    &&& st.packed_regs.len() == n
    &&& st.events.len() == n
    &&& st.consumer_cursor.len() == n
    &&& st.vclock.len() == n
    &&& (forall|t: int| 0 <= t < n ==> (#[trigger] st.vclock[t]).len() == n)
    &&& st.tma_acquired.len() == n
    &&& st.next_wgmma_group.len() == n / 128
    &&& st.wgmma_seen_fence.len() == n / 128
    &&& st.wgmma_unfenced_f.len() == n / 128
    &&& st.wgmma_unfenced_r.len() == n / 128
    &&& st.mma_ordinal.len() == n / 32
    &&& st.wgmma_ordinal.len() == n / 128
    &&& st.bar_epoch.len() == n
    &&& st.block_branch_history.len() == n
    &&& st.warp_branch_history.len() == n
    &&& st.wg_branch_history.len() == n
}

pub open spec fn cta_initial(p: &KernelProgram, mem: Map<int, int>, n_threads: nat) -> CtaState {
    let init = spec_initial_state_for_program(p, mem);
    CtaState {
        threads: Seq::new(n_threads, |_: int| init),
        ideal_regs: Seq::new(n_threads, |_: int| Map::empty()),
        packed_regs: Seq::new(n_threads, |_: int| Map::empty()),
        events: Seq::new(n_threads, |_: int| Seq::empty()),
        smem: Map::empty(),
        smem_ideal: Map::empty(),
        smem_last_write: Map::empty(),
        smem_last_reads: Map::empty(),
        smem_tma_sync: Map::empty(),
        smem_unpublished_generic: Map::empty(),
        barriers: Map::empty(),
        barrier_init_owner: Map::empty(),
        barrier_released: Map::empty(),
        barrier_release_clock: Map::empty(),
        barrier_phase_vclock: Map::empty(),
        barrier_phase_tma: Map::empty(),
        consumer_cursor: Seq::new(n_threads, |_: int| Map::empty()),
        vclock: Seq::new(
            n_threads,
            |t: int|
                Seq::new(
                    n_threads,
                    |u: int|
                        if u == t {
                            1nat
                        } else {
                            0nat
                        },
                ),
        ),
        tma_acquired: Seq::new(n_threads, |_: int| Map::empty()),
        pending_loads: Seq::empty(),
        pending_stores: Seq::empty(),
        next_bulk_group: Map::empty(),
        pending_wgmmas: Seq::empty(),
        next_wgmma_group: Seq::new(n_threads / 128, |_: int| 0nat),
        wgmma_seen_fence: Seq::new(n_threads / 128, |_: int| false),
        wgmma_unfenced_f: Seq::new(n_threads / 128, |_: int| Set::empty()),
        wgmma_unfenced_r: Seq::new(n_threads / 128, |_: int| Set::empty()),
        mma_ordinal: Seq::new(n_threads / 32, |_: int| 0nat),
        wgmma_ordinal: Seq::new(n_threads / 128, |_: int| 0nat),
        bar_epoch: Seq::new(n_threads, |_: int| 0nat),
        block_branch_history: Seq::new(n_threads, |_: int| Seq::empty()),
        warp_branch_history: Seq::new(n_threads, |_: int| Seq::empty()),
        wg_branch_history: Seq::new(n_threads, |_: int| Seq::empty()),
        global_ideal: Map::empty(),
        wg_reg_cap: Map::empty(),
    }
}

pub open spec fn barrier_visible_to(st: CtaState, t: int, addr: int) -> bool {
    &&& st.barriers.dom().contains(addr)
    &&& st.barrier_init_owner.dom().contains(addr)
    &&& st.barrier_released.dom().contains(addr) && st.barrier_released[addr]
    &&& st.barrier_release_clock.dom().contains(addr)
    &&& {
        let owner = st.barrier_init_owner[addr] as int;
        0 <= owner < st.vclock[t].len() && st.vclock[t][owner] >= st.barrier_release_clock[addr]
    }
}

pub open spec fn smem_byte_readable(
    vc: Seq<nat>,
    acq: Map<int, nat>,
    st: CtaState,
    a: int,
    async_proxy: bool,
) -> bool {
    &&& st.smem.dom().contains(a)
    &&& (async_proxy ==> !st.smem_unpublished_generic.dom().contains(a))
    &&& (st.smem_last_write.dom().contains(a) ==> {
        let (w, clk) = st.smem_last_write[a];
        (w as int) < vc.len() && vc[w as int] >= clk
    })
    &&& (st.smem_tma_sync.dom().contains(a) ==> {
        let (mb, epoch) = st.smem_tma_sync[a];
        tma_has_acquired(acq, mb, epoch)
    })
}

pub open spec fn smem_byte_writable(
    vc: Seq<nat>,
    acq: Map<int, nat>,
    st: CtaState,
    a: int,
    async_proxy: bool,
) -> bool {
    &&& (async_proxy ==> !st.smem_unpublished_generic.dom().contains(a))
    &&& (forall|mb: int| #[trigger] st.barriers.dom().contains(mb) ==> !(mb <= a < mb + 8))
    &&& (st.smem_last_write.dom().contains(a) ==> {
        let (w, clk) = st.smem_last_write[a];
        (w as int) < vc.len() && vc[w as int] >= clk
    })
    &&& (st.smem_tma_sync.dom().contains(a) ==> {
        let (mb, epoch) = st.smem_tma_sync[a];
        tma_has_acquired(acq, mb, epoch)
    })
    &&& (st.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
        st.smem_last_reads[a].dom().contains(r) ==> (r as int) < vc.len() && vc[r as int]
            >= st.smem_last_reads[a][r])
}

pub open spec fn next_barrier_released(pre: CtaState, t: int) -> Map<int, bool> {
    Map::new(
        pre.barriers.dom(),
        |addr: int|
            if pre.barrier_init_owner.dom().contains(addr) && pre.barrier_init_owner[addr]
                == t as nat {
                true
            } else if pre.barrier_released.dom().contains(addr) {
                pre.barrier_released[addr]
            } else {
                false
            },
    )
}

pub open spec fn next_barrier_release_clock(pre: CtaState, t: int, clk: nat) -> Map<int, nat> {
    Map::new(
        pre.barriers.dom(),
        |addr: int|
            if pre.barrier_init_owner.dom().contains(addr) && pre.barrier_init_owner[addr]
                == t as nat && !(pre.barrier_released.dom().contains(addr)
                && pre.barrier_released[addr]) {
                clk
            } else if pre.barrier_release_clock.dom().contains(addr) {
                pre.barrier_release_clock[addr]
            } else {
                0nat
            },
    )
}

pub open spec fn cta_terminal(lines: Seq<FlatPtxLine>, st: CtaState) -> bool {
    &&& st.pending_loads.len() == 0
    &&& st.pending_stores.len() == 0
    &&& st.pending_wgmmas.len() == 0
    &&& forall|addr: int| #[trigger]
        st.barriers.dom().contains(addr) ==> {
            let b = st.barriers[addr];
            b.debt == 0 && b.pending == b.expected
        }
    &&& forall|t: int|
        0 <= t < st.threads.len() ==> {
            let th = #[trigger] st.threads[t];
            th.pc < lines.len() && lines[th.pc as int] is Ret
        }
}

pub open spec fn mbar_wait_post(
    pre: CtaState,
    t: int,
    th: ThreadState,
    pred: Pred,
    addr: int,
    b: phase::Phase,
    cursor: nat,
    init_empty_poll: bool,
    inst: KernelInst,
    ready: bool,
) -> CtaState {
    let next_th = spec_with_pc(spec_set_p(th, pred.id, ready), th.pc + 1);
    let next_unf_r = mark_unfenced_r(pre.wgmma_unfenced_r, t, inst);
    if !ready || init_empty_poll {
        CtaState { threads: pre.threads.update(t, next_th), wgmma_unfenced_r: next_unf_r, ..pre }
    } else {
        let key = (addr, cursor);
        let merged_vc = if pre.barrier_phase_vclock.dom().contains(key) {
            vclock_max_two(pre.vclock[t], pre.barrier_phase_vclock[key])
        } else {
            pre.vclock[t]
        };
        let merged_acq0 = if pre.barrier_phase_tma.dom().contains(key) {
            map_max_nat(pre.tma_acquired[t], pre.barrier_phase_tma[key])
        } else {
            pre.tma_acquired[t]
        };
        let prev_mb = if merged_acq0.dom().contains(addr) {
            merged_acq0[addr]
        } else {
            0nat
        };
        let next_mb = if prev_mb >= cursor + 1 {
            prev_mb
        } else {
            cursor + 1
        };
        CtaState {
            threads: pre.threads.update(t, next_th),
            barriers: pre.barriers.insert(addr, phase::Phase { observed: true, ..b }),
            consumer_cursor: pre.consumer_cursor.update(
                t,
                pre.consumer_cursor[t].insert(addr, cursor + 1),
            ),
            vclock: pre.vclock.update(t, vclock_tick(merged_vc, t)),
            tma_acquired: pre.tma_acquired.update(t, merged_acq0.insert(addr, next_mb)),
            wgmma_unfenced_r: next_unf_r,
            ..pre
        }
    }
}

#[verifier::opaque]
pub open spec fn cta_step_tma_service(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
) -> bool {
    0 <= idx < pre.pending_loads.len() && {
        let ld = pre.pending_loads[idx];
        let m = l.tensor_maps@[ld.map_id as int];
        let b = m.buf_id;
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d);
        let sh = buffer_shape(s, inp, b as int);
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        let src_mem = pre.threads[ld.issuer as int].mem;
        let ctx = contexts[ld.issuer as int];
        &&& 0 < chunk <= ld.remaining_bytes
        &&& pre.barriers.dom().contains(ld.mbar_addr)
        &&& pre.barriers[ld.mbar_addr].generation == ld.generation
        &&& match phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) {
            Some(next_b) => {
                let rem = (ld.remaining_bytes - chunk as nat) as nat;
                let next_loads = if rem == 0 {
                    pre.pending_loads.remove(idx)
                } else {
                    pre.pending_loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld })
                };
                if rem > 0 {
                    reads.len() == 0 && post == (CtaState {
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: next_loads,
                        ..pre
                    })
                } else {
                    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
                    let next_last_write = Map::new(
                        pre.smem_last_write.dom().difference(span),
                        |a: int| pre.smem_last_write[a],
                    );
                    let next_last_reads = Map::new(
                        pre.smem_last_reads.dom().difference(span),
                        |a: int| pre.smem_last_reads[a],
                    );
                    let next_unpub = Map::new(
                        pre.smem_unpublished_generic.dom().difference(span),
                        |a: int| pre.smem_unpublished_generic[a],
                    );
                    let next_tma_sync = Map::new(
                        pre.smem_tma_sync.dom().union(span),
                        |a: int|
                            if span.contains(a) {
                                (ld.mbar_addr, ld.generation)
                            } else {
                                pre.smem_tma_sync[a]
                            },
                    );
                    &&& post == (CtaState {
                        events: pre.events.update(
                            ld.issuer as int,
                            pre.events[ld.issuer as int] + reads,
                        ),
                        smem: post.smem,
                        smem_ideal: post.smem_ideal,
                        smem_last_write: next_last_write,
                        smem_last_reads: next_last_reads,
                        smem_tma_sync: next_tma_sync,
                        smem_unpublished_generic: next_unpub,
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: next_loads,
                        ..pre
                    })
                    &&& (forall|a: int|
                        !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (
                        #[trigger] post.smem.get(a)) == pre.smem.get(a) && post.smem_ideal.get(a)
                            == pre.smem_ideal.get(a))
                    &&& (forall|a: int|
                        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
                            0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                                ld.smem_addr + ei * (w as int),
                                m.swizzle,
                            )) ==> (#[trigger] post.smem_ideal.get(a)) is None)
                    &&& (forall|ei: int|
                        0 <= ei < elems ==> {
                            let pos = #[trigger] tma_global_pos(
                                m.box_dims@,
                                m.elem_strides@,
                                ld.coords,
                                ei,
                            );
                            let phys = tma_swizzle_addr(ld.smem_addr + ei * (w as int), m.swizzle);
                            &&& ld.smem_addr <= phys && phys + w <= ld.smem_addr + ld.total_bytes
                            &&& if inside(sh, pos) {
                                let ga = cell_address(s, inp, ctx, b, pos);
                                &&& spec_bytes_initialized(src_mem, ga, w)
                                &&& (forall|a: int|
                                    phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(
                                        src_mem[ga + (a - phys)],
                                    ))
                                &&& post.smem_ideal.get(phys) == Some(
                                    (
                                        d,
                                        cell_ideal_value(
                                            s,
                                            inp,
                                            ctx,
                                            src_mem,
                                            pre.global_ideal,
                                            b,
                                            pos,
                                        ),
                                    ),
                                )
                                &&& exists|ri: int|
                                    0 <= ri < reads.len() && (#[trigger] reads[ri]) == (
                                    MemoryEvent {
                                        step_index: pre.events[ld.issuer as int].len() + ri as nat,
                                        pc: ld.issue_pc,
                                        is_write: false,
                                        addr: ga,
                                        width: w,
                                        bytes: Seq::new(w, |j: int| src_mem[ga + j]),
                                    })
                            } else {
                                &&& m.oob_zero
                                &&& (forall|a: int|
                                    phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(
                                        0int,
                                    ))
                                &&& post.smem_ideal.get(phys) == Some((d, Cut::point(0real)))
                            }
                        })
                    &&& (forall|ri: int|
                        0 <= ri < reads.len() ==> {
                            let e = #[trigger] reads[ri];
                            !e.is_write && e.bytes == Seq::new(w, |j: int| src_mem[e.addr + j])
                                && exists|ei: int|
                                0 <= ei < elems && inside(
                                    sh,
                                    #[trigger] tma_global_pos(
                                        m.box_dims@,
                                        m.elem_strides@,
                                        ld.coords,
                                        ei,
                                    ),
                                ) && event_at(
                                    s,
                                    inp,
                                    ctx,
                                    e,
                                    b,
                                    tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                                )
                        })
                }
            },
            None => false,
        }
    }
}

/// Phase 1 of an asynchronous TMA S2G store: snapshot shared bytes and typed
/// ideal values into the TMA engine buffer, releasing the shared span for reuse
/// once observed by `BulkWaitGroup { read_only: true }`.
#[verifier::opaque]
pub open spec fn cta_step_tma_store_read(
    s: &OpSpec,
    l: &CoreLaunch,
    pre: CtaState,
    post: CtaState,
    idx: int,
    snapshot_bytes: Seq<Seq<int>>,
    snapshot_ideals: Seq<Cut>,
) -> bool {
    0 <= idx < pre.pending_stores.len() && {
        let st = pre.pending_stores[idx];
        let m = l.tensor_maps@[st.map_id as int];
        let b = m.buf_id;
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d);
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        &&& !st.smem_read_done
        &&& snapshot_bytes.len() == elems
        &&& snapshot_ideals.len() == elems
        &&& (forall|k: int|
            0 <= k < elems ==> {
                let phys = tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
                &&& st.smem_addr <= phys && phys + w <= st.smem_addr + st.total_bytes
                &&& spec_bytes_initialized(pre.smem, phys, w)
                &&& (#[trigger] snapshot_bytes[k]) == Seq::new(w, |j: int| pre.smem[phys + j])
                &&& smem_ideal_typed(d, pre.smem_ideal, phys) == Some(#[trigger] snapshot_ideals[k])
            })
        &&& post == (CtaState {
            pending_stores: pre.pending_stores.update(
                idx,
                PendingTmaStore { smem_read_done: true, snapshot_bytes, snapshot_ideals, ..st },
            ),
            ..pre
        })
    }
}

/// Phase 2 of an asynchronous TMA S2G store: commit snapshotted bytes of any
/// committed bulk store to global memory, keeping the issuer thread's global
/// memory image coherent.
#[verifier::opaque]
pub open spec fn cta_step_tma_retire(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    written: Seq<MemoryEvent>,
) -> bool {
    0 <= idx < pre.pending_stores.len() && {
        let st = pre.pending_stores[idx];
        let m = l.tensor_maps@[st.map_id as int];
        let b = m.buf_id;
        let d = buffer_dtype_at(s, b as int);
        let w = element::width(d);
        let issuer = st.issuer as int;
        let ctx = contexts[issuer];
        let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
        &&& st.smem_read_done
        &&& st.group_id is Some
        &&& st.snapshot_bytes.len() == elems
        &&& st.snapshot_ideals.len() == elems
        &&& written.len() == elems
        &&& (forall|k: int|
            0 <= k < elems ==> {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k);
                let ga = cell_address(s, inp, ctx, b, pos);
                &&& (#[trigger] written[k]) == (MemoryEvent {
                    step_index: pre.events[issuer].len() + k as nat,
                    pc: st.issue_pc,
                    is_write: true,
                    addr: ga,
                    width: w,
                    bytes: st.snapshot_bytes[k],
                })
                &&& post.global_ideal.get(ga) == Some(st.snapshot_ideals[k])
            })
        &&& (forall|a: int|
            (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) ==> (
            #[trigger] post.global_ideal.get(a)) == pre.global_ideal.get(a))
        &&& post == (CtaState {
            threads: pre.threads.update(
                issuer,
                ThreadState {
                    mem: apply_events_to_mem(pre.threads[issuer].mem, written),
                    ..pre.threads[issuer]
                },
            ),
            events: pre.events.update(issuer, pre.events[issuer] + written),
            pending_stores: pre.pending_stores.remove(idx),
            global_ideal: post.global_ideal,
            ..pre
        })
    }
}

/// Effective per-thread register cap for warpgroup `g` (`base` until updated by `setmaxnreg`).
#[verifier::opaque]
pub open spec fn spec_wg_regs(cap: Map<nat, nat>, g: nat, base: nat) -> nat {
    if cap.dom().contains(g) {
        cap[g]
    } else {
        base
    }
}

/// Total CTA 32-bit register allocation across warpgroups `0..n_wgs` (`128` threads per warpgroup).
#[verifier::opaque]
pub open spec fn spec_cta_wg_reg_sum(cap: Map<nat, nat>, n_wgs: nat, base: nat) -> nat
    decreases n_wgs,
{
    if n_wgs == 0 {
        0nat
    } else {
        128 * spec_wg_regs(cap, (n_wgs - 1) as nat, base) + spec_cta_wg_reg_sum(
            cap,
            (n_wgs - 1) as nat,
            base,
        )
    }
}

/// Next uncommitted bulk-store group ordinal for thread `t` (`0` before its first commit).
#[verifier::opaque]
pub open spec fn spec_thread_bulk_group(m: Map<nat, nat>, t: nat) -> nat {
    if m.dom().contains(t) {
        m[t]
    } else {
        0nat
    }
}

/// Whether thread `t` has causally observed the most recent generic write to shared byte `a`.
#[verifier::opaque]
pub open spec fn spec_smem_write_observed(pre: CtaState, t: int, a: int) -> bool {
    !pre.smem_last_write.dom().contains(a) || {
        let (w, wclk) = pre.smem_last_write[a];
        (w as int) < pre.vclock[t].len() && pre.vclock[t][w as int] >= wclk
    }
}

/// Whether a global memory access `[addr, addr + bytes)` is disjoint from every un-retired
/// asynchronous TMA S2G store's global destination cells.
#[verifier::opaque]
pub open spec fn spec_global_free_of_pending_stores(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    stores: Seq<PendingTmaStore>,
    addr: int,
    bytes: nat,
) -> bool {
    forall|i: int|
        0 <= i < stores.len() ==> {
            let st = #[trigger] stores[i];
            let m = l.tensor_maps@[st.map_id as int];
            let d = buffer_dtype_at(s, m.buf_id as int);
            let w = element::width(d);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            forall|k: int|
                0 <= k < elems ==> !spans_overlap(
                    cell_address(
                        s,
                        inp,
                        contexts[st.issuer as int],
                        m.buf_id,
                        #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k),
                    ),
                    w,
                    addr,
                    bytes,
                )
        }
}

/// Remaining unpublished generic shared bytes after thread `t` executes `FenceProxyAsyncSharedCta`.
#[verifier::opaque]
pub open spec fn spec_fence_next_unpub(pre: CtaState, t: int) -> Map<int, nat> {
    Map::new(
        pre.smem_unpublished_generic.dom().filter(|a: int| !spec_smem_write_observed(pre, t, a)),
        |a: int| pre.smem_unpublished_generic[a],
    )
}

/// Updated `smem_last_write` stamping publication clock `(t, clk)` onto every byte published
/// by thread `t`'s `FenceProxyAsyncSharedCta`, forcing downstream async-proxy readers on other
/// threads to synchronize after the fence.
#[verifier::opaque]
pub open spec fn spec_fence_next_last_write(pre: CtaState, t: int, clk: nat) -> Map<
    int,
    (nat, nat),
> {
    Map::new(
        pre.smem_last_write.dom().union(
            pre.smem_unpublished_generic.dom().filter(|a: int| spec_smem_write_observed(pre, t, a)),
        ),
        |a: int|
            if pre.smem_unpublished_generic.dom().contains(a) && spec_smem_write_observed(
                pre,
                t,
                a,
            ) {
                (t as nat, clk)
            } else {
                pre.smem_last_write[a]
            },
    )
}

/// Seals only `issuer`'s uncommitted `PendingTmaStore` entries into bulk group `gid`.
#[verifier::opaque]
pub open spec fn spec_bulk_commit_stores(
    stores: Seq<PendingTmaStore>,
    issuer: nat,
    gid: nat,
) -> Seq<PendingTmaStore> {
    Seq::new(
        stores.len(),
        |i: int|
            if stores[i].issuer == issuer && stores[i].group_id is None {
                PendingTmaStore { group_id: Some(gid), ..stores[i] }
            } else {
                stores[i]
            },
    )
}

} // verus!
