//! Generalized declarative launch, ABI, symbolic-grid, dynamic-shared-memory,
//! and asynchronous TMA/`mbarrier` satisfaction predicates.
//!
//! All definitions here are pure `open spec fn`s and `ghost struct`s layered over
//! `OpSpec`, `KernelProgram`, `CoreLaunch`, `operational`, `launch::placement`,
//! `warp`, and `satisfaction::grouped::barrier::transaction::phase`. When a
//! submission has zero symbolic dimensions, zero scalar declarations, zero tensor
//! maps, and zero dynamic shared memory, `satisfaction::kernel_satisfies_spec`
//! reduces identically to `static_kernel_satisfies_spec`.
pub use super::general_contract::*;
pub use super::general_memory::*;
pub use super::general_numerics::*;
use super::grouped;
use crate::effects::element;
use crate::global_effects::*;
use crate::hardware::scalar as hw_scalar;
use crate::hardware::*;
use crate::ideal;
use crate::interference::*;
use crate::ir::*;
use crate::launch::placement::{self, Placement};
use crate::launch::*;
use crate::machine::*;
use crate::operational::*;
use crate::satisfaction::grouped::barrier::transaction::phase;
use crate::warp::rounds;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// One valid single-thread architectural transition for thread `t` in a CTA.
#[verifier::opaque]
pub open spec fn cta_step_single_thread(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    t: int,
) -> bool {
    let n = contexts.len();
    0 <= t < n && {
        let th = pre.threads[t];
        let ctx = contexts[t];
        let step_idx = pre.events[t].len();
        // (a) Ordinary single-thread instruction (`operational::spec_step`)
        (match spec_step(lines, ctx, th) {
            StepOutcome::Next(next_th) => {
                let ev = spec_step_mem_event(lines, ctx, th, step_idx);
                let next_ev = match ev {
                    Some(e) => pre.events[t].push(e),
                    None => pre.events[t],
                };
                let pre_ideal = ideal::IdealValues {
                    regs: pre.ideal_regs[t],
                    words: pre.global_ideal,
                };
                let next_ideal = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => ideal::ideal_transfer(inst, th, pre_ideal),
                    _ => Some(pre_ideal),
                };
                let hazard_ok = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(
                        pre.pending_wgmmas,
                        t,
                        inst,
                    ),
                    _ => true,
                };
                let next_packed = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => match inst_dst_r(inst) {
                        Some(id) => pre.packed_regs.update(
                            t,
                            clear_packed_reg(pre.packed_regs[t], id),
                        ),
                        None => pre.packed_regs,
                    },
                    _ => pre.packed_regs,
                };
                let next_unf_f = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
                    _ => pre.wgmma_unfenced_f,
                };
                let next_unf_r = match lines[th.pc as int] {
                    FlatPtxLine::Inst { inst } => mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                    _ => pre.wgmma_unfenced_r,
                };
                let (next_bhist, next_whist, next_wghist) = match lines[th.pc as int] {
                    FlatPtxLine::BranchIf { pred, negated, .. } => {
                        let taken = match spec_current_p(th, pred) {
                            Ok(v) => if negated {
                                !v
                            } else {
                                v
                            },
                            Err(_) => false,
                        };
                        (
                            record_branch_history(
                                lines,
                                pre.block_branch_history,
                                t,
                                th.pc,
                                taken,
                                CollectiveScope::Block,
                            ),
                            record_branch_history(
                                lines,
                                pre.warp_branch_history,
                                t,
                                th.pc,
                                taken,
                                CollectiveScope::Warp,
                            ),
                            record_branch_history(
                                lines,
                                pre.wg_branch_history,
                                t,
                                th.pc,
                                taken,
                                CollectiveScope::Warpgroup,
                            ),
                        )
                    },
                    _ => (pre.block_branch_history, pre.warp_branch_history, pre.wg_branch_history),
                };
                let global_store_race_free = match ev {
                    Some(e) => pre.pending_stores.len() == 0 || spec_global_free_of_pending_stores(
                        s,
                        l,
                        inp,
                        contexts,
                        pre.pending_stores,
                        e.addr,
                        e.width,
                    ),
                    None => true,
                };
                hazard_ok && global_store_race_free && match next_ideal {
                    Some(v) => post == (CtaState {
                        threads: pre.threads.update(t, next_th),
                        ideal_regs: pre.ideal_regs.update(t, v.regs),
                        packed_regs: next_packed,
                        events: pre.events.update(t, next_ev),
                        wgmma_unfenced_f: next_unf_f,
                        wgmma_unfenced_r: next_unf_r,
                        block_branch_history: next_bhist,
                        warp_branch_history: next_whist,
                        wg_branch_history: next_wghist,
                        global_ideal: v.words,
                        ..pre
                    }),
                    None => false,
                }
            },
            _ => false,
        })
        // (b) Shared symbol address (`SmemBase`), TensorMap parameter (`LoadParamTensorMap`),
        //     packed BF16 conversion (`CvtRnBf16x2F32`), fences, `mbarrier`, and TMA issue/wait
         || (th.pc < lines.len() && match lines[th.pc as int] {
            FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst)
                && match inst {
                KernelInst::SmemBase { dst_r, region_id } => match placement::general_binding(
                    l,
                    place,
                    region_id,
                ) {
                    Some(r) => dst_r.id < th.r.len() && post == (CtaState {
                        threads: pre.threads.update(
                            t,
                            spec_with_pc(spec_set_r(th, dst_r.id, r.base as int), th.pc + 1),
                        ),
                        packed_regs: pre.packed_regs.update(
                            t,
                            clear_packed_reg(pre.packed_regs[t], dst_r.id),
                        ),
                        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                        ..pre
                    }),
                    None => false,
                },
                KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
                    ctx.params_u64.dom().contains(param_id) && dst_rd.id < th.rd.len() && post == (
                    CtaState {
                        threads: pre.threads.update(
                            t,
                            spec_with_pc(
                                spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                                th.pc + 1,
                            ),
                        ),
                        ..pre
                    })
                },
                KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
                    let pre_iv = ideal::IdealValues {
                        regs: pre.ideal_regs[t],
                        words: pre.global_ideal,
                    };
                    match (
                        spec_current_f(th, hi_f),
                        spec_current_f(th, lo_f),
                        ideal::ideal_reg(th, pre_iv, hi_f),
                        ideal::ideal_reg(th, pre_iv, lo_f),
                    ) {
                        (Ok(hi_b), Ok(lo_b), Some(hi_c), Some(lo_c)) if dst_r.id < th.r.len() => {
                            let profile = hw_scalar::cvt_rn_bf16x2_f32(ctx.target_arch, hi_b, lo_b);
                            match crate::operational::scalar::spec_resolve_scalar(
                                profile,
                                (ctx.scalar_choices)(th.scalar_ordinal),
                            ) {
                                Ok(word) => post == (CtaState {
                                    threads: pre.threads.update(
                                        t,
                                        ThreadState {
                                            scalar_ordinal: th.scalar_ordinal + 1,
                                            ..spec_with_pc(
                                                spec_set_r(th, dst_r.id, word),
                                                th.pc + 1,
                                            )
                                        },
                                    ),
                                    packed_regs: pre.packed_regs.update(
                                        t,
                                        pre.packed_regs[t].insert((dst_r.id, 0int), lo_c).insert(
                                            (dst_r.id, 1int),
                                            hi_c,
                                        ),
                                    ),
                                    wgmma_unfenced_f: mark_unfenced_f(
                                        pre.wgmma_unfenced_f,
                                        t,
                                        inst,
                                    ),
                                    wgmma_unfenced_r: mark_unfenced_r(
                                        pre.wgmma_unfenced_r,
                                        t,
                                        inst,
                                    ),
                                    ..pre
                                }),
                                Err(_) => false,
                            }
                        },
                        _ => false,
                    }
                },
                KernelInst::FenceMbarrierInitReleaseCluster => {
                    let clk = pre.vclock[t][t] + 1;
                    post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        barrier_released: next_barrier_released(pre, t),
                        barrier_release_clock: next_barrier_release_clock(pre, t, clk),
                        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                        ..pre
                    })
                },
                KernelInst::FenceProxyAsyncSharedCta => {
                    let clk = pre.vclock[t][t] + 1;
                    post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        smem_last_write: spec_fence_next_last_write(pre, t, clk),
                        smem_unpublished_generic: spec_fence_next_unpub(pre, t),
                        barrier_released: next_barrier_released(pre, t),
                        barrier_release_clock: next_barrier_release_clock(pre, t, clk),
                        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                        ..pre
                    })
                },
                KernelInst::MbarrierInit { target, expected_arrivals } => match resolve_mbar_target(
                    l,
                    place,
                    th,
                    target,
                ) {
                    Some(addr) => 0 < expected_arrivals <= 1048575 && (forall|mb: int| #[trigger]
                        pre.barriers.dom().contains(mb) ==> !spans_overlap(mb, 8, addr, 8)) && (
                    forall|a: int|
                        addr <= a < addr + 8 ==> !(#[trigger] pre.smem.dom().contains(a)))
                        && smem_free_of_pending_loads(pre.pending_loads, addr, 8)
                        && smem_free_of_unread_stores(pre.pending_stores, addr, 8)
                        && smem_free_of_pending_wgmma(pre.pending_wgmmas, addr, 8) && post == (
                    CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        barriers: pre.barriers.insert(
                            addr,
                            phase::start(addr, expected_arrivals as nat),
                        ),
                        barrier_init_owner: pre.barrier_init_owner.insert(addr, t as nat),
                        barrier_released: pre.barrier_released.insert(addr, false),
                        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                        ..pre
                    }),
                    None => false,
                },
                KernelInst::MbarrierArrive { target } => match resolve_mbar_target(
                    l,
                    place,
                    th,
                    target,
                ) {
                    Some(addr) if barrier_visible_to(pre, t, addr) => {
                        let epoch = pre.barriers[addr].generation;
                        let key = (addr, epoch);
                        let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                            pre.barrier_phase_vclock[key]
                        } else {
                            Seq::new(n, |_: int| 0nat)
                        };
                        let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                            pre.barrier_phase_tma[key]
                        } else {
                            Map::empty()
                        };
                        match phase::change(pre.barriers[addr], phase::Change::Arrive(0)) {
                            Some(next_b) => post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                barriers: pre.barriers.insert(addr, next_b),
                                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                                    key,
                                    vclock_max_two(prev_pvc, pre.vclock[t]),
                                ),
                                barrier_phase_tma: pre.barrier_phase_tma.insert(
                                    key,
                                    map_max_nat(prev_pacq, pre.tma_acquired[t]),
                                ),
                                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            }),
                            None => false,
                        }
                    },
                    _ => false,
                },
                KernelInst::MbarrierArriveExpectTx {
                    target,
                    tx_bytes,
                } => match resolve_mbar_target(l, place, th, target) {
                    Some(addr) if barrier_visible_to(pre, t, addr) && tx_bytes <= 1048575 => {
                        let epoch = pre.barriers[addr].generation;
                        let key = (addr, epoch);
                        let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                            pre.barrier_phase_vclock[key]
                        } else {
                            Seq::new(n, |_: int| 0nat)
                        };
                        let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                            pre.barrier_phase_tma[key]
                        } else {
                            Map::empty()
                        };
                        match phase::change(pre.barriers[addr], phase::Change::Arrive(tx_bytes)) {
                            Some(next_b) => post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                barriers: pre.barriers.insert(addr, next_b),
                                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                                    key,
                                    vclock_max_two(prev_pvc, pre.vclock[t]),
                                ),
                                barrier_phase_tma: pre.barrier_phase_tma.insert(
                                    key,
                                    map_max_nat(prev_pacq, pre.tma_acquired[t]),
                                ),
                                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            }),
                            None => false,
                        }
                    },
                    _ => false,
                },
                KernelInst::MbarrierWaitParity { target, parity, pred } => match (
                    resolve_mbar_target(l, place, th, target),
                    grouped::barrier::transaction::resolve_parity(th, parity),
                ) {
                    (Some(addr), Some(bit)) if barrier_visible_to(pre, t, addr) && pred.id
                        < th.p.len() => {
                        let b = pre.barriers[addr];
                        let cursor = if pre.consumer_cursor[t].dom().contains(addr) {
                            pre.consumer_cursor[t][addr]
                        } else {
                            0nat
                        };
                        let init_empty_poll = cursor == 0 && b.generation == 0 && bit == 1;
                        (init_empty_poll || phase::waiting_for(b, cursor, bit)) && (post
                            == mbar_wait_post(
                            pre,
                            t,
                            th,
                            pred,
                            addr,
                            b,
                            cursor,
                            init_empty_poll,
                            inst,
                            false,
                        ) || (phase::parity_passes(b, bit) && post == mbar_wait_post(
                            pre,
                            t,
                            th,
                            pred,
                            addr,
                            b,
                            cursor,
                            init_empty_poll,
                            inst,
                            true,
                        )))
                    },
                    _ => false,
                },
                KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => {
                    &&& map_id < l.tensor_maps@.len()
                    &&& match (
                        spec_current_rd(th, desc_rd),
                        spec_current_r(th, dst_smem),
                        resolve_mbar_target(l, place, th, mbar),
                    ) {
                        (Ok(desc_addr), Ok(smem_addr), Some(mbar_addr)) => {
                            let m = l.tensor_maps@[map_id as int];
                            let d = buffer_dtype_at(s, m.buf_id as int);
                            let sh = buffer_shape(s, inp, m.buf_id as int);
                            let bytes = tma_box_bytes(d, m.box_dims@, m.elem_strides@);
                            let cvals = Seq::new(
                                coords@.len(),
                                |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0),
                            );
                            &&& tma_param_holds_map(l, ctx, map_id, desc_addr)
                            &&& readable_buffer(s, m.buf_id as int)
                            &&& (forall|k: int|
                                0 <= k < coords@.len() ==> spec_current_r(
                                    th,
                                    #[trigger] coords@[k],
                                ) is Ok)
                            &&& (!m.oob_zero ==> tma_box_in_bounds(
                                sh,
                                cvals,
                                m.box_dims@,
                                m.elem_strides@,
                            ))
                            &&& smem_span_bound(l, place, smem_addr, bytes)
                            &&& smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
                            &&& smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes)
                            &&& smem_free_of_unread_stores(pre.pending_stores, smem_addr, bytes)
                            &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, smem_addr, bytes)
                            &&& (forall|a: int|
                                smem_addr <= a < smem_addr + bytes
                                    ==> #[trigger] smem_byte_writable(
                                    pre.vclock[t],
                                    pre.tma_acquired[t],
                                    pre,
                                    a,
                                    true,
                                ))
                            &&& barrier_visible_to(pre, t, mbar_addr)
                            &&& post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                pending_loads: pre.pending_loads.push(
                                    PendingTmaLoad {
                                        issuer: t as nat,
                                        issue_pc: th.pc,
                                        map_id,
                                        smem_addr,
                                        total_bytes: bytes,
                                        remaining_bytes: bytes,
                                        mbar_addr,
                                        generation: pre.barriers[mbar_addr].generation,
                                        coords: cvals,
                                    },
                                ),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            })
                        },
                        _ => false,
                    }
                },
                KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => {
                    &&& map_id < l.tensor_maps@.len()
                    &&& match (spec_current_rd(th, desc_rd), spec_current_r(th, src_smem)) {
                        (Ok(desc_addr), Ok(smem_addr)) => {
                            let m = l.tensor_maps@[map_id as int];
                            let d = buffer_dtype_at(s, m.buf_id as int);
                            let w = element::width(d);
                            let sh = buffer_shape(s, inp, m.buf_id as int);
                            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
                            let bytes = tma_box_bytes(d, m.box_dims@, m.elem_strides@);
                            let cvals = Seq::new(
                                coords@.len(),
                                |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0),
                            );
                            &&& tma_param_holds_map(l, ctx, map_id, desc_addr)
                            &&& (forall|k: int|
                                0 <= k < coords@.len() ==> spec_current_r(
                                    th,
                                    #[trigger] coords@[k],
                                ) is Ok)
                            &&& tma_box_in_bounds(sh, cvals, m.box_dims@, m.elem_strides@)
                            &&& (forall|idx: int|
                                0 <= idx < elems ==> !protected_location(
                                    s,
                                    m.buf_id as int,
                                    #[trigger] tma_global_pos(
                                        m.box_dims@,
                                        m.elem_strides@,
                                        cvals,
                                        idx,
                                    ),
                                ))
                            &&& smem_span_bound(l, place, smem_addr, bytes)
                            &&& smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
                            &&& smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes)
                            &&& (forall|a: int|
                                smem_addr <= a < smem_addr + bytes
                                    ==> #[trigger] smem_byte_readable(
                                    pre.vclock[t],
                                    pre.tma_acquired[t],
                                    pre,
                                    a,
                                    true,
                                ))
                            &&& (forall|k: int|
                                0 <= k < elems ==> {
                                    let phys = #[trigger] tma_swizzle_addr(
                                        smem_addr + k * (w as int),
                                        m.swizzle,
                                    );
                                    smem_addr <= phys && phys + w <= smem_addr + bytes
                                        && smem_ideal_typed(d, pre.smem_ideal, phys) is Some
                                })
                            &&& post == (CtaState {
                                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                                pending_stores: pre.pending_stores.push(
                                    PendingTmaStore {
                                        issuer: t as nat,
                                        issue_pc: th.pc,
                                        map_id,
                                        smem_addr,
                                        total_bytes: bytes,
                                        coords: cvals,
                                        group_id: None,
                                        smem_read_done: false,
                                        snapshot_bytes: Seq::empty(),
                                        snapshot_ideals: Seq::empty(),
                                    },
                                ),
                                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
                                ..pre
                            })
                        },
                        _ => false,
                    }
                },
                KernelInst::BulkCommitGroup => {
                    let gid = spec_thread_bulk_group(pre.next_bulk_group, t as nat);
                    post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        pending_stores: spec_bulk_commit_stores(pre.pending_stores, t as nat, gid),
                        next_bulk_group: pre.next_bulk_group.insert(t as nat, gid + 1),
                        ..pre
                    })
                },
                KernelInst::BulkWaitGroup { max_pending, read_only } => {
                    max_pending <= 7 && bulk_wait_ready(
                        pre.pending_stores,
                        t as nat,
                        spec_thread_bulk_group(pre.next_bulk_group, t as nat),
                        max_pending,
                        read_only,
                    ) && post == (CtaState {
                        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                        ..pre
                    })
                },
                _ => false,
            },
            _ => false,
        })
    }
}

/// One valid architectural transition of `CtaState` fetching actual lines of
/// `kernel_lines(p)` or servicing an in-flight asynchronous TMA transfer.
#[verifier::opaque]
pub open spec fn cta_step(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
) -> bool {
    let n = contexts.len();
    &&& cta_state_shapes(pre, n)
    &&& cta_state_shapes(post, n)
    &&& (
    // (a) Single-thread instruction (`spec_step`, `SmemBase`, `LoadParamTensorMap`,
    //     `CvtRnBf16x2F32`, fences, `mbarrier`, TMA issue/commit/wait)
    (exists|t: int|
        0 <= t < n && #[trigger] cta_step_single_thread(
            s,
            l,
            inp,
            place,
            lines,
            contexts,
            pre,
            post,
            t,
        ))
    // (b) CTA barrier rendezvous (`BarSync`) requiring unanimous CTA participation
    //     and matching controlling-branch history
     || (exists|pc: nat|
        pc < lines.len() && (#[trigger] lines[pc as int]) == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) && (forall|t: int|
            0 <= t < n ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0])
            && {
            let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
            let merged_acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
            post == (CtaState {
                threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
                vclock: Seq::new(n, |t: int| vclock_tick(merged_vc, t)),
                tma_acquired: Seq::new(n, |_: int| merged_acq),
                bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
                ..pre
            })
        })
    // (c) Asynchronous TMA G2S byte-credit service chunk (arbitrary positive split)
     || (exists|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            s,
            l,
            inp,
            contexts,
            pre,
            post,
            idx,
            chunk,
            reads,
        ))
    // (d) Asynchronous TMA S2G Phase 1 shared-memory snapshot
     || (exists|idx: int, snap_b: Seq<Seq<int>>, snap_i: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(
            s,
            l,
            pre,
            post,
            idx,
            snap_b,
            snap_i,
        ))
    // (e) Asynchronous TMA S2G Phase 2 committed store retirement to global memory
     || (exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            s,
            l,
            inp,
            contexts,
            pre,
            post,
            idx,
            written,
        ))
    // (f) Full-warp collectives (`ShflSyncBflyF32`, `LdMatrixX4B16`, `StMatrixX4B16`, `MmaSyncBf16M16N8K16`)
     || (exists|g: int, pc: nat| #[trigger]
        cta_step_warp(
            l,
            svc,
            c,
            place,
            lines,
            contexts,
            pre,
            post,
            g,
            pc,
        ))
    // (g) Warpgroup collectives (`Wgmma*`, `SetMaxNReg`)
     || (exists|g: int, pc: nat| #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, g, pc)))
}

/// Any finite reachable execution prefix of one CTA starting from `cta_initial`.
#[verifier::opaque]
pub open spec fn cta_prefix(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    states: Seq<CtaState>,
) -> bool {
    let lines = super::kernel_lines(p);
    let place = (svc.placements)(c);
    &&& states.len() >= 1
    &&& states[0] == cta_initial(p, mem, contexts.len())
    &&& forall|k: int|
        0 <= k && k + 1 < states.len() ==> cta_step(
            s,
            l,
            inp,
            svc,
            c,
            place,
            lines,
            contexts,
            #[trigger] states[k],
            states[k + 1],
        )
}

/// Safety obligation at every reachable state of every reachable prefix:
/// every poised non-waiting thread, converged warp collective, converged
/// warpgroup collective, and converged `BarSync` must be free of faults,
/// races, visibility errors, register/smem hazards, and branch divergence.
#[verifier::opaque]
pub open spec fn cta_state_safe(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    st: CtaState,
) -> bool {
    let n = contexts.len();
    &&& cta_state_shapes(st, n)
    &&& (forall|t: int|
        0 <= t < n ==> {
            let th = #[trigger] st.threads[t];
            &&& th.pc < lines.len()
            &&& spec_state_well_formed(th)
            &&& match lines[th.pc as int] {
                FlatPtxLine::Ret => true,
                line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                    line,
                    CollectiveScope::Warp,
                ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => {
                    max_pending <= 7
                },
                _ => exists|next: CtaState| #[trigger]
                    cta_step_single_thread(s, l, inp, place, lines, contexts, st, next, t),
            }
        })
    &&& (forall|g: int|
        0 <= g && 32 * g + 32 <= n ==> {
            let pc = (#[trigger] st.threads[32 * g]).pc;
            (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
                lane: int,
            |
                0 <= lane < 32 ==> (#[trigger] st.threads[32 * g + lane]).pc == pc)) ==> exists|
                next: CtaState,
            | #[trigger]
                cta_step_warp(l, svc, c, place, lines, contexts, st, next, g, pc)
        })
    &&& (forall|g: int|
        0 <= g && 128 * g + 128 <= n ==> {
            let pc = (#[trigger] st.threads[128 * g]).pc;
            (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (
            forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[128 * g + t]).pc == pc)) ==> ((
            exists|next: CtaState| #[trigger]
                cta_step_warpgroup(l, svc, c, place, lines, st, next, g, pc))
                || spec_setmaxnreg_inc_wait_safe(l, lines, st, n, g, pc))
        })
    &&& (n > 0 ==> {
        let pc = st.threads[0].pc;
        (pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            && (forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).pc == pc)) ==> forall|
            t: int,
        |
            0 <= t < n ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                && st.block_branch_history[t] == st.block_branch_history[0]
    })
}

pub open spec fn cta_members(l: &CoreLaunch, contexts: Seq<ThreadContext>, c: int) -> Seq<
    ThreadContext,
> {
    let b = block_threads(l) as int;
    contexts.subrange(c * b, c * b + b)
}

pub open spec fn cta_family_traces(
    l: &CoreLaunch,
    inp: &InputState,
    cta_runs: Seq<Seq<CtaState>>,
) -> Seq<Seq<MemoryEvent>> {
    let b = block_threads(l) as int;
    Seq::new(
        super::general_contract::grid_threads(l, inp),
        |t: int| cta_runs[t / b].last().events[t % b],
    )
}

pub open spec fn cta_global_ideal_unique(cta_runs: Seq<Seq<CtaState>>) -> bool {
    forall|c1: int, c2: int, a: int|
        #![trigger cta_runs[c1].last().global_ideal.dom().contains(a), cta_runs[c2].last().global_ideal.dom().contains(a)]
        0 <= c1 < cta_runs.len() && 0 <= c2 < cta_runs.len() && c1 != c2 ==> !(
        cta_runs[c1].last().global_ideal.dom().contains(a)
            && cta_runs[c2].last().global_ideal.dom().contains(a))
}

pub open spec fn merged_cta_global_ideal(cta_runs: Seq<Seq<CtaState>>) -> Map<int, Cut>
    decreases cta_runs.len(),
{
    if cta_runs.len() == 0 {
        Map::empty()
    } else {
        merged_cta_global_ideal(cta_runs.drop_last()).union_prefer_right(
            cta_runs.last().last().global_ideal,
        )
    }
}

/// One family of reachable terminal CTA traces across every CTA in the grid.
#[verifier::opaque]
pub open spec fn cta_terminal_family(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    svc: AsyncService,
    cta_runs: Seq<Seq<CtaState>>,
) -> bool {
    let lines = super::kernel_lines(p);
    let ctas = super::general_contract::grid_ctas(l, inp);
    &&& contexts.len() == super::general_contract::grid_threads(l, inp) > 0
    &&& block_threads(l) % 32 == 0
    &&& cta_runs.len() == ctas
    &&& forall|c: int|
        0 <= c < ctas ==> {
            let run = #[trigger] cta_runs[c];
            &&& cta_prefix(s, p, l, inp, svc, c, cta_members(l, contexts, c), mem, run)
            &&& cta_terminal(lines, run.last())
        }
}

/// One finite CTA execution continuation from `start` reaching a terminal state.
pub open spec fn cta_extension(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    start: CtaState,
    ext: Seq<CtaState>,
) -> bool {
    &&& ext.len() >= 1
    &&& ext[0] == start
    &&& cta_terminal(lines, ext.last())
    &&& forall|k: int|
        0 <= k && k + 1 < ext.len() ==> cta_step(
            s,
            l,
            inp,
            svc,
            c,
            place,
            lines,
            members,
            #[trigger] ext[k],
            ext[k + 1],
        )
}

/// Universal CTA execution obligation under one configured `AsyncService`:
/// (1) every reachable prefix is safe and admits a finite terminal continuation
///     (ruling out races, hazards, divergence, deadlocks, and vacuity);
/// (2) every reachable terminal CTA family is conflict-free, within permitted
///     accesses, covers all outputs, and satisfies exact/tolerance obligations
///     for every valid global memory completion.
#[verifier::opaque]
pub open spec fn cta_service_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    svc: AsyncService,
) -> bool {
    let lines = super::kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ctas = super::general_contract::grid_ctas(l, inp);
    &&& contexts.len() == super::general_contract::grid_threads(l, inp) > 0
    &&& block_threads(l) % 32 == 0
    &&& forall|c: int, run: Seq<CtaState>|
        0 <= c < ctas && #[trigger] cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, contexts, c),
            mem,
            run,
        ) ==> {
            let place = (svc.placements)(c);
            let members = cta_members(l, contexts, c);
            &&& cta_state_safe(s, l, inp, svc, c, place, lines, members, run.last())
            &&& exists|ext: Seq<CtaState>| #[trigger]
                cta_extension(s, l, inp, svc, c, place, lines, members, run.last(), ext)
        }
    &&& forall|cta_runs: Seq<Seq<CtaState>>| #[trigger]
        cta_terminal_family(s, p, l, inp, contexts, mem, svc, cta_runs) ==> {
            let traces = cta_family_traces(l, inp, cta_runs);
            let words = merged_cta_global_ideal(cta_runs);
            &&& conflict_free(traces)
            &&& grid_event_data(traces)
            &&& cta_global_ideal_unique(cta_runs)
            &&& (forall|t: int|
                0 <= t < traces.len() ==> accesses_allowed(
                    s,
                    inp,
                    contexts[t],
                    #[trigger] traces[t],
                ))
            &&& store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& (forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, traces) ==> {
                    &&& super::general_contract::ideal_image_matches(
                        s,
                        inp,
                        contexts[0],
                        ThreadState { mem: after, ..init },
                        ideal::IdealValues { words, ..ideal::empty_ideal() },
                    )
                    &&& run_obligations(
                        s,
                        inp,
                        &observation(s, inp, contexts[0], after, traces, Storage::F32),
                    )
                })
        }
}

/// Execution obligation for one binding and joint scalar-choice stream on a
/// generalized launch. Dispatches cleanly by the static program features present.
#[verifier::opaque]
pub open spec fn execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    let lines = super::kernel_lines(p);
    if has_tma_or_mbar_site(lines) || super::needs_cta(lines) || (super::has_joint_site(lines) && (
    l.block[1] > 1 || l.block[2] > 1)) {
        forall|svc: AsyncService| #[trigger]
            async_service_configured(l, inp, svc) ==> cta_service_execution(
                s,
                p,
                l,
                inp,
                contexts,
                mem,
                svc,
            )
    } else if contexts.len() > 1 && super::has_joint_site(lines) {
        exists|
            ns: Seq<nat>,
            after: Map<int, int>,
            ends: Seq<rounds::WarpState>,
            words: Map<int, Cut>,
        | #[trigger]
            warp_completed(s, p, inp, contexts, mem, ns, after, ends, words)
    } else {
        exists|ns: Seq<nat>, after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after)
    }
}

/// Summary of a completed generalized execution exposing its global traces and
/// completed memory image for `grid::lemma_observation`.
#[verifier::opaque]
pub open spec fn observed(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    exists|events: Seq<Seq<MemoryEvent>>|
        {
            &&& #[trigger] grid_completion(mem, after, events)
            &&& accesses_allowed(s, inp, base, grid_events(events))
            &&& store_coverage(s, inp, base, grid_events(events))
            &&& run_obligations(s, inp, &observation(s, inp, base, after, events, Storage::F32))
            &&& (p.body@.len() == 0 ==> events.len() == ns.len() && forall|t: int|
                0 <= t < events.len() ==> (#[trigger] events[t]).len() == 0)
        }
}

/// Top-level generalized satisfaction relation covering domain-bounded symbolic
/// dimensions/scalars, dynamic shared memory, and TMA/`mbarrier` tensor maps.
pub open spec fn kernel_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    &&& spec_valid(s)
    &&& abi_valid(s, p, l)
    &&& program_valid(p, l)
    &&& block_register_budget(p, l)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> super::general_contract::grid_geometry(s, l, &inp)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
            super::general_contract::binding(s, l, &inp, base, mem)
    &&& forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        super::general_contract::binding(s, l, &inp, base, mem) ==> execution(
            s,
            p,
            l,
            &inp,
            #[trigger] super::general_contract::grid_contexts(l, &inp, base, choices),
            mem,
        )
}

/// Blocking safety condition for `SetMaxNReg { is_inc: true }` in `cta_state_safe` when
/// another warpgroup has not yet released registers; deadlock freedom remains enforced by
/// `cta_extension` / `cta_step_warpgroup`.
#[verifier::opaque]
pub open spec fn spec_setmaxnreg_inc_wait_safe(
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    st: CtaState,
    n: nat,
    g: int,
    pc: nat,
) -> bool {
    match lines[pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc: true } } => {
            &&& l.target_arch.spec_supports_setmaxnreg()
            &&& n % 128 == 0
            &&& 24 <= regs <= 256 && regs % 8 == 0
            &&& l.maxnreg is Some
            &&& !st.wg_reg_cap.dom().contains(g as nat)
            &&& {
                let base = l.maxnreg->Some_0 as nat;
                &&& 24 <= base <= 256 && base % 8 == 0
                &&& regs as nat >= spec_wg_regs(st.wg_reg_cap, g as nat, base)
            }
            &&& (forall|t: int|
                0 <= t < 128 ==> (#[trigger] st.wg_branch_history[128 * g + t])
                    == st.wg_branch_history[128 * g])
        },
        _ => false,
    }
}

} // verus!
