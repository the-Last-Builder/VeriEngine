//! Isolated TMA & barrier single-step / service extractors and `tc_pending_rem`
//! arithmetic helpers (ZERO `TcCtaCtx` or `tc_inv_*` in scope).
use super::cta_exec_ctrl::*;
use super::cta_inv_base::tc_pending_rem;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;
use vstd::set_lib::set_int_range;

verus! {

/// `tc_pending_rem` across `Seq::push`.
pub proof fn lemma_pending_rem_push(loads: Seq<PendingTmaLoad>, ld: PendingTmaLoad, mb: int)
    ensures
        tc_pending_rem(loads.push(ld), mb)
            == tc_pending_rem(loads, mb) + (if ld.mbar_addr == mb { ld.remaining_bytes } else { 0nat }),
{
    let pushed = loads.push(ld);
    assert(pushed.len() == loads.len() + 1 && pushed.last() == ld && pushed.drop_last() =~= loads);
}

/// If no pending load targets `mb`, `tc_pending_rem(loads, mb) == 0`.
pub proof fn lemma_pending_rem_zero_no_mb(loads: Seq<PendingTmaLoad>, mb: int)
    requires
        forall|i: int| 0 <= i < loads.len() ==> (#[trigger] loads[i]).mbar_addr != mb,
    ensures
        tc_pending_rem(loads, mb) == 0,
    decreases loads.len(),
{
    if loads.len() > 0 {
        let dl = loads.drop_last();
        assert(loads.last() == loads[loads.len() - 1]);
        assert forall|i: int| 0 <= i < dl.len() implies (#[trigger] dl[i]).mbar_addr != mb by {
            assert(dl[i] == loads[i]);
        }
        lemma_pending_rem_zero_no_mb(dl, mb);
    }
}

/// Any pending load targeting `mb` lower-bounds `tc_pending_rem(loads, mb)`.
pub proof fn lemma_pending_rem_pos_of_elem(loads: Seq<PendingTmaLoad>, idx: int, mb: int)
    requires
        0 <= idx < loads.len(),
        loads[idx].mbar_addr == mb,
    ensures
        tc_pending_rem(loads, mb) >= loads[idx].remaining_bytes,
    decreases loads.len(),
{
    if idx < loads.len() - 1 {
        let dl = loads.drop_last();
        assert(dl[idx] == loads[idx]);
        lemma_pending_rem_pos_of_elem(dl, idx, mb);
    } else {
        assert(loads.last() == loads[idx]);
    }
}

/// `tc_pending_rem` across a partial `remaining_bytes` update at `idx`.
pub proof fn lemma_pending_rem_update(loads: Seq<PendingTmaLoad>, idx: int, rem: nat, mb: int)
    requires
        0 <= idx < loads.len(),
        rem <= loads[idx].remaining_bytes,
    ensures
        ({
            let ld = loads[idx];
            let delta = if ld.mbar_addr == mb { (ld.remaining_bytes - rem) as nat } else { 0nat };
            let next = loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld });
            tc_pending_rem(loads, mb) >= delta && tc_pending_rem(next, mb) + delta == tc_pending_rem(loads, mb)
        }),
    decreases loads.len(),
{
    let ld = loads[idx];
    let next = loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld });
    if idx == loads.len() - 1 {
        assert(loads.last() == ld && next.last() == PendingTmaLoad { remaining_bytes: rem, ..ld });
        assert(next.drop_last() =~= loads.drop_last());
    } else {
        let dl = loads.drop_last();
        assert(dl[idx] == ld && next.last() == loads.last());
        assert(next.drop_last() =~= dl.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld }));
        lemma_pending_rem_update(dl, idx, rem, mb);
    }
}

/// `tc_pending_rem` across `Seq::remove(idx)` on load completion.
pub proof fn lemma_pending_rem_remove(loads: Seq<PendingTmaLoad>, idx: int, mb: int)
    requires
        0 <= idx < loads.len(),
    ensures
        ({
            let ld = loads[idx];
            let delta = if ld.mbar_addr == mb { ld.remaining_bytes } else { 0nat };
            tc_pending_rem(loads, mb) >= delta
                && tc_pending_rem(loads.remove(idx), mb) + delta == tc_pending_rem(loads, mb)
        }),
    decreases loads.len(),
{
    let ld = loads[idx];
    let rem_seq = loads.remove(idx);
    if idx == loads.len() - 1 {
        assert(loads.last() == ld && rem_seq =~= loads.drop_last());
    } else {
        let dl = loads.drop_last();
        assert(dl[idx] == ld && rem_seq.len() == loads.len() - 1 && rem_seq.last() == loads.last());
        assert(rem_seq.drop_last() =~= dl.remove(idx));
        lemma_pending_rem_remove(dl, idx, mb);
    }
}

/// Step & uniqueness for `KernelInst::TmaLoadG2S` on thread `t`.
pub proof fn lemma_exec_tma_load_g2s(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    ld: PendingTmaLoad,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => {
                &&& map_id == ld.map_id && map_id < env.l.tensor_maps@.len()
                &&& ld.issuer == t as nat && ld.issue_pc == pre.threads[t].pc
                &&& spec_current_rd(pre.threads[t], desc_rd) is Ok
                &&& tma_param_holds_map(&env.l, env.contexts[t], map_id, spec_current_rd(pre.threads[t], desc_rd)->Ok_0)
                &&& spec_current_r(pre.threads[t], dst_smem) == Ok(ld.smem_addr)
                &&& resolve_mbar_target(&env.l, env.place, pre.threads[t], mbar) == Some(ld.mbar_addr)
                &&& barrier_visible_to(pre, t, ld.mbar_addr)
                &&& ld.generation == pre.barriers[ld.mbar_addr].generation
                &&& {
                    let m = env.l.tensor_maps@[map_id as int];
                    let d = buffer_dtype_at(&env.s, m.buf_id as int);
                    let sh = buffer_shape(&env.s, &env.inp, m.buf_id as int);
                    let bytes = tma_box_bytes(d, m.box_dims@, m.elem_strides@);
                    &&& ld.total_bytes == bytes && ld.remaining_bytes == bytes
                    &&& readable_buffer(&env.s, m.buf_id as int)
                    &&& coords@.len() == ld.coords.len()
                    &&& (forall|k: int| 0 <= k < coords@.len() ==> spec_current_r(pre.threads[t], #[trigger] coords@[k]) is Ok
                        && tma_signed_coord(spec_current_r(pre.threads[t], coords@[k])->Ok_0) == ld.coords[k])
                    &&& (!m.oob_zero ==> tma_box_in_bounds(sh, ld.coords, m.box_dims@, m.elem_strides@))
                    &&& smem_span_bound(&env.l, env.place, ld.smem_addr, bytes)
                    &&& ld.smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
                    &&& smem_free_of_pending_loads(pre.pending_loads, ld.smem_addr, bytes)
                    &&& smem_free_of_unread_stores(pre.pending_stores, ld.smem_addr, bytes)
                    &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, ld.smem_addr, bytes)
                    &&& (forall|a: int| ld.smem_addr <= a < ld.smem_addr + bytes ==>
                        #[trigger] smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, true))
                }
            },
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        post == (CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
            pending_loads: pre.pending_loads.push(ld),
            wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
            ..pre
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let coords = inst->TmaLoadG2S_coords;
    let cvals = Seq::new(coords@.len(), |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0));
    assert(cvals =~= ld.coords);
    CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        pending_loads: pre.pending_loads.push(ld),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    }
}

/// Step & uniqueness for `KernelInst::MbarrierArriveExpectTx` on thread `t`.
pub proof fn lemma_exec_mbar_expect_tx(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    addr: int,
    tx_bytes: u32,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::MbarrierArriveExpectTx { target, tx_bytes: tb } =>
                tb == tx_bytes && tb <= 1048575 && resolve_mbar_target(&env.l, env.place, pre.threads[t], target) == Some(addr),
            _ => false,
        },
        barrier_visible_to(pre, t, addr),
        phase::change(pre.barriers[addr], phase::Change::Arrive(tx_bytes)) is Some,
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        ({
            let n = env.contexts.len();
            let epoch = pre.barriers[addr].generation;
            let key = (addr, epoch);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) { pre.barrier_phase_vclock[key] } else { Seq::new(n, |_: int| 0nat) };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) { pre.barrier_phase_tma[key] } else { Map::empty() };
            let next_b = phase::change(pre.barriers[addr], phase::Change::Arrive(tx_bytes))->Some_0;
            post == (CtaState {
                threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
                barriers: pre.barriers.insert(addr, next_b),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(key, vclock_max_two(prev_pvc, pre.vclock[t])),
                barrier_phase_tma: pre.barrier_phase_tma.insert(key, map_max_nat(prev_pacq, pre.tma_acquired[t])),
                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
                ..pre
            })
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let n = env.contexts.len();
    let inst = env.lines[th.pc as int]->Inst_inst;
    let epoch = pre.barriers[addr].generation;
    let key = (addr, epoch);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) { pre.barrier_phase_vclock[key] } else { Seq::new(n, |_: int| 0nat) };
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) { pre.barrier_phase_tma[key] } else { Map::empty() };
    let next_b = phase::change(pre.barriers[addr], phase::Change::Arrive(tx_bytes))->Some_0;
    CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(addr, next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(key, vclock_max_two(prev_pvc, pre.vclock[t])),
        barrier_phase_tma: pre.barrier_phase_tma.insert(key, map_max_nat(prev_pacq, pre.tma_acquired[t])),
        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    }
}

/// Step existence & 2-case characterization for `KernelInst::MbarrierWaitParity`.
pub proof fn lemma_exec_mbar_wait(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    addr: int,
    bit: int,
) -> (out: (CtaState, CtaState))
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::MbarrierWaitParity { target, parity, pred } =>
                resolve_mbar_target(&env.l, env.place, pre.threads[t], target) == Some(addr)
                && transaction::resolve_parity(pre.threads[t], parity) == Some(bit)
                && (pred.id as int) < pre.threads[t].p.len(),
            _ => false,
        },
        barrier_visible_to(pre, t, addr),
        ({
            let b = pre.barriers[addr];
            let cursor = if pre.consumer_cursor[t].dom().contains(addr) { pre.consumer_cursor[t][addr] } else { 0nat };
            (cursor == 0 && b.generation == 0 && bit == 1) || phase::waiting_for(b, cursor, bit)
        }),
    ensures
        ({
            let th = pre.threads[t];
            let inst = env.lines[th.pc as int]->Inst_inst;
            let pred = inst->MbarrierWaitParity_pred;
            let b = pre.barriers[addr];
            let cursor = if pre.consumer_cursor[t].dom().contains(addr) { pre.consumer_cursor[t][addr] } else { 0nat };
            let init_empty = cursor == 0 && b.generation == 0 && bit == 1;
            &&& out.0 == mbar_wait_post(pre, t, th, pred, addr, b, cursor, init_empty, inst, false)
            &&& out.1 == mbar_wait_post(pre, t, th, pred, addr, b, cursor, init_empty, inst, true)
            &&& env.step_single(pre, out.0, t)
            &&& (phase::parity_passes(b, bit) ==> env.step_single(pre, out.1, t))
            &&& (forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==>
                p2 == out.0 || (phase::parity_passes(b, bit) && p2 == out.1))
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let pred = inst->MbarrierWaitParity_pred;
    let b = pre.barriers[addr];
    let cursor = if pre.consumer_cursor[t].dom().contains(addr) { pre.consumer_cursor[t][addr] } else { 0nat };
    let init_empty = cursor == 0 && b.generation == 0 && bit == 1;
    (
        mbar_wait_post(pre, t, th, pred, addr, b, cursor, init_empty, inst, false),
        mbar_wait_post(pre, t, th, pred, addr, b, cursor, init_empty, inst, true),
    )
}

/// Raw post-state extractor for `cta_step_tma_service` (isolated from `tc_inv_*`).
pub proof fn lemma_exec_tma_service_raw(
    env: CtaStepEnv,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_service(&env.s, &env.l, &env.inp, env.contexts, pre, post, idx, chunk, reads),
    ensures
        0 <= idx < pre.pending_loads.len(),
        ({
            let ld = pre.pending_loads[idx];
            let m = env.l.tensor_maps@[ld.map_id as int];
            let b = m.buf_id;
            let d = buffer_dtype_at(&env.s, b as int);
            let w = element::width(d);
            let sh = buffer_shape(&env.s, &env.inp, b as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let src_mem = pre.threads[ld.issuer as int].mem;
            let ctx = env.contexts[ld.issuer as int];
            let rem = (ld.remaining_bytes - chunk as nat) as nat;
            let next_b = phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk))->Some_0;
            let next_loads = if rem == 0 {
                pre.pending_loads.remove(idx)
            } else {
                pre.pending_loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld })
            };
            &&& 0 < chunk <= ld.remaining_bytes
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
            &&& (rem > 0 ==> reads.len() == 0 && post == (CtaState {
                barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                pending_loads: next_loads,
                ..pre
            }))
            &&& (rem == 0 ==> {
                let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
                &&& post == (CtaState {
                    events: pre.events.update(ld.issuer as int, pre.events[ld.issuer as int] + reads),
                    smem: post.smem,
                    smem_ideal: post.smem_ideal,
                    smem_last_write: Map::new(pre.smem_last_write.dom().difference(span), |a: int| pre.smem_last_write[a]),
                    smem_last_reads: Map::new(pre.smem_last_reads.dom().difference(span), |a: int| pre.smem_last_reads[a]),
                    smem_tma_sync: Map::new(pre.smem_tma_sync.dom().union(span),
                        |a: int| if span.contains(a) { (ld.mbar_addr, ld.generation) } else { pre.smem_tma_sync[a] }),
                    smem_unpublished_generic: Map::new(pre.smem_unpublished_generic.dom().difference(span),
                        |a: int| pre.smem_unpublished_generic[a]),
                    barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                    pending_loads: next_loads,
                    ..pre
                })
                &&& (forall|a: int| !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==>
                    (#[trigger] post.smem.get(a)) == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a))
                &&& (forall|ei: int| 0 <= ei < elems ==> {
                    let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                    let phys = tma_swizzle_addr(ld.smem_addr + ei * (w as int), m.swizzle);
                    &&& ld.smem_addr <= phys && phys + w <= ld.smem_addr + ld.total_bytes
                    &&& if inside(sh, pos) {
                        let ga = cell_address(&env.s, &env.inp, ctx, b, pos);
                        &&& spec_bytes_initialized(src_mem, ga, w)
                        &&& (forall|a: int| phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(src_mem[ga + (a - phys)]))
                        &&& post.smem_ideal.get(phys) == Some((d, cell_ideal_value(&env.s, &env.inp, ctx, src_mem, pre.global_ideal, b, pos)))
                    } else {
                        &&& m.oob_zero
                        &&& (forall|a: int| phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(0int))
                        &&& post.smem_ideal.get(phys) == Some((d, Cut::point(0real)))
                    }
                })
                &&& (forall|ri: int| 0 <= ri < reads.len() ==> {
                    let e = #[trigger] reads[ri];
                    !e.is_write && e.bytes == Seq::new(w, |j: int| src_mem[e.addr + j])
                        && exists|ei: int| 0 <= ei < elems && inside(sh, #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei))
                            && event_at(&env.s, &env.inp, ctx, e, b, tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei))
                })
            })
        }),
{
    reveal(cta_step_tma_service);
}

} // verus!
