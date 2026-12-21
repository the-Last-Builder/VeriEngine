//! Single-thread `MbarrierWaitParity` (empty/full) and `MbarrierArrive` (empty)
//! transition lemmas preserving `ring_post_barsync_inv`.
use super::ring_state::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: for `stages >= 2`, consecutive iterations `k` and `k - 1` map to distinct slots.
pub proof fn lemma_cur_ne_prev_slot(k: nat, stgs: nat)
    requires
        k > 0,
        stgs >= 2,
    ensures
        k % stgs != ((k - 1) as nat) % stgs,
{
    let r1 = ((k - 1) as nat) % stgs;
    let q1 = ((k - 1) as nat) / stgs;
    lemma_fundamental_div_mod((k - 1) as int, stgs as int);
    lemma_mod_bound((k - 1) as int, stgs as int);
    assert((q1 as int) * (stgs as int) == (stgs as int) * (q1 as int)) by (nonlinear_arith);
    if r1 + 1 < stgs {
        assert(k as int == (q1 as int) * (stgs as int) + ((r1 + 1) as int));
        lemma_fundamental_div_mod_converse(k as int, stgs as int, q1 as int, (r1 + 1) as int);
    } else {
        assert(((q1 + 1) as int) * (stgs as int) == (q1 as int) * (stgs as int) + (stgs as int))
            by (nonlinear_arith);
        lemma_fundamental_div_mod_converse(k as int, stgs as int, (q1 + 1) as int, 0);
    }
}

/// Helper: `vclock_tick(vclock_max_two(a, b), t)` is entrywise `>= a` and `>= b`.
pub proof fn lemma_vclock_mono(a: Seq<nat>, b: Seq<nat>, t: int)
    requires
        a.len() == b.len(),
        0 <= t < a.len(),
    ensures
        vclock_max_two(a, b).len() == a.len(),
        vclock_tick(vclock_max_two(a, b), t).len() == a.len(),
        forall|u: int|
            0 <= u < a.len() ==> vclock_tick(vclock_max_two(a, b), t)[u] >= a[u] && vclock_tick(
                vclock_max_two(a, b),
                t,
            )[u] >= b[u],
{
}

/// Helper: `map_max_nat(a, b)` preserves `tma_has_acquired` from either operand.
pub proof fn lemma_tma_acq_mono(a: Map<int, nat>, b: Map<int, nat>, mb: int, ep: nat)
    requires
        tma_has_acquired(a, mb, ep) || tma_has_acquired(b, mb, ep),
    ensures
        tma_has_acquired(map_max_nat(a, b), mb, ep),
{
}

proof fn lemma_mbar_wait_cta(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    t: int,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
    addr: int,
    bit: int,
    cur: nat,
    init_empty_poll: bool,
    ready_allowed: bool,
)
    requires
        0 <= t < contexts.len(),
        cta_state_shapes(pre, contexts.len()),
        pre.threads[t].pc < lines.len(),
        lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
        }),
        pred.id < pre.threads[t].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            KernelInst::MbarrierWaitParity { target, parity, pred },
        ),
        resolve_mbar_target(l, place, pre.threads[t], target) == Some(addr),
        transaction::resolve_parity(pre.threads[t], parity) == Some(bit),
        barrier_visible_to(pre, t, addr),
        cur == (if pre.consumer_cursor[t].dom().contains(addr) {
            pre.consumer_cursor[t][addr]
        } else {
            0nat
        }),
        init_empty_poll == (cur == 0 && pre.barriers[addr].generation == 0 && bit == 1),
        init_empty_poll || phase::waiting_for(pre.barriers[addr], cur, bit),
        phase::parity_passes(pre.barriers[addr], bit) == ready_allowed,
    ensures
        ({
            let inst = KernelInst::MbarrierWaitParity { target, parity, pred };
            let th = pre.threads[t];
            let b = pre.barriers[addr];
            let post_spin = mbar_wait_post(
                pre,
                t,
                th,
                pred,
                addr,
                b,
                cur,
                init_empty_poll,
                inst,
                false,
            );
            let post_ready = mbar_wait_post(
                pre,
                t,
                th,
                pred,
                addr,
                b,
                cur,
                init_empty_poll,
                inst,
                true,
            );
            &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post_spin, t)
            &&& (ready_allowed ==> cta_step_single_thread(
                s,
                l,
                inp,
                place,
                lines,
                contexts,
                pre,
                post_ready,
                t,
            ))
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, t) ==> p2
                    == post_spin || (ready_allowed && p2 == post_ready))
        }),
{
    reveal(cta_step_single_thread);
}

proof fn lemma_mbar_arrive_cta(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    t: int,
    target: MbarTarget,
    addr: int,
    next_b: phase::Phase,
    post: CtaState,
)
    requires
        0 <= t < contexts.len(),
        cta_state_shapes(pre, contexts.len()),
        pre.threads[t].pc < lines.len(),
        lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target },
        }),
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target }),
        resolve_mbar_target(l, place, pre.threads[t], target) == Some(addr),
        barrier_visible_to(pre, t, addr),
        phase::change(pre.barriers[addr], phase::Change::Arrive(0)) == Some(next_b),
        ({
            let n = contexts.len();
            let key = (addr, pre.barriers[addr].generation);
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
            let th = pre.threads[t];
            let inst = KernelInst::MbarrierArrive { target };
            post == (CtaState {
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
            })
        }),
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, t) ==> p2 == post,
{
    reveal(cta_step_single_thread);
}

/// Pure `ring_empty_bars` preservation across producer's `MbarrierWaitParity` on `empty[s_cur]`.
proof fn lemma_ring_empty_bars_wait_preserve(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    rem_arrive: nat,
    pre: CtaState,
    post_ready: CtaState,
    init_empty_poll: bool,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        k_col < num_iters,
        ring_empty_bars(l, place, rl, num_iters, k_col, tma_active_idle(), rem_arrive, pre),
        post_ready.barrier_phase_vclock == pre.barrier_phase_vclock,
        post_ready.barrier_phase_tma == pre.barrier_phase_tma,
        ({
            let stgs = rl.stages as nat;
            let s_cur = k_col % stgs;
            let me = empty_bar_addr(l, place, rl, s_cur);
            let b = pre.barriers[me];
            &&& (init_empty_poll ==> k_col / stgs == 0)
            &&& post_ready.barriers == (if init_empty_poll {
                pre.barriers
            } else {
                pre.barriers.insert(me, phase::Phase { observed: true, ..b })
            })
        }),
    ensures
        ring_empty_bars(
            l,
            place,
            rl,
            num_iters,
            k_col,
            TmaActive { waited_empty: true, a_state: 0, b_state: 0, expect_done: false },
            rem_arrive,
            post_ready,
        ),
{
    reveal(ring_empty_bars);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let me = empty_bar_addr(l, place, rl, s_cur);
    let b = pre.barriers[me];
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    if k_col > 0 {
        lemma_cur_ne_prev_slot(k_col, stgs);
    }
    assert forall|si: nat| si < stgs implies si == s_cur
        || post_ready.barriers[#[trigger] empty_bar_addr(l, place, rl, si)]
        == pre.barriers[empty_bar_addr(l, place, rl, si)] by {
        if si != s_cur {
            lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, si, s_cur);
        }
    }
    if init_empty_poll {
        assert(slot_laps_done(k_col, stgs, s_cur) == 0);
        assert(b.observed);
    }
    assert(post_ready.barriers[me].observed);
    assert forall|si: nat, g: nat|
        #![trigger post_ready.barrier_phase_vclock.dom().contains((empty_bar_addr(l, place, rl, si), g))]
        #![trigger post_ready.barrier_phase_vclock[(empty_bar_addr(l, place, rl, si), g)]]
        #![trigger post_ready.barrier_phase_tma.dom().contains((empty_bar_addr(l, place, rl, si), g))]
        #![trigger post_ready.barrier_phase_tma[(empty_bar_addr(l, place, rl, si), g)]]
        si < stgs && g < post_ready.barriers[empty_bar_addr(l, place, rl, si)].generation implies {
        let mb = empty_bar_addr(l, place, rl, si);
        let key = (mb, g);
        &&& post_ready.barrier_phase_vclock.dom().contains(key)
        &&& post_ready.barrier_phase_vclock[key].len() == rl.num_threads as nat
        &&& post_ready.barrier_phase_tma.dom().contains(key)
        &&& tma_has_acquired(post_ready.barrier_phase_tma[key], full_bar_addr(l, place, rl, si), g)
    } by {
        let mb = empty_bar_addr(l, place, rl, si);
        let key = (mb, g);
        let _ = pre.barrier_phase_vclock.dom().contains(key);
        let _ = pre.barrier_phase_tma.dom().contains(key);
    }
}

/// Producer thread 0 executes `MbarrierWaitParity(empty[s_cur], empty_par)`.
pub proof fn lemma_mbar_wait_empty_step(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
) -> (res: (CtaState, CtaState))
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        k_col < num_iters,
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            tma_active_idle(),
            rem_arrive,
            col_end_vc,
            pre,
        ),
        pre.threads[0].pc < lines.len(),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
        }),
        pred.id < pre.threads[0].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            0,
            KernelInst::MbarrierWaitParity { target, parity, pred },
        ),
        resolve_mbar_target(l, place, pre.threads[0], target) == Some(
            empty_bar_addr(l, place, rl, k_col % (rl.stages as nat)),
        ),
        transaction::resolve_parity(pre.threads[0], parity) == Some(
            1 - (((k_col / (rl.stages as nat)) % 2) as int),
        ),
        ({
            let s_cur = k_col % (rl.stages as nat);
            let lap = k_col / (rl.stages as nat);
            let me = empty_bar_addr(l, place, rl, s_cur);
            let cur = if pre.consumer_cursor[0].dom().contains(me) {
                pre.consumer_cursor[0][me]
            } else {
                0nat
            };
            cur == (if lap == 0 {
                0nat
            } else {
                (lap - 1) as nat
            })
        }),
    ensures
        ({
            let (post_spin, post_ready) = res;
            let s_cur = k_col % (rl.stages as nat);
            let lap = k_col / (rl.stages as nat);
            let me = empty_bar_addr(l, place, rl, s_cur);
            let ta_ready = TmaActive {
                waited_empty: true,
                a_state: 0,
                b_state: 0,
                expect_done: false,
            };
            &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post_spin, 0)
            &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post_ready, 0)
            &&& post_spin.threads[0] == spec_with_pc(
                spec_set_p(pre.threads[0], pred.id, false),
                pre.threads[0].pc + 1,
            )
            &&& post_ready.threads[0] == spec_with_pc(
                spec_set_p(pre.threads[0], pred.id, true),
                pre.threads[0].pc + 1,
            )
            &&& (forall|u: int|
                1 <= u < contexts.len() ==> post_spin.threads[u] == pre.threads[u]
                    && post_ready.threads[u] == pre.threads[u])
            &&& post_spin.events == pre.events && post_ready.events == pre.events
            &&& post_spin.ideal_regs == pre.ideal_regs && post_ready.ideal_regs == pre.ideal_regs
            &&& post_spin.global_ideal == pre.global_ideal && post_ready.global_ideal
                == pre.global_ideal
            &&& post_spin.consumer_cursor == pre.consumer_cursor
            &&& (if lap == 0 {
                post_ready.consumer_cursor == pre.consumer_cursor
            } else {
                post_ready.consumer_cursor == pre.consumer_cursor.update(
                    0,
                    pre.consumer_cursor[0].insert(me, lap),
                )
            })
            &&& (forall|u: int|
                0 <= u < contexts.len() ==> post_spin.vclock[0][u] >= pre.vclock[0][u]
                    && post_ready.vclock[0][u] >= pre.vclock[0][u])
            &&& ring_post_barsync_inv(
                s,
                l,
                inp,
                place,
                contexts[0],
                mem,
                rl,
                num_iters,
                k_col,
                tma_active_idle(),
                rem_arrive,
                col_end_vc,
                post_spin,
            )
            &&& ring_post_barsync_inv(
                s,
                l,
                inp,
                place,
                contexts[0],
                mem,
                rl,
                num_iters,
                k_col,
                ta_ready,
                rem_arrive,
                col_end_vc,
                post_ready,
            )
            &&& (forall|post: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, 0) ==> post
                    == post_spin || post == post_ready)
        }),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    lemma_slot_spans_disjoint(
        s,
        l,
        cs,
        place,
        rl,
        k_col % (rl.stages as nat),
        k_col % (rl.stages as nat),
    );
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    let n = rl.num_threads as nat;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    if k_col > 0 {
        lemma_cur_ne_prev_slot(k_col, stgs);
    }
    let me = empty_bar_addr(l, place, rl, s_cur);
    assert(pre.barriers.dom().contains(me) && barrier_visible_to(pre, 0, me)) by {
        reveal(ring_bar_vis);
    }
    assert(pre.barriers[me].generation == lap && pre.barriers[me].pending == n
        && pre.barriers[me].debt == 0 && (lap > 0 ==> pre.barrier_phase_vclock.dom().contains(
        (me, (lap - 1) as nat),
    ) && pre.barrier_phase_vclock[(me, (lap - 1) as nat)].len() == n
        && pre.barrier_phase_tma.dom().contains((me, (lap - 1) as nat)) && tma_has_acquired(
        pre.barrier_phase_tma[(me, (lap - 1) as nat)],
        full_bar_addr(l, place, rl, s_cur),
        (lap - 1) as nat,
    ))) by {
        reveal(ring_empty_bars);
    }
    let b = pre.barriers[me];
    let cur = if pre.consumer_cursor[0].dom().contains(me) {
        pre.consumer_cursor[0][me]
    } else {
        0nat
    };
    let bit = 1 - ((lap % 2) as int);
    lemma_mod_bound(lap as int, 2);
    let init_empty_poll = cur == 0 && b.generation == 0 && bit == 1;
    let inst = KernelInst::MbarrierWaitParity { target, parity, pred };
    let th = pre.threads[0];
    if lap == 0 {
        assert(init_empty_poll && phase::parity_passes(b, bit));
    } else {
        assert(!init_empty_poll && cur == (lap - 1) as nat && bit == ((lap - 1) % 2) as int
            && phase::waiting_for(b, cur, bit) && phase::parity_passes(b, bit));
    }
    lemma_mbar_wait_cta(
        s,
        l,
        inp,
        place,
        lines,
        contexts,
        pre,
        0,
        target,
        parity,
        pred,
        me,
        bit,
        cur,
        init_empty_poll,
        true,
    );
    let post_spin = mbar_wait_post(pre, 0, th, pred, me, b, cur, init_empty_poll, inst, false);
    let post_ready = mbar_wait_post(pre, 0, th, pred, me, b, cur, init_empty_poll, inst, true);
    lemma_ring_inv_frame(
        s,
        l,
        inp,
        place,
        contexts[0],
        mem,
        rl,
        num_iters,
        k_col,
        tma_active_idle(),
        rem_arrive,
        col_end_vc,
        pre,
        post_spin,
    );
    if lap > 0 {
        let key = (me, (lap - 1) as nat);
        lemma_vclock_mono(pre.vclock[0], pre.barrier_phase_vclock[key], 0);
    }
    assert(post_ready.barriers.dom() =~= pre.barriers.dom());
    assert(forall|k: (int, nat)| #[trigger]
        post_ready.barrier_phase_vclock.dom().contains(k)
            ==> post_ready.barrier_phase_vclock[k].len() == n) by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post_ready);
    assert forall|si: nat| si < stgs implies post_ready.barriers[#[trigger] full_bar_addr(
        l,
        place,
        rl,
        si,
    )] == pre.barriers[full_bar_addr(l, place, rl, si)] by {
        lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, si, s_cur);
    }
    lemma_ring_full_bars_frame(l, place, rl, num_iters, k_col, tma_active_idle(), pre, post_ready);
    let ta_ready = TmaActive { waited_empty: true, a_state: 0, b_state: 0, expect_done: false };
    assert(ring_full_bars(l, place, rl, num_iters, k_col, ta_ready, post_ready)) by {
        reveal(ring_full_bars);
    }
    lemma_ring_empty_bars_wait_preserve(
        s,
        l,
        cs,
        place,
        rl,
        num_iters,
        k_col,
        rem_arrive,
        pre,
        post_ready,
        init_empty_poll,
    );
    assert(ring_active_tiles(
        s,
        l,
        inp,
        place,
        contexts[0],
        mem,
        rl,
        num_iters,
        k_col,
        ta_ready,
        post_ready,
    )) by {
        reveal(ring_active_tiles);
        reveal(ring_slot_tracking);
        reveal(ring_bar_vis);
        assert forall|a: int|
            (slot_a_addr(l, place, rl, s_cur) <= a < slot_a_addr(l, place, rl, s_cur) + (
            rl.a_bytes as int) || slot_b_addr(l, place, rl, s_cur) <= a < slot_b_addr(
                l,
                place,
                rl,
                s_cur,
            ) + (rl.b_bytes as int)) implies #[trigger] smem_byte_writable(
            post_ready.vclock[0],
            post_ready.tma_acquired[0],
            post_ready,
            a,
            true,
        ) by {
            assert(forall|mb: int| #[trigger]
                post_ready.barriers.dom().contains(mb) ==> !(mb <= a < mb + 8));
            if lap == 0 {
                let _ = post_ready.smem_tma_sync.dom().contains(a);
                let _ = post_ready.smem_last_reads.dom().contains(a);
                let _ = slot_a_addr(l, place, rl, s_cur);
                assert(!post_ready.smem_tma_sync.dom().contains(a));
                assert(!post_ready.smem_last_reads.dom().contains(a));
            } else {
                let key = (me, (lap - 1) as nat);
                if post_ready.smem_tma_sync.dom().contains(a) {
                    let (mb, ep) = post_ready.smem_tma_sync[a];
                    let _ = slot_a_addr(l, place, rl, s_cur);
                    assert(mb == full_bar_addr(l, place, rl, s_cur) && ep < lap);
                    lemma_tma_acq_mono(
                        pre.tma_acquired[0],
                        pre.barrier_phase_tma[key],
                        mb,
                        (lap - 1) as nat,
                    );
                    assert(tma_has_acquired(post_ready.tma_acquired[0], mb, ep));
                }
                if post_ready.smem_last_reads.dom().contains(a) {
                    let _ = slot_a_addr(l, place, rl, s_cur);
                    assert forall|r: nat| #[trigger]
                        post_ready.smem_last_reads[a].dom().contains(r) implies (r as int)
                        < post_ready.vclock[0].len() && post_ready.vclock[0][r as int]
                        >= post_ready.smem_last_reads[a][r] by {
                        assert(post_ready.smem_last_reads[a][r]
                            <= pre.barrier_phase_vclock[key][r as int]);
                    }
                }
            }
        }
    }
    assert(ring_slot_tracking(
        l,
        place,
        rl,
        num_iters,
        k_col,
        ta_ready,
        rem_arrive,
        col_end_vc,
        post_ready,
    )) by {
        reveal(ring_slot_tracking);
    }
    (post_spin, post_ready)
}

/// Any thread `t` executes `MbarrierWaitParity(full[s_cur], lap_cur % 2)`.
pub proof fn lemma_mbar_wait_full_step(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    t: int,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
) -> (res: (CtaState, CtaState))
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        0 <= t < contexts.len(),
        k_col < num_iters,
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
        ),
        pre.threads[t].pc < lines.len(),
        lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
        }),
        pred.id < pre.threads[t].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            KernelInst::MbarrierWaitParity { target, parity, pred },
        ),
        resolve_mbar_target(l, place, pre.threads[t], target) == Some(
            full_bar_addr(l, place, rl, k_col % (rl.stages as nat)),
        ),
        transaction::resolve_parity(pre.threads[t], parity) == Some(
            ((k_col / (rl.stages as nat)) % 2) as int,
        ),
        ({
            let s_cur = k_col % (rl.stages as nat);
            let lap = k_col / (rl.stages as nat);
            let mf = full_bar_addr(l, place, rl, s_cur);
            let cur = if pre.consumer_cursor[t].dom().contains(mf) {
                pre.consumer_cursor[t][mf]
            } else {
                0nat
            };
            cur == lap
        }),
    ensures
        ({
            let (post_spin, post_ready) = res;
            let s_cur = k_col % (rl.stages as nat);
            let lap = k_col / (rl.stages as nat);
            let mf = full_bar_addr(l, place, rl, s_cur);
            &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post_spin, t)
            &&& post_spin.threads[t] == spec_with_pc(
                spec_set_p(pre.threads[t], pred.id, false),
                pre.threads[t].pc + 1,
            )
            &&& (forall|u: int|
                0 <= u < contexts.len() && u != t ==> post_spin.threads[u] == pre.threads[u])
            &&& post_spin.events == pre.events && post_spin.ideal_regs == pre.ideal_regs
                && post_spin.global_ideal == pre.global_ideal && post_spin.consumer_cursor
                == pre.consumer_cursor && post_spin.vclock == pre.vclock && post_spin.tma_acquired
                == pre.tma_acquired
            &&& ring_post_barsync_inv(
                s,
                l,
                inp,
                place,
                contexts[0],
                mem,
                rl,
                num_iters,
                k_col,
                ta,
                rem_arrive,
                col_end_vc,
                post_spin,
            )
            &&& (tma_active_done(ta) ==> {
                &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post_ready, t)
                &&& post_ready.threads[t] == spec_with_pc(
                    spec_set_p(pre.threads[t], pred.id, true),
                    pre.threads[t].pc + 1,
                )
                &&& (forall|u: int|
                    0 <= u < contexts.len() && u != t ==> post_ready.threads[u] == pre.threads[u])
                &&& post_ready.events == pre.events && post_ready.ideal_regs == pre.ideal_regs
                    && post_ready.global_ideal == pre.global_ideal
                &&& post_ready.consumer_cursor == pre.consumer_cursor.update(
                    t,
                    pre.consumer_cursor[t].insert(mf, lap + 1),
                )
                &&& tma_has_acquired(post_ready.tma_acquired[t], mf, lap)
                &&& (forall|u: int|
                    0 <= u < contexts.len() ==> post_ready.vclock[t][u] >= pre.vclock[t][u])
                &&& post_ready.barriers[mf].observed
                &&& ring_post_barsync_inv(
                    s,
                    l,
                    inp,
                    place,
                    contexts[0],
                    mem,
                    rl,
                    num_iters,
                    k_col,
                    ta,
                    rem_arrive,
                    col_end_vc,
                    post_ready,
                )
            })
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, t) ==> p2
                    == post_spin || (tma_active_done(ta) && p2 == post_ready))
        }),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    let n = contexts.len();
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    let mf = full_bar_addr(l, place, rl, s_cur);
    let key = (mf, lap);
    assert(pre.barriers.dom().contains(mf) && barrier_visible_to(pre, t, mf) && (
    pre.barrier_phase_vclock.dom().contains(key) ==> pre.barrier_phase_vclock[key].len() == n)) by {
        reveal(ring_bar_vis);
    }
    assert(pre.barriers[mf].generation == (if tma_active_done(ta) {
        lap + 1
    } else {
        lap
    })) by {
        reveal(ring_full_bars);
    }
    let b = pre.barriers[mf];
    let bit = (lap % 2) as int;
    lemma_mod_bound(lap as int, 2);
    let inst = KernelInst::MbarrierWaitParity { target, parity, pred };
    let th = pre.threads[t];
    assert(phase::waiting_for(b, lap, bit));
    assert(phase::parity_passes(b, bit) == tma_active_done(ta));
    lemma_mbar_wait_cta(
        s,
        l,
        inp,
        place,
        lines,
        contexts,
        pre,
        t,
        target,
        parity,
        pred,
        mf,
        bit,
        lap,
        false,
        tma_active_done(ta),
    );
    let post_spin = mbar_wait_post(pre, t, th, pred, mf, b, lap, false, inst, false);
    let post_ready = mbar_wait_post(pre, t, th, pred, mf, b, lap, false, inst, true);
    lemma_ring_inv_frame(
        s,
        l,
        inp,
        place,
        contexts[0],
        mem,
        rl,
        num_iters,
        k_col,
        ta,
        rem_arrive,
        col_end_vc,
        pre,
        post_spin,
    );
    if tma_active_done(ta) {
        if pre.barrier_phase_vclock.dom().contains(key) {
            lemma_vclock_mono(pre.vclock[t], pre.barrier_phase_vclock[key], t);
        }
        assert(post_ready.barriers.dom() =~= pre.barriers.dom());
        assert(forall|u: int| 0 <= u < n ==> post_ready.vclock[t][u] >= pre.vclock[t][u]);
        assert(forall|k: (int, nat)| #[trigger]
            post_ready.barrier_phase_vclock.dom().contains(k)
                ==> post_ready.barrier_phase_vclock[k].len() == n) by {
            reveal(ring_bar_vis);
        }
        lemma_ring_bar_vis_preserve(l, place, rl, pre, post_ready);
        assert(ring_full_bars(l, place, rl, num_iters, k_col, ta, post_ready)) by {
            reveal(ring_full_bars);
            assert forall|si: nat|
                si < stgs && si != s_cur implies post_ready.barriers[#[trigger] full_bar_addr(
                l,
                place,
                rl,
                si,
            )] == pre.barriers[full_bar_addr(l, place, rl, si)] by {
                lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, s_cur, si);
            }
        }
        assert forall|si: nat| si < stgs implies post_ready.barriers[#[trigger] empty_bar_addr(
            l,
            place,
            rl,
            si,
        )] == pre.barriers[empty_bar_addr(l, place, rl, si)] by {
            lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, s_cur, si);
        }
        lemma_ring_empty_bars_frame(
            l,
            place,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            pre,
            post_ready,
        );
        assert forall|mb: int, ep: nat|
            tma_has_acquired(pre.tma_acquired[0], mb, ep) implies tma_has_acquired(
            post_ready.tma_acquired[0],
            mb,
            ep,
        ) by {
            if t == 0 && pre.barrier_phase_tma.dom().contains(key) {
                lemma_tma_acq_mono(pre.tma_acquired[0], pre.barrier_phase_tma[key], mb, ep);
            }
        }
        lemma_ring_active_tiles_mono(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            pre,
            post_ready,
        );
        lemma_ring_slot_tracking_frame(
            l,
            place,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
            post_ready,
        );
    }
    (post_spin, post_ready)
}

/// Thread `t` executes `MbarrierArrive(empty[s_prev])` after completing collective `k_col - 1`.
pub proof fn lemma_mbar_arrive_empty_step(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    t: int,
    target: MbarTarget,
) -> (post: CtaState)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        0 <= t < contexts.len(),
        0 < k_col <= num_iters,
        0 < rem_arrive <= rl.num_threads as nat,
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
        ),
        pre.threads[t].pc < lines.len(),
        lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target },
        }),
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target }),
        resolve_mbar_target(l, place, pre.threads[t], target) == Some(
            empty_bar_addr(l, place, rl, ((k_col - 1) as nat) % (rl.stages as nat)),
        ),
        forall|u: int| 0 <= u < contexts.len() ==> pre.vclock[t][u] >= #[trigger] col_end_vc[u],
        tma_has_acquired(
            pre.tma_acquired[t],
            full_bar_addr(l, place, rl, ((k_col - 1) as nat) % (rl.stages as nat)),
            ((k_col - 1) as nat) / (rl.stages as nat),
        ),
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        forall|u: int| 0 <= u < contexts.len() && u != t ==> post.threads[u] == pre.threads[u],
        post.events == pre.events && post.ideal_regs == pre.ideal_regs && post.global_ideal
            == pre.global_ideal && post.consumer_cursor == pre.consumer_cursor && post.tma_acquired
            == pre.tma_acquired,
        forall|u: int| 0 <= u < contexts.len() ==> post.vclock[t][u] >= pre.vclock[t][u],
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            (rem_arrive - 1) as nat,
            col_end_vc,
            post,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, t) ==> p2 == post,
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let kp = (k_col - 1) as nat;
    let s_prev = kp % stgs;
    let lap_prev = kp / stgs;
    let n = contexts.len();
    lemma_mod_bound(kp as int, stgs as int);
    lemma_slot_laps_step(kp, stgs, s_prev);
    lemma_cur_ne_prev_slot(k_col, stgs);
    let me = empty_bar_addr(l, place, rl, s_prev);
    let key = (me, lap_prev);
    assert(pre.barriers.dom().contains(me) && barrier_visible_to(pre, t, me) && (
    pre.barrier_phase_vclock.dom().contains(key) ==> pre.barrier_phase_vclock[key].len() == n)) by {
        reveal(ring_bar_vis);
    }
    assert(pre.barriers[me].address == me && pre.barriers[me].expected == n
        && pre.barriers[me].generation == lap_prev && pre.barriers[me].pending == rem_arrive
        && pre.barriers[me].debt == 0 && pre.barriers[me].observed) by {
        reveal(ring_empty_bars);
    }
    let b = pre.barriers[me];
    assert(phase::valid(b) && phase::in_range(0int));
    let next_b = phase::change(b, phase::Change::Arrive(0))->Some_0;
    assert(phase::change(b, phase::Change::Arrive(0)) == Some(next_b));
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
    let th = pre.threads[t];
    let inst = KernelInst::MbarrierArrive { target };
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(me, next_b),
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
    };
    lemma_mbar_arrive_cta(s, l, inp, place, lines, contexts, pre, t, target, me, next_b, post);
    lemma_vclock_mono(prev_pvc, pre.vclock[t], t);
    lemma_tma_acq_mono(
        prev_pacq,
        pre.tma_acquired[t],
        full_bar_addr(l, place, rl, s_prev),
        lap_prev,
    );
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == n)
        by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    assert forall|si: nat| si < stgs implies post.barriers[#[trigger] full_bar_addr(
        l,
        place,
        rl,
        si,
    )] == pre.barriers[full_bar_addr(l, place, rl, si)] by {
        lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, si, s_prev);
    }
    lemma_ring_full_bars_frame(l, place, rl, num_iters, k_col, ta, pre, post);
    assert(ring_empty_bars(l, place, rl, num_iters, k_col, ta, (rem_arrive - 1) as nat, post)) by {
        reveal(ring_empty_bars);
        assert forall|si: nat|
            si < stgs && si != s_prev implies post.barriers[#[trigger] empty_bar_addr(
            l,
            place,
            rl,
            si,
        )] == pre.barriers[empty_bar_addr(l, place, rl, si)] by {
            lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, si, s_prev);
        }
        assert forall|si: nat, g: nat|
            #![trigger post.barrier_phase_vclock.dom().contains((empty_bar_addr(l, place, rl, si), g))]
            #![trigger post.barrier_phase_vclock[(empty_bar_addr(l, place, rl, si), g)]]
            #![trigger post.barrier_phase_tma.dom().contains((empty_bar_addr(l, place, rl, si), g))]
            #![trigger post.barrier_phase_tma[(empty_bar_addr(l, place, rl, si), g)]]
            si < stgs && g < post.barriers[empty_bar_addr(l, place, rl, si)].generation implies {
            let mb = empty_bar_addr(l, place, rl, si);
            let k2 = (mb, g);
            &&& post.barrier_phase_vclock.dom().contains(k2)
            &&& post.barrier_phase_vclock[k2].len() == n
            &&& post.barrier_phase_tma.dom().contains(k2)
            &&& tma_has_acquired(post.barrier_phase_tma[k2], full_bar_addr(l, place, rl, si), g)
        } by {
            lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, si, s_prev);
            let mb = empty_bar_addr(l, place, rl, si);
            let k2 = (mb, g);
            if k2 != key {
                assert(pre.barrier_phase_vclock.dom().contains(k2));
                assert(pre.barrier_phase_tma.dom().contains(k2));
            }
        }
    }
    lemma_ring_active_tiles_mono(
        s,
        l,
        inp,
        place,
        contexts[0],
        mem,
        rl,
        num_iters,
        k_col,
        ta,
        pre,
        post,
    );
    assert(ring_slot_tracking(
        l,
        place,
        rl,
        num_iters,
        k_col,
        ta,
        (rem_arrive - 1) as nat,
        col_end_vc,
        post,
    )) by {
        reveal(ring_slot_tracking);
        assert forall|si: nat, a: int|
            #![trigger post.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
            #![trigger post.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
            si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
            rl.a_bytes as int) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si)
                + (rl.b_bytes as int)) && post.smem_last_reads.dom().contains(a) implies forall|
            r: nat,
        | #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if si == s_prev
                && rem_arrive > 1 {
                post.smem_last_reads[a][r] <= col_end_vc[r as int]
            } else {
                let done = slot_laps_done(k_col, stgs, si);
                done > 0 && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                    empty_bar_addr(l, place, rl, si),
                    (done - 1) as nat,
                )][r as int]
            } by {
            lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, si, s_prev);
            assert(pre.smem_last_reads.dom().contains(a));
            if si == s_prev && rem_arrive == 1 {
                assert(slot_laps_done(k_col, stgs, s_prev) == lap_prev + 1);
                assert forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) implies post.smem_last_reads[a][r]
                    <= post.barrier_phase_vclock[key][r as int] by {
                    assert(pre.smem_last_reads[a][r] <= col_end_vc[r as int]);
                    assert(col_end_vc[r as int] <= pre.vclock[t][r as int]);
                }
            }
        }
    }
    post
}

} // verus!
