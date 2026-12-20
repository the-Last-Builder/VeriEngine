//! Auxiliary `MbarrierArrive(ce)` execution, arrival-filter counting, and
//! isolated barrier / SMEM preservation helpers for Blackwell Stage-2 exit.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_plan::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::*;
use vstd::prelude::*;

verus! {

/// Isolated single-thread `MbarrierArrive { target: AddrReg }` execution and uniqueness.
pub proof fn lemma_exec_mbar_arrive(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    ce_reg: Reg32,
    ce_addr: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, 128) && env.contexts.len() == 128,
        0 <= t < 128 && pre.threads[t].pc < env.lines.len() && pre.pending_wgmmas.len() == 0,
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr: ce_reg } },
        }),
        spec_current_r(pre.threads[t], ce_reg) == Ok(ce_addr),
        ce_addr % 8 == 0 && smem_span_bound(&env.l, env.place, ce_addr, 8),
        barrier_visible_to(pre, t, ce_addr),
        phase::valid(pre.barriers[ce_addr]) && pre.barriers[ce_addr].observed,
        pre.barriers[ce_addr].pending > 0 && pre.barriers[ce_addr].debt == 0,
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_state_shapes(post, 128),
        ({
            let th = pre.threads[t];
            let b = pre.barriers[ce_addr];
            let key = (ce_addr, b.generation);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(128, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            let next_b = phase::change(b, phase::Change::Arrive(0))->Some_0;
            &&& phase::change(b, phase::Change::Arrive(0)) is Some
            &&& post == (CtaState {
                threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
                barriers: pre.barriers.insert(ce_addr, next_b),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                    key,
                    vclock_max_two(prev_pvc, pre.vclock[t]),
                ),
                barrier_phase_tma: pre.barrier_phase_tma.insert(
                    key,
                    map_max_nat(prev_pacq, pre.tma_acquired[t]),
                ),
                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                wgmma_unfenced_r: mark_unfenced_r(
                    pre.wgmma_unfenced_r,
                    t,
                    env.lines[th.pc as int]->Inst_inst,
                ),
                ..pre
            })
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let b = pre.barriers[ce_addr];
    let key = (ce_addr, b.generation);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
        pre.barrier_phase_vclock[key]
    } else {
        Seq::new(128, |_: int| 0nat)
    };
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
        pre.barrier_phase_tma[key]
    } else {
        Map::empty()
    };
    let next_b = phase::change(b, phase::Change::Arrive(0))->Some_0;
    assert(resolve_mbar_target(&env.l, env.place, th, MbarTarget::AddrReg { addr: ce_reg }) == Some(
        ce_addr,
    ));
    CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(ce_addr, next_b),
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
    }
}

/// Flipping `arrived[t]: false -> true` decrements the unarrived count by 1 and hits 0
/// iff every other index `u != t` already had `arrived[u] == true`.
pub proof fn lemma_arrived_filter_flip(arrived: Seq<bool>, t: int)
    requires
        0 <= t < arrived.len(),
        !arrived[t],
    ensures
        arrived.update(t, true).filter(|b: bool| !b).len() + 1 == arrived.filter(
            |b: bool| !b,
        ).len(),
        arrived.filter(|b: bool| !b).len() == 1 ==> forall|u: int|
            0 <= u < arrived.len() && u != t ==> arrived[u],
    decreases arrived.len(),
{
    let pred = |b: bool| !b;
    let a2 = arrived.update(t, true);
    let n = arrived.len();
    reveal(Seq::filter);
    if t == n - 1 {
        assert(a2.drop_last() =~= arrived.drop_last());
        if arrived.filter(pred).len() == 1 {
            assert(arrived.drop_last().filter(pred).len() == 0);
            assert forall|u: int| 0 <= u < n - 1 implies arrived[u] by {
                if !arrived[u] {
                    lemma_arrived_filter_flip(arrived.drop_last(), u);
                }
            }
        }
    } else {
        assert(a2.drop_last() =~= arrived.drop_last().update(t, true));
        assert(a2.last() == arrived.last());
        lemma_arrived_filter_flip(arrived.drop_last(), t);
        if arrived.filter(pred).len() == 1 {
            assert(arrived.drop_last().filter(pred).len() >= 1);
            assert(arrived.last());
            assert(arrived.drop_last().filter(pred).len() == 1);
            assert forall|u: int| 0 <= u < n && u != t implies arrived[u] by {
                if u < n - 1 {
                    assert(arrived.drop_last()[u] == arrived[u]);
                }
            }
        }
    }
}

/// Shared transition relation predicate for `MbarrierArrive(ce)` on thread `t`.
pub open spec fn s2_arr_step_rel(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    let em = ctx.empty_bar_addr(cs);
    let b = pre.barriers[em];
    let ep = g.slots[cs as int]->Readable_ep;
    let iter = g.slots[cs as int]->Readable_iter;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let key = (em, ep);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
        pre.barrier_phase_vclock[key]
    } else {
        Seq::new(128, |_: int| 0nat)
    };
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
        pre.barrier_phase_tma[key]
    } else {
        Map::empty()
    };
    let next_b = phase::change(b, phase::Change::Arrive(0))->Some_0;
    &&& g.slots[cs as int] is Readable && !arrived[t]
    &&& post == (CtaState {
        threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
        barriers: pre.barriers.insert(em, next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(
            key,
            vclock_max_two(prev_pvc, pre.vclock[t]),
        ),
        barrier_phase_tma: pre.barrier_phase_tma.insert(
            key,
            map_max_nat(prev_pacq, pre.tma_acquired[t]),
        ),
        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
        wgmma_unfenced_r: post.wgmma_unfenced_r,
        ..pre
    })
    &&& g2.q_phase == g.q_phase && g2.vt == g.vt && g2.epi == g.epi && g2.row_scores == g.row_scores
    &&& g2.th.len() == 128 && (forall|u: int|
        0 <= u < 128 && u != t ==> (#[trigger] g2.th[u]) == g.th[u])
    &&& g2.th[t].q_waited == g.th[t].q_waited && g2.th[t].slot_laps == g.th[t].slot_laps
    &&& g2.th[t].empty_laps == g.th[t].empty_laps
    &&& g2.slots == g.slots.update(
        cs as int,
        if arrived.filter(|x: bool| !x).len() == 1 {
            TcSlotPhase::Empty { ep: ep + 1 }
        } else {
            TcSlotPhase::Readable { ep, iter, arrived: arrived.update(t, true) }
        },
    )
}

/// Isolated extraction of `observed`, `Readable_iter == g.th[t].iter`, and `slot_laps` at `arrive_ce_pc`.
proof fn lemma_s2_arr_slot_iter_ok(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
    ensures
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            let em = ctx.empty_bar_addr(cs);
            &&& g.slots[cs as int] is Readable
            &&& g.slots[cs as int]->Readable_iter == g.th[t].iter
            &&& g.th[t].slot_laps[cs as int] == g.th[t].iter / (ctx.geo().stages as nat) + 1
            &&& pre.barriers.dom().contains(em) && pre.barriers[em].observed
        }),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_mma_local_inv);
    reveal(mma_global_inv);
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    assert(pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat);
    assert(tc_th_loop_ok(ctx, pre, g, t));
    assert(g.slots[cs as int] is Readable);
}

/// The previous clock is either absent or has one entry per thread.
pub proof fn lemma_s2_arr_clock(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, cs: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        cs < ctx.geo().stages && cs < g.slots.len() && g.slots[cs as int] is Readable,
    ensures
        ({
            let key = (ctx.empty_bar_addr(cs), g.slots[cs as int]->Readable_ep);
            pre.barrier_phase_vclock.dom().contains(key) ==> pre.barrier_phase_vclock[key].len()
                == 128
        }),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    reveal(tc_mma_local_inv);
    reveal(mma_global_inv);
    assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
    let key = (ctx.empty_bar_addr(cs), g.slots[cs as int]->Readable_ep);
    if pre.barrier_phase_vclock.dom().contains(key) {
        assert(pre.barrier_phase_vclock[key].len() == 128);
    }
}

/// Preserve `tc_inv_barriers` across `MbarrierArrive(ce)` on slot `cs`.
#[verifier::rlimit(60)]
pub proof fn lemma_s2_arr_barriers_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        s2_arr_step_rel(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    let geo = ctx.geo();
    let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
    let em = ctx.empty_bar_addr(cs);
    let fm = ctx.full_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let key = (em, ep);
    assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
    assert(arrived.len() == 128);
    lemma_arrived_filter_flip(arrived, t);
    lemma_s2_arr_slot_iter_ok(ctx, pre, g, t);
    lemma_s2_arr_clock(ctx, pre, g, cs);
    assert(pre.vclock[t].len() == 128);
    assert(post.barrier_phase_vclock.dom().contains(key) && post.barrier_phase_vclock[key].len()
        == 128);
    assert(phase::valid(pre.barriers[em]));
    assert(pre.barriers[em].expected == 128 && pre.barriers[fm].expected == 1 && fm != em);
    assert(g.q_phase is Ready) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc && pre.threads[t].pc
            <= ctx.plan.pcs.epi_bar0_pc as nat);
    }
    assert(ctx.q_bar_addr() != em);
    if arrived.filter(|x: bool| !x).len() == 1 {
        assert(post.barriers[em].generation == ep + 1 && post.barriers[em].pending == 128);
        assert(pre.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat) by {
            reveal(tc_mma_local_inv);
            reveal(mma_global_inv);
            assert(pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat);
        }
    } else {
        assert(post.barriers[em].generation == ep);
        assert(post.barriers[em].pending == arrived.update(t, true).filter(|x: bool| !x).len());
    }
    assert(post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat <==> pre.threads[0].pc > (
    ctx.plan.pcs.bar0_pc - 2) as nat);
    assert(g.th[t].slot_laps[cs as int] == ep + 1);
    assert(tma_has_acquired(pre.tma_acquired[t], fm, ep));
    assert(post.barrier_phase_tma.dom().contains(key));
    assert(tma_has_acquired(post.barrier_phase_tma[key], fm, ep));
    assert forall|si: nat| si < geo.stages implies {
        let fsi = #[trigger] ctx.full_bar_addr(si);
        let esi = ctx.empty_bar_addr(si);
        if si != cs {
            esi != em && fsi != em && post.barriers.get(fsi) == pre.barriers.get(fsi)
                && post.barriers.get(esi) == pre.barriers.get(esi)
        } else {
            post.barriers.dom().contains(fsi) && post.barriers.dom().contains(esi)
        }
    } by {
        if si != cs {
            assert(ctx.empty_bar_addr(si) == ctx.empty_bar_addr(0) + 8 * (si as int));
            assert(ctx.empty_bar_addr(cs) == ctx.empty_bar_addr(0) + 8 * (cs as int));
        }
    }
    assert forall|si: nat| si < geo.stages implies {
        let fsi = #[trigger] ctx.full_bar_addr(si);
        match g2.slots[si as int] {
            TcSlotPhase::Filling { ep: old_ep, .. } if old_ep > 0 => {
                let old_key = (ctx.empty_bar_addr(si), (old_ep - 1) as nat);
                forall|u: int|
                    0 <= u < 128 ==> post.vclock[0][u] >= post.barrier_phase_vclock[old_key][u]
            },
            _ => true,
        }
    } by {
        if si != cs {
            assert(ctx.full_bar_addr(si) != em && ctx.empty_bar_addr(si) != em);
            assert(g2.slots[si as int] == g.slots[si as int]);
            assert forall|u: int| 0 <= u < 128 implies post.vclock[0][u] >= pre.vclock[0][u] by {}
        }
    }
    assert forall|u: int| 0 <= u < 128 implies {
        let gt = #[trigger] g2.th[u];
        post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(
            post,
            u,
            ctx.q_bar_addr(),
        ) && (forall|si: nat|
            si < geo.stages ==> barrier_visible_to(post, u, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(post, u, ctx.empty_bar_addr(si)))
    } by {
        assert(g.th[u].iter <= ctx.num_iters());
        if u == t {
            assert(barrier_visible_to(pre, t, ctx.q_bar_addr()));
            let q_own = pre.barrier_init_owner[ctx.q_bar_addr()] as int;
            assert(0 <= q_own < 128 && post.vclock[t][q_own] >= pre.vclock[t][q_own]);
            assert forall|si: nat| si < geo.stages implies barrier_visible_to(
                post,
                t,
                #[trigger] ctx.full_bar_addr(si),
            ) && barrier_visible_to(post, t, ctx.empty_bar_addr(si)) by {
                let fsi = ctx.full_bar_addr(si);
                let esi = ctx.empty_bar_addr(si);
                assert(barrier_visible_to(pre, t, fsi) && barrier_visible_to(pre, t, esi));
                let f_own = pre.barrier_init_owner[fsi] as int;
                let e_own = pre.barrier_init_owner[esi] as int;
                assert(0 <= f_own < 128 && post.vclock[t][f_own] >= pre.vclock[t][f_own]);
                assert(0 <= e_own < 128 && post.vclock[t][e_own] >= pre.vclock[t][e_own]);
            }
        }
    }
}

} // verus!
