//! Core shared CTA invariant (`pipe_common_inv`), initial-state establishment,
//! per-thread `SymEnv::valid_at` bridge, and pure / branch / label step lemmas
//! shared by both WGMMA (`cta_wgmma`) and MMA (`cta_mma`) pipeline verifiers.
use super::cta_common::*;
use super::plan::*;
use super::pure_step_cta::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::ctx::*;
use crate::tiled::dot_error::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Exact controlling-branch history for one thread at iteration `k`.
/// At `loop_br_pc` (`@!p bra exit`), entering the loop body is `taken = false` and exiting is `taken = true`.
#[verifier::opaque]
pub open spec fn expected_branch_hist(
    loop_br_pc: usize,
    k: nat,
    in_body: bool,
    exited: bool,
    controlled: bool,
) -> Seq<(nat, bool)> {
    if !controlled {
        Seq::empty()
    } else {
        let taken_cnt: nat = k + if in_body {
            1nat
        } else {
            0nat
        };
        let base = Seq::new(taken_cnt, |_i: int| (loop_br_pc as nat, false));
        if exited {
            base.push((loop_br_pc as nat, true))
        } else {
            base
        }
    }
}

/// Exact length of `expected_branch_hist` without exposing `Seq::new`/`Seq::push` to callers.
pub proof fn lemma_expected_branch_hist_len(
    loop_br_pc: usize,
    k: nat,
    in_body: bool,
    exited: bool,
    controlled: bool,
)
    ensures
        expected_branch_hist(loop_br_pc, k, in_body, exited, controlled).len() == if !controlled {
            0nat
        } else {
            k + (if in_body {
                1nat
            } else {
                0nat
            }) + (if exited {
                1nat
            } else {
                0nat
            })
        },
{
    reveal(expected_branch_hist);
}

/// Predicate register written by `MbarrierWaitParity` at `wpc`.
pub open spec fn wait_pred_at(lines: Seq<FlatPtxLine>, wpc: usize) -> Pred {
    match lines[wpc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { pred, .. } } => pred,
        _ => Pred { id: 0 },
    }
}

/// True iff thread `t` has passed `wait_full_pc` (ready) in its current iteration.
pub open spec fn thread_passed_wait_full(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    st: CtaState,
    t: int,
) -> bool {
    let pc = st.threads[t].pc;
    let wp = wait_pred_at(lines, plan.wait_full_pc);
    (plan.wait_full_pc + 1 < pc && pc <= plan.loop_back_pc) || (pc == plan.wait_full_pc + 1
        && st.threads[t].p[wp.id as int] == Some(true))
}

/// Expected `consumer_cursor[0]` on `empty[si]` at iteration `k` with `passed_we`.
pub open spec fn empty_cursor_expected(k: nat, passed_we: bool, stgs: nat, si: nat) -> nat {
    let done = slot_laps_done(k, stgs, si);
    if done == 0 {
        0nat
    } else if si == k % stgs && passed_we {
        done
    } else {
        (done - 1) as nat
    }
}

/// Expected `consumer_cursor[t]` on `full[si]` at iteration `k` with `passed_wf`.
pub open spec fn full_cursor_expected(k: nat, passed_wf: bool, stgs: nat, si: nat) -> nat {
    slot_laps_done(k, stgs, si) + if si == k % stgs && passed_wf {
        1nat
    } else {
        0nat
    }
}

/// First PC of the compute collective block (`fence_pc` for WGMMA, `loads[0].pc` for MMA).
pub open spec fn compute_first_pc(plan: &PipelinePlan) -> usize {
    match &plan.compute {
        ComputeSites::Wgmma { fence_pc, .. } => *fence_pc,
        ComputeSites::Mma { loads, .. } => loads@[0].pc,
    }
}

/// PC at which `k_col` advances `k -> k + 1` (`wait_pc` for WGMMA, `loads[0].pc` for MMA).
pub open spec fn col_advance_pc(plan: &PipelinePlan) -> usize {
    match &plan.compute {
        ComputeSites::Wgmma { wait_pc, .. } => *wait_pc,
        ComputeSites::Mma { loads, .. } => loads@[0].pc,
    }
}

/// Last PC of the compute collective block (`wait_pc` for WGMMA, `steps.last().pc` for MMA).
pub open spec fn compute_last_pc(plan: &PipelinePlan) -> usize {
    match &plan.compute {
        ComputeSites::Wgmma { wait_pc, .. } => *wait_pc,
        ComputeSites::Mma { steps, .. } => steps@.last().pc,
    }
}

/// Per-thread body of `pipe_ghost_ok` (taking `th == st.threads[t]` explicitly so
/// `st.threads[t]` is always in the E-graph before Z3 splits inner conjuncts).
pub open spec fn pipe_ghost_thread_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    th: ThreadState,
    g: PipeGhost,
    t: int,
) -> bool {
    let num_acc = plan.kind.num_acc();
    let k_steps = plan.kind.k_steps();
    let ec = thread_eval_ctx(l, inp, plan, g, t);
    &&& g.t_iter[t] <= num_iters
    &&& g.acc_words[t].len() == num_acc
    &&& g.acc_ideals[t].len() == num_acc
    &&& g.acc_steps[t].len() == num_acc
    &&& th.pc < lines.len()
    &&& (forall|si: int|
        0 <= si < plan.store_sites@.len() ==> match lines[(
        #[trigger] plan.store_sites@[si]).pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. } } => (
            tmp_h.id as int) < th.h.len(),
            _ => true,
        })
    &&& (th.pc <= plan.loop_exit_pc ==> th.mem == mem)
    &&& plan.sym_at@[th.pc as int].agrees(
        s,
        l,
        inp,
        place,
        members[t],
        ec,
        th,
        IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
    )
    &&& (forall|ai: int|
        0 <= ai < num_acc ==> #[trigger] acc_elem_ok(plan, inp, members[0], g, t, ai))
    &&& (g.t_iter[t] == 0 && th.pc <= plan.wait_full_pc + 1 ==> forall|ai: int|
        0 <= ai < num_acc ==> g.acc_words[t][ai] == 0 && g.acc_ideals[t][ai] == Cut::point(0real))
    &&& (forall|ai: int|
        0 <= ai < num_acc ==> {
            let stp = #[trigger] g.acc_steps[t][ai];
            if th.pc >= plan.loop_exit_pc {
                stp == num_iters * k_steps
            } else if th.pc <= plan.wait_full_pc + 1 {
                stp == g.t_iter[t] * k_steps
            } else if th.pc > compute_last_pc(plan) {
                stp == (g.t_iter[t] + 1) * k_steps
            } else {
                g.t_iter[t] * k_steps <= stp <= (g.t_iter[t] + 1) * k_steps
            }
        })
}

/// (1) Shared ghost shapes, thread well-formedness, symbolic agreement, and accumulator bounds.
#[verifier::opaque]
pub open spec fn pipe_ghost_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    let n = plan.rl.num_threads as nat;
    &&& cta_state_shapes(st, n)
    &&& st.pending_stores.len() == 0
    &&& g.phase <= 1
    &&& g.k_col <= num_iters
    &&& g.col_end_vc.len() == n
    &&& g.t_iter.len() == n && g.t_arrived.len() == n
    &&& g.acc_words.len() == n && g.acc_ideals.len() == n && g.acc_steps.len() == n
    &&& g.store_done.len() == n && g.store_ev_idx.len() == n
    &&& (forall|t: int|
        0 <= t < n ==> pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            st,
            #[trigger] st.threads[t],
            g,
            t,
        ))
}

/// Named trigger predicate for phase-0 `init_full` set agreement.
pub open spec fn phase0_init_full_ok(plan: &PipelinePlan, pc0: nat, g: PipeGhost, si: nat) -> bool {
    g.init_full.contains(si) <==> exists|i: int|
        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
            && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat) < pc0
}

/// Named trigger predicate for phase-0 `init_empty` set agreement.
pub open spec fn phase0_init_empty_ok(
    plan: &PipelinePlan,
    pc0: nat,
    g: PipeGhost,
    si: nat,
) -> bool {
    g.init_empty.contains(si) <==> exists|i: int|
        0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
            && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat) < pc0
}

/// Per-thread body of `pipe_phase0_threads_ok`.
pub open spec fn pipe_phase0_thread_ok(
    plan: &PipelinePlan,
    st: CtaState,
    th: ThreadState,
    g: PipeGhost,
    t: int,
) -> bool {
    let num_acc = plan.kind.num_acc();
    &&& g.t_iter[t] == 0
    &&& th.pc <= plan.barsync_pc
    &&& (t > 0 ==> !(plan.init_br_pc < th.pc < plan.init_join_pc))
    &&& st.bar_epoch[t] == 0
    &&& st.block_branch_history[t] == Seq::<(nat, bool)>::empty()
    &&& st.warp_branch_history[t] == Seq::<(nat, bool)>::empty()
    &&& st.wg_branch_history[t] == Seq::<(nat, bool)>::empty()
    &&& st.consumer_cursor[t] == Map::<int, nat>::empty()
    &&& (forall|ai: int|
        0 <= ai < num_acc ==> (#[trigger] g.acc_steps[t][ai]) == 0 && g.acc_words[t][ai] == 0
            && g.acc_ideals[t][ai] == Cut::point(0real))
}

/// (2a) Pre-`BarSync` (`g.phase == 0`) per-thread & init-set progress invariant.
#[verifier::opaque]
pub open spec fn pipe_phase0_threads_ok(plan: &PipelinePlan, st: CtaState, g: PipeGhost) -> bool {
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    &&& (forall|t: int|
        0 <= t < n ==> pipe_phase0_thread_ok(plan, st, #[trigger] st.threads[t], g, t))
    &&& (g.init_fenced <==> st.threads[0].pc > plan.init_fence_pc)
    &&& (forall|si: nat|
        si < stgs ==> #[trigger] phase0_init_full_ok(plan, st.threads[0].pc, g, si))
    &&& (forall|si: nat|
        si < stgs ==> #[trigger] phase0_init_empty_ok(plan, st.threads[0].pc, g, si))
}

/// (2b) Pre-`BarSync` (`g.phase == 0`) barrier-state & clean-smem invariant (independent of `st.threads`).
#[verifier::opaque]
pub open spec fn pipe_phase0_bars_ok(
    l: &CoreLaunch,
    place: Placement,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    &&& g.k_col == 0 && g.ta == tma_active_idle() && g.rem_arrive == 0
    &&& st.pending_loads.len() == 0 && st.pending_wgmmas.len() == 0
    &&& st.smem == Map::<int, int>::empty()
    &&& st.smem_last_write == Map::<int, (nat, nat)>::empty()
    &&& st.smem_last_reads == Map::<int, Map<nat, nat>>::empty()
    &&& st.smem_tma_sync == Map::<int, (int, nat)>::empty()
    &&& st.smem_unpublished_generic == Map::<int, nat>::empty()
    &&& st.barrier_phase_vclock == Map::<(int, nat), Seq<nat>>::empty()
    &&& (forall|addr: int| #[trigger]
        st.barriers.dom().contains(addr) <==> exists|si: nat|
            si < stgs && ((g.init_full.contains(si) && addr == full_bar_addr(l, place, plan.rl, si))
                || (g.init_empty.contains(si) && addr == empty_bar_addr(l, place, plan.rl, si))))
    &&& (forall|si: nat|
        si < stgs && g.init_full.contains(si) ==> {
            let mf = #[trigger] full_bar_addr(l, place, plan.rl, si);
            &&& st.barriers[mf] == phase::start(mf, 1)
            &&& st.barrier_init_owner.dom().contains(mf) && st.barrier_init_owner[mf] == 0
            &&& st.barrier_released.dom().contains(mf) && st.barrier_released[mf] == g.init_fenced
            &&& (g.init_fenced ==> st.barrier_release_clock.dom().contains(mf)
                && st.barrier_release_clock[mf] <= st.vclock[0][0])
        })
    &&& (forall|si: nat|
        si < stgs && g.init_empty.contains(si) ==> {
            let me = #[trigger] empty_bar_addr(l, place, plan.rl, si);
            &&& st.barriers[me] == phase::start(me, n)
            &&& st.barrier_init_owner.dom().contains(me) && st.barrier_init_owner[me] == 0
            &&& st.barrier_released.dom().contains(me) && st.barrier_released[me] == g.init_fenced
            &&& (g.init_fenced ==> st.barrier_release_clock.dom().contains(me)
                && st.barrier_release_clock[me] <= st.vclock[0][0])
        })
}

/// (2) Pre-`BarSync` (`g.phase == 0`) barrier-initialization and clean-smem invariant.
pub open spec fn pipe_phase0_ok(
    l: &CoreLaunch,
    place: Placement,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    &&& pipe_phase0_threads_ok(plan, st, g)
    &&& pipe_phase0_bars_ok(l, place, plan, st, g)
}

/// Per-thread body of `pipe_phase1_ok`.
pub open spec fn pipe_phase1_thread_ok(
    l: &CoreLaunch,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    th: ThreadState,
    g: PipeGhost,
    t: int,
) -> bool {
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    let is_wgmma = plan.kind is WgmmaSs;
    let adv_pc = col_advance_pc(plan) as nat;
    let we_pred = wait_pred_at(lines, plan.wait_empty_pc);
    let wf_pred = wait_pred_at(lines, plan.wait_full_pc);
    let pc = th.pc;
    let k = g.t_iter[t];
    let in_body = plan.loop_br_pc < pc && pc <= plan.loop_back_pc;
    let exited = pc >= plan.loop_exit_pc;
    let passed_wf = thread_passed_wait_full(lines, plan, st, t);
    &&& pc > plan.barsync_pc
    &&& st.bar_epoch[t] == 1
    &&& st.block_branch_history[t] == Seq::<(nat, bool)>::empty()
    &&& st.warp_branch_history[t] == expected_branch_hist(
        plan.loop_br_pc,
        k,
        in_body,
        exited,
        !is_wgmma,
    )
    &&& st.wg_branch_history[t] == expected_branch_hist(
        plan.loop_br_pc,
        k,
        in_body,
        exited,
        is_wgmma,
    )
    &&& (t > 0 ==> !(plan.prod_br_pc < pc < plan.prod_join_pc))
    &&& (pc == plan.wait_empty_pc + 1 ==> th.p[we_pred.id as int] is Some)
    &&& (pc == plan.wait_full_pc + 1 ==> th.p[wf_pred.id as int] is Some)
    &&& (pc < plan.loop_hdr_pc ==> k == 0)
    &&& (in_body ==> k < num_iters)
    &&& (exited ==> k == num_iters && g.k_col == num_iters)
    &&& (k == g.k_col && (pc <= adv_pc || exited) && (g.k_col > 0 ==> g.t_arrived[t]) || (g.k_col
        > 0 && k == (g.k_col - 1) as nat && adv_pc < pc && pc <= plan.loop_back_pc && (
    g.t_arrived[t] <==> pc > plan.arrive_empty_pc) && (!g.t_arrived[t] ==> (forall|r: int|
        0 <= r < n ==> st.vclock[t][r] >= g.col_end_vc[r]))))
    &&& (passed_wf ==> tma_has_acquired(
        st.tma_acquired[t],
        full_bar_addr(l, place, plan.rl, k % stgs),
        k / stgs,
    ))
    &&& (k == g.k_col && passed_wf ==> g.k_col < num_iters && tma_active_done(g.ta)
        && st.barriers[full_bar_addr(l, place, plan.rl, k % stgs)].observed)
    &&& (forall|si: nat|
        si < stgs ==> {
            let mf = #[trigger] full_bar_addr(l, place, plan.rl, si);
            let cur = if st.consumer_cursor[t].dom().contains(mf) {
                st.consumer_cursor[t][mf]
            } else {
                0nat
            };
            cur == full_cursor_expected(k, passed_wf, stgs, si)
        })
    &&& (t == 0 ==> forall|si: nat|
        si < stgs ==> {
            let me = #[trigger] empty_bar_addr(l, place, plan.rl, si);
            let cur = if st.consumer_cursor[0].dom().contains(me) {
                st.consumer_cursor[0][me]
            } else {
                0nat
            };
            let passed_we = k < g.k_col || (k == g.k_col && g.ta.waited_empty);
            cur == empty_cursor_expected(k, passed_we, stgs, si)
        })
}

/// (3) Post-`BarSync` (`g.phase == 1`) ring, producer-consumer ordering, cursors, and branch-history invariant.
#[verifier::opaque]
pub open spec fn pipe_phase1_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    let s_cur = g.k_col % stgs;
    let we_pred = wait_pred_at(lines, plan.wait_empty_pc);
    &&& ring_post_barsync_inv(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        num_iters,
        g.k_col,
        g.ta,
        g.rem_arrive,
        g.col_end_vc,
        st,
    )
    &&& g.rem_arrive == (if g.k_col == 0 {
        0nat
    } else {
        count_unarrived(g.t_arrived, n)
    })
    // Active slot clean-reads & full-barrier observed status
    &&& (g.k_col < num_iters && g.ta.a_state == 2 ==> forall|a: int|
        slot_a_addr(l, place, plan.rl, s_cur) <= a < slot_a_addr(l, place, plan.rl, s_cur) + (
        plan.rl.a_bytes as int) ==> !st.smem_last_reads.dom().contains(a))
    &&& (g.k_col < num_iters && g.ta.b_state == 2 ==> forall|a: int|
        slot_b_addr(l, place, plan.rl, s_cur) <= a < slot_b_addr(l, place, plan.rl, s_cur) + (
        plan.rl.b_bytes as int) ==> !st.smem_last_reads.dom().contains(
            a,
        ))
    // Producer thread 0 PC-to-TmaActive synchronization
    &&& ({
        let pc0 = st.threads[0].pc;
        if g.t_iter[0] < g.k_col || g.k_col == num_iters {
            !g.ta.waited_empty && g.ta.a_state == 0 && g.ta.b_state == 0 && !g.ta.expect_done
        } else {
            let we_done = (pc0 == plan.wait_empty_pc + 1 && st.threads[0].p[we_pred.id as int]
                == Some(true)) || (plan.wait_empty_pc + 1 < pc0 && pc0 <= plan.loop_back_pc);
            &&& (g.ta.waited_empty <==> we_done)
            &&& (forall|i: int|
                0 <= i < 3 ==> {
                    let ps = #[trigger] plan.prod_sites@[i];
                    let issued = (ps.pc as nat) < pc0 && pc0 <= plan.loop_back_pc;
                    match ps.op {
                        ProducerOp::TmaA => (g.ta.a_state > 0) <==> issued,
                        ProducerOp::TmaB => (g.ta.b_state > 0) <==> issued,
                        ProducerOp::ExpectTx => g.ta.expect_done <==> issued,
                    }
                })
        }
    })
    // Per-thread phase-1 control, cursor, vector-clock, and TMA-acquire invariants
    &&& (forall|t: int|
        0 <= t < n ==> pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            st,
            #[trigger] st.threads[t],
            g,
            t,
        ))
}

/// Complete shared CTA invariant (common to both WGMMA and MMA pipelines).
pub open spec fn pipe_common_inv(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    &&& pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, st, g)
    &&& (g.phase == 0 ==> pipe_phase0_ok(l, place, plan, st, g))
    &&& (g.phase == 1 ==> pipe_phase1_ok(
        s,
        l,
        inp,
        place,
        lines,
        members[0],
        mem,
        plan,
        num_iters,
        st,
        g,
    ))
    &&& pipe_events_ok(s, l, inp, base, members[0], plan, st, g)
}

/// Construct the initial `PipeGhost` for `cta_initial(p, mem, n)` and prove `pipe_common_inv`.
pub proof fn lemma_pipe_init_inv(pctx: PipelineStepCtx) -> (g: PipeGhost)
    requires
        pctx.valid_env(),
    ensures
        ({
            let st = cta_initial(&pctx.vc.p, pctx.vc.mem, pctx.members().len());
            &&& pctx.common_inv(st, g)
            &&& g.phase == 0
        }),
{
    lemma_pipeline_ctx_elim(pctx);
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let mem = pctx.vc.mem;
    let choices = pctx.vc.choices;
    let svc = pctx.vc.svc;
    let plan = &pctx.plan;
    let c = pctx.c;
    reveal(PipelinePlan::geo_valid);
    reveal(PipelinePlan::sites_valid);
    let lines = pctx.lines();
    let members = pctx.members();
    let place = pctx.place();
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let num_iters = pctx.num_iters();
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let st = cta_initial(p, mem, n);
    let g = PipeGhost {
        phase: 0,
        k_col: 0,
        ta: tma_active_idle(),
        rem_arrive: 0,
        col_end_vc: Seq::new(n, |_: int| 0nat),
        t_iter: Seq::new(n, |_: int| 0nat),
        t_arrived: Seq::new(n, |_: int| false),
        acc_words: Seq::new(n, |_: int| Seq::new(num_acc, |_: int| 0int)),
        acc_ideals: Seq::new(n, |_: int| Seq::new(num_acc, |_: int| Cut::point(0real))),
        acc_steps: Seq::new(n, |_: int| Seq::new(num_acc, |_: int| 0nat)),
        init_full: Set::empty(),
        init_empty: Set::empty(),
        init_fenced: false,
        store_done: Seq::new(n, |_: int| Set::empty()),
        store_ev_idx: Seq::new(n, |_: int| Map::empty()),
    };
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        lemma_zero(false);
    }
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, st, g)) by {
        reveal(pipe_ghost_ok);
        reveal(SymRegFile::agrees);
        reveal(binding);
        assert(cta_state_shapes(st, n));
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] st.threads[t];
            let ec = thread_eval_ctx(l, inp, plan, g, t);
            &&& plan.sym_at@[0].agrees(
                s,
                l,
                inp,
                place,
                members[t],
                ec,
                th,
                IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            )
            &&& (forall|ai: int|
                0 <= ai < num_acc ==> #[trigger] acc_elem_ok(plan, inp, members[0], g, t, ai))
        } by {
            lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
            assert forall|ai: int| 0 <= ai < num_acc implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g,
                t,
                ai,
            ) by {
                assert(0real * real_dy(plan.err.block_mag) == 0real && 0real * real_dy(
                    plan.err.eps_step,
                ) == 0real) by (nonlinear_arith);
            }
        }
    }
    assert(pipe_phase0_ok(l, place, plan, st, g)) by {
        reveal(pipe_phase0_threads_ok);
        reveal(pipe_phase0_bars_ok);
    }
    lemma_pipe_events_empty(s, l, inp, base, members[0], plan, st, g);
    g
}

/// Prove `plan.env.valid_at(s, l, inp, place, members[t], thread_eval_ctx(...))` from `pipe_ghost_ok`.
pub proof fn lemma_pipe_thread_env_valid(pctx: PipelineStepCtx, st: CtaState, g: PipeGhost, t: int)
    requires
        pctx.valid_env(),
        0 <= t < pctx.plan.rl.num_threads as int,
        pipe_ghost_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.members(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            st,
            g,
        ),
    ensures
        ({
            let members = pctx.members();
            let place = pctx.place();
            let ec = thread_eval_ctx(&pctx.vc.l, &pctx.vc.inp, &pctx.plan, g, t);
            &&& members.len() == pctx.plan.rl.num_threads as nat
            &&& placement::general_admissible(&pctx.vc.l, place)
            &&& pctx.plan.env.valid_at(&pctx.vc.s, &pctx.vc.l, &pctx.vc.inp, place, members[t], ec)
        }),
{
    lemma_pipeline_ctx_elim(pctx);
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let mem = pctx.vc.mem;
    let choices = pctx.vc.choices;
    let svc = pctx.vc.svc;
    let plan = &pctx.plan;
    let c = pctx.c;
    reveal(PipelinePlan::geo_valid);
    reveal(pipe_ghost_ok);
    reveal(binding);
    let members = pctx.members();
    let place = pctx.place();
    let _ = st.threads[t];
    let ec = thread_eval_ctx(l, inp, plan, g, t);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
    assert((ec.tile_k as int) * (num_iters as int) == (ec.k_limit as int));
    assert(ec.iter * ec.tile_k <= ec.k_limit) by (nonlinear_arith)
        requires
            0 <= ec.iter <= num_iters,
            ec.tile_k * num_iters == ec.k_limit,
    ;
    match plan.env.scale_bits {
        None => {},
        Some(sb) => {
            let factor = match plan.cs.epilogue {
                EpilogueOp::Scale { factor } => factor,
                EpilogueOp::Identity => CoreDy { m: 1, e: 0 },
            };
            let scale_abs = CoreDy {
                m: if factor.m < 0 {
                    (-factor.m) as i128
                } else {
                    factor.m
                },
                e: factor.e,
            };
            assert(abs(Storage::F32.decode(sb as int)) == real_dy(scale_abs)) by {
                lemma_dy_scale(factor);
                lemma_dy_scale(scale_abs);
                verimath_check::model_proofs::rounding::lemma_scale(factor.e as int);
                let tw = two(factor.e as int);
                if factor.m < 0 {
                    assert((factor.m as real) * tw <= 0real) by (nonlinear_arith)
                        requires
                            tw > 0real,
                            factor.m < 0,
                    ;
                    assert(-((factor.m as real) * tw) == (scale_abs.m as real) * tw)
                        by (nonlinear_arith)
                        requires
                            scale_abs.m as int == -factor.m,
                    ;
                } else {
                    assert((factor.m as real) * tw >= 0real) by (nonlinear_arith)
                        requires
                            tw > 0real,
                            factor.m >= 0,
                    ;
                    assert((factor.m as real) * tw == (scale_abs.m as real) * tw)
                        by (nonlinear_arith)
                        requires
                            scale_abs.m as int == factor.m,
                    ;
                }
            }
            assert forall|i: int| 0 <= i < ec.acc_words.len() implies {
                let w = #[trigger] ec.acc_words[i];
                let y = ec.scaled_words[i];
                &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
                &&& 0 <= y < 4294967296 && Storage::F32.finite(y)
                &&& mul_rn_f32(members[t].target_arch, w, sb as int) == ScalarResult::Finite(
                    set![y],
                )
                &&& ec.scaled_ideals[i] == ec.acc_ideals[i].mul(
                    Cut::point(Storage::F32.decode(sb as int)),
                )
            } by {
                assert(acc_elem_ok(plan, inp, members[0], g, t, i));
                let (r_loc, c_loc) = acc_local_coord(plan.kind, t, i as nat);
                let row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
                let col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
                let batch = cta_batch_prefix(plan.rl, members[0]);
                let exact_x = contraction_exact_real(
                    inp,
                    plan.cs.lhs_buf as int,
                    plan.cs.rhs_buf as int,
                    batch,
                    row,
                    col,
                    16 * g.acc_steps[t][i],
                );
                let y0 = lemma_dot_scale_step(
                    &plan.err,
                    l.target_arch,
                    plan.cs.bound_lhs,
                    plan.cs.bound_rhs,
                    plan.cs.out_dtype,
                    plan.cs.k_dim.max_val(),
                    plan.cs.abs_tol,
                    scale_abs,
                    sb as int,
                    g.acc_steps[t][i],
                    g.acc_words[t][i],
                    exact_x,
                );
                assert(mul_rn_f32(l.target_arch, g.acc_words[t][i], sb as int)
                    == ScalarResult::Finite(set![y0]));
                let y = ec.scaled_words[i];
                assert(set![y].contains(y) && set![y0].contains(y));
                assert(y == y0);
                lemma_layout(y0);
            }
        },
    }
}

proof fn lemma_pipe_pure_phase1(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
    pc: usize,
)
    requires
        pctx.plan.rl.valid(&pctx.vc.s, &pctx.vc.l, &pctx.plan.cs),
        placement::general_admissible(&pctx.vc.l, pctx.place()),
        0 <= t < pctx.plan.rl.num_threads as int,
        cta_state_shapes(post, pctx.plan.rl.num_threads as nat),
        pre.threads[t].pc == pc as nat,
        pctx.plan.is_pure_pc(pc),
        ({
            let plan = &pctx.plan;
            plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
                && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
                && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1
                < plan.wait_full_pc && plan.wait_full_pc + 1 < col_advance_pc(plan)
                && col_advance_pc(plan) <= plan.arrive_empty_pc && plan.arrive_empty_pc
                < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && pc
                != col_advance_pc(plan)
        }),
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            pre,
            g,
        ),
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < pctx.plan.rl.num_threads as int && u != t ==> post.threads[u]
                == pre.threads[u],
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barriers == pre.barriers
            && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor && post.vclock
            == pre.vclock && post.tma_acquired == pre.tma_acquired && post.pending_loads
            == pre.pending_loads && post.pending_stores == pre.pending_stores && post.bar_epoch
            == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history,
    ensures
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            post,
            g,
        ),
{
    let s = &pctx.vc.s;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let place = pctx.place();
    let lines = pctx.lines();
    let ctx0 = pctx.ctx0();
    let mem = pctx.vc.mem;
    let plan = &pctx.plan;
    let num_iters = pctx.num_iters();
    reveal(pipe_phase1_ok);
    lemma_ring_inv_frame(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        num_iters,
        g.k_col,
        g.ta,
        g.rem_arrive,
        g.col_end_vc,
        pre,
        post,
    );
    let _ = pre.threads[t];
    let _ = pre.threads[0];
    assert forall|u: int| 0 <= u < plan.rl.num_threads as int implies thread_passed_wait_full(
        lines,
        plan,
        post,
        u,
    ) == thread_passed_wait_full(lines, plan, pre, u) by {
        let _ = pre.threads[u];
    }
}

proof fn lemma_pipe_pure_post_inv(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
    pc: usize,
)
    requires
        pctx.plan.valid(&pctx.vc.s, &pctx.vc.p, &pctx.vc.l, pctx.lines()),
        placement::general_admissible(&pctx.vc.l, pctx.place()),
        0 <= t < pctx.plan.rl.num_threads as int,
        pctx.members().len() == pctx.plan.rl.num_threads as nat,
        pre.threads[t].pc == pc as nat,
        (pc as int) + 1 < pctx.lines().len(),
        pctx.plan.is_pure_pc(pc),
        pctx.common_inv(pre, g),
        cta_state_shapes(post, pctx.plan.rl.num_threads as nat),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].mem == pre.threads[t].mem,
        post.threads[t].r.len() == pre.threads[t].r.len(),
        post.threads[t].rd.len() == pre.threads[t].rd.len(),
        post.threads[t].p.len() == pre.threads[t].p.len(),
        post.threads[t].f.len() == pre.threads[t].f.len(),
        post.threads[t].h.len() == pre.threads[t].h.len(),
        pctx.plan.sym_at@[(pc + 1) as int].agrees(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.members()[t],
            thread_eval_ctx(&pctx.vc.l, &pctx.vc.inp, &pctx.plan, g, t),
            post.threads[t],
            IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
        ),
        forall|u: int|
            0 <= u < pctx.plan.rl.num_threads as int && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u],
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barriers == pre.barriers
            && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor && post.vclock
            == pre.vclock && post.tma_acquired == pre.tma_acquired && post.pending_loads
            == pre.pending_loads && post.pending_stores == pre.pending_stores && post.pending_wgmmas
            == pre.pending_wgmmas && post.bar_epoch == pre.bar_epoch && post.block_branch_history
            == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
            && post.wg_branch_history == pre.wg_branch_history && post.events == pre.events
            && post.global_ideal == pre.global_ideal,
    ensures
        pctx.common_inv(post, g),
{
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let place = pctx.place();
    let lines = pctx.lines();
    let members = pctx.members();
    let mem = pctx.vc.mem;
    let plan = &pctx.plan;
    let num_iters = pctx.num_iters();
    assert(g.phase <= 1) by {
        reveal(pipe_ghost_ok);
    }
    assert(pc != compute_last_pc(plan) && plan.wait_full_pc + 1 < compute_last_pc(plan)
        && compute_last_pc(plan) < plan.arrive_empty_pc) by {
        reveal(PipelinePlan::compute_valid);
        match &plan.compute {
            ComputeSites::Wgmma { wait_pc, .. } => {
                assert(is_compute_pc(&plan.compute, *wait_pc));
            },
            ComputeSites::Mma { steps, .. } => {
                assert(steps@.len() >= 1) by (nonlinear_arith)
                    requires
                        match plan.kind {
                            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => (m_panels == 1
                                || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels
                                == 4) && (k_steps == 1 || k_steps == 2 || k_steps == 4)
                                && steps@.len() == (m_panels as nat) * (n_panels as nat) * (
                            k_steps as nat),
                            PipelineKind::WgmmaSs { .. } => false,
                        },
                ;
                let last_i = steps@.len() - 1;
                assert(is_compute_pc(&plan.compute, steps@[last_i].pc));
            },
        }
    }
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g)) by {
        reveal(PipelinePlan::sites_valid);
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    if g.phase == 0 {
        assert(pre.threads.len() == plan.rl.num_threads as nat) by {
            reveal(pipe_ghost_ok);
        }
        assert(plan.init_sites@.len() >= 4 && plan.init_br_pc < plan.init_sites@[0].pc
            && plan.init_sites@[0].pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
            && plan.init_join_pc < plan.barsync_pc && plan.rl.stages >= 2 && (forall|i: int|
            0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc != pc)) by {
            reveal(PipelinePlan::geo_valid);
            reveal(PipelinePlan::sites_valid);
            assert forall|i: int| 0 <= i < plan.init_sites@.len() implies (
            #[trigger] plan.init_sites@[i]).pc != pc by {
                if plan.init_sites@[i].pc == pc {
                    assert(exists|j: int|
                        0 <= j < plan.init_sites@.len() && (#[trigger] plan.init_sites@[j]).pc
                            == pc);
                }
            }
        }
        lemma_pipe_phase0_pc_frame(l, place, plan, pre, post, g, t, pc as nat);
    } else {
        assert(plan.rl.valid(s, l, &plan.cs)) by {
            reveal(PipelinePlan::geo_valid);
        }
        assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
            && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
            && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1
            < plan.wait_full_pc && plan.wait_full_pc + 1 < col_advance_pc(plan) && col_advance_pc(
            plan,
        ) <= plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
            < plan.loop_exit_pc && pc != col_advance_pc(plan)) by {
            reveal(PipelinePlan::sites_valid);
            reveal(PipelinePlan::compute_valid);
            match &plan.compute {
                ComputeSites::Wgmma { wait_pc, .. } => {
                    assert(is_compute_pc(&plan.compute, *wait_pc));
                },
                ComputeSites::Mma { loads, .. } => {
                    assert(is_compute_pc(&plan.compute, loads@[0].pc));
                },
            }
        }
        lemma_pipe_pure_phase1(pctx, pre, post, g, t, pc);
    }
    assert(plan.store_sites@.len() == plan.kind.num_acc()) by {
        reveal(PipelinePlan::sites_valid);
    }
    if pc as nat > plan.loop_exit_pc as nat {
        let num_acc = plan.kind.num_acc() as int;
        assert(store_sites_sorted(plan.store_sites@)) by {
            reveal(PipelinePlan::sites_valid);
        }
        lemma_store_sites_sorted_elim(plan.store_sites@);
        assert(forall|i: int| 0 <= i < num_acc ==> (#[trigger] plan.store_sites@[i]).pc != pc);
        lemma_stores_before_step(plan.store_sites@, num_acc, pc as nat, None);
    }
    assert(pre.threads.len() == plan.rl.num_threads as nat) by {
        reveal(pipe_ghost_ok);
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g);
}

/// Pure straight-line step (`plan.is_pure_pc(pc)`) preserving `pipe_common_inv`,
/// proving both existence (`cta_step_single_thread`) and uniqueness (`p2 == post`).
pub proof fn lemma_pipe_step_pure(
    pctx: PipelineStepCtx,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (post: CtaState)
    requires
        pctx.valid_env(),
        0 <= t < pctx.plan.rl.num_threads as int,
        pctx.common_inv(pre, g),
        pctx.plan.is_pure_pc(pre.threads[t].pc as usize),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            pctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let lines = pctx.lines();
            let members = pctx.members();
            let place = pctx.place();
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& pctx.common_inv(post, g)
            &&& (forall|u: int|
                0 <= u < members.len() && u != t ==> post.threads[u] == pre.threads[u]
                    && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                    == pre.packed_regs[u])
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group
                == pre.next_wgmma_group && post.wgmma_seen_fence == pre.wgmma_seen_fence
                && post.wgmma_unfenced_f == mark_unfenced_f(
                pre.wgmma_unfenced_f,
                t,
                lines[pre.threads[t].pc as int]->Inst_inst,
            ) && post.wgmma_unfenced_r == mark_unfenced_r(
                pre.wgmma_unfenced_r,
                t,
                lines[pre.threads[t].pc as int]->Inst_inst,
            ) && (forall|rid: u32|
                (rid as int) < pre.threads[t].r.len() && inst_dst_r(
                    lines[pre.threads[t].pc as int]->Inst_inst,
                ) != Some(rid) ==> post.threads[t].r[rid as int] == pre.threads[t].r[rid as int])
                && (forall|rid: u32, half: int|
                inst_dst_r(lines[pre.threads[t].pc as int]->Inst_inst) != Some(rid)
                    ==> #[trigger] post.packed_regs[t].get((rid, half)) == pre.packed_regs[t].get(
                    (rid, half),
                )) && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
                && post.pending_loads == pre.pending_loads
        }),
{
    lemma_pipeline_ctx_elim(pctx);
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let plan = &pctx.plan;
    let lines = pctx.lines();
    let members = pctx.members();
    let place = pctx.place();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_pipe_thread_env_valid(pctx, pre, g, t);
    assert(pre.threads[t].pc < lines.len() && lines.len() == plan.sym_at@.len() && pre.threads[t].pc
        < plan.ret_pc as nat && pre.threads[t].pc < usize::MAX as nat) by {
        reveal(PipelinePlan::sites_valid);
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc as usize;
    assert(pc as nat == pre.threads[t].pc);
    assert((pc as int) + 1 < lines.len() && pure_line_at(
        l,
        plan.env,
        lines[pc as int],
        plan.sym_at@[pc as int],
        plan.next_sym_after(pc),
        (pc as int) >= (plan.loop_exit_pc as int),
    )) by {
        reveal(PipelinePlan::pure_lines_valid);
    }
    let ec = thread_eval_ctx(l, inp, plan, g, t);
    assert(ec.acc_words.len() == plan.kind.num_acc() && ec.acc_ideals.len() == plan.kind.num_acc())
        by {
        reveal(pipe_ghost_ok);
    }
    assert(plan.env.num_threads == plan.rl.num_threads && plan.env.tile_m == plan.rl.tile_m
        && plan.env.tile_n == plan.rl.tile_n) by {
        reveal(PipelinePlan::geo_valid);
    }
    assert((ec.acc_words.len() as int) * (plan.env.num_threads as int) == (plan.env.tile_m as int)
        * (plan.env.tile_n as int)) by (nonlinear_arith)
        requires
            ec.acc_words.len() == plan.kind.num_acc(),
            plan.env.num_threads == plan.rl.num_threads,
            plan.env.tile_m == plan.rl.tile_m && plan.env.tile_n == plan.rl.tile_n,
            match plan.kind {
                PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m
                    == 64 && plan.rl.tile_n == n_dim && n_dim % 2 == 0 && plan.kind.num_acc() == (
                n_dim / 2) as nat,
                PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32
                    && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels
                    && plan.kind.num_acc() == 4 * (m_panels as nat) * (n_panels as nat),
            },
    ;
    let post = {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
        lemma_pure_line_cta(
            s,
            l,
            inp,
            place,
            lines,
            members,
            pre,
            t,
            plan.env,
            ec,
            plan.sym_at@[pc as int],
            plan.next_sym_after(pc),
            (pc as int) >= (plan.loop_exit_pc as int),
        )
    };
    let post_iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    if pc + 1 == plan.loop_hdr_pc {
        assert(sym_entry_compat(plan.pre_loop_sym, plan.sym_at@[plan.loop_hdr_pc as int])) by {
            reveal(PipelinePlan::sites_valid);
        }
        assert(ec.iter == 0 && (forall|ai: int|
            0 <= ai < plan.kind.num_acc() ==> ec.acc_words[ai] == 0 && ec.acc_ideals[ai]
                == Cut::point(0real) && !ec.acc_has_override[ai])) by {
            reveal(PipelinePlan::sites_valid);
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
            assert(pre.threads[t].pc < plan.loop_hdr_pc && g.t_iter[t] == 0);
        }
        lemma_sym_entry_agrees(
            plan.pre_loop_sym,
            plan.sym_at@[plan.loop_hdr_pc as int],
            s,
            l,
            inp,
            place,
            members[t],
            ec,
            post.threads[t],
            post_iv,
        );
    }
    lemma_pipe_pure_post_inv(pctx, pre, post, g, t, pc);
    post
}

proof fn lemma_pipe_ctrl_phase1_same_iter(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
    pc: nat,
)
    requires
        pctx.plan.rl.valid(&pctx.vc.s, &pctx.vc.l, &pctx.plan.cs),
        placement::general_admissible(&pctx.vc.l, pctx.place()),
        0 <= t < pctx.plan.rl.num_threads as int,
        cta_state_shapes(post, pctx.plan.rl.num_threads as nat),
        g.t_iter.len() == pctx.plan.rl.num_threads as nat,
        pre.threads[t].pc == pc,
        ({
            let plan = &pctx.plan;
            &&& plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
                && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
                && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
                < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
                && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1
                < plan.wait_full_pc && plan.wait_full_pc + 1 < col_advance_pc(plan)
                && col_advance_pc(plan) <= plan.arrive_empty_pc && plan.arrive_empty_pc
                < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
            &&& (pc == plan.loop_hdr_pc || pc == plan.loop_br_pc || pc == plan.prod_br_pc || pc
                == plan.wait_empty_pc - 1 || pc == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc
                || pc == plan.wait_full_pc - 1 || pc == plan.wait_full_pc + 1 || pc
                == plan.loop_exit_pc)
        }),
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            pre,
            g,
        ),
        post.threads == pre.threads.update(t, spec_with_pc(pre.threads[t], post.threads[t].pc)),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barriers == pre.barriers
            && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor && post.vclock
            == pre.vclock && post.tma_acquired == pre.tma_acquired && post.pending_loads
            == pre.pending_loads && post.pending_stores == pre.pending_stores && post.bar_epoch
            == pre.bar_epoch && post.block_branch_history == pre.block_branch_history,
        ({
            let plan = &pctx.plan;
            let lines = pctx.lines();
            let inp = &pctx.vc.inp;
            let num_iters = pctx.num_iters();
            &&& (pc == plan.loop_hdr_pc ==> post.threads[t].pc == pc + 1 && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history)
            &&& (pc == plan.loop_br_pc ==> {
                let cond = g.t_iter[t] * (plan.rl.tile_k as nat) < plan.cs.k_dim.eval(inp) as nat;
                let is_wgmma = plan.kind is WgmmaSs;
                &&& post.threads[t].pc == (if cond {
                    pc + 1
                } else {
                    plan.loop_exit_pc as nat
                })
                &&& post.warp_branch_history == (if !is_wgmma {
                    pre.warp_branch_history.update(t, pre.warp_branch_history[t].push((pc, !cond)))
                } else {
                    pre.warp_branch_history
                })
                &&& post.wg_branch_history == (if is_wgmma {
                    pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc, !cond)))
                } else {
                    pre.wg_branch_history
                })
            })
            &&& (pc == plan.prod_br_pc ==> post.threads[t].pc == (if t == 0 {
                pc + 1
            } else {
                plan.prod_join_pc as nat
            }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_empty_pc - 1 ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_empty_pc + 1 ==> {
                let wp = wait_pred_at(lines, plan.wait_empty_pc);
                let ok = pre.threads[t].p[wp.id as int] == Some(true);
                post.threads[t].pc == (if ok {
                    pc + 1
                } else {
                    (plan.wait_empty_pc - 1) as nat
                }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                    == pre.wg_branch_history
            })
            &&& (pc == plan.prod_join_pc ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_full_pc - 1 ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_full_pc + 1 ==> {
                let wp = wait_pred_at(lines, plan.wait_full_pc);
                let ok = pre.threads[t].p[wp.id as int] == Some(true);
                post.threads[t].pc == (if ok {
                    pc + 1
                } else {
                    (plan.wait_full_pc - 1) as nat
                }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                    == pre.wg_branch_history
            })
            &&& (pc == plan.loop_exit_pc ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (plan.cs.k_dim.eval(inp) as nat) == num_iters * (plan.rl.tile_k as nat)
            &&& g.t_iter[t] <= num_iters && g.k_col <= num_iters
        }),
    ensures
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            post,
            g,
        ),
{
    let s = &pctx.vc.s;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let place = pctx.place();
    let lines = pctx.lines();
    let ctx0 = pctx.ctx0();
    let mem = pctx.vc.mem;
    let plan = &pctx.plan;
    let num_iters = pctx.num_iters();
    reveal(pipe_phase1_ok);
    lemma_ring_inv_frame(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        num_iters,
        g.k_col,
        g.ta,
        g.rem_arrive,
        g.col_end_vc,
        pre,
        post,
    );
    let _ = pre.threads[t];
    let _ = pre.threads[0];
    assert forall|u: int| 0 <= u < plan.rl.num_threads as int implies thread_passed_wait_full(
        lines,
        plan,
        post,
        u,
    ) == thread_passed_wait_full(lines, plan, pre, u) by {
        let _ = pre.threads[u];
    }
    if pc == plan.loop_br_pc as nat {
        let k = g.t_iter[t];
        assert((k * (plan.rl.tile_k as nat) < num_iters * (plan.rl.tile_k as nat)) <==> (k
            < num_iters)) by (nonlinear_arith)
            requires
                plan.rl.tile_k >= 16,
        ;
        reveal(expected_branch_hist);
        let old_h = expected_branch_hist(plan.loop_br_pc, k, false, false, true);
        if k < num_iters {
            assert(old_h.push((pc, false)) =~= expected_branch_hist(
                plan.loop_br_pc,
                k,
                true,
                false,
                true,
            ));
        } else {
            assert(old_h.push((pc, true)) =~= expected_branch_hist(
                plan.loop_br_pc,
                k,
                false,
                true,
                true,
            ));
        }
    }
}

proof fn lemma_pipe_ctrl_phase1_backedge(
    pctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
)
    requires
        pctx.plan.rl.valid(&pctx.vc.s, &pctx.vc.l, &pctx.plan.cs),
        placement::general_admissible(&pctx.vc.l, pctx.place()),
        0 <= t < pctx.plan.rl.num_threads as int,
        cta_state_shapes(post, pctx.plan.rl.num_threads as nat),
        g.t_iter.len() == pctx.plan.rl.num_threads as nat,
        pre.threads[t].pc == pctx.plan.loop_back_pc as nat,
        ({
            let plan = &pctx.plan;
            plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
                && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
                && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
                < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
                && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1
                < plan.wait_full_pc && plan.wait_full_pc + 1 < col_advance_pc(plan)
                && col_advance_pc(plan) <= plan.arrive_empty_pc && plan.arrive_empty_pc
                < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
        }),
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            pre,
            g,
        ),
        g2 == (PipeGhost { t_iter: g.t_iter.update(t, g.t_iter[t] + 1), ..g }),
        post.threads == pre.threads.update(
            t,
            spec_with_pc(pre.threads[t], pctx.plan.loop_hdr_pc as nat),
        ),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barriers == pre.barriers
            && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor && post.vclock
            == pre.vclock && post.tma_acquired == pre.tma_acquired && post.pending_loads
            == pre.pending_loads && post.pending_stores == pre.pending_stores && post.bar_epoch
            == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history,
    ensures
        pipe_phase1_ok(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.lines(),
            pctx.ctx0(),
            pctx.vc.mem,
            &pctx.plan,
            pctx.num_iters(),
            post,
            g2,
        ),
{
    let s = &pctx.vc.s;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let place = pctx.place();
    let lines = pctx.lines();
    let ctx0 = pctx.ctx0();
    let mem = pctx.vc.mem;
    let plan = &pctx.plan;
    let num_iters = pctx.num_iters();
    reveal(pipe_phase1_ok);
    lemma_ring_inv_frame(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        num_iters,
        g.k_col,
        g.ta,
        g.rem_arrive,
        g.col_end_vc,
        pre,
        post,
    );
    let _ = pre.threads[t];
    let _ = pre.threads[0];
    let k = g.t_iter[t];
    let stgs = plan.rl.stages as nat;
    assert(g.k_col > 0 && k == (g.k_col - 1) as nat && g2.t_iter[t] == g.k_col);
    assert(!thread_passed_wait_full(lines, plan, post, t));
    assert forall|u: int|
        0 <= u < plan.rl.num_threads as int && g2.t_iter[u] == g2.k_col && thread_passed_wait_full(
            lines,
            plan,
            post,
            u,
        ) implies g.t_iter[u] == g.k_col && thread_passed_wait_full(lines, plan, pre, u) by {
        assert(u != t);
        let _ = pre.threads[u];
    }
    assert forall|si: nat| si < stgs implies {
        &&& full_cursor_expected(k, true, stgs, si) == full_cursor_expected(k + 1, false, stgs, si)
        &&& (t == 0 ==> empty_cursor_expected(k, true, stgs, si) == empty_cursor_expected(
            k + 1,
            false,
            stgs,
            si,
        ))
    } by {
        lemma_slot_laps_step(k, stgs, si);
    }
    assert(expected_branch_hist(plan.loop_br_pc, k, true, false, true) =~= expected_branch_hist(
        plan.loop_br_pc,
        k + 1,
        false,
        false,
        true,
    ) && expected_branch_hist(plan.loop_br_pc, k, true, false, false) =~= expected_branch_hist(
        plan.loop_br_pc,
        k + 1,
        false,
        false,
        false,
    )) by {
        reveal(expected_branch_hist);
    }
}

/// Raw control-flow execution + symbolic agreement + uniqueness helper for `lemma_pipe_step_ctrl`.
proof fn lemma_pipe_ctrl_raw(pctx: PipelineStepCtx, pre: CtaState, g: PipeGhost, t: int) -> (res: (
    CtaState,
    PipeGhost,
))
    requires
        pctx.plan.valid(&pctx.vc.s, &pctx.vc.p, &pctx.vc.l, pctx.lines()),
        placement::general_admissible(&pctx.vc.l, pctx.place()),
        0 <= t < pctx.plan.rl.num_threads as int,
        pctx.members().len() == pctx.plan.rl.num_threads as nat,
        pctx.members()[t].coords.tid_x as int == t,
        cta_state_shapes(pre, pctx.plan.rl.num_threads as nat),
        g.t_iter.len() == pctx.plan.rl.num_threads as nat,
        ({
            let plan = &pctx.plan;
            let pc = pre.threads[t].pc;
            pc == plan.init_br_pc || pc == plan.init_join_pc || pc == plan.loop_hdr_pc || pc
                == plan.loop_br_pc || pc == plan.prod_br_pc || pc == plan.wait_empty_pc - 1 || pc
                == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc || pc == plan.wait_full_pc - 1
                || pc == plan.wait_full_pc + 1 || pc == plan.loop_back_pc || pc == plan.loop_exit_pc
        }),
        pctx.plan.sym_at@[pre.threads[t].pc as int].agrees(
            &pctx.vc.s,
            &pctx.vc.l,
            &pctx.vc.inp,
            pctx.place(),
            pctx.members()[t],
            thread_eval_ctx(&pctx.vc.l, &pctx.vc.inp, &pctx.plan, g, t),
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
        ),
        pre.threads[t].pc == pctx.plan.wait_empty_pc + 1 ==> pre.threads[t].p[wait_pred_at(
            pctx.lines(),
            pctx.plan.wait_empty_pc,
        ).id as int] is Some,
        pre.threads[t].pc == pctx.plan.wait_full_pc + 1 ==> pre.threads[t].p[wait_pred_at(
            pctx.lines(),
            pctx.plan.wait_full_pc,
        ).id as int] is Some,
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let place = pctx.place();
            let lines = pctx.lines();
            let members = pctx.members();
            let plan = &pctx.plan;
            let (post, g2) = res;
            let pc = pre.threads[t].pc;
            let is_wgmma = plan.kind is WgmmaSs;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post)
            &&& g2 == (if pc == plan.loop_back_pc as nat {
                PipeGhost { t_iter: g.t_iter.update(t, g.t_iter[t] + 1), ..g }
            } else {
                g
            })
            &&& post == CtaState {
                threads: pre.threads.update(t, spec_with_pc(pre.threads[t], post.threads[t].pc)),
                warp_branch_history: post.warp_branch_history,
                wg_branch_history: post.wg_branch_history,
                ..pre
            }
            &&& plan.sym_at@[post.threads[t].pc as int].agrees(
                s,
                l,
                inp,
                place,
                members[t],
                thread_eval_ctx(l, inp, plan, g2, t),
                post.threads[t],
                IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
            )
            &&& (pc == plan.init_br_pc ==> post.threads[t].pc == (if t == 0 {
                pc + 1
            } else {
                plan.init_join_pc as nat
            }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.init_join_pc ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.loop_hdr_pc ==> post.threads[t].pc == pc + 1 && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history)
            &&& (pc == plan.loop_br_pc ==> {
                let cond = g.t_iter[t] * (plan.rl.tile_k as nat) < plan.cs.k_dim.eval(inp) as nat;
                &&& post.threads[t].pc == (if cond {
                    pc + 1
                } else {
                    plan.loop_exit_pc as nat
                })
                &&& post.warp_branch_history == (if !is_wgmma {
                    pre.warp_branch_history.update(t, pre.warp_branch_history[t].push((pc, !cond)))
                } else {
                    pre.warp_branch_history
                })
                &&& post.wg_branch_history == (if is_wgmma {
                    pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc, !cond)))
                } else {
                    pre.wg_branch_history
                })
            })
            &&& (pc == plan.prod_br_pc ==> post.threads[t].pc == (if t == 0 {
                pc + 1
            } else {
                plan.prod_join_pc as nat
            }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_empty_pc - 1 ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_empty_pc + 1 ==> {
                let wp = wait_pred_at(lines, plan.wait_empty_pc);
                let ok = pre.threads[t].p[wp.id as int] == Some(true);
                post.threads[t].pc == (if ok {
                    pc + 1
                } else {
                    (plan.wait_empty_pc - 1) as nat
                }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                    == pre.wg_branch_history
            })
            &&& (pc == plan.prod_join_pc ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_full_pc - 1 ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.wait_full_pc + 1 ==> {
                let wp = wait_pred_at(lines, plan.wait_full_pc);
                let ok = pre.threads[t].p[wp.id as int] == Some(true);
                post.threads[t].pc == (if ok {
                    pc + 1
                } else {
                    (plan.wait_full_pc - 1) as nat
                }) && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                    == pre.wg_branch_history
            })
            &&& (pc == plan.loop_back_pc ==> post.threads[t].pc == plan.loop_hdr_pc as nat
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
            &&& (pc == plan.loop_exit_pc ==> post.threads[t].pc == pc + 1
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history)
        }),
{
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let place = pctx.place();
    let lines = pctx.lines();
    let members = pctx.members();
    let plan = &pctx.plan;
    let th = pre.threads[t];
    let pc = th.pc;
    let ctx = members[t];
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let ec = thread_eval_ctx(l, inp, plan, g, t);
    assert(pc < lines.len() && lines[pc as int] !is Inst && lines[pc as int] !is Ret
        && plan.init_br_pc < plan.init_join_pc && plan.init_join_pc < plan.loop_hdr_pc
        && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1 < plan.prod_join_pc
        && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1 < plan.loop_back_pc
        && plan.loop_back_pc < plan.loop_exit_pc) by {
        reveal(PipelinePlan::sites_valid);
    }
    let next_th = match lines[pc as int] {
        FlatPtxLine::Label { .. } => spec_with_pc(th, pc + 1),
        FlatPtxLine::Branch { target_label } => spec_with_pc(
            th,
            spec_find_label(lines, target_label)->Some_0,
        ),
        FlatPtxLine::BranchIf { pred, negated, target_label } => {
            let b = spec_current_p(th, pred)->Ok_0;
            let take = if negated {
                !b
            } else {
                b
            };
            if take {
                spec_with_pc(th, spec_find_label(lines, target_label)->Some_0)
            } else {
                spec_with_pc(th, pc + 1)
            }
        },
        _ => th,
    };
    let (next_bh, next_wh, next_wgh) = match lines[pc as int] {
        FlatPtxLine::BranchIf { pred, negated, .. } => {
            lemma_plan_branch_controls(plan, s, p, l, lines, pc as int, CollectiveScope::Block);
            lemma_plan_branch_controls(plan, s, p, l, lines, pc as int, CollectiveScope::Warp);
            lemma_plan_branch_controls(plan, s, p, l, lines, pc as int, CollectiveScope::Warpgroup);
            let b = spec_current_p(th, pred)->Ok_0;
            let take = if negated {
                !b
            } else {
                b
            };
            (
                pre.block_branch_history,
                if branch_controls_scope(lines, pc as int, CollectiveScope::Warp) {
                    pre.warp_branch_history.update(t, pre.warp_branch_history[t].push((pc, take)))
                } else {
                    pre.warp_branch_history
                },
                if branch_controls_scope(lines, pc as int, CollectiveScope::Warpgroup) {
                    pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc, take)))
                } else {
                    pre.wg_branch_history
                },
            )
        },
        _ => (pre.block_branch_history, pre.warp_branch_history, pre.wg_branch_history),
    };
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        block_branch_history: next_bh,
        warp_branch_history: next_wh,
        wg_branch_history: next_wgh,
        ..pre
    };
    let g2 = if pc == plan.loop_back_pc as nat {
        PipeGhost { t_iter: g.t_iter.update(t, g.t_iter[t] + 1), ..g }
    } else {
        g
    };
    assert(spec_step(lines, ctx, th) == StepOutcome::Next(next_th)) by {
        reveal(PipelinePlan::sites_valid);
        if lines[pc as int] is BranchIf {
            reveal(SymRegFile::agrees);
            let pred = lines[pc as int]->BranchIf_pred;
            assert(th.p[pred.id as int] is Some);
        }
    }
    assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t) && forall|
        p2: CtaState,
    | #[trigger]
        cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post) by {
        reveal(cta_step_single_thread);
        assert(pre.events.update(t, pre.events[t]) =~= pre.events);
        assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    }
    assert(pc == plan.init_br_pc || pc == plan.prod_br_pc || pc == plan.loop_br_pc ==> {
        let pred = lines[pc as int]->BranchIf_pred;
        let _ = plan.sym_at@[pc as int].p@[pred.id as int];
        th.p[pred.id as int] == eval_sym_pred(ctx, ec, plan.sym_at@[pc as int].p@[pred.id as int])
    }) by {
        reveal(PipelinePlan::sites_valid);
        reveal(SymRegFile::agrees);
    }
    lemma_sym_agrees_with_pc(
        plan.sym_at@[pc as int],
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        th,
        next_th.pc,
        iv,
    );
    if pc == plan.loop_back_pc as nat {
        assert(ec.stages >= 2 && sym_backedge_compat(
            plan.sym_at@[plan.loop_back_pc as int],
            plan.sym_at@[plan.loop_hdr_pc as int],
        ) && next_th.pc == plan.loop_hdr_pc as nat) by {
            reveal(PipelinePlan::geo_valid);
            reveal(PipelinePlan::sites_valid);
        }
        lemma_sym_backedge_agrees(
            plan.sym_at@[plan.loop_back_pc as int],
            plan.sym_at@[plan.loop_hdr_pc as int],
            s,
            l,
            inp,
            place,
            ctx,
            ec,
            next_th,
            iv,
        );
        assert(thread_eval_ctx(l, inp, plan, g2, t) == SymEvalCtx { iter: ec.iter + 1, ..ec });
    } else {
        assert(sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[next_th.pc as int])) by {
            reveal(PipelinePlan::sites_valid);
        }
        lemma_sym_subsumes_agrees(
            plan.sym_at@[pc as int],
            plan.sym_at@[next_th.pc as int],
            s,
            l,
            inp,
            place,
            ctx,
            ec,
            next_th,
            iv,
        );
    }
    assert((pc == plan.init_br_pc ==> next_th.pc == (if t == 0 {
        pc + 1
    } else {
        plan.init_join_pc as nat
    })) && (pc == plan.init_join_pc ==> next_th.pc == pc + 1) && (pc == plan.loop_hdr_pc
        ==> next_th.pc == pc + 1) && (pc == plan.loop_br_pc ==> {
        let cond = g.t_iter[t] * (plan.rl.tile_k as nat) < plan.cs.k_dim.eval(inp) as nat;
        let is_wgmma = plan.kind is WgmmaSs;
        &&& next_th.pc == (if cond {
            pc + 1
        } else {
            plan.loop_exit_pc as nat
        })
        &&& post.warp_branch_history == (if !is_wgmma {
            pre.warp_branch_history.update(t, pre.warp_branch_history[t].push((pc, !cond)))
        } else {
            pre.warp_branch_history
        })
        &&& post.wg_branch_history == (if is_wgmma {
            pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc, !cond)))
        } else {
            pre.wg_branch_history
        })
    }) && (pc == plan.prod_br_pc ==> next_th.pc == (if t == 0 {
        pc + 1
    } else {
        plan.prod_join_pc as nat
    })) && (pc == plan.wait_empty_pc - 1 ==> next_th.pc == pc + 1) && (pc == plan.wait_empty_pc + 1
        ==> {
        let wp = wait_pred_at(lines, plan.wait_empty_pc);
        let ok = th.p[wp.id as int] == Some(true);
        next_th.pc == (if ok {
            pc + 1
        } else {
            (plan.wait_empty_pc - 1) as nat
        })
    }) && (pc == plan.prod_join_pc ==> next_th.pc == pc + 1) && (pc == plan.wait_full_pc - 1
        ==> next_th.pc == pc + 1) && (pc == plan.wait_full_pc + 1 ==> {
        let wp = wait_pred_at(lines, plan.wait_full_pc);
        let ok = th.p[wp.id as int] == Some(true);
        next_th.pc == (if ok {
            pc + 1
        } else {
            (plan.wait_full_pc - 1) as nat
        })
    }) && (pc == plan.loop_exit_pc ==> next_th.pc == pc + 1)) by {
        reveal(PipelinePlan::sites_valid);
    }
    (post, g2)
}

/// Shared phase-0 frame helper for any non-init, non-fence, non-barsync thread step.
proof fn lemma_pipe_phase0_pc_frame(
    l: &CoreLaunch,
    place: Placement,
    plan: &PipelinePlan,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
    pc: nat,
)
    requires
        0 <= t < plan.rl.num_threads as int,
        pre.threads.len() == plan.rl.num_threads as nat,
        post.threads.len() == plan.rl.num_threads as nat,
        pre.threads[t].pc == pc,
        pc != plan.init_fence_pc as nat,
        pc != plan.barsync_pc as nat,
        plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
            && plan.init_join_pc < plan.barsync_pc,
        forall|i: int|
            0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc as nat != pc,
        pipe_phase0_ok(l, place, plan, pre, g),
        post.threads[t].pc == pc + 1 || (t > 0 && pc == plan.init_br_pc as nat && post.threads[t].pc
            == plan.init_join_pc as nat),
        t > 0 && pc == plan.init_br_pc as nat ==> post.threads[t].pc == plan.init_join_pc as nat,
        forall|u: int|
            0 <= u < plan.rl.num_threads as int && u != t ==> post.threads[u] == pre.threads[u],
        post.pending_loads == pre.pending_loads && post.pending_wgmmas == pre.pending_wgmmas
            && post.smem == pre.smem && post.smem_last_write == pre.smem_last_write
            && post.smem_last_reads == pre.smem_last_reads && post.smem_tma_sync
            == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.bar_epoch
            == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.consumer_cursor == pre.consumer_cursor && post.barriers
            == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock && post.vclock == pre.vclock,
    ensures
        pipe_phase0_ok(l, place, plan, post, g),
{
    assert(pipe_phase0_bars_ok(l, place, plan, post, g)) by {
        reveal(pipe_phase0_bars_ok);
    }
    assert(pipe_phase0_threads_ok(plan, post, g)) by {
        reveal(pipe_phase0_threads_ok);
        let _ = pre.threads[t];
        let _ = pre.threads[0];
        let n = plan.rl.num_threads as nat;
        let stgs = plan.rl.stages as nat;
        assert forall|u: int| 0 <= u < n implies pipe_phase0_thread_ok(
            plan,
            post,
            #[trigger] post.threads[u],
            g,
            u,
        ) by {
            let _ = pre.threads[u];
        }
        assert(g.init_fenced <==> post.threads[0].pc > plan.init_fence_pc);
        assert forall|si: nat| si < stgs implies #[trigger] phase0_init_full_ok(
            plan,
            post.threads[0].pc,
            g,
            si,
        ) by {
            assert(phase0_init_full_ok(plan, pre.threads[0].pc, g, si));
            if g.init_full.contains(si) {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < pre.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < post.threads[0].pc);
            }
            if exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
                    && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                    < post.threads[0].pc {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < post.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < pre.threads[0].pc);
            }
        }
        assert forall|si: nat| si < stgs implies #[trigger] phase0_init_empty_ok(
            plan,
            post.threads[0].pc,
            g,
            si,
        ) by {
            assert(phase0_init_empty_ok(plan, pre.threads[0].pc, g, si));
            if g.init_empty.contains(si) {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < pre.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < post.threads[0].pc);
            }
            if exists|i: int|
                0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
                    && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                    < post.threads[0].pc {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < post.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < pre.threads[0].pc);
            }
        }
    }
}

/// Control-flow step (`Label`, `Branch`, or any of the 5 `BranchIf` sites in `PipelinePlan`)
/// preserving `pipe_common_inv`, proving existence and uniqueness.
pub proof fn lemma_pipe_step_ctrl(
    pctx: PipelineStepCtx,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (res: (CtaState, PipeGhost))
    requires
        pctx.valid_env(),
        0 <= t < pctx.plan.rl.num_threads as int,
        pctx.common_inv(pre, g),
        ({
            let plan = &pctx.plan;
            let pc = pre.threads[t].pc;
            pc == plan.init_br_pc || pc == plan.init_join_pc || pc == plan.loop_hdr_pc || pc
                == plan.loop_br_pc || pc == plan.prod_br_pc || pc == plan.wait_empty_pc - 1 || pc
                == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc || pc == plan.wait_full_pc - 1
                || pc == plan.wait_full_pc + 1 || pc == plan.loop_back_pc || pc == plan.loop_exit_pc
        }),
    ensures
        ({
            let s = &pctx.vc.s;
            let l = &pctx.vc.l;
            let inp = &pctx.vc.inp;
            let plan = &pctx.plan;
            let (post, g2) = res;
            let lines = pctx.lines();
            let members = pctx.members();
            let place = pctx.place();
            let num_iters = pctx.num_iters();
            let pc = pre.threads[t].pc;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post)
            &&& pctx.common_inv(post, g2)
            &&& g2 == (if pc == plan.loop_back_pc as nat {
                PipeGhost { t_iter: g.t_iter.update(t, g.t_iter[t] + 1), ..g }
            } else {
                g
            })
            &&& post.threads == pre.threads.update(
                t,
                spec_with_pc(pre.threads[t], post.threads[t].pc),
            )
            &&& (pc == plan.init_br_pc ==> post.threads[t].pc == (if t == 0 {
                pc + 1
            } else {
                plan.init_join_pc as nat
            }))
            &&& (pc == plan.init_join_pc ==> post.threads[t].pc == pc + 1)
            &&& (pc == plan.loop_hdr_pc ==> post.threads[t].pc == pc + 1)
            &&& (pc == plan.loop_br_pc ==> post.threads[t].pc == (if g.t_iter[t] < num_iters {
                pc + 1
            } else {
                plan.loop_exit_pc as nat
            }))
            &&& (pc == plan.prod_br_pc ==> post.threads[t].pc == (if t == 0 {
                pc + 1
            } else {
                plan.prod_join_pc as nat
            }))
            &&& (pc == plan.wait_empty_pc - 1 ==> post.threads[t].pc == pc + 1)
            &&& (pc == plan.wait_empty_pc + 1 ==> {
                let wp = wait_pred_at(lines, plan.wait_empty_pc);
                let ok = pre.threads[t].p[wp.id as int] == Some(true);
                post.threads[t].pc == (if ok {
                    pc + 1
                } else {
                    (plan.wait_empty_pc - 1) as nat
                })
            })
            &&& (pc == plan.prod_join_pc ==> post.threads[t].pc == pc + 1)
            &&& (pc == plan.wait_full_pc - 1 ==> post.threads[t].pc == pc + 1)
            &&& (pc == plan.wait_full_pc + 1 ==> {
                let wp = wait_pred_at(lines, plan.wait_full_pc);
                let ok = pre.threads[t].p[wp.id as int] == Some(true);
                post.threads[t].pc == (if ok {
                    pc + 1
                } else {
                    (plan.wait_full_pc - 1) as nat
                })
            })
            &&& (pc == plan.loop_back_pc ==> post.threads[t].pc == plan.loop_hdr_pc as nat)
            &&& (pc == plan.loop_exit_pc ==> post.threads[t].pc == pc + 1)
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group
                == pre.next_wgmma_group && post.wgmma_seen_fence == pre.wgmma_seen_fence
                && post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.wgmma_unfenced_r
                == pre.wgmma_unfenced_r && post.smem == pre.smem && post.smem_ideal
                == pre.smem_ideal && post.pending_loads == pre.pending_loads && post.packed_regs
                == pre.packed_regs
        }),
{
    lemma_pipeline_ctx_elim(pctx);
    let s = &pctx.vc.s;
    let p = &pctx.vc.p;
    let l = &pctx.vc.l;
    let inp = &pctx.vc.inp;
    let base = pctx.vc.base;
    let mem = pctx.vc.mem;
    let choices = pctx.vc.choices;
    let svc = pctx.vc.svc;
    let plan = &pctx.plan;
    let c = pctx.c;
    let lines = pctx.lines();
    let members = pctx.members();
    let place = pctx.place();
    let num_iters = pctx.num_iters();
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    let th = pre.threads[t];
    let pc = th.pc;
    let ctx = members[t];
    assert(g.phase <= 1 && cta_state_shapes(pre, plan.rl.num_threads as nat) && g.t_iter.len()
        == plan.rl.num_threads as nat && plan.sym_at@[pc as int].agrees(
        s,
        l,
        inp,
        place,
        ctx,
        thread_eval_ctx(l, inp, plan, g, t),
        th,
        IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
    )) by {
        reveal(pipe_ghost_ok);
    }
    assert((pc == plan.wait_empty_pc + 1 ==> th.p[wait_pred_at(
        lines,
        plan.wait_empty_pc,
    ).id as int] is Some) && (pc == plan.wait_full_pc + 1 ==> th.p[wait_pred_at(
        lines,
        plan.wait_full_pc,
    ).id as int] is Some)) by {
        if pc == plan.wait_empty_pc + 1 || pc == plan.wait_full_pc + 1 {
            assert(g.phase == 1) by {
                reveal(PipelinePlan::sites_valid);
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = pre.threads[t];
                }
            }
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
    }
    let (post, g2) = lemma_pipe_ctrl_raw(pctx, pre, g, t);
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1 < plan.prod_join_pc
        && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1 < compute_last_pc(
        plan,
    ) && compute_last_pc(plan) < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc
        + 1 == lines.len() && (forall|i: int|
        0 <= i < plan.init_sites@.len() ==> plan.init_br_pc < (#[trigger] plan.init_sites@[i]).pc
            < plan.init_fence_pc)) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
    }
    if pc == plan.loop_back_pc as nat {
        assert(g.phase == 1 && g.t_iter[t] < num_iters) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
    }
    if pc == plan.loop_br_pc as nat {
        assert((g.t_iter[t] * (plan.rl.tile_k as nat) < (plan.cs.k_dim.eval(inp) as nat)) <==> (
        g.t_iter[t] < num_iters)) by {
            reveal(PipelinePlan::geo_valid);
            reveal(binding);
            lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
            assert((plan.rl.tile_k as nat) * num_iters == num_iters * (plan.rl.tile_k as nat))
                by (nonlinear_arith);
            assert((g.t_iter[t] * (plan.rl.tile_k as nat) < num_iters * (plan.rl.tile_k as nat))
                <==> (g.t_iter[t] < num_iters)) by (nonlinear_arith)
                requires
                    plan.rl.tile_k >= 16,
            ;
        }
    }
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        let n = plan.rl.num_threads as nat;
        let num_acc = plan.kind.num_acc();
        let k_steps = plan.kind.k_steps();
        let _ = pre.threads[t];
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(g2.t_iter[u] * k_steps <= (g2.t_iter[u] + 1) * k_steps) by (nonlinear_arith);
            let ec_pre = thread_eval_ctx(l, inp, plan, g, u);
            let ec_post = thread_eval_ctx(l, inp, plan, g2, u);
            assert(ec_post.scaled_words =~= ec_pre.scaled_words && ec_post.scaled_ideals
                =~= ec_pre.scaled_ideals && ec_post.acc_has_override =~= ec_pre.acc_has_override);
            if u != t {
                assert(ec_post == ec_pre);
            } else if pc == plan.loop_back_pc as nat {
                assert(ec_post == (SymEvalCtx { iter: ec_pre.iter + 1, ..ec_pre }));
            } else {
                assert(ec_post == ec_pre);
            }
            if u == t && pc == plan.loop_br_pc as nat && !(g.t_iter[t] < num_iters) {
                assert(g2.t_iter[t] == num_iters);
            }
            assert forall|ai: int| 0 <= ai < num_acc implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g2,
                u,
                ai,
            ) by {
                assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
            }
            assert forall|ai: int| 0 <= ai < num_acc implies {
                let stp = #[trigger] g2.acc_steps[u][ai];
                if post.threads[u].pc >= plan.loop_exit_pc {
                    stp == num_iters * k_steps
                } else if post.threads[u].pc <= plan.wait_full_pc + 1 {
                    stp == g2.t_iter[u] * k_steps
                } else if post.threads[u].pc > compute_last_pc(plan) {
                    stp == (g2.t_iter[u] + 1) * k_steps
                } else {
                    g2.t_iter[u] * k_steps <= stp <= (g2.t_iter[u] + 1) * k_steps
                }
            } by {
                let _ = g.acc_steps[u][ai];
            }
        }
    }
    if g.phase == 0 {
        assert(pc == plan.init_br_pc || pc == plan.init_join_pc) by {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        assert(g2 == g);
        lemma_pipe_phase0_pc_frame(l, place, plan, pre, post, g, t, pc);
    } else {
        assert(plan.rl.valid(s, l, &plan.cs) && (plan.cs.k_dim.eval(inp) as nat) == num_iters * (
        plan.rl.tile_k as nat)) by {
            reveal(PipelinePlan::geo_valid);
            reveal(binding);
            lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
            assert((plan.rl.tile_k as nat) * num_iters == num_iters * (plan.rl.tile_k as nat))
                by (nonlinear_arith);
        }
        assert(pc != plan.init_br_pc && pc != plan.init_join_pc) by {
            reveal(PipelinePlan::sites_valid);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
        assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
            && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
            && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
            < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
            && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1
            < plan.wait_full_pc && plan.wait_full_pc + 1 < col_advance_pc(plan) && col_advance_pc(
            plan,
        ) <= plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
            < plan.loop_exit_pc) by {
            reveal(PipelinePlan::sites_valid);
            reveal(PipelinePlan::compute_valid);
        }
        assert(g.t_iter[t] <= num_iters && g.k_col <= num_iters) by {
            reveal(pipe_ghost_ok);
            let _ = pre.threads[t];
        }
        if pc == plan.loop_back_pc as nat {
            lemma_pipe_ctrl_phase1_backedge(pctx, pre, post, g, g2, t);
        } else {
            lemma_pipe_ctrl_phase1_same_iter(pctx, pre, post, g, t, pc);
        }
    }
    assert(plan.store_sites@.len() == plan.kind.num_acc() && (pc <= plan.loop_exit_pc as nat) && (pc
        < plan.loop_exit_pc as nat ==> post.threads[t].pc <= plan.loop_exit_pc as nat) && (pc
        == plan.loop_exit_pc as nat ==> post.threads[t].pc == plan.loop_exit_pc + 1 && forall|
        si: int,
    |
        0 <= si < plan.kind.num_acc() ==> (#[trigger] plan.store_sites@[si]).pc >= plan.loop_exit_pc
            + 1)) by {
        reveal(PipelinePlan::sites_valid);
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
    (post, g2)
}

} // verus!
