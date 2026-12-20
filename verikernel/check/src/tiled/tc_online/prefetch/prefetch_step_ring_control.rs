//! Control-flow and barrier cursor preservation for ring instructions.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_ring_frame::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_common::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_ring_input(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> bool {
    &&& pf_step_env_ok(se)
    &&& pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines)
    &&& se.rc.lay == plan.lay && se.rc.cs == plan.cs
    &&& pf_cta_inv(se, plan, g, pre)
    &&& g.phase == 1 && 0 <= t < se.contexts.len()
    &&& pf_is_phase1_ring_pc(plan, pre.threads[t].pc)
}

/// The collective compute region cannot be active while a thread is at a ring instruction.
pub(super) proof fn lemma_pf_ring_entry(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
)
    requires
        pf_ring_input(se, p, plan, g, pre, t),
    ensures
        2 <= se.rc.lay.stages <= 16,
        se.contexts.len() == 32 || se.contexts.len() == 128,
        pf_num_iters(se.rc.lay) >= se.rc.lay.stages - 1,
        cta_state_shapes(pre, se.contexts.len()),
        cta_threads_well_formed(pre),
        pre.pending_wgmmas.len() == 0,
        pf_ring_inv(se.rc, g.ring, pre),
        pf_slots_match_pc0(plan, g, pre),
        g.ring.slots.len() == se.rc.lay.stages,
        g.th_iter.len() == se.contexts.len() && g.th_wf_passed.len() == se.contexts.len(),
        ({
            let pc = pre.threads[t].pc;
            &&& pc < se.lines.len()
            &&& plan.pro_br_pc < pc < plan.pro_join_pc || plan.prod.wait_empty_pc <= pc
                <= plan.prod.expect_pc || pc == plan.wait_full_pc || pc == plan.arrive_empty_pc
            &&& (pc < plan.loop_hdr_pc ==> pc + 1 < plan.loop_hdr_pc && g.ring.cons_k == 0)
            &&& (pc < plan.wait_full_pc ==> t == 0)
            &&& (pc < plan.arrive_empty_pc ==> g.th_iter[t] == g.ring.cons_k && g.ring.cons_k
                < pf_num_iters(se.rc.lay))
            &&& (plan.prod.inner_br_pc < pc < plan.prod.inner_join_pc ==> g.th_iter[t] + ((
            se.rc.lay.stages - 1) as nat) < pf_num_iters(se.rc.lay))
            &&& (pc == plan.arrive_empty_pc ==> g.ring.cons_k > 0 && g.th_iter[t] + 1
                == g.ring.cons_k)
        }),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    let pc = pre.threads[t].pc;
    let lay = se.rc.lay;
    assert(2 <= lay.stages <= 16 && (lay.num_threads == 32 || lay.num_threads == 128)
        && pf_num_iters(lay) >= lay.stages - 1) by {
        reveal(PrefetchLayout::valid);
        vstd::arithmetic::div_mod::lemma_div_is_ordered(
            (lay.stages - 1) * 64,
            lay.k_val as int,
            64,
        );
    }
    if pc != plan.prod.wait_empty_pc && pc != plan.prod.a_pc && pc != plan.prod.b_pc && pc
        != plan.prod.expect_pc && pc != plan.wait_full_pc && pc != plan.arrive_empty_pc {
        assert(plan.pro_br_pc < pc < plan.pro_join_pc) by {
            reveal(pf_pro_valid);
            let i = choose|i: int|
                0 <= i < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[i]).a_pc == pc
                    || plan.pro_slots@[i].b_pc == pc || plan.pro_slots@[i].expect_pc == pc);
            assert(plan.pro_br_pc < plan.pro_slots@[i].a_pc);
        }
    }
    let (lo, hi) = pf_comp_bounds(plan);
    assert(pc <= plan.wait_full_pc || pc == plan.arrive_empty_pc);
    reveal(pf_ctrl_inv);
    assert(!(lo < pre.threads[0].pc <= hi)) by {
        if lo < pre.threads[0].pc <= hi {
            assert(lo < pre.threads[t].pc <= hi);
        }
    }
    assert(pre.pending_wgmmas.len() == 0) by {
        reveal(pf_acc_wgmma_inv);
        reveal(pf_acc_mma_inv);
    }
    assert(g.ring.slots.len() == lay.stages) by {
        reveal(pf_ring_full_bars);
    }
}

pub(super) open spec fn pf_ring_history(sp: PfStepPair) -> bool {
    &&& sp.post.block_branch_history == sp.pre.block_branch_history
    &&& sp.post.warp_branch_history == sp.pre.warp_branch_history
    &&& sp.post.wg_branch_history == sp.pre.wg_branch_history
}

pub(super) open spec fn pf_prev_key(rc: PfRingCtx, rs: PfRingState) -> (int, nat) {
    let k = (rs.cons_k - 1) as nat;
    let stages = rc.lay.stages as nat;
    (pf_empty_bar(&rc.l, rc.place, rc.lay, k % stages), k / stages)
}

pub(super) open spec fn pf_arrival_clock(
    rc: PfRingCtx,
    rs: PfRingState,
    sp: PfStepPair,
    t: int,
) -> bool {
    let key = pf_prev_key(rc, rs);
    let prev = sp.pre.barrier_phase_vclock;
    let next = sp.post.barrier_phase_vclock;
    &&& next.dom().contains(key) && next[key][t] >= sp.pre.vclock[t][t]
    &&& (prev.dom().contains(key) ==> forall|u: int|
        0 <= u < rc.lay.num_threads ==> #[trigger] next[key][u] >= prev[key][u])
}

/// The wait operation changes exactly one cursor, and only on a successful acquire.
pub(super) open spec fn pf_ring_progress(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
) -> bool {
    let rc = se.rc;
    let rs = gp.g.ring;
    let rs2 = gp.g2.ring;
    let pc = sp.pre.threads[t].pc;
    let stages = rc.lay.stages as nat;
    let full = pc == plan.wait_full_pc;
    let empty = pc == plan.prod.wait_empty_pc;
    let arrived = pc == plan.arrive_empty_pc;
    let passed = full && gp.g2.th_wf_passed[t];
    let mf = pf_full_bar(&rc.l, rc.place, rc.lay, rs.cons_k % stages);
    let next = pf_prod_k_next(plan, gp.g, sp.pre);
    let sl = rs2.slots[(next % stages) as int];
    let acquired = if next / stages == 0 {
        sl.waited_empty
    } else {
        !sl.active
    };
    &&& pf_ring_data_frame(se, gp, sp, t)
    &&& pf_ring_history(sp)
    &&& cta_threads_well_formed(sp.post)
    &&& pf_ring_inv(rc, rs2, sp.post)
    &&& pf_slots_match_pc0(plan, gp.g2, sp.post)
    &&& gp.g2.th_wf_passed.len() == se.contexts.len()
    &&& rs2.prev_end_vc == rs.prev_end_vc
    &&& rs2.cur_waited_full == (rs.cur_waited_full || passed)
    &&& (forall|u: int|
        0 <= u < se.contexts.len() && u != t ==> gp.g2.th_wf_passed[u] == gp.g.th_wf_passed[u])
    &&& (full ==> spec_current_p(sp.post.threads[t], plan.wait_full_pred) == Ok(passed))
    &&& (passed ==> tma_has_acquired(sp.post.tma_acquired[t], mf, rs.cons_k / stages))
    &&& (empty ==> spec_current_p(sp.post.threads[0], plan.prod.wait_empty_pred) == Ok(acquired)
        && pf_prod_k_next(plan, gp.g2, sp.post) == next)
    &&& (t != 0 ==> rs2.slots == rs.slots)
    &&& (forall|si: nat|
        si < stages ==> {
            let e = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let curs = sp.post.consumer_cursor[0];
            (if curs.dom().contains(e) {
                curs[e]
            } else {
                0nat
            }) == (#[trigger] rs2.slots[si as int]).lap
        })
    &&& (forall|u: int, si: nat|
        0 <= u < se.contexts.len() && si < stages ==> {
            let f = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
            let c = #[trigger] sp.post.consumer_cursor[u];
            if passed && u == t && si == rs.cons_k % stages {
                c.get(f) == Some(rs.cons_k / stages + 1)
            } else {
                c.get(f) == sp.pre.consumer_cursor[u].get(f)
            }
        })
    &&& if arrived {
        rs2.rem_arrive + 1 == rs.rem_arrive && pf_arrival_clock(rc, rs, sp, t)
    } else {
        rs2.rem_arrive == rs.rem_arrive && (rs.cons_k > 0 ==> sp.post.barrier_phase_vclock.get(
            pf_prev_key(rc, rs),
        ) == sp.pre.barrier_phase_vclock.get(pf_prev_key(rc, rs)))
    }
}

/// Reuse the control invariant's visibility projection without changing the state.
pub(super) proof fn lemma_pf_ring_previous(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
)
    requires
        pf_ctrl_inv(se, plan, g, pre),
        g.phase == 1,
        0 <= t < se.rc.lay.num_threads,
        se.rc.lay.stages >= 2,
    ensures
        forall|u: int|
            g.ring.cons_k > 0 && 0 <= u < se.rc.lay.num_threads ==> {
                let prev = (g.ring.cons_k - 1) as nat;
                let stages = se.rc.lay.stages as nat;
                let mf = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, prev % stages);
                let key = pf_prev_key(se.rc, g.ring);
                if #[trigger] pf_th_needs_arrive(plan, g, pre, u) {
                    tma_has_acquired(pre.tma_acquired[u], mf, prev / stages) && pre.vclock[u][u]
                        >= g.ring.prev_end_vc[u]
                } else {
                    pre.barrier_phase_vclock.dom().contains(key) && pre.barrier_phase_vclock[key][u]
                        >= g.ring.prev_end_vc[u]
                }
            },
{
    super::prefetch_step_ctrl::lemma_pf_waited_frame(
        se,
        plan,
        PfGhostPair { g, g2: g },
        PfStepPair { pre, post: pre },
        se.rc.lay.num_threads as nat,
        t,
    );
}

/// Flipping `arr[t]` from `false` to `true` decrements `count_unarrived` by 1.
pub proof fn lemma_pf_count_unarrived_flip(arr: Seq<bool>, k: nat, t: int)
    requires
        k <= arr.len(),
        0 <= t < k && !arr[t],
    ensures
        count_unarrived(arr, k) >= 1,
        count_unarrived(arr.update(t, true), k) == count_unarrived(arr, k) - 1,
        count_unarrived(arr, k) == 1 ==> forall|u: int| 0 <= u < k && u != t ==> arr[u],
    decreases k,
{
    if k > 0 {
        let km1 = (k - 1) as int;
        if t == km1 {
            assert forall|u: int| 0 <= u < km1 implies arr.update(t, true)[u] == arr[u] by {}
            lemma_count_unarrived_prefix_eq(arr.update(t, true), arr, km1 as nat);
            if count_unarrived(arr, k) == 1 {
                lemma_count_unarrived_zero_all(arr, km1 as nat);
            }
        } else {
            lemma_pf_count_unarrived_flip(arr, km1 as nat, t);
        }
    }
}

proof fn lemma_count_unarrived_prefix_eq(a: Seq<bool>, b: Seq<bool>, k: nat)
    requires
        k <= a.len() && k <= b.len(),
        forall|u: int| 0 <= u < k ==> a[u] == b[u],
    ensures
        count_unarrived(a, k) == count_unarrived(b, k),
    decreases k,
{
    if k > 0 {
        lemma_count_unarrived_prefix_eq(a, b, (k - 1) as nat);
    }
}

proof fn lemma_count_unarrived_zero_all(a: Seq<bool>, k: nat)
    requires
        k <= a.len() && count_unarrived(a, k) == 0,
    ensures
        forall|u: int| 0 <= u < k ==> a[u],
    decreases k,
{
    if k > 0 {
        lemma_count_unarrived_zero_all(a, (k - 1) as nat);
    }
}

/// Update the previous slot's arrival count and the witness of a full wait.
proof fn lemma_pf_ring_witnesses(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_ctrl_inv(se, plan, gp.g, sp.pre),
        gp.g.phase == 1,
        se.rc.lay.stages >= 2,
        pf_ring_progress(se, plan, gp, sp, t),
        plan.wait_full_pc + 1 < pf_comp_bounds(plan).1 < plan.arrive_empty_pc,
        if sp.pre.threads[t].pc == plan.arrive_empty_pc {
            gp.g.th_iter[t] + 1 == gp.g.ring.cons_k
        } else {
            sp.pre.threads[t].pc <= plan.wait_full_pc && gp.g.th_iter[t] == gp.g.ring.cons_k
        },
    ensures
        gp.g2.ring.rem_arrive == if gp.g2.ring.cons_k > 0 {
            count_unarrived(
                Seq::new(se.contexts.len(), |u: int| !pf_th_needs_arrive(plan, gp.g2, sp.post, u)),
                se.contexts.len(),
            )
        } else {
            0nat
        },
        forall|u: int|
            #![trigger pf_th_needs_arrive(plan, gp.g2, sp.post, u)]
            #![trigger sp.post.tma_acquired[u]]
            gp.g2.ring.cons_k > 0 && 0 <= u < se.contexts.len() ==> pf_previous_visible(
                se.rc,
                plan,
                PfGhostPair { g: gp.g2, g2: gp.g2 },
                PfStepPair { pre: sp.post, post: sp.post },
                u,
            ),
        gp.g2.ring.cur_waited_full <==> exists|u: int|
            0 <= u < se.contexts.len() && gp.g2.th_iter[u] == gp.g2.ring.cons_k && ((
            sp.post.threads[u].pc == plan.wait_full_pc + 1 && gp.g2.th_wf_passed[u])
                || plan.wait_full_pc + 1 < sp.post.threads[u].pc),
{
    let (g, g2) = (gp.g, gp.g2);
    let (pre, post) = (sp.pre, sp.post);
    let pc = pre.threads[t].pc;
    let n = se.contexts.len();
    let stages = se.rc.lay.stages as nat;
    reveal(pf_ctrl_inv);
    let a = Seq::new(n, |u: int| !pf_th_needs_arrive(plan, g, pre, u));
    let b = Seq::new(n, |u: int| !pf_th_needs_arrive(plan, g2, post, u));
    if pc == plan.arrive_empty_pc {
        assert(!a[t]);
        assert(b =~= a.update(t, true));
        lemma_pf_count_unarrived_flip(a, n, t);
    } else {
        assert(a =~= b);
    }
    lemma_pf_ring_previous(se, plan, g, pre, t);
    if g.ring.cons_k > 0 {
        let key = pf_prev_key(se.rc, g.ring);
        let prev = (g.ring.cons_k - 1) as nat;
        let mf = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, prev % stages);
        assert forall|u: int| 0 <= u < n implies if #[trigger] pf_th_needs_arrive(
            plan,
            g2,
            post,
            u,
        ) {
            tma_has_acquired(post.tma_acquired[u], mf, prev / stages) && post.vclock[u][u]
                >= g2.ring.prev_end_vc[u]
        } else {
            post.barrier_phase_vclock.dom().contains(key) && post.barrier_phase_vclock[key][u]
                >= g2.ring.prev_end_vc[u]
        } by {
            assert(tma_has_acquired(pre.tma_acquired[u], mf, prev / stages) ==> tma_has_acquired(
                post.tma_acquired[u],
                mf,
                prev / stages,
            ));
            assert(post.vclock[u][u] >= pre.vclock[u][u]);
            if !pf_th_needs_arrive(plan, g, pre, u) {
                assert(pre.barrier_phase_vclock.dom().contains(key));
                assert(post.barrier_phase_vclock[key][u] >= pre.barrier_phase_vclock[key][u]);
            }
        }
    }
    if g.ring.cur_waited_full {
        let u = choose|u: int|
            0 <= u < n && g.th_iter[u] == g.ring.cons_k && ((pre.threads[u].pc == plan.wait_full_pc
                + 1 && g.th_wf_passed[u]) || plan.wait_full_pc + 1 < pre.threads[u].pc);
        assert(pf_passed_full(plan, g2, post, u));
    } else if g2.ring.cur_waited_full {
        assert(pf_passed_full(plan, g2, post, t));
    } else {
        assert forall|u: int| 0 <= u < n implies !((#[trigger] g2.th_iter[u]) == g2.ring.cons_k && (
        (post.threads[u].pc == plan.wait_full_pc + 1 && g2.th_wf_passed[u]) || plan.wait_full_pc + 1
            < post.threads[u].pc)) by {
            assert(!pf_passed_full(plan, g, pre, u));
        }
    }
}

/// Only a successful full wait advances the current iteration's cursor.
proof fn lemma_pf_ring_cursors(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_ctrl_inv(se, plan, gp.g, sp.pre),
        gp.g.phase == 1 && se.contexts.len() == se.rc.lay.num_threads,
        se.rc.lay.stages >= 2,
        pf_ring_progress(se, plan, gp, sp, t),
        plan.wait_full_pc + 1 < plan.arrive_empty_pc < plan.loop_back_pc,
        sp.pre.threads[t].pc <= plan.wait_full_pc || sp.pre.threads[t].pc == plan.arrive_empty_pc,
        sp.pre.threads[t].pc == plan.wait_full_pc ==> gp.g.th_iter[t] == gp.g.ring.cons_k
            && gp.g.ring.cons_k < pf_num_iters(se.rc.lay),
    ensures
        forall|u: int, si: nat|
            0 <= u < se.contexts.len() && si < se.rc.lay.stages ==> {
                let stages = se.rc.lay.stages as nat;
                let mf = #[trigger] pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, si);
                let c = #[trigger] sp.post.consumer_cursor[u];
                let pc = sp.post.threads[u].pc;
                let it = gp.g2.th_iter[u];
                let extra = it < pf_num_iters(se.rc.lay) && si == it % stages && ((pc
                    == plan.wait_full_pc + 1 && gp.g2.th_wf_passed[u]) || plan.wait_full_pc + 1 < pc
                    <= plan.loop_back_pc);
                (if c.dom().contains(mf) {
                    c[mf]
                } else {
                    0nat
                }) == pf_cons_laps_done(it, stages, si) + if extra {
                    1nat
                } else {
                    0nat
                }
            },
{
    reveal(pf_ctrl_inv);
    if sp.pre.threads[t].pc == plan.wait_full_pc && gp.g2.th_wf_passed[t] {
        let it = gp.g.th_iter[t];
        let stages = se.rc.lay.stages as nat;
        let mf = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, it % stages);
        assert(sp.post.consumer_cursor[t].get(mf) == Some(it / stages + 1));
    }
}

pub(super) proof fn lemma_pf_ring_control(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_ring_input(se, p, plan, gp.g, sp.pre, t),
        pf_ring_progress(se, plan, gp, sp, t),
    ensures
        pf_ctrl_inv(se, plan, gp.g2, sp.post),
{
    hide(pf_slots_match_pc0);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_ring_entry(se, p, plan, gp.g, sp.pre, t);
    assert(pf_slots_match_pc0(plan, gp.g2, sp.post));
    let (pre, post) = (sp.pre, sp.post);
    let n = se.contexts.len();
    let (lo, hi) = pf_comp_bounds(plan);
    reveal(pf_ctrl_inv);
    assert forall|u: int| 0 <= u < n implies !(lo < (#[trigger] post.threads[u]).pc <= hi) by {
        if lo < pre.threads[u].pc <= hi {
            assert(lo < pre.threads[t].pc <= hi);
        }
    }
    lemma_pf_ring_witnesses(se, plan, gp, sp, t);
    lemma_pf_ring_cursors(se, plan, gp, sp, t);
}

} // verus!
