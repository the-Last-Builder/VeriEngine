//! Numerical context, output coordinates, fence tracking, and producer slot progress.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use crate::tiled::tc_step::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Pack `PrefetchPlan` error parameters into `TcKTileAccCtx`.
pub open spec fn pf_tc_acc_ctx(l: &CoreLaunch, plan: &PrefetchPlan) -> TcKTileAccCtx {
    TcKTileAccCtx {
        err: plan.err,
        arch: l.target_arch,
        bound_a: plan.cs.bound_lhs,
        bound_b: plan.cs.bound_rhs,
        out_dtype: Storage::Bf16,
        k_max: plan.lay.k_val as u64,
        abs_tol: plan.cs.abs_tol,
        has_scale: false,
        scale_abs: CoreDy { m: 1, e: 0 },
    }
}

/// Global `(row, col)` output coordinate owned by `(lt, ai)` in this CTA.
pub open spec fn pf_out_coord(lay: PrefetchLayout, ctx0: ThreadContext, lt: int, ai: nat) -> (
    int,
    int,
) {
    let (rl, cl) = pf_acc_local_coord(lay, lt, ai);
    (
        (ctx0.coords.cta_y as int) * (lay.tile_m as int) + rl,
        (ctx0.coords.cta_x as int) * (lay.tile_n as int) + cl,
    )
}

/// Numerical and ideal accuracy invariant on accumulator `(t, ai)` after `g.acc_steps[ai]` steps.
pub open spec fn pf_acc_elem_ok(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    t: int,
    ai: int,
) -> bool {
    pf_acc_val_ok(rc, plan, g.acc_steps[ai], t, ai, g.acc_words[t][ai], g.acc_ideals[t][ai])
}

/// Set of thread IDs that have executed `FenceProxyAsyncSharedCta` in the Hopper TMA epilogue.
pub open spec fn pf_fenced_set(fenced: Seq<bool>) -> Set<int>
    decreases fenced.len(),
{
    if fenced.len() == 0 {
        Set::empty()
    } else {
        let prev = pf_fenced_set(fenced.drop_last());
        if fenced.last() {
            prev.insert((fenced.len() - 1) as int)
        } else {
            prev
        }
    }
}

/// Membership characterization of `pf_fenced_set(fenced)`.
pub proof fn lemma_pf_fenced_set_contains(fenced: Seq<bool>, u: int)
    ensures
        pf_fenced_set(fenced).contains(u) <==> (0 <= u < fenced.len() && fenced[u]),
    decreases fenced.len(),
{
    if fenced.len() > 0 {
        let prev = fenced.drop_last();
        lemma_pf_fenced_set_contains(prev, u);
        if 0 <= u < fenced.len() - 1 {
            assert(prev[u] == fenced[u]);
        }
    }
}

/// Updating `fenced[t]` to `true` inserts `t` into `pf_fenced_set(fenced)`.
pub proof fn lemma_pf_fenced_set_update(fenced: Seq<bool>, t: int)
    requires
        0 <= t < fenced.len(),
    ensures
        pf_fenced_set(fenced.update(t, true)) =~= pf_fenced_set(fenced).insert(t),
{
    assert forall|u: int|
        pf_fenced_set(fenced.update(t, true)).contains(u) <==> pf_fenced_set(fenced).insert(
            t,
        ).contains(u) by {
        lemma_pf_fenced_set_contains(fenced.update(t, true), u);
        lemma_pf_fenced_set_contains(fenced, u);
    }
}

/// Count of prologue slots `0 .. stages - 1` whose `expect_pc < pc0`.
pub open spec fn pf_pro_done_before(slots: Seq<PfProSlot>, pc0: nat) -> nat
    decreases slots.len(),
{
    if slots.len() == 0 {
        0nat
    } else {
        pf_pro_done_before(slots.drop_last(), pc0) + (if slots.last().expect_pc < pc0 {
            1nat
        } else {
            0nat
        })
    }
}

/// Next producer tile index `k_next in 0 ..= num_iters` determined solely by `(pc0, g.th_iter[0])`.
pub open spec fn pf_prod_k_next(plan: &PrefetchPlan, g: PrefetchGhost, st: CtaState) -> nat {
    let pc0 = st.threads[0].pc;
    let stgs = plan.lay.stages as nat;
    let num_iters = pf_num_iters(plan.lay);
    if pc0 < plan.loop_hdr_pc {
        pf_pro_done_before(plan.pro_slots@, pc0)
    } else if pc0 >= plan.loop_exit_pc {
        num_iters
    } else {
        let base = (stgs - 1) as nat + g.th_iter[0];
        let cand = if pc0 > plan.prod.expect_pc {
            base + 1
        } else {
            base
        };
        if cand <= num_iters {
            cand
        } else {
            num_iters
        }
    }
}

/// Exact producer-slot state `g.ring.slots[0..stages]` locked to thread-0 PC `st.threads[0].pc`.
pub open spec fn pf_slots_match_pc0(plan: &PrefetchPlan, g: PrefetchGhost, st: CtaState) -> bool {
    let pc0 = st.threads[0].pc;
    let stgs = plan.lay.stages as nat;
    let num_iters = pf_num_iters(plan.lay);
    let k_next = pf_prod_k_next(plan, g, st);
    let pr = plan.prod;
    forall|si: nat|
        si < stgs ==> {
            let sl = #[trigger] g.ring.slots[si as int];
            let p_done = pf_cons_laps_done(k_next, stgs, si);
            if pc0 < plan.loop_hdr_pc && si < (stgs - 1) as nat && si == k_next {
                let ps = plan.pro_slots@[si as int];
                &&& sl.lap == 0 && sl.waited_empty && !sl.expect_done
                &&& sl.active == (pc0 > ps.a_pc)
                &&& (pc0 <= ps.a_pc ==> sl.a_st == 0 && sl.b_st == 0)
                &&& (ps.a_pc < pc0 <= ps.b_pc ==> sl.a_st >= 1 && sl.b_st == 0)
                &&& (ps.b_pc < pc0 <= ps.expect_pc ==> sl.a_st >= 1 && sl.b_st >= 1)
            } else if plan.loop_hdr_pc <= pc0 < plan.loop_exit_pc && k_next < num_iters && si
                == k_next % stgs && pr.wait_empty_lbl_pc <= pc0 <= pr.expect_pc {
                let plap = k_next / stgs;
                if pc0 <= pr.wait_empty_pc || (pc0 == pr.wait_empty_pc + 1 && (if plap == 0 {
                    !sl.waited_empty
                } else {
                    sl.active
                })) {
                    if plap == 0 {
                        sl.lap == 0 && !sl.active && !sl.waited_empty && sl.a_st == 0 && sl.b_st
                            == 0 && !sl.expect_done
                    } else {
                        sl.lap == (plap - 1) as nat && sl.active && sl.waited_empty && sl.a_st >= 1
                            && sl.b_st >= 1 && sl.expect_done
                    }
                } else {
                    &&& sl.lap == plap && sl.waited_empty && !sl.expect_done
                    &&& sl.active == (pc0 > pr.a_pc)
                    &&& (pc0 <= pr.a_pc ==> sl.a_st == 0 && sl.b_st == 0)
                    &&& (pr.a_pc < pc0 <= pr.b_pc ==> sl.a_st >= 1 && sl.b_st == 0)
                    &&& (pr.b_pc < pc0 <= pr.expect_pc ==> sl.a_st >= 1 && sl.b_st >= 1)
                }
            } else if p_done == 0 {
                sl.lap == 0 && !sl.active && sl.waited_empty == (si < (stgs - 1) as nat) && sl.a_st
                    == 0 && sl.b_st == 0 && !sl.expect_done
            } else {
                sl.lap == (p_done - 1) as nat && sl.active && sl.waited_empty && sl.a_st >= 1
                    && sl.b_st >= 1 && sl.expect_done
            }
        }
}

} // verus!
