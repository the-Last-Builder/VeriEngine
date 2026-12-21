//! Phase-1 pure PC predicate, counter-invariance lemmas, `pf_slots_match_pc0`
//! entry helper, and `pf_pure_line_ok` projection for single-WG prefetched contractions.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
pub use super::prefetch_step_pure_epi::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::tma_epi_fence::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Whether `pc` is a Phase-1 pure single-thread PC (Label or pure arithmetic/address inst).
pub open spec fn pf_is_phase1_pure_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    let pr = plan.prod;
    &&& plan.barsync_pc < pc < plan.ret_pc
    &&& pc != plan.pro_br_pc
    &&& !(exists|s: int|
        0 <= s < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[s]).a_pc == pc
            || plan.pro_slots@[s].b_pc == pc || plan.pro_slots@[s].expect_pc == pc))
    &&& pc != plan.loop_br_pc
    &&& pc != pr.outer_br_pc && pc != pr.inner_br_pc
    &&& pc != pr.wait_empty_pc && pc != pr.wait_empty_pc + 1
    &&& pc != pr.a_pc && pc != pr.b_pc && pc != pr.expect_pc
    &&& pc != plan.wait_full_pc && pc != plan.wait_full_pc + 1
    &&& pc != plan.arrive_empty_pc && pc != plan.loop_back_pc
    &&& match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            wgmma_fence_pc,
            issue_pcs,
            wgmma_commit_pc,
            wgmma_wait_pc,
            epi_cvt_sites,
            epi_st_sites,
            epi_fence_pc,
            epi_arrive_pc,
            epi_wait_pc,
            epi_br_pc,
            epi_store_sites,
            epi_commit_pc,
            epi_bulk_wait_pc,
            ..
        } => {
            &&& pc != wgmma_fence_pc && pc != wgmma_commit_pc && pc != wgmma_wait_pc
            &&& !(exists|ks: int| 0 <= ks < issue_pcs@.len() && (#[trigger] issue_pcs@[ks]) == pc)
            &&& !(exists|i: int|
                0 <= i < epi_cvt_sites@.len() && (#[trigger] epi_cvt_sites@[i]).pc == pc)
            &&& !(exists|i: int|
                0 <= i < epi_st_sites@.len() && (#[trigger] epi_st_sites@[i]).pc == pc)
            &&& pc != epi_fence_pc && pc != epi_arrive_pc
            &&& pc != epi_wait_pc && pc != epi_wait_pc + 1 && pc != epi_br_pc
            &&& !(exists|i: int|
                0 <= i < epi_store_sites@.len() && (#[trigger] epi_store_sites@[i]).pc == pc)
            &&& pc != epi_commit_pc && pc != epi_bulk_wait_pc
        },
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, store_sites, .. } => {
            &&& !(exists|i: int| 0 <= i < ld_sites@.len() && (#[trigger] ld_sites@[i]).pc == pc)
            &&& !(exists|i: int| 0 <= i < mma_sites@.len() && (#[trigger] mma_sites@[i]).pc == pc)
            &&& !(exists|i: int|
                0 <= i < store_sites@.len() && (#[trigger] store_sites@[i]).pc == pc)
        },
    }
}

/// Stepping past a PC not equal to any prologue `expect_pc` preserves `pf_pro_done_before`.
pub proof fn lemma_pf_pro_done_before_step(slots: Seq<PfProSlot>, pc: nat)
    requires
        forall|s: int| 0 <= s < slots.len() ==> (#[trigger] slots[s]).expect_pc != pc,
    ensures
        pf_pro_done_before(slots, pc + 1) == pf_pro_done_before(slots, pc),
        (forall|s: int| 0 <= s < slots.len() ==> (#[trigger] slots[s]).expect_pc < pc)
            ==> pf_pro_done_before(slots, pc) == slots.len(),
    decreases slots.len(),
{
    if slots.len() > 0 {
        lemma_pf_pro_done_before_step(slots.drop_last(), pc);
        assert(slots.last() == slots[slots.len() - 1]);
    }
}

/// Count the completed prologue slots before and after the current instruction.
pub(super) proof fn lemma_pf_pro_done_exact(slots: Seq<PfProSlot>, pc: nat, s: int)
    requires
        0 <= s < slots.len(),
        forall|i: int| 0 <= i < slots.len() ==> (#[trigger] slots[i]).a_pc < slots[i].expect_pc,
        forall|i: int| 0 < i < slots.len() ==> slots[i - 1].expect_pc < (#[trigger] slots[i]).a_pc,
        (s > 0 ==> slots[s - 1].expect_pc < pc) && pc <= slots[s].expect_pc,
    ensures
        pf_pro_done_before(slots, pc) == s as nat,
        pf_pro_done_before(slots, pc + 1) == s + if pc == slots[s].expect_pc {
            1int
        } else {
            0int
        },
    decreases slots.len(),
{
    let n = slots.len();
    let prev = slots.drop_last();
    if s == n - 1 {
        assert forall|i: int| 0 <= i < prev.len() implies (#[trigger] prev[i]).expect_pc < pc by {
            lemma_pro_slots_mono(slots, i, s - 1);
        }
        lemma_pf_pro_done_before_step(prev, pc);
        if pc == slots[s].expect_pc {
            lemma_pf_pro_done_before_step(prev, pc + 1);
        }
    } else {
        lemma_pro_slots_mono(slots, s, n - 1);
        assert forall|i: int| 0 <= i < prev.len() implies (#[trigger] prev[i]).a_pc
            < prev[i].expect_pc by {
            assert(prev[i] == slots[i]);
        }
        assert forall|i: int| 0 < i < prev.len() implies prev[i - 1].expect_pc < (
        #[trigger] prev[i]).a_pc by {
            assert(prev[i] == slots[i] && prev[i - 1] == slots[i - 1]);
        }
        lemma_pf_pro_done_exact(prev, pc, s);
    }
}

proof fn lemma_pro_slots_mono(slots: Seq<PfProSlot>, i: int, j: int)
    requires
        0 <= i <= j < slots.len(),
        forall|k: int| 0 <= k < slots.len() ==> (#[trigger] slots[k]).a_pc < slots[k].expect_pc,
        forall|k: int| 0 < k < slots.len() ==> slots[k - 1].expect_pc < (#[trigger] slots[k]).a_pc,
    ensures
        slots[i].expect_pc <= slots[j].expect_pc,
        i < j ==> slots[i].expect_pc < slots[j].a_pc,
    decreases j - i,
{
    if i < j {
        lemma_pro_slots_mono(slots, i, j - 1);
    }
}

/// Stepping past a PC not in `issue_pcs` preserves `pf_wgmma_issued_before`.
pub proof fn lemma_pf_wgmma_issued_step(issue_pcs: Seq<usize>, pc: nat)
    requires
        forall|ks: int| 0 <= ks < issue_pcs.len() ==> (#[trigger] issue_pcs[ks]) != pc,
    ensures
        pf_wgmma_issued_before(issue_pcs, pc + 1) == pf_wgmma_issued_before(issue_pcs, pc),
    decreases issue_pcs.len(),
{
    if issue_pcs.len() > 0 {
        lemma_pf_wgmma_issued_step(issue_pcs.drop_last(), pc);
        assert(issue_pcs.last() == issue_pcs[issue_pcs.len() - 1]);
    }
}

/// Stepping past a PC not in `epi_store_sites` preserves `pf_tma_stores_before`.
pub proof fn lemma_pf_tma_stores_step(sites: Seq<PfTmaStoreSite>, pc: nat)
    requires
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc != pc,
    ensures
        pf_tma_stores_before(sites, pc + 1) == pf_tma_stores_before(sites, pc),
    decreases sites.len(),
{
    if sites.len() > 0 {
        lemma_pf_tma_stores_step(sites.drop_last(), pc);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

/// Stepping past a PC not in `store_sites` preserves `pf_scalar_before`.
pub proof fn lemma_pf_scalar_step(sites: Seq<PfScalarStoreSite>, pc: nat)
    requires
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc != pc,
    ensures
        pf_scalar_before(sites, pc + 1) == pf_scalar_before(sites, pc),
    decreases sites.len(),
{
    if sites.len() > 0 {
        lemma_pf_scalar_step(sites.drop_last(), pc);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

/// Shared transition proof for `pf_slots_match_pc0` when `pc0` steps from `< wait_empty_lbl_pc`
/// to `wait_empty_lbl_pc` (used by both pure step and `inner_br_pc` fallthrough).
pub proof fn lemma_pf_slots_enter_wait_empty(
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    post: CtaState,
)
    requires
        plan.lay.stages >= 2,
        plan.loop_hdr_pc <= pre.threads[0].pc < plan.prod.wait_empty_lbl_pc,
        post.threads[0].pc == plan.prod.wait_empty_lbl_pc,
        plan.prod.wait_empty_lbl_pc < plan.prod.wait_empty_pc,
        plan.prod.wait_empty_pc < plan.prod.expect_pc < plan.loop_exit_pc,
        g.ring.slots.len() == plan.lay.stages as nat,
        pf_slots_match_pc0(plan, g, pre),
    ensures
        pf_slots_match_pc0(plan, g, post),
{
    let stgs = plan.lay.stages as nat;
    let num_iters = pf_num_iters(plan.lay);
    let k_next = pf_prod_k_next(plan, g, pre);
    assert(pf_prod_k_next(plan, g, post) == k_next);
    assert forall|si: nat| si < stgs implies {
        let sl = #[trigger] g.ring.slots[si as int];
        let p_done = pf_cons_laps_done(k_next, stgs, si);
        let pc0 = post.threads[0].pc;
        let pr = plan.prod;
        if pc0 < plan.loop_hdr_pc && si < (stgs - 1) as nat && si == k_next {
            true
        } else if plan.loop_hdr_pc <= pc0 < plan.loop_exit_pc && k_next < num_iters && si == k_next
            % stgs && pr.wait_empty_lbl_pc <= pc0 <= pr.expect_pc {
            let plap = k_next / stgs;
            if plap == 0 {
                sl.lap == 0 && !sl.active && !sl.waited_empty && sl.a_st == 0 && sl.b_st == 0
                    && !sl.expect_done
            } else {
                sl.lap == (plap - 1) as nat && sl.active && sl.waited_empty && sl.a_st >= 1
                    && sl.b_st >= 1 && sl.expect_done
            }
        } else if p_done == 0 {
            sl.lap == 0 && !sl.active && sl.waited_empty == (si < (stgs - 1) as nat) && sl.a_st == 0
                && sl.b_st == 0 && !sl.expect_done
        } else {
            sl.lap == (p_done - 1) as nat && sl.active && sl.waited_empty && sl.a_st >= 1 && sl.b_st
                >= 1 && sl.expect_done
        }
    } by {
        if k_next < num_iters && si == k_next % stgs {
            let plap = k_next / stgs;
            assert(pf_cons_laps_done(k_next, stgs, si) == plap);
            if plap == 0 {
                lemma_fundamental_div_mod(k_next as int, stgs as int);
                assert(k_next >= (stgs - 1) as nat);
                assert(si == (stgs - 1) as nat);
            }
        }
    }
}

/// Project `pf_pure_line_ok` (plus loop-entry `mid` at `loop_hdr_pc - 1`) for any Phase-1 pure PC.
pub proof fn lemma_pf_phase1_pure_line_exists(
    plan: &PrefetchPlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    pc: nat,
) -> (next: PfSymFile)
    requires
        pf_plan_valid(plan, s, p, l, lines),
        pf_is_phase1_pure_pc(plan, pc),
    ensures
        pf_pure_line_ok(l, plan.env, lines[pc as int], plan.sym_at@[pc as int], next),
        pc != plan.loop_hdr_pc - 1 ==> next == plan.sym_at@[pc as int + 1],
        pc == plan.loop_hdr_pc - 1 ==> pf_sym_loop_entry_ok(
            plan.lay.stages,
            plan.acc_regs(),
            next,
            plan.sym_at@[plan.loop_hdr_pc as int],
        ),
{
    lemma_pf_plan_pc_order(plan, s, p, l, lines);
    let pci = pc as int;
    let sa = plan.sym_at@;
    let next = sa[pci + 1];
    if pc < plan.loop_hdr_pc {
        reveal(pf_pro_valid);
        if pc == plan.loop_hdr_pc - 1 {
            return choose|mid: PfSymFile|
                pf_pure_line_ok(l, plan.env, lines[pci], sa[pci], mid) && pf_sym_loop_entry_ok(
                    plan.lay.stages,
                    plan.acc_regs(),
                    mid,
                    next,
                );
        }
    } else if pc < plan.wait_full_pc + 2 || (plan.arrive_empty_pc < pc && pc < plan.loop_back_pc) {
        reveal(pf_loop_ctrl_valid);
        if pc == plan.prod.wait_empty_lbl_pc || pc == plan.wait_full_lbl_pc {
            reveal(PrefetchPlan::geo_valid);
            reveal(pf_pure_line_ok);
        }
    } else if pc < plan.arrive_empty_pc {
        reveal(pf_compute_valid);
    } else {
        reveal(pf_epi_valid);
        if let PrefetchFlavor::WgmmaTmaEpi { epi_wait_lbl_pc, .. } = plan.flavor {
            if pc == epi_wait_lbl_pc {
                reveal(PrefetchPlan::geo_valid);
                reveal(pf_pure_line_ok);
            }
        }
    }
    next
}

pub(super) proof fn lemma_pf_pure_slots(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_ctrl_inv(se, plan, g, sp.pre),
        pf_is_phase1_pure_pc(plan, sp.pre.threads[t].pc),
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        t != 0 ==> sp.post.threads[0] == sp.pre.threads[0],
    ensures
        pf_slots_match_pc0(plan, g, sp.post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let stgs = se.rc.lay.stages as nat;
    let pc = sp.pre.threads[t].pc;
    assert(stgs >= 2 && pf_num_iters(se.rc.lay) >= (stgs - 1) as nat) by {
        reveal(PrefetchLayout::valid);
        lemma_div_is_ordered(((stgs - 1) as int) * 64, se.rc.lay.k_val as int, 64);
    }
    reveal(pf_ctrl_inv);
    assert(g.ring.slots.len() == stgs) by {
        reveal(pf_ring_full_bars);
    }
    if t == 0 {
        assert(plan.pro_slots@.len() == (stgs - 1) as nat && (forall|s: int|
            0 <= s < (stgs - 1) as nat ==> (#[trigger] plan.pro_slots@[s]).expect_pc
                < plan.pro_join_pc)) by {
            reveal(pf_pro_valid);
        }
        lemma_pf_pro_done_before_step(plan.pro_slots@, pc);
        if pc == plan.loop_hdr_pc - 1 {
            assert(pf_pro_done_before(plan.pro_slots@, pc) == plan.pro_slots@.len());
            assert(pf_prod_k_next(plan, g, sp.pre) == (stgs - 1) as nat);
            assert(pf_prod_k_next(plan, g, sp.post) == (stgs - 1) as nat);
            assert(pf_slots_match_pc0(plan, g, sp.post));
        } else if pc + 1 == plan.prod.wait_empty_lbl_pc {
            lemma_pf_slots_enter_wait_empty(plan, g, sp.pre, sp.post);
        } else {
            assert(pf_prod_k_next(plan, g, sp.post) == pf_prod_k_next(plan, g, sp.pre));
            assert(pf_slots_match_pc0(plan, g, sp.post));
        }
    }
}

} // verus!
