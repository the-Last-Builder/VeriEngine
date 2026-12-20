//! Site order and common preconditions for one synchronized warp.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_mma::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_sym_step::*;
use crate::tiled::pipeline::cta_common::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The CTA state and register invariants at a synchronized warp instruction.
pub ghost struct PfMmaCtx {
    pub se: PfStepEnv,
    pub pre: CtaState,
    pub g: PrefetchGhost,
}

impl PfMmaCtx {
    pub(super) open spec fn pc(self) -> nat {
        self.pre.threads[0].pc
    }

    pub(super) open spec fn slot(self) -> nat {
        self.g.ring.cons_k % (self.se.rc.lay.stages as nat)
    }

    pub(super) open spec fn step(self, post: CtaState) -> bool {
        let se = self.se;
        cta_step_warp(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            self.pre,
            post,
            0,
            self.pc(),
        )
    }

    pub(super) open spec fn ready(self, plan: &PrefetchPlan) -> bool {
        let se = self.se;
        let rc = se.rc;
        let pre = self.pre;
        let g = self.g;
        let rs = g.ring;
        let si = self.slot();
        let lap = rs.cons_k / (rc.lay.stages as nat);
        let (lo, hi) = pf_comp_bounds(plan);
        &&& pf_step_env_ok(se)
        &&& rc.lay == plan.lay && rc.cs == plan.cs
        &&& pf_compute_valid(plan, &rc.l, se.lines)
        &&& plan.flavor is MmaScalarEpi && !rc.lay.is_tma_epi()
        &&& plan.flavor->MmaScalarEpi_ld_sites@.len() == 16
        &&& plan.flavor->MmaScalarEpi_mma_sites@.len() == 32
        &&& rc.lay.tile_m == 32 && rc.lay.tile_n == 32 && rc.lay.tile_k == 64
        &&& rc.lay.a_bytes == 4096 && rc.lay.b_bytes == 4096
        &&& se.contexts.len() == 32 && rc.lay.stages >= 2
        &&& plan.acc_regs().len() == 32
        &&& (forall|i: int, j: int|
            0 <= i < 32 && 0 <= j < 32 && i != j ==> (#[trigger] plan.acc_regs()[i]).id != (
            #[trigger] plan.acc_regs()[j]).id)
        &&& plan.loop_hdr_pc < lo <= self.pc() <= hi < plan.arrive_empty_pc < plan.loop_exit_pc
            < se.lines.len()
        &&& plan.sym_at@[self.pc() as int].f@.len() <= u32::MAX
        &&& plan.sym_at@[self.pc() as int].r@.len() == plan.sym_at@[self.pc() as int + 1].r@.len()
        &&& g.phase == 1 && pf_cta_inv(se, plan, g, pre)
        &&& cta_state_shapes(pre, 32) && cta_threads_well_formed(pre)
        &&& pre.pending_wgmmas.len() == 0 && pre.pending_stores.len() == 0
        &&& pf_ring_inv(rc, rs, pre)
        &&& rs.cons_k < pf_num_iters(rc.lay) && rs.cur_waited_full && rs.rem_arrive == 0
        &&& rs.slots.len() == rc.lay.stages && rs.slots[si as int].lap == lap
        &&& pf_slot_done(rs.slots[si as int])
        &&& (forall|t: int|
            0 <= t < 32 ==> {
                &&& (#[trigger] pre.threads[t]).pc == self.pc()
                &&& pre.warp_branch_history[t] == pre.warp_branch_history[0]
                &&& g.th_iter[t] == rs.cons_k
                &&& tma_has_acquired(
                    pre.tma_acquired[t],
                    pf_full_bar(&rc.l, rc.place, rc.lay, si),
                    lap,
                )
            })
    }
}

proof fn lemma_ld_order(ld: Seq<PfLdSite>, a: int, b: int)
    requires
        0 <= a <= b < ld.len(),
        forall|i: int| 0 < i < ld.len() ==> ld[i - 1].pc < (#[trigger] ld[i]).pc,
    ensures
        ld[a].pc <= ld[b].pc,
        a < b ==> ld[a].pc < ld[b].pc,
    decreases b,
{
    if a < b {
        lemma_ld_order(ld, a, b - 1);
    }
}

proof fn lemma_mm_order(mm: Seq<PfMmaSite>, a: int, b: int)
    requires
        0 <= a <= b < mm.len(),
        forall|i: int| 0 < i < mm.len() ==> mm[i - 1].pc < (#[trigger] mm[i]).pc,
    ensures
        mm[a].pc <= mm[b].pc,
        a < b ==> mm[a].pc < mm[b].pc,
    decreases b,
{
    if a < b {
        lemma_mm_order(mm, a, b - 1);
    }
}

proof fn lemma_site_adjacent(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
    ensures
        ({
            let ld = plan.flavor->MmaScalarEpi_ld_sites@;
            let mm = plan.flavor->MmaScalarEpi_mma_sites@;
            ld.len() == 16 && mm.len() == 32 && (forall|i: int|
                0 < i < 16 ==> ld[i - 1].pc < (#[trigger] ld[i]).pc) && (forall|i: int|
                0 <= i < 32 ==> {
                    let ks = (i / 8) as u32;
                    let pc = (#[trigger] mm[i]).pc;
                    &&& (i > 0 ==> mm[i - 1].pc < pc)
                    &&& ld[4 * (ks as int) + 3].pc < pc
                    &&& (ks < 3 ==> pc < ld[4 * (ks as int + 1)].pc)
                })
        }),
{
    reveal(pf_compute_valid);
}

proof fn lemma_cross_order(se: PfStepEnv, plan: &PrefetchPlan, i: int, j: int)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
        0 <= i < 16,
        0 <= j < 32,
    ensures
        ({
            let ld = plan.flavor->MmaScalarEpi_ld_sites@;
            let mm = plan.flavor->MmaScalarEpi_mma_sites@;
            if i / 4 <= j / 8 {
                ld[i].pc < mm[j].pc
            } else {
                mm[j].pc < ld[i].pc
            }
        }),
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    lemma_site_adjacent(se, plan);
    let ks = (j / 8) as u32;
    if i / 4 <= j / 8 {
        lemma_ld_order(ld, i, 4 * (ks as int) + 3);
    } else {
        lemma_ld_order(ld, 4 * (ks as int + 1), i);
    }
}

/// All four loads precede every use in the slice. Distinct slices are ordered.
pub(super) proof fn lemma_site_order(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
    ensures
        ({
            let ld = plan.flavor->MmaScalarEpi_ld_sites@;
            let mm = plan.flavor->MmaScalarEpi_mma_sites@;
            &&& ld.len() == 16 && mm.len() == 32
            &&& (forall|i: int, j: int|
                0 <= i < j < 16 ==> (#[trigger] ld[i]).pc < (#[trigger] ld[j]).pc)
            &&& (forall|i: int, j: int|
                0 <= i < j < 32 ==> (#[trigger] mm[i]).pc < (#[trigger] mm[j]).pc)
            &&& (forall|i: int, j: int|
                0 <= i < 16 && 0 <= j < 32 ==> if i / 4 <= j / 8 {
                    (#[trigger] ld[i]).pc < (#[trigger] mm[j]).pc
                } else {
                    mm[j].pc < ld[i].pc
                })
        }),
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    lemma_site_adjacent(se, plan);
    assert forall|i: int, j: int| 0 <= i < j < 16 implies (#[trigger] ld[i]).pc < (
    #[trigger] ld[j]).pc by {
        lemma_ld_order(ld, i, j);
    }
    assert forall|i: int, j: int| 0 <= i < j < 32 implies (#[trigger] mm[i]).pc < (
    #[trigger] mm[j]).pc by {
        lemma_mm_order(mm, i, j);
    }
    assert forall|i: int, j: int| 0 <= i < 16 && 0 <= j < 32 implies if i / 4 <= j / 8 {
        (#[trigger] ld[i]).pc < (#[trigger] mm[j]).pc
    } else {
        mm[j].pc < ld[i].pc
    } by {
        lemma_cross_order(se, plan, i, j);
    }
}

pub(super) proof fn lemma_mma_entry(x: PfMmaCtx, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_step_env_ok(x.se),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        x.se.rc.lay == plan.lay && x.se.rc.cs == plan.cs,
        pf_cta_inv(x.se, plan, x.g, x.pre),
        x.g.phase == 1,
        plan.flavor is MmaScalarEpi,
        pf_comp_bounds(plan).0 <= x.pc() <= pf_comp_bounds(plan).1,
        forall|t: int| 0 <= t < x.se.contexts.len() ==> (#[trigger] x.pre.threads[t]).pc == x.pc(),
    ensures
        x.ready(plan),
{
    let se = x.se;
    let rc = se.rc;
    let g = x.g;
    let pre = x.pre;
    let rs = g.ring;
    let si = x.slot();
    let stages = rc.lay.stages as nat;
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    assert(!rc.lay.is_tma_epi() && plan.acc_regs().len() == 32 && (forall|i: int, j: int|
        0 <= i < 32 && 0 <= j < 32 && i != j ==> (#[trigger] plan.acc_regs()[i]).id != (
        #[trigger] plan.acc_regs()[j]).id) && plan.sym_at@[x.pc() as int].f@.len() <= u32::MAX
        && plan.sym_at@[x.pc() as int].r@.len() == plan.sym_at@[x.pc() as int + 1].r@.len()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(rc.lay.tile_m == 32 && rc.lay.tile_n == 32 && rc.lay.tile_k == 64 && rc.lay.a_bytes
        == 4096 && rc.lay.b_bytes == 4096 && se.contexts.len() == 32 && stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    assert(pre.pending_wgmmas.len() == 0 && pre.pending_stores.len() == 0) by {
        reveal(pf_epi_scalar_inv);
    }
    reveal(pf_ctrl_inv);
    assert(g.th_iter[0] == rs.cons_k && rs.cons_k < pf_num_iters(rc.lay));
    assert(rs.cur_waited_full);
    let arrived = Seq::new(32, |u: int| !pf_th_needs_arrive(plan, g, pre, u));
    assert forall|u: int| 0 <= u < 32 implies #[trigger] arrived[u] by {
        assert(pre.threads[u].pc == x.pc());
    }
    lemma_count_unarrived_all_true(arrived, 32);
    assert(rs.rem_arrive == 0);
    assert(rs.slots.len() == stages && rs.slots[si as int].lap == rs.cons_k / stages
        && pf_slot_done(rs.slots[si as int])) by {
        reveal(pf_ring_full_bars);
        assert(pf_cons_laps_done(rs.cons_k, stages, si) == rs.cons_k / stages);
    }
}

proof fn lemma_init_no_warp(se: PfStepEnv, plan: &PrefetchPlan, pc: int)
    requires
        pf_init_valid(plan, &se.rc.l, se.lines),
        0 <= pc <= plan.barsync_pc,
    ensures
        !line_in_scope(se.lines[pc], CollectiveScope::Warp),
{
    reveal(pf_init_valid);
    if exists|i: int| 0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pc {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pc;
        assert(plan.init_sites@[i].pc == pc);
    } else if pc != plan.init_br_pc && pc != plan.init_fence_pc && pc != plan.barsync_pc {
        lemma_pf_pure_not_collective(
            &se.rc.l,
            plan.env,
            se.lines[pc],
            plan.sym_at@[pc],
            plan.sym_at@[pc + 1],
        );
    }
}

pub(super) proof fn lemma_warp_pc(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, pc: nat)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
        pc <= plan.ret_pc,
        line_in_scope(se.lines[pc as int], CollectiveScope::Warp),
    ensures
        pf_is_mma_pc(plan, pc),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if pc <= plan.barsync_pc {
        lemma_init_no_warp(se, plan, pc as int);
    } else if pc == plan.ret_pc {
        reveal(PrefetchPlan::geo_valid);
    } else if !pf_is_mma_pc(plan, pc) {
        assert(pc != plan.pro_br_pc && !(exists|s: int|
            0 <= s < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[s]).a_pc == pc
                || plan.pro_slots@[s].b_pc == pc || plan.pro_slots@[s].expect_pc == pc))) by {
            reveal(pf_pro_valid);
        }
        let pr = plan.prod;
        assert(pc != plan.loop_br_pc && pc != pr.outer_br_pc && pc != pr.inner_br_pc && pc
            != pr.wait_empty_pc && pc != pr.wait_empty_pc + 1 && pc != pr.a_pc && pc != pr.b_pc
            && pc != pr.expect_pc && pc != plan.wait_full_pc && pc != plan.wait_full_pc + 1 && pc
            != plan.arrive_empty_pc && pc != plan.loop_back_pc) by {
            reveal(pf_loop_ctrl_valid);
        }
        if let PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, store_sites, .. } = plan.flavor {
            assert(ld_sites@.len() == 16 && mma_sites@.len() == 32) by {
                reveal(pf_compute_valid);
            }
            assert(forall|i: int|
                0 <= i < store_sites@.len() ==> (#[trigger] store_sites@[i]).pc != pc) by {
                reveal(pf_epi_valid);
            }
        }
        let next = lemma_pf_phase1_pure_line_exists(plan, &se.rc.s, p, &se.rc.l, se.lines, pc);
        lemma_pf_pure_not_collective(
            &se.rc.l,
            plan.env,
            se.lines[pc as int],
            plan.sym_at@[pc as int],
            next,
        );
    }
}

} // verus!
