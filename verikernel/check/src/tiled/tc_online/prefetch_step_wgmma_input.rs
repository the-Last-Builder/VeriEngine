//! Common control, acquisition and instruction facts at a warpgroup rendezvous.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_wgmma::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_common::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// The checked plan and CTA state before a warpgroup instruction.
pub ghost struct PfWg {
    pub se: PfStepEnv,
    pub plan: PrefetchPlan,
    pub g: PrefetchGhost,
    pub pre: CtaState,
}

impl PfWg {
    pub(super) open spec fn pc(self) -> nat {
        self.pre.threads[0].pc
    }

    pub(super) open spec fn step(self, post: CtaState) -> bool {
        let se = self.se;
        cta_step_warpgroup(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            self.pre,
            post,
            0,
            self.pc(),
        )
    }

    pub(super) open spec fn cta(self, post: CtaState) -> bool {
        let se = self.se;
        let rc = se.rc;
        cta_step(
            &rc.s,
            &rc.l,
            &rc.inp,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            se.contexts,
            self.pre,
            post,
        )
    }

    pub(super) open spec fn desc(self, ks: int) -> WgmmaIssueDesc {
        let se = self.se;
        let f = self.plan.flavor;
        WgmmaIssueDesc {
            l: se.rc.l,
            svc: se.svc,
            c: se.c,
            place: se.rc.place,
            lines: se.lines,
            spc: self.pc(),
            d_regs: self.plan.acc_regs(),
            desc_a: f->WgmmaTmaEpi_desc_a_regs@[ks],
            desc_b: f->WgmmaTmaEpi_desc_b_regs@[ks],
            n_dim: se.rc.lay.tile_n,
        }
    }

    pub(super) open spec fn issue(self, ks: int) -> bool {
        0 <= ks < 4 && self.plan.flavor->WgmmaTmaEpi_issue_pcs@[ks] == self.pc()
    }

    pub(super) open spec fn input(self) -> bool {
        let se = self.se;
        let rc = se.rc;
        let plan = &self.plan;
        let pre = self.pre;
        let g = self.g;
        let pc = self.pc();
        let (lo, hi) = pf_comp_bounds(plan);
        let stages = rc.lay.stages as nat;
        let ck = g.ring.cons_k;
        let si = ck % stages;
        &&& pf_step_env_ok(se)
        &&& rc.lay == plan.lay && rc.cs == plan.cs
        &&& plan.flavor is WgmmaTmaEpi
        &&& rc.lay.is_tma_epi() && rc.lay.num_threads == 128 && stages >= 2
        &&& rc.lay.tile_m == 64 && rc.lay.tile_k == 64
        &&& (rc.lay.tile_n == 64 || rc.lay.tile_n == 128 || rc.lay.tile_n == 256)
        &&& 1 <= rc.lay.n_blks <= 4 && plan.acc_regs().len() == rc.lay.num_acc()
        &&& pf_compute_valid(plan, &rc.l, se.lines) && pf_epi_valid(plan, &rc.l, se.lines)
        &&& plan.barsync_pc < plan.pro_br_pc < plan.pro_join_pc < plan.loop_hdr_pc
        &&& plan.loop_hdr_pc < plan.loop_br_pc < plan.prod.outer_br_pc < plan.prod.inner_br_pc
        &&& plan.prod.inner_br_pc < plan.prod.wait_empty_pc < plan.prod.expect_pc
        &&& plan.prod.expect_pc < plan.prod.inner_join_pc < plan.prod.outer_join_pc
        &&& plan.prod.outer_join_pc < plan.wait_full_pc && plan.wait_full_pc + 1 < lo
        &&& lo <= pc <= hi < plan.arrive_empty_pc < plan.loop_back_pc
        &&& plan.loop_back_pc < plan.loop_exit_pc < plan.ret_pc < se.lines.len()
        &&& plan.sym_at@[pc as int].f@.len() <= u32::MAX
        &&& pf_sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[pc as int + 1])
        &&& pf_cta_inv(se, plan, g, pre)
        &&& g.phase == 1 && cta_state_shapes(pre, 128) && cta_threads_well_formed(pre)
        &&& pre.pending_stores.len() == 0
        &&& pf_ring_inv(rc, g.ring, pre)
        &&& ck < pf_num_iters(rc.lay) && g.ring.cur_waited_full && g.ring.rem_arrive == 0
        &&& g.ring.slots[si as int].lap == ck / stages && pf_slot_done(g.ring.slots[si as int])
        &&& (forall|t: int|
            0 <= t < 128 ==> {
                &&& (#[trigger] pre.threads[t]).pc == pc && g.th_iter[t] == ck
                &&& pre.wg_branch_history[t] == pre.wg_branch_history[0]
                &&& tma_has_acquired(
                    pre.tma_acquired[t],
                    pf_full_bar(&rc.l, rc.place, rc.lay, si),
                    ck / stages,
                )
            })
    }
}

proof fn lemma_no_stores(x: PfWg)
    requires
        x.plan.flavor is WgmmaTmaEpi,
        pf_epi_valid(&x.plan, &x.se.rc.l, x.se.lines),
        pf_epi_tma_stores_inv(x.se, &x.plan, x.g, x.pre),
        x.pc() < x.plan.loop_exit_pc,
    ensures
        x.pre.pending_stores.len() == 0,
{
    let sites = x.plan.flavor->WgmmaTmaEpi_epi_store_sites@;
    let exit = x.plan.loop_exit_pc as nat;
    assert(forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc > exit) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_tma_before_zero_le(sites, x.pc(), exit);
    reveal(pf_epi_tma_stores_inv);
    if x.pre.pending_stores.len() > 0 {
        assert(x.g.epi_stores_issued == 0);
        assert(x.pre.pending_stores[0].issuer == 0);
    }
}

pub(super) proof fn lemma_wg_input(x: PfWg, p: &KernelProgram)
    requires
        pf_step_env_ok(x.se),
        pf_plan_valid(&x.plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        x.se.rc.lay == x.plan.lay && x.se.rc.cs == x.plan.cs,
        pf_cta_inv(x.se, &x.plan, x.g, x.pre),
        x.g.phase == 1,
        pf_is_wgmma_pc(&x.plan, x.pc()),
        forall|t: int| 0 <= t < x.se.contexts.len() ==> (#[trigger] x.pre.threads[t]).pc == x.pc(),
    ensures
        x.input(),
{
    let se = x.se;
    let rc = se.rc;
    let lay = rc.lay;
    let plan = &x.plan;
    let g = x.g;
    let pre = x.pre;
    let pc = x.pc();
    let (lo, hi) = pf_comp_bounds(plan);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    assert(lay.is_tma_epi() && plan.acc_regs().len() == lay.num_acc()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(lay.num_threads == 128 && lay.stages >= 2 && lay.tile_m == 64 && lay.tile_k == 64 && (
    lay.tile_n == 64 || lay.tile_n == 128 || lay.tile_n == 256) && 1 <= lay.n_blks <= 4) by {
        reveal(PrefetchLayout::valid);
    }
    assert(plan.wait_full_pc + 1 < lo && lo <= pc <= hi < plan.arrive_empty_pc && pf_sym_subsumes(
        plan.sym_at@[pc as int],
        plan.sym_at@[pc as int + 1],
    )) by {
        reveal(pf_compute_valid);
        if pc != lo && pc != hi && pc != plan.flavor->WgmmaTmaEpi_wgmma_commit_pc {
            let ks = choose|ks: int|
                0 <= ks < 4 && #[trigger] plan.flavor->WgmmaTmaEpi_issue_pcs@[ks] == pc;
            assert(x.issue(ks));
        }
    }
    assert(plan.sym_at@[pc as int].f@.len() <= u32::MAX) by {
        reveal(PrefetchPlan::geo_valid);
    }
    lemma_no_stores(x);
    let ck = g.ring.cons_k;
    let stages = lay.stages as nat;
    let si = ck % stages;
    let mf = pf_full_bar(&rc.l, rc.place, lay, si);
    reveal(pf_ctrl_inv);
    assert(g.th_iter[0] == ck && ck < pf_num_iters(lay));
    assert(g.ring.cur_waited_full);
    assert forall|t: int| 0 <= t < 128 implies {
        &&& (#[trigger] pre.threads[t]).pc == pc && g.th_iter[t] == ck
        &&& pre.wg_branch_history[t] == pre.wg_branch_history[0]
        &&& tma_has_acquired(pre.tma_acquired[t], mf, ck / stages)
    } by {}
    lemma_count_unarrived_all_true(
        Seq::new(128, |u: int| !pf_th_needs_arrive(plan, g, pre, u)),
        128,
    );
    assert(g.ring.slots[si as int].lap == ck / stages && pf_slot_done(g.ring.slots[si as int])) by {
        reveal(pf_ring_full_bars);
        assert(pre.barriers[mf].generation > pf_cons_laps_done(ck, stages, si));
    }
}

/// The four issue sites are strictly ordered even when scalar instructions separate them.
pub(super) proof fn lemma_issue_count(sites: Seq<usize>, pc: nat, n: int)
    requires
        sites.len() == 4,
        0 <= n <= 4,
        forall|i: int| 0 <= i < 4 ==> ((#[trigger] sites[i]) < pc <==> i < n),
    ensures
        pf_wgmma_issued_before(sites, pc) == n,
{
    reveal_with_fuel(pf_wgmma_issued_before, 5);
    assert(sites.drop_last().last() == sites[2]);
    assert(sites.drop_last().drop_last().last() == sites[1]);
    assert(sites.drop_last().drop_last().drop_last().last() == sites[0]);
}

pub(super) proof fn lemma_issue_site(x: PfWg, ks: int)
    requires
        x.input(),
        x.issue(ks),
    ensures
        pf_comp_bounds(&x.plan).0 < x.pc() < x.plan.flavor->WgmmaTmaEpi_wgmma_commit_pc
            < pf_comp_bounds(&x.plan).1,
        x.pre.pending_wgmmas.len() == ks,
        pf_wgmma_issued_before(x.plan.flavor->WgmmaTmaEpi_issue_pcs@, x.pc() + 1) == ks + 1,
        match x.se.lines[x.pc() as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    d_regs,
                    desc_a,
                    desc_b,
                    n_dim,
                    scale_d,
                    trans_a,
                    trans_b,
                },
            } => d_regs@ == x.plan.acc_regs() && desc_a == x.desc(ks).desc_a && desc_b == x.desc(
                ks,
            ).desc_b && n_dim == x.se.rc.lay.tile_n && scale_d && !trans_a && !trans_b,
            _ => false,
        },
{
    let sites = x.plan.flavor->WgmmaTmaEpi_issue_pcs@;
    reveal(pf_compute_valid);
    assert(sites[0] < sites[1] < sites[2] < sites[3]);
    assert forall|i: int| 0 <= i < 4 implies ((#[trigger] sites[i]) < x.pc() <==> i < ks) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    assert forall|i: int| 0 <= i < 4 implies ((#[trigger] sites[i]) < x.pc() + 1 <==> i < ks
        + 1) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    lemma_issue_count(sites, x.pc(), ks);
    lemma_issue_count(sites, x.pc() + 1, ks + 1);
    reveal(pf_acc_wgmma_inv);
}

} // verus!
