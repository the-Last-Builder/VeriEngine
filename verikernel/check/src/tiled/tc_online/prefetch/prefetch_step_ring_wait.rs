//! Producer and consumer barrier polls, including the retry when a phase is ready.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_sync::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_ring::*;
pub use super::prefetch_step_ring::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_ring_control::*;
pub use super::prefetch_step_ring_frame::*;
use super::prefetch_step_ring_frame::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The barrier, ring slot and lap for a producer or consumer wait.
pub ghost struct PfRingWait {
    pub w: PfWaitSite,
    pub full: bool,
    pub si: nat,
    pub lap: nat,
}

pub(super) open spec fn pf_wait_at(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> PfRingWait {
    let rc = se.rc;
    let full = pre.threads[t].pc == plan.wait_full_pc;
    let k = if full {
        g.ring.cons_k
    } else {
        pf_prod_k_next(plan, g, pre)
    };
    let si = k % (rc.lay.stages as nat);
    let lap = k / (rc.lay.stages as nat);
    let pr = plan.prod;
    let w = if full {
        PfWaitSite {
            t,
            target: plan.wait_full_target,
            parity: plan.wait_full_par,
            pred: plan.wait_full_pred,
            addr: pf_full_bar(&rc.l, rc.place, rc.lay, si),
            bit: (lap % 2) as int,
        }
    } else {
        PfWaitSite {
            t,
            target: pr.wait_empty_target,
            parity: pr.wait_empty_par,
            pred: pr.wait_empty_pred,
            addr: pf_empty_bar(&rc.l, rc.place, rc.lay, si),
            bit: ((lap + 1) % 2) as int,
        }
    };
    PfRingWait { w, full, si, lap }
}

impl PfRingWait {
    pub(super) open spec fn initial(self) -> bool {
        !self.full && self.lap == 0
    }

    pub(super) open spec fn cursor(self) -> nat {
        if self.full || self.lap == 0 {
            self.lap
        } else {
            (self.lap - 1) as nat
        }
    }

    pub(super) open spec fn ready(self, pre: CtaState) -> bool {
        self.initial() || pre.barriers[self.w.addr].generation == self.cursor() + 1
    }

    spec fn inst(self) -> KernelInst {
        KernelInst::MbarrierWaitParity {
            target: self.w.target,
            parity: self.w.parity,
            pred: self.w.pred,
        }
    }

    spec fn post(self, pre: CtaState, passed: bool) -> CtaState {
        let w = self.w;
        mbar_wait_post(
            pre,
            w.t,
            pre.threads[w.t],
            w.pred,
            w.addr,
            pre.barriers[w.addr],
            self.cursor(),
            self.initial(),
            self.inst(),
            passed,
        )
    }
}

pub(super) open spec fn pf_poll_input(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    q: PfRingWait,
) -> bool {
    let t = q.w.t;
    &&& pf_ring_input(se, p, plan, g, pre, t)
    &&& q == pf_wait_at(se, plan, g, pre, t)
    &&& pre.threads[t].pc == plan.wait_full_pc || pre.threads[t].pc == plan.prod.wait_empty_pc
}

proof fn lemma_pf_wait_operands(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    q: PfRingWait,
)
    requires
        pf_poll_input(se, p, plan, g, pre, q),
    ensures
        se.lines[pre.threads[q.w.t].pc as int] == (FlatPtxLine::Inst { inst: q.inst() }),
        q.w.pred.id < pre.threads[q.w.t].p.len(),
        resolve_mbar_target(&se.rc.l, se.rc.place, pre.threads[q.w.t], q.w.target) == Some(
            q.w.addr,
        ),
        transaction::resolve_parity(pre.threads[q.w.t], q.w.parity) == Some(q.w.bit),
{
    let w = q.w;
    let t = w.t;
    let rc = se.rc;
    let pc = pre.threads[t].pc as int;
    let sym = plan.sym_at@[pc];
    lemma_pf_ring_entry(se, p, plan, g, pre, t);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let r = match w.parity {
        ParityOperand::Reg { reg } => reg,
        _ => Reg32 { id: 0 },
    };
    let sk = if q.full {
        1u8
    } else {
        2u8
    };
    let region = if q.full {
        rc.lay.full_region
    } else {
        rc.lay.empty_region
    };
    assert(se.lines[pc] == (FlatPtxLine::Inst { inst: q.inst() }) && w.pred.id < sym.p@.len()
        && pf_mbar_matches(sym, w.target, region, sk, 8, 0) && w.parity == (ParityOperand::Reg {
        reg: r,
    }) && r.id < sym.r@.len() && sym.r@[r.id as int] == if q.full {
        PfSymU32::CPar
    } else {
        PfSymU32::PPar
    }) by {
        reveal(pf_loop_ctrl_valid);
    }
    lemma_pf_sym_extract(se, plan, g, pre, t);
    let ac = PfAgreeCtx {
        l: rc.l,
        place: rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(rc, g, t),
    };
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    lemma_pf_agrees_dims(&sym, ac, pre.threads[t], iv);
    lemma_pf_agrees_r(&sym, ac, pre.threads[t], iv, r);
    lemma_pf_resolve_mbar(se, sym, g, pre.threads[t], iv, t);
    assert(pf_eval_slot(sk, rc.lay.stages as nat, g.th_iter[t]) == q.si);
}

spec fn pf_wait_phase(g: PrefetchGhost, pre: CtaState, q: PfRingWait) -> bool {
    let w = q.w;
    let b = pre.barriers[w.addr];
    let sl = g.ring.slots[q.si as int];
    let c = pre.consumer_cursor[w.t];
    &&& barrier_visible_to(pre, w.t, w.addr)
    &&& q.cursor() == (if c.dom().contains(w.addr) {
        c[w.addr]
    } else {
        0nat
    })
    &&& q.initial() == (q.cursor() == 0 && b.generation == 0 && w.bit == 1)
    &&& (q.initial() || phase::waiting_for(b, q.cursor(), w.bit))
    &&& phase::parity_passes(b, w.bit) == q.ready(pre)
    &&& sl.lap == q.cursor()
    &&& (!q.full ==> if q.initial() {
        !sl.active && !sl.waited_empty
    } else {
        pf_slot_done(sl) && (q.ready(pre) ==> g.ring.rem_arrive == 0)
    })
}

proof fn lemma_pf_poll_phase(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    q: PfRingWait,
)
    requires
        pf_poll_input(se, p, plan, g, pre, q),
    ensures
        pf_wait_phase(g, pre, q),
{
    let rc = se.rc;
    let stgs = rc.lay.stages as nat;
    let k = g.ring.cons_k;
    let sl = g.ring.slots[q.si as int];
    let mb = q.w.addr;
    lemma_pf_ring_entry(se, p, plan, g, pre, q.w.t);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    assert(barrier_visible_to(pre, q.w.t, mb)) by {
        reveal(pf_ring_bar_vis);
    }
    reveal(pf_ctrl_inv);
    if q.full {
        lemma_pf_wait_full_slot_lap(se, p, plan, g, pre, q.w.t);
        assert(sl.lap == q.lap);
        assert(q.lap <= pre.barriers[mb].generation <= q.lap + 1) by {
            reveal(pf_ring_full_bars);
        }
    } else {
        assert(pf_prod_k_next(plan, g, pre) == k + (stgs - 1) as nat);
        assert(q.w.t == 0 && q.si < stgs && pre.threads[0].pc == plan.prod.wait_empty_pc);
        reveal(pf_ring_empty_bars);
        if k == 0 {
            lemma_fundamental_div_mod_converse(stgs - 1, stgs as int, 0, stgs - 1);
            assert(q.lap == 0 && q.si == stgs - 1);
            assert(sl.lap == 0 && !sl.active && !sl.waited_empty);
        } else {
            let prev = (k - 1) as nat;
            let lap = prev / stgs;
            lemma_fundamental_div_mod(prev as int, stgs as int);
            assert(k + (stgs - 1) == (lap + 1) * stgs + prev % stgs) by (nonlinear_arith)
                requires
                    prev == k - 1,
                    prev == stgs * lap + prev % stgs,
            ;
            lemma_fundamental_div_mod_converse(
                k + (stgs - 1),
                stgs as int,
                (lap + 1) as int,
                (prev % stgs) as int,
            );
            assert(q.si == prev % stgs && q.lap == lap + 1);
            lemma_pf_done_c_prev(k, stgs);
            assert(sl.lap == lap && sl.active && sl.expect_done);
            assert(pf_slot_done(sl)) by {
                reveal(pf_ring_full_bars);
                assert(pre.barriers[pf_full_bar(&rc.l, rc.place, rc.lay, q.si)].generation > lap);
            }
            assert(pre.barriers[mb].generation == if g.ring.rem_arrive == 0 {
                lap + 1
            } else {
                lap
            });
        }
    }
    let b = pre.barriers[mb];
    let c = pre.consumer_cursor[q.w.t];
    assert(sl.lap == q.cursor());
    assert(q.cursor() == (if c.dom().contains(mb) {
        c[mb]
    } else {
        0nat
    }));
    assert(q.initial() == (q.cursor() == 0 && b.generation == 0 && q.w.bit == 1));
    assert(q.initial() || phase::waiting_for(b, q.cursor(), q.w.bit));
    assert(phase::parity_passes(b, q.w.bit) == q.ready(pre));
}

/// A wait invalidates the symbolic predicate even if the hardware reports a retry.
proof fn lemma_pf_poll_symbolic(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    q: PfRingWait,
)
    requires
        pf_poll_input(se, p, plan, gp.g, sp.pre, q),
        pf_ring_data_frame(se, gp, sp, q.w.t),
        sp.post == q.post(sp.pre, spec_current_p(sp.post.threads[q.w.t], q.w.pred) == Ok(true)),
    ensures
        pf_sym_inv(se, plan, gp.g2, sp.post),
{
    let t = q.w.t;
    let pc = sp.pre.threads[t].pc as int;
    let a = plan.sym_at@[pc];
    let b = plan.sym_at@[pc + 1];
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, gp.g, sp.pre, t);
    assert(pf_sym_dims_ok(a, p) && pf_sym_dims_ok(b, p)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(a.r@ =~= b.r@ && a.rd@ =~= b.rd@ && a.f@ =~= b.f@ && forall|i: int|
        0 <= i < a.p@.len() ==> b.p@[i] == if i == q.w.pred.id as int {
            PfSymPred::Unknown
        } else {
            a.p@[i]
        }) by {
        reveal(pf_loop_ctrl_valid);
    }
    lemma_pf_sym_wait_pred(se, plan, gp, sp, t, q.w.pred);
}

proof fn lemma_pf_poll_progress(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    outcome: (PfRingWait, bool),
) -> (g2: PrefetchGhost)
    requires
        pf_poll_input(se, p, plan, g, pre, outcome.0),
        outcome.1 ==> outcome.0.ready(pre),
    ensures
        pf_ring_progress(
            se,
            plan,
            PfGhostPair { g, g2 },
            PfStepPair { pre, post: outcome.0.post(pre, outcome.1) },
            outcome.0.w.t,
        ),
        outcome.0.post(pre, outcome.1).pending_loads == pre.pending_loads,
        outcome.0.full ==> g2.th_wf_passed[outcome.0.w.t] == outcome.1,
        spec_current_p(outcome.0.post(pre, outcome.1).threads[outcome.0.w.t], outcome.0.w.pred)
            == Ok(outcome.1),
{
    let (q, passed) = outcome;
    let w = q.w;
    let t = w.t;
    let rc = se.rc;
    let post = q.post(pre, passed);
    let sp = PfStepPair { pre, post };
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, g, pre, t);
    lemma_pf_wait_operands(se, p, plan, g, pre, q);
    lemma_pf_poll_phase(se, p, plan, g, pre, q);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(spec_current_p(post.threads[t], w.pred) == Ok(passed));
    assert(pre.barriers.dom().contains(w.addr) && (pre.barrier_phase_vclock.dom().contains(
        (w.addr, q.cursor()),
    ) ==> pre.barrier_phase_vclock[(w.addr, q.cursor())].len() == se.contexts.len())) by {
        reveal(pf_ring_bar_vis);
    }
    lemma_pf_mbar_wait_mono(pre, post, w, q.cursor(), q.initial(), passed);
    let g2 = if q.full {
        let ring = lemma_pf_wait_full_preserve(rc, g.ring, pre, post, w);
        PrefetchGhost { ring, th_wf_passed: g.th_wf_passed.update(t, passed), ..g }
    } else {
        let ring = lemma_pf_wait_empty_preserve(rc, g.ring, pre, post, w, q.si);
        PrefetchGhost { ring, ..g }
    };
    let gp = PfGhostPair { g, g2 };
    assert(pf_prod_k_next(plan, g2, post) == pf_prod_k_next(plan, g, pre));
    assert(pf_slots_match_pc0(plan, g2, post));
    assert(pf_ring_data_frame(se, gp, sp, t));
    assert(pf_ring_history(sp));
    assert(pf_ring_inv(rc, g2.ring, post));
    assert(g2.ring.cur_waited_full == (g.ring.cur_waited_full || (q.full && passed)));
    assert(cta_threads_well_formed(post)) by {
        assert forall|u: int| 0 <= u < post.threads.len() implies #[trigger] spec_state_well_formed(
            post.threads[u],
        ) by {
            assert(spec_state_well_formed(pre.threads[u]));
        }
    }
    let stages = rc.lay.stages as nat;
    assert forall|si: nat| si < stages implies {
        let e = #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        let c = pre.consumer_cursor[0];
        (if c.dom().contains(e) {
            c[e]
        } else {
            0nat
        }) == g.ring.slots[si as int].lap
    } by {
        reveal(pf_ctrl_inv);
    }
    assert forall|si: nat| si < stages implies {
        let e = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        let c = post.consumer_cursor[0];
        (if c.dom().contains(e) {
            c[e]
        } else {
            0nat
        }) == (#[trigger] g2.ring.slots[si as int]).lap
    } by {
        let e = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        if q.full || si != q.si {
            assert(e != w.addr);
            assert(post.consumer_cursor[0].get(e) == pre.consumer_cursor[0].get(e));
        }
    }
    assert(pf_ring_progress(se, plan, gp, sp, t));
    g2
}

proof fn lemma_pf_poll_finish(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    outcome: (PfRingWait, bool),
) -> (g2: PrefetchGhost)
    requires
        pf_poll_input(se, p, plan, g, pre, outcome.0),
        outcome.1 ==> outcome.0.ready(pre),
    ensures
        pf_cta_inv(se, plan, g2, outcome.0.post(pre, outcome.1)),
        outcome.0.full ==> g2.th_wf_passed[outcome.0.w.t] == outcome.1,
        spec_current_p(outcome.0.post(pre, outcome.1).threads[outcome.0.w.t], outcome.0.w.pred)
            == Ok(outcome.1),
{
    let (q, passed) = outcome;
    let w = q.w;
    let t = w.t;
    let rc = se.rc;
    let post = q.post(pre, passed);
    let sp = PfStepPair { pre, post };
    let g2 = lemma_pf_poll_progress(se, p, plan, g, pre, outcome);
    let gp = PfGhostPair { g, g2 };
    lemma_pf_ring_control(se, p, plan, gp, sp, t);
    lemma_pf_poll_symbolic(se, p, plan, gp, sp, q);
    assert(post.pending_loads.len() > 0 ==> (forall|blk: int|
        0 <= blk < rc.lay.n_blks ==> !g.epi_store_retired[blk]) && (forall|u: int|
        0 <= u < rc.lay.num_threads ==> g.scalar_stored[u] == 0)) by {
        reveal(pf_events_inv);
    }
    lemma_pf_ring_frame_acc_epi_ev(se, p, plan, gp, sp, t);
    g2
}

/// Both a retry and a successful poll may be legal. Give each its own ghost witness.
pub(super) proof fn lemma_pf_poll(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    q: PfRingWait,
) -> (res: (CtaState, PrefetchGhost, bool))
    requires
        pf_poll_input(se, p, plan, g, pre, q),
    ensures
        ({
            let (post, g2, ready) = res;
            let t = q.w.t;
            &&& ready == q.ready(pre)
            &&& pf_ring_successor(se, plan, pre, t, post, g2)
            &&& spec_current_p(post.threads[t], q.w.pred) == Ok(ready)
            &&& (q.full ==> g2.th_wf_passed[t] == ready)
        }),
{
    let rc = se.rc;
    let t = q.w.t;
    lemma_pf_ring_entry(se, p, plan, g, pre, t);
    lemma_pf_wait_operands(se, p, plan, g, pre, q);
    lemma_pf_poll_phase(se, p, plan, g, pre, q);
    lemma_pf_mbar_wait_core(se, pre, q.w, q.cursor(), q.initial(), q.ready(pre));
    let spin = lemma_pf_poll_finish(se, p, plan, g, pre, (q, false));
    let ready = q.ready(pre);
    let chosen = if ready {
        lemma_pf_poll_finish(se, p, plan, g, pre, (q, true))
    } else {
        spin
    };
    assert forall|p2: CtaState| #[trigger]
        cta_step_single_thread(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            se.lines,
            se.contexts,
            pre,
            p2,
            t,
        ) implies exists|other: PrefetchGhost| pf_cta_inv(se, plan, other, p2) by {
        if p2 == q.post(pre, false) {
            assert(pf_cta_inv(se, plan, spin, p2));
        } else {
            assert(pf_cta_inv(se, plan, chosen, p2));
        }
    }
    (q.post(pre, ready), chosen, ready)
}

} // verus!
