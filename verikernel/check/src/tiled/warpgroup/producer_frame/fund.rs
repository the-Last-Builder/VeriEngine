//! Expect-tx pays exactly the bytes of the two issued loads, including
//! any bytes which the TMA engine already completed before the arrival.
use super::super::slot_ownership::tma_g2s_facts::lemma_g2s_static_facts;
use super::super::slot_ownership::tma_g2s_slot_self::*;
use super::super::sym_eq::*;
use super::barriers::*;
use super::hazards::*;
use super::pcs_facts::*;
use super::ring::*;
use super::step::*;
use super::*;
use verikernel_model::ir::MbarTarget;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;

verus! {

impl Step {
    pub open spec fn complete(self) -> bool {
        self.current()->Filling_a_done && self.current()->Filling_b_done
    }

    pub open spec fn bytes(self) -> int {
        self.plan.layout.a_bytes as int + self.plan.layout.b_bytes as int
    }

    pub open spec fn funded(self) -> phase::Phase {
        phase::change(
            self.pre.barriers[self.full()],
            phase::Change::Arrive(self.bytes() as u32),
        )->Some_0
    }

    pub open spec fn tx_post(self) -> CtaState {
        let pre = self.pre;
        let th = pre.threads[0];
        let key = (self.full(), self.epoch());
        let vc = if pre.barrier_phase_vclock.dom().contains(key) {
            pre.barrier_phase_vclock[key]
        } else {
            Seq::new(self.ctx.n_threads(), |_: int| 0nat)
        };
        let acq = if pre.barrier_phase_tma.dom().contains(key) {
            pre.barrier_phase_tma[key]
        } else {
            Map::empty()
        };
        CtaState {
            threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
            barriers: pre.barriers.insert(self.full(), self.funded()),
            barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                key,
                vclock_max_two(vc, pre.vclock[0]),
            ),
            barrier_phase_tma: pre.barrier_phase_tma.insert(
                key,
                map_max_nat(acq, pre.tma_acquired[0]),
            ),
            vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
            wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, self.line()->Inst_inst),
            ..pre
        }
    }
}

proof fn lemma_debt(s: Step)
    requires
        s.transfer(),
        s.funding(),
    ensures
        ({
            let fb = s.pre.barriers[s.full()];
            &&& fb.observed && fb.pending == 1 && fb.expected == 1
            &&& -s.bytes() <= fb.debt <= 0
            &&& (fb.debt == -s.bytes() <==> s.complete())
        }),
{
    lemma_ring(s);
    lemma_owner(s);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let a = s.current()->Filling_a_done;
    let b = s.current()->Filling_b_done;
    reveal(wg_slot_clause);
    lemma_slot_clause_filling_bridge(ctx, plan, pre, g, s.stage());
    let ia = if a {
        0int
    } else {
        let i = choose|i: int|
            0 <= i < pre.pending_loads.len() && (#[trigger] pre.pending_loads[i]).smem_addr
                == s.a_addr();
        lemma_prior_load(s, i);
        i
    };
    let ib = if b {
        0int
    } else {
        let i = choose|i: int|
            0 <= i < pre.pending_loads.len() && (#[trigger] pre.pending_loads[i]).smem_addr
                == s.b_addr();
        lemma_prior_load(s, i);
        i
    };
    let ra = if a {
        0nat
    } else {
        pre.pending_loads[ia].remaining_bytes
    };
    let rb = if b {
        0nat
    } else {
        pre.pending_loads[ib].remaining_bytes
    };
    assert(pre.barriers[s.full()].debt == ra + rb - s.bytes());
}

pub proof fn lemma_fund(s: Step)
    requires
        s.transfer(),
        s.funding(),
    ensures
        s.runs(s.tx_post()),
        s.line() is Inst,
        s.line()->Inst_inst is MbarrierArriveExpectTx,
        s.funded().address == s.full(),
        s.funded().expected == 1,
        s.funded().debt == s.pre.barriers[s.full()].debt + s.bytes(),
        if s.complete() {
            s.funded().pending == 1 && s.funded().debt == 0 && s.funded().generation == s.epoch()
                + 1
        } else {
            s.funded().pending == 0 && s.funded().debt > 0 && s.funded().generation == s.epoch()
        },
{
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    lemma_ring(s);
    lemma_owner(s);
    lemma_debt(s);
    lemma_thread(s);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_ring_bar(ctx, plan, s.stage());
    lemma_g2s_static_facts(ctx, plan, true);
    assert(pre.barriers[s.full()].address == s.full()) by {
        reveal(wg_slot_clause);
    };
    assert(phase::change(pre.barriers[s.full()], phase::Change::Arrive(s.bytes() as u32)) is Some);
    if let FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: MbarTarget::AddrReg { addr }, .. },
    } = s.line() {
        lemma_matches_get_r(plan.sym_at@[s.pc()], s.env(), pre.threads[0], addr);
        assert(spec_current_r(pre.threads[0], addr) == Ok(s.full()));
    }
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, 0, s.line()->Inst_inst));
    reveal(cta_step_single_thread);
}

} // verus!
