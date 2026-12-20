//! A failed empty-barrier poll retries. A successful poll either observes an
//! initially empty slot or acquires the consumers' preceding release.
use super::super::plan_geo::*;
use super::super::slot_ownership::tma_g2s_slot_self::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_sound::*;
use super::barriers::*;
use super::pcs_facts::*;
use super::ring::*;
use super::step::*;
use super::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ir::{MbarTarget, ParityOperand};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};

verus! {

pub open spec fn waiting(s: Step) -> bool {
    s.ring() && s.pc() == s.plan.pcs.prod_wait_pc
}

spec fn poll(s: Step, ready: bool) -> CtaState {
    let pre = s.pre;
    let wp = wg_wait_pred(s.ctx.lines(), s.plan.pcs.prod_wait_pc);
    let em = s.empty();
    mbar_wait_post(
        pre,
        0,
        pre.threads[0],
        wp,
        em,
        pre.barriers[em],
        wg_cursor_val(pre.consumer_cursor[0], em),
        s.epoch() == 0,
        s.line()->Inst_inst,
        ready,
    )
}

proof fn lemma_wait_operands(s: Step)
    requires
        waiting(s),
    ensures
        match s.line() {
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } } => {
                &&& resolve_mbar_target(&s.ctx.l, s.ctx.place(), s.pre.threads[0], target) == Some(
                    s.empty(),
                )
                &&& transaction::resolve_parity(s.pre.threads[0], parity) == Some(
                    ((1 + s.epoch()) % 2) as int,
                )
                &&& pred == wg_wait_pred(s.ctx.lines(), s.plan.pcs.prod_wait_pc)
                &&& pred.id < s.pre.threads[0].p.len()
            },
            _ => false,
        },
{
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    lemma_ring(s);
    lemma_thread(s);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_ring_bar(ctx, plan, s.stage());
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    let sym = plan.sym_at@[s.pc()];
    if let FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity {
            target: MbarTarget::AddrReg { addr },
            parity: ParityOperand::Reg { reg },
            ..
        },
    } = s.line() {
        lemma_matches_get_r(sym, s.env(), pre.threads[0], addr);
        lemma_matches_get_r(sym, s.env(), pre.threads[0], reg);
        assert(spec_current_r(pre.threads[0], addr) == Ok(s.empty()));
        assert(spec_current_r(pre.threads[0], reg) == Ok(((1 + s.epoch()) % 2) as int));
    }
}

proof fn lemma_wait_epoch(s: Step)
    requires
        waiting(s),
    ensures
        wg_cursor_val(s.pre.consumer_cursor[0], s.empty()) == (if s.epoch() == 0 {
            0nat
        } else {
            (s.epoch() - 1) as nat
        }),
        ({
            let b = s.pre.barriers[s.empty()];
            let ep = s.epoch();
            &&& (ep == 0 ==> b.generation == 0 && b.observed)
            &&& (ep > 0 ==> phase::waiting_for(b, (ep - 1) as nat, ((ep + 1) % 2) as int))
            &&& (phase::parity_passes(b, ((ep + 1) % 2) as int) ==> b.generation == ep
                && s.g.slots[s.stage() as int] == (SlotPhase::Empty { epoch: ep }))
        }),
{
    hide(slot_laps_done);
    lemma_ring(s);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    reveal(wg_cta_inv);
    reveal(wg_prod_inv);
    reveal(wg_slot_clause);
    let ep = s.epoch();
    let b = pre.barriers[s.empty()];
    match g.slots[s.stage() as int] {
        SlotPhase::Empty { .. } => {
            assert(b.generation == ep);
        },
        SlotPhase::Filling { tx_funded, .. } => {
            assert(tx_funded && b.generation + 1 == ep);
        },
        SlotPhase::Readable { .. } => {
            assert(b.generation + 1 == ep);
        },
    }
}

/// Construct a retry for progress, or classify either outcome of an actual step.
proof fn lemma_poll(s: Step, actual: Option<CtaState>) -> (ready: bool)
    requires
        waiting(s),
        actual is Some ==> s.runs(actual->Some_0),
    ensures
        s.runs(poll(s, ready)),
        actual is Some ==> poll(s, ready) == actual->Some_0,
        ready ==> phase::parity_passes(s.pre.barriers[s.empty()], ((s.epoch() + 1) % 2) as int),
{
    lemma_wait_operands(s);
    lemma_wait_epoch(s);
    lemma_thread(s);
    lemma_ring(s);
    let pre = s.pre;
    let b = pre.barriers[s.empty()];
    let cursor = wg_cursor_val(pre.consumer_cursor[0], s.empty());
    let bit = ((s.epoch() + 1) % 2) as int;
    assert((cursor == 0 && b.generation == 0 && bit == 1) == (s.epoch() == 0));
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, 0, s.line()->Inst_inst));
    reveal(cta_step_single_thread);
    if actual is Some && actual->Some_0 != poll(s, false) {
        true
    } else {
        false
    }
}

proof fn lemma_wait_frame(s: Step, post: CtaState, ready: bool)
    requires
        waiting(s),
        post == poll(s, ready),
        ready ==> phase::parity_passes(s.pre.barriers[s.empty()], ((s.epoch() + 1) % 2) as int),
    ensures
        s.ring_frame(post, s.g),
        post.threads[0].p[wg_wait_pred(s.ctx.lines(), s.plan.pcs.prod_wait_pc).id as int] == Some(
            ready,
        ),
        post.threads[0].p.len() == s.pre.threads[0].p.len(),
        post.pending_loads == s.pre.pending_loads,
        post.barrier_phase_vclock == s.pre.barrier_phase_vclock,
        post.barrier_phase_tma == s.pre.barrier_phase_tma,
        post.barriers[s.full()] == s.pre.barriers[s.full()],
        post.barriers[s.empty()] == (phase::Phase {
            observed: ready || s.pre.barriers[s.empty()].observed,
            ..s.pre.barriers[s.empty()]
        }),
        post.tma_acquired[0] == s.pre.tma_acquired[0] || (ready && s.epoch() > 0),
        ready && s.epoch() > 0 ==> tma_has_acquired(
            post.tma_acquired[0],
            s.full(),
            (s.epoch() - 1) as nat,
        ) && forall|u: int|
            0 <= u < s.ctx.n_threads() ==> (#[trigger] post.vclock[0][u])
                >= s.pre.barrier_phase_vclock[(s.empty(), (s.epoch() - 1) as nat)][u],
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    lemma_ring(s);
    lemma_wait_epoch(s);
    lemma_wait_operands(s);
    lemma_thread(s);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    assert(g.slots.update(s.stage() as int, g.slots[s.stage() as int]) =~= g.slots);
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(pre.consumer_cursor.update(0, post.consumer_cursor[0]) =~= post.consumer_cursor);
    assert(pre.tma_acquired.update(0, post.tma_acquired[0]) =~= post.tma_acquired);
    assert(pre.vclock.update(0, post.vclock[0]) =~= post.vclock);
    if ready && s.epoch() > 0 {
        let key = (s.empty(), (s.epoch() - 1) as nat);
        reveal(wg_slot_clause);
        assert(pre.barrier_phase_vclock.dom().contains(key));
        assert(pre.barrier_phase_tma.dom().contains(key));
        assert(tma_has_acquired(pre.barrier_phase_tma[key], s.full(), (s.epoch() - 1) as nat));
        assert(tma_has_acquired(post.tma_acquired[0], s.full(), (s.epoch() - 1) as nat));
    }
}

proof fn lemma_wait_prod(s: Step, post: CtaState, ready: bool)
    requires
        waiting(s),
        post == poll(s, ready),
        s.runs(post),
        ready ==> phase::parity_passes(s.pre.barriers[s.empty()], ((s.epoch() + 1) % 2) as int),
    ensures
        wg_prod_inv(s.ctx, s.plan, post, s.g),
{
    hide(slot_laps_done);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    lemma_ring(s);
    lemma_thread(s);
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wait_operands(s);
    lemma_wait_epoch(s);
    lemma_wait_frame(s, post, ready);
    let p = plan.pcs;
    let lay = plan.layout;
    let wp = wg_wait_pred(ctx.lines(), p.prod_wait_pc);
    let th = post.threads[0];
    assert(th.pc == p.prod_wait_bra_pc);
    assert(wg_passed_wait(ctx.lines(), p.prod_wait_pc, p.prod_wait_bra_pc, p.prod_back_bra_pc, th)
        == ready);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    let sym = plan.sym_at@[s.pc()];
    lemma_matches_update_p(sym, s.env(), pre.threads[0], wp.id, WgSymPred::WaitReady, ready);
    assert(plan.sym_at@[th.pc as int].matches_thread(s.env(), th)) by {
        reveal(WgSymFile::matches_thread);
    };
    reveal(wg_cta_inv);
    reveal(wg_prod_inv);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    assert forall|i: nat| i < lay.stages as nat implies {
        let em = #[trigger] lay.empty_bar_addr(&ctx.l, ctx.place(), i);
        let laps = slot_laps_done(s.iter(), lay.stages as nat, i);
        wg_cursor_val(post.consumer_cursor[0], em) == if i == s.stage() && ready {
            laps
        } else if laps == 0 {
            0nat
        } else {
            (laps - 1) as nat
        }
    } by {
        let em = lay.empty_bar_addr(&ctx.l, ctx.place(), i);
        if i != s.stage() {
            assert(em != s.empty());
        }
    };
    assert forall|t: int| 0 < t < 128 implies (#[trigger] post.threads[t]) == pre.threads[t]
        && post.consumer_cursor[t] == pre.consumer_cursor[t] by {};
}

pub proof fn lemma_wait(s: Step, actual: Option<CtaState>) -> (post: CtaState)
    requires
        waiting(s),
        actual is Some ==> s.runs(actual->Some_0),
    ensures
        s.runs(post),
        actual is Some ==> post == actual->Some_0,
        wg_cta_inv(s.ctx, s.plan, post, s.g),
{
    hide(slot_laps_done);
    hide(wg_cons_done_k);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let ready = lemma_poll(s, actual);
    let post = poll(s, ready);
    lemma_ring(s);
    lemma_wait_epoch(s);
    lemma_wait_frame(s, post, ready);
    lemma_wait_prod(s, post, ready);
    lemma_ring_progress(s, post, g);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    reveal(wg_cta_inv);
    lemma_project_pending_loads_inv(ctx, plan, pre, g);
    if post.pending_loads.len() > 0 {
        lemma_filling_witness(ctx, plan, pre, g);
    }
    assert(wg_pending_loads_inv(ctx, plan, post, g));
    lemma_release(s, post, g, s.stage());
    assert(wg_slot_clause(ctx, plan, post, g, s.stage())) by {
        assert(wg_prod_issued_k(plan.pcs, g, post, 0) == s.iter());
        reveal(wg_slot_clause);
        let i = s.stage();
        lemma_empty_reads(ctx, plan, pre, g, i);
        if ready {
            assert(g.slots[i as int] == (SlotPhase::Empty { epoch: s.epoch() }));
        }
        match g.slots[i as int] {
            SlotPhase::Filling { epoch, tx_funded, .. } => {
                assert(tx_funded);
                lemma_slot_clause_filling_bridge(ctx, plan, pre, g, i);
                assert(wg_slot_clause(ctx, plan, post, g, i));
            },
            SlotPhase::Readable { .. } => {
                assert(wg_slot_clause(ctx, plan, post, g, i));
            },
            _ => {
                assert(wg_slot_clause(ctx, plan, post, g, i));
            },
        }
    };
    lemma_ring_finish(s, post, g);
    post
}

} // verus!
