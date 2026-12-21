//! Choose a least iteration, breaking ties by program order.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn cycle(plan: WgPlan, st: CtaState, g: WgGhost, t: int) -> nat {
    if st.threads[t].pc == plan.pcs.ret_pc {
        plan.layout.trips()
    } else if t < 128 {
        g.prod_iter[t]
    } else {
        g.cons_iter[t - 128]
    }
}

pub open spec fn earlier(plan: WgPlan, st: CtaState, g: WgGhost, t: int, u: int) -> bool {
    cycle(plan, st, g, t) < cycle(plan, st, g, u) || (cycle(plan, st, g, t) == cycle(plan, st, g, u)
        && st.threads[t].pc <= st.threads[u].pc)
}

pub open spec fn first(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, t: int) -> bool {
    0 <= t < ctx.n_threads() && forall|u: int|
        0 <= u < ctx.n_threads() ==> #[trigger] earlier(plan, st, g, t, u)
}

pub proof fn lemma_least(plan: WgPlan, st: CtaState, g: WgGhost, n: nat) -> (t: int)
    requires
        n > 0,
    ensures
        0 <= t < n,
        forall|u: int| 0 <= u < n ==> #[trigger] earlier(plan, st, g, t, u),
    decreases n,
{
    if n == 1 {
        0int
    } else {
        let m = n - 1;
        let a = lemma_least(plan, st, g, m as nat);
        if earlier(plan, st, g, a, m) {
            a
        } else {
            assert forall|u: int| 0 <= u < n implies #[trigger] earlier(plan, st, g, m, u) by {
                if u < m {
                    assert(earlier(plan, st, g, a, u));
                }
            }
            m
        }
    }
}

pub proof fn lemma_order(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        ({
            let pcs = plan.pcs;
            &&& pcs.init_bra_pc < pcs.init_fence_pc < pcs.init_join_pc < pcs.bar_sync_pc
                < pcs.split_bra_pc
            &&& pcs.split_bra_pc + 1 == pcs.prod_dec_pc < pcs.prod_leader_bra_pc < pcs.prod_hdr_pc
            &&& pcs.prod_hdr_pc < pcs.prod_cond_bra_pc < pcs.prod_wait_label_pc
            &&& pcs.prod_wait_label_pc + 1 == pcs.prod_wait_pc && pcs.prod_wait_pc + 1
                == pcs.prod_wait_bra_pc
            &&& pcs.prod_wait_bra_pc < pcs.prod_tma_a_pc < pcs.prod_tma_b_pc < pcs.prod_tx_pc
                < pcs.prod_back_bra_pc
            &&& pcs.prod_back_bra_pc < pcs.prod_exit_label_pc < pcs.prod_skip_label_pc
                < pcs.prod_done_bra_pc < pcs.cons_label_pc
            &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc && pcs.cons_wait_pc + 1
                == pcs.cons_wait_bra_pc
            &&& ctx.lines()[pcs.ret_pc as int] is Ret
            &&& ctx.lines()[pcs.bar_sync_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BarSync,
            })
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
}

pub proof fn lemma_thread(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        0 <= t < ctx.n_threads(),
    ensures
        ({
            let p = plan.pcs;
            let pc = st.threads[t].pc;
            let k = cycle(plan, st, g, t);
            &&& st.threads.len() == ctx.n_threads()
            &&& pc <= p.ret_pc && k <= plan.layout.trips()
            &&& (g.bar_done <==> pc > p.bar_sync_pc)
            &&& (!g.bar_done ==> k == 0)
            &&& (g.bar_done && t < 128 ==> {
                &&& (g.wg_reg_done[0] <==> pc > p.prod_dec_pc)
                &&& (t > 0 && pc != p.ret_pc ==> k == 0)
                &&& (t == 0 ==> k == g.prod_iter[0] && (pc >= p.prod_exit_label_pc ==> k
                    == plan.layout.trips()) && (pc < p.prod_hdr_pc ==> k == 0) && (
                p.prod_cond_bra_pc < pc <= p.prod_back_bra_pc ==> k < plan.layout.trips()))
            })
            &&& (g.bar_done && 128 <= t ==> {
                &&& k == g.cons_iter[t - 128]
                &&& (g.wg_reg_done[1 + (t - 128) / 128] <==> pc > p.cons_inc_pc)
                &&& (pc < p.cons_hdr_pc ==> k == 0)
                &&& (pc >= p.cons_exit_label_pc ==> k == plan.layout.trips())
                &&& (p.cons_cond_bra_pc < pc <= p.cons_back_bra_pc ==> k < plan.layout.trips())
            })
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_prod_inv);
    reveal(wg_cons_inv);
    if t >= 128 {
        assert(st.threads[128 + (t - 128)] == st.threads[t]);
    }
}

pub proof fn lemma_at_ret(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        first(ctx, plan, st, g, t),
        st.threads[t].pc == plan.pcs.ret_pc,
    ensures
        g.bar_done,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] st.threads[u]).pc == plan.pcs.ret_pc,
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_thread(ctx, plan, st, g, t);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] st.threads[u]).pc
        == plan.pcs.ret_pc by {
        lemma_thread(ctx, plan, st, g, u);
        assert(earlier(plan, st, g, t, u));
    }
}

pub proof fn lemma_all_set(bs: Seq<bool>)
    requires
        forall|i: int| 0 <= i < bs.len() ==> #[trigger] bs[i],
    ensures
        wg_count_false(bs) == 0,
    decreases bs.len(),
{
    if bs.len() > 0 {
        assert forall|i: int|
            0 <= i < bs.drop_last().len() implies #[trigger] bs.drop_last()[i] by {
            assert(bs[i]);
        }
        lemma_all_set(bs.drop_last());
        assert(bs[bs.len() - 1]);
    }
}

pub proof fn lemma_drained(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        st.pending_loads.len() == 0,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] st.threads[u]).pc == plan.pcs.ret_pc,
    ensures
        cta_terminal(ctx.lines(), st),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let l = plan.layout;
    let p = plan.pcs;
    lemma_thread(ctx, plan, st, g, 0);
    assert(wg_prod_issued_k(p, g, st, 0) == l.trips());
    assert forall|ct: int| 0 <= ct < l.cons_threads() implies #[trigger] wg_cons_done_k(
        p,
        g,
        st,
        ct,
    ) == l.trips() by {
        lemma_thread(ctx, plan, st, g, 128 + ct);
    }
    reveal(wg_cta_inv);
    reveal(wg_slots_inv);
    reveal(wg_cons_inv);
    if st.pending_wgmmas.len() > 0 {
        let wg = st.pending_wgmmas[0].warpgroup;
        assert(1 <= wg < l.n_wgs());
        let cw = wg as int - 1;
        assert(g.wgmma_k[cw] <= l.k_steps);
        assert(st.threads[128 * (1 + cw)].pc == p.ret_pc);
        assert(st.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0);
        lemma_filter_elem_in_seq(st.pending_wgmmas, |pw: PendingWgmma| pw.warpgroup == wg, 0);
    }
    assert forall|si: nat| si < l.stages implies (#[trigger] g.slots[si as int]) is Empty by {
        let fm = l.full_bar_addr(&ctx.l, ctx.place(), si);
        assert(st.barriers[fm].expected == 1);
        if let SlotPhase::Readable { epoch, arrived } = g.slots[si as int] {
            assert forall|ct: int| 0 <= ct < arrived.len() implies #[trigger] arrived[ct] by {
                assert(wg_cons_done_k(p, g, st, ct) == l.trips());
                assert(slot_laps_done(wg_cons_done_k(p, g, st, ct), l.stages as nat, si) == epoch
                    + 1);
            }
            lemma_all_set(arrived);
        } else {
            assert(wg_cons_done_k(p, g, st, 0) == l.trips());
            assert(slot_laps_done(wg_cons_done_k(p, g, st, 0), l.stages as nat, si)
                == slot_laps_done(wg_prod_issued_k(p, g, st, 0), l.stages as nat, si));
        }
    }
    reveal(wg_prologue_inv);
    reveal(wg_epi_inv);
    assert(st.threads[128].pc == p.ret_pc);
    assert forall|addr: int| #[trigger]
        st.barriers.dom().contains(addr) implies st.barriers[addr].debt == 0
        && st.barriers[addr].pending == st.barriers[addr].expected by {
        if exists|si: nat|
            si < l.stages && (addr == l.full_bar_addr(&ctx.l, ctx.place(), si) || addr
                == l.empty_bar_addr(&ctx.l, ctx.place(), si)) {
            let si = choose|si: nat|
                si < l.stages && (addr == l.full_bar_addr(&ctx.l, ctx.place(), si) || addr
                    == l.empty_bar_addr(&ctx.l, ctx.place(), si));
            assert(g.slots[si as int] is Empty);
            assert(st.barriers[l.full_bar_addr(&ctx.l, ctx.place(), si)].expected == 1);
        } else if let WgEpiloguePlan::TmaStoreS2g { epi_bar_region, wait_pc, wait_bra_pc, .. } =
            plan.epilogue {
            assert(addr == region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0);
            assert(wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, p.ret_pc, st.threads[128]));
        }
    }
    reveal(cta_terminal);
}

} // verus!
