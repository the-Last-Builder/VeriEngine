//! Empty-barrier arrival after retiring Stage 1.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_arrive::*;
use super::cta_wgmma_clocks::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_seq_filter_elem_in_orig<T>(s: Seq<T>, f: spec_fn(T) -> bool, k: int)
    requires
        0 <= k < s.filter(f).len(),
    ensures
        exists|i: int| 0 <= i < s.len() && (#[trigger] s[i]) == s.filter(f)[k],
    decreases s.len(),
{
    reveal(Seq::filter);
    let prev = s.drop_last();
    if f(s.last()) {
        if k == prev.filter(f).len() as int {
            assert(s[s.len() - 1] == s.filter(f)[k]);
        } else {
            lemma_seq_filter_elem_in_orig(prev, f, k);
            let i = choose|i: int| 0 <= i < prev.len() && (#[trigger] prev[i]) == prev.filter(f)[k];
            assert(s[i] == s.filter(f)[k]);
        }
    } else {
        lemma_seq_filter_elem_in_orig(prev, f, k);
        let i = choose|i: int| 0 <= i < prev.len() && (#[trigger] prev[i]) == prev.filter(f)[k];
        assert(s[i] == s.filter(f)[k]);
    }
}

/// Updating `arrived[t]` from `false` to `true` decrements `arrived.filter(|b| !b).len()` by 1.
proof fn lemma_filter_false_update(s: Seq<bool>, t: int)
    requires
        0 <= t < s.len(),
        !s[t],
    ensures
        s.update(t, true).filter(|b: bool| !b).len() + 1 == s.filter(|b: bool| !b).len(),
        s.filter(|b: bool| !b).len() == 1 ==> forall|u: int| 0 <= u < s.len() && u != t ==> s[u],
    decreases s.len(),
{
    reveal(Seq::filter);
    let f = |b: bool| !b;
    let prev = s.drop_last();
    let s2 = s.update(t, true);
    if t == s.len() - 1 {
        assert(s2.drop_last() =~= prev);
        if s.filter(f).len() == 1 {
            assert(prev.filter(f).len() == 0);
            lemma_filter_false_empty(prev);
            assert forall|u: int| 0 <= u < s.len() && u != t implies s[u] by {
                assert(prev[u] == s[u]);
            }
        }
    } else {
        assert(s2.drop_last() =~= prev.update(t, true) && s2.last() == s.last());
        lemma_filter_false_update(prev, t);
        if s.filter(f).len() == 1 {
            assert(s.last() && prev.filter(f).len() == 1);
            assert forall|u: int| 0 <= u < s.len() && u != t implies s[u] by {
                if u < prev.len() {
                    assert(prev[u] == s[u]);
                }
            }
        }
    }
}

proof fn lemma_false_count_bound(s: Seq<bool>)
    ensures
        s.filter(|b: bool| !b).len() <= s.len(),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        lemma_false_count_bound(s.drop_last());
    }
}

proof fn lemma_filter_false_empty(s: Seq<bool>)
    requires
        s.filter(|b: bool| !b).len() == 0,
    ensures
        forall|u: int| 0 <= u < s.len() ==> s[u],
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        lemma_filter_false_empty(s.drop_last());
        assert forall|u: int| 0 <= u < s.len() implies s[u] by {
            if u < s.len() - 1 {
                assert(s.drop_last()[u] == s[u]);
            }
        }
    }
}

proof fn lemma_arrival_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
    ensures
        cta_state_shapes(pre, ctx.n_threads()),
        hopper_phase_clocks(pre, ctx.n_threads()),
        ({
            let n = ctx.n_threads();
            let geo = ctx.geo();
            let pc = ctx.plan.pcs.arrive_ce_pc as nat;
            let iter = g.th[t].iter;
            let cs = tc_c_slot(geo.stages as nat, iter);
            let em = ctx.empty_bar_addr(cs);
            let fm = ctx.full_bar_addr(cs);
            let lsc15 = ctx.plan.lp.lsc@[15];
            let ep = g.slots[cs as int]->Readable_ep;
            let arrived = g.slots[cs as int]->Readable_arrived;
            &&& g.slots[cs as int] == (TcSlotPhase::Readable { ep, iter, arrived })
            &&& !arrived[t] && arrived.len() == n
            &&& pre.barriers[em].observed && pre.barriers[em].generation == ep
                && pre.barriers[em].expected == n
            &&& pre.barriers[em].pending == arrived.filter(|b: bool| !b).len()
                && pre.barriers[em].debt == 0
            &&& arrived.update(t, true).filter(|b: bool| !b).len() + 1 == pre.barriers[em].pending
            &&& (pre.barriers[em].pending == 1 ==> forall|u: int|
                0 <= u < n && u != t ==> arrived[u])
            &&& tma_has_acquired(pre.tma_acquired[t], fm, ep)
            &&& em % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), em, 8)
            &&& spec_current_r(pre.threads[t], lsc15) == Ok(em)
            &&& barrier_visible_to(pre, t, em) && phase::valid(pre.barriers[em])
        }),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_cta_regions_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let fm = ctx.full_bar_addr(cs);
    let lsc15 = ctx.plan.lp.lsc@[15];
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    assert(cta_state_shapes(pre, n)) by {
        reveal(tc_inv_shapes);
    }
    assert(spec_current_r(pre.threads[t], lsc15) == Ok(em) && g.th[t].slot_laps[cs as int] == iter
        / (geo.stages as nat) + 1) by {
        reveal(tc_inv_threads);
        touch(pre.threads[t]);
        assert(tc_th_loop_ok(ctx, pre, g, t));
    }
    assert(g.slots[cs as int] == (TcSlotPhase::Readable { ep, iter, arrived }) && !arrived[t]
        && pre.barriers[em].observed && hopper_phase_clocks(pre, n)) by {
        reveal(tc_wgmma_local_inv);
        let wg = t / 128;
        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
        touch(pre.threads[128 * wg + (t - 128 * wg)]);
        touch(g.slots[cs as int]);
    }
    assert(arrived.len() == n) by {
        reveal(tc_inv_barriers);
        touch(fm);
    }
    lemma_false_count_bound(arrived);
    assert(barrier_visible_to(pre, t, em) && tma_has_acquired(pre.tma_acquired[t], fm, ep)
        && phase::valid(pre.barriers[em]) && pre.barriers[em].pending == arrived.filter(
        |b: bool| !b,
    ).len() && pre.barriers[em].generation == ep && pre.barriers[em].expected == n
        && pre.barriers[em].debt == 0) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
        touch(g.th[t]);
        lemma_filter_false_update(arrived, t);
    }
    lemma_filter_false_update(arrived, t);
}

/// Deterministic `MbarrierArrive` at `arrive_ce_pc` on thread `t`.
pub proof fn lemma_hopper_step_arrive_ce(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
    ensures
        res.1.q_phase == g.q_phase && res.1.row_scores == g.row_scores && res.1.epi == g.epi,
        tc_arrival(ctx, g, res.1, t) && res.1.vt == g.vt,
        hopper_advance(pre, res.0, t, 1),
        res.1.th == g.th,
        hopper_step_env(ctx).step_single(pre, res.0, t),
        forall|p2: CtaState| #[trigger]
            hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == res.0,
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_vt_valid(ctx);
    lemma_arrival_ready(ctx, pre, g, t);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let lsc15 = ctx.plan.lp.lsc@[15];
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let inst = ctx.lines()[pc as int]->Inst_inst;
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
    let post = lemma_model_mbar_arrive(hopper_step_env(ctx), pre, t, lsc15, em);
    let last_arr = pre.barriers[em].pending == 1;
    let new_slot = if last_arr {
        TcSlotPhase::Empty { ep: ep + 1 }
    } else {
        TcSlotPhase::Readable { ep, iter, arrived: arrived.update(t, true) }
    };
    let g2 = TcCtaGhost { slots: g.slots.update(cs as int, new_slot), ..g };
    assert(tc_inv_shapes(ctx, post, g2) && tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_events);
        touch(pre.threads[t]);
        lemma_hopper_wf_set_reg(
            &ctx.p,
            pre.threads[t],
            ctx.plan.regs.d0,
            ctx.plan.regs.desc_k,
            0,
            pc + 1,
        );
    }
    lemma_hopper_past_bar0(ctx, pre, g, t);
    assert(hopper_arrival(ctx, pre, post, g, g2, t)) by {
        reveal(hopper_arrival);
    }
    assert(hopper_phase_clocks(post, n)) by {
        touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    }
    lemma_arrival_barriers(ctx, pre, post, g, g2, t);
    lemma_arrival_smem(ctx, pre, post, g, g2, t);
    lemma_arrival_pending(ctx, pre, post, g, g2, t);
    lemma_arrival_threads(ctx, pre, post, g, g2, t);
    (post, g2)
}

} // verus!
