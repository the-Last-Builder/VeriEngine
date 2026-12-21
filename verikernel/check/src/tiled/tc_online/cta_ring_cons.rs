//! Consumer KV-slot wait (`wait_full_pc .. stage1_pc`) and shared consumer
//! `MbarrierArrive(empty[cs])` ring transition helper (`Readable -> Empty`).
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_arrive::*;
use super::cta_ring_cons_exec::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_poll::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_wait_kv::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Extract consumer-wait plan facts and scratch register bounds (single reveal).
#[verifier::rlimit(20)]
pub(super) proof fn lemma_ring_cons_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let lp = &ctx.plan.lp;
            let regs = &ctx.plan.regs;
            let ck_r = match geo.backend {
                TcBackend::Wgmma => lp.lsc@[2],
                TcBackend::MmaSync => lp.lsc@[13],
            };
            &&& lp.loop_p.id != regs.is_leader.id
            &&& lp.lsc@.len() == 16
            &&& tc_loop_wait_full_valid(
                ctx.lines(),
                geo,
                regs,
                lp,
                ctx.plan.pcs.wait_full_pc as int,
                ck_r,
            )
            &&& (ctx.plan.pcs.wait_full_pc as int) + 9 == ctx.plan.pcs.stage1_pc as int
            &&& verikernel_model::spec_labels_unique(ctx.lines())
            &&& !persist_r_ids(regs).contains(lp.lsc@[0].id) && !persist_r_ids(regs).contains(
                lp.lsc@[1].id,
            )
            &&& !persist_r_ids(regs).contains(lp.lsc@[14].id) && !persist_r_ids(regs).contains(
                lp.lsc@[15].id,
            )
            &&& !persist_r_ids(regs).contains(ck_r.id)
            &&& (lp.lsc@[0].id as int) < ctx.p.reg_r_count as int && (lp.lsc@[1].id as int)
                < ctx.p.reg_r_count as int
            &&& (lp.lsc@[14].id as int) < ctx.p.reg_r_count as int && (lp.lsc@[15].id as int)
                < ctx.p.reg_r_count as int
            &&& (ck_r.id as int) < ctx.p.reg_r_count as int && (lp.loop_p.id as int)
                < ctx.p.reg_p_count as int
            &&& lp.lsc@[0].id != lp.lsc@[15].id && lp.lsc@[1].id != lp.lsc@[15].id
            &&& ck_r.id != lp.lsc@[15].id && lp.lsc@[14].id != lp.lsc@[15].id && lp.lsc@[14].id
                != ck_r.id
            &&& lp.lsc@[0].id != regs.c_slot.id && lp.lsc@[1].id != regs.c_slot.id
            &&& lp.lsc@[14].id != regs.c_slot.id && lp.lsc@[15].id != regs.c_slot.id && ck_r.id
                != regs.c_slot.id
            &&& lp.lsc@[0].id != regs.c_par.id && lp.lsc@[1].id != regs.c_par.id
            &&& lp.lsc@[14].id != regs.c_par.id && lp.lsc@[15].id != regs.c_par.id && ck_r.id
                != regs.c_par.id
            &&& lp.lsc@[0].id != regs.p_slot.id && lp.lsc@[1].id != regs.p_slot.id
            &&& lp.lsc@[14].id != regs.p_slot.id && lp.lsc@[15].id != regs.p_slot.id && ck_r.id
                != regs.p_slot.id
            &&& lp.lsc@[0].id != regs.p_par.id && lp.lsc@[1].id != regs.p_par.id
            &&& lp.lsc@[14].id != regs.p_par.id && lp.lsc@[15].id != regs.p_par.id && ck_r.id
                != regs.p_par.id
            &&& lp.lsc@[0].id != regs.k_prod.id && lp.lsc@[1].id != regs.k_prod.id
            &&& lp.lsc@[14].id != regs.k_prod.id && lp.lsc@[15].id != regs.k_prod.id && ck_r.id
                != regs.k_prod.id
            &&& lp.lsc@[0].id != regs.kv_j.id && lp.lsc@[1].id != regs.kv_j.id
            &&& lp.lsc@[14].id != regs.kv_j.id && lp.lsc@[15].id != regs.kv_j.id && ck_r.id
                != regs.kv_j.id
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_ring_reg_bounds(ctx);
    lemma_ring_program(ctx);
    reveal(tc_regs_disjoint);
    let r = &ctx.plan.regs;
    let ls = loop_state_r_ids(r);
    assert(ls.contains(r.c_slot.id) && ls.contains(r.c_par.id) && ls.contains(r.p_slot.id)
        && ls.contains(r.p_par.id) && ls.contains(r.k_prod.id) && ls.contains(r.kv_j.id));
}

proof fn lemma_cons_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.wait_full_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.stage1_pc as nat,
        ctx.plan.pcs.wait_full_pc as nat <= post.threads[t].pc <= ctx.plan.pcs.stage1_pc as nat,
        g2.slots == g.slots,
        g2.q_phase == g.q_phase,
        g2.vt == g.vt,
        g2.th[t].iter == g.th[t].iter,
        g2.th[t].empty_laps == g.th[t].empty_laps,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] post.threads[u] == pre.threads[u]
                && g2.th[u] == g.th[u],
        t != 0 ==> forall|s: nat|
            s < ctx.geo().stages ==> #[trigger] tc_empty_frame(ctx, pre, post, g, s),
        tc_ring_scratch_ok(ctx, post, g2, t),
        tc_th_loop_ok(ctx, post, g2, t),
        ({
            let n = ctx.geo().stages as nat;
            let it = g.th[t].iter;
            let cs = tc_c_slot(n, it);
            let ep = it / n;
            let laps = g.th[t].slot_laps;
            &&& g2.th[t].slot_laps == laps || (g2.th[t].slot_laps == laps.update(cs as int, ep + 1)
                && g.slots[cs as int] is Readable && g.slots[cs as int]->Readable_ep == ep)
            &&& (post.threads[t].pc < (ctx.plan.pcs.wait_full_pc + 5) as nat
                ==> g2.th[t].slot_laps[cs as int] == ep)
        }),
    ensures
        tc_ring_local_inv(ctx, post, g2),
{
    lemma_ring_layout(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_ring_local_inv);
    let n = ctx.geo().stages as nat;
    let it = g.th[t].iter;
    let cs = tc_c_slot(n, it);
    assert(tc_leader_issued_count(ctx, post, g2) == tc_leader_issued_count(ctx, pre, g));
    if post.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc as nat {
        assert forall|s: nat| s < n implies #[trigger] tc_producer_slot(ctx, post, g2, s) by {
            assert(tc_producer_slot(ctx, pre, g, s));
        }
    }
    assert forall|u: int, s: nat|
        0 <= u < ctx.n_threads() && s < n implies #[trigger] tc_consumer_slot(
        ctx,
        post,
        g2,
        u,
        s,
    ) by {
        assert(tc_consumer_slot(ctx, pre, g, u, s));
        if u == t && s == cs {
            lemma_laps_next(n, it, cs);
            assert(tc_holds(ctx, post, g2, t, s) == (g2.th[t].slot_laps[s as int] == it / n + 1));
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_ring_scratch_ok(
        ctx,
        post,
        g2,
        u,
    ) by {
        if u != t {
            assert(tc_ring_scratch_ok(ctx, pre, g, u));
            lemma_scratch_frame(ctx, pre, post, g, g2, u);
        }
    }
}

#[verifier::rlimit(20)]
proof fn lemma_cons_wait(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    want: Option<CtaState>,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_ring_lane(ctx, pre, g, t),
        pre.threads[t].pc == (ctx.plan.pcs.wait_full_pc + 4) as nat,
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, t),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, t),
        want is Some ==> out.0 == want->Some_0,
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
        out.1.q_phase == g.q_phase && out.1.slots == g.slots && out.1.vt == g.vt && out.1.epi
            == g.epi && out.1.row_scores == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> out.1.th[u] == #[trigger] g.th[u],
        out.1.th[t].iter == g.th[t].iter && out.1.th[t].o_acc == g.th[t].o_acc,
        out.0.threads[t].pc == pre.threads[t].pc + 1,
        want is None ==> ({
            let n = ctx.geo().stages as nat;
            let k = g.th[t].iter;
            let s = tc_c_slot(n, k);
            phase::parity_passes(pre.barriers[ctx.full_bar_addr(s)], ((k / n) % 2) as int)
                ==> spec_current_p(out.0.threads[t], ctx.plan.lp.loop_p) == Ok(true)
        }),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_cons_plan(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_bar_addrs_disjoint(ctx);
    lemma_ring_registers(ctx, pre, g, t);
    let (post, ready) = lemma_cons_poll(ctx, pre, g, t, want);
    let g2 = lemma_kv_wait_full_preserves(ctx, pre, post, g, t, ready);
    lemma_ring_persist(ctx, pre, post, g, g2, t);
    lemma_ring_threads(ctx, pre, post, g, g2, t);
    lemma_cons_local(ctx, pre, post, g, g2, t);
    (post, g2)
}

#[verifier::rlimit(25)]
pub(super) proof fn lemma_cons_canonical(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    want: Option<CtaState>,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.wait_full_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.stage1_pc as nat,
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, t),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, t),
        want is Some ==> out.0 == want->Some_0,
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
        out.1.q_phase == g.q_phase && out.1.slots == g.slots && out.1.vt == g.vt && out.1.epi
            == g.epi && out.1.row_scores == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> out.1.th[u] == #[trigger] g.th[u],
        out.1.th[t].iter == g.th[t].iter && out.1.th[t].o_acc == g.th[t].o_acc,
        ctx.plan.pcs.wait_full_pc <= out.0.threads[t].pc <= ctx.plan.pcs.stage1_pc,
        out.0.threads[t].pc == pre.threads[t].pc + 1 || (pre.threads[t].pc
            == ctx.plan.pcs.wait_full_pc + 5 && out.0.threads[t].pc + 2 == pre.threads[t].pc
            && spec_current_p(pre.threads[t], ctx.plan.lp.loop_p) == Ok(false)),
        want is None && out.0.threads[t].pc == ctx.plan.pcs.wait_full_pc + 5 ==> ({
            let n = ctx.geo().stages as nat;
            let k = g.th[t].iter;
            let s = tc_c_slot(n, k);
            phase::parity_passes(pre.barriers[ctx.full_bar_addr(s)], ((k / n) % 2) as int)
                ==> spec_current_p(out.0.threads[t], ctx.plan.lp.loop_p) == Ok(true)
        }),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    if pre.threads[t].pc == (ctx.plan.pcs.wait_full_pc + 4) as nat {
        return lemma_cons_wait(ctx, pre, g, t, want);
    }
    lemma_ring_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    let wpc = ctx.plan.pcs.wait_full_pc as int;
    let pc = pre.threads[t].pc as int;
    let post = if pc < wpc + 3 {
        lemma_cons_bar_addresses(ctx, pre, g, t)
    } else if pc == wpc + 3 || pc == wpc + 5 {
        lemma_cons_retry(ctx, pre, g, t)
    } else {
        lemma_cons_tile_addresses(ctx, pre, g, t)
    };
    let it = g.th[t].iter;
    let n = ctx.geo().stages as nat;
    let cs = tc_c_slot(n, it);
    lemma_laps_next(n, it, cs);
    assert(tc_consumer_slot(ctx, pre, g, t, cs)) by {
        reveal(tc_ring_local_inv);
    }
    assert(tc_ring_unique(ctx, pre, post, t));
    lemma_finish_reg(ctx, pre, post, g, t);
    lemma_cons_local(ctx, pre, post, g, g, t);
    (post, g)
}

/// Top-level preservation for consumer wait block `wait_full_pc .. stage1_pc` (9 instructions).
pub proof fn lemma_ring_wait_full_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_ring_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        ctx.plan.pcs.wait_full_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.stage1_pc as nat,
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_ring_local_inv(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
            && g2.row_scores == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u],
{
    lemma_ring_layout(ctx);
    let out = lemma_cons_canonical(ctx, pre, g, t, Some(post));
    out.1
}

} // verus!
