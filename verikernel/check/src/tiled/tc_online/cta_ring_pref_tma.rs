//! Leader issue, half-tile address calculation and transaction arrival.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_frame::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_pref_info::*;
use super::cta_ring_pref_local::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use super::cta_tma_q::*;
use super::cta_tma_tx::*;
use super::cta_tma_update::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_pref_issue_effect(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
) -> bool {
    let n = ctx.geo().stages as nat;
    let k = (g.th[0].iter + n - 1) as nat;
    let ps = tc_c_slot(n, k);
    &&& post.threads[0].pc == pre.threads[0].pc + 1
    &&& h.th == g.th && h.vt == g.vt && h.epi == g.epi && h.row_scores == g.row_scores && h.q_phase
        == g.q_phase
    &&& (forall|s: nat| s < n && s != ps ==> (#[trigger] h.slots[s as int]) == g.slots[s as int])
    &&& !(g.slots[ps as int] is Readable)
    &&& (h.slots[ps as int] is Filling && !h.slots[ps as int]->Filling_expect_done
        ==> h.slots[ps as int]->Filling_iter == k && post.threads[0].pc
        < ctx.plan.lp.pref_inner_end)
}

proof fn lemma_pref_tx_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let lp = &ctx.plan.lp;
            let pc = lp.pref_inner_end as int - 1;
            &&& lp.lsc@.len() == 16
            &&& ctx.lines()[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx {
                    target: MbarTarget::AddrReg { addr: lp.lsc@[0] },
                    tx_bytes: (2 * geo.kv_tile_bytes) as u32,
                },
            })
        }),
{
    hide(persist_r_ids);
    lemma_ring_pref_plan(ctx);
}

#[verifier::rlimit(60)]
proof fn lemma_pref_expect(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_ring_lane(ctx, pre, g, 0),
        ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[0].pc < ctx.plan.lp.pref_inner_end as nat,
        ({
            let pc = pre.threads[0].pc as int;
            let geo = ctx.geo();
            let b = ctx.plan.pcs.loop_body_pc as int;
            let tx = if geo.d_halves == 1 {
                b + 14
            } else {
                b + 18
            };
            pc == tx
        }),
    ensures
        tc_ring_unique(ctx, pre, out.0, 0),
        tc_pref_issue_effect(ctx, pre, out.0, g, out.1),
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
{
    hide(persist_r_ids);
    hide(tc_th_persist_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_pref_tx_plan(ctx);
    let geo = ctx.geo();
    let stages = geo.stages as nat;
    lemma_ring_inputs(ctx, pre, g, 0);
    lemma_ring_registers(ctx, pre, g, 0);
    let it0 = g.th[0].iter;
    let p_iter = (it0 + stages - 1) as nat;
    let ps = tc_c_slot(stages, p_iter);
    let pe = p_iter / stages;
    let env = tc_step_env(ctx);
    assert(pre.threads[0].pc + 1 == ctx.plan.lp.pref_inner_end);
    assert(g.slots[ps as int] == (TcSlotPhase::Filling {
        ep: pe,
        iter: p_iter,
        issued: (2 * geo.d_halves) as nat,
        expect_done: false,
    }));
    let (post, g2) = {
        lemma_ring_filling_laps(ctx, pre, g);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies (
        #[trigger] g.th[u]).slot_laps[ps as int] <= pe by {}
        lemma_kv_expect_tx_ready(ctx, pre, g, ps);
        assert(pre.barriers[ctx.full_bar_addr(ps)].generation == pe) by {
            reveal(tc_inv_barriers);
            assert(tc_bar_slot_ok(ctx, pre, g, ps));
        }
        assert(ctx.full_bar_addr(ps) % 8 == 0 && smem_span_bound(
            &ctx.l,
            ctx.place(),
            ctx.full_bar_addr(ps),
            8,
        ));
        let p_det = lemma_exec_mbar_expect_tx(
            env,
            pre,
            0,
            ctx.full_bar_addr(ps),
            (2 * geo.kv_tile_bytes) as u32,
        );
        assert(p_det.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len());
        (p_det, lemma_kv_arrival_update(ctx, pre, p_det, g, ps))
    };
    assert(cta_state_shapes(post, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_ring_persist(ctx, pre, post, g, g2, 0);
    lemma_ring_threads(ctx, pre, post, g, g2, 0);
    assert(post.threads[0].pc == ctx.plan.lp.pref_inner_end);
    assert forall|s: nat| s < stages implies tc_slot_frame(
        #[trigger] g.slots[s as int],
        g2.slots[s as int],
        true,
    ) by {
        if s == ps && g2.slots[s as int] is Readable {
            assert(g2.slots[s as int]->Readable_arrived == Seq::new(
                ctx.n_threads(),
                |_: int| false,
            ));
        }
    }
    lemma_pref_local(ctx, pre, post, g, g2, 0);
    (post, g2)
}

#[verifier::rlimit(25)]
proof fn lemma_pref_half(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_ring_lane(ctx, pre, g, 0),
        ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[0].pc < ctx.plan.lp.pref_inner_end as nat,
        ({
            let pc = pre.threads[0].pc as int;
            let geo = ctx.geo();
            let b = ctx.plan.pcs.loop_body_pc as int;
            geo.d_halves == 2 && (pc == b + 14 || pc == b + 16)
        }),
    ensures
        tc_ring_unique(ctx, pre, out.0, 0),
        tc_pref_issue_effect(ctx, pre, out.0, g, out.1),
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
{
    hide(persist_r_ids);
    hide(tc_th_persist_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_ring_pref_plan(ctx);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let stages = geo.stages as nat;
    let bpc = ctx.plan.pcs.loop_body_pc as int;
    let p_v0 = bpc + 14;
    let pc = pre.threads[0].pc as int;
    lemma_ring_inputs(ctx, pre, g, 0);
    lemma_ring_registers(ctx, pre, g, 0);
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_ring_local_inv);
    }
    let it0 = g.th[0].iter;
    let p_iter = (it0 + stages - 1) as nat;
    let ps = tc_c_slot(stages, p_iter);
    let pe = p_iter / stages;
    let env = tc_step_env(ctx);
    lemma_prefetch_bound(ctx, p_iter as int);
    lemma_kv_offsets(ctx, ps, 0);
    let (post, g2) = {
        let is_v = pc == p_v0 + 2;
        lemma_kv_offsets(ctx, ps, 1);
        lemma_kv_slot_geom(ctx, TcKvIssue { si: ps, ep: pe, iter: p_iter, dh: 1, is_v });
        let addr = tc_kv_tile_base(ctx, ps, 1, is_v);
        let p_det = lemma_exec_u32_alu(env, pre, 0, lp.lsc@[5], addr % 4294967296);
        lemma_small_mod(addr as nat, 4294967296nat);
        lemma_ring_history_pre(ctx, pre, g, 0);
        lemma_ring_pure(ctx, pre, p_det, g, g, 0);
        (p_det, g)
    };
    assert(cta_state_shapes(post, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_ring_persist(ctx, pre, post, g, g2, 0);
    lemma_ring_threads(ctx, pre, post, g, g2, 0);
    lemma_pref_local(ctx, pre, post, g, g2, 0);
    (post, g2)
}

#[verifier::rlimit(25)]
proof fn lemma_pref_load(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_ring_lane(ctx, pre, g, 0),
        ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[0].pc < ctx.plan.lp.pref_inner_end as nat,
        ({
            let pc = pre.threads[0].pc as int;
            let geo = ctx.geo();
            let b = ctx.plan.pcs.loop_body_pc as int;
            pc == b + 12 || pc == b + 13 || geo.d_halves == 2 && (pc == b + 15 || pc == b + 17)
        }),
    ensures
        tc_ring_unique(ctx, pre, out.0, 0),
        tc_pref_issue_effect(ctx, pre, out.0, g, out.1),
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
{
    hide(persist_r_ids);
    hide(tc_th_persist_ok);
    hide(tma_box_bytes);
    hide(tma_box_in_bounds);
    hide(smem_byte_writable);
    hide(tma_param_holds_map);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let stages = geo.stages as nat;
    lemma_ring_inputs(ctx, pre, g, 0);
    lemma_ring_registers(ctx, pre, g, 0);
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_ring_local_inv);
    }
    let it0 = g.th[0].iter;
    let p_iter = (it0 + stages - 1) as nat;
    let ps = tc_c_slot(stages, p_iter);
    let env = tc_step_env(ctx);
    lemma_prefetch_bound(ctx, p_iter as int);
    lemma_kv_offsets(ctx, ps, 0);
    let (post, g2) = {
        let info = lemma_pref_load_info(ctx, pre, g);
        assert(pre.pending_stores.len() == 0) by {
            reveal(tc_inv_pending);
            if pre.pending_stores.len() > 0 {
                assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
                reveal(tc_inv_barriers);
                assert(g.q_phase is ReusedForO);
            }
        }
        lemma_kv_tma_load_ready(ctx, pre, g, info);
        let p_det = lemma_exec_tma_load_g2s(env, pre, 0, info.ld(ctx, pre));
        assert(p_det.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len());
        (p_det, lemma_kv_load_update(ctx, pre, p_det, g, info))
    };
    assert(cta_state_shapes(post, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_ring_persist(ctx, pre, post, g, g2, 0);
    lemma_ring_threads(ctx, pre, post, g, g2, 0);
    lemma_pref_local(ctx, pre, post, g, g2, 0);
    (post, g2)
}

pub(super) proof fn lemma_pref_issue(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_ring_lane(ctx, pre, g, 0),
        ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[0].pc < ctx.plan.lp.pref_inner_end as nat,
    ensures
        tc_ring_unique(ctx, pre, out.0, 0),
        tc_pref_issue_effect(ctx, pre, out.0, g, out.1),
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    let pc = pre.threads[0].pc as int;
    let geo = ctx.geo();
    let b = ctx.plan.pcs.loop_body_pc as int;
    let tx = if geo.d_halves == 1 {
        b + 14
    } else {
        b + 18
    };
    if pc == tx {
        lemma_pref_expect(ctx, pre, g)
    } else if geo.d_halves == 2 && (pc == b + 14 || pc == b + 16) {
        lemma_pref_half(ctx, pre, g)
    } else {
        lemma_pref_load(ctx, pre, g)
    }
}

} // verus!
