//! Prologue load-block plan extraction, `load_if_pc` branch / `q_wait_pc - 1`
//! label steps, and leader Q-tile `TmaLoadG2S` + `ExpectTx` + `kv_ring_p` step
//! preservation proofs (`load_if_pc ..= q_load_end_pc`).
use super::cta_ctx::*;
use super::cta_drain_effect::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
pub use super::cta_prologue_load::*;
use super::cta_prologue_slot::*;
use super::cta_prologue_wait::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_q::*;
use super::cta_tma_q_tx::*;
use super::plan_extract::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Reusable `tc_inv_threads` preservation across `load_if_pc ..= q_wait_pc + 3`.
pub proof fn lemma_load_threads_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        (ctx.pm.load_if_pc as nat) <= pre.threads[t].pc < (ctx.pm.q_wait_pc + 3) as nat,
        (ctx.pm.load_if_pc as nat) < post.threads[t].pc <= (ctx.pm.q_wait_pc + 3) as nat,
        pre.threads[t].pc < ctx.pm.q_wait_pc as nat || post.threads[t].pc
            >= ctx.pm.q_wait_pc as nat,
        t > 0 ==> post.threads[t].pc >= (ctx.pm.q_wait_pc - 1) as nat,
        g2.th[t].iter == 0 && g2.th[t].slot_laps == g.th[t].slot_laps && g2.th[t].empty_laps
            == g.th[t].empty_laps,
        post.threads[t].pc < (ctx.pm.q_wait_pc + 2) as nat ==> !g2.th[t].q_waited,
        post.threads[t].pc >= (ctx.pm.q_wait_pc + 3) as nat ==> g2.th[t].q_waited,
        post.threads[t].pc == (ctx.pm.q_wait_pc + 2) as nat ==> spec_current_p(
            post.threads[t],
            ctx.pm.top_p,
        ) == Ok(g2.th[t].q_waited),
        !(g.q_phase is Uninit) && !(g2.q_phase is Uninit),
        g.q_phase is ReusedForO ==> g2.q_phase is ReusedForO,
        forall|si: nat|
            si < ctx.geo().stages && (#[trigger] g.slots[si as int]) is Readable
                ==> g2.slots[si as int] == g.slots[si as int],
        post.global_ideal == pre.global_ideal && g2.epi == g.epi && g2.row_scores == g.row_scores,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u] && g2.th[u] == g.th[u],
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].rd == pre.threads[t].rd && post.threads[t].f == pre.threads[t].f,
        post.threads[t].r.len() == pre.threads[t].r.len() && post.threads[t].p.len()
            == pre.threads[t].p.len(),
        forall|id: u32|
            persist_r_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].r.len()
                ==> post.threads[t].r[id as int] == pre.threads[t].r[id as int],
        (ctx.plan.regs.is_leader.id as int) < pre.threads[t].p.len()
            ==> post.threads[t].p[ctx.plan.regs.is_leader.id as int]
            == pre.threads[t].p[ctx.plan.regs.is_leader.id as int],
    ensures
        tc_inv_threads(ctx, post, g2),
{
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_sf_at_load(ctx);
    lemma_wait_before_loop(ctx);
    reveal(tc_inv_threads);
    assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat && tc_th_prologue_ok(
        ctx,
        pre,
        g,
        t,
    ));
    // The symbolic view drops the Q descriptor at the wait.
    assert(pre.threads[t].pc < ctx.pm.q_wait_pc as nat || post.threads[t].pc
        >= ctx.pm.q_wait_pc as nat);
    assert(tc_th_prologue_ok(ctx, post, g2, t)) by {
        assert(tc_prologue_sf_at(ctx, pre.threads[t].pc) is Some && tc_prologue_sf_at(
            ctx,
            ctx.pm.load_if_pc as nat,
        ) is Some);
        super::cta_prologue_load::lemma_load_lengths(ctx);
        let sf2 = tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0;
        if pre.threads[t].pc == ctx.pm.load_if_pc as nat {
            lemma_sym_retain_sound(ctx, t, sf2, pre.threads[t], pre.ideal_regs[t]);
        }
        reveal(tc_sym_agrees);
        reveal(tc_sym_retain_persist);
        let sf_post = tc_prologue_sf_at(ctx, post.threads[t].pc)->Some_0;
        assert(sf_post.r.len() == post.threads[t].r.len() && sf_post.rd.len()
            == post.threads[t].rd.len());
        let before = tc_prologue_sf_at(ctx, pre.threads[t].pc)->Some_0;
        assert forall|i: int| 0 <= i < sf_post.r.len() implies match eval_tc_u32(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            #[trigger] sf_post.r[i],
        ) {
            Some(v) => post.threads[t].r[i] == Some(v) && 0 <= v <= u32::MAX as int,
            None => true,
        } by {
            assert((i as u32) as int == i);
            if persist_r_ids(&ctx.plan.regs).contains(i as u32) {
                assert(sf_post.r[i] == before.r[i]);
                let id = i as u32;
                assert(post.threads[t].r[id as int] == pre.threads[t].r[id as int]);
            }
        }
        assert forall|i: int| 0 <= i < sf_post.rd.len() implies match eval_tc_u64(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            #[trigger] sf_post.rd[i],
        ) {
            Some(v) => post.threads[t].rd[i] == Some(v) && 0 <= v <= u64::MAX as int,
            None => true,
        } by {
            assert(sf_post.rd[i] is Unknown || sf_post.rd[i] == before.rd[i]);
        }
        assert forall|i: int|
            0 <= i < sf_post.p.len()
                && #[trigger] sf_post.p[i] is IsLeader implies post.threads[t].p[i] == Some(
            ctx.members()[t].coords.tid_x == 0,
        ) by {
            assert((i as u32) as int == i);
            assert(i == ctx.plan.regs.is_leader.id as int);
            assert(before.p[i] is IsLeader);
        }
        assert forall|i: int| 0 <= i < sf_post.f.len() implies match #[trigger] sf_post.f[i] {
            TcSymF32::ConstBits { bits } => post.threads[t].f[i] == Some(bits as int)
                && Storage::F32.finite(bits as int) && !post.ideal_regs[t].dom().contains(i as u32),
            TcSymF32::Unknown => true,
        } by {
            assert(sf_post.f[i] is Unknown || sf_post.f[i] == before.f[i]);
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        if u != t {
            if u == 0 && pre.threads[0].pc == (ctx.pm.init_if_pc + 1) as nat {
                assert(tc_th_prologue_ok(ctx, pre, g, 0));
                assert(!(g.q_phase is Uninit));
            }
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
        }
    }
}

/// Preservation of `BranchIf` at `load_if_pc` and `Label` at `q_wait_pc - 1`.
pub proof fn lemma_prologue_load_if_or_end(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        pre.threads[t].pc == ctx.pm.load_if_pc as nat || pre.threads[t].pc == (ctx.pm.q_wait_pc
            - 1) as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        post.threads[t].pc <= ctx.pm.q_wait_pc,
        tc_cta_inv(ctx, post, g) && tc_prologue_scratch_inv(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_load_block_plan(ctx);
    lemma_load_block_non_collective(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p) && g.th[t].s1_dots.len()
        == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
        && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len()
        == ctx.geo().s_reg_count() && g.th[t].o_acc.len() == ctx.geo().o_reg_count()
        && g.th[t].o_tile.len() == ctx.geo().o_reg_count() && g.th[t].o_norm_f32.len()
        == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    assert(!(g.q_phase is Uninit)) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_thread_ok(ctx, pre, g, t));
    }
    if pre.threads[t].pc == ctx.pm.load_if_pc as nat {
        lemma_cta_ctx_coords(ctx);
        lemma_sym_get_leader(
            ctx,
            t,
            tc_prologue_sf_at(ctx, ctx.pm.load_if_pc as nat)->Some_0,
            pre.threads[t],
            pre.ideal_regs[t],
            ctx.plan.regs.is_leader,
        );
        lemma_branch_non_controlling(
            ctx,
            ctx.pm.load_if_pc as int,
            ctx.pm.q_wait_pc as int - 1,
            CollectiveScope::Block,
        );
        lemma_branch_non_controlling(
            ctx,
            ctx.pm.load_if_pc as int,
            ctx.pm.q_wait_pc as int - 1,
            CollectiveScope::Warp,
        );
        lemma_branch_non_controlling(
            ctx,
            ctx.pm.load_if_pc as int,
            ctx.pm.q_wait_pc as int - 1,
            CollectiveScope::Warpgroup,
        );
        let p_det = lemma_exec_branch_if(
            tc_step_env(ctx),
            pre,
            t,
            (ctx.pm.q_wait_pc - 1) as nat,
            t == 0,
        );
        assert(post == p_det);
    } else {
        let p_det = lemma_exec_label(tc_step_env(ctx), pre, t);
        assert(post == p_det);
    }
    lemma_prologue_single_frame(ctx, pre, post, g, g, t);
    lemma_load_threads_preserve(ctx, pre, post, g, g, t);
    lemma_scratch_control(ctx, pre, post, g, g);
}

proof fn lemma_q_address_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> (g2:
    TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.load_if_pc as nat + 1 <= pre.threads[0].pc <= ctx.pm.q_load_end_pc as nat,
        tc_q_address_step(ctx, pre.threads[0].pc as int),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    hide(persist_r_ids);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    super::cta_prologue_prefetch::lemma_prefetch_layout(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    lemma_issue_thread(ctx, pre, g);
    let pc = pre.threads[0].pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && spec_state_reg_counts_match(
        pre.threads[0],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
    }
    lemma_step_local(ctx, pre, post, 0);
    lemma_q_address_plan(ctx, pre.threads[0]);
    let (dst, val) = tc_q_address(ctx, pc);
    let p_det = lemma_exec_u32_alu(tc_step_env(ctx), pre, 0, dst, val % 4294967296);
    lemma_small_mod(val as nat, 4294967296nat);
    assert(post == p_det);
    lemma_address_frame(ctx, pre, post, g, dst, val);
    reveal(tc_prologue_scratch_inv);
    g
}

proof fn lemma_q_arrival_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> (g2:
    TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.load_if_pc as nat + 1 <= pre.threads[0].pc <= ctx.pm.q_load_end_pc as nat,
        pre.threads[0].pc + 1 == ctx.pm.q_load_end_pc,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    hide(persist_r_ids);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_q_bar_span(ctx);
    lemma_qbar_binding(ctx);
    lemma_q_arrival_plan(ctx);
    super::cta_prologue_prefetch::lemma_prefetch_layout(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    lemma_issue_thread(ctx, pre, g);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == geo.stages as nat) by {
        reveal(tc_inv_shapes);
    }
    lemma_step_local(ctx, pre, post, 0);
    lemma_cta_ctx_coords(ctx);
    let env = tc_step_env(ctx);
    assert(g.q_phase == (TcQPhase::Filling {
        issued: (geo.n_wgs * geo.d_halves) as nat,
        expect_done: false,
    })) by {
        reveal(tc_prologue_scratch_inv);
    }
    lemma_q_expect_tx_ready(ctx, pre, g);
    assert(pre.barriers[ctx.q_bar_addr()].generation == 0) by {
        reveal(tc_inv_barriers);
    }
    let p_det = lemma_exec_mbar_expect_tx(env, pre, 0, ctx.q_bar_addr(), geo.q_bytes);
    assert(post == p_det);
    let g2 = lemma_q_expect_tx_preserves(ctx, pre, post, g);
    lemma_q_arrival_scratch(ctx, pre, post, g, g2);
    lemma_load_threads_preserve(ctx, pre, post, g, g2, 0);
    g2
}

proof fn lemma_q_transfer_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> (g2:
    TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.load_if_pc as nat + 1 <= pre.threads[0].pc <= ctx.pm.q_load_end_pc as nat,
        !tc_q_address_step(ctx, pre.threads[0].pc as int),
        pre.threads[0].pc + 1 != ctx.pm.q_load_end_pc,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    hide(persist_r_ids);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_q_bar_span(ctx);
    lemma_qbar_binding(ctx);
    super::cta_prologue_prefetch::lemma_prefetch_layout(ctx);
    lemma_load_leader_regs(ctx, pre, g);
    lemma_issue_thread(ctx, pre, g);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let pc = pre.threads[0].pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == geo.stages as nat) by {
        reveal(tc_inv_shapes);
    }
    lemma_step_local(ctx, pre, post, 0);
    lemma_cta_ctx_coords(ctx);
    reveal(tc_prologue_scratch_inv);
    let env = tc_step_env(ctx);
    let (w, dh) = lemma_q_issue_plan(ctx, pc);
    assert(!g.vt.ready);
    let ld = lemma_q_tma_load_ready(ctx, pre, g, w, dh);
    super::cta_prologue_prefetch::lemma_coordinate_limits(ctx);
    let coords = ctx.lines()[pc]->Inst_inst->TmaLoadG2S_coords@;
    super::cta_prologue_prefetch::lemma_coord_reads(pre.threads[0], coords, ld.coords);
    let inst = ctx.lines()[pc]->Inst_inst;
    assert(inst is TmaLoadG2S);
    let dst = inst->TmaLoadG2S_dst_smem;
    if w == 0 && dh == 0 {
        assert(dst == ctx.plan.regs.arena_base);
        assert(ld.smem_addr == ctx.arena_base());
    } else {
        assert(dst == ctx.pm.q_dst_r);
        if w == 0 {
            assert(dh == 1 && geo.d_halves == 2);
            assert(spec_current_r(pre.threads[0], dst) == Ok(ctx.q_tile_addr(0, 1)));
        } else {
            assert(w == 1 && geo.n_wgs == 2);
            if dh == 0 {
                assert(spec_current_r(pre.threads[0], dst) == Ok(ctx.q_tile_addr(1, 0)));
            } else {
                assert(dh == 1 && geo.d_halves == 2);
                assert(spec_current_r(pre.threads[0], dst) == Ok(ctx.q_tile_addr(1, 1)));
            }
        }
    }
    assert(spec_current_r(pre.threads[0], dst) == Ok(ld.smem_addr));
    assert(resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[0], inst->TmaLoadG2S_mbar) == Some(
        ld.mbar_addr,
    ));
    let p_det = lemma_exec_tma_load_g2s(env, pre, 0, ld);
    assert(post == p_det);
    let g2 = lemma_q_tma_load_preserves(ctx, pre, post, g, w, dh);
    lemma_load_threads_preserve(ctx, pre, post, g, g2, 0);
    g2
}

/// Preservation of leader Q-tile `TmaLoadG2S`, Q `ExpectTx`, and `kv_ring_p` setup (`load_if_pc + 1 ..= q_load_end_pc`).
pub proof fn lemma_prologue_q_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.load_if_pc as nat + 1 <= pre.threads[0].pc <= ctx.pm.q_load_end_pc as nat,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    if tc_q_address_step(ctx, pre.threads[0].pc as int) {
        lemma_q_address_step(ctx, pre, post, g)
    } else if pre.threads[0].pc + 1 == ctx.pm.q_load_end_pc {
        lemma_q_arrival_step(ctx, pre, post, g)
    } else {
        lemma_q_transfer_step(ctx, pre, post, g)
    }
}

} // verus!
