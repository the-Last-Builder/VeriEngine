//! Barrier-ring initialization proofs (`init_if_pc .. bar0_pc`) for two-stage
//! tensor-core online rescaling (strictly single-reveal per proof function).
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_bar0::*;
use super::cta_prologue_inv::*;
use super::cta_sym_aux::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Extract per-thread `is_leader` / `full_base` / `empty_base` / `iter == 0` facts.
proof fn lemma_init_thread_read(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        ctx.pm.init_if_pc as nat <= pre.threads[t].pc < ctx.pm.bar0_pc as nat,
    ensures
        g.th.len() == ctx.n_threads() && g.th[t].iter == 0,
        pre.threads[t].pc == ctx.pm.init_if_pc as nat ==> spec_current_p(pre.threads[t], ctx.plan.regs.is_leader) == Ok(t == 0),
        pre.threads[t].pc > ctx.pm.init_if_pc as nat && pre.threads[t].pc < (ctx.pm.bar0_pc - 1) as nat ==> t == 0,
        t == 0 && pre.threads[0].pc > ctx.pm.init_if_pc as nat ==>
            spec_current_r(pre.threads[0], ctx.plan.regs.full_base) == Ok(ctx.full_bar_addr(0))
            && spec_current_r(pre.threads[0], ctx.plan.regs.empty_base) == Ok(ctx.empty_bar_addr(0)),
        t == 0 && pre.threads[0].pc == (ctx.pm.bar0_pc - 1) as nat ==> !(g.q_phase is Uninit),
{
    hide(tc_c_slot);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_init_block_plan(ctx);
    lemma_prologue_sf_at_init(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p)) by { reveal(tc_inv_shapes); }
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    let sf = tc_prologue_sf_at(ctx, pre.threads[t].pc)->Some_0;
    if pre.threads[t].pc == ctx.pm.init_if_pc as nat {
        lemma_cta_ctx_coords(ctx);
        lemma_sym_get_leader(ctx, t, sf, pre.threads[t], pre.ideal_regs[t], ctx.plan.regs.is_leader);
    } else if t == 0 {
        let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
        assert(sf.r.len() == pre.threads[0].r.len()) by { reveal(tc_sym_agrees); }
        assert(sf1.r.len() == sf.r.len()
            && sf.r[ctx.plan.regs.full_base.id as int] == sf1.r[ctx.plan.regs.full_base.id as int]
            && sf.r[ctx.plan.regs.empty_base.id as int] == sf1.r[ctx.plan.regs.empty_base.id as int]) by {
            reveal(tc_sym_retain_persist);
        }
        let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], ctx.plan.regs.full_base);
        let _ = lemma_sym_get_r(ctx, 0, sf, pre.threads[0], pre.ideal_regs[0], ctx.plan.regs.empty_base);
    }
}

/// Single-reveal `tc_inv_threads` preservation across `init_if_pc .. bar0_pc`.
proof fn lemma_init_threads_preserve(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th == g.th,
        (ctx.pm.init_if_pc as nat) <= pre.threads[t].pc && pre.threads[t].pc < (ctx.pm.bar0_pc as nat),
        (ctx.pm.init_if_pc as nat) < post.threads[t].pc && post.threads[t].pc <= (ctx.pm.bar0_pc as nat),
        t > 0 ==> post.threads[t].pc >= (ctx.pm.bar0_pc - 1) as nat,
        (t == 0 && post.threads[0].pc == (ctx.pm.init_if_pc + 1) as nat ==> g2.q_phase is Uninit),
        (t == 0 && post.threads[0].pc > (ctx.pm.init_if_pc + 1) as nat ==> !(g2.q_phase is Uninit)),
        (t > 0 ==> g2.q_phase == g.q_phase),
        (!(g.q_phase is Uninit) ==> !(g2.q_phase is Uninit)),
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
            && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u],
        post.global_ideal == pre.global_ideal && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        g.q_phase is ReusedForO ==> g2.q_phase is ReusedForO,
        forall|si: nat| si < ctx.geo().stages && (#[trigger] g.slots[si as int]) is Readable ==>
            g2.slots[si as int] == g.slots[si as int],
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].rd == pre.threads[t].rd && post.threads[t].p == pre.threads[t].p && post.threads[t].f == pre.threads[t].f,
        post.threads[t].r.len() == pre.threads[t].r.len() && pre.threads[t].r.len() == ctx.p.reg_r_count as nat,
        forall|id: u32| persist_r_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[t].r.len() ==>
            post.threads[t].r[id as int] == pre.threads[t].r[id as int],
    ensures
        tc_inv_threads(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tc_c_par);
    hide(tc_p_slot);
    hide(tc_p_par);
    hide(tc_k_prod);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_sf_at_init(ctx);
    reveal(tc_inv_threads);
    assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat && tc_th_prologue_ok(ctx, pre, g, t));
    assert(tc_th_prologue_ok(ctx, post, g2, t)) by {
        assert(tc_prologue_sf_at(ctx, pre.threads[t].pc) is Some && tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some);
        let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
        let sf_post = tc_prologue_sf_at(ctx, post.threads[t].pc)->Some_0;
        if pre.threads[t].pc == ctx.pm.init_if_pc as nat {
            lemma_sym_retain_sound(ctx, t, sf1, pre.threads[t], pre.ideal_regs[t]);
        }
        reveal(tc_sym_agrees);
        reveal(tc_sym_retain_persist);
        assert(sf_post.r.len() == post.threads[t].r.len() && sf_post.rd.len() == post.threads[t].rd.len());
        assert forall|i: int| 0 <= i < sf_post.r.len() implies match eval_tc_u32(ctx.geo(), &ctx.l, ctx.place(), ctx.members()[t], #[trigger] sf_post.r[i]) {
            Some(v) => post.threads[t].r[i] == Some(v) && 0 <= v <= u32::MAX as int,
            None => true,
        } by {
            if persist_r_ids(&ctx.plan.regs).contains(i as u32) {
                assert(post.threads[t].r[i] == pre.threads[t].r[i]);
            }
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < ctx.plan.pcs.loop_hdr_pc as nat { tc_th_prologue_ok(ctx, post, g2, u) }
        else if upc < ctx.plan.pcs.loop_exit_pc as nat { tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u) }
        else { tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u) }
    } by { if u != t { lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u); } }
}

/// `BranchIf` at `init_if_pc`.
proof fn lemma_prologue_init_if_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && pre.threads[t].pc == ctx.pm.init_if_pc as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g) && tc_prologue_scratch_inv(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_block_non_collective(ctx);
    lemma_init_thread_read(ctx, pre, g, t);
    let i_pc = ctx.pm.init_if_pc as int;
    let b_pc = ctx.pm.bar0_pc as int;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.slots.len() == ctx.geo().stages as nat
        && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(pre.threads[t], &ctx.p)
        && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
        && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len() == ctx.geo().s_reg_count()
        && g.th[t].o_acc.len() == ctx.geo().o_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    assert(t == 0 ==> g.q_phase is Uninit) by { reveal(tc_prologue_scratch_inv); }
    lemma_branch_non_controlling(ctx, i_pc, b_pc - 1, CollectiveScope::Block);
    lemma_branch_non_controlling(ctx, i_pc, b_pc - 1, CollectiveScope::Warp);
    lemma_branch_non_controlling(ctx, i_pc, b_pc - 1, CollectiveScope::Warpgroup);
    let p_det = lemma_exec_branch_if(tc_step_env(ctx), pre, t, (b_pc - 1) as nat, t == 0);
    assert(post == p_det);
    lemma_prologue_single_frame(ctx, pre, post, g, g, t);
    lemma_init_threads_preserve(ctx, pre, post, g, g, t);
    assert(tc_prologue_scratch_inv(ctx, post, g)) by { reveal(tc_prologue_scratch_inv); }
}

/// Preservation of `init_if_pc .. bar0_pc`.
pub proof fn lemma_prologue_init_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        ctx.pm.init_if_pc as nat <= pre.threads[t].pc < ctx.pm.bar0_pc as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_thread_read(ctx, pre, g, t);
    let pc = pre.threads[t].pc as int;
    let p_ring = ctx.pm.init_if_pc as int + 2;
    if pc == ctx.pm.init_if_pc as int {
        lemma_prologue_init_if_step(ctx, pre, post, g, t);
        g
    } else if pc == ctx.pm.bar0_pc as int - 1 {
        assert(cta_state_shapes(pre, ctx.n_threads()) && g.slots.len() == ctx.geo().stages as nat
            && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(pre.threads[t], &ctx.p)
            && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
            && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len() == ctx.geo().s_reg_count()
            && g.th[t].o_acc.len() == ctx.geo().o_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
            && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()) by {
            reveal(tc_inv_shapes);
        }
        let p_det = lemma_exec_label(tc_step_env(ctx), pre, t);
        assert(post == p_det);
        assert forall|u: int| 0 <= u < ctx.n_threads() && u != t implies post.threads[u] == pre.threads[u]
            && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u] by {}
        lemma_prologue_single_frame(ctx, pre, post, g, g, t);
        lemma_init_threads_preserve(ctx, pre, post, g, g, t);
        assert(tc_prologue_scratch_inv(ctx, post, g)) by { reveal(tc_prologue_scratch_inv); }
        g
    } else if pc <= p_ring + 1 || pc == ctx.pm.bar0_pc as int - 2 {
        lemma_init_leader_fixed_step(ctx, pre, post, g)
    } else {
        lemma_init_leader_ring_step(ctx, pre, post, g)
    }
}

/// Isolated pre-state facts for leader init steps `init_if_pc + 1 .. bar0_pc - 1`.
proof fn lemma_init_leader_pre_facts(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
    ensures
        cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.th[0].iter == 0,
        g.slots.len() == ctx.geo().stages as nat && !g.vt.ready && pre.pending_wgmmas.len() == 0,
        spec_state_well_formed(pre.threads[0]) && spec_state_reg_counts_match(pre.threads[0], &ctx.p),
        ({
            let pc = pre.threads[0].pc as int;
            let p_ring = ctx.pm.init_if_pc as int + 2;
            let off = pc - (p_ring + 2);
            let s = 1 + off / 4;
            let rem = off % 4;
            &&& (pc == ctx.pm.init_if_pc as int + 1 ==> g.q_phase is Uninit
                && (forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] is Uninit))
            &&& (pc == p_ring ==> g.q_phase is Init && (forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] is Uninit))
            &&& (pc == p_ring + 1 ==> g.q_phase is Init && g.slots[0] is HalfInit
                && (forall|si: nat| 1 <= si < ctx.geo().stages ==> g.slots[si as int] is Uninit))
            &&& (pc == ctx.pm.bar0_pc as int - 2 ==> g.q_phase is Init
                && (forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })))
            &&& (p_ring + 2 <= pc < ctx.pm.bar0_pc as int - 2 ==> g.q_phase is Init
                && (rem == 1 ==> spec_current_r(pre.threads[0], ctx.pm.init_addr_r) == Ok(ctx.full_bar_addr(s as nat)) && g.slots[s] is Uninit)
                && (rem == 3 ==> spec_current_r(pre.threads[0], ctx.pm.init_addr_r) == Ok(ctx.empty_bar_addr(s as nat)) && g.slots[s] is HalfInit)
                && (forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] is Uninit || g.slots[si as int] is HalfInit
                    || g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })))
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_thread_read(ctx, pre, g, 0);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.slots.len() == ctx.geo().stages as nat
        && spec_state_well_formed(pre.threads[0]) && spec_state_reg_counts_match(pre.threads[0], &ctx.p)) by {
        reveal(tc_inv_shapes);
    }
    reveal(tc_prologue_scratch_inv);
    assert(pre.pending_wgmmas.len() == 0) by {
        reveal(tc_inv_pending);
        if pre.pending_wgmmas.len() > 0 { let _ = pre.pending_wgmmas[0]; }
    }
}

/// Common post-step combiner for any leader init step (no 4-way branch merge!).
proof fn lemma_init_leader_finish(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g) && tc_inv_smem(ctx, pre, g) && tc_inv_pending(ctx, pre, g)
            && tc_inv_events(ctx, pre, g) && tc_inv_threads(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        tc_inv_barriers(ctx, post, g2),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()) && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.th[0].iter == 0,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
        post.threads[0].pc == pre.threads[0].pc + 1,
        ctx.pm.init_if_pc as int + 5 + 4 * ((ctx.geo().stages as int) - 1) == ctx.pm.bar0_pc as int - 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u]
            && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u]
            && post.vclock[u] == pre.vclock[u],
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u]).len() == ctx.n_threads()
            && (forall|k: int| 0 <= k < ctx.n_threads() ==> post.vclock[u][k] >= pre.vclock[u][k]),
        post.tma_acquired == pre.tma_acquired,
        post.wg_reg_cap == pre.wg_reg_cap,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.next_bulk_group == pre.next_bulk_group && post.pending_wgmmas == pre.pending_wgmmas,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
            && post.wg_branch_history == pre.wg_branch_history && post.bar_epoch == pre.bar_epoch,
        post.ideal_regs[0] == pre.ideal_regs[0] && post.threads[0].mem == pre.threads[0].mem,
        post.threads[0].rd == pre.threads[0].rd && post.threads[0].p == pre.threads[0].p && post.threads[0].f == pre.threads[0].f,
        post.threads[0].r.len() == pre.threads[0].r.len() && spec_state_well_formed(post.threads[0])
            && spec_state_reg_counts_match(post.threads[0], &ctx.p),
        forall|id: u32| persist_r_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[0].r.len() ==>
            post.threads[0].r[id as int] == pre.threads[0].r[id as int],
        g2.vt == g.vt && !g.vt.ready && g2.epi == g.epi && g2.row_scores == g.row_scores,
        (g.q_phase is Uninit || g.q_phase is Init) && g2.q_phase is Init,
        forall|si: nat| si < ctx.geo().stages ==> (g.slots[si as int] is Uninit || g.slots[si as int] is HalfInit
            || g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }))
            && (g2.slots[si as int] is Uninit || g2.slots[si as int] is HalfInit
                || g2.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })),
        ({
            let pc = pre.threads[0].pc as int;
            let p_ring = ctx.pm.init_if_pc as int + 2;
            let off = pc - (p_ring + 2);
            let s = 1 + off / 4;
            let rem = off % 4;
            &&& (pc == ctx.pm.init_if_pc as int + 1 ==> g2.slots == g.slots)
            &&& (pc == p_ring ==> g2.slots == g.slots.update(0, TcSlotPhase::HalfInit))
            &&& (pc == p_ring + 1 ==> g2.slots == g.slots.update(0, TcSlotPhase::Empty { ep: 0 }))
            &&& (pc == ctx.pm.bar0_pc as int - 2 ==> g2.slots == g.slots && tc_ring_bars_visible(ctx, post, 0))
            &&& (p_ring + 2 <= pc < ctx.pm.bar0_pc as int - 2 ==>
                (rem == 0 ==> g2.slots == g.slots && spec_current_r(post.threads[0], ctx.pm.init_addr_r) == Ok(ctx.full_bar_addr(s as nat)))
                && (rem == 1 ==> g2.slots == g.slots.update(s, TcSlotPhase::HalfInit))
                && (rem == 2 ==> g2.slots == g.slots && spec_current_r(post.threads[0], ctx.pm.init_addr_r) == Ok(ctx.empty_bar_addr(s as nat)))
                && (rem == 3 ==> g2.slots == g.slots.update(s, TcSlotPhase::Empty { ep: 0 })))
        }),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_bar_addrs_disjoint(ctx);
    assert(pre.threads[0].r.len() == ctx.p.reg_r_count as nat && tc_inv_shapes(ctx, post, g2)) by { reveal(tc_inv_shapes); }
    assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies
        !spans_overlap(ctx.arena_base(), ctx.geo().arena_bytes as nat, mb, 8) by {
        reveal(tc_inv_barriers);
        if mb != ctx.q_bar_addr() {
            let si = choose|si: nat| si < ctx.geo().stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si));
            assert(!spans_overlap(ctx.arena_base(), ctx.geo().arena_bytes as nat, ctx.full_bar_addr(si), 8)
                && !spans_overlap(ctx.arena_base(), ctx.geo().arena_bytes as nat, ctx.empty_bar_addr(si), 8));
        }
    }
    lemma_init_leader_smem_pending(ctx, pre, post, g, g2);
    lemma_init_threads_preserve(ctx, pre, post, g, g2, 0);
    lemma_init_leader_scratch_post(ctx, pre, post, g, g2);
}

/// Leader fixed-PC init steps: `q_bar` (`i_pc+1`), `full[0]` (`p_ring`), `empty[0]` (`p_ring+1`), fence (`bar0_pc-2`).
proof fn lemma_init_leader_fixed_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ({
            let pc = pre.threads[0].pc as int;
            let p_ring = ctx.pm.init_if_pc as int + 2;
            pc == ctx.pm.init_if_pc as int + 1 || pc == p_ring || pc == p_ring + 1 || pc == ctx.pm.bar0_pc as int - 2
        }),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_qbar_binding(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_thread_read(ctx, pre, g, 0);
    lemma_init_leader_pre_facts(ctx, pre, g);
    let geo = ctx.geo();
    let pc = pre.threads[0].pc as int;
    let p_ring = ctx.pm.init_if_pc as int + 2;
    let env = tc_step_env(ctx);
    if pc == ctx.pm.init_if_pc as int + 1 {
        lemma_exec_mbar_init(env, pre, post, 0, ctx.q_bar_addr(), 1);
        let g2 = TcCtaGhost { q_phase: TcQPhase::Init, ..g };
        lemma_init_qbar_barriers(ctx, pre, post, g, g2);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else if pc == p_ring {
        assert(ctx.lines()[p_ring] == (FlatPtxLine::Inst { inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: ctx.plan.regs.full_base }, expected_arrivals: 1 } })) by { reveal(init_ring_bars_at); }
        lemma_exec_mbar_init(env, pre, post, 0, ctx.full_bar_addr(0), 1);
        let g2 = TcCtaGhost { slots: g.slots.update(0, TcSlotPhase::HalfInit), ..g };
        lemma_init_fbar_barriers(ctx, pre, post, g, g2, 0nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else if pc == p_ring + 1 {
        assert(ctx.lines()[p_ring + 1] == (FlatPtxLine::Inst { inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: ctx.plan.regs.empty_base }, expected_arrivals: geo.num_threads } })) by { reveal(init_ring_bars_at); }
        lemma_exec_mbar_init(env, pre, post, 0, ctx.empty_bar_addr(0), geo.num_threads);
        let g2 = TcCtaGhost { slots: g.slots.update(0, TcSlotPhase::Empty { ep: 0 }), ..g };
        lemma_init_ebar_barriers(ctx, pre, post, g, g2, 0nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else {
        assert(ctx.lines()[ctx.pm.bar0_pc as int - 2] == (FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster })) by { reveal(init_ring_bars_at); }
        lemma_exec_fence_mbar_init(env, pre, post, 0);
        lemma_init_fence_barriers(ctx, pre, post, g);
        lemma_init_leader_finish(ctx, pre, post, g, g);
        g
    }
}

/// Leader per-stage ring init steps (`p_ring + 2 .. bar0_pc - 2`, 4 ops per stage `s in 1..stages`).
proof fn lemma_init_leader_ring_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        (ctx.pm.init_if_pc as nat) + 4 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 2) as nat,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_thread_read(ctx, pre, g, 0);
    lemma_init_leader_pre_facts(ctx, pre, g);
    let geo = ctx.geo();
    let pm = &ctx.pm;
    let pc = pre.threads[0].pc as int;
    let p_ring = pm.init_if_pc as int + 2;
    let off = pc - (p_ring + 2);
    let s = 1 + off / 4;
    let rem = off % 4;
    assert(1 <= s < geo.stages as int && (s * 8) as u32 as int == s * 8);
    assert(ctx.lines()[p_ring + 2 + 4 * (s - 1)] == (FlatPtxLine::Inst { inst: KernelInst::AddU32 {
            dst_r: pm.init_addr_r, lhs_r: ctx.plan.regs.full_base, rhs_u32: U32Operand::Imm { val: (s * 8) as u32 } } })
        && ctx.lines()[p_ring + 2 + 4 * (s - 1) + 1] == (FlatPtxLine::Inst { inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: pm.init_addr_r }, expected_arrivals: 1 } })
        && ctx.lines()[p_ring + 2 + 4 * (s - 1) + 2] == (FlatPtxLine::Inst { inst: KernelInst::AddU32 {
            dst_r: pm.init_addr_r, lhs_r: ctx.plan.regs.empty_base, rhs_u32: U32Operand::Imm { val: (s * 8) as u32 } } })
        && ctx.lines()[p_ring + 2 + 4 * (s - 1) + 3] == (FlatPtxLine::Inst { inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: pm.init_addr_r }, expected_arrivals: geo.num_threads } })) by {
        reveal(init_ring_bars_at);
        let _ = ctx.lines()[p_ring + 2 + 4 * (s - 1)];
    }
    let env = tc_step_env(ctx);
    if rem == 0 {
        let p_det = lemma_exec_u32_alu(env, pre, 0, pm.init_addr_r, (ctx.full_bar_addr(0) + s * 8) % 4294967296);
        assert(post == p_det);
        lemma_small_mod((ctx.full_bar_addr(0) + s * 8) as nat, 4294967296nat);
        lemma_tc_barriers_cong(ctx, pre, post, g, g);
        lemma_init_leader_finish(ctx, pre, post, g, g);
        g
    } else if rem == 1 {
        lemma_exec_mbar_init(env, pre, post, 0, ctx.full_bar_addr(s as nat), 1);
        let g2 = TcCtaGhost { slots: g.slots.update(s, TcSlotPhase::HalfInit), ..g };
        lemma_init_fbar_barriers(ctx, pre, post, g, g2, s as nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else if rem == 2 {
        let p_det = lemma_exec_u32_alu(env, pre, 0, pm.init_addr_r, (ctx.empty_bar_addr(0) + s * 8) % 4294967296);
        assert(post == p_det);
        lemma_small_mod((ctx.empty_bar_addr(0) + s * 8) as nat, 4294967296nat);
        lemma_tc_barriers_cong(ctx, pre, post, g, g);
        lemma_init_leader_finish(ctx, pre, post, g, g);
        g
    } else {
        lemma_exec_mbar_init(env, pre, post, 0, ctx.empty_bar_addr(s as nat), geo.num_threads);
        let g2 = TcCtaGhost { slots: g.slots.update(s, TcSlotPhase::Empty { ep: 0 }), ..g };
        lemma_init_ebar_barriers(ctx, pre, post, g, g2, s as nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    }
}

} // verus!
