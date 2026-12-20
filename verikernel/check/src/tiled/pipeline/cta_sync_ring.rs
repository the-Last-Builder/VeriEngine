//! Phase-1 multi-stage ring synchronization & TMA transitions (`wait_empty`,
//! `TmaA`/`TmaB`/`ExpectTx`, `cta_step_tma_service`, `wait_full`, `arrive_empty`).
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_sync_init::*;
use super::plan::*;
use super::ring_layout::*;
use super::ring_service::*;
use super::ring_state::*;
use super::ring_steps::*;
use super::ring_tma::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Update `pipe_events_ok` when `cta_step_tma_service` appends input reads to `events[0]`
/// while thread 0 is still inside the loop (`threads[0].pc <= loop_exit_pc`).
proof fn lemma_pipe_events_tma(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    reads: Seq<MemoryEvent>,
)
    requires
        pipe_events_ok(s, l, inp, base, ctx0, plan, pre, g),
        plan.rl.valid(s, l, &plan.cs),
        plan.cs.valid(s),
        pre.threads.len() == plan.rl.num_threads as nat,
        g.store_done.len() == plan.rl.num_threads as nat,
        post.threads == pre.threads && post.global_ideal == pre.global_ideal,
        g2.store_done == g.store_done && g2.store_ev_idx == g.store_ev_idx,
        pre.threads[0].pc <= plan.loop_exit_pc,
        post.events.len() == pre.events.len() && pre.events.len() == plan.rl.num_threads as nat,
        post.events[0] == pre.events[0] + reads,
        forall|u: int| 1 <= u < plan.rl.num_threads as int ==> post.events[u] == pre.events[u],
        forall|ri: int|
            0 <= ri < reads.len() ==> valid_tma_read_event(
                s,
                &plan.cs,
                inp,
                ctx0,
                #[trigger] reads[ri],
            ),
        ctx0.params_u64 == base.params_u64,
    ensures
        pipe_events_ok(s, l, inp, base, ctx0, plan, post, g2),
{
    reveal(pipe_events_list_ok);
    reveal(pipe_stores_ok);
    reveal(pipe_global_ideal_dom_ok);
    reveal(pipe_store_tail_ok);
    let n = plan.rl.num_threads as nat;
    assert(g.store_done[0] == Set::<nat>::empty()) by {
        let _ = pre.threads[0];
    }
    assert forall|t: int, i: int| 0 <= t < n && 0 <= i < post.events[t].len() implies {
        let e = #[trigger] post.events[t][i];
        &&& valid_event_data(e)
        &&& if !e.is_write {
            exists|rb: u32, rp: Shape|
                rb != plan.cs.out_buf && readable_buffer(s, rb as int) && event_at(
                    s,
                    inp,
                    base,
                    e,
                    rb,
                    rp,
                )
        } else {
            exists|ai: nat|
                ai < plan.kind.num_acc() && g2.store_done[t].contains(ai)
                    && g2.store_ev_idx[t].dom().contains(ai) && g2.store_ev_idx[t][ai] == i
                    && event_at(
                    s,
                    inp,
                    base,
                    e,
                    plan.cs.out_buf,
                    acc_global_pos(plan.rl, plan.kind, ctx0, t, ai),
                )
        }
    } by {
        if t == 0 && i >= pre.events[0].len() as int {
            let ri = i - (pre.events[0].len() as int);
            assert(post.events[0][i] == reads[ri]);
            assert(valid_tma_read_event(s, &plan.cs, inp, ctx0, reads[ri]));
            let (rb, rp) = choose|rb: u32, rp: Shape|
                rb != plan.cs.out_buf && readable_buffer(s, rb as int) && event_at(
                    s,
                    inp,
                    ctx0,
                    reads[ri],
                    rb,
                    rp,
                );
            assert(cell(s, inp, rb, rp));
            assert(ctx0.params_u64[rb] == base.params_u64[rb]);
            assert(cell_address(s, inp, ctx0, rb, rp) == cell_address(s, inp, base, rb, rp));
            assert(event_at(s, inp, base, reads[ri], rb, rp));
        } else {
            assert(post.events[t][i] == pre.events[t][i]);
        }
    }
    assert forall|t: int, ai: nat|
        0 <= t < n && ai < plan.kind.num_acc() && #[trigger] g2.store_done[t].contains(
            ai,
        ) implies g2.store_ev_idx[t].dom().contains(ai) && 0 <= g2.store_ev_idx[t][ai]
        < post.events[t].len() && post.events[t][g2.store_ev_idx[t][ai]]
        == pre.events[t][g.store_ev_idx[t][ai]] by {
        assert(t != 0);
    }
    assert forall|t: int| 0 <= t < n implies {
        let pc = (#[trigger] post.threads[t]).pc;
        if pc <= plan.loop_exit_pc {
            g2.store_done[t] == Set::<nat>::empty()
        } else {
            &&& (forall|si: int|
                0 <= si < plan.kind.num_acc() ==> (g2.store_done[t].contains(
                    plan.store_sites@[si].acc_idx as nat,
                ) <==> (#[trigger] plan.store_sites@[si]).pc < pc))
            &&& (forall|si: int|
                0 <= si < plan.kind.num_acc() && (#[trigger] plan.store_sites@[si]).pc < pc
                    ==> g2.store_ev_idx[t][plan.store_sites@[si].acc_idx as nat] == (
                post.events[t].len() as int) - stores_before(
                    plan.store_sites@,
                    plan.kind.num_acc() as int,
                    pc,
                ) + si)
        }
    } by {
        let _ = pre.threads[t];
    }
}

/// Prove `st.global_ideal` contains no address belonging to input buffer `in_buf` (`lhs` or `rhs`).
proof fn lemma_global_ideal_disjoint_one_buf(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
    in_buf: u32,
)
    requires
        in_buf < s.domain.buffers@.len(),
        plan.cs.out_buf < s.domain.buffers@.len(),
        in_buf != plan.cs.out_buf,
        binding(s, l, inp, base, mem),
        pipe_global_ideal_dom_ok(s, inp, base, ctx0, plan, st, g),
        buffer_shape(s, inp, plan.cs.out_buf as int) == match plan.rl.batch_dim {
            None => seq![plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)],
            Some((_, bd)) => seq![bd.eval(inp), plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)],
        },
        0 <= plan.rl.m_axis.eval(ctx0) && (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int)
            <= plan.cs.m_dim.eval(inp),
        0 <= plan.rl.n_axis.eval(ctx0) && (plan.rl.n_axis.eval(ctx0) + 1) * (plan.rl.tile_n as int)
            <= plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => true,
            Some((ba, bd)) => 0 <= ba.eval(ctx0) < bd.eval(inp),
        },
        match plan.kind {
            PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m
                == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32
                || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32 && (
            m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels,
        },
        ctx0.params_u64 == base.params_u64,
    ensures
        forall|pos: Shape|
            inside(buffer_shape(s, inp, in_buf as int), pos) ==> !st.global_ideal.dom().contains(
                cell_address(s, inp, ctx0, in_buf, pos),
            ),
{
    reveal(pipe_global_ideal_dom_ok);
    let out_buf = plan.cs.out_buf;
    let out_sh = buffer_shape(s, inp, out_buf as int);
    assert forall|pos: Shape|
        inside(buffer_shape(s, inp, in_buf as int), pos) implies !st.global_ideal.dom().contains(
        cell_address(s, inp, ctx0, in_buf, pos),
    ) by {
        let a = cell_address(s, inp, ctx0, in_buf, pos);
        if st.global_ideal.dom().contains(a) {
            let (t, ai) = choose|t: int, ai: nat|
                0 <= t < plan.rl.num_threads as int && ai < plan.kind.num_acc()
                    && g.store_done[t].contains(ai) && a == cell_address(
                    s,
                    inp,
                    base,
                    out_buf,
                    acc_global_pos(plan.rl, plan.kind, ctx0, t, ai),
                );
            let opos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
            lemma_local_coord_injective(plan.kind, plan.rl, t, ai);
            let (r_loc, c_loc) = acc_local_coord(plan.kind, t, ai);
            let rr = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
            let cc = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
            assert(0 <= rr < plan.cs.m_dim.eval(inp) && 0 <= cc < plan.cs.n_dim.eval(inp))
                by (nonlinear_arith)
                requires
                    0 <= plan.rl.m_axis.eval(ctx0),
                    (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int) <= plan.cs.m_dim.eval(
                        inp,
                    ),
                    0 <= r_loc < plan.rl.tile_m as int,
                    rr == plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc,
                    0 <= plan.rl.n_axis.eval(ctx0),
                    (plan.rl.n_axis.eval(ctx0) + 1) * (plan.rl.tile_n as int) <= plan.cs.n_dim.eval(
                        inp,
                    ),
                    0 <= c_loc < plan.rl.tile_n as int,
                    cc == plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc,
            ;
            assert(inside(out_sh, opos));
            assert(cell(s, inp, in_buf, pos) && cell(s, inp, out_buf, opos));
            assert(cell_address(s, inp, base, in_buf, pos) == a);
            assert(element::width(buffer_dtype_at(s, in_buf as int)) > 0 && element::width(
                buffer_dtype_at(s, out_buf as int),
            ) > 0) by {
                reveal(binding);
                assert(buffer_interval(s, l, inp, base, in_buf));
                assert(buffer_interval(s, l, inp, base, out_buf));
            }
            lemma_binding_cells_disjoint(s, l, inp, base, mem, in_buf, pos, out_buf, opos);
        }
    }
}

/// Prove `pre.global_ideal` contains no addresses belonging to `lhs_buf` or `rhs_buf`.
proof fn lemma_global_ideal_disjoint_inputs(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
)
    requires
        plan.rl.valid(s, l, &plan.cs),
        plan.cs.valid(s),
        binding(s, l, inp, base, mem),
        pipe_global_ideal_dom_ok(s, inp, base, ctx0, plan, st, g),
        0 <= plan.rl.m_axis.eval(ctx0) && (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int)
            <= plan.cs.m_dim.eval(inp),
        0 <= plan.rl.n_axis.eval(ctx0) && (plan.rl.n_axis.eval(ctx0) + 1) * (plan.rl.tile_n as int)
            <= plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => true,
            Some((ba, bd)) => 0 <= ba.eval(ctx0) < bd.eval(inp),
        },
        match plan.kind {
            PipelineKind::WgmmaSs { n_dim, .. } => plan.rl.num_threads == 128 && plan.rl.tile_m
                == 64 && plan.rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32
                || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => plan.rl.num_threads == 32 && (
            m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && plan.rl.tile_m == 16 * m_panels && plan.rl.tile_n == 8 * n_panels,
        },
        ctx0.params_u64 == base.params_u64,
    ensures
        forall|pos: Shape|
            inside(buffer_shape(s, inp, plan.rl.lhs_buf as int), pos)
                ==> !st.global_ideal.dom().contains(
                cell_address(s, inp, ctx0, plan.rl.lhs_buf, pos),
            ),
        forall|pos: Shape|
            inside(buffer_shape(s, inp, plan.rl.rhs_buf as int), pos)
                ==> !st.global_ideal.dom().contains(
                cell_address(s, inp, ctx0, plan.rl.rhs_buf, pos),
            ),
{
    assert(input_valid(s, inp)) by {
        reveal(binding);
    }
    assert(buffer_shape(s, inp, plan.cs.out_buf as int) =~= match plan.rl.batch_dim {
        None => seq![plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)],
        Some((_, bd)) => seq![bd.eval(inp), plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)],
    }) by {
        match plan.rl.batch_dim {
            None => assert(plan.cs.batch_dims@.len() == 0),
            Some((_, bd)) => {
                assert(plan.cs.batch_dims@.len() == 1 && plan.cs.batch_dims@[0] == bd);
                assert(eval_dims(plan.cs.batch_dims@, inp) =~= seq![bd.eval(inp)]);
            },
        }
    }
    lemma_global_ideal_disjoint_one_buf(s, l, inp, base, ctx0, mem, plan, st, g, plan.rl.lhs_buf);
    lemma_global_ideal_disjoint_one_buf(s, l, inp, base, ctx0, mem, plan, st, g, plan.rl.rhs_buf);
}

/// Helper: prove `pipe_phase1_ok` on the ready outcome of `wait_empty`.
proof fn lemma_wait_empty_post_ready_phase1(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post_ready: CtaState,
    g: PipeGhost,
    g_ready: PipeGhost,
    pred: Pred,
)
    requires
        plan.rl.valid(s, l, &plan.cs),
        placement::general_admissible(l, place),
        plan.rl.stages >= 2,
        g.k_col < num_iters && g.t_iter.len() == plan.rl.num_threads as nat && g.t_iter[0]
            == g.k_col,
        g.ta == tma_active_idle(),
        g_ready == (PipeGhost {
            ta: TmaActive { waited_empty: true, a_state: 0, b_state: 0, expect_done: false },
            ..g
        }),
        pre.threads.len() == plan.rl.num_threads as nat && post_ready.threads.len()
            == plan.rl.num_threads as nat,
        pre.threads[0].pc == plan.wait_empty_pc as nat,
        wait_pred_at(lines, plan.wait_empty_pc) == pred,
        (pred.id as int) < pre.threads[0].p.len(),
        post_ready.threads[0] == spec_with_pc(
            spec_set_p(pre.threads[0], pred.id, true),
            pre.threads[0].pc + 1,
        ),
        forall|u: int|
            1 <= u < plan.rl.num_threads as int ==> post_ready.threads[u] == pre.threads[u]
                && post_ready.vclock[u] == pre.vclock[u] && post_ready.tma_acquired[u]
                == pre.tma_acquired[u] && post_ready.consumer_cursor[u] == pre.consumer_cursor[u],
        post_ready.smem_last_reads == pre.smem_last_reads,
        post_ready.bar_epoch == pre.bar_epoch,
        post_ready.block_branch_history == pre.block_branch_history
            && post_ready.warp_branch_history == pre.warp_branch_history
            && post_ready.wg_branch_history == pre.wg_branch_history,
        plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc
            < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
            && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 1 < col_advance_pc(plan) && col_advance_pc(plan) <= plan.arrive_empty_pc
            && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc,
        pipe_phase1_ok(s, l, inp, place, lines, ctx0, mem, plan, num_iters, pre, g),
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g_ready.ta,
            g.rem_arrive,
            g.col_end_vc,
            post_ready,
        ),
        ({
            let stgs = plan.rl.stages as nat;
            let s_cur = g.k_col % stgs;
            let lap = g.k_col / stgs;
            let me = empty_bar_addr(l, place, plan.rl, s_cur);
            if lap == 0 {
                post_ready.consumer_cursor[0] == pre.consumer_cursor[0]
            } else {
                post_ready.consumer_cursor[0] == pre.consumer_cursor[0].insert(me, lap)
            }
        }),
    ensures
        pipe_phase1_ok(s, l, inp, place, lines, ctx0, mem, plan, num_iters, post_ready, g_ready),
{
    reveal(pipe_phase1_ok);
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    let s_cur = g.k_col % stgs;
    let lap = g.k_col / stgs;
    lemma_mod_bound(g.k_col as int, stgs as int);
    lemma_slot_laps_step(g.k_col, stgs, s_cur);
    let _ = pre.threads[0];
    assert(post_ready.threads[0].p[pred.id as int] == Some(true));
    assert(!tma_active_done(g.ta) && !tma_active_done(g_ready.ta));
    assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
        l,
        place,
        lines,
        plan,
        num_iters,
        post_ready,
        #[trigger] post_ready.threads[u],
        g_ready,
        u,
    ) by {
        let _ = pre.threads[u];
        assert forall|si: nat| si < stgs implies post_ready.consumer_cursor[u].get(
            #[trigger] full_bar_addr(l, place, plan.rl, si),
        ) == pre.consumer_cursor[u].get(full_bar_addr(l, place, plan.rl, si)) by {
            lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, si, s_cur);
        }
        if u == 0 {
            assert forall|si: nat| si < stgs implies {
                let me2 = #[trigger] empty_bar_addr(l, place, plan.rl, si);
                let cr = if post_ready.consumer_cursor[0].dom().contains(me2) {
                    post_ready.consumer_cursor[0][me2]
                } else {
                    0nat
                };
                cr == empty_cursor_expected(g_ready.t_iter[0], true, stgs, si)
            } by {
                lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, si, s_cur);
                if si == s_cur {
                    assert(slot_laps_done(g.k_col, stgs, s_cur) == lap);
                }
            }
        }
    }
}

/// Phase-1 producer `MbarrierWaitParity(empty[s_cur], empty_par)` at `plan.wait_empty_pc`.
pub proof fn lemma_pipe_step_wait_empty(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 1,
        pre.threads[0].pc == plan.wait_empty_pc as nat,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            0,
            kernel_lines(p)[plan.wait_empty_pc as int]->Inst_inst,
        ),
    ensures
        ({
            let (post_spin, post_ready, g_ready) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post_spin, 0)
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post_ready, 0)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, 0) ==> p2
                    == post_spin || p2 == post_ready)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post_spin,
                g,
            )
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post_ready,
                g_ready,
            )
            &&& g_ready == (PipeGhost {
                ta: TmaActive { waited_empty: true, a_state: 0, b_state: 0, expect_done: false },
                ..g
            })
            &&& post_spin.threads[0].pc == (plan.wait_empty_pc + 1) as nat
                && post_ready.threads[0].pc == (plan.wait_empty_pc + 1) as nat
            &&& (forall|u: int|
                1 <= u < plan.rl.num_threads as int ==> post_spin.threads[u] == pre.threads[u]
                    && post_ready.threads[u] == pre.threads[u])
            &&& post_spin.pending_loads == pre.pending_loads && post_ready.pending_loads
                == pre.pending_loads
            &&& post_spin.threads[0].p[wait_pred_at(lines, plan.wait_empty_pc).id as int] == Some(
                false,
            )
            &&& post_ready.threads[0].p[wait_pred_at(lines, plan.wait_empty_pc).id as int] == Some(
                true,
            )
            &&& post_spin.pending_wgmmas == pre.pending_wgmmas && post_ready.pending_wgmmas
                == pre.pending_wgmmas && post_spin.wgmma_seen_fence == pre.wgmma_seen_fence
                && post_ready.wgmma_seen_fence == pre.wgmma_seen_fence && post_spin.packed_regs
                == pre.packed_regs && post_ready.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let wpc = plan.wait_empty_pc;
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    assert(plan.rl.valid(s, l, &plan.cs) && stgs >= 2) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    let (target, parity, pred) = match lines[wpc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } } => {
            (target, parity, pred)
        },
        _ => (
            MbarTarget::StaticRegion { region_id: 0 },
            ParityOperand::Imm { val: 0 },
            Pred { id: 0 },
        ),
    };
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < wpc && wpc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_sites[0].op != plan.prod_sites[1].op
        && plan.prod_sites[0].op != plan.prod_sites[2].op && plan.prod_sites[1].op
        != plan.prod_sites[2].op && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
        + 1 < col_advance_pc(plan) && col_advance_pc(plan) <= plan.arrive_empty_pc
        && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
        && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == plan.kind.num_acc() && lines[wpc as int] == (
    FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } }) && (
    pred.id as int) < plan.sym_at@[wpc as int].p@.len() && mbar_target_matches(
        plan.sym_at@[wpc as int],
        target,
        plan.rl.empty_region,
        8,
        0,
    ) && parity_matches(plan.sym_at@[wpc as int], parity, SymU32::RingParityFlip) && plan.sym_at@[(
    wpc + 1) as int].r@ == plan.sym_at@[wpc as int].r@ && plan.sym_at@[(wpc + 1) as int].rd@
        == plan.sym_at@[wpc as int].rd@ && plan.sym_at@[(wpc + 1) as int].f@
        == plan.sym_at@[wpc as int].f@ && plan.sym_at@[(wpc + 1) as int].p@.len()
        == plan.sym_at@[wpc as int].p@.len() && (forall|k: int|
        0 <= k < plan.sym_at@[wpc as int].p@.len() ==> #[trigger] wait_pred_slot_ok(
            plan.sym_at@[wpc as int],
            plan.sym_at@[(wpc + 1) as int],
            pred.id,
            k,
        ))) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
    }
    let s_cur = g.k_col % stgs;
    let lap = g.k_col / stgs;
    lemma_mod_bound(g.k_col as int, stgs as int);
    lemma_slot_laps_step(g.k_col, stgs, s_cur);
    let me = empty_bar_addr(l, place, plan.rl, s_cur);
    let ec0 = thread_eval_ctx(l, inp, plan, g, 0);
    let iv0 = IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal };
    assert(g.k_col < num_iters && g.t_iter.len() == n && g.t_iter[0] == g.k_col && g.ta
        == tma_active_idle() && (if pre.consumer_cursor[0].dom().contains(me) {
        pre.consumer_cursor[0][me]
    } else {
        0nat
    }) == (if lap == 0 {
        0nat
    } else {
        (lap - 1) as nat
    }) && pre.threads.len() == n && plan.sym_at@[wpc as int].agrees(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        pre.threads[0],
        iv0,
    ) && (pred.id as int) < pre.threads[0].p.len()) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        reveal(SymRegFile::agrees);
        let _ = pre.threads[0];
        let _ = empty_bar_addr(l, place, plan.rl, s_cur);
        assert(slot_laps_done(g.k_col, stgs, s_cur) == lap);
        let _ = plan.prod_sites@[0];
        let _ = plan.prod_sites@[1];
        let _ = plan.prod_sites@[2];
    }
    lemma_mbar_target_resolves(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        plan.sym_at@[wpc as int],
        pre.threads[0],
        iv0,
        target,
        plan.rl.empty_region,
        8,
        0,
    );
    lemma_parity_resolves(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        plan.sym_at@[wpc as int],
        pre.threads[0],
        iv0,
        parity,
        SymU32::RingParityFlip,
    );
    let (post_spin, post_ready) = {
        reveal(pipe_phase1_ok);
        lemma_mbar_wait_empty_step(
            s,
            l,
            &plan.cs,
            inp,
            place,
            lines,
            members,
            mem,
            pre,
            plan.rl,
            num_iters,
            g.k_col,
            g.rem_arrive,
            g.col_end_vc,
            target,
            parity,
            pred,
        )
    };
    lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post_spin, 0);
    lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post_ready, 0);
    lemma_sym_agrees_wait_pred(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        plan.sym_at@[wpc as int],
        plan.sym_at@[(wpc + 1) as int],
        pre.threads[0],
        iv0,
        pred,
        false,
    );
    lemma_sym_agrees_wait_pred(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        plan.sym_at@[wpc as int],
        plan.sym_at@[(wpc + 1) as int],
        pre.threads[0],
        iv0,
        pred,
        true,
    );
    let g_ready = PipeGhost {
        ta: TmaActive { waited_empty: true, a_state: 0, b_state: 0, expect_done: false },
        ..g
    };
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post_spin, g)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post_spin,
            #[trigger] post_spin.threads[u],
            g,
            u,
        ) by {
            let _ = pre.threads[u];
        }
    }
    assert(pipe_ghost_ok(
        s,
        l,
        inp,
        place,
        lines,
        members,
        mem,
        plan,
        num_iters,
        post_ready,
        g_ready,
    )) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post_ready,
            #[trigger] post_ready.threads[u],
            g_ready,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(thread_eval_ctx(l, inp, plan, g_ready, u) == thread_eval_ctx(
                l,
                inp,
                plan,
                g,
                u,
            ));
            assert forall|ai: int| 0 <= ai < plan.kind.num_acc() implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g_ready,
                u,
                ai,
            ) by {
                assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
            }
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post_spin, g))
        by {
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
        assert(wait_pred_at(lines, wpc) == pred);
        assert(post_spin.threads[0].p[pred.id as int] == Some(false));
        assert(!tma_active_done(g.ta));
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post_spin,
            #[trigger] post_spin.threads[u],
            g,
            u,
        ) by {
            let _ = pre.threads[u];
        }
    }
    lemma_wait_empty_post_ready_phase1(
        s,
        l,
        inp,
        place,
        lines,
        members[0],
        mem,
        plan,
        num_iters,
        pre,
        post_ready,
        g,
        g_ready,
        pred,
    );
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post_spin, g, g);
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post_ready, g, g_ready);
    (post_spin, post_ready, g_ready)
}

/// Helper: prove `pipe_ghost_ok` and `pipe_phase1_ok` after one producer-site step.
proof fn lemma_prod_site_post_inv(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    pidx: int,
)
    requires
        0 <= pidx < 3,
        plan.rl.valid(s, l, &plan.cs),
        members.len() == plan.rl.num_threads as nat,
        pre.threads.len() == plan.rl.num_threads as nat && post.threads.len()
            == plan.rl.num_threads as nat,
        pre.threads[0].pc == plan.prod_sites[pidx].pc as nat,
        post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1),
        forall|u: int|
            1 <= u < plan.rl.num_threads as int ==> post.threads[u] == pre.threads[u]
                && post.vclock[u] == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u]
                && post.consumer_cursor[u] == pre.consumer_cursor[u],
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal && post.events
            == pre.events && post.pending_stores == pre.pending_stores && post.smem_last_reads
            == pre.smem_last_reads && post.bar_epoch == pre.bar_epoch && post.block_branch_history
            == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
            && post.wg_branch_history == pre.wg_branch_history && post.consumer_cursor[0]
            == pre.consumer_cursor[0],
        cta_state_shapes(post, plan.rl.num_threads as nat),
        g.k_col < num_iters && g.t_iter.len() == plan.rl.num_threads as nat && g.t_iter[0]
            == g.k_col,
        g.ta.waited_empty,
        plan.prod_sites[pidx].op is TmaA ==> g.ta.a_state == 0 && g2 == (PipeGhost {
            ta: TmaActive { a_state: 1, ..g.ta },
            ..g
        }),
        plan.prod_sites[pidx].op is TmaB ==> g.ta.b_state == 0 && g2 == (PipeGhost {
            ta: TmaActive { b_state: 1, ..g.ta },
            ..g
        }),
        plan.prod_sites[pidx].op is ExpectTx ==> !g.ta.expect_done && g2 == (PipeGhost {
            ta: TmaActive { expect_done: true, ..g.ta },
            ..g
        }),
        plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc
            < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
            && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 1 < col_advance_pc(plan) && col_advance_pc(plan) <= plan.arrive_empty_pc
            && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
            && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len(),
        plan.prod_sites[0].op != plan.prod_sites[1].op && plan.prod_sites[0].op
            != plan.prod_sites[2].op && plan.prod_sites[1].op != plan.prod_sites[2].op,
        plan.sym_at@[(plan.prod_sites[pidx].pc + 1) as int].agrees(
            s,
            l,
            inp,
            place,
            members[0],
            thread_eval_ctx(l, inp, plan, g, 0),
            post.threads[0],
            IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal },
        ),
        pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, pre, g),
        pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, pre, g),
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            members[0],
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g2.ta,
            g.rem_arrive,
            g.col_end_vc,
            post,
        ),
    ensures
        pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2),
        pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2),
{
    let n = plan.rl.num_threads as nat;
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(thread_eval_ctx(l, inp, plan, g2, u) == thread_eval_ctx(l, inp, plan, g, u));
            assert forall|ai: int| 0 <= ai < plan.kind.num_acc() implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g2,
                u,
                ai,
            ) by {
                assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
            }
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
        assert(!tma_active_done(g.ta));
        assert forall|i: int| 0 <= i < 3 implies {
            let ps2 = #[trigger] plan.prod_sites@[i];
            let issued = (ps2.pc as nat) < post.threads[0].pc && post.threads[0].pc
                <= plan.loop_back_pc;
            match ps2.op {
                ProducerOp::TmaA => (g2.ta.a_state > 0) <==> issued,
                ProducerOp::TmaB => (g2.ta.b_state > 0) <==> issued,
                ProducerOp::ExpectTx => g2.ta.expect_done <==> issued,
            }
        } by {
            let _ = plan.prod_sites@[i];
        }
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(!(g2.t_iter[u] == g2.k_col && thread_passed_wait_full(lines, plan, post, u)));
        }
    }
}

/// Phase-1 producer `TmaA`, `TmaB`, or `ExpectTx` at `plan.prod_sites[pidx]`.
pub proof fn lemma_pipe_step_prod_site(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    pidx: int,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 1,
        0 <= pidx < 3,
        pre.threads[0].pc == plan.prod_sites[pidx].pc as nat,
        pre.pending_wgmmas.len() == 0,
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, 0)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, 0) ==> p2 == post)
            &&& post.threads[0].pc == pre.threads[0].pc + 1
            &&& (forall|u: int|
                1 <= u < plan.rl.num_threads as int ==> post.threads[u] == pre.threads[u])
            &&& post.pending_loads.len() <= pre.pending_loads.len() + 1
            &&& g2.phase == 1 && g2.t_iter == g.t_iter && g2.acc_steps == g.acc_steps
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let ps = plan.prod_sites[pidx];
    let pc = ps.pc;
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(plan.rl.valid(s, l, &plan.cs) && stgs >= 2 && (num_iters as int) * (
    plan.rl.tile_k as int) == plan.cs.k_dim.eval(inp) && plan.cs.k_dim.eval(inp) < 2147483648
        && plan.cs.m_dim.eval(inp) < 2147483648 && plan.cs.n_dim.eval(inp) < 2147483648
        && parameters_valid(s, l) && input_valid(s, inp) && match plan.rl.batch_dim {
        None => true,
        Some((_, bd)) => bd.eval(inp) < 2147483648,
    }) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        let m = plan.cs.m_dim.eval(inp);
        let n_d = plan.cs.n_dim.eval(inp);
        let k = plan.cs.k_dim.eval(inp);
        let b = match plan.rl.batch_dim {
            None => 1int,
            Some((_, bd)) => bd.eval(inp),
        };
        let ob: int = if plan.cs.out_dtype is Bf16 {
            2
        } else {
            4
        };
        lemma_fundamental_div_mod(k, plan.rl.tile_k as int);
        assert((num_iters as int) * (plan.rl.tile_k as int) == (plan.rl.tile_k as int) * (
        num_iters as int)) by (nonlinear_arith);
        assert(m >= plan.rl.tile_m as int && n_d >= plan.rl.tile_n as int) by (nonlinear_arith)
            requires
                m % (plan.rl.tile_m as int) == 0 && m > 0 && plan.rl.tile_m >= 16,
                n_d % (plan.rl.tile_n as int) == 0 && n_d > 0 && plan.rl.tile_n >= 8,
        ;
        assert(m < 2147483648 && n_d < 2147483648 && b < 2147483648) by (nonlinear_arith)
            requires
                b >= 1 && m >= 16 && n_d >= 8 && ob >= 2,
                b * m * n_d * ob < 4294967296,
        ;
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
        < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
        && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < col_advance_pc(plan) && col_advance_pc(plan)
        <= plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == plan.kind.num_acc() && plan.prod_sites[0].op
        != plan.prod_sites[1].op && plan.prod_sites[0].op != plan.prod_sites[2].op
        && plan.prod_sites[1].op != plan.prod_sites[2].op && sym_subsumes(
        plan.sym_at@[pc as int],
        plan.sym_at@[(pc + 1) as int],
    )) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        let _ = plan.prod_sites@[pidx];
    }
    let s_cur = g.k_col % stgs;
    lemma_mod_bound(g.k_col as int, stgs as int);
    let ec0 = thread_eval_ctx(l, inp, plan, g, 0);
    let iv0 = IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal };
    assert(g.k_col < num_iters && g.t_iter.len() == n && g.t_iter[0] == g.k_col && g.ta.waited_empty
        && (ps.op is TmaA ==> g.ta.a_state == 0) && (ps.op is TmaB ==> g.ta.b_state == 0) && (
    ps.op is ExpectTx ==> !g.ta.expect_done) && pre.threads.len() == n
        && plan.sym_at@[pc as int].agrees(s, l, inp, place, members[0], ec0, pre.threads[0], iv0))
        by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
        let _ = plan.prod_sites@[pidx];
    }
    assert((g.k_col as int) * (plan.rl.tile_k as int) < 2147483648 && plan.rl.m_axis.eval(
        members[0],
    ) * (plan.rl.tile_m as int) < 2147483648 && plan.rl.n_axis.eval(members[0]) * (
    plan.rl.tile_n as int) < 2147483648) by (nonlinear_arith)
        requires
            0 <= g.k_col < num_iters,
            (num_iters as int) * (plan.rl.tile_k as int) < 2147483648,
            plan.rl.tile_k >= 16,
            (plan.rl.m_axis.eval(members[0]) + 1) * (plan.rl.tile_m as int) <= plan.cs.m_dim.eval(
                inp,
            ),
            plan.cs.m_dim.eval(inp) < 2147483648,
            plan.rl.tile_m >= 16,
            (plan.rl.n_axis.eval(members[0]) + 1) * (plan.rl.tile_n as int) <= plan.cs.n_dim.eval(
                inp,
            ),
            plan.cs.n_dim.eval(inp) < 2147483648,
            plan.rl.tile_n >= 8,
    ;
    let (post, g2) = match ps.op {
        ProducerOp::TmaA | ProducerOp::TmaB => {
            let is_a = ps.op is TmaA;
            let (map_id, desc_rd, dst_smem, coords_v, mbar) = match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
                } => (map_id, desc_rd, dst_smem, coords@, mbar),
                _ => (
                    0u32,
                    Reg64 { id: 0 },
                    Reg32 { id: 0 },
                    Seq::empty(),
                    MbarTarget::StaticRegion { region_id: 0 },
                ),
            };
            assert(match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaLoadG2S {
                        map_id: m2,
                        desc_rd: d2,
                        dst_smem: ds2,
                        coords: cs2,
                        mbar: mb2,
                    },
                } => m2 == map_id && d2 == desc_rd && ds2 == dst_smem && cs2@ == coords_v && mb2
                    == mbar,
                _ => false,
            } && map_id == (if is_a {
                plan.rl.a_map_id
            } else {
                plan.rl.b_map_id
            }) && mbar_target_matches(plan.sym_at@[pc as int], mbar, plan.rl.full_region, 8, 0) && (
            desc_rd.id as int) < plan.sym_at@[pc as int].rd@.len()
                && plan.sym_at@[pc as int].rd@[desc_rd.id as int] == (SymU64::TmaDesc {
                param_id: if is_a {
                    plan.rl.a_param_id
                } else {
                    plan.rl.b_param_id
                },
                map_id,
            }) && (dst_smem.id as int) < plan.sym_at@[pc as int].r@.len()
                && plan.sym_at@[pc as int].r@[dst_smem.id as int] == (SymU32::SmemAddr {
                region: plan.rl.arena_region,
                slot_stride: plan.rl.slot_stride,
                const_off: if is_a {
                    plan.rl.a_off
                } else {
                    plan.rl.b_off
                },
            }) && coords_v.len() == (if plan.rl.batch_dim is Some {
                3nat
            } else {
                2nat
            }) && (coords_v[0].id as int) < plan.sym_at@[pc as int].r@.len() && (
            coords_v[1].id as int) < plan.sym_at@[pc as int].r@.len()
                && plan.sym_at@[pc as int].r@[coords_v[0].id as int] == SymU32::LoopK
                && plan.sym_at@[pc as int].r@[coords_v[1].id as int] == (SymU32::TileBase {
                axis: if is_a {
                    plan.rl.m_axis
                } else {
                    plan.rl.n_axis
                },
                tile: if is_a {
                    plan.rl.tile_m
                } else {
                    plan.rl.tile_n
                },
            }) && match plan.rl.batch_dim {
                None => true,
                Some((ba, _)) => (coords_v[2].id as int) < plan.sym_at@[pc as int].r@.len()
                    && plan.sym_at@[pc as int].r@[coords_v[2].id as int] == SymU32::Cta(ba),
            }) by {
                reveal(PipelinePlan::sites_valid);
                let _ = plan.prod_sites@[pidx];
            }
            lemma_mbar_target_resolves(
                s,
                l,
                inp,
                place,
                members[0],
                ec0,
                plan.sym_at@[pc as int],
                pre.threads[0],
                iv0,
                mbar,
                plan.rl.full_region,
                8,
                0,
            );
            assert(members[0].params_u64.dom().contains(
                if is_a {
                    plan.rl.a_param_id
                } else {
                    plan.rl.b_param_id
                },
            )) by {
                reveal(binding);
            }
            assert(spec_current_rd(pre.threads[0], desc_rd) == Ok(
                members[0].params_u64[if is_a {
                    plan.rl.a_param_id
                } else {
                    plan.rl.b_param_id
                }] as int,
            ) && spec_current_r(pre.threads[0], dst_smem) == Ok(
                if is_a {
                    slot_a_addr(l, place, plan.rl, s_cur)
                } else {
                    slot_b_addr(l, place, plan.rl, s_cur)
                },
            ) && spec_current_r(pre.threads[0], coords_v[0]) == Ok(
                (g.k_col as int) * (plan.rl.tile_k as int),
            ) && spec_current_r(pre.threads[0], coords_v[1]) == Ok(
                if is_a {
                    plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int)
                } else {
                    plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int)
                },
            ) && match plan.rl.batch_dim {
                None => true,
                Some((ba, _)) => spec_current_r(pre.threads[0], coords_v[2]) == Ok(
                    ba.eval(members[0]),
                ),
            }) by {
                reveal(SymRegFile::agrees);
                let _ = plan.sym_at@[pc as int].rd@[desc_rd.id as int];
                let _ = plan.sym_at@[pc as int].r@[dst_smem.id as int];
                let _ = plan.sym_at@[pc as int].r@[coords_v[0].id as int];
                let _ = plan.sym_at@[pc as int].r@[coords_v[1].id as int];
                if plan.rl.batch_dim is Some {
                    let _ = plan.sym_at@[pc as int].r@[coords_v[2].id as int];
                }
            }
            let post = {
                reveal(pipe_phase1_ok);
                lemma_tma_load_issue_step(
                    s,
                    l,
                    &plan.cs,
                    inp,
                    place,
                    lines,
                    members,
                    mem,
                    pre,
                    plan.rl,
                    num_iters,
                    g.k_col,
                    g.ta,
                    g.rem_arrive,
                    g.col_end_vc,
                    is_a,
                    map_id,
                    desc_rd,
                    dst_smem,
                    coords_v,
                    mbar,
                )
            };
            let g2 = PipeGhost {
                ta: if is_a {
                    TmaActive { a_state: 1, ..g.ta }
                } else {
                    TmaActive { b_state: 1, ..g.ta }
                },
                ..g
            };
            (post, g2)
        },
        ProducerOp::ExpectTx => {
            let (target, tx_bytes) = match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
                } => { (target, tx_bytes) },
                _ => (MbarTarget::StaticRegion { region_id: 0 }, 0u32),
            };
            assert(lines[pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
            }) && tx_bytes == plan.rl.a_bytes + plan.rl.b_bytes && mbar_target_matches(
                plan.sym_at@[pc as int],
                target,
                plan.rl.full_region,
                8,
                0,
            )) by {
                reveal(PipelinePlan::sites_valid);
                let _ = plan.prod_sites@[pidx];
            }
            lemma_mbar_target_resolves(
                s,
                l,
                inp,
                place,
                members[0],
                ec0,
                plan.sym_at@[pc as int],
                pre.threads[0],
                iv0,
                target,
                plan.rl.full_region,
                8,
                0,
            );
            let post = {
                reveal(pipe_phase1_ok);
                lemma_mbar_expect_tx_step(
                    s,
                    l,
                    &plan.cs,
                    inp,
                    place,
                    lines,
                    members,
                    mem,
                    pre,
                    plan.rl,
                    num_iters,
                    g.k_col,
                    g.ta,
                    g.rem_arrive,
                    g.col_end_vc,
                    target,
                    tx_bytes,
                )
            };
            let g2 = PipeGhost { ta: TmaActive { expect_done: true, ..g.ta }, ..g };
            (post, g2)
        },
    };
    lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
    lemma_sym_agrees_with_pc(
        plan.sym_at@[pc as int],
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        pre.threads[0],
        (pc + 1) as nat,
        iv0,
    );
    lemma_sym_subsumes_agrees(
        plan.sym_at@[pc as int],
        plan.sym_at@[(pc + 1) as int],
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        post.threads[0],
        iv0,
    );
    assert(cta_state_shapes(post, n) && post.consumer_cursor[0] == pre.consumer_cursor[0]
        && post.pending_loads.len() <= pre.pending_loads.len() + 1) by {
        reveal(cta_step_single_thread);
        reveal(pipe_ghost_ok);
    }
    lemma_prod_site_post_inv(
        s,
        l,
        inp,
        place,
        lines,
        members,
        mem,
        plan,
        num_iters,
        pre,
        post,
        g,
        g2,
        pidx,
    );
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
    (post, g2)
}

/// Phase-1 asynchronous `cta_step_tma_service` preservation of `pipe_common_inv`.
pub proof fn lemma_pipe_step_tma_service(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
) -> (g2: PipeGhost)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 1,
        cta_step_tma_service(
            s,
            l,
            inp,
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            pre,
            post,
            idx,
            chunk,
            reads,
        ),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& post.threads == pre.threads
            &&& g2.phase == 1 && g2.k_col == g.k_col && g2.t_iter == g.t_iter && g2.acc_steps
                == g.acc_steps
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    assert(plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s) && stgs >= 2 && (num_iters as int) * (
    plan.rl.tile_k as int) == plan.cs.k_dim.eval(inp)) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
        assert((num_iters as int) * (plan.rl.tile_k as int) == (plan.rl.tile_k as int) * (
        num_iters as int)) by (nonlinear_arith);
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
        == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs) by {
        reveal(cta_step_tma_service);
    }
    lemma_global_ideal_disjoint_inputs(s, l, inp, base, members[0], mem, plan, pre, g);
    assert(pre.threads.len() == n && g.store_done.len() == n && pre.threads[0].pc
        <= plan.loop_exit_pc && pre.threads[0].mem == mem) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        reveal(ring_active_tiles);
        reveal(cta_step_tma_service);
        let _ = pre.threads[0];
    }
    let next_ta = {
        reveal(pipe_phase1_ok);
        lemma_tma_service_preserve(
            s,
            l,
            &plan.cs,
            inp,
            place,
            members,
            mem,
            pre,
            post,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
            idx,
            chunk,
            reads,
        )
    };
    let g2 = PipeGhost { ta: next_ta, ..g };
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(thread_eval_ctx(l, inp, plan, g2, u) == thread_eval_ctx(l, inp, plan, g, u));
            assert forall|ai: int| 0 <= ai < plan.kind.num_acc() implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g2,
                u,
                ai,
            ) by {
                assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
            }
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        reveal(cta_step_tma_service);
        let s_cur = g.k_col % stgs;
        lemma_mod_bound(g.k_col as int, stgs as int);
        lemma_slot_spans_disjoint(s, l, &plan.cs, place, plan.rl, s_cur, s_cur);
        assert(g.ta.a_state == 1 || g.ta.b_state == 1) by {
            reveal(ring_active_tiles);
        }
        assert(!tma_active_done(g.ta) && g.k_col < num_iters && !(g.t_iter[0] < g.k_col));
        assert(post.smem_last_reads.dom().subset_of(pre.smem_last_reads.dom()));
        if post.pending_loads.len() != pre.pending_loads.len() {
            let ld = pre.pending_loads[idx];
            if ld.smem_addr == slot_a_addr(l, place, plan.rl, s_cur) {
                assert forall|a: int|
                    slot_a_addr(l, place, plan.rl, s_cur) <= a < slot_a_addr(
                        l,
                        place,
                        plan.rl,
                        s_cur,
                    ) + (plan.rl.a_bytes as int) implies !post.smem_last_reads.dom().contains(
                    a,
                ) by {
                    reveal(ring_active_tiles);
                    assert(ld.total_bytes == plan.rl.a_bytes as nat);
                }
            } else {
                assert forall|a: int|
                    slot_b_addr(l, place, plan.rl, s_cur) <= a < slot_b_addr(
                        l,
                        place,
                        plan.rl,
                        s_cur,
                    ) + (plan.rl.b_bytes as int) implies !post.smem_last_reads.dom().contains(
                    a,
                ) by {
                    reveal(ring_active_tiles);
                    assert(ld.smem_addr == slot_b_addr(l, place, plan.rl, s_cur) && ld.total_bytes
                        == plan.rl.b_bytes as nat);
                }
            }
        }
        assert forall|i: int| 0 <= i < 3 implies {
            let ps = #[trigger] plan.prod_sites@[i];
            let issued = (ps.pc as nat) < post.threads[0].pc && post.threads[0].pc
                <= plan.loop_back_pc;
            match ps.op {
                ProducerOp::TmaA => (g2.ta.a_state > 0) <==> issued,
                ProducerOp::TmaB => (g2.ta.b_state > 0) <==> issued,
                ProducerOp::ExpectTx => g2.ta.expect_done <==> issued,
            }
        } by {
            let _ = plan.prod_sites@[i];
            reveal(ring_active_tiles);
        }
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(!tma_active_done(g.ta)) by {
                reveal(ring_active_tiles);
            }
            assert(!(g2.t_iter[u] == g2.k_col && thread_passed_wait_full(lines, plan, post, u)));
        }
    }
    lemma_pipe_events_tma(s, l, inp, base, members[0], plan, pre, post, g, g2, reads);
    g2
}

/// Helper: prove `pipe_phase1_ok` on the ready outcome of `wait_full`.
proof fn lemma_wait_full_post_ready_phase1(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post_ready: CtaState,
    g: PipeGhost,
    t: int,
    pred: Pred,
)
    requires
        plan.rl.valid(s, l, &plan.cs),
        placement::general_admissible(l, place),
        plan.rl.stages >= 2,
        0 <= t < plan.rl.num_threads as int,
        g.k_col < num_iters && g.t_iter.len() == plan.rl.num_threads as nat && g.t_iter[t]
            == g.k_col,
        tma_active_done(g.ta),
        pre.threads.len() == plan.rl.num_threads as nat && post_ready.threads.len()
            == plan.rl.num_threads as nat,
        pre.threads[t].pc == plan.wait_full_pc as nat,
        wait_pred_at(lines, plan.wait_full_pc) == pred,
        (pred.id as int) < pre.threads[t].p.len(),
        post_ready.threads[t] == spec_with_pc(
            spec_set_p(pre.threads[t], pred.id, true),
            pre.threads[t].pc + 1,
        ),
        forall|u: int|
            0 <= u < plan.rl.num_threads as int && u != t ==> post_ready.threads[u]
                == pre.threads[u] && post_ready.vclock[u] == pre.vclock[u]
                && post_ready.tma_acquired[u] == pre.tma_acquired[u]
                && post_ready.consumer_cursor[u] == pre.consumer_cursor[u],
        post_ready.smem_last_reads == pre.smem_last_reads,
        post_ready.bar_epoch == pre.bar_epoch,
        post_ready.block_branch_history == pre.block_branch_history
            && post_ready.warp_branch_history == pre.warp_branch_history
            && post_ready.wg_branch_history == pre.wg_branch_history,
        ({
            let stgs = plan.rl.stages as nat;
            let s_cur = g.k_col % stgs;
            let lap = g.k_col / stgs;
            let mf = full_bar_addr(l, place, plan.rl, s_cur);
            &&& post_ready.barriers.dom().contains(mf) && post_ready.barriers[mf].observed
            &&& post_ready.consumer_cursor[t] == pre.consumer_cursor[t].insert(mf, lap + 1)
            &&& tma_has_acquired(post_ready.tma_acquired[t], mf, lap)
            &&& (forall|a: int| a != mf ==> post_ready.barriers.get(a) == pre.barriers.get(a))
        }),
        plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc
            < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
            && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 1 < col_advance_pc(plan) && col_advance_pc(plan) <= plan.arrive_empty_pc
            && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc,
        pipe_phase1_ok(s, l, inp, place, lines, ctx0, mem, plan, num_iters, pre, g),
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
            post_ready,
        ),
    ensures
        pipe_phase1_ok(s, l, inp, place, lines, ctx0, mem, plan, num_iters, post_ready, g),
{
    reveal(pipe_phase1_ok);
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    let s_cur = g.k_col % stgs;
    let lap = g.k_col / stgs;
    lemma_mod_bound(g.k_col as int, stgs as int);
    lemma_slot_laps_step(g.k_col, stgs, s_cur);
    let _ = pre.threads[t];
    assert(post_ready.threads[t].p[pred.id as int] == Some(true));
    assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
        l,
        place,
        lines,
        plan,
        num_iters,
        post_ready,
        #[trigger] post_ready.threads[u],
        g,
        u,
    ) by {
        let _ = pre.threads[u];
        assert forall|si: nat| si < stgs implies {
            let mf2 = #[trigger] full_bar_addr(l, place, plan.rl, si);
            let cur = if post_ready.consumer_cursor[u].dom().contains(mf2) {
                post_ready.consumer_cursor[u][mf2]
            } else {
                0nat
            };
            cur == full_cursor_expected(
                g.t_iter[u],
                thread_passed_wait_full(lines, plan, post_ready, u),
                stgs,
                si,
            )
        } by {
            lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, si, s_cur);
        }
        if u == 0 {
            assert forall|si: nat| si < stgs implies post_ready.consumer_cursor[0].get(
                #[trigger] empty_bar_addr(l, place, plan.rl, si),
            ) == pre.consumer_cursor[0].get(empty_bar_addr(l, place, plan.rl, si)) by {
                lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, s_cur, si);
            }
        }
    }
}

/// Phase-1 consumer `MbarrierWaitParity(full[s_cur], lap % 2)` at `plan.wait_full_pc`.
pub proof fn lemma_pipe_step_wait_full(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (res: (CtaState, CtaState))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < plan.rl.num_threads as int,
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 1,
        pre.threads[t].pc == plan.wait_full_pc as nat,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            kernel_lines(p)[plan.wait_full_pc as int]->Inst_inst,
        ),
    ensures
        ({
            let (post_spin, post_ready) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post_spin, t)
            &&& (tma_active_done(g.ta) ==> cta_step_single_thread(
                s,
                l,
                inp,
                place,
                lines,
                members,
                pre,
                post_ready,
                t,
            ))
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2
                    == post_spin || (tma_active_done(g.ta) && p2 == post_ready))
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post_spin,
                g,
            )
            &&& (tma_active_done(g.ta) ==> pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post_ready,
                g,
            ))
            &&& post_spin.threads[t].pc == (plan.wait_full_pc + 1) as nat && (tma_active_done(g.ta)
                ==> post_ready.threads[t].pc == (plan.wait_full_pc + 1) as nat)
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int && u != t ==> post_spin.threads[u]
                    == pre.threads[u] && (tma_active_done(g.ta) ==> post_ready.threads[u]
                    == pre.threads[u]))
            &&& post_spin.pending_loads == pre.pending_loads && (tma_active_done(g.ta)
                ==> post_ready.pending_loads == pre.pending_loads)
            &&& post_spin.threads[t].p[wait_pred_at(lines, plan.wait_full_pc).id as int] == Some(
                false,
            )
            &&& (tma_active_done(g.ta) ==> post_ready.threads[t].p[wait_pred_at(
                lines,
                plan.wait_full_pc,
            ).id as int] == Some(true))
            &&& post_spin.pending_wgmmas == pre.pending_wgmmas && (tma_active_done(g.ta)
                ==> post_ready.pending_wgmmas == pre.pending_wgmmas) && post_spin.wgmma_seen_fence
                == pre.wgmma_seen_fence && (tma_active_done(g.ta) ==> post_ready.wgmma_seen_fence
                == pre.wgmma_seen_fence) && post_spin.packed_regs == pre.packed_regs && (
            tma_active_done(g.ta) ==> post_ready.packed_regs == pre.packed_regs)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let wpc = plan.wait_full_pc;
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(plan.rl.valid(s, l, &plan.cs) && stgs >= 2) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    let (target, parity, pred) = match lines[wpc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } } => {
            (target, parity, pred)
        },
        _ => (
            MbarTarget::StaticRegion { region_id: 0 },
            ParityOperand::Imm { val: 0 },
            Pred { id: 0 },
        ),
    };
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
        < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
        && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1 < wpc && wpc + 1
        < col_advance_pc(plan) && col_advance_pc(plan) <= plan.arrive_empty_pc
        && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
        && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == plan.kind.num_acc() && lines[wpc as int] == (
    FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } }) && (
    pred.id as int) < plan.sym_at@[wpc as int].p@.len() && mbar_target_matches(
        plan.sym_at@[wpc as int],
        target,
        plan.rl.full_region,
        8,
        0,
    ) && parity_matches(plan.sym_at@[wpc as int], parity, SymU32::RingParity) && plan.sym_at@[(wpc
        + 1) as int].r@ == plan.sym_at@[wpc as int].r@ && plan.sym_at@[(wpc + 1) as int].rd@
        == plan.sym_at@[wpc as int].rd@ && plan.sym_at@[(wpc + 1) as int].f@
        == plan.sym_at@[wpc as int].f@ && plan.sym_at@[(wpc + 1) as int].p@.len()
        == plan.sym_at@[wpc as int].p@.len() && (forall|k: int|
        0 <= k < plan.sym_at@[wpc as int].p@.len() ==> #[trigger] wait_pred_slot_ok(
            plan.sym_at@[wpc as int],
            plan.sym_at@[(wpc + 1) as int],
            pred.id,
            k,
        ))) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
    }
    let s_cur = g.k_col % stgs;
    let lap = g.k_col / stgs;
    lemma_mod_bound(g.k_col as int, stgs as int);
    lemma_slot_laps_step(g.k_col, stgs, s_cur);
    let mf = full_bar_addr(l, place, plan.rl, s_cur);
    let ect = thread_eval_ctx(l, inp, plan, g, t);
    let ivt = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    assert(g.k_col < num_iters && g.t_iter.len() == n && g.t_iter[t] == g.k_col && (
    if pre.consumer_cursor[t].dom().contains(mf) {
        pre.consumer_cursor[t][mf]
    } else {
        0nat
    }) == lap && pre.threads.len() == n && plan.sym_at@[wpc as int].agrees(
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        pre.threads[t],
        ivt,
    ) && (pred.id as int) < pre.threads[t].p.len()) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        reveal(SymRegFile::agrees);
        let _ = pre.threads[t];
    }
    lemma_mbar_target_resolves(
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        plan.sym_at@[wpc as int],
        pre.threads[t],
        ivt,
        target,
        plan.rl.full_region,
        8,
        0,
    );
    lemma_parity_resolves(
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        plan.sym_at@[wpc as int],
        pre.threads[t],
        ivt,
        parity,
        SymU32::RingParity,
    );
    let (post_spin, post_ready) = {
        reveal(pipe_phase1_ok);
        lemma_mbar_wait_full_step(
            s,
            l,
            &plan.cs,
            inp,
            place,
            lines,
            members,
            mem,
            pre,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
            t,
            target,
            parity,
            pred,
        )
    };
    lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post_spin, t);
    lemma_sym_agrees_wait_pred(
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        plan.sym_at@[wpc as int],
        plan.sym_at@[(wpc + 1) as int],
        pre.threads[t],
        ivt,
        pred,
        false,
    );
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post_spin, g)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post_spin,
            #[trigger] post_spin.threads[u],
            g,
            u,
        ) by {
            let _ = pre.threads[u];
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post_spin, g))
        by {
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
        assert(post_spin.barriers == pre.barriers) by {
            reveal(cta_step_single_thread);
        }
        assert(wait_pred_at(lines, wpc) == pred);
        assert(post_spin.threads[t].p[pred.id as int] == Some(false));
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post_spin,
            #[trigger] post_spin.threads[u],
            g,
            u,
        ) by {
            let _ = pre.threads[u];
        }
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post_spin, g, g);
    if tma_active_done(g.ta) {
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post_ready, t);
        lemma_sym_agrees_wait_pred(
            s,
            l,
            inp,
            place,
            members[t],
            ect,
            plan.sym_at@[wpc as int],
            plan.sym_at@[(wpc + 1) as int],
            pre.threads[t],
            ivt,
            pred,
            true,
        );
        assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post_ready, g))
            by {
            reveal(pipe_ghost_ok);
            let _ = pre.threads[t];
            assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
                s,
                l,
                inp,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post_ready,
                #[trigger] post_ready.threads[u],
                g,
                u,
            ) by {
                let _ = pre.threads[u];
            }
        }
        assert(post_ready.barriers.dom().contains(mf) && forall|a: int|
            a != mf ==> post_ready.barriers.get(a) == pre.barriers.get(a)) by {
            reveal(cta_step_single_thread);
            reveal(ring_bar_vis);
            assert(barrier_visible_to(post_ready, t, mf));
        }
        lemma_wait_full_post_ready_phase1(
            s,
            l,
            inp,
            place,
            lines,
            members[0],
            mem,
            plan,
            num_iters,
            pre,
            post_ready,
            g,
            t,
            pred,
        );
        lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post_ready, g, g);
    }
    (post_spin, post_ready)
}

/// Phase-1 consumer `MbarrierArrive(empty[s_prev])` at `plan.arrive_empty_pc`.
pub proof fn lemma_pipe_step_arrive_empty(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < plan.rl.num_threads as int,
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 1,
        pre.threads[t].pc == plan.arrive_empty_pc as nat,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            kernel_lines(p)[plan.arrive_empty_pc as int]->Inst_inst,
        ),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, t) ==> p2 == post)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int && u != t ==> post.threads[u] == pre.threads[u])
            &&& post.pending_loads == pre.pending_loads
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& g2 == (PipeGhost {
                rem_arrive: (g.rem_arrive - 1) as nat,
                t_arrived: g.t_arrived.update(t, true),
                ..g
            })
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let apc = plan.arrive_empty_pc;
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(plan.rl.valid(s, l, &plan.cs) && stgs >= 2) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    let target = match lines[apc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => target,
        _ => MbarTarget::StaticRegion { region_id: 0 },
    };
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < col_advance_pc(plan) && col_advance_pc(plan) < apc
        && compute_last_pc(plan) < apc && apc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == plan.kind.num_acc() && lines[apc as int] == (
    FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } }) && mbar_target_matches(
        plan.sym_at@[apc as int],
        target,
        plan.rl.empty_region,
        8,
        0,
    ) && sym_subsumes(plan.sym_at@[apc as int], plan.sym_at@[(apc + 1) as int])) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
    }
    let ect = thread_eval_ctx(l, inp, plan, g, t);
    let ivt = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    assert(0 < g.k_col <= num_iters && g.t_iter[t] == (g.k_col - 1) as nat && !g.t_arrived[t]
        && g.t_arrived.len() == n && g.rem_arrive == count_unarrived(g.t_arrived, n)
        && pre.threads.len() == n && (forall|r: int|
        0 <= r < n ==> pre.vclock[t][r] >= g.col_end_vc[r]) && tma_has_acquired(
        pre.tma_acquired[t],
        full_bar_addr(l, place, plan.rl, ((g.k_col - 1) as nat) % stgs),
        ((g.k_col - 1) as nat) / stgs,
    ) && plan.sym_at@[apc as int].agrees(s, l, inp, place, members[t], ect, pre.threads[t], ivt))
        by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
    }
    lemma_count_unarrived_bound(g.t_arrived, n, t);
    lemma_count_unarrived_set_true(g.t_arrived, n, t);
    lemma_mbar_target_resolves(
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        plan.sym_at@[apc as int],
        pre.threads[t],
        ivt,
        target,
        plan.rl.empty_region,
        8,
        0,
    );
    let post = {
        reveal(pipe_phase1_ok);
        lemma_mbar_arrive_empty_step(
            s,
            l,
            &plan.cs,
            inp,
            place,
            lines,
            members,
            mem,
            pre,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
            t,
            target,
        )
    };
    lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
    lemma_sym_agrees_with_pc(
        plan.sym_at@[apc as int],
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        pre.threads[t],
        (apc + 1) as nat,
        ivt,
    );
    lemma_sym_subsumes_agrees(
        plan.sym_at@[apc as int],
        plan.sym_at@[(apc + 1) as int],
        s,
        l,
        inp,
        place,
        members[t],
        ect,
        post.threads[t],
        ivt,
    );
    let g2 = PipeGhost {
        rem_arrive: (g.rem_arrive - 1) as nat,
        t_arrived: g.t_arrived.update(t, true),
        ..g
    };
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(thread_eval_ctx(l, inp, plan, g2, u) == thread_eval_ctx(l, inp, plan, g, u));
            assert forall|ai: int| 0 <= ai < plan.kind.num_acc() implies #[trigger] acc_elem_ok(
                plan,
                inp,
                members[0],
                g2,
                u,
                ai,
            ) by {
                assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
            }
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
        let s_prev = ((g.k_col - 1) as nat) % stgs;
        let me_prev = empty_bar_addr(l, place, plan.rl, s_prev);
        lemma_mod_bound((g.k_col - 1) as int, stgs as int);
        assert(forall|a: int| a != me_prev ==> post.barriers.get(a) == pre.barriers.get(a)) by {
            reveal(cta_step_single_thread);
        }
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            let ku = g2.t_iter[u];
            lemma_mod_bound(ku as int, stgs as int);
            let mfu = full_bar_addr(l, place, plan.rl, ku % stgs);
            lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, ku % stgs, s_prev);
            if ku == g2.k_col && thread_passed_wait_full(lines, plan, post, u) {
                reveal(ring_bar_vis);
                assert(pre.barriers.dom().contains(mfu));
                assert(mfu != me_prev && post.barriers.get(mfu) == pre.barriers.get(mfu));
                assert(post.barriers[mfu] == pre.barriers[mfu]);
            }
        }
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
    (post, g2)
}

} // verus!
