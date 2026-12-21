//! Blackwell (`TcBackend::MmaSync`) Stage-2 `MbarrierArrive(ce)` step at
//! `arrive_ce_pc`, transitioning `gt.o_acc` via `lemma_tc_online_tile_step`
//! and releasing KV slot `cs` (`Readable -> Empty` on last thread).
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s2_arr_aux::*;
use super::cta_mma_s2_arr_smem::*;
pub use super::cta_mma_s2_arr_th::*;
use super::cta_sym_aux::*;
use super::error_p_bf16::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated `tc_mma_local_inv` preservation across `MbarrierArrive(ce)` on thread `t`.
proof fn lemma_s2_arr_local_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        0 <= t < 128 && pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            let em = ctx.empty_bar_addr(cs);
            let ep = g.slots[cs as int]->Readable_ep;
            let iter = g.slots[cs as int]->Readable_iter;
            let arrived = g.slots[cs as int]->Readable_arrived;
            let slot2 = if arrived.filter(|x: bool| !x).len() == 1 {
                TcSlotPhase::Empty { ep: ep + 1 }
            } else {
                TcSlotPhase::Readable { ep, iter, arrived: arrived.update(t, true) }
            };
            &&& g.slots[cs as int] is Readable && !arrived[t] && arrived.len() == 128
            &&& post.threads == pre.threads.update(
                t,
                spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
            )
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.global_ideal == pre.global_ideal
            &&& post.barriers == pre.barriers.insert(
                em,
                phase::change(pre.barriers[em], phase::Change::Arrive(0))->Some_0,
            )
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock.insert(
                (em, ep),
                vclock_max_two(
                    if pre.barrier_phase_vclock.dom().contains((em, ep)) {
                        pre.barrier_phase_vclock[(em, ep)]
                    } else {
                        Seq::new(128, |_: int| 0nat)
                    },
                    pre.vclock[t],
                ),
            )
            &&& g2.q_phase == g.q_phase && g2.row_scores == g.row_scores && g2.th.len() == 128
            &&& g2.th[t].iter == g.th[t].iter
            &&& (forall|u: int| 0 <= u < 128 && u != t ==> (#[trigger] g2.th[u]) == g.th[u])
            &&& g2.slots == g.slots.update(cs as int, slot2)
        }),
    ensures
        tc_mma_local_inv(ctx, post, g2),
{
    lemma_mma_ctx_facts(ctx);
    let pcs = ctx.plan.pcs;
    let geo = ctx.geo();
    let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
    let em = ctx.empty_bar_addr(cs);
    let arrived = g.slots[cs as int]->Readable_arrived;
    lemma_arrived_filter_flip(arrived, t);
    assert(phase::valid(pre.barriers[em]) && pre.barriers[em].pending == arrived.filter(
        |x: bool| !x,
    ).len() && pre.barriers[em].debt == 0) by {
        reveal(tc_inv_barriers);
        assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
    }
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    assert(mma_global_inv(ctx, post, g2)) by {
        reveal(mma_global_inv);
        assert(pcs.loop_hdr_pc as nat <= pre.threads[t].pc && pre.threads[t].pc
            <= pcs.epi_bar0_pc as nat);
        assert(pre.threads[t].pc > pcs.bar0_pc as nat);
        assert(g.q_phase is Ready && pre.threads[0].pc > (pcs.bar0_pc - 2) as nat);
        assert(post.threads[0].pc > (pcs.bar0_pc - 2) as nat);
        let key = (em, g.slots[cs as int]->Readable_ep);
        assert forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) implies post.barrier_phase_vclock[k].len()
            == 128 by {
            if k == key {
                assert(pre.barrier_phase_vclock.dom().contains(key)
                    ==> pre.barrier_phase_vclock[key].len() == 128);
                assert(pre.vclock[t].len() == 128);
            } else {
                assert(pre.barrier_phase_vclock.dom().contains(k));
            }
        }
        assert forall|si: nat|
            si < geo.stages && (#[trigger] g2.slots[si as int]) is Readable implies {
            let esi = ctx.empty_bar_addr(si);
            post.barriers.dom().contains(esi) && post.barriers[esi].observed
        } by {
            assert(g.slots[si as int] is Readable);
            if si == cs {
                assert(arrived.filter(|x: bool| !x).len() > 1);
                assert(post.barriers[em].observed);
            }
        }
        assert forall|gw: int, lane: int| 0 <= gw < 4 && 0 <= lane < 32 implies mma_effective_iter(
            pcs,
            g2.th[32 * gw + lane].iter,
            (#[trigger] post.threads[32 * gw + lane]).pc,
        ) == mma_effective_iter(pcs, g2.th[32 * gw].iter, post.threads[32 * gw].pc) by {
            assert(pre.threads[32 * gw + lane].pc < ctx.lines().len());
            assert(pre.threads[32 * gw].pc < ctx.lines().len());
        }
    }
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] post.threads[u]).pc;
        &&& (pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
            ctx,
            post,
            g2,
            u,
        ))
        &&& (pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
            ctx,
            post,
            g2,
            u,
        ))
    } by {
        assert(pre.threads[u].pc < ctx.lines().len());
        if u != t {
            let pcu = post.threads[u].pc;
            if pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat {
                assert(mma_th_s1_inv(ctx, pre, g, u));
                lemma_mma_th_s1_inv_frame(ctx, pre, post, g, g2, u);
            }
            if pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat {
                assert(mma_th_s2_inv(ctx, pre, g, u));
                let csu = tc_c_slot(geo.stages as nat, g2.th[u].iter);
                assert(match g.slots[csu as int] {
                    TcSlotPhase::Readable { iter: sit, arrived: arr_u, .. } => sit == g.th[u].iter
                        && !arr_u[u],
                    _ => false,
                }) by {
                    reveal(mma_th_s2_inv);
                    reveal(mma_s2_entry_ok);
                }
                if csu == cs {
                    assert(arrived.filter(|x: bool| !x).len() != 1);
                }
                assert(match g2.slots[csu as int] {
                    TcSlotPhase::Readable { iter: sit, arrived: arr_u, .. } => sit == g2.th[u].iter
                        && !arr_u[u],
                    _ => false,
                });
                assert forall|k: int| 0 <= k < 4 implies {
                    (pcs.stage2_pc as nat <= (#[trigger] post.threads[4 * (u / 4) + k]).pc
                        && post.threads[4 * (u / 4) + k].pc <= pcs.arrive_ce_pc as nat && g2.th[4
                        * (u / 4) + k].iter == g2.th[u].iter) ==> g2.th[4 * (u / 4)
                        + k].o_tile[0].p_bf16 == g2.th[u].o_tile[0].p_bf16 && g2.th[4 * (u / 4)
                        + k].o_tile[2].p_bf16 == g2.th[u].o_tile[2].p_bf16 && g2.th[4 * (u / 4)
                        + k].o_tile[0].m_new_ideal == g2.th[u].o_tile[0].m_new_ideal && g2.th[4 * (u
                        / 4) + k].o_tile[2].m_new_ideal == g2.th[u].o_tile[2].m_new_ideal
                } by {
                    reveal(mma_th_s2_inv);
                    reveal(mma_s2_entry_ok);
                    let peer = 4 * (u / 4) + k;
                    assert(pre.threads[peer].pc < ctx.lines().len());
                    if peer == t {
                        assert(post.threads[t].pc == pcs.advance_pc as nat);
                    }
                }
                lemma_mma_th_s2_inv_frame(ctx, pre, post, g, g2, u);
            }
        }
    }
}

/// Execute Stage-2 `MbarrierArrive(ce)` on thread `t` at `arrive_ce_pc -> advance_pc`.
#[verifier::rlimit(60)]
pub proof fn lemma_mma_s2_arrive_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res:
    (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
    ensures
        tc_product(ctx, g, res.1, (t, 1), true),
        res.1.vt == g.vt && tc_arrival(ctx, g, res.1, t),
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p2: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc)
            &&& tc_cta_inv(ctx, post, g2)
            &&& tc_mma_local_inv(ctx, post, g2)
        }),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_mma_ctx_facts(ctx);
    let geo = ctx.geo();
    let o_len = geo.o_reg_count() as int;
    let pc = pre.threads[t].pc;
    lemma_mma_s2_inst(ctx, pc as int);
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128
        && g.slots.len() == geo.stages as nat && g.th[t].iter <= ctx.num_iters()) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
        assert(pre.threads[t].pc == pc);
    }
    let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
    let em = ctx.empty_bar_addr(cs);
    assert(spec_current_r(pre.threads[t], ctx.plan.lp.lsc@[15]) == Ok(em)
        && g.slots[cs as int] is Readable && g.slots[cs as int]->Readable_iter == g.th[t].iter
        && !g.slots[cs as int]->Readable_arrived[t]) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat);
        assert(tc_th_loop_ok(ctx, pre, g, t));
        reveal(tc_mma_local_inv);
        reveal(mma_th_s2_inv);
        reveal(mma_s2_entry_ok);
    }
    let ep = g.slots[cs as int]->Readable_ep;
    let iter = g.slots[cs as int]->Readable_iter;
    let arrived = g.slots[cs as int]->Readable_arrived;
    assert(pre.barriers.dom().contains(em) && pre.barriers[em].observed) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(g.slots[cs as int] is Readable);
    }
    assert(arrived.len() == 128 && barrier_visible_to(pre, t, em) && phase::valid(pre.barriers[em])
        && pre.barriers[em].generation == ep && pre.barriers[em].pending > 0
        && pre.barriers[em].debt == 0) by {
        reveal(tc_inv_barriers);
        assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
        assert(g.th[t].iter <= ctx.num_iters());
        lemma_arrived_filter_flip(arrived, t);
    }
    assert(em % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), em, 8)) by {
        assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
        assert(em == ctx.empty_bar_addr(0) + 8 * (cs as int));
    }
    let post = lemma_exec_mbar_arrive(tc_step_env(ctx), pre, t, ctx.plan.lp.lsc@[15], em);
    let gt = g.th[t];
    let gt2 = TcThreadGhost {
        o_acc: Seq::new(
            o_len as nat,
            |oi: int|
                {
                    let row = tc_o_row(ctx, t, oi);
                    let col = tc_o_col(ctx, t, oi);
                    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
                    mma_next_acc(rv, gt.o_acc[oi], gt.o_tile[oi])
                },
        ),
        ..gt
    };
    lemma_arrived_filter_flip(arrived, t);
    let slot2 = if arrived.filter(|x: bool| !x).len() == 1 {
        TcSlotPhase::Empty { ep: ep + 1 }
    } else {
        TcSlotPhase::Readable { ep, iter, arrived: arrived.update(t, true) }
    };
    let g2 = TcCtaGhost { th: g.th.update(t, gt2), slots: g.slots.update(cs as int, slot2), ..g };
    lemma_s2_arr_barriers_ok(ctx, pre, post, g, g2, t);
    lemma_s2_arr_smem_ok(ctx, pre, post, g, g2, t);
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        assert(pre.vclock[t].len() == 128);
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.threads[u]).pc
            < ctx.lines().len() && g2.th[u].o_acc.len() == geo.o_reg_count() && post.vclock[u].len()
            == 128 by {
            assert(pre.threads[u].pc < ctx.lines().len() && pre.vclock[u].len() == 128);
        }
    }
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert(g.q_phase is Ready) by {
            reveal(tc_mma_local_inv);
            reveal(mma_global_inv);
            assert(ctx.plan.pcs.loop_hdr_pc <= pc <= ctx.plan.pcs.epi_bar0_pc);
        }
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
        assert(post.pending_stores.len() == 0);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
    }
    assert(tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_events);
    }
    lemma_s2_arr_threads_ok(ctx, pre, post, g, g2, t);
    lemma_s2_arr_local_ok(ctx, pre, post, g, g2, t);
    (post, g2)
}

} // verus!
