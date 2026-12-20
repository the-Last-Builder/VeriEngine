//! Blackwell Stage-2 arrival per-thread accumulator and thread-invariant helpers.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s2_arr_aux::*;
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

/// Helper: construct next `TcOnlineAccState` after completing `tile`.
pub open spec fn mma_next_acc(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
) -> TcOnlineAccState {
    TcOnlineAccState {
        t: acc.t + 1,
        k_done: tile.hi,
        m_word: tile.m_new,
        m_ideal: tile.m_new_ideal,
        num_word: tile.num_words.last() as int,
        mass_word: tile.mass_next,
        mass_ge_one: (acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(
            tile.m_new,
        )) || exists|j: int|
            tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
                rv.base.scores[j],
            ) == Storage::F32.decode(tile.m_new),
    }
}

/// Isolated single-thread `tc_th_persist_ok && tc_th_loop_ok` for arriving thread `t`.
pub proof fn lemma_s2_arr_t_ok(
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
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        0 <= t < 128 && pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        ({
            let o_len = ctx.geo().o_reg_count() as int;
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
            &&& post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)
            &&& post.ideal_regs[t] == pre.ideal_regs[t] && post.global_ideal == pre.global_ideal
            &&& g2.th[t] == gt2 && g2.row_scores == g.row_scores
        }),
    ensures
        tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t),
{
    lemma_cta_ctx_coords(ctx);
    lemma_mma_ctx_facts(ctx);
    let o_len = ctx.geo().o_reg_count() as int;
    let gt = g.th[t];
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert(mma_th_s2_inv(ctx, pre, g, t)) by {
        reveal(tc_mma_local_inv);
        assert(pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat);
    }
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    assert(pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat);
    assert forall|oi: int| 0 <= oi < o_len implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g2.row_scores[row - ctx.q_cta_row0()]);
        let acc2 = #[trigger] g2.th[t].o_acc[oi];
        let m_r = if (oi % 4) < 2 {
            ctx.plan.regs.m0
        } else {
            ctx.plan.regs.m1
        };
        let l_r = if (oi % 4) < 2 {
            ctx.plan.regs.l0
        } else {
            ctx.plan.regs.l1
        };
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        let fold = rv.samples().fold(0, acc2.k_done, acc2.m_ideal);
        &&& acc2.t == (gt.iter + 1) as int && acc2.k_done == ((gt.iter + 1) * 32) as int
        &&& (row < ((gt.iter + 1) * 32) as int ==> acc2.mass_ge_one)
        &&& tc_online_acc_inv(rv, acc2)
        &&& spec_current_f(post.threads[t], m_r) == Ok(acc2.m_word)
        &&& spec_current_f(post.threads[t], l_r) == Ok(acc2.mass_word)
        &&& spec_current_f(post.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(acc2.num_word)
        &&& ideal_reg(post.threads[t], iv, m_r) == Some(acc2.m_ideal)
        &&& ideal_reg(post.threads[t], iv, l_r) == Some(fold.mass)
        &&& ideal_reg(post.threads[t], iv, ctx.plan.regs.o_regs@[oi]) == Some(fold.numerator)
    } by {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let r_loc = row - ctx.q_cta_row0();
        assert(g.row_scores[r_loc].len() == ctx.kv_limit());
        assert(gt.o_acc[oi].t == gt.iter as int && gt.o_tile[oi].lo == (gt.iter * 32) as int);
        lemma_tc_row_vecs_valid(ctx, g.row_scores, r_loc, col);
        let rv = ctx.row_vecs(row, col, g.row_scores[r_loc]);
        lemma_tc_online_tile_step(rv, gt.o_acc[oi], gt.o_tile[oi]);
        reveal(tc_bf16_tile_valid);
    }
}

/// Isolated `tc_inv_threads` preservation across `MbarrierArrive(ce)` on thread `t`.
pub proof fn lemma_s2_arr_threads_ok(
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
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        0 <= t < 128 && pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        ({
            let geo = ctx.geo();
            let o_len = geo.o_reg_count() as int;
            let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
            let ep = g.slots[cs as int]->Readable_ep;
            let iter = g.slots[cs as int]->Readable_iter;
            let arrived = g.slots[cs as int]->Readable_arrived;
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
            &&& g2 == (TcCtaGhost {
                th: g.th.update(t, gt2),
                slots: g.slots.update(cs as int, slot2),
                ..g
            })
        }),
    ensures
        tc_inv_threads(ctx, post, g2),
{
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_mma_ctx_facts(ctx);
    let pcs = ctx.plan.pcs;
    let geo = ctx.geo();
    let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
    let arrived = g.slots[cs as int]->Readable_arrived;
    lemma_arrived_filter_flip(arrived, t);
    reveal(tc_inv_shapes);
    assert(post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1));
    lemma_s2_arr_t_ok(ctx, pre, post, g, g2, t);
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] post.threads[u]).pc;
        if pcu < pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if pcu < pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        if u != t {
            assert(pre.threads[u].pc == post.threads[u].pc);
            let pcu = post.threads[u].pc;
            let csu = tc_c_slot(geo.stages as nat, g2.th[u].iter);
            if csu == cs && pcs.stage1_pc as nat <= pcu && pcu < pcs.arrive_ce_pc as nat {
                assert(!arrived[u] && g.slots[cs as int]->Readable_iter == g.th[u].iter) by {
                    reveal(tc_th_loop_ok);
                }
                assert(arrived.filter(|x: bool| !x).len() != 1);
            }
            lemma_tc_th_unchanged(ctx, pre, post, g, g2, u);
        }
    }
}

} // verus!
