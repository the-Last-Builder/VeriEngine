//! Register values and warpgroup invariants after Stage-1 retirement.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_wg_util::*;
use super::error_s1::*;
use super::plan_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_s1_wait_shapes(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_hopper_s1_pending_ok(ctx, pre, g, wg, (4 * ctx.geo().d_halves) as nat, true),
        g.th[128 * wg].iter < ctx.num_iters(),
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap && post.global_ideal
            == pre.global_ideal && post.packed_regs == pre.packed_regs,
        forall|u: int|
            0 <= u < ctx.n_threads() && !(128 * wg <= u < 128 * wg + 128) ==> (
            #[trigger] post.threads[u]) == pre.threads[u] && post.ideal_regs[u]
                == pre.ideal_regs[u],
        forall|lt: int|
            0 <= lt < 128 ==> {
                let u = 128 * wg + lt;
                let pw = wg_pending(pre.pending_wgmmas, wg as nat).last();
                let ds = regf32_seq_set(ctx.plan.lp.s_regs@);
                &&& (#[trigger] pre.threads[128 * wg + lt]).pc
                    == ctx.plan.lp.wgmma_wait_s1_pc as nat
                &&& g.th[u].iter == g.th[128 * wg].iter
                &&& pw.result_words[lt].dom() == ds && pw.result_ideals[lt].dom() == ds
                &&& post.threads[u] == spec_with_pc(
                    apply_one_wgmma_thread(pre.threads[u], pw.result_words[lt], ds),
                    ctx.plan.pcs.arrive_ce_pc as nat,
                )
                &&& post.ideal_regs[u] == apply_one_wgmma_ideals(
                    pre.ideal_regs[u],
                    pw.result_ideals[lt],
                    ds,
                )
            },
    ensures
        tc_inv_shapes(ctx, post, g),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let leader = 128 * wg;
    let n_s = (4 * geo.d_halves) as nat;
    let d_set = regf32_seq_set(ctx.plan.lp.s_regs@);
    let iter = g.th[leader].iter;
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[(n_s - 1) as int]);
    assert(wgp.last() == wgp[(n_s - 1) as int]);
    assert(tc_inv_shapes(ctx, post, g)) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            let gt = g.th[t];
            &&& th.pc < ctx.lines().len() && spec_state_well_formed(th)
                && spec_state_reg_counts_match(th, &ctx.p)
            &&& gt.iter <= ctx.num_iters()
            &&& gt.slot_laps.len() == ctx.geo().stages as nat && gt.empty_laps.len()
                == ctx.geo().stages as nat
            &&& gt.s1_dots.len() == ctx.geo().s_reg_count() && gt.s_scaled.len()
                == ctx.geo().s_reg_count()
            &&& gt.p_f32.len() == ctx.geo().s_reg_count() && gt.p_bf16.len()
                == ctx.geo().s_reg_count()
            &&& gt.o_acc.len() == ctx.geo().o_reg_count() && gt.o_tile.len()
                == ctx.geo().o_reg_count()
            &&& gt.o_norm_f32.len() == ctx.geo().o_reg_count() && gt.o_out_bf16.len()
                == ctx.geo().o_reg_count()
            &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& post.block_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Block,
            )
            &&& post.warp_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warp,
            )
            &&& post.wg_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warpgroup,
            )
            &&& (t > 0 ==> th.mem == ctx.mem)
            &&& (t == 0 && (forall|ti: int|
                0 <= ti < (geo.n_wgs * geo.d_halves) as int ==> !#[trigger] g.epi.store_retired[ti])
                ==> th.mem == ctx.mem)
        } by {
            touch(pre.threads[t]);
            if leader <= t < leader + 128 {
                let lt = t - leader;
                touch(pre.threads[leader + lt]);
                assert forall|id: int|
                    0 <= id
                        < post.threads[t].f.len() implies match #[trigger] post.threads[t].f[id] {
                    Some(val) => 0 <= val < 4294967296,
                    None => true,
                } by {
                    if d_set.contains(id as u32) {
                        let si = lemma_regf32_seq_set_in(ctx.plan.lp.s_regs@, id as u32);
                        touch(g.th[leader + lt].s1_dots[si]);
                    }
                }
            }
        }
    }
}

proof fn lemma_s1_wait_scores(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    lt: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_hopper_s1_pending_ok(ctx, pre, g, wg, (4 * ctx.geo().d_halves) as nat, true),
        g.th[128 * wg].iter < ctx.num_iters(),
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap && post.global_ideal
            == pre.global_ideal && post.packed_regs == pre.packed_regs,
        forall|u: int|
            0 <= u < ctx.n_threads() && !(128 * wg <= u < 128 * wg + 128) ==> (
            #[trigger] post.threads[u]) == pre.threads[u] && post.ideal_regs[u]
                == pre.ideal_regs[u],
        forall|lt: int|
            0 <= lt < 128 ==> {
                let u = 128 * wg + lt;
                let pw = wg_pending(pre.pending_wgmmas, wg as nat).last();
                let ds = regf32_seq_set(ctx.plan.lp.s_regs@);
                &&& (#[trigger] pre.threads[128 * wg + lt]).pc
                    == ctx.plan.lp.wgmma_wait_s1_pc as nat
                &&& g.th[u].iter == g.th[128 * wg].iter
                &&& pw.result_words[lt].dom() == ds && pw.result_ideals[lt].dom() == ds
                &&& post.threads[u] == spec_with_pc(
                    apply_one_wgmma_thread(pre.threads[u], pw.result_words[lt], ds),
                    ctx.plan.pcs.arrive_ce_pc as nat,
                )
                &&& post.ideal_regs[u] == apply_one_wgmma_ideals(
                    pre.ideal_regs[u],
                    pw.result_ideals[lt],
                    ds,
                )
            },
        0 <= lt < 128,
    ensures
        ({
            let t = 128 * wg + lt;
            let n_s = (4 * ctx.geo().d_halves) as nat;
            forall|si: int|
                0 <= si < 32 ==> {
                    let row = tc_o_row(ctx, t, si);
                    let j = (g.th[t].iter as int) * 64 + tc_s_col(ctx, t, si);
                    let ch = #[trigger] g.th[t].s1_dots[si];
                    let sr = ctx.plan.lp.s_regs@[si];
                    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                    spec_current_f(post.threads[t], sr) == Ok(ch.words[n_s as int] as int)
                        && ideal_reg(post.threads[t], iv, sr) == Some(
                        Cut::point(ctx.row_dot(row, j)),
                    )
                }
        }),
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let geo = ctx.geo();
    let leader = 128 * wg;
    let t = leader + lt;
    let iter = g.th[leader].iter;
    let n_s = (4 * geo.d_halves) as nat;
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(pre.threads[leader + lt]);
    touch(wgp[(n_s - 1) as int]);
    assert(wgp.last() == wgp[(n_s - 1) as int]);
    assert forall|si: int| 0 <= si < 32 implies {
        let row = tc_o_row(ctx, t, si);
        let j = (g.th[t].iter as int) * 64 + tc_s_col(ctx, t, si);
        let ch = #[trigger] g.th[t].s1_dots[si];
        let sr = ctx.plan.lp.s_regs@[si];
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        spec_current_f(post.threads[t], sr) == Ok(ch.words[n_s as int] as int) && ideal_reg(
            post.threads[t],
            iv,
            sr,
        ) == Some(Cut::point(ctx.row_dot(row, j)))
    } by {
        let sr = ctx.plan.lp.s_regs@[si];
        let row = tc_o_row(ctx, t, si);
        let j = (iter as int) * 64 + tc_s_col(ctx, t, si);
        let ch = g.th[t].s1_dots[si];
        touch(g.th[leader + lt].s1_dots[si]);
        lemma_regf32_seq_set_contains(ctx.plan.lp.s_regs@, si);
        assert(0 <= row < ctx.sp().seq_len as int && 0 <= j < ctx.sp().seq_len as int) by {
            lemma_cta_ctx_coords(ctx);
            assert(0 <= ctx.t_row0(t) && ctx.t_row1(t) < ctx.sp().seq_len as int && j
                < ctx.kv_limit());
        }
        assert(ch.q.len() >= geo.feat_dim && ch.k.len() >= geo.feat_dim) by {
            reveal(s1_chain_valid);
        }
        assert(sr.id < pre.threads[t].f.len()) by {
            reveal(tc_inv_shapes);
            touch(pre.threads[t]);
        }
        assert(spec_current_f(post.threads[t], sr) == Ok(ch.words[n_s as int] as int));
        touch(wgp[(n_s - 1) as int].result_ideals[lt][sr.id]);
        lemma_s1_dot_chain(ctx.l.target_arch, geo.feat_dim, ch, n_s);
        lemma_hopper_sum_cuts_eq_row_dot(ctx, row, j, ch.q, ch.k, geo.feat_dim as nat);
    }
}

pub(super) proof fn lemma_s1_wait_threads(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_hopper_s1_pending_ok(ctx, pre, g, wg, (4 * ctx.geo().d_halves) as nat, true),
        g.th[128 * wg].iter < ctx.num_iters(),
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap && post.global_ideal
            == pre.global_ideal && post.packed_regs == pre.packed_regs,
        forall|u: int|
            0 <= u < ctx.n_threads() && !(128 * wg <= u < 128 * wg + 128) ==> (
            #[trigger] post.threads[u]) == pre.threads[u] && post.ideal_regs[u]
                == pre.ideal_regs[u],
        forall|lt: int|
            0 <= lt < 128 ==> {
                let u = 128 * wg + lt;
                let pw = wg_pending(pre.pending_wgmmas, wg as nat).last();
                let ds = regf32_seq_set(ctx.plan.lp.s_regs@);
                &&& (#[trigger] pre.threads[128 * wg + lt]).pc
                    == ctx.plan.lp.wgmma_wait_s1_pc as nat
                &&& g.th[u].iter == g.th[128 * wg].iter
                &&& pw.result_words[lt].dom() == ds && pw.result_ideals[lt].dom() == ds
                &&& post.threads[u] == spec_with_pc(
                    apply_one_wgmma_thread(pre.threads[u], pw.result_words[lt], ds),
                    ctx.plan.pcs.arrive_ce_pc as nat,
                )
                &&& post.ideal_regs[u] == apply_one_wgmma_ideals(
                    pre.ideal_regs[u],
                    pw.result_ideals[lt],
                    ds,
                )
            },
        tc_inv_threads(ctx, pre, g),
    ensures
        tc_inv_threads(ctx, post, g),
{
    hide(tc_th_prologue_ok);
    hide(tc_th_epi_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let leader = 128 * wg;
    let n_s = (4 * geo.d_halves) as nat;
    let d_set = regf32_seq_set(ctx.plan.lp.s_regs@);
    let iter = g.th[leader].iter;
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[(n_s - 1) as int]);
    assert(wgp.last() == wgp[(n_s - 1) as int]);
    assert(tc_inv_threads(ctx, post, g)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < n implies {
            let upc = (#[trigger] post.threads[t]).pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g, t)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g, t) && tc_th_loop_ok(ctx, post, g, t)
            } else {
                tc_th_persist_ok(ctx, post, g, t) && tc_th_epi_ok(ctx, post, g, t)
            }
        } by {
            touch(pre.threads[t]);
            if leader <= t < leader + 128 {
                let lt = t - leader;
                touch(pre.threads[leader + lt]);
                assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
                assert forall|id: u32|
                    (id == ctx.plan.regs.m0.id || id == ctx.plan.regs.m1.id || id
                        == ctx.plan.regs.l0.id || id == ctx.plan.regs.l1.id || exists|oi: int|
                        0 <= oi < geo.o_reg_count() as int && id == (
                        #[trigger] ctx.plan.regs.o_regs@[oi]).id) implies !d_set.contains(id) by {
                    reveal(tc_regs_disjoint);
                    if d_set.contains(id) {
                        let si = lemma_regf32_seq_set_in(ctx.plan.lp.s_regs@, id);
                        touch(ctx.plan.lp.s_regs@[si]);
                    }
                }
                lemma_s1_wait_scores(ctx, pre, post, g, wg, lt);
            } else {
                lemma_hopper_th_unchanged(ctx, pre, post, g, g, t);
            }
        }
    }
}

pub(super) proof fn lemma_s1_wait_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s1_pc as nat,
        hopper_wg_env(ctx).step_wg(pre, post, wg, ctx.plan.lp.wgmma_wait_s1_pc as nat),
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] post.threads[u]).pc == (if 128 * wg <= u < 128
                * wg + 128 {
                ctx.plan.pcs.arrive_ce_pc as nat
            } else {
                pre.threads[u].pc
            }),
        forall|u: int|
            0 <= u < ctx.n_threads() && !(128 * wg <= u < 128 * wg + 128) ==> (
            #[trigger] post.threads[u]) == pre.threads[u] && post.ideal_regs[u]
                == pre.ideal_regs[u],
        tc_inv_shapes(ctx, post, g),
        wg_pending(post.pending_wgmmas, wg as nat).len() == 0,
    ensures
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_vt_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.wgmma_wait_s1_pc as nat;
    let leader = 128 * wg;
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    lemma_wg_same_iter(ctx, pre, g, wg, pc);
    assert(cta_state_shapes(pre, n)) by {
        reveal(tc_inv_shapes);
    }
    let p = lemma_wg_step_wait0(hopper_wg_env(ctx), pre, wg, pc);
    assert(p == post);
    let cutoff = pre.next_wgmma_group[wg];
    let d_set = regf32_seq_set(ctx.plan.lp.s_regs@);
    touch(pre.threads[leader + 0]);
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    assert(tc_wgmma_local_inv(ctx, post, g)) by {
        reveal(tc_wgmma_local_inv);
        assert(tc_hopper_global_ok(ctx, post, g)) by {
            assert(g.q_phase is Ready) by {
                reveal(tc_inv_threads);
                assert(tc_th_persist_ok(ctx, pre, g, leader));
            }
            touch(post.vclock[leader + 0]);
            assert(post.threads[leader].pc == ctx.plan.pcs.arrive_ce_pc as nat);
            assert forall|a: int, r: nat| #[trigger]
                post.smem_last_reads.dom().contains(a)
                    && #[trigger] post.smem_last_reads[a].dom().contains(r) implies (r as int) < n
                && post.smem_last_reads[a][r] <= post.vclock[r as int][r as int] by {
                if r != leader as nat {
                    assert(pre.smem_last_reads.dom().contains(a)
                        && pre.smem_last_reads[a].dom().contains(r));
                }
            }
        }
        assert(tc_hopper_vt_ok(ctx, post, g)) by {
            touch(pre.threads[0]);
            assert forall|u: int| 0 <= u < n implies {
                let p = (#[trigger] post.threads[u]).pc;
                &&& (p > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[u].pc
                    > ctx.plan.lp.vt_bar_post_pc as nat)
                &&& (p < ctx.plan.pcs.loop_exit_pc as nat) == (pre.threads[u].pc
                    < ctx.plan.pcs.loop_exit_pc as nat)
                &&& (p >= ctx.plan.lp.vt_start_pc as nat) == (pre.threads[u].pc
                    >= ctx.plan.lp.vt_start_pc as nat)
            } by {
                if leader <= u < leader + 128 {
                    touch(pre.threads[leader + (u - leader)]);
                }
            }
            touch(pre.threads[leader + 0]);
        }
        assert forall|wg2: int| 0 <= wg2 < geo.n_wgs as int implies #[trigger] tc_hopper_wg_ok(
            ctx,
            post,
            g,
            wg2,
        ) by {
            lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg2 as nat);
            if wg2 == wg {
                assert(tc_hopper_wg_ok(ctx, pre, g, wg));
                touch(pre.threads[leader + 0]);
                touch(post.threads[leader + 0]);
                let sub1 = tc_wg_sub_epoch(ctx, pc + 1);
                assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                    by (nonlinear_arith);
                lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
                lemma_small_mod(sub1, wgc);
                assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
                    let t = leader + lt;
                    tc_wg_epoch_of(ctx, g.th[t].iter, post.threads[t].pc) == tc_wg_epoch_of(
                        ctx,
                        iter,
                        pc + 1,
                    ) && match g.slots[cs as int] {
                        TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g.th[t].iter
                            && !arrived[t],
                        _ => false,
                    }
                } by {
                    reveal(tc_inv_threads);
                    touch(pre.threads[leader + lt]);
                    assert(tc_th_loop_ok(ctx, pre, g, leader + lt));
                }
            } else {
                assert forall|lt: int| 0 <= lt < 128 implies {
                    (#[trigger] post.threads[128 * wg2 + lt]) == pre.threads[128 * wg2 + lt]
                        && post.ideal_regs[128 * wg2 + lt] == pre.ideal_regs[128 * wg2 + lt]
                } by {
                    let u = 128 * wg2 + lt;
                    assert(0 <= u < n && !(leader <= u < leader + 128));
                }
                lemma_hopper_wg_other_preserved(ctx, pre, post, g, g, wg2);
            }
        }
    }
}

} // verus!
