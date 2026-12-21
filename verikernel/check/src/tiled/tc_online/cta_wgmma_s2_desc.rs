//! Stage-2 descriptor arithmetic and register preservation.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Preserves `tc_hopper_s2_entry_ok` when all threads of `wg` stay in `[stage2_pc .. advance_pc)` with unchanged registers/ghost.
pub proof fn lemma_s2_entry_pc_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    lt: int,
)
    requires
        0 <= wg < ctx.geo().n_wgs as int && 0 <= lt < 128,
        post.global_ideal == pre.global_ideal,
        forall|u: int|
            128 * wg <= u < 128 * wg + 128 ==> (#[trigger] post.threads[u]).f == pre.threads[u].f
                && post.ideal_regs[u] == pre.ideal_regs[u] && ((ctx.plan.pcs.stage2_pc as nat
                <= post.threads[u].pc < ctx.plan.pcs.advance_pc as nat) == (
            ctx.plan.pcs.stage2_pc as nat <= pre.threads[u].pc < ctx.plan.pcs.advance_pc as nat)),
        tc_hopper_s2_entry_ok(ctx, pre, g, 128 * wg + lt),
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g, 128 * wg + lt),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    assert(ctx.t_wg(128 * wg + lt) == wg);
    reveal(tc_hopper_s2_entry_ok);
    let leader = 128 * wg;
    let t = leader + lt;
    let pcs = ctx.plan.pcs;
    touch(post.threads[128 * wg + lt]);
    assert forall|oi: int|
        #![trigger g.th[t].o_tile[oi]]
        0 <= oi < ctx.geo().o_reg_count() as int implies forall|v: int, si: int|
        0 <= v < 128 && 0 <= si < 32 && post.threads[leader + v].pc >= pcs.stage2_pc as nat
            && post.threads[leader + v].pc < pcs.advance_pc as nat && g.th[leader + v].iter
            == g.th[t].iter && tc_o_row(ctx, leader + v, si) == tc_o_row(ctx, t, oi) ==> {
            let mi_v = if (si % 4) < 2 {
                g.th[leader + v].o_tile[0].m_new_ideal
            } else {
                g.th[leader + v].o_tile[2].m_new_ideal
            };
            (#[trigger] g.th[leader + v].p_bf16[si]) == g.th[t].o_tile[oi].p_bf16[tc_s_col(
                ctx,
                leader + v,
                si,
            )] && mi_v == g.th[t].o_tile[oi].m_new_ideal
        } by {
        touch(g.th[t].o_tile[oi]);
        assert forall|v: int, si: int|
            0 <= v < 128 && 0 <= si < 32 && post.threads[leader + v].pc >= pcs.stage2_pc as nat
                && post.threads[leader + v].pc < pcs.advance_pc as nat && g.th[leader + v].iter
                == g.th[t].iter && tc_o_row(ctx, leader + v, si) == tc_o_row(ctx, t, oi) implies {
            let mi_v = if (si % 4) < 2 {
                g.th[leader + v].o_tile[0].m_new_ideal
            } else {
                g.th[leader + v].o_tile[2].m_new_ideal
            };
            (#[trigger] g.th[leader + v].p_bf16[si]) == g.th[t].o_tile[oi].p_bf16[tc_s_col(
                ctx,
                leader + v,
                si,
            )] && mi_v == g.th[t].o_tile[oi].m_new_ideal
        } by {
            touch(post.threads[128 * wg + v]);
            touch(g.th[leader + v].p_bf16[si]);
        }
    }
}

/// Deterministic Stage-2 `AddU64Imm` (`da_s = dvt0 + 2 * kb`) step at `stage2_pc + 2 * kb` (`kb in 1..4`).
pub proof fn lemma_hopper_s2_step_add_u64(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    kb: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads() && 1 <= kb < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        pre.threads[t].pc == (ctx.plan.pcs.stage2_pc as int + 2 * kb) as nat,
    ensures
        hopper_advance(pre, post, t, 1),
        hopper_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        tc_cta_inv(ctx, post, g),
        tc_wgmma_local_inv(ctx, post, g),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_s2_valid(ctx);
    let pc = (ctx.plan.pcs.stage2_pc as int + 2 * kb) as nat;
    let dvt0 = ctx.plan.regs.dvt0->Some_0;
    let da_s = ctx.plan.lp.da_s->Some_0;
    touch(ctx.lines()[ctx.plan.pcs.stage2_pc as int + 2 + 2 * (kb - 1)]);
    let inst = ctx.lines()[pc as int]->Inst_inst;
    assert(cta_state_shapes(pre, ctx.n_threads()) && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p) && spec_current_rd(
        pre.threads[t],
        dvt0,
    ) == Ok(encode_general_wgmma_desc(ctx.vt_base(), 16, 1024, SwizzleKind::Xor128B))) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_threads);
        touch(pre.threads[t]);
        assert(tc_th_persist_ok(ctx, pre, g, t));
    }
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
    lemma_gmma_desc_add_offset(ctx.vt_base(), 0, (2 * kb) as u64, SwizzleKind::Xor128B);
    let val = encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B);
    let post = lemma_exec_u64(hopper_step_env(ctx), pre, t, da_s, val);
    lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], ctx.plan.regs.d0, da_s, val, pc + 1);
    assert(persist_rd_ids(&ctx.plan.regs).contains(da_s.id) == false) by {
        reveal(tc_regs_disjoint);
    }
    lemma_hopper_past_bar0(ctx, pre, g, t);
    lemma_hopper_pure_preserves_cta_inv(ctx, pre, post, g, t);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] post.threads[u]).f
        == pre.threads[u].f && post.ideal_regs[u] == pre.ideal_regs[u] && ((
    ctx.plan.pcs.stage2_pc as nat <= post.threads[u].pc < ctx.plan.pcs.advance_pc as nat) == (
    ctx.plan.pcs.stage2_pc as nat <= pre.threads[u].pc < ctx.plan.pcs.advance_pc as nat)) by {
        touch(pre.threads[u]);
    }
    assert(tc_wgmma_local_inv(ctx, post, g)) by {
        reveal(tc_wgmma_local_inv);
        assert(post.wgmma_unfenced_r == pre.wgmma_unfenced_r) by {
            lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
        }
        assert(tc_hopper_global_ok(ctx, post, g)) by {
            assert(ctx.plan.lp.vt_start_pc as nat <= post.threads[t].pc
                <= ctx.plan.lp.wgmma_wait_s2_pc as nat);
        }
        assert(tc_hopper_vt_ok(ctx, post, g)) by {
            touch(pre.threads[0]);
            touch(pre.threads[t]);
        }
        assert forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(
            ctx,
            post,
            g,
            wg,
        ) by {
            assert(tc_hopper_wg_ok(ctx, pre, g, wg));
            let leader = 128 * wg;
            touch(pre.threads[leader + 0]);
            touch(post.threads[leader + 0]);
            let ns = (4 * ctx.geo().d_halves) as nat;
            let sub = tc_wg_epoch_of(ctx, g.th[leader].iter, pre.threads[leader].pc)
                % tc_wgmma_ops_per_iter(ctx.geo());
            if 2 <= sub <= ns + 1 {
                lemma_wg_other_pending_eq(ctx, pre, post, g, g, (wg, (sub - 1) as nat, false));
            } else if sub == ns + 2 {
                lemma_wg_other_pending_eq(ctx, pre, post, g, g, (wg, ns, true));
            } else if ns + 5 <= sub <= ns + 8 {
                lemma_wg_other_pending_eq(ctx, pre, post, g, g, (wg, (sub - ns - 4) as nat, false));
            } else if sub > ns + 8 {
                lemma_wg_other_pending_eq(ctx, pre, post, g, g, (wg, 4nat, true));
            }
            assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
                let u = leader + lt;
                let upc = post.threads[u].pc;
                &&& tc_wg_epoch_of(ctx, g.th[u].iter, upc) == tc_wg_epoch_of(
                    ctx,
                    g.th[leader].iter,
                    post.threads[leader].pc,
                )
                &&& (ctx.plan.pcs.stage1_pc as nat <= upc <= s1_commit_pc(ctx) as nat
                    ==> tc_s1_desc_regs_ok(ctx, post, g, u))
                &&& (ctx.plan.pcs.stage2_pc as nat <= upc < ctx.plan.pcs.advance_pc as nat ==> {
                    &&& tc_hopper_s2_entry_ok(ctx, post, g, u)
                    &&& (forall|kb2: int|
                        1 <= kb2 < 4 && upc as int == #[trigger] s2_issue_pc(ctx, kb2)
                            ==> spec_current_rd(post.threads[u], da_s) == Ok(
                            encode_general_wgmma_desc(
                                ctx.vt_base() + 32 * kb2,
                                16,
                                1024,
                                SwizzleKind::Xor128B,
                            ),
                        ))
                })
            } by {
                touch(pre.threads[leader + lt]);
                if ctx.plan.pcs.stage1_pc as nat <= post.threads[leader + lt].pc <= s1_commit_pc(
                    ctx,
                ) as nat {
                    lemma_s1_desc_regs_eq(ctx, pre, post, g, g, leader + lt);
                }
                if ctx.plan.pcs.stage2_pc as nat <= post.threads[leader + lt].pc
                    < ctx.plan.pcs.advance_pc as nat {
                    lemma_s2_entry_pc_step(ctx, pre, post, g, wg, lt);
                }
            }
        }
    }
    post
}

} // verus!
