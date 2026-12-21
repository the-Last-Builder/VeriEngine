//! Preservation of other warpgroups during descriptor construction.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::plan_types::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Preserve `tc_hopper_global_ok` & `tc_hopper_vt_ok` across any Stage-1 descriptor step.
pub(super) proof fn lemma_s1_desc_global_vt(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g),
        cta_nonbranch_frame(pre, post, t),
        tc_hopper_global_ok(ctx, pre, g),
        tc_hopper_vt_ok(ctx, pre, g),
        hopper_s1_desc_pc(ctx, pre.threads[t].pc),
        post.threads[t].pc == pre.threads[t].pc + 1,
    ensures
        tc_hopper_global_ok(ctx, post, g),
        tc_hopper_vt_ok(ctx, post, g),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let pcs = ctx.plan.pcs;
    assert(tc_hopper_global_ok(ctx, post, g)) by {
        assert forall|u: int| 0 <= u < n implies ((#[trigger] post.threads[u]).pc
            < pcs.loop_exit_pc as nat) == (pre.threads[u].pc < pcs.loop_exit_pc as nat) by {
            touch(pre.threads[u]);
        }
        if geo.n_wgs == 1 && !(exists|u: int|
            0 <= u < n && lp.vt_start_pc as nat <= (#[trigger] post.threads[u]).pc
                <= lp.wgmma_wait_s2_pc as nat) {
            assert(!(exists|u: int|
                0 <= u < n && lp.vt_start_pc as nat <= (#[trigger] pre.threads[u]).pc
                    <= lp.wgmma_wait_s2_pc as nat)) by {
                assert forall|u: int| 0 <= u < n implies !(lp.vt_start_pc as nat <= (
                #[trigger] pre.threads[u]).pc <= lp.wgmma_wait_s2_pc as nat) by {
                    touch(post.threads[u]);
                }
            }
            assert forall|u: int, a: int|
                0 <= u < n && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int)
                    * 128 implies #[trigger] smem_byte_writable(
                post.vclock[u],
                post.tma_acquired[u],
                post,
                a,
                false,
            ) by {
                assert(smem_byte_writable(pre.vclock[u], pre.tma_acquired[u], pre, a, false));
            }
        }
    }
    assert(tc_hopper_vt_ok(ctx, post, g)) by {
        touch((pre.threads[0], post.threads[0]));
        assert forall|u: int| 0 <= u < n implies (lp.vt_start_pc as nat <= (
        #[trigger] post.threads[u]).pc <= lp.vt_bar_post_pc as nat) == (lp.vt_start_pc as nat
            <= pre.threads[u].pc <= lp.vt_bar_post_pc as nat) && ((lp.vt_bar_post_pc as nat)
            < post.threads[u].pc < pcs.loop_exit_pc as nat) == ((lp.vt_bar_post_pc as nat)
            < pre.threads[u].pc < pcs.loop_exit_pc as nat) by {
            touch(pre.threads[u]);
        }
    }
}

/// Preserve `tc_hopper_wg_ok(..., wg)` across any Stage-1 descriptor step on thread `t`.
pub(super) proof fn lemma_s1_desc_wg_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads() && 0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        cta_nonbranch_frame(pre, post, t),
        tc_hopper_wg_ok(ctx, pre, g, wg),
        hopper_s1_desc_pc(ctx, pre.threads[t].pc),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        wg != t / 128 ==> post.wgmma_unfenced_r[wg] == pre.wgmma_unfenced_r[wg],
        wg == t / 128 ==> tc_s1_desc_regs_ok(ctx, post, g, t),
    ensures
        tc_hopper_wg_ok(ctx, post, g, wg),
{
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_s1_desc_regs_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let pcs = ctx.plan.pcs;
    let leader = 128 * wg;
    touch(pre.threads[leader + 0]);
    touch(post.threads[leader + 0]);
    assert(tc_wg_epoch_of(ctx, g.th[leader].iter, post.threads[leader].pc) == tc_wg_epoch_of(
        ctx,
        g.th[leader].iter,
        pre.threads[leader].pc,
    ));
    assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
        let u = leader + lt;
        let pc = post.threads[u].pc;
        &&& tc_wg_epoch_of(ctx, g.th[u].iter, pc) == tc_wg_epoch_of(
            ctx,
            g.th[leader].iter,
            post.threads[leader].pc,
        )
        &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(
            ctx,
            post,
            g,
            u,
        ))
        &&& (pc == pcs.arrive_ce_pc as nat ==> {
            let cs = tc_c_slot(geo.stages as nat, g.th[u].iter);
            match g.slots[cs as int] {
                TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g.th[u].iter
                    && !arrived[u],
                _ => false,
            }
        })
        &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
            &&& tc_hopper_s2_entry_ok(ctx, post, g, u)
            &&& (forall|kb: int|
                1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==> spec_current_rd(
                    post.threads[u],
                    lp.da_s->Some_0,
                ) == Ok(
                    encode_general_wgmma_desc(
                        ctx.vt_base() + 32 * kb,
                        16,
                        1024,
                        SwizzleKind::Xor128B,
                    ),
                ))
        })
    } by {
        let u = leader + lt;
        touch(pre.threads[leader + lt]);
        if u != t {
            if pcs.stage1_pc as nat <= post.threads[u].pc <= s1_commit_pc(ctx) as nat {
                lemma_s1_desc_regs_eq(ctx, pre, post, g, g, u);
            }
            if pcs.stage2_pc as nat <= post.threads[u].pc < pcs.advance_pc as nat {
                assert(wg != t / 128) by {
                    if wg == t / 128 {
                        touch(pre.threads[leader + (t - leader)]);
                        let wgc = tc_wgmma_ops_per_iter(geo);
                        assert(tc_wg_epoch_of(ctx, g.th[t].iter, pre.threads[t].pc)
                            == tc_wg_epoch_of(ctx, g.th[u].iter, pre.threads[u].pc));
                        assert(tc_wg_sub_epoch(ctx, pre.threads[t].pc) <= (4 * geo.d_halves
                            + 1) as nat);
                        assert(tc_wg_sub_epoch(ctx, pre.threads[u].pc) >= (4 * geo.d_halves
                            + 3) as nat);
                        assert((g.th[t].iter as int) * (wgc as int) == (wgc as int) * (
                        g.th[t].iter as int)) by (nonlinear_arith);
                        assert((g.th[u].iter as int) * (wgc as int) == (wgc as int) * (
                        g.th[u].iter as int)) by (nonlinear_arith);
                        lemma_mod_multiples_vanish(
                            g.th[t].iter as int,
                            tc_wg_sub_epoch(ctx, pre.threads[t].pc) as int,
                            wgc as int,
                        );
                        lemma_mod_multiples_vanish(
                            g.th[u].iter as int,
                            tc_wg_sub_epoch(ctx, pre.threads[u].pc) as int,
                            wgc as int,
                        );
                        lemma_small_mod(tc_wg_sub_epoch(ctx, pre.threads[t].pc), wgc);
                        lemma_small_mod(tc_wg_sub_epoch(ctx, pre.threads[u].pc), wgc);
                    }
                }
                assert forall|v: int| 0 <= v < 128 implies (#[trigger] post.threads[128 * wg + v])
                    == pre.threads[128 * wg + v] && post.ideal_regs[128 * wg + v]
                    == pre.ideal_regs[128 * wg + v] by {
                    assert(0 <= 128 * wg + v < pre.threads.len() && 128 * wg + v != t);
                }
                super::cta_wgmma_wg_util::lemma_wg_other_s2_entry(ctx, pre, post, g, g, (wg, lt));
            }
        }
    }
    if wg == t / 128 {
        let n_s = (4 * geo.d_halves) as nat;
        let wgc = tc_wgmma_ops_per_iter(geo);
        let sub_t = tc_wg_sub_epoch(ctx, pre.threads[t].pc);
        assert(sub_t <= n_s + 1 && sub_t < wgc);
        touch(pre.threads[leader + (t - leader)]);
        assert((g.th[t].iter as int) * (wgc as int) == (wgc as int) * (g.th[t].iter as int))
            by (nonlinear_arith);
        lemma_mod_multiples_vanish(g.th[t].iter as int, sub_t as int, wgc as int);
        lemma_small_mod(sub_t, wgc);
        assert(tc_wg_epoch_of(ctx, g.th[leader].iter, pre.threads[leader].pc) % wgc == sub_t);
    }
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    let sub = tc_wg_epoch_of(ctx, g.th[leader].iter, pre.threads[leader].pc) % wgc;
    if 2 <= sub <= n_s + 1 {
        lemma_s1_desc_pending_eq(ctx, pre, post, g, wg, ((sub - 1) as nat, false));
    } else if sub == n_s + 2 {
        lemma_s1_desc_pending_eq(ctx, pre, post, g, wg, (n_s, true));
    } else if n_s + 5 <= sub <= n_s + 8 {
        lemma_s1_desc_pending_eq(ctx, pre, post, g, wg, ((sub - n_s - 4) as nat, false));
    } else if sub > n_s + 8 {
        lemma_s1_desc_pending_eq(ctx, pre, post, g, wg, (4nat, true));
    }
}

} // verus!
