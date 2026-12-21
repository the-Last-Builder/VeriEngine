//! Preserve warpgroup epochs, entry registers and pending operations across other steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_inv_entry::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::prelude::*;

verus! {

proof fn lemma_frame_wg_s1_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    cfg: (int, nat, bool),
)
    requires
        0 <= cfg.0 < ctx.geo().n_wgs as int && ctx.n_threads() == 128 * ctx.geo().n_wgs,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        tc_hopper_s1_pending_ok(ctx, pre, g, cfg.0, cfg.1, cfg.2),
        forall|lt: int|
            #![trigger g2.th[128 * cfg.0 + lt]]
            0 <= lt < 128 ==> {
                let t = 128 * cfg.0 + lt;
                g2.th[t].iter == g.th[t].iter && g2.th[t].s1_dots == g.th[t].s1_dots
            },
    ensures
        tc_hopper_s1_pending_ok(ctx, post, g2, cfg.0, cfg.1, cfg.2),
{
    let leader = 128 * cfg.0;
    touch(g2.th[leader + 0]);
    assert forall|lt: int, si: int|
        #![trigger g2.th[leader + lt].s1_dots[si]]
        0 <= lt < 128 && 0 <= si < 32 implies {
        g2.th[leader + lt].s1_dots[si] == g.th[leader + lt].s1_dots[si]
    } by {
        touch((g2.th[leader + lt], g.th[leader + lt].s1_dots[si]));
    }
}

proof fn lemma_frame_wg_s2_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    cfg: (int, nat, bool),
)
    requires
        0 <= cfg.0 < ctx.geo().n_wgs as int && ctx.n_threads() == 128 * ctx.geo().n_wgs,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        tc_hopper_s2_pending_ok(ctx, pre, g, cfg.0, cfg.1, cfg.2),
        forall|lt: int|
            #![trigger g2.th[128 * cfg.0 + lt]]
            0 <= lt < 128 ==> g2.th[128 * cfg.0 + lt].o_tile == g.th[128 * cfg.0 + lt].o_tile,
    ensures
        tc_hopper_s2_pending_ok(ctx, post, g2, cfg.0, cfg.1, cfg.2),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(Samples::fold);
    let leader = 128 * cfg.0;
    let wgp = wg_pending(post.pending_wgmmas, cfg.0 as nat);
    assert forall|pi: int| 0 <= pi < cfg.1 implies {
        let pw = #[trigger] wgp[pi];
        forall|lt: int, oi: int|
            #![trigger pw.result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
            0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int ==> g2.th[leader
                + lt].o_tile[oi] == g.th[leader + lt].o_tile[oi]
    } by {
        touch(wgp[pi]);
        assert forall|lt: int, oi: int|
            #![trigger wgp[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
            0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int implies g2.th[leader
            + lt].o_tile[oi] == g.th[leader + lt].o_tile[oi] by {
            touch(g2.th[leader + lt]);
        }
    }
}

proof fn lemma_frame_wg_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wl: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wl.0 < ctx.geo().n_wgs as int && 0 <= wl.1 < 128,
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, wl.0),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        ({
            let leader = 128 * wl.0;
            let t = leader + wl.1;
            let pc = post.threads[t].pc;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == tc_wg_epoch_of(
                ctx,
                g2.th[leader].iter,
                post.threads[leader].pc,
            )
            &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(
                ctx,
                post,
                g2,
                t,
            ))
            &&& (pc == pcs.arrive_ce_pc as nat ==> {
                let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter);
                g2.slots[cs as int] == g.slots[cs as int] && match g2.slots[cs as int] {
                    TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter
                        && !arrived[t],
                    _ => false,
                }
            })
            &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
                &&& tc_hopper_s2_entry_ok(ctx, post, g2, t)
                &&& (forall|kb: int|
                    1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==> spec_current_rd(
                        post.threads[t],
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
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let leader = 128 * wl.0;
    let t = leader + wl.1;
    let pcs = ctx.plan.pcs;
    touch(
        (
            pre.threads[leader + 0],
            post.threads[leader + 0],
            pre.threads[leader + wl.1],
            post.threads[leader + wl.1],
        ),
    );
    let pc = post.threads[t].pc;
    assert(tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == tc_wg_epoch_of(
        ctx,
        g2.th[leader].iter,
        post.threads[leader].pc,
    ));
    if pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat {
        if pc == pcs.stage1_pc as nat {
            assert(tc_s1_desc_regs_ok(ctx, post, g2, t));
        } else {
            assert(hopper_pc(ctx, pc) && pc != pcs.stage1_pc as nat && pc != pcs.stage2_pc as nat);
            assert(post.threads[t] == pre.threads[t] && g2.th[t].iter == g.th[t].iter);
            assert(tc_s1_desc_regs_ok(ctx, pre, g, t));
            assert(tc_s1_desc_regs_ok(ctx, post, g2, t));
        }
    }
    if pc == pcs.arrive_ce_pc as nat {
        assert(hopper_pc(ctx, pc) && pc != pcs.stage1_pc as nat && pc != pcs.stage2_pc as nat);
        assert(post.threads[t] == pre.threads[t] && g2.th[t].iter == g.th[t].iter);
        let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter);
        assert(cs < ctx.geo().stages as nat);
        touch((g.slots[cs as int], g2.slots[cs as int]));
        assert(g2.slots[cs as int] == g.slots[cs as int]);
    }
    if pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat {
        if pc == pre.threads[t].pc && g2.th[t].iter == g.th[t].iter {
            lemma_frame_s2_entry_one(ctx, pre, post, g, g2, t);
            assert(post.threads[t] == pre.threads[t]);
        } else {
            assert(pc == pcs.stage2_pc as nat && tc_hopper_s2_entry_ok(ctx, post, g2, t));
        }
    }
}

pub(super) proof fn lemma_frame_wg_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, wg),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        tc_hopper_wg_ok(ctx, post, g2, wg),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let leader = 128 * wg;
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    touch((pre.threads[leader], post.threads[leader]));
    let ep_l = tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc);
    assert(ep_l == tc_wg_epoch_of(ctx, g.th[leader].iter, pre.threads[leader].pc));
    let sub = ep_l % wgc;
    let in_loop_pre = pcs.loop_hdr_pc as nat <= pre.threads[leader].pc < pcs.loop_exit_pc as nat;
    let in_loop_post = pcs.loop_hdr_pc as nat <= post.threads[leader].pc < pcs.loop_exit_pc as nat;
    if in_loop_post && sub != 0 && sub != n_s + 3 {
        assert(in_loop_pre) by {
            if !in_loop_pre {
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
                    ctx.num_iters() as int,
                    wgc as int,
                );
                if ep_l == 0 {
                    assert((0int) % (wgc as int) == 0);
                }
                assert((ep_l as int) % (wgc as int) == 0);
            }
        }
        assert forall|lt: int| #![trigger g2.th[leader + lt]] 0 <= lt < 128 implies {
            let t = leader + lt;
            hopper_pc(ctx, pre.threads[t].pc) && post.threads[t] == pre.threads[t] && g2.th[t].iter
                == g.th[t].iter && g2.th[t].s1_dots == g.th[t].s1_dots && g2.th[t].o_tile
                == g.th[t].o_tile
        } by {
            let t = leader + lt;
            touch((pre.threads[leader + lt], post.threads[leader + lt]));
            let sub_t = tc_wg_sub_epoch(ctx, pre.threads[t].pc);
            assert(pcs.loop_hdr_pc as nat <= pre.threads[t].pc < pcs.loop_exit_pc as nat) by {
                if pre.threads[t].pc < pcs.loop_hdr_pc as nat || pre.threads[t].pc
                    >= pcs.loop_exit_pc as nat {
                    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
                        ctx.num_iters() as int,
                        wgc as int,
                    );
                    if ep_l == 0 {
                        assert((0int) % (wgc as int) == 0);
                    }
                    assert((ep_l as int) % (wgc as int) == 0);
                }
            }
            assert((g.th[t].iter as int) * (wgc as int) == (wgc as int) * (g.th[t].iter as int))
                by (nonlinear_arith);
            vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(
                g.th[t].iter as int,
                sub_t as int,
                wgc as int,
            );
            if sub_t == wgc {
                vstd::arithmetic::div_mod::lemma_mod_self_0(wgc as int);
                assert(false);
            }
            vstd::arithmetic::div_mod::lemma_small_mod(sub_t, wgc);
            assert(sub_t == sub && hopper_pc(ctx, pre.threads[t].pc));
        }
        assert forall|l: int| 0 <= l < 128 implies hopper_pc(
            ctx,
            (#[trigger] pre.threads[128 * wg + l]).pc,
        ) by {
            touch(g2.th[leader + l]);
        }
        assert(post.wgmma_unfenced_f[wg] == pre.wgmma_unfenced_f[wg]);
        if 2 <= sub <= n_s + 2 {
            lemma_frame_wg_s1_pending(
                ctx,
                pre,
                post,
                g,
                g2,
                (
                    wg,
                    if sub <= n_s + 1 {
                        (sub - 1) as nat
                    } else {
                        n_s
                    },
                    sub == n_s + 2,
                ),
            );
        } else if n_s + 5 <= sub {
            lemma_frame_wg_s2_pending(
                ctx,
                pre,
                post,
                g,
                g2,
                (
                    wg,
                    if sub <= n_s + 8 {
                        (sub - n_s - 4) as nat
                    } else {
                        4nat
                    },
                    sub > n_s + 8,
                ),
            );
        }
    } else if !in_loop_post || sub == 0 || sub == n_s + 3 {
        assert(!in_loop_pre || sub == 0 || sub == n_s + 3) by {
            if !in_loop_post {
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
                    ctx.num_iters() as int,
                    wgc as int,
                );
                if ep_l == 0 {
                    assert((0int) % (wgc as int) == 0);
                }
                assert((ep_l as int) % (wgc as int) == 0);
            }
        }
    }
    assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
        let t = leader + lt;
        let pc = post.threads[t].pc;
        &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == ep_l
        &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(
            ctx,
            post,
            g2,
            t,
        ))
        &&& (pc == pcs.arrive_ce_pc as nat ==> match g2.slots[tc_c_slot(
            geo.stages as nat,
            g2.th[t].iter,
        ) as int] {
            TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter && !arrived[t],
            _ => false,
        })
        &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
            &&& tc_hopper_s2_entry_ok(ctx, post, g2, t)
            &&& (forall|kb: int|
                1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==> spec_current_rd(
                    post.threads[t],
                    ctx.plan.lp.da_s->Some_0,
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
        lemma_frame_wg_lane(ctx, pre, post, g, g2, (wg, lt));
    }
}

} // verus!
