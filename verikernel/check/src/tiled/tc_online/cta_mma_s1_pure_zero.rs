//! Blackwell Stage-1 zero-initialization step helpers.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_s1_swz::*;
use super::cta_sym_aux::*;
use super::error_s1::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Empty 0-step Stage-1 dot chain initialized after zeroing all 16 `s_regs`.
pub open spec fn mma_empty_s1_chain() -> TcStage1DotChain {
    TcStage1DotChain {
        q: Seq::empty(),
        k: Seq::empty(),
        dots: Seq::empty(),
        words: seq![0u32],
        choices: Seq::empty(),
    }
}

/// Helper: `mma_empty_s1_chain` satisfies `s1_chain_valid(..., 0nat)`.
pub proof fn lemma_empty_s1_chain_valid(arch: TargetArch, d_head: u32)
    requires
        d_head == 64 || d_head == 128,
    ensures
        s1_chain_valid(arch, d_head, mma_empty_s1_chain(), 0nat),
{
    reveal(s1_chain_valid);
}

/// Helper: `MovF32(0)` leaves `ideal_reg(th, iv, dst)` as `Some(Cut::point(0real))`.
pub proof fn lemma_zero_f32_ideal(
    th: ThreadState,
    iregs: Map<u32, Cut>,
    words: Map<int, Cut>,
    dst: RegF32,
)
    requires
        (dst.id as int) < th.f.len(),
        th.f[dst.id as int] == Some(0int),
        !iregs.dom().contains(dst.id),
    ensures
        ideal_reg(th, IdealValues { regs: iregs, words }, dst) == Some(Cut::point(0real)),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

/// Isolated `tc_cta_inv` preservation when replacing `g.th[t].s1_dots` at `stage1_pc + 16`.
pub proof fn lemma_s1_zero_init_dots_cta_inv(
    ctx: TcCtaCtx,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, post, g),
        g.q_phase is Ready,
        0 <= t < 128 && post.threads.len() == 128 && g.th.len() == 128,
        post.threads[t].pc as int == ctx.plan.pcs.stage1_pc as int + 16,
        g2 == (TcCtaGhost {
            th: g.th.update(
                t,
                TcThreadGhost { s1_dots: Seq::new(16, |_: int| mma_empty_s1_chain()), ..g.th[t] },
            ),
            ..g
        }),
    ensures
        tc_cta_inv(ctx, post, g2),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    assert(post.threads[t].pc < ctx.lines().len());
    assert(tc_inv_shapes(ctx, post, g2));
    assert(tc_inv_barriers(ctx, post, g2)) by {
        reveal(tc_inv_barriers);
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] g2.th[u]).q_waited
            == g.th[u].q_waited && g2.th[u].slot_laps == g.th[u].slot_laps && g2.th[u].empty_laps
            == g.th[u].empty_laps by {
            assert(g.th[u].iter <= ctx.num_iters());
        }
    }
    lemma_mma_pure_smem_ok(ctx, post, post, g, g2);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
    }
    assert(tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_events);
    }
    assert(tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t)) by {
        reveal(tc_inv_threads);
        assert(post.threads[t].pc as int == ctx.plan.pcs.stage1_pc as int + 16);
    }
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
        assert forall|u: int| 0 <= u < 128 implies {
            let pc = (#[trigger] post.threads[u]).pc;
            if pc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g2, u)
            } else if pc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
            } else {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
            }
        } by {
            if u != t {
                lemma_tc_th_unchanged(ctx, post, post, g, g2, u);
            }
        }
    }
}

/// Step one `MovF32(0)` zeroing `s_regs[idx]` (`idx in 0..16`), initializing `gt.s1_dots` at `idx == 15`.
pub proof fn lemma_mma_s1_zero_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    idx: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && 0 <= idx < 16,
        pre.threads[t].pc as int == ctx.plan.pcs.stage1_pc as int + idx,
    ensures
        tc_product(ctx, g, res.1, (t, 1), false),
        res.1.vt == g.vt && res.1.slots == g.slots,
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
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128
        && spec_state_well_formed(pre.threads[t]) && pre.threads[t].r.len()
        == ctx.p.reg_r_count as nat && pre.threads[t].f.len() == ctx.p.reg_f_count as nat) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    lemma_mma_s1_inst(ctx, pre.threads[t].pc as int);
    let sr = ctx.plan.lp.s_regs@[idx];
    let post = lemma_exec_mov_f32(tc_step_env(ctx), pre, t, sr, 0int);
    assert(spec_state_well_formed(post.threads[t])) by {
        assert(spec_opt_seq_bounded(post.threads[t].f, 4294967296));
    }
    assert forall|id: int|
        0 <= id < pre.threads[t].f.len() && !(exists|si: int|
            0 <= si < 16 && id == (
            #[trigger] ctx.plan.lp.s_regs@[si]).id) implies post.threads[t].f[id]
        == pre.threads[t].f[id] && post.ideal_regs[t].get(id as u32) == pre.ideal_regs[t].get(
        id as u32,
    ) by {
        assert(ctx.plan.lp.s_regs@[idx] == sr);
        assert((id as u32) != sr.id);
    }
    lemma_mma_pure_preserves_cta_inv(ctx, pre, post, g, t);
    let g2 = if idx == 15 {
        let gt2 = TcThreadGhost { s1_dots: Seq::new(16, |_: int| mma_empty_s1_chain()), ..g.th[t] };
        TcCtaGhost { th: g.th.update(t, gt2), ..g }
    } else {
        g
    };
    if idx == 15 {
        assert(g.q_phase is Ready) by {
            reveal(tc_mma_local_inv);
            reveal(mma_global_inv);
            assert(pre.threads[t].pc < ctx.lines().len());
        }
        lemma_s1_zero_init_dots_cta_inv(ctx, post, g, g2, t);
    }
    lemma_mma_local_at(ctx, pre, g, t);
    let pcs = ctx.plan.pcs;
    lemma_zero_f32_ideal(post.threads[t], post.ideal_regs[t], post.global_ideal, sr);
    assert(mma_th_s1_inv(ctx, post, g2, t)) by {
        reveal(mma_th_s1_inv);
        if idx == 15 {
            lemma_empty_s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim);
            assert forall|si: int| 0 <= si < 16 implies {
                let sri = #[trigger] ctx.plan.lp.s_regs@[si];
                let nd = mma_s1_si_done(
                    pcs.stage1_pc as int,
                    ctx.geo().d_halves as int,
                    pcs.stage1_pc as int + 16,
                    si,
                );
                let ch = g2.th[t].s1_dots[si];
                &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch, nd)
                &&& spec_current_f(post.threads[t], sri) == Ok(ch.words[nd as int] as int)
                &&& ideal_reg(
                    post.threads[t],
                    IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
                    sri,
                ) == Some(quantity::sum_cuts(16 * nd, s1_prod_cut(ch.q, ch.k)))
            } by {
                assert(mma_s1_si_done(
                    pcs.stage1_pc as int,
                    ctx.geo().d_halves as int,
                    pcs.stage1_pc as int + 16,
                    si,
                ) == 0nat);
                if si < 15 {
                    assert(spec_current_f(pre.threads[t], ctx.plan.lp.s_regs@[si]) == Ok(0));
                    assert(post.threads[t].f[ctx.plan.lp.s_regs@[si].id as int]
                        == pre.threads[t].f[ctx.plan.lp.s_regs@[si].id as int]);
                    assert(post.ideal_regs[t].get(ctx.plan.lp.s_regs@[si].id)
                        == pre.ideal_regs[t].get(ctx.plan.lp.s_regs@[si].id));
                }
            }
        } else {
            assert forall|si: int| 0 <= si < idx + 1 implies {
                let sri = #[trigger] ctx.plan.lp.s_regs@[si];
                spec_current_f(post.threads[t], sri) == Ok(0) && ideal_reg(
                    post.threads[t],
                    IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
                    sri,
                ) == Some(Cut::point(0real))
            } by {
                if si < idx {
                    assert(post.threads[t].f[ctx.plan.lp.s_regs@[si].id as int]
                        == pre.threads[t].f[ctx.plan.lp.s_regs@[si].id as int]);
                    assert(post.ideal_regs[t].get(ctx.plan.lp.s_regs@[si].id)
                        == pre.ideal_regs[t].get(ctx.plan.lp.s_regs@[si].id));
                }
            }
        }
    }
    lemma_mma_pure_close_local(ctx, pre, post, g, g2, t);
    (post, g2)
}

} // verus!
