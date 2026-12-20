//! Blackwell (`TcBackend::MmaSync`) phase-local opaque invariant
//! `tc_mma_local_inv(ctx, st, g)`, initialization on `cta_initial`, per-thread
//! framing helpers, and non-Blackwell framing lemma (`[interface-tc-v1.1]`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_mma_inv_pred::*;
pub use super::cta_mma_inv_th::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_rescaling_aux::*;
use super::error_s1::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Complete opaque Blackwell phase-local invariant covering
/// `[stage1_pc .. after_s1_pc]` and `[stage2_pc ..= arrive_ce_pc]`.
#[verifier::opaque]
pub open spec fn tc_mma_local_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    ctx.geo().backend == TcBackend::MmaSync ==> {
        let pcs = ctx.plan.pcs;
        &&& mma_global_inv(ctx, st, g)
        &&& (forall|t: int|
            0 <= t < 128 ==> {
                let pc = (#[trigger] st.threads[t]).pc;
                &&& (pcs.stage1_pc as nat <= pc && pc <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
                    ctx,
                    st,
                    g,
                    t,
                ))
                &&& (pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
                    ctx,
                    st,
                    g,
                    t,
                ))
            })
    }
}

/// `tc_mma_local_inv` holds on `cta_initial` for any initial ghost `g0`.
pub proof fn lemma_mma_local_init(ctx: TcCtaCtx, g0: TcCtaGhost)
    requires
        ctx.wf(),
        g0.slots.len() == ctx.geo().stages as nat,
        g0.th.len() == ctx.n_threads(),
        forall|si: nat| si < ctx.geo().stages ==> (#[trigger] g0.slots[si as int]) is Uninit,
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] g0.th[t]).iter == 0,
    ensures
        tc_mma_local_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    reveal(tc_mma_local_inv);
    reveal(mma_global_inv);
    if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_ctx_facts(ctx);
    }
}

/// Non-Blackwell frame conditions preserving `tc_mma_local_inv(ctx, post, g2)`.
pub open spec fn mma_local_frame_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
) -> bool {
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    &&& active_scores_unchanged(ctx, post, g, g2)
    &&& ((exists|t: int|
        0 <= t < 128 && pcs.loop_hdr_pc as nat <= (#[trigger] post.threads[t]).pc
            && post.threads[t].pc <= pcs.epi_bar0_pc as nat) ==> g2.q_phase is Ready)
    &&& (forall|si: nat|
        si < geo.stages && (#[trigger] g2.slots[si as int]) is Readable ==> {
            let em = ctx.empty_bar_addr(si);
            post.barriers.dom().contains(em) && post.barriers[em].observed
        })
    &&& (forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == 128)
    &&& ((exists|t: int| 0 <= t < 128 && (#[trigger] post.threads[t]).pc > pcs.bar0_pc as nat)
        ==> post.threads[0].pc > (pcs.bar0_pc - 2) as nat)
    &&& (forall|t: int|
        0 <= t < 128 ==> {
            let p0 = (#[trigger] pre.threads[t]).pc;
            let p1 = post.threads[t].pc;
            &&& mma_effective_iter(pcs, g2.th[t].iter, p1) == mma_effective_iter(
                pcs,
                g.th[t].iter,
                p0,
            )
            &&& (pcs.stage1_pc as nat <= p1 && p1 <= pcs.after_s1_pc as nat ==> {
                (p1 == p0 && post.threads[t] == pre.threads[t] && post.ideal_regs[t]
                    == pre.ideal_regs[t] && post.packed_regs[t] == pre.packed_regs[t] && g2.th[t]
                    == g.th[t]) || p1 == pcs.stage1_pc as nat
            })
            &&& (pcs.stage2_pc as nat <= p1 && p1 <= pcs.arrive_ce_pc as nat ==> {
                (p1 == p0 && post.threads[t] == pre.threads[t] && post.ideal_regs[t]
                    == pre.ideal_regs[t] && post.packed_regs[t] == pre.packed_regs[t] && g2.th[t]
                    == g.th[t] && g2.slots[tc_c_slot(geo.stages as nat, g2.th[t].iter) as int]
                    == g.slots[tc_c_slot(geo.stages as nat, g2.th[t].iter) as int]) || (p1
                    == pcs.stage2_pc as nat && mma_s2_entry_ok(ctx, post, g2, t))
            })
            &&& (pcs.stage2_pc as nat <= p1 && p1 <= pcs.arrive_ce_pc as nat ==> forall|k: int|
                0 <= k < 4 ==> {
                    (pcs.stage2_pc as nat <= (#[trigger] post.threads[4 * (t / 4) + k]).pc
                        && post.threads[4 * (t / 4) + k].pc <= pcs.arrive_ce_pc as nat && g2.th[4
                        * (t / 4) + k].iter == g2.th[t].iter) ==> g2.th[4 * (t / 4)
                        + k].o_tile[0].p_bf16 == g2.th[t].o_tile[0].p_bf16 && g2.th[4 * (t / 4)
                        + k].o_tile[2].p_bf16 == g2.th[t].o_tile[2].p_bf16 && g2.th[4 * (t / 4)
                        + k].o_tile[0].m_new_ideal == g2.th[t].o_tile[0].m_new_ideal && g2.th[4 * (t
                        / 4) + k].o_tile[2].m_new_ideal == g2.th[t].o_tile[2].m_new_ideal
                })
        })
}

/// Frame lemma: `tc_mma_local_inv` is preserved by any non-Blackwell step
/// satisfying `mma_local_frame_ok` and `tc_cta_inv(ctx, post, g2)`.
pub proof fn lemma_mma_local_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_cta_inv(ctx, post, g2),
        tc_mma_local_inv(ctx, pre, g),
        ctx.geo().backend == TcBackend::MmaSync ==> mma_local_frame_ok(ctx, pre, post, g, g2),
    ensures
        tc_mma_local_inv(ctx, post, g2),
{
    reveal(tc_mma_local_inv);
    if ctx.geo().backend != TcBackend::MmaSync {
        return;
    }
    lemma_cta_ctx_coords(ctx);
    lemma_mma_ctx_facts(ctx);
    let pcs = ctx.plan.pcs;
    let geo = ctx.geo();
    assert(pre.threads.len() == 128 && pre.ideal_regs.len() == 128 && pre.packed_regs.len() == 128
        && g.th.len() == 128 && g.slots.len() == geo.stages as nat && post.threads.len() == 128
        && post.ideal_regs.len() == 128 && post.packed_regs.len() == 128 && g2.slots.len()
        == geo.stages as nat && g2.th.len() == 128 && g2.row_scores.len() == 64 && (forall|t: int|
        0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc < ctx.lines().len())) by {
        reveal(tc_inv_shapes);
    }
    assert(mma_global_inv(ctx, post, g2)) by {
        reveal(mma_global_inv);
        assert forall|gw: int, lane: int| 0 <= gw < 4 && 0 <= lane < 32 implies mma_effective_iter(
            pcs,
            g2.th[32 * gw + lane].iter,
            (#[trigger] post.threads[32 * gw + lane]).pc,
        ) == mma_effective_iter(pcs, g2.th[32 * gw].iter, post.threads[32 * gw].pc) by {
            assert(pre.threads[32 * gw + lane].pc < ctx.lines().len());
            assert(pre.threads[32 * gw].pc < ctx.lines().len());
            assert(mma_effective_iter(
                pcs,
                g2.th[32 * gw + lane].iter,
                post.threads[32 * gw + lane].pc,
            ) == mma_effective_iter(
                pcs,
                g.th[32 * gw + lane].iter,
                pre.threads[32 * gw + lane].pc,
            ));
            assert(mma_effective_iter(pcs, g2.th[32 * gw].iter, post.threads[32 * gw].pc)
                == mma_effective_iter(pcs, g.th[32 * gw].iter, pre.threads[32 * gw].pc));
        }
    }
    assert forall|t: int| 0 <= t < 128 implies {
        let pc = (#[trigger] post.threads[t]).pc;
        &&& (pcs.stage1_pc as nat <= pc && pc <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
            ctx,
            post,
            g2,
            t,
        ))
        &&& (pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
            ctx,
            post,
            g2,
            t,
        ))
    } by {
        assert(pre.threads[t].pc < ctx.lines().len());
        let pc = post.threads[t].pc;
        if pcs.stage1_pc as nat <= pc && pc <= pcs.after_s1_pc as nat {
            if pc != pcs.stage1_pc as nat {
                assert(pre.threads[t].pc == pc);
                assert(mma_th_s1_inv(ctx, pre, g, t));
                lemma_mma_th_s1_inv_frame(ctx, pre, post, g, g2, t);
            } else {
                reveal(mma_th_s1_inv);
            }
            assert(mma_th_s1_inv(ctx, post, g2, t));
        }
        if pcs.stage2_pc as nat <= pc && pc <= pcs.arrive_ce_pc as nat {
            if !mma_s2_entry_ok(ctx, post, g2, t) {
                assert(pre.threads[t].pc == pc);
                assert(mma_th_s2_inv(ctx, pre, g, t));
                assert(match g2.slots[tc_c_slot(geo.stages as nat, g2.th[t].iter) as int] {
                    TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter
                        && !arrived[t],
                    _ => false,
                }) by {
                    reveal(mma_th_s2_inv);
                    reveal(mma_s2_entry_ok);
                }
                lemma_mma_th_s2_inv_frame(ctx, pre, post, g, g2, t);
            } else if pc != pcs.stage2_pc as nat {
                assert(pre.threads[t].pc == pc);
                assert(mma_th_s2_inv(ctx, pre, g, t));
                assert(match g2.slots[tc_c_slot(geo.stages as nat, g2.th[t].iter) as int] {
                    TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter
                        && !arrived[t],
                    _ => false,
                }) by {
                    reveal(mma_th_s2_inv);
                    reveal(mma_s2_entry_ok);
                }
                lemma_mma_th_s2_inv_frame(ctx, pre, post, g, g2, t);
            } else {
                reveal(mma_th_s2_inv);
            }
            assert(mma_th_s2_inv(ctx, post, g2, t));
        }
    }
}

} // verus!
