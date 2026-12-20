//! The operational CTA barrier step and its unique successor.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_pc::*;
use super::cta_wgmma_vt_sync::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// The block transition is the explicit rendezvous in the operational CTA step.
pub open spec fn hopper_bar_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, pc: nat) -> bool {
    let n = ctx.n_threads();
    let mvc = vclock_join_range(pre.vclock, 0, n as int, n);
    let macq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    &&& hopper_pc(ctx, pc) && pc < ctx.lines().len()
    &&& ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& (forall|t: int|
        0 <= t < n ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t] == pre.bar_epoch[0]
            && pre.block_branch_history[t] == pre.block_branch_history[0])
    &&& post == (CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(mvc, t)),
        tma_acquired: Seq::new(n, |_: int| macq),
        bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
        ..pre
    })
}

pub(super) proof fn lemma_dispatch_bar(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    pc: nat,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_pc(ctx, pc),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc,
    ensures
        tc_matrix_effect(ctx, g, res.1, (0, ctx.n_threads() as int), pc),
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
        hopper_bar_step(ctx, pre, res.0, pc),
        res.1.th == g.th,
        forall|p: CtaState| #[trigger] hopper_bar_step(ctx, pre, p, pc) ==> p == res.0,
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    assert forall|t: int| 0 <= t < n implies (#[trigger] pre.threads[t]).pc == pc
        && pre.bar_epoch[t] == pre.bar_epoch[0] && pre.block_branch_history[t]
        == pre.block_branch_history[0] by {
        reveal(tc_inv_shapes);
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        touch(pre.threads[t]);
        assert(pre.bar_epoch[t] == pre.bar_epoch[0]);
        assert(pre.bar_epoch[t] == tc_bar_epoch_of(ctx, g.th[t].iter, pc));
        assert(pre.bar_epoch[0] == tc_bar_epoch_of(ctx, g.th[0].iter, pc));
        if geo.n_wgs == 2 {
            assert(g.th[t].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[t].iter)
                by (nonlinear_arith)
                requires
                    tc_loop_bars_per_iter(geo) == 2,
            ;
            assert(g.th[0].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[0].iter)
                by (nonlinear_arith)
                requires
                    tc_loop_bars_per_iter(geo) == 2,
            ;
        }
        assert(g.th[t].iter == g.th[0].iter);
    }
    if geo.n_wgs == 2 && pc == ctx.plan.pcs.after_s1_pc as nat {
        lemma_hopper_step_vt_bar_pre(ctx, pre, g)
    } else {
        lemma_hopper_step_vt_bar_post(ctx, pre, g)
    }
}

} // verus!
