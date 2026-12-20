//! Resolve the empty barrier and its arrival operands.
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_inv::*;
use super::cons_loop_wait::*;
use super::epi_geom::WgCvtCtx;
use super::mbar_model::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: extract `MbarrierArrive(empty[si])` args at `cons_arr_empty_pc` for consumer `t = 128 + ct`.
pub proof fn lemma_cons_arrive_empty_args(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (a: WgMbarArriveArgs)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        pre.threads[t].pc == plan.pcs.cons_arr_empty_pc as nat,
    ensures
        ({
            let lay = plan.layout;
            let ct = t - 128;
            let k = g.cons_iter[ct];
            let si = k % (lay.stages as nat);
            let ep = k / (lay.stages as nat);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            &&& cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
            &&& k < lay.trips()
            &&& a.t == t && a.addr == em
            &&& ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: a.target },
            })
            &&& wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                t,
                KernelInst::MbarrierArrive { target: a.target },
            )
            &&& resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], a.target) == Some(a.addr)
            &&& barrier_visible_to(pre, t, a.addr)
            &&& phase::change(pre.barriers[a.addr], phase::Change::Arrive(0)) == Some(a.next_b)
            &&& (pre.barrier_phase_vclock.dom().contains((a.addr, pre.barriers[a.addr].generation))
                ==> pre.barrier_phase_vclock[(a.addr, pre.barriers[a.addr].generation)].len()
                == ctx.n_threads())
            &&& match g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
                _ => false,
            }
        }),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_mbar_pc_info(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    let addr = match ctx.lines()[pcs.cons_arr_empty_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } },
        } => addr,
        _ => Reg32 { id: 0 },
    };
    let target = MbarTarget::AddrReg { addr };
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g) && wg_cons_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    assert(k < lay.trips() && g.cons_iter.len() == lay.cons_threads()
        && plan.sym_at@[pcs.cons_arr_empty_pc as int].matches_thread(
        wg_eval_env(ctx, plan, t, k),
        pre.threads[t],
    ) && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0
        && match g.slots[si as int] {
        SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
        _ => false,
    }) by {
        reveal(wg_cons_inv);
        let lt = ct % 128;
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t && 0 <= cwg < lay.cons_wgs as int && 0
            <= lt < 128);
        assert(128 * (1 + cwg) + lt == t);
        assert(pre.threads[128 + ct].pc == pcs.cons_arr_empty_pc as nat);
        assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
        assert(pre.threads[128 * (1 + cwg) + lt].pc == pcs.cons_arr_empty_pc as nat);
        assert(pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_fence_pc || pre.threads[128 * (1
            + cwg)].pc > pcs.cons_wgmma_wait_pc) by {
            if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1
                + cwg)].pc <= pcs.cons_wgmma_wait_pc {
                assert(pre.threads[128 * (1 + cwg) + lt].pc <= pcs.cons_wgmma_wait_pc);
            }
        }
    }
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_ring_bar_bound(ctx, plan, si, false);
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target })) by {
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        assert((t / 128) as nat == wg);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, em) && (pre.barrier_phase_vclock.dom().contains(
        (em, pre.barriers[em].generation),
    ) ==> pre.barrier_phase_vclock[(em, pre.barriers[em].generation)].len() == ctx.n_threads()))
        by {
        reveal(wg_prologue_inv);
        assert(pre.barriers.dom().contains(em));
    }
    assert(resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], target) == Some(em)) by {
        reveal(WgSymFile::matches_thread);
        let env = wg_eval_env(ctx, plan, t, k);
        assert(plan.sym_at@[pcs.cons_arr_empty_pc as int].r[addr.id as int].eval(env) == Some(em));
        assert(pre.threads[t].r[addr.id as int] == Some(em));
        assert(spec_current_r(pre.threads[t], addr) == Ok(em));
        assert(verikernel_model::launch::placement::general_binding(
            &ctx.l,
            ctx.place(),
            lay.empty_region,
        ) is Some);
    }
    let eb = pre.barriers[em];
    assert(phase::change(eb, phase::Change::Arrive(0)) is Some) by {
        reveal(wg_slots_inv);
        assert(pre.barriers[lay.full_bar_addr(&ctx.l, ctx.place(), si)].expected == 1);
        match g.slots[si as int] {
            SlotPhase::Readable { arrived, .. } => {
                lemma_wg_count_false_le(arrived);
                assert(lay.cons_wgs <= 16) by {
                    reveal(wg_plan_valid);
                    reveal(wg_layout_valid);
                }
                assert(eb.address == em && em % 8 == 0 && 0 < eb.expected <= 1048575 && eb.pending
                    <= eb.expected && eb.pending > 0 && eb.debt == 0 && eb.observed);
                assert(phase::valid(eb));
            },
            _ => {},
        }
    }
    WgMbarArriveArgs {
        t,
        target,
        addr: em,
        next_b: phase::change(eb, phase::Change::Arrive(0))->Some_0,
    }
}

} // verus!
