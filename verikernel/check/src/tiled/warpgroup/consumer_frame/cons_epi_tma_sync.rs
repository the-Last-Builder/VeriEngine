//! Consumer epilogue arrival and parity wait.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
pub use super::epi_control::*;
use super::epi_cvt_fence::*;
pub use super::epi_fence::*;
use super::epi_geom::WgCvtCtx;
use super::matrix_inputs::*;
use super::mbar_model::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Existence, determinism, and `wg_cta_inv` preservation for `MbarrierArrive(epi_bar)` at `arr_pc`.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_arr_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { arr_pc, .. } && pre.threads[t].pc
            == arr_pc as nat,
    ensures
        ({
            let (post, g2) = res;
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    ctx.lines(),
                    ctx.members,
                    pre,
                    p2,
                    t,
                ) ==> p2 == post)
            &&& wg_cta_inv(ctx, plan, post, g2)
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (epi_bar_region, epi_off, epi_bytes, arr_pc, wait_label_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            arr_pc,
            wait_label_pc,
            ..
        } => (epi_bar_region, epi_off, epi_bytes, arr_pc, wait_label_pc),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    let target = MbarTarget::StaticRegion { region_id: epi_bar_region };
    let inst = KernelInst::MbarrierArrive { target };
    assert(ctx.lines()[arr_pc as int] == (FlatPtxLine::Inst { inst }) && arr_pc + 1 == wait_label_pc
        && plan.sym_at@[wait_label_pc as int] == plan.sym_at@[arr_pc as int]) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    lemma_epi_no_pending_wgmma(ctx, plan, pre, g, t, inst);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, eb) && pre.barriers.dom().contains(eb) && (
    pre.barrier_phase_vclock.dom().contains((eb, pre.barriers[eb].generation))
        ==> pre.barrier_phase_vclock[(eb, pre.barriers[eb].generation)].len() == ctx.n_threads()))
        by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    assert(!g.epi.epi_arrived[ct0] && g.epi.epi_arrived.len() == lay.cons_threads()
        && phase::change(pre.barriers[eb], phase::Change::Arrive(0)) is Some) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
        lemma_wg_count_false_one(g.epi.epi_arrived, ct0);
        lemma_wg_count_false_le(g.epi.epi_arrived);
        assert(phase::valid(pre.barriers[eb]));
    }
    lemma_wg_count_false_flip(g.epi.epi_arrived, ct0);
    let next_b = phase::change(pre.barriers[eb], phase::Change::Arrive(0))->Some_0;
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let post = lemma_wg_mbar_arrive_model(
        cc,
        pre,
        WgMbarArriveArgs { t, target, addr: eb, next_b },
    );
    let g2 = WgGhost {
        epi: EpiGhost { epi_arrived: g.epi.epi_arrived.update(ct0, true), ..g.epi },
        ..g
    };
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
        assert(post.barriers.dom() =~= pre.barriers.dom());
        assert forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) implies post.barrier_phase_vclock.get(k)
            == pre.barrier_phase_vclock.get(k) || post.barrier_phase_vclock[k].len()
            == ctx.n_threads() by {
            if k != (eb, pre.barriers[eb].generation) {
                assert(post.barrier_phase_vclock.get(k) == pre.barrier_phase_vclock.get(k));
            }
        }
        assert forall|si: nat| si < lay.stages as nat implies {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            post.barriers[fm] == pre.barriers[fm] && post.barriers[em] == pre.barriers[em] && (
            forall|ep: nat| #[trigger]
                post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep))
                    && post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get((em, ep)))
        } by {
            let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        lemma_wg_count_false_one(g.epi.epi_arrived, ct0);
        assert(post.barrier_phase_vclock.dom().contains((eb, 0nat)) && post.barrier_phase_vclock[(
            eb,
            0nat,
        )].len() == ctx.n_threads());
        assert(post.barrier_phase_vclock[(eb, 0nat)][t] >= pre.vclock[t][t]);
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by {
            let _ = pre.threads[128 + ct];
        }
        assert forall|a: int|
            eaddr <= a < eaddr + (epi_bytes as int)
                && #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, c) = post.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && c <= post.vclock[w as int][w as int] && (
            g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains(
                (eb, 0nat),
            ) && c <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
        } by {
            assert(!pre.smem_tma_sync.dom().contains(a));
            let (w, c) = pre.smem_last_write[a];
            assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            if (w as int) == t {
                assert(c <= pre.vclock[t][t] && pre.vclock[t][t] <= post.barrier_phase_vclock[(
                    eb,
                    0nat,
                )][t]);
            } else if g2.epi.epi_arrived[(w as int) - 128] {
                assert(pre.barrier_phase_vclock.dom().contains((eb, 0nat))
                    && post.barrier_phase_vclock[(eb, 0nat)][w as int] >= pre.barrier_phase_vclock[(
                    eb,
                    0nat,
                )][w as int]);
            }
        }
        assert forall|a: int|
            eaddr <= a < eaddr + (epi_bytes as int)
                && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a];
            128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
                && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                post,
                o as int,
                a,
            )
        } by {
            reveal(spec_smem_write_observed);
            assert(!pre.smem_tma_sync.dom().contains(a));
            let o = pre.smem_unpublished_generic[a];
            let (w, _) = pre.smem_last_write[a];
            assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
        }
        assert forall|a: int|
            eaddr <= a < eaddr + epi_bytes implies !#[trigger] post.smem_last_reads.dom().contains(
            a,
        ) by {
            assert(!pre.smem_tma_sync.dom().contains(a));
        }
        lemma_epi_matrix_frame(ctx, plan, pre, post, g, t);
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    (post, g2)
}

/// Existence (spin always, ready when `epi_arrived` all true) and `wg_cta_inv` preservation
/// for `MbarrierWaitParity(epi_bar, 0, pred)` at `wait_pc`.
#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_wait_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (res: (CtaState, CtaState, bool))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc
            == wait_pc as nat,
    ensures
        ({
            let (ps, pr, ready) = res;
            &&& (ready <==> wg_count_false(g.epi.epi_arrived) == 0)
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                ps,
                t,
            )
            &&& (ready ==> cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                pr,
                t,
            ))
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    ctx.lines(),
                    ctx.members,
                    pre,
                    p2,
                    t,
                ) ==> p2 == ps || (ready && p2 == pr))
            &&& wg_cta_inv(ctx, plan, ps, g)
            &&& (ready ==> wg_cta_inv(ctx, plan, pr, g))
            &&& ps.threads[t].pc == pre.threads[t].pc + 1 && pr.threads[t].pc == pre.threads[t].pc
                + 1
            &&& pr.threads[t].p[wg_wait_pred(ctx.lines(), pre.threads[t].pc as usize).id as int]
                == Some(true)
        }),
{
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let a = super::epi_poll::lemma_poll_args(ctx, plan, pre, g, t);
    let ready = a.ready_allowed;
    let (ps, pr) = lemma_wg_mbar_wait_model(cc, pre, a);
    let retry = super::epi_retry::lemma_wait_retry(ctx, plan, pre, g, t);
    assert(retry == ps);
    if ready {
        let frame = super::epi_ready::lemma_ready_frame(ctx, plan, pre, g, t);
        assert(frame == pr);
        super::epi_ready::lemma_ready_epi(ctx, plan, pre, g, t, pr);
        lemma_cons_epi_frame_base(ctx, plan, pre, pr, g, g);
        reveal(wg_cta_inv);
    }
    (ps, pr, ready)
}

} // verus!
