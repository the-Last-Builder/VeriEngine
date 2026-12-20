//! Scalar store history and non-store epilogue steps.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_geom::WgCvtCtx;
use super::epi_global_store::*;
use super::epi_output_ok::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::global_address::*;

verus! {

/// Preservation of `wg_cta_inv` across any `GlobalStore` epilogue step (`cons_exit_label_pc < pc < done_label_pc`).
pub proof fn lemma_global_intro(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        plan.epilogue is GlobalStore,
        g.bar_done,
        ({
            let lay = plan.layout;
            let n = ctx.n_threads();
            let cth = lay.cons_threads();
            let stores = plan.epilogue->GlobalStore_stores@;
            &&& g.epi.warps_done.len() == 4 * (lay.cons_wgs as nat)
            &&& g.epi.fenced.len() == cth && g.epi.epi_arrived.len() == cth
            &&& g.epi.stores_done.len() == cth && g.epi.store_ev_idx.len() == cth
            &&& (!g.bar_done ==> st.global_ideal == Map::<int, Cut>::empty())
            &&& (forall|t: int| 1 <= t < 128 ==> (#[trigger] st.events[t]).len() == 0)
            &&& (forall|i: int|
                0 <= i < st.events[0].len() ==> {
                    let e = #[trigger] st.events[0][i];
                    &&& valid_event_data(e) && !e.is_write
                    &&& exists|rb: u32, rp: Shape|
                        rb != lay.out_buf && readable_buffer(&ctx.s, rb as int)
                            && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
                })
            &&& st.pending_stores.len() == 0
            &&& st.smem_last_write == Map::<int, (nat, nat)>::empty()
            &&& st.smem_unpublished_generic == Map::<int, nat>::empty()
            &&& (forall|a: int| #[trigger]
                st.global_ideal.dom().contains(a) ==> exists|ct: int, k: nat|
                    #![trigger wg_cell_coord(ctx, plan, ct, k as int)]
                    0 <= ct < cth && k < g.epi.stores_done[ct] && a == cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.ctx0(),
                        lay.out_buf,
                        seq![
                            wg_cell_coord(ctx, plan, ct, k as int).0,
                            wg_cell_coord(ctx, plan, ct, k as int).1,
                        ],
                    ))
            &&& (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() ==> {
                    let t2 = 128 + ct2;
                    let sd = #[trigger] g.epi.stores_done[ct2];
                    &&& sd <= lay.num_acc() && st.events[t2].len() == sd
                    &&& (forall|j: int|
                        0 <= j < stores.len() ==> (j < sd <==> st.threads[t2].pc > (
                        #[trigger] stores[j]).pc))
                    &&& (forall|j: nat|
                        j < sd ==> {
                            let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
                            let addr2 = cell_address(
                                &ctx.s,
                                &ctx.inp,
                                ctx.ctx0(),
                                lay.out_buf,
                                seq![r2, c2],
                            );
                            &&& #[trigger] g.epi.store_ev_idx[ct2].dom().contains(j)
                            &&& g.epi.store_ev_idx[ct2][j] == j as int
                            &&& st.events[t2][j as int].is_write && st.events[t2][j as int].addr
                                == addr2
                            &&& st.events[t2][j as int].width == lay.elem_bytes() as nat
                            &&& wg_out_bytes_ok(ctx, plan, r2, c2, st.events[t2][j as int].bytes)
                            &&& st.global_ideal.get(addr2) == Some(
                                contraction_exact_cut(
                                    &ctx.inp,
                                    lay.lhs_buf as int,
                                    lay.rhs_buf as int,
                                    Seq::empty(),
                                    r2,
                                    c2,
                                    lay.k_val as nat,
                                ),
                            )
                        })
                })
        }),
    ensures
        wg_epi_inv(ctx, plan, st, g),
{
    hide(wg_out_bytes_ok);
    reveal(wg_epi_inv);
}

pub(super) proof fn lemma_global_alu(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue is GlobalStore,
        plan.pcs.cons_exit_label_pc < pre.threads[t].pc < plan.pcs.done_label_pc,
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
        forall|i: int|
            0 <= i < plan.epilogue->GlobalStore_stores@.len() ==> (
            #[trigger] plan.epilogue->GlobalStore_stores@[i]).pc != pre.threads[t].pc,
    ensures
        wg_cta_inv(ctx, plan, post, g),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let stores = match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => stores@,
        _ => Seq::empty(),
    };
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
    assert(wg_sym_file_wf(lay, 0, plan.sym_at@[pc]) && ctx.lines()[pc] is Inst && !(
    ctx.lines()[pc]->Inst_inst is MovF32) && wg_step_sym_inst(
        lay,
        0,
        None,
        plan.sym_at@[pc],
        ctx.lines()[pc]->Inst_inst,
        plan.sym_at@[pc + 1],
    )) by {
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t])
        && wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pc]->Inst_inst)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_cons_inv);
        reveal(cta_step_single_thread);
        assert(128 + ct == t);
        let _ = pre.threads[128 + ct];
    }
    let sc = WgSymStepCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members,
        env: wg_eval_env(ctx, plan, t, lay.trips()),
        c_param_id: None,
        t,
    };
    lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1], post);
    assert(post.ideal_regs =~= pre.ideal_regs);
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        assert(128 + ct == t && post.threads[t].pc == (pc + 1) as nat && post.threads[t].f
            == pre.threads[t].f);
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
    assert(wg_epi_inv(ctx, plan, post, g)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert forall|j: int| 0 <= j < stores.len() implies (post.threads[t].pc > (
        #[trigger] stores[j]).pc <==> pre.threads[t].pc > stores[j].pc) by {
            assert(stores[j].pc as int != pc);
        }
    }
    reveal(wg_cta_inv);
}

} // verus!
