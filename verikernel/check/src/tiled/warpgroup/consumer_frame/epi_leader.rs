//! Store binding and event history for the elected consumer.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_epi_tma_sync::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_geom::*;
use super::epi_tma_issue::*;
use super::epi_tma_service::*;
use super::matrix_inputs::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Existence, determinism, and `wg_cta_inv` preservation for elected `TmaStoreS2G` at `s2g_pc` (`t == 128`).
pub(super) proof fn lemma_store_binding(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
    ensures
        ({
            let lay = plan.layout;
            let c_map_id = plan.epilogue->TmaStoreS2g_c_map_id;
            let c_param_id = plan.epilogue->TmaStoreS2g_c_param_id;
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            (c_map_id as int) < ctx.l.tensor_maps@.len() && (c_param_id as int)
                < ctx.l.params@.len() && ctx.l.params@[c_param_id as int].kind == (
            CoreParamKind::TensorMap { map_id: c_map_id }) && ({
                let m = ctx.l.tensor_maps@[c_map_id as int];
                let sh = buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int);
                let c0 = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int);
                let c1 = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int);
                &&& m.buf_id == lay.out_buf && buffer_dtype_at(&ctx.s, m.buf_id as int)
                    == Storage::Bf16
                &&& (m.buf_id as int) < ctx.s.domain.buffers@.len()
                &&& (match access_at(&ctx.s, m.buf_id as int) {
                    Some(Access::Out) | Some(Access::InOut) => true,
                    _ => false,
                })
                &&& !null_slot_protected_at(&ctx.s, m.buf_id as int)
                &&& m.swizzle == epi_swizzle && m.box_dims@ =~= seq![
                    lay.tile_n as u32,
                    lay.tile_m as u32,
                ]
                &&& m.elem_strides@ =~= seq![1u32, 1u32] && sh =~= seq![
                    lay.m_val as int,
                    lay.n_val as int,
                ]
                &&& 0 <= c0 && c0 + (lay.tile_n as int) <= sh[1] && c0 < 2147483648
                &&& 0 <= c1 && c1 + (lay.tile_m as int) <= sh[0] && c1 < 2147483648
            })
        }),
{
    let lay = plan.layout;
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 128, lay.trips());

    reveal(WgCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(wg_layout_valid);
    reveal(ContractionSpec::valid);
    reveal(WgEvalEnv::valid);
    assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= seq![
        lay.m_val as int,
        lay.n_val as int,
    ]);
    assert(lay.m_val < 2147483648 && lay.n_val < 2147483648) by (nonlinear_arith)
        requires
            lay.m_val > 0,
            lay.n_val > 0,
            (lay.m_val as int) * (lay.n_val as int) * 2 < 4294967296,
    ;
    let cy = ctx.ctx0().coords.cta_y as int;
    let cx = ctx.ctx0().coords.cta_x as int;
    assert((cy + 1) * (lay.tile_m as int) == cy * (lay.tile_m as int) + (lay.tile_m as int) && (cx
        + 1) * (lay.tile_n as int) == cx * (lay.tile_n as int) + (lay.tile_n as int))
        by (nonlinear_arith);
}

#[verifier::rlimit(40)]
pub(super) proof fn lemma_leader_event(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        cons_epi_frame_ok(ctx, plan, pre, post, g, g2),
        plan.epilogue is TmaStoreS2g,
        ({
            let lay = plan.layout;
            let s2g = plan.epilogue->TmaStoreS2g_s2g_pc;
            let bulk = plan.epilogue->TmaStoreS2g_bulk_wait_pc;
            let base = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
                + wg_plan_epi_off(plan) as int;
            &&& s2g <= pre.threads[128].pc <= bulk
            &&& post.threads[128] == spec_with_pc(pre.threads[128], pre.threads[128].pc + 1)
            &&& plan.sym_at@[post.threads[128].pc as int]
                == plan.sym_at@[pre.threads[128].pc as int]
            &&& if pre.threads[128].pc == s2g {
                let ps = post.pending_stores[0];
                &&& g2.epi == EpiGhost { s2g_issued: true, s2g_read_done: false, ..g.epi }
                &&& post.pending_stores.len() == 1 && post.next_bulk_group == pre.next_bulk_group
                &&& ps.issuer == 128 && ps.map_id == plan.epilogue->TmaStoreS2g_c_map_id
                    && ps.smem_addr == base
                &&& ps.total_bytes == plan.epilogue->TmaStoreS2g_epi_bytes && ps.group_id is None
                    && !ps.smem_read_done
                &&& ps.coords == seq![
                    ctx.ctx0().coords.cta_x as int * lay.tile_n as int,
                    ctx.ctx0().coords.cta_y as int * lay.tile_m as int,
                ]
            } else if pre.threads[128].pc == bulk {
                &&& g2.epi == g.epi && g.epi.s2g_retired
                &&& post.pending_stores == pre.pending_stores && post.next_bulk_group
                    == pre.next_bulk_group
            } else {
                &&& g2.epi == EpiGhost { s2g_committed: true, ..g.epi }
                &&& post.pending_stores.len() == 1 && post.pending_stores[0] == PendingTmaStore {
                    group_id: Some(0nat),
                    ..pre.pending_stores[0]
                }
                &&& spec_thread_bulk_group(post.next_bulk_group, 128nat) == 1nat
            }
        }),
        forall|u: int| 128 < u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        post.packed_regs == pre.packed_regs,
        post.smem == pre.smem,
        post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write,
        post.smem_last_reads == pre.smem_last_reads,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.barriers == pre.barriers,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.consumer_cursor == pre.consumer_cursor,
        post.events == pre.events,
        post.global_ideal == pre.global_ideal,
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by {
            let _ = pre.threads[128 + ct];
        }
        if g2.epi.s2g_retired {
            assert(g.epi.s2g_retired && post.pending_stores.len() == 0);
            let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
            assert forall|k: int|
                #![trigger post.events[128][k]]
                #![trigger contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), lay.k_val as nat)]
                0 <= k < elems implies wg_out_bytes_ok(
                ctx,
                plan,
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int),
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int),
                post.events[128][k].bytes,
            ) by {
                assert(wg_keep_bytes(pre.events[128][k].bytes)) by {
                    reveal(wg_keep_bytes);
                }
            }
        } else if g2.epi.s2g_committed {
            assert(g.epi.s2g_issued && !g.epi.s2g_committed && !g.epi.s2g_retired
                && pre.pending_stores.len() == 1);
            assert(post.pending_stores.len() == 1);
            assert(spec_thread_bulk_group(post.next_bulk_group, 128nat) == 1nat);
            assert(pre.pending_stores[0].issuer == 128);
            assert(pre.pending_stores[0].group_id is None);
            assert(post.pending_stores[0] == PendingTmaStore {
                group_id: Some(0nat),
                ..pre.pending_stores[0]
            });
            if g.epi.s2g_read_done {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.pending_stores[0].snapshot_bytes[k]]
                    0 <= k < elems implies {
                    let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (
                    lay.tile_n as int);
                    let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (
                    lay.tile_n as int);
                    &&& wg_out_bytes_ok(
                        ctx,
                        plan,
                        row,
                        col,
                        post.pending_stores[0].snapshot_bytes[k],
                    )
                    &&& post.pending_stores[0].snapshot_ideals[k] == contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    )
                } by {
                    assert(wg_keep_bytes(pre.pending_stores[0].snapshot_bytes[k])) by {
                        reveal(wg_keep_bytes);
                    }
                }
            }
        }
        lemma_epi_memory_frame(ctx, plan, pre, post, g, g2);
        lemma_epi_matrix_frame(ctx, plan, pre, post, g, 128);
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
}

pub(super) proof fn lemma_epi_symbol(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, ct: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= ct < plan.layout.cons_threads(),
        plan.pcs.cons_exit_label_pc < pre.threads[128 + ct].pc < plan.pcs.done_label_pc,
    ensures
        g.cons_iter[ct] == plan.layout.trips(),
        plan.sym_at@[pre.threads[128 + ct].pc as int].matches_thread(
            wg_eval_env(ctx, plan, 128 + ct, plan.layout.trips()),
            pre.threads[128 + ct],
        ),
{
    reveal(wg_cta_inv);
    reveal(wg_cons_inv);
}

} // verus!
