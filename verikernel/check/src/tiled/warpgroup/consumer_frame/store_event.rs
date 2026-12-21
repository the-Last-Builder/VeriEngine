//! Preserve output cell ownership across a scalar store.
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

use super::cons_epi_global::*;
use super::global_address::*;

verus! {

#[verifier::rlimit(60)]
pub proof fn lemma_store_event(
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
        ({
            let lay = plan.layout;
            let ct = t - 128;
            let k = g.epi.stores_done[ct] as int;
            let ev = post.events[t][k];
            let (r, j) = wg_cell_coord(ctx, plan, ct, k);
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r, j]);
            let stores = plan.epilogue->GlobalStore_stores@;
            &&& 0 <= k < stores.len() && stores[k].pc == pre.threads[t].pc
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u])
            &&& pre.events[t].len() == k && post.events[t] == pre.events[t].push(ev) && (forall|
                u: int,
            |
                0 <= u < ctx.n_threads() && u != t ==> post.events[u] == pre.events[u])
            &&& ev.is_write && ev.addr == ga && ev.width == lay.elem_bytes()
            &&& wg_out_bytes_ok(ctx, plan, r, j, ev.bytes)
            &&& post.global_ideal == pre.global_ideal.insert(
                ga,
                contraction_exact_cut(
                    &ctx.inp,
                    lay.lhs_buf as int,
                    lay.rhs_buf as int,
                    Seq::empty(),
                    r,
                    j,
                    lay.k_val as nat,
                ),
            )
            &&& post.pending_stores == pre.pending_stores && post.smem_last_write
                == pre.smem_last_write
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
        }),
    ensures
        ({
            let ct = t - 128;
            let k = g.epi.stores_done[ct] as int;
            let epi2 = EpiGhost {
                stores_done: g.epi.stores_done.update(ct, (k + 1) as nat),
                store_ev_idx: g.epi.store_ev_idx.update(
                    ct,
                    g.epi.store_ev_idx[ct].insert(k as nat, k),
                ),
                ..g.epi
            };
            let g2 = WgGhost { epi: epi2, ..g };
            wg_epi_inv(ctx, plan, post, g2)
        }),
{
    hide(wg_out_bytes_ok);
    hide(wg_cell_coord);
    hide(cell_address);
    hide(contraction_exact_cut);
    hide(event_at);
    hide(valid_event_data);
    lemma_cons_wg_pc_order(ctx, plan);
    assert(wg_epi_inv(ctx, plan, pre, g) && pre.events.len() == ctx.n_threads() && pre.threads.len()
        == ctx.n_threads()) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    reveal(wg_epi_inv);
    let lay = plan.layout;
    let ct = t - 128;
    let k = g.epi.stores_done[ct] as int;
    let ev = post.events[t][k];
    let (r, j) = wg_cell_coord(ctx, plan, ct, k);
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r, j]);
    let stores = plan.epilogue->GlobalStore_stores@;
    let epi2 = EpiGhost {
        stores_done: g.epi.stores_done.update(ct, (k + 1) as nat),
        store_ev_idx: g.epi.store_ev_idx.update(ct, g.epi.store_ev_idx[ct].insert(k as nat, k)),
        ..g.epi
    };
    let g2 = WgGhost { epi: epi2, ..g };
    assert(stores.len() == lay.num_acc() && (forall|i: int|
        0 < i < stores.len() ==> stores[i - 1].pc < (#[trigger] stores[i]).pc)) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert forall|a2: int| #[trigger] post.global_ideal.dom().contains(a2) implies exists|
        ct2: int,
        k2: nat,
    |
        #![trigger wg_cell_coord(ctx, plan, ct2, k2 as int)]
        0 <= ct2 < lay.cons_threads() && k2 < g2.epi.stores_done[ct2] && a2 == cell_address(
            &ctx.s,
            &ctx.inp,
            ctx.ctx0(),
            lay.out_buf,
            seq![
                wg_cell_coord(ctx, plan, ct2, k2 as int).0,
                wg_cell_coord(ctx, plan, ct2, k2 as int).1,
            ],
        ) by {
        if a2 == ga {
            let _ = wg_cell_coord(ctx, plan, ct, k);
            assert(0 <= ct < lay.cons_threads() && (k as nat) < g2.epi.stores_done[ct]);
        } else {
            assert(pre.global_ideal.dom().contains(a2));
            let (ct2, k2) = choose|ct2: int, k2: nat|
                #![trigger wg_cell_coord(ctx, plan, ct2, k2 as int)]
                0 <= ct2 < lay.cons_threads() && k2 < g.epi.stores_done[ct2] && a2 == cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.ctx0(),
                    lay.out_buf,
                    seq![
                        wg_cell_coord(ctx, plan, ct2, k2 as int).0,
                        wg_cell_coord(ctx, plan, ct2, k2 as int).1,
                    ],
                );
            assert(k2 < g2.epi.stores_done[ct2]);
        }
    }
    assert forall|ct2: int| 0 <= ct2 < lay.cons_threads() implies {
        let t2 = 128 + ct2;
        let sd = #[trigger] g2.epi.stores_done[ct2];
        &&& sd <= lay.num_acc() && post.events[t2].len() == sd
        &&& (forall|j: int|
            0 <= j < stores.len() ==> (j < sd <==> post.threads[t2].pc > (#[trigger] stores[j]).pc))
        &&& (forall|j: nat|
            j < sd ==> {
                let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
                let addr2 = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r2, c2]);
                &&& #[trigger] g2.epi.store_ev_idx[ct2].dom().contains(j)
                &&& g2.epi.store_ev_idx[ct2][j] == j as int
                &&& post.events[t2][j as int].is_write && post.events[t2][j as int].addr == addr2
                &&& post.events[t2][j as int].width == lay.elem_bytes() as nat
                &&& wg_out_bytes_ok(ctx, plan, r2, c2, post.events[t2][j as int].bytes)
                &&& post.global_ideal.get(addr2) == Some(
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
    } by {
        let t2 = 128 + ct2;
        let sd = g2.epi.stores_done[ct2];
        assert(128 <= t2 < ctx.n_threads());
        assert(g.epi.stores_done[ct2] <= lay.num_acc());
        if ct2 == ct {
            assert(sd == k + 1 && post.events[t2] == pre.events[t2].push(ev));
        } else {
            assert(sd == g.epi.stores_done[ct2]);
            assert(post.threads[t2] == pre.threads[t2] && post.events[t2] == pre.events[t2]);
        }
        assert(sd <= lay.num_acc() && post.events[t2].len() == sd);
        assert forall|j: int| 0 <= j < stores.len() implies (j < sd <==> post.threads[t2].pc > (
        #[trigger] stores[j]).pc) by {
            if ct2 == ct {
                if j < k {
                    assert(stores[j].pc < stores[k].pc) by {
                        lemma_stores_strict(stores, j, k);
                    }
                } else if j > k {
                    assert(stores[k].pc < stores[j].pc) by {
                        lemma_stores_strict(stores, k, j);
                    }
                }
            } else {
                assert(j < g.epi.stores_done[ct2] <==> pre.threads[t2].pc > stores[j].pc);
            }
        }
        assert forall|j: nat| j < sd implies {
            let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
            let addr2 = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r2, c2]);
            &&& #[trigger] g2.epi.store_ev_idx[ct2].dom().contains(j)
            &&& g2.epi.store_ev_idx[ct2][j] == j as int
            &&& post.events[t2][j as int].is_write && post.events[t2][j as int].addr == addr2
            &&& post.events[t2][j as int].width == lay.elem_bytes() as nat
            &&& wg_out_bytes_ok(ctx, plan, r2, c2, post.events[t2][j as int].bytes)
            &&& post.global_ideal.get(addr2) == Some(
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
        } by {
            if ct2 == ct && j == k as nat {
                assert(post.events[t][k] == ev);
                assert(g2.epi.store_ev_idx[ct2].dom().contains(j));
                assert(post.global_ideal.dom().contains(ga));
            } else {
                let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
                let addr2 = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r2, c2]);
                assert(j < g.epi.stores_done[ct2]);
                assert(g.epi.store_ev_idx[ct2].dom().contains(j) && post.events[t2][j as int]
                    == pre.events[t2][j as int]);
                assert(g.epi.store_ev_idx[ct2][j] == j as int);
                assert(g2.epi.store_ev_idx[ct2].get(j) == g.epi.store_ev_idx[ct2].get(j));
                if addr2 == ga {
                    lemma_unique_cell(ctx, plan, ct, k, ct2, j as int);
                }
                assert(post.global_ideal.get(addr2) == pre.global_ideal.get(addr2));
            }
        }
    }
    assert forall|u: int| 0 <= u < 128 implies #[trigger] post.events[u] == pre.events[u] by {}
    assert(post.events[0] == pre.events[0]);
    lemma_global_intro(ctx, plan, post, g2);
}

} // verus!
