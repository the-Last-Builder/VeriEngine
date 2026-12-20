//! Committed store retirement, including arbitrary service order and issuer memory updates.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_remove::*;
use super::prefetch_step_epi_snapshot::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_epi_write::*;
use super::prefetch_step_frame::*;
use super::tma_epi_retire::*;
use super::tma_epi_types::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

spec fn pf_retire(se: PfStepEnv, a: CtaState, b: CtaState, i: int, evs: Seq<MemoryEvent>) -> bool {
    cta_step_tma_retire(&se.rc.s, &se.rc.l, &se.rc.inp, se.contexts, a, b, i, evs)
}

proof fn lemma_pf_retire_raw(
    se: PfStepEnv,
    sp: PfStepPair,
    idx: int,
    evs: Seq<MemoryEvent>,
    blk: int,
    g: PrefetchGhost,
)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(sp.pre, se.contexts.len()),
        cta_threads_well_formed(sp.pre),
        se.rc.lay.is_tma_epi(),
        0 <= blk < se.rc.lay.n_blks,
        0 <= idx < sp.pre.pending_stores.len(),
        pf_pending_block(se.rc, g, sp.pre.pending_stores[idx], blk),
        pf_retire(se, sp.pre, sp.post, idx, evs),
    ensures
        pf_write_frame(sp),
        cta_threads_well_formed(sp.post),
        sp.post.pending_stores == sp.pre.pending_stores.remove(idx),
        sp.post.events[0] == sp.pre.events[0] + evs,
        evs.len() == 4096,
        sp.post.threads[0] == (ThreadState {
            mem: apply_events_to_mem(sp.pre.threads[0].mem, evs),
            ..sp.pre.threads[0]
        }),
        forall|u: int|
            #![trigger sp.post.threads[u]]
            #![trigger sp.post.events[u]]
            0 < u < 128 ==> sp.post.threads[u] == sp.pre.threads[u] && sp.post.events[u]
                == sp.pre.events[u],
        forall|k: int|
            0 <= k < 4096 ==> {
                let e = #[trigger] evs[k];
                &&& e.is_write && e.addr == pf_block_addr(se.rc, blk, k) && e.width == 2
                    && valid_event_data(e)
                &&& pf_retired_cell(se.rc, sp.post, blk, k, sp.pre.events[0].len())
            },
        forall|x: int|
            pf_outside_block(se.rc, blk, x) ==> (#[trigger] sp.post.global_ideal.get(x))
                == sp.pre.global_ideal.get(x),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let ps = a.pending_stores[idx];
    let bx = pf_box(rc, blk);
    lemma_pf_box_layout(rc, blk);
    lemma_pf_output_layout(rc);
    assert(ps.smem_read_done && evs.len() == 4096 && b.events[0] == a.events[0] + evs
        && b.threads[0] == (ThreadState {
        mem: apply_events_to_mem(a.threads[0].mem, evs),
        ..a.threads[0]
    }) && pf_write_frame(sp)) by {
        reveal(cta_step_tma_retire);
        lemma_tma_epi_global_pos(bx, rc.l.tensor_maps@[ps.map_id as int], ps.coords, 0);
    }
    assert forall|k: int| 0 <= k < 4096 implies {
        let ga = cell_address(
            &rc.s,
            &rc.inp,
            rc.ctx0,
            rc.lay.out_buf,
            #[trigger] bx.global_pos(k / 64, k % 64),
        );
        &&& ga == pf_block_addr(rc, blk, k) && 0 <= ga && ga + 2 <= 18446744073709551616
        &&& ps.snapshot_bytes[k].len() == 2 && 0 <= ps.snapshot_bytes[k][0] < 256 && 0
            <= ps.snapshot_bytes[k][1] < 256
    } by {
        lemma_pf_cell_address(rc, k / 64, 64 * blk + k % 64);
        reveal(pf_out_cell_ok);
    }
    assert forall|k: int| 0 <= k < 4096 implies (#[trigger] ps.snapshot_bytes[k]).len() == 2 && 0
        <= ps.snapshot_bytes[k][0] < 256 && 0 <= ps.snapshot_bytes[k][1] < 256 by {
        reveal(pf_out_cell_ok);
    }
    lemma_tma_epi_store_retire_extract(pf_epi_ctx(se), a, b, idx, bx);
    assert forall|k: int| 0 <= k < 4096 implies {
        let e = #[trigger] evs[k];
        &&& e.is_write && e.addr == pf_block_addr(rc, blk, k) && e.width == 2 && valid_event_data(e)
        &&& pf_retired_cell(rc, b, blk, k, a.events[0].len())
    } by {
        let e = evs[k];
        assert(e == b.events[0][a.events[0].len() as int + k]);
        assert(e.bytes == ps.snapshot_bytes[k]);
        lemma_pf_cell_address(rc, k / 64, 64 * blk + k % 64);
        assert forall|j: int| 0 <= j < 2 implies 0 <= #[trigger] e.bytes[j] < 256 by {}
    }
    assert forall|x: int| pf_outside_block(rc, blk, x) implies (#[trigger] b.global_ideal.get(x))
        == a.global_ideal.get(x) by {
        assert forall|k: int| 0 <= k < bx.box_elems() implies x != cell_address(
            &rc.s,
            &rc.inp,
            rc.ctx0,
            rc.lay.out_buf,
            #[trigger] bx.global_pos(k / 64, k % 64),
        ) by {
            assert(x != pf_block_addr(rc, blk, k));
        }
    }
}

proof fn lemma_pf_retire_events(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    evs: Seq<MemoryEvent>,
    blk: int,
)
    requires
        pf_step_env_ok(se),
        se.rc.lay == plan.lay,
        plan.flavor is WgmmaTmaEpi,
        pf_events_inv(se, plan, gp.g, sp.pre),
        pf_epi_shapes_inv(se.rc, gp.g),
        gp.g2 == pf_retire_ghost(gp.g, blk, sp.pre.events[0].len()),
        0 <= blk < se.rc.lay.n_blks,
        se.rc.lay.is_tma_epi(),
        !gp.g.epi_store_retired[blk],
        sp.post.pending_loads.len() == 0,
        sp.post.events[0] == sp.pre.events[0] + evs,
        evs.len() == 4096,
        sp.post.threads[0] == (ThreadState {
            mem: apply_events_to_mem(sp.pre.threads[0].mem, evs),
            ..sp.pre.threads[0]
        }),
        forall|u: int|
            #![trigger sp.post.threads[u]]
            #![trigger sp.post.events[u]]
            0 < u < 128 ==> sp.post.threads[u] == sp.pre.threads[u] && sp.post.events[u]
                == sp.pre.events[u],
        forall|k: int|
            0 <= k < 4096 ==> {
                let e = #[trigger] evs[k];
                e.is_write && e.addr == pf_block_addr(se.rc, blk, k) && e.width == 2
                    && valid_event_data(e)
            },
        forall|x: int|
            pf_outside_block(se.rc, blk, x) ==> (#[trigger] sp.post.global_ideal.get(x))
                == sp.pre.global_ideal.get(x),
    ensures
        pf_events_inv(se, plan, gp.g2, sp.post),
        pf_epi_mem_frame(se.rc, sp),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let g = gp.g;
    let h = gp.g2;
    lemma_pf_output_layout(rc);
    assert forall|u: int, x: int|
        0 <= u < 128 && (forall|r: int, c: int|
            pf_in_tile(rc, r, c) ==> {
                let ga = #[trigger] pf_local_addr(rc, r, c);
                x != ga && x != ga + 1
            }) implies (#[trigger] b.threads[u].mem.get(x)) == a.threads[u].mem.get(x) by {
        if u == 0 {
            assert forall|k: int| 0 <= k < evs.len() implies x < (#[trigger] evs[k]).addr || x
                >= evs[k].addr + evs[k].width by {
                assert(evs[k].addr == pf_local_addr(rc, k / 64, 64 * blk + k % 64));
            }
            lemma_pf_write_bytes(a.threads[0].mem, evs, x);
        }
    }
    assert forall|u: int, i: int|
        0 <= u < 128 && 0 <= i < a.events[u].len() && #[trigger] pf_write_owner(
            g,
            plan,
            u,
            i,
        ) implies pf_write_owner(h, plan, u, i) by {
        let j = choose|j: int|
            0 <= j < rc.lay.n_blks && (#[trigger] g.epi_store_retired[j]) && g.epi_store_ev_base[j]
                <= i < g.epi_store_ev_base[j] + 4096;
        assert(h.epi_store_retired[j] && h.epi_store_ev_base[j] == g.epi_store_ev_base[j]);
    }
    assert(h.epi_store_retired[blk] && h.epi_store_ev_base[blk] == a.events[0].len());
    assert forall|i: int| a.events[0].len() <= i < b.events[0].len() implies {
        let e = #[trigger] b.events[0][i];
        e.is_write && valid_event_data(e) && pf_write_owner(h, plan, 0, i)
    } by {
        assert(b.events[0][i] == evs[i - a.events[0].len()]);
    }
    assert forall|x: int|
        (#[trigger] b.global_ideal.dom().contains(x)) && !a.global_ideal.dom().contains(
            x,
        ) implies pf_tile_addr(rc, x) by {
        assert(!pf_outside_block(rc, blk, x)) by {
            assert(b.global_ideal.get(x) != a.global_ideal.get(x));
        }
        let k = choose|k: int| 0 <= k < 4096 && x == #[trigger] pf_block_addr(rc, blk, k);
        assert(x == pf_out_cell_addr(rc, pf_row(rc, k / 64), pf_col(rc, 64 * blk + k % 64)));
    }
    lemma_pf_write_events(se, plan, gp, sp, 0);
}

proof fn lemma_pf_retire_preserve(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    item: (int, Seq<MemoryEvent>),
) -> (h: PrefetchGhost)
    requires
        pf_epi_entry(se, p, plan, g, sp.pre, 0),
        0 <= item.0 < sp.pre.pending_stores.len(),
        pf_retire(se, sp.pre, sp.post, item.0, item.1),
    ensures
        pf_cta_inv(se, plan, h, sp.post),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let (idx, evs) = item;
    let blk = lemma_pf_queue_entry(se, plan, g, a, idx);
    lemma_pf_epi_entry(se, p, plan, g, a, 0);
    lemma_pf_box_layout(rc, blk);
    lemma_pf_retire_raw(se, sp, idx, evs, blk, g);
    let base = a.events[0].len();
    let h = pf_retire_ghost(g, blk, base);
    let gp = PfGhostPair { g, g2: h };
    lemma_pf_stores(se, plan, g, a);
    lemma_pf_remove(rc, g, a.pending_stores, idx, blk, base);
    assert forall|k: int| 0 <= k < 4096 implies #[trigger] pf_retired_cell(rc, b, blk, k, base) by {
        assert(evs[k].is_write);
    }
    lemma_pf_retired_append(rc, g, sp, blk);
    lemma_pf_stores(se, plan, h, b);
    assert(pf_epi_tma_stores_inv(se, plan, h, b));
    lemma_pf_retire_events(se, plan, gp, sp, evs, blk);
    lemma_pf_async_smem(se, plan, gp, sp);
    assert(pf_epi_scalar_inv(se, plan, h, b)) by {
        reveal(pf_epi_scalar_inv);
    }
    lemma_pf_write_finish(se, p, plan, gp, sp, 0);
    h
}

/// A committed snapshot may retire at any queue index, independently of the issue order.
pub proof fn lemma_pf_tma_retire_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    idx: int,
) -> (res: (CtaState, PrefetchGhost, Seq<MemoryEvent>))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        plan.lay == se.rc.lay && plan.cs == se.rc.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1,
        0 <= idx < pre.pending_stores.len(),
        pre.pending_stores[idx].smem_read_done,
        pre.pending_stores[idx].group_id is Some,
    ensures
        ({
            let rc = se.rc;
            &&& cta_step_tma_retire(&rc.s, &rc.l, &rc.inp, se.contexts, pre, res.0, idx, res.2)
            &&& cta_step(
                &rc.s,
                &rc.l,
                &rc.inp,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                pre,
                res.0,
            )
            &&& pf_cta_inv(se, plan, res.1, res.0)
            &&& forall|b: CtaState, evs: Seq<MemoryEvent>| #[trigger]
                cta_step_tma_retire(&rc.s, &rc.l, &rc.inp, se.contexts, pre, b, idx, evs)
                    ==> exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, b)
        }),
{
    let rc = se.rc;
    let blk = lemma_pf_queue_entry(se, plan, g, pre, idx);
    assert(se.contexts.len() > 0) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_epi_entry(se, p, plan, g, pre, 0);
    lemma_pf_box_layout(rc, blk);
    let bx = pf_box(rc, blk);
    assert forall|k: int, j: int| 0 <= k < 4096 && 0 <= j < 4096 && k != j implies cell_address(
        &rc.s,
        &rc.inp,
        rc.ctx0,
        rc.lay.out_buf,
        #[trigger] bx.global_pos(k / 64, k % 64),
    ) != cell_address(
        &rc.s,
        &rc.inp,
        rc.ctx0,
        rc.lay.out_buf,
        #[trigger] bx.global_pos(j / 64, j % 64),
    ) by {
        if pf_block_addr(rc, blk, k) == pf_block_addr(rc, blk, j) {
            lemma_pf_block_unique(rc, blk, k, blk, j);
        }
    }
    let (post, evs) = lemma_tma_epi_store_retire_exists(pf_epi_ctx(se), pre, idx, bx);
    assert(pf_retire(se, pre, post, idx, evs));
    let h = lemma_pf_retire_preserve(se, p, plan, g, PfStepPair { pre, post }, (idx, evs));
    assert forall|b: CtaState, w: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&rc.s, &rc.l, &rc.inp, se.contexts, pre, b, idx, w) implies exists|
        h2: PrefetchGhost,
    |
        pf_cta_inv(se, plan, h2, b) by {
        assert(pf_retire(se, pre, b, idx, w));
        let h2 = lemma_pf_retire_preserve(se, p, plan, g, PfStepPair { pre, post: b }, (idx, w));
        assert(pf_cta_inv(se, plan, h2, b));
    }
    (post, h, evs)
}

} // verus!
