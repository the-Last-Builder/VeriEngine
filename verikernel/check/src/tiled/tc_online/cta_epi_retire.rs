//! Store retirement updates the issuer's byte image and the CTA's ideal image.
use super::cta_ctx::*;
use super::cta_epi_image::*;
use super::cta_epi_inv::*;
use super::cta_epi_queue::*;
use super::cta_epi_read::*;
use super::cta_epi_tail::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use verikernel_model::global_effects::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_retire_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, j: int) -> bool {
    exists|ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members(), pre, post, j, ev)
}

pub open spec fn epi_retire_ghost(g: TcCtaGhost, i: int, base: int) -> TcCtaGhost {
    TcCtaGhost {
        epi: TcEpiGhost {
            store_retired: g.epi.store_retired.update(i, true),
            store_ev_base: g.epi.store_ev_base.update(i, base),
            ..g.epi
        },
        ..g
    }
}

pub open spec fn epi_writes(ctx: TcCtaCtx, pre: CtaState, j: int, w: int, d: int) -> Seq<
    MemoryEvent,
> {
    let ps = pre.pending_stores[j];
    Seq::new(
        4096,
        |k: int|
            MemoryEvent {
                step_index: pre.events[0].len() + k as nat,
                pc: ps.issue_pc,
                is_write: true,
                addr: cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members()[0],
                    ctx.sp().out_buf,
                    tc_out_pos(ctx, w, d, k),
                ),
                width: 2,
                bytes: ps.snapshot_bytes[k],
            },
    )
}

pub proof fn lemma_epi_mem(mem: Map<int, int>, ev: Seq<MemoryEvent>)
    requires
        spec_mem_well_formed(mem),
        forall|i: int| 0 <= i < ev.len() ==> valid_event_data(#[trigger] ev[i]),
    ensures
        spec_mem_well_formed(apply_events_to_mem(mem, ev)),
    decreases ev.len(),
{
    if ev.len() > 0 {
        lemma_epi_mem(mem, ev.drop_last());
        let e = ev.last();
        assert(valid_event_data(e));
        vstd::set_lib::lemma_int_range(e.addr, e.addr + e.width);
        let m = apply_events_to_mem(mem, ev);
        assert forall|a: int| #[trigger] m.dom().contains(a) implies 0 <= a < 18446744073709551616
            && 0 <= m[a] < 256 by {
            if e.is_write && e.addr <= a < e.addr + e.width {
                assert(m[a] == e.bytes[a - e.addr]);
            } else {
                assert(apply_events_to_mem(mem, ev.drop_last()).dom().contains(a));
            }
        }
    }
}

pub proof fn lemma_epi_retire_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, j: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= j < pre.pending_stores.len(),
        pre.pending_stores[j].smem_read_done,
        g.epi.stores_committed,
    ensures
        epi_retire_step(ctx, pre, post, j),
        cta_state_shapes(post, ctx.n_threads()),
        post.pending_stores.len() + 1 == pre.pending_stores.len(),
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(epi_valid_snapshot);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_map(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let (w, d) = lemma_epi_at(ctx, pre, g, j);
    let ps = pre.pending_stores[j];
    let ev = epi_writes(ctx, pre, j, w, d);
    let m = ctx.l.tensor_maps@[ps.map_id as int];
    vstd::set_lib::lemma_int_range(0, 4096);
    let gi = Map::new(
        pre.global_ideal.dom().union(
            vstd::set_lib::set_int_range(0, 4096).map(|k: int| ev[k].addr),
        ),
        |a: int|
            if exists|k: int| 0 <= k < 4096 && (#[trigger] ev[k]).addr == a {
                let k = choose|k: int| 0 <= k < 4096 && (#[trigger] ev[k]).addr == a;
                ps.snapshot_ideals[k]
            } else {
                pre.global_ideal[a]
            },
    );
    let post = CtaState {
        threads: pre.threads.update(
            0,
            ThreadState { mem: apply_events_to_mem(pre.threads[0].mem, ev), ..pre.threads[0] },
        ),
        events: pre.events.update(0, pre.events[0] + ev),
        global_ideal: gi,
        pending_stores: pre.pending_stores.remove(j),
        ..pre
    };
    assert forall|k: int| 0 <= k < 4096 implies {
        let p = tma_global_pos(m.box_dims@, m.elem_strides@, ps.coords, k);
        &&& p == tc_out_pos(ctx, w, d, k)
        &&& gi.get((#[trigger] ev[k]).addr) == Some(ps.snapshot_ideals[k])
    } by {
        lemma_epi_position_at(ctx, w, d, k);
        let a = ev[k].addr;
        assert(exists|i: int| 0 <= i < 4096 && (#[trigger] ev[i]).addr == a);
        let i = choose|i: int| 0 <= i < 4096 && (#[trigger] ev[i]).addr == a;
        if i != k {
            lemma_epi_distinct(ctx, (w, d, i), (w, d, k));
            assert(false);
        }
        assert(vstd::set_lib::set_int_range(0, 4096).contains(k));
        assert(vstd::set_lib::set_int_range(0, 4096).map(|k: int| ev[k].addr).contains(a));
        assert(gi.dom().contains(a));
    }
    assert(cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members(), pre, post, j, ev)) by {
        reveal(cta_step_tma_retire);
        reveal(epi_valid_snapshot);
    }
    post
}

pub proof fn lemma_tma_store_progress_exists(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (post:
    CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        pre.pending_stores.len() > 0,
        pre.pending_stores[0].smem_read_done ==> pre.pending_stores[0].group_id is Some,
    ensures
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
        ),
        (epi_read_step(ctx, pre, post, 0) && post.pending_stores[0].smem_read_done
            && !pre.pending_stores[0].smem_read_done && post.pending_stores.len()
            == pre.pending_stores.len()) || (epi_retire_step(ctx, pre, post, 0)
            && post.pending_stores.len() + 1 == pre.pending_stores.len()),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(cta_step);
    if pre.pending_stores[0].smem_read_done {
        reveal(tc_inv_pending);
        assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        lemma_epi_retire_next(ctx, pre, g, 0)
    } else {
        lemma_epi_read_next(ctx, pre, g, 0)
    }
}

pub proof fn lemma_epi_retire_queue(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    j: int,
    wd: (int, int),
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= j < pre.pending_stores.len(),
        g.epi.bar1_done,
        g.q_phase is ReusedForO,
        epi_at(ctx, g, pre.pending_stores[j], wd.0, wd.1),
        epi_tail(ctx, pre, post),
        post.next_bulk_group == pre.next_bulk_group,
        post.pending_stores == pre.pending_stores.remove(j),
    ensures
        ({
            let g2 = epi_retire_ghost(g, epi_index(ctx, wd.0, wd.1), pre.events[0].len() as int);
            tc_inv_pending(ctx, post, g2) && epi_queue(ctx, post, g2)
        }),
{
    hide(epi_valid_snapshot);
    reveal(tc_inv_shapes);
    reveal(tc_inv_pending);
    reveal(tc_epi_local_inv);
    let (w, d) = wd;
    lemma_epi_index(ctx, w, d);
    let i = epi_index(ctx, w, d);
    let g2 = epi_retire_ghost(g, i, pre.events[0].len() as int);
    let p = post.pending_stores;
    lemma_epi_removed(pre.pending_stores, j);
    assert forall|k: int| #![trigger p[k]] 0 <= k < p.len() implies epi_present(ctx, g2, p[k]) by {
        let q = if k < j {
            k
        } else {
            k + 1
        };
        assert(p[k] == pre.pending_stores[q]);
        let (u, v) = lemma_epi_at(ctx, pre, g, q);
        lemma_epi_index(ctx, u, v);
        assert(pre.pending_stores[q].smem_addr != pre.pending_stores[j].smem_addr);
        assert(i != epi_index(ctx, u, v));
        assert(epi_at(ctx, g2, p[k], u, v));
    }
    assert forall|ti: int|
        0 <= ti < ctx.geo().n_wgs * ctx.geo().d_halves implies #[trigger] epi_item(
        post.pending_stores,
        ctx.arena_base(),
        g2.epi.stores_issued,
        g2.epi.store_read,
        g2.epi.store_retired,
        ti,
    ) by {
        lemma_epi_ledger(ctx, pre, g, ti);
        let a = ctx.arena_base() + 8192 * ti;
        assert(epi_has(pre.pending_stores, a) == (ti < g.epi.stores_issued
            && !g.epi.store_retired[ti]));
        assert(epi_has(p, a) == (epi_has(pre.pending_stores, a) && ti != i));
    }
    assert(epi_ledger(
        ctx,
        post.pending_stores,
        g2.epi.stores_issued,
        g2.epi.store_read,
        g2.epi.store_retired,
    ));
    lemma_epi_change(ctx, pre, post, g, g2);
}

} // verus!
