//! TMA snapshot and asynchronous read transition, independent of commit ordering.
use super::cta_ctx::*;
use super::cta_epi_frame::*;
use super::cta_epi_image::*;
use super::cta_epi_inv::*;
use super::cta_epi_queue::*;
use super::cta_epi_tail::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use verikernel_model::effects::element;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_read_ghost(g: TcCtaGhost, i: int) -> TcCtaGhost {
    TcCtaGhost { epi: TcEpiGhost { store_read: g.epi.store_read.update(i, true), ..g.epi }, ..g }
}

pub open spec fn epi_read_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, j: int) -> bool {
    exists|b: Seq<Seq<int>>, v: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, j, b, v)
}

pub open spec fn epi_read_element(
    ctx: TcCtaCtx,
    pre: CtaState,
    j: int,
    k: int,
    b: Seq<int>,
    iv: Cut,
) -> bool {
    let ps = pre.pending_stores[j];
    let m = ctx.l.tensor_maps@[ps.map_id as int];
    let d = buffer_dtype_at(&ctx.s, m.buf_id as int);
    let w = element::width(d);
    let phys = tma_swizzle_addr(ps.smem_addr + k * (w as int), m.swizzle);
    &&& ps.smem_addr <= phys && phys + w <= ps.smem_addr + ps.total_bytes
    &&& spec_bytes_initialized(pre.smem, phys, w)
    &&& b == Seq::new(w, |x: int| pre.smem[phys + x])
    &&& smem_ideal_typed(d, pre.smem_ideal, phys) == Some(iv)
}

proof fn lemma_epi_snapshot_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    j: int,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
)
    requires
        0 <= j < pre.pending_stores.len(),
        !pre.pending_stores[j].smem_read_done,
        ({
            let ps = pre.pending_stores[j];
            let m = ctx.l.tensor_maps@[ps.map_id as int];
            &&& sb.len() == tma_box_elements(m.box_dims@, m.elem_strides@)
            &&& si.len() == sb.len()
            &&& post == (CtaState {
                pending_stores: pre.pending_stores.update(
                    j,
                    PendingTmaStore {
                        smem_read_done: true,
                        snapshot_bytes: sb,
                        snapshot_ideals: si,
                        ..ps
                    },
                ),
                ..pre
            })
        }),
        forall|k: int|
            0 <= k < sb.len() ==> epi_read_element(
                ctx,
                pre,
                j,
                k,
                #[trigger] sb[k],
                #[trigger] si[k],
            ),
    ensures
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, j, sb, si),
{
    hide(tma_swizzle_addr);
    hide(smem_ideal_typed);
    let st = pre.pending_stores[j];
    let m = ctx.l.tensor_maps@[st.map_id as int];
    let d = buffer_dtype_at(&ctx.s, m.buf_id as int);
    let w = element::width(d);
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    assert forall|k: int| 0 <= k < elems implies {
        let phys = #[trigger] tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
        &&& st.smem_addr <= phys && phys + w <= st.smem_addr + st.total_bytes
        &&& spec_bytes_initialized(pre.smem, phys, w)
        &&& sb[k] == Seq::new(w, |u: int| pre.smem[phys + u])
        &&& smem_ideal_typed(d, pre.smem_ideal, phys) == Some(si[k])
    } by {
        assert(epi_read_element(ctx, pre, j, k, sb[k], si[k]));
    }
    reveal(cta_step_tma_store_read);
}

proof fn lemma_epi_read_element(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    j: int,
    k: int,
    snap: (Seq<Seq<int>>, Seq<Cut>),
)
    requires
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, j, snap.0, snap.1),
        0 <= k < snap.0.len(),
    ensures
        epi_read_element(ctx, pre, j, k, snap.0[k], snap.1[k]),
{
    hide(tma_swizzle_addr);
    hide(smem_ideal_typed);
    reveal(cta_step_tma_store_read);
}

pub proof fn lemma_epi_read_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, j: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= j < pre.pending_stores.len(),
        !pre.pending_stores[j].smem_read_done,
    ensures
        epi_read_step(ctx, pre, post, j),
        cta_state_shapes(post, ctx.n_threads()),
        post.pending_stores[j].smem_read_done,
        post.pending_stores.len() == pre.pending_stores.len(),
{
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let (w, d) = lemma_epi_at(ctx, pre, g, j);
    lemma_epi_map(ctx);
    let ps = pre.pending_stores[j];
    let sb = Seq::new(4096, |k: int| epi_snapshot(ctx, pre, w, d, k));
    let si = Seq::new(4096, |k: int| epi_ideal(ctx, w, d, k));
    let post = CtaState {
        pending_stores: pre.pending_stores.update(
            j,
            PendingTmaStore { smem_read_done: true, snapshot_bytes: sb, snapshot_ideals: si, ..ps },
        ),
        ..pre
    };
    let m = ctx.l.tensor_maps@[ps.map_id as int];
    let width = element::width(buffer_dtype_at(&ctx.s, m.buf_id as int));
    assert(width == 2 && tma_box_elements(m.box_dims@, m.elem_strides@) == 4096);
    assert forall|k: int| 0 <= k < sb.len() implies epi_read_element(
        ctx,
        pre,
        j,
        k,
        #[trigger] sb[k],
        #[trigger] si[k],
    ) by {
        assert(k * (width as int) == 2 * k) by (nonlinear_arith)
            requires
                width == 2,
        ;
        lemma_epi_image(ctx, pre, g, w, d, k);
    }
    lemma_epi_snapshot_step(ctx, pre, post, j, sb, si);
    post
}

proof fn lemma_epi_read_queue(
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
        epi_valid_snapshot(ctx, post.pending_stores[j], wd.0, wd.1),
        post.pending_stores == pre.pending_stores.update(
            j,
            PendingTmaStore {
                smem_read_done: true,
                snapshot_bytes: post.pending_stores[j].snapshot_bytes,
                snapshot_ideals: post.pending_stores[j].snapshot_ideals,
                ..pre.pending_stores[j]
            },
        ),
    ensures
        ({
            let g2 = epi_read_ghost(g, epi_index(ctx, wd.0, wd.1));
            tc_inv_pending(ctx, post, g2) && epi_queue(ctx, post, g2)
        }),
{
    hide(epi_valid_snapshot);
    hide(tc_pending_store_ok);
    reveal(tc_inv_shapes);
    reveal(tc_inv_pending);
    reveal(tc_epi_local_inv);
    let (w, d) = wd;
    let i = epi_index(ctx, w, d);
    lemma_epi_index(ctx, w, d);
    let g2 = epi_read_ghost(g, i);
    let p = post.pending_stores;
    assert forall|k: int| 0 <= k < p.len() implies (#[trigger] p[k]).smem_addr
        == pre.pending_stores[k].smem_addr by {
        if k != j {
            assert(p[k] == pre.pending_stores[k]);
        }
    }
    lemma_epi_same_addresses(pre.pending_stores, p);
    assert forall|k: int| #![trigger p[k]] 0 <= k < p.len() implies epi_present(ctx, g2, p[k]) by {
        if k == j {
            assert(epi_at(ctx, g2, p[j], w, d));
        } else {
            let (u, v) = lemma_epi_at(ctx, pre, g, k);
            lemma_epi_index(ctx, u, v);
            assert(pre.pending_stores[k].smem_addr != pre.pending_stores[j].smem_addr);
            assert(i != epi_index(ctx, u, v));
            assert(epi_at(ctx, g2, p[k], u, v));
        }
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
        assert(epi_has(pre.pending_stores, ctx.arena_base() + 8192 * ti) == (ti
            < g.epi.stores_issued && !g.epi.store_retired[ti]));
        assert(epi_has(p, ctx.arena_base() + 8192 * ti) == epi_has(
            pre.pending_stores,
            ctx.arena_base() + 8192 * ti,
        ));
    }
    assert(epi_ledger(ctx, p, g2.epi.stores_issued, g2.epi.store_read, g2.epi.store_retired));
    assert(epi_ledger(
        ctx,
        post.pending_stores,
        g2.epi.stores_issued,
        g2.epi.store_read,
        g2.epi.store_retired,
    ));
    lemma_epi_change(ctx, pre, post, g, g2);
}

pub proof fn lemma_tma_store_read_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    j: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_read_step(ctx, pre, post, j),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
        g2.th == g.th,
        g2.row_scores == g.row_scores,
        post.threads == pre.threads,
        post.pending_wgmmas == pre.pending_wgmmas,
        post.pending_stores.len() == pre.pending_stores.len(),
        post.pending_stores[j].smem_read_done,
{
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_map(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let (sb, si) = choose|b: Seq<Seq<int>>, v: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, j, b, v);
    reveal(cta_step_tma_store_read);
    let (w, d) = lemma_epi_at(ctx, pre, g, j);
    let src = pre.pending_stores[j];
    let dst = post.pending_stores[j];
    let g2 = epi_read_ghost(g, epi_index(ctx, w, d));
    assert forall|k: int| 0 <= k < 4096 implies {
        let b = #[trigger] dst.snapshot_bytes[k];
        &&& b.len() == 2 && 0 <= b[0] < 256 && 0 <= b[1] < 256
        &&& dst.snapshot_ideals[k] == epi_ideal(ctx, w, d, k)
        &&& tc_out_bf16_ok(
            ctx,
            ctx.q_cta_row0() + 64 * w + k / 64,
            64 * d + k % 64,
            (b[0] + 256 * b[1]) as u16,
        )
    } by {
        lemma_epi_image(ctx, pre, g, w, d, k);
        let m = ctx.l.tensor_maps@[src.map_id as int];
        let width = element::width(buffer_dtype_at(&ctx.s, m.buf_id as int));
        assert(width == 2);
        assert(k * (width as int) == 2 * k) by (nonlinear_arith)
            requires
                width == 2,
        ;
        lemma_epi_read_element(ctx, pre, post, j, k, (sb, si));
        let a = tma_swizzle_addr(src.smem_addr + k * (width as int), m.swizzle);
        assert(sb[k] == Seq::new(width, |j: int| pre.smem[a + j]) && smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            a,
        ) == Some(si[k]));
        assert(sb[k] == epi_snapshot(ctx, pre, w, d, k));
        assert(si[k] == epi_ideal(ctx, w, d, k));
    }
    assert(epi_tail(ctx, pre, post));
    lemma_epi_read_queue(ctx, pre, post, g, j, (w, d));
    lemma_epi_events(ctx, pre, post, g, g2);
    lemma_epi_async(ctx, pre, post, g, g2);
    g2
}

} // verus!
