//! Event ownership and ideal values are stable under out-of-order retirement.
use super::cta_ctx::*;
use super::cta_epi_geom::*;
use super::cta_epi_image::*;
use super::cta_epi_inv::*;
use super::cta_epi_queue::*;
use super::cta_epi_retire::*;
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

pub open spec fn epi_delta(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    j: int,
    wd: (int, int),
) -> bool {
    let (w, d) = wd;
    let ev = epi_writes(ctx, pre, j, w, d);
    let ps = pre.pending_stores[j];
    &&& ctx.wf()
    &&& tc_cta_inv(ctx, pre, g)
    &&& 0 <= j < pre.pending_stores.len() && epi_at(ctx, g, ps, w, d) && ps.smem_read_done
    &&& post.events == pre.events.update(0, pre.events[0] + ev)
    &&& (forall|k: int|
        0 <= k < 4096 ==> post.global_ideal.get((#[trigger] ev[k]).addr) == Some(
            epi_ideal(ctx, w, d, k),
        ))
    &&& (forall|a: int|
        (forall|k: int| 0 <= k < 4096 ==> (#[trigger] ev[k]).addr != a)
            ==> #[trigger] post.global_ideal.get(a) == pre.global_ideal.get(a))
}

proof fn lemma_epi_new_events(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    j: int,
    wd: (int, int),
)
    requires
        epi_delta(ctx, pre, post, g, j, wd),
    ensures
        ({
            let (w, d) = wd;
            let ev = epi_writes(ctx, pre, j, w, d);
            forall|k: int|
                0 <= k < 4096 ==> {
                    let e = #[trigger] ev[k];
                    &&& valid_event_data(e)
                    &&& event_at(
                        &ctx.s,
                        &ctx.inp,
                        ctx.members()[0],
                        e,
                        ctx.sp().out_buf,
                        tc_out_pos(ctx, w, d, k),
                    )
                    &&& tc_out_bf16_ok(
                        ctx,
                        ctx.q_cta_row0() + 64 * w + k / 64,
                        64 * d + k % 64,
                        (e.bytes[0] + 256 * e.bytes[1]) as u16,
                    )
                }
        }),
{
    hide(tc_out_bf16_ok);
    hide(tc_out_ideal);
    let (w, d) = wd;
    let ev = epi_writes(ctx, pre, j, w, d);
    lemma_epi_map(ctx);
    assert forall|k: int| 0 <= k < 4096 implies {
        let e = #[trigger] ev[k];
        &&& valid_event_data(e)
        &&& event_at(
            &ctx.s,
            &ctx.inp,
            ctx.members()[0],
            e,
            ctx.sp().out_buf,
            tc_out_pos(ctx, w, d, k),
        )
        &&& tc_out_bf16_ok(
            ctx,
            ctx.q_cta_row0() + 64 * w + k / 64,
            64 * d + k % 64,
            (e.bytes[0] + 256 * e.bytes[1]) as u16,
        )
    } by {
        lemma_epi_position_at(ctx, w, d, k);
        let b = pre.pending_stores[j].snapshot_bytes[k];
        assert(b.len() == 2);
        assert forall|h: int| 0 <= h < 2 implies 0 <= #[trigger] b[h] < 256 by {
            assert(h == 0 || h == 1);
        }
    }
}

proof fn lemma_epi_history(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    j: int,
    wd: (int, int),
)
    requires
        epi_delta(ctx, pre, post, g, j, wd),
    ensures
        tc_inv_events(
            ctx,
            post,
            epi_retire_ghost(g, epi_index(ctx, wd.0, wd.1), pre.events[0].len() as int),
        ),
{
    hide(tc_out_bf16_ok);
    hide(tc_out_ideal);
    hide(event_at);
    hide(valid_event_data);
    hide(tc_out_pos);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_new_events(ctx, pre, post, g, j, wd);
    reveal(tc_inv_shapes);
    reveal(tc_inv_events);
    let (u, v) = wd;
    let base = pre.events[0].len() as int;
    let idx = epi_index(ctx, u, v);
    lemma_epi_index(ctx, u, v);
    let g2 = epi_retire_ghost(g, idx, base);
    let ev = epi_writes(ctx, pre, j, u, v);
    let geo = ctx.geo();
    let sp = ctx.sp();
    assert forall|i: int|
        0 <= i < g.epi.store_retired.len()
            && #[trigger] g.epi.store_retired[i] implies g2.epi.store_retired[i]
        && g2.epi.store_ev_base[i] == g.epi.store_ev_base[i] by {}
    assert forall|i: int| #![trigger post.events[0][i]] 0 <= i < post.events[0].len() implies {
        let e = post.events[0][i];
        &&& valid_event_data(e)
        &&& (!e.is_write ==> exists|rb: u32, rp: Shape|
            (rb == sp.q_buf || rb == sp.k_buf || rb == sp.v_buf) && readable_buffer(
                &ctx.s,
                rb as int,
            ) && event_at(&ctx.s, &ctx.inp, ctx.members()[0], e, rb, rp))
        &&& (e.is_write ==> exists|w: int, dh: int, k: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= k < 4096
                && g2.epi.store_retired[w * (geo.d_halves as int) + dh] && i
                == g2.epi.store_ev_base[w * (geo.d_halves as int) + dh] + k && event_at(
                &ctx.s,
                &ctx.inp,
                ctx.members()[0],
                e,
                sp.out_buf,
                #[trigger] tc_out_pos(ctx, w, dh, k),
            ))
    } by {
        let e = post.events[0][i];
        if i < base {
            assert(e == pre.events[0][i]);
            if e.is_write {
                let (w, d, k) = choose|w: int, d: int, k: int|
                    0 <= w < geo.n_wgs as int && 0 <= d < geo.d_halves as int && 0 <= k < 4096
                        && g.epi.store_retired[w * (geo.d_halves as int) + d] && i
                        == g.epi.store_ev_base[w * (geo.d_halves as int) + d] + k && event_at(
                        &ctx.s,
                        &ctx.inp,
                        ctx.members()[0],
                        e,
                        sp.out_buf,
                        #[trigger] tc_out_pos(ctx, w, d, k),
                    );
                lemma_epi_index(ctx, w, d);
                assert(g2.epi.store_retired[epi_index(ctx, w, d)]);
            }
        } else {
            assert(e == ev[i - base]);
            assert(event_at(
                &ctx.s,
                &ctx.inp,
                ctx.members()[0],
                e,
                sp.out_buf,
                tc_out_pos(ctx, u, v, i - base),
            ));
        }
    }
    assert forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies {
        #[trigger] g2.epi.store_retired[w * (geo.d_halves as int) + dh] ==> {
            let base_i = g2.epi.store_ev_base[w * (geo.d_halves as int) + dh];
            &&& 0 <= base_i && base_i + 4096 <= post.events[0].len()
            &&& (forall|k: int|
                #![trigger post.events[0][base_i + k]]
                0 <= k < 4096 ==> {
                    let e = post.events[0][base_i + k];
                    let row = ctx.q_cta_row0() + 64 * w + k / 64;
                    let col = 64 * dh + k % 64;
                    &&& e.is_write && e.width == 2 && e.bytes.len() == 2
                    &&& event_at(
                        &ctx.s,
                        &ctx.inp,
                        ctx.members()[0],
                        e,
                        sp.out_buf,
                        tc_out_pos(ctx, w, dh, k),
                    )
                    &&& tc_out_bf16_ok(ctx, row, col, (e.bytes[0] + 256 * e.bytes[1]) as u16)
                    &&& post.global_ideal.get(e.addr) == Some(tc_out_ideal(ctx, row, col))
                })
        }
    } by {
        let ti = epi_index(ctx, w, dh);
        lemma_epi_index(ctx, w, dh);
        if g2.epi.store_retired[ti] {
            let b = g2.epi.store_ev_base[ti];
            if ti == idx {
                assert(w == u && dh == v && b == base);
            } else {
                assert(g.epi.store_retired[ti] && b == g.epi.store_ev_base[ti]);
            }
            assert forall|k: int| 0 <= k < 4096 implies {
                let e = #[trigger] post.events[0][b + k];
                &&& e.is_write && e.width == 2 && e.bytes.len() == 2
                &&& event_at(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members()[0],
                    e,
                    sp.out_buf,
                    tc_out_pos(ctx, w, dh, k),
                )
                &&& tc_out_bf16_ok(
                    ctx,
                    ctx.q_cta_row0() + 64 * w + k / 64,
                    64 * dh + k % 64,
                    (e.bytes[0] + 256 * e.bytes[1]) as u16,
                )
                &&& post.global_ideal.get(e.addr) == Some(epi_ideal(ctx, w, dh, k))
            } by {
                let e = post.events[0][b + k];
                if ti == idx {
                    assert(e == ev[k]);
                } else {
                    assert(e == pre.events[0][b + k]);
                    assert(event_at(
                        &ctx.s,
                        &ctx.inp,
                        ctx.members()[0],
                        e,
                        sp.out_buf,
                        tc_out_pos(ctx, w, dh, k),
                    ));
                    assert forall|h: int| 0 <= h < 4096 implies (#[trigger] ev[h]).addr
                        != e.addr by {
                        reveal(event_at);
                        lemma_epi_distinct(ctx, (u, v, h), (w, dh, k));
                    }
                    assert(post.global_ideal.get(e.addr) == pre.global_ideal.get(e.addr));
                }
            }
        }
    }
    assert forall|a: int| #[trigger] post.global_ideal.dom().contains(a) implies exists|
        w: int,
        dh: int,
        k: int,
    |
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= k < 4096
            && g2.epi.store_retired[w * (geo.d_halves as int) + dh] && a == cell_address(
            &ctx.s,
            &ctx.inp,
            ctx.members()[0],
            sp.out_buf,
            #[trigger] tc_out_pos(ctx, w, dh, k),
        ) by {
        if exists|k: int| 0 <= k < 4096 && (#[trigger] ev[k]).addr == a {
            let k = choose|k: int| 0 <= k < 4096 && (#[trigger] ev[k]).addr == a;
            assert(a == cell_address(
                &ctx.s,
                &ctx.inp,
                ctx.members()[0],
                sp.out_buf,
                tc_out_pos(ctx, u, v, k),
            ));
        } else {
            assert(post.global_ideal.get(a) == pre.global_ideal.get(a));
            assert(pre.global_ideal.dom().contains(a));
            let (w, d, k) = choose|w: int, d: int, k: int|
                0 <= w < geo.n_wgs as int && 0 <= d < geo.d_halves as int && 0 <= k < 4096
                    && g.epi.store_retired[w * (geo.d_halves as int) + d] && a == cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members()[0],
                    sp.out_buf,
                    #[trigger] tc_out_pos(ctx, w, d, k),
                );
            lemma_epi_index(ctx, w, d);
            assert(g2.epi.store_retired[epi_index(ctx, w, d)]);
        }
    }
}

pub proof fn lemma_tma_retire_preserves(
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
        epi_retire_step(ctx, pre, post, j),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
        g2.th == g.th,
        g2.row_scores == g.row_scores,
        post.pending_stores.len() + 1 == pre.pending_stores.len(),
        post.pending_wgmmas == pre.pending_wgmmas,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc == pre.threads[t].pc,
{
    hide(tc_out_bf16_ok);
    hide(tc_out_ideal);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_map(ctx);
    let ev = choose|ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members(), pre, post, j, ev);
    reveal(cta_step_tma_retire);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    let (w, d) = lemma_epi_at(ctx, pre, g, j);
    let i = epi_index(ctx, w, d);
    lemma_epi_index(ctx, w, d);
    let ps = pre.pending_stores[j];
    let m = ctx.l.tensor_maps@[ps.map_id as int];
    let g2 = epi_retire_ghost(g, i, pre.events[0].len() as int);
    assert forall|k: int| 0 <= k < 4096 implies {
        let a = (#[trigger] ev[k]).addr;
        &&& ev[k] == epi_writes(ctx, pre, j, w, d)[k]
        &&& post.global_ideal.get(a) == Some(epi_ideal(ctx, w, d, k))
    } by {
        lemma_epi_position(epi_coords(ctx, w, d), k);
        assert(tma_global_pos(m.box_dims@, m.elem_strides@, ps.coords, k) == tc_out_pos(
            ctx,
            w,
            d,
            k,
        ));
        assert(ps.snapshot_ideals[k] == epi_ideal(ctx, w, d, k));
    }
    assert(ev =~= epi_writes(ctx, pre, j, w, d));
    assert(epi_delta(ctx, pre, post, g, j, (w, d)));
    lemma_epi_new_events(ctx, pre, post, g, j, (w, d));
    lemma_epi_history(ctx, pre, post, g, j, (w, d));
    lemma_epi_mem(pre.threads[0].mem, ev);
    assert(epi_tail(ctx, pre, post));
    lemma_epi_retire_queue(ctx, pre, post, g, j, (w, d));
    assert(g2.epi.store_retired[i]);
    lemma_epi_async(ctx, pre, post, g, g2);
    g2
}

} // verus!
