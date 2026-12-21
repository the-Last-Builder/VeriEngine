//! Remaining pending operations and read events of a completed tile.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_tma::*;
use super::cta_ring_tma_geom::*;
use super::cta_ring_tma_layout::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_keep_load(ctx: TcCtaCtx, g: TcCtaGhost, g2: TcCtaGhost, pl: PendingTmaLoad)
    requires
        pl.mbar_addr == ctx.q_bar_addr() ==> g2.q_phase == g.q_phase,
        forall|s: nat|
            s < ctx.geo().stages && pl.mbar_addr == #[trigger] ctx.full_bar_addr(s)
                ==> g2.slots[s as int] == g.slots[s as int],
        tc_pending_load_ok(ctx, g, pl),
    ensures
        tc_pending_load_ok(ctx, g2, pl),
{
    let geo = ctx.geo();
    if pl.mbar_addr == ctx.q_bar_addr() && pl.map_id == geo.q_map_id && pl.generation == 0
        && pl.total_bytes == 8192 && match g.q_phase {
        TcQPhase::Filling { issued, .. } => exists|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (geo.d_halves as int)
                + dh < issued as int && pl.smem_addr == ctx.q_tile_addr(w, dh) && pl.coords == seq![
                64 * dh,
                ctx.q_cta_row0() + 64 * w,
                ctx.cta_head(),
                ctx.cta_batch(),
            ],
        _ => false,
    } {
        match g.q_phase {
            TcQPhase::Filling { issued, .. } => {
                let (w, dh) = choose|w: int, dh: int|
                    0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (
                    geo.d_halves as int) + dh < issued as int && pl.smem_addr == ctx.q_tile_addr(
                        w,
                        dh,
                    ) && pl.coords == seq![
                        64 * dh,
                        ctx.q_cta_row0() + 64 * w,
                        ctx.cta_head(),
                        ctx.cta_batch(),
                    ];
                assert(0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && pl.smem_addr
                    == ctx.q_tile_addr(w, dh));
            },
            _ => {},
        }
    } else {
        let (si, ep, iter, issued, expect_done, dh) = choose|
            si: nat,
            ep: nat,
            iter: nat,
            issued: nat,
            expect_done: bool,
            dh: int,
        |
            si < geo.stages && 0 <= dh < geo.d_halves as int && g.slots[si as int] == (
            TcSlotPhase::Filling { ep, iter, issued, expect_done }) && pl.mbar_addr
                == ctx.full_bar_addr(si) && pl.generation == ep && pl.total_bytes
                == geo.kv_half_bytes as nat && pl.coords == seq![
                64 * dh,
                (iter as int) * (geo.bc as int),
                ctx.kv_head(),
                ctx.cta_batch(),
            ] && ((pl.map_id == geo.k_map_id && 2 * dh < issued as int && pl.smem_addr
                == ctx.k_slot_addr(si, dh)) || (pl.map_id == geo.v_map_id && 2 * dh + 1
                < issued as int && pl.smem_addr == ctx.v_slot_addr(si, dh)));
        assert(si < geo.stages && 0 <= dh < geo.d_halves as int && g2.slots[si as int] == (
        TcSlotPhase::Filling { ep, iter, issued, expect_done }));
    }
}

/// Helper: `tc_pending_wgmma_ok` depends only on `g.q_phase`, `g.slots`, `g.vt`.
proof fn lemma_keep_group(ctx: TcCtaCtx, g: TcCtaGhost, g2: TcCtaGhost, pw: PendingWgmma)
    requires
        g.q_phase is Ready ==> g2.q_phase == g.q_phase,
        g2.vt == g.vt,
        forall|s: nat|
            s < ctx.geo().stages && (#[trigger] g.slots[s as int]) is Readable
                ==> g2.slots[s as int] == g.slots[s as int],
        tc_pending_wgmma_ok(ctx, g, pw),
    ensures
        tc_pending_wgmma_ok(ctx, g2, pw),
{
    let geo = ctx.geo();
    if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
        let q_wg = ctx.q_wg_smem_base(pw.warpgroup as int);
        let cs = choose|cs: nat|
            cs < geo.stages && g.slots[cs as int] is Readable && (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (q_wg <= r && r + 16 <= q_wg + (geo.q_wg_bytes as int))
                    || (ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + (
                geo.kv_tile_bytes as int)));
        assert(cs < geo.stages && g2.slots[cs as int] is Readable);
    }
}

pub(super) proof fn lemma_done_events(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    idx: int,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= idx < pre.pending_loads.len(),
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ),
    ensures
        tc_inv_events(ctx, post, tc_tma_done_ghost(ctx, pre, g, idx)),
        tc_inv_pending(ctx, post, tc_tma_done_ghost(ctx, pre, g, idx)),
        tc_inv_pending(ctx, post, g),
{
    hide(tc_pending_load_ok);
    hide(tc_pending_wgmma_ok);
    hide(tma_global_pos);
    hide(inside);
    lemma_prologue_geo_facts(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_load_layout(ctx, pre, g, idx);
    lemma_pending_load_clean_mem(ctx, pre, g);
    let ld = pre.pending_loads[idx];
    let g2 = tc_tma_done_ghost(ctx, pre, g, idx);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, ld.remaining_bytes as u32, reads);
    reveal(tc_inv_shapes);
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let buf = m.buf_id;
    let mb = ld.mbar_addr;
    if mb != ctx.q_bar_addr() {
        let s = choose|s: nat| s < ctx.geo().stages && mb == ctx.full_bar_addr(s);
        assert(s < ctx.geo().stages && mb == ctx.full_bar_addr(s));
        assert forall|si: nat|
            si < ctx.geo().stages && #[trigger] ctx.full_bar_addr(si)
                != mb implies g2.slots[si as int] == g.slots[si as int] by {}
    }
    assert(ld.issuer == 0 && ld.remaining_bytes <= 8192);
    assert(tc_inv_pending(ctx, post, g2) && tc_inv_pending(ctx, post, g)) by {
        assert(pre.pending_stores.len() == 0) by {
            reveal(tc_inv_pending);
            if pre.pending_stores.len() > 0 {
                assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
            }
        }
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            let k = if i < idx {
                i
            } else {
                i + 1
            };
            assert(post.pending_loads[i] == pre.pending_loads[k] && tc_pending_load_ok(
                ctx,
                g,
                pre.pending_loads[k],
            ));
            if post.pending_loads[i].mbar_addr == ld.mbar_addr {
                lemma_pending_rem_pos_of_elem(post.pending_loads, i, ld.mbar_addr);
                assert(post.pending_loads[i].remaining_bytes > 0) by {
                    reveal(tc_pending_load_ok);
                }
            }
            lemma_keep_load(ctx, g, g2, post.pending_loads[i]);
        }
        assert forall|i: int, j: int| 0 <= i < j < post.pending_loads.len() implies !spans_overlap(
            #[trigger] post.pending_loads[i].smem_addr,
            post.pending_loads[i].total_bytes,
            #[trigger] post.pending_loads[j].smem_addr,
            post.pending_loads[j].total_bytes,
        ) by {
            let k = if i < idx {
                i
            } else {
                i + 1
            };
            let l = if j < idx {
                j
            } else {
                j + 1
            };
            assert(post.pending_loads[i] == pre.pending_loads[k] && post.pending_loads[j]
                == pre.pending_loads[l]);
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[pi]));
            lemma_keep_group(ctx, g, g2, pre.pending_wgmmas[pi]);
        }
    }
    assert(tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_events);
        assert forall|i: int| #![trigger post.events[0][i]] 0 <= i < post.events[0].len() implies {
            let e = post.events[0][i];
            &&& valid_event_data(e)
            &&& (!e.is_write ==> exists|rb: u32, rp: Shape|
                (rb == ctx.sp().q_buf || rb == ctx.sp().k_buf || rb == ctx.sp().v_buf)
                    && readable_buffer(&ctx.s, rb as int) && event_at(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members()[0],
                    e,
                    rb,
                    rp,
                ))
            &&& (e.is_write ==> exists|w: int, dh: int, k: int|
                0 <= w < ctx.geo().n_wgs as int && 0 <= dh < ctx.geo().d_halves as int && 0 <= k
                    < 4096 && g2.epi.store_retired[w * (ctx.geo().d_halves as int) + dh] && i
                    == g2.epi.store_ev_base[w * (ctx.geo().d_halves as int) + dh] + k && event_at(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members()[0],
                    e,
                    ctx.sp().out_buf,
                    #[trigger] tc_out_pos(ctx, w, dh, k),
                ))
        } by {
            if i >= pre.events[0].len() {
                let ri = i - pre.events[0].len() as int;
                assert(post.events[0][i] == reads[ri]);
                let e = reads[ri];
                let ei = choose|ei: int|
                    0 <= ei < tma_box_elements(m.box_dims@, m.elem_strides@) && inside(
                        buffer_shape(&ctx.s, &ctx.inp, buf as int),
                        #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                    ) && event_at(
                        &ctx.s,
                        &ctx.inp,
                        ctx.members()[0],
                        e,
                        buf,
                        tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                    );
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                assert(event_at(&ctx.s, &ctx.inp, ctx.members()[0], e, buf, pos));
                assert(spec_bytes_initialized(ctx.mem, e.addr, 2));
                reveal_with_fuel(spec_bytes_initialized, 3);
                assert(spec_mem_well_formed(ctx.mem));
                assert(ctx.mem.dom().contains(e.addr) && ctx.mem.dom().contains(e.addr + 1));
                assert forall|j: int| 0 <= j < e.width implies 0 <= #[trigger] e.bytes[j] < 256 by {
                    assert(j == 0 || j == 1);
                }
                assert(valid_event_data(e));
            } else {
                assert(post.events[0][i] == pre.events[0][i]);
            }
        }
    }
}

} // verus!
