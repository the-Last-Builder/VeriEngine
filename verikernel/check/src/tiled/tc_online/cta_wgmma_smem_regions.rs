//! Partition of the shared memory invariant into input slots and transpose cells.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// The Q/O and ring buffer clauses do not depend on the transpose phase or thread ghosts.
#[verifier::opaque]
pub open spec fn hopper_qkv_smem(
    ctx: TcCtaCtx,
    st: CtaState,
    phase: TcQPhase,
    epi: TcEpiGhost,
    slots: Seq<TcSlotPhase>,
) -> bool {
    let geo = ctx.geo();
    let ab = ctx.arena_base();
    &&& (match phase {
        TcQPhase::Uninit | TcQPhase::Init => forall|a: int|
            ab <= a < ab + (geo.q_bytes as int) ==> #[trigger] tc_smem_fresh(st, a),
        TcQPhase::Ready => forall|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> #[trigger] tc_q_tile_ok(
                ctx,
                st,
                w,
                dh,
            ),
        TcQPhase::Filling { issued, .. } => forall|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> {
                let ord = w * (geo.d_halves as int) + dh;
                let base = ctx.q_tile_addr(w, dh);
                &&& (ord < issued as int && smem_free_of_pending_loads(st.pending_loads, base, 8192)
                    ==> #[trigger] tc_q_tile_ok(ctx, st, w, dh))
                &&& (ord >= issued as int ==> forall|a: int|
                    base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(st, a))
            },
        TcQPhase::ReusedForO => true,
    })
    &&& (phase is ReusedForO ==> forall|w: int, dh: int, r: int, c: int|
        #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c < 64
            ==> {
            let gw = 4 * w + r / 16;
            let chunk_ord = dh * 4 + c / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if chunk_ord < epi.warps_done[gw] as int {
                let row = ctx.q_cta_row0() + 64 * w + r;
                let col = 64 * dh + c;
                &&& smem_halves(st.smem).dom().contains(phys)
                &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                    tc_out_ideal(ctx, row, col),
                )
                &&& tc_out_bf16_ok(ctx, row, col, smem_halves(st.smem)[phys])
                &&& (epi.bar1_done ==> smem_byte_readable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    phys,
                    true,
                ) && smem_byte_readable(st.vclock[0], st.tma_acquired[0], st, phys + 1, true))
            } else {
                forall|lane: int|
                    0 <= lane < 32 ==> {
                        smem_byte_writable(
                            #[trigger] st.vclock[32 * gw + lane],
                            st.tma_acquired[32 * gw + lane],
                            st,
                            phys,
                            false,
                        ) && smem_byte_writable(
                            st.vclock[32 * gw + lane],
                            st.tma_acquired[32 * gw + lane],
                            st,
                            phys + 1,
                            false,
                        )
                    }
            }
        })
    &&& (forall|si: nat| si < geo.stages ==> hopper_slot(ctx, st, si, #[trigger] slots[si as int]))
}

pub open spec fn hopper_slot(ctx: TcCtaCtx, st: CtaState, si: nat, slot: TcSlotPhase) -> bool {
    let geo = ctx.geo();
    match slot {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(st, a)
        },
        TcSlotPhase::Readable { ep, iter, arrived } => {
            &&& (forall|dh: int|
                0 <= dh < geo.d_halves as int ==> #[trigger] tc_kv_tile_ok(
                    ctx,
                    st,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) && tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep))
            &&& tc_slot_readable_reads_ok(ctx, st, si, ep, arrived)
        },
        TcSlotPhase::Empty { ep } => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    st,
                    si,
                    ep,
                    a,
                )
        },
        TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
            0 <= dh < geo.d_halves as int ==> {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = geo.kv_half_bytes as int;
                &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                    st.pending_loads,
                    kb,
                    hb as nat,
                ) ==> #[trigger] tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep))
                &&& (2 * dh >= issued as int ==> forall|a: int|
                    kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                    st.pending_loads,
                    vb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep))
                &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                    vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
            },
    }
}

pub open spec fn hopper_vt_cell(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    d: int,
    j: int,
) -> bool {
    let n = ctx.n_threads();
    let spw = tc_vt_spw(ctx.geo());
    let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
    let strip = d / 16;
    let gw = strip / spw;
    let step_ord = (strip % spw) * 4 + (j / 16);
    if g.vt.ready || step_ord < g.vt.warps_done[gw] as int {
        let h = ctx.v_half((g.vt.iter as int) * 64 + j, d);
        &&& smem_halves(st.smem).dom().contains(phys)
        &&& smem_halves(st.smem)[phys] == h
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
            Cut::point(Storage::Bf16.decode(h as int)),
        )
        &&& (g.vt.ready ==> forall|t: int|
            0 <= t < n && #[trigger] st.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat
                && g.th[t].iter == g.vt.iter ==> smem_byte_readable(
                st.vclock[t],
                st.tma_acquired[t],
                st,
                phys,
                true,
            ) && smem_byte_readable(st.vclock[t], st.tma_acquired[t], st, phys + 1, true))
    } else {
        forall|lane: int|
            0 <= lane < 32 ==> {
                (st.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat && st.threads[32
                    * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat && g.th[32 * gw + lane].iter
                    == g.vt.iter) ==> smem_byte_writable(
                    #[trigger] st.vclock[32 * gw + lane],
                    st.tma_acquired[32 * gw + lane],
                    st,
                    phys,
                    false,
                ) && smem_byte_writable(
                    st.vclock[32 * gw + lane],
                    st.tma_acquired[32 * gw + lane],
                    st,
                    phys + 1,
                    false,
                )
            }
    }
}

/// Factor the three independently changing regions of the shared-memory invariant.
pub open spec fn smem_regions(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let ab = ctx.arena_base();
    let geo = ctx.geo();
    &&& (forall|a: int| #[trigger]
        st.smem.dom().contains(a) ==> ab <= a < ab + (geo.arena_bytes as int))
    &&& (forall|a: int| #[trigger]
        st.smem_unpublished_generic.dom().contains(a) ==> {
            let o = st.smem_unpublished_generic[a] as int;
            0 <= o < ctx.n_threads() && st.smem_last_write.dom().contains(a)
                && spec_smem_write_observed(st, o, a)
        })
    &&& hopper_qkv_smem(ctx, st, g.q_phase, g.epi, g.slots)
    &&& (forall|d: int, j: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 ==> hopper_vt_cell(ctx, st, g, d, j))
}

pub proof fn lemma_smem_parts(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        tc_inv_smem(ctx, st, g) ==> smem_regions(ctx, st, g),
        smem_regions(ctx, st, g) ==> tc_inv_smem(ctx, st, g),
{
    hide(tc_swz_half_addr);
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_slot_empty_byte_ok);
    hide(tc_smem_fresh);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    let ab = ctx.arena_base();
    let n = ctx.n_threads();
    let geo = ctx.geo();
    super::cta_wgmma_geo::lemma_hopper_ctx_basics(ctx);
    reveal(tc_inv_smem);
    reveal(hopper_qkv_smem);
    if tc_inv_smem(ctx, st, g) || smem_regions(ctx, st, g) {
        if let TcQPhase::Filling { issued, .. } = g.q_phase {
            assert forall|w: int, dh: int|
                #![trigger ctx.q_tile_addr(w, dh)]
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * geo.d_halves + dh
                    >= issued as int implies forall|a: int|
                ctx.q_tile_addr(w, dh) <= a < ctx.q_tile_addr(w, dh) + 8192
                    ==> #[trigger] tc_smem_fresh(st, a) by {
                touch(tc_q_tile_ok(ctx, st, w, dh));
            }
        }
        assert forall|si: nat| si < geo.stages implies hopper_slot(
            ctx,
            st,
            si,
            #[trigger] g.slots[si as int],
        ) by {
            if let TcSlotPhase::Filling { ep, iter, issued, .. } = g.slots[si as int] {
                assert forall|dh: int|
                    #![trigger ctx.k_slot_addr(si, dh)]
                    #![trigger ctx.v_slot_addr(si, dh)]
                    0 <= dh < geo.d_halves as int implies {
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh >= issued as int ==> forall|a: int|
                        kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                    &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                        st.pending_loads,
                        vb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep))
                    &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                        vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                } by {
                    touch(tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep));
                }
            }
        }
    }
    if tc_inv_smem(ctx, st, g) {
        assert(hopper_qkv_smem(ctx, st, g.q_phase, g.epi, g.slots));
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(
            ctx,
            st,
            g,
            d,
            j,
        ) by {
            touch(tc_swz_half_addr(ctx.vt_base(), d, j));
        }
    }
    if smem_regions(ctx, st, g) {
        assert forall|si: nat|
            #![trigger ctx.k_slot_addr(si, 0)]
            #![trigger g.slots[si as int]]
            si < geo.stages implies hopper_slot(ctx, st, si, g.slots[si as int]) by {
            touch(g.slots[si as int]);
        }
        assert forall|si: nat, dh: int|
            #![trigger ctx.k_slot_addr(si, dh)]
            #![trigger ctx.v_slot_addr(si, dh)]
            si < geo.stages && 0 <= dh < geo.d_halves as int implies match g.slots[si as int] {
            TcSlotPhase::Filling { ep, iter, issued, .. } => {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = geo.kv_half_bytes as int;
                &&& (2 * dh >= issued as int ==> forall|a: int|
                    kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                    st.pending_loads,
                    vb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep))
                &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                    vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
            },
            _ => true,
        } by {
            if let TcSlotPhase::Filling { ep, iter, .. } = g.slots[si as int] {
                touch(tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep));
            }
        }
        assert forall|si: nat, dh: int|
            #![trigger tc_kv_tile_ok(ctx, st, si, dh, true, g.slots[si as int]->Readable_iter, g.slots[si as int]->Readable_ep)]
            si < geo.stages && 0 <= dh < geo.d_halves as int
                && g.slots[si as int] is Readable implies tc_kv_tile_ok(
            ctx,
            st,
            si,
            dh,
            true,
            g.slots[si as int]->Readable_iter,
            g.slots[si as int]->Readable_ep,
        ) by {
            touch(
                tc_kv_tile_ok(
                    ctx,
                    st,
                    si,
                    dh,
                    false,
                    g.slots[si as int]->Readable_iter,
                    g.slots[si as int]->Readable_ep,
                ),
            );
        }
        assert(tc_inv_smem(ctx, st, g));
    }
}

} // verus!
