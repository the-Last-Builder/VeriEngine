//! Byte publication and the memory outside the output tiles.
use super::cta_ctx::*;
use super::cta_epi_frame::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use super::cta_wgmma_geo::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_cell(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    pos: (int, int, int, int),
) -> bool {
    let (w, dh, r, c) = pos;
    let gw = 4 * w + r / 16;
    let chunk_ord = dh * 4 + c / 16;
    let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
    if chunk_ord < g.epi.warps_done[gw] as int {
        let row = ctx.q_cta_row0() + 64 * w + r;
        let col = 64 * dh + c;
        &&& smem_halves(st.smem).dom().contains(phys)
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
            tc_out_ideal(ctx, row, col),
        )
        &&& tc_out_bf16_ok(ctx, row, col, smem_halves(st.smem)[phys])
        &&& (g.epi.bar1_done ==> smem_byte_readable(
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
}

pub open spec fn epi_cells(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    forall|w: int, d: int, r: int, c: int|
        0 <= w < ctx.geo().n_wgs && 0 <= d < ctx.geo().d_halves && 0 <= r < 64 && 0 <= c < 64
            ==> #[trigger] epi_cell(ctx, st, g, (w, d, r, c))
}

pub proof fn lemma_epi_cells(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_inv_smem(ctx, st, g),
        g.q_phase is ReusedForO,
    ensures
        epi_cells(ctx, st, g),
{
    reveal(tc_inv_smem);
}

pub open spec fn epi_other(ctx: TcCtaCtx, pre: CtaState, post: CtaState) -> bool {
    forall|a: int|
        !epi_in_q(ctx, a) ==> {
            &&& #[trigger] post.smem.get(a) == pre.smem.get(a)
            &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
            &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
            &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
            &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
            &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
        }
}

#[verifier::rlimit(15)]
pub proof fn lemma_epi_smem(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_threads(ctx, post, g2),
        g2.th == g.th,
        g2.slots == g.slots,
        g2.vt == g.vt,
        g2.q_phase is ReusedForO,
        epi_bytes(ctx, post, g2),
        epi_cells(ctx, post, g2),
        epi_other(ctx, pre, post),
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc
                > ctx.plan.pcs.epi_bar0_pc as nat,
        forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(a) ==> {
                let o = post.smem_unpublished_generic[a] as int;
                &&& o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
                    && spec_smem_write_observed(post, o, a)
            },
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    hide(smem_byte_writable);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_smem);
    reveal(tc_inv_threads);
    let geo = ctx.geo();
    assert forall|a: int| #[trigger] post.smem.dom().contains(a) implies ctx.arena_base() <= a
        < ctx.arena_base() + geo.arena_bytes by {
        if !epi_in_q(ctx, a) {
            assert(post.smem.get(a) == pre.smem.get(a));
        }
    }
    assert forall|w: int, d: int, r: int, c: int|
        #![trigger tc_swz_half_addr(ctx.q_tile_addr(w,d),r,c)]
        0 <= w < geo.n_wgs && 0 <= d < geo.d_halves && 0 <= r < 64 && 0 <= c < 64 implies epi_cell(
        ctx,
        post,
        g2,
        (w, d, r, c),
    ) by {}
    assert forall|si: nat| si < geo.stages implies {
        let k0 = ctx.k_slot_addr(si, 0);
        let ep = (#[trigger] g2.slots[si as int])->Empty_ep;
        forall|a: int|
            k0 <= a < k0 + 2 * geo.kv_tile_bytes ==> #[trigger] tc_slot_empty_byte_ok(
                ctx,
                post,
                si,
                ep,
                a,
            )
    } by {
        lemma_kv_offsets(ctx, si, 0);
        let k0 = ctx.k_slot_addr(si, 0);
        let ep = g2.slots[si as int]->Empty_ep;
        assert(k0 >= ctx.arena_base() + geo.q_bytes);
        assert forall|a: int|
            k0 <= a < k0 + 2 * geo.kv_tile_bytes implies #[trigger] tc_slot_empty_byte_ok(
            ctx,
            post,
            si,
            ep,
            a,
        ) by {
            assert(post.smem.get(a) == pre.smem.get(a));
            assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
        }
    }
    if geo.backend == TcBackend::Wgmma {
        lemma_hopper_arena_disjoint(ctx);
        assert forall|d: int, j: int| 0 <= d < geo.feat_dim && 0 <= j < 64 implies {
            let p = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j);
            &&& smem_halves(post.smem).get(p) == smem_halves(pre.smem).get(p)
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, p) == smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                p,
            )
        } by {
            lemma_vt_cell_in_span(ctx, d, j);
            let p = tc_swz_half_addr(ctx.vt_base(), d, j);
            assert(post.smem.get(p) == pre.smem.get(p) && post.smem.get(p + 1) == pre.smem.get(
                p + 1,
            ));
        }
        assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] g2.th[t]).iter
            != g2.vt.iter by {
            assert(tc_th_epi_ok(ctx, post, g2, t));
        }
    }
}

/// All byte capabilities needed to keep a cell writable survive increasing clocks.
pub proof fn lemma_epi_writable(pre: CtaState, post: CtaState, t: int, a: int)
    requires
        epi_clock(pre, post),
        0 <= t < pre.threads.len(),
        pre.smem_last_write.get(a) == post.smem_last_write.get(a),
        pre.smem_tma_sync.get(a) == post.smem_tma_sync.get(a),
        pre.smem_last_reads.get(a) == post.smem_last_reads.get(a),
        smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false),
    ensures
        smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a, false),
{
    if pre.smem_tma_sync.dom().contains(a) {
        assert(pre.tma_acquired[t].dom().contains(pre.smem_tma_sync[a].0));
    }
    if post.smem_last_reads.dom().contains(a) {
        assert forall|u: nat| #[trigger] post.smem_last_reads[a].dom().contains(u) implies u
            < post.vclock[t].len() && post.vclock[t][u as int] >= post.smem_last_reads[a][u] by {
            assert(pre.smem_last_reads[a].dom().contains(u));
        }
    }
}

pub proof fn lemma_epi_keep_cell(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    pos: (int, int, int, int),
)
    requires
        ctx.wf(),
        epi_clock(pre, post),
        pre.threads.len() == ctx.n_threads(),
        epi_cell(ctx, pre, g, pos),
        !g2.epi.bar1_done,
        epi_bytes(ctx, pre, g),
        g.q_phase is ReusedForO,
        0 <= pos.0 < ctx.geo().n_wgs,
        0 <= pos.1 < ctx.geo().d_halves,
        0 <= pos.2 < 64,
        0 <= pos.3 < 64,
        ({
            let (w, d, r, c) = pos;
            let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
            &&& (d * 4 + c / 16 < g.epi.warps_done[w * 4 + r / 16]) == (d * 4 + c / 16
                < g2.epi.warps_done[w * 4 + r / 16])
            &&& post.smem.get(a) == pre.smem.get(a) && post.smem.get(a + 1) == pre.smem.get(a + 1)
            &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a) && post.smem_ideal.get(a + 1)
                == pre.smem_ideal.get(a + 1)
            &&& (forall|x: int|
                a <= x <= a + 1 ==> {
                    &&& #[trigger] post.smem_last_reads.get(x) == pre.smem_last_reads.get(x)
                    &&& post.smem_tma_sync.get(x) == pre.smem_tma_sync.get(x)
                    &&& (!pre.smem_last_write.dom().contains(x)
                        ==> !post.smem_last_write.dom().contains(x))
                })
        }),
    ensures
        epi_cell(ctx, post, g2, pos),
{
    hide(tma_swizzle_addr);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_written(ctx, g.epi, pos);
    let (w, d, r, c) = pos;
    let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
    let gw = w * 4 + r / 16;
    if d * 4 + c / 16 >= g.epi.warps_done[gw] {
        assert(pre.smem.dom().contains(a) && pre.smem.dom().contains(a + 1));
        assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
            && post.smem_last_reads.get(a + 1) == pre.smem_last_reads.get(a + 1));
        assert forall|lane: int| 0 <= lane < 32 implies {
            let t = 32 * gw + lane;
            &&& smem_byte_writable(
                #[trigger] post.vclock[32 * gw + lane],
                post.tma_acquired[t],
                post,
                a,
                false,
            )
            &&& smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a + 1, false)
        } by {
            lemma_epi_writable(pre, post, 32 * gw + lane, a);
            lemma_epi_writable(pre, post, 32 * gw + lane, a + 1);
        }
    }
}

} // verus!
