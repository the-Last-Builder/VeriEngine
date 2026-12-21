//! Publication of the output tile and visibility of prior readers at CTA barriers.
use super::cta_ctx::*;
use super::cta_epi_bar::*;
use super::cta_epi_frame::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_smem::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_epi_bar_bytes(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, pc: nat)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_pc_is_block(ctx, pc),
        cta_step_block(ctx, pre, post, pc),
        epi_clock(pre, post),
        pc == ctx.plan.pcs.epi_bar0_pc as nat ==> epi_entry(ctx, pre, g),
        forall|t: int, r: int|
            0 <= t < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> #[trigger] post.vclock[t][r]
                >= pre.vclock[r][r],
    ensures
        epi_bytes(ctx, post, epi_bar_ghost(ctx, g, pc)),
        post.smem_unpublished_generic.dom().is_empty(),
        epi_bar_ghost(ctx, g, pc).q_phase is ReusedForO,
        epi_bar_ghost(ctx, g, pc).epi.bar1_done == (pc == ctx.plan.pcs.epi_bar1_pc as nat),
        forall|gw: int|
            0 <= gw < ctx.n_threads() / 32 ==> #[trigger] g.epi.warps_done[gw] == (if pc
                == ctx.plan.pcs.epi_bar0_pc as nat {
                0nat
            } else {
                4 * ctx.geo().d_halves as nat
            }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(tc_epi_norm_ok);
    hide(epi_queue);
    hide(smem_byte_writable);
    hide(smem_halves);
    hide(epi_pack);
    hide(epi_cell);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_smem);

    reveal(tc_epi_local_inv);
    let n = ctx.n_threads();
    let g2 = epi_bar_ghost(ctx, g, pc);
    let geo = ctx.geo();
    let first = pc == ctx.plan.pcs.epi_bar0_pc as nat;
    assert forall|gw: int| 0 <= gw < n / 32 implies #[trigger] g.epi.warps_done[gw] == (if first {
        0nat
    } else {
        4 * geo.d_halves as nat
    }) by {
        assert(tc_epi_st_ok(ctx, pre, g, 32 * gw));
    }
    assert(!g.epi.bar1_done);
    if !first {
        assert(g.q_phase is ReusedForO);

        assert forall|a: int| !#[trigger] pre.smem_unpublished_generic.dom().contains(a) by {
            if pre.smem_unpublished_generic.dom().contains(a) {
                let t = pre.smem_unpublished_generic[a] as int;
                assert(t < n);
                assert(g.epi.fenced[t]);
            }
        }
        assert(pre.smem_unpublished_generic.dom() =~= Set::<int>::empty());
    }
    assert forall|a: int| epi_in_q(ctx, a) implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& post.smem_last_write.dom().contains(a) == epi_written(ctx, g2.epi, a)
        &&& (post.smem_last_write.dom().contains(a) ==> {
            let (w, clk) = post.smem_last_write[a];
            &&& !post.smem_tma_sync.dom().contains(a)
            &&& w < ctx.n_threads() && post.vclock[w as int][w as int] >= clk
            &&& 0 <= post.smem[a] < 256
        })
        &&& (!first ==> smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, a, true) && 0
            <= post.smem[a] < 256)
    } by {
        let (w, d, r, c, b) = lemma_epi_linear(ctx, a);
        assert(0 <= 4 * w + r / 16 < n / 32);
        assert(g.epi.warps_done[4 * w + r / 16] == (if first {
            0nat
        } else {
            4 * geo.d_halves as nat
        }));
        assert(epi_written(ctx, g2.epi, a) == !first);
        if first {
            lemma_epi_bar0_byte(ctx, pre, post, g, a);
        } else {
            assert(pre.smem.dom().contains(a));
            assert(pre.smem_last_write.dom().contains(a));
            let u = pre.smem_last_write[a].0 as int;
            assert(post.vclock[0][u] >= pre.vclock[u][u] && post.vclock[u][u] >= pre.vclock[u][u]);
            assert(!post.smem_tma_sync.dom().contains(a));
        }
    }
    assert(epi_drained(ctx, post, g2));
    assert(post.smem_unpublished_generic.dom().is_empty());
    assert(epi_bytes(ctx, post, g2));
}

pub proof fn lemma_epi_bar_memory(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    pc: nat,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_pc_is_block(ctx, pc),
        cta_step_block(ctx, pre, post, pc),
        epi_clock(pre, post),
        pc == ctx.plan.pcs.epi_bar0_pc as nat ==> epi_entry(ctx, pre, g),
        forall|t: int, r: int|
            0 <= t < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> #[trigger] post.vclock[t][r]
                >= pre.vclock[r][r],
    ensures
        epi_cells(ctx, post, epi_bar_ghost(ctx, g, pc)),
        epi_bytes(ctx, post, epi_bar_ghost(ctx, g, pc)),
        post.smem_unpublished_generic.dom().is_empty(),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(smem_byte_writable);
    hide(smem_byte_readable);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    lemma_epi_bar_bytes(ctx, pre, post, g, pc);
    let g2 = epi_bar_ghost(ctx, g, pc);
    let geo = ctx.geo();
    let first = pc == ctx.plan.pcs.epi_bar0_pc as nat;
    if !first {
        lemma_epi_cells(ctx, pre, g);
    }
    assert forall|w: int, d: int, r: int, c: int|
        0 <= w < geo.n_wgs && 0 <= d < geo.d_halves && 0 <= r < 64 && 0 <= c
            < 64 implies #[trigger] epi_cell(ctx, post, g2, (w, d, r, c)) by {
        let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
        lemma_epi_written(ctx, g2.epi, (w, d, r, c));
        assert(post.smem.dom().contains(a) && post.smem.dom().contains(a + 1));
        let gw = 4 * w + r / 16;
        assert(0 <= gw < ctx.n_threads() / 32);
        assert(g.epi.warps_done[gw] == (if first {
            0nat
        } else {
            4 * geo.d_halves as nat
        }));
        if first {
            lemma_epi_bar0_byte(ctx, pre, post, g, a);
            lemma_epi_bar0_byte(ctx, pre, post, g, a + 1);
        } else {
            assert(epi_cell(ctx, pre, g, (w, d, r, c)));
            assert(smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, a, true));
            assert(smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, a + 1, true));
        }
    }
}

} // verus!
