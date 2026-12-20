//! Separation of the warp write from the ring and earlier staging chunks.
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_ring::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_epi_warp::*;
use super::prefetch_step_frame::*;
use super::tma_epi_stmatrix::*;
use super::tma_epi_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix::*;
use vstd::prelude::*;

verus! {

proof fn lemma_pf_written_row(d: EpiStMatrixArgs, x: int) -> (p: int)
    requires
        pf_written(d).contains(x),
    ensures
        0 <= p < 32,
        d.box_b.st_row_addr(d.row0, d.chunk, p) <= x < d.box_b.st_row_addr(d.row0, d.chunk, p) + 17,
        ({
            let rows = Seq::new(32, |i: int| d.box_b.st_row_addr(d.row0, d.chunk, i));
            in_row(rows, p, x) || in_row(rows, p, x - 1)
        }),
{
    let b = d.box_b;
    let rows = Seq::new(32, |p: int| b.st_row_addr(d.row0, d.chunk, p));
    let fp = footprint(rows);
    let y = if fp.contains(x) {
        x
    } else {
        x - 1
    };
    assert(fp.contains(y)) by {
        if !fp.contains(x) {
            assert(fp.map(|z: int| z + 1).contains(x));
            let z = choose|z: int| fp.contains(z) && z + 1 == x;
            assert(z == y);
        }
    }
    let p = choose|p: int| in_row(rows, p, y);
    p
}

proof fn lemma_pf_written_cell(d: EpiStMatrixArgs, x: int) -> (pos: (int, int))
    requires
        d.box_b.valid(),
        d.box_b.box_rows == 64,
        d.row0 == 16 * d.g,
        0 <= d.g < 4,
        0 <= d.chunk < 4,
        pf_written(d).contains(x),
    ensures
        d.row0 <= pos.0 < d.row0 + 16,
        16 * d.chunk <= pos.1 < 16 * d.chunk + 16,
        d.box_b.cell_addr(pos.0, pos.1) <= x < d.box_b.cell_addr(pos.0, pos.1) + 2,
        d.box_b.smem_base <= x < d.box_b.smem_base + 8192,
{
    let b = d.box_b;
    let rows = Seq::new(32, |p: int| b.st_row_addr(d.row0, d.chunk, p));
    let p = lemma_pf_written_row(d, x);
    let y = if in_row(rows, p, x) {
        x
    } else {
        x - 1
    };
    assert(in_row(rows, p, y));
    let r = d.row0 + p % 16;
    let c = 16 * d.chunk + 8 * (p / 16);
    lemma_tma_epi_st_rows_valid(b, d.row0, d.chunk);
    let off = y - rows[p];
    assert(off % 2 == 0);
    let col = off / 2;
    let lane = 4 * (p % 8) + col / 2;
    let i = p / 8;
    let h = col % 2;
    lemma_tma_epi_stmatrix_cell(b, d.row0, d.chunk, lane, i, h);
    assert(matrix_coord(false, lane, i, h) == (p, col));
    assert(matrix_addr(rows, false, lane, i, h) == y);
    assert(r == d.row0 + 8 * (i % 2) + lane / 4 && c + col == 16 * d.chunk + 8 * (i / 2) + 2 * (lane
        % 4) + h);
    assert(b.cell_addr(r, c + col) == y);
    (r, c + off / 2)
}

pub(super) proof fn lemma_pf_warp_ring(
    se: PfStepEnv,
    rs: PfRingState,
    sp: PfStepPair,
    d: EpiStMatrixArgs,
    k: int,
)
    requires
        pf_ring_ctx_ok(se.rc),
        se.rc.lay.is_tma_epi(),
        se.rc.lay.num_threads == 128,
        pf_ring_inv(se.rc, rs, sp.pre),
        cta_state_shapes(sp.pre, 128),
        pf_matrix_move(sp, d),
        pf_warp_site(se, sp.pre, d),
        0 <= k < se.rc.lay.n_blks,
        d.box_b == pf_box(se.rc, k),
    ensures
        pf_ring_inv(se.rc, rs, sp.post),
{
    let rc = se.rc;
    assert forall|i: nat, x: int| #[trigger] pf_slot_byte(rc, i, x) implies pf_kept(sp, x)
        && sp.post.smem_last_reads.get(x) == sp.pre.smem_last_reads.get(x) by {
        if pf_written(d).contains(x) {
            lemma_pf_slot_before_box(rc, i, x, k);
            lemma_pf_written_cell(d, x);
        }
    }
    lemma_pf_ring_change(rc, rs, sp);
}

proof fn lemma_pf_old_byte(rc: PfRingCtx, d: EpiStMatrixArgs, k: int, old: (int, int), x: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        0 <= k < rc.lay.n_blks,
        d.box_b == pf_box(rc, k),
        d.row0 == 16 * d.g,
        0 <= d.g < 4,
        0 <= d.chunk < 4,
        0 <= old.0 < rc.lay.n_blks,
        0 <= old.1 < 4096,
        pf_box(rc, old.0).cell_addr(old.1 / 64, old.1 % 64) <= x < pf_box(rc, old.0).cell_addr(
            old.1 / 64,
            old.1 % 64,
        ) + 2,
        old.0 != k || (old.1 / 64) / 16 != d.g || (old.1 % 64) / 16 != d.chunk,
    ensures
        !pf_written(d).contains(x),
{
    if pf_written(d).contains(x) {
        lemma_pf_box_layout(rc, k);
        let (r, c) = lemma_pf_written_cell(d, x);
        let (i, j) = old;
        let b = pf_box(rc, i);
        lemma_pf_box_layout(rc, i);
        if i == k {
            lemma_tma_epi_cells_disjoint(b, r, c, j / 64, j % 64);
        } else {
            lemma_tma_epi_cell_in_box(b, j / 64, j % 64);
            assert(b.smem_base + 8192 <= d.box_b.smem_base || d.box_b.smem_base + 8192
                <= b.smem_base);
        }
    }
}

pub(super) proof fn lemma_pf_warp_old(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    d: EpiStMatrixArgs,
    k: int,
)
    requires
        pf_ring_ctx_ok(se.rc),
        se.rc.lay.is_tma_epi(),
        0 <= k < se.rc.lay.n_blks,
        d.box_b == pf_box(se.rc, k),
        pf_matrix_move(sp, d),
        pf_warp_site(se, sp.pre, d),
        gp.g2.epi_fenced == gp.g.epi_fenced,
        pf_publish_clocks(se.rc, plan, gp, sp),
        forall|w: int, sc: int|
            0 <= w < 4 && 0 <= sc < gp.g.epi_st_done[w] ==> {
                &&& sc < 4 * se.rc.lay.n_blks && (w != d.g || sc != 4 * k + d.chunk)
                &&& #[trigger] pf_epi_st_chunk_ok(
                    se.rc,
                    gp.g,
                    sp.pre,
                    plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
                    plan.flavor->WgmmaTmaEpi_epi_wait_pc,
                    w,
                    sc,
                )
            },
    ensures
        forall|w: int, sc: int|
            0 <= w < 4 && 0 <= sc < gp.g.epi_st_done[w] ==> #[trigger] pf_epi_st_chunk_ok(
                se.rc,
                gp.g2,
                sp.post,
                plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
                plan.flavor->WgmmaTmaEpi_epi_wait_pc,
                w,
                sc,
            ),
{
    let rc = se.rc;
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
    lemma_pf_kept_causal(plan, gp, sp);
    assert forall|w: int, sc: int|
        0 <= w < 4 && 0 <= sc < gp.g.epi_st_done[w] implies #[trigger] pf_epi_st_chunk_ok(
        rc,
        gp.g2,
        sp.post,
        ap,
        wp,
        w,
        sc,
    ) by {
        assert(pf_epi_st_chunk_ok(rc, gp.g, sp.pre, ap, wp, w, sc));
        let b = pf_box(rc, sc / 4);
        assert forall|r: int, c: int|
            16 * w <= r < 16 * w + 16 && 16 * (sc % 4) <= c < 16 * (sc % 4) + 16 implies {
            let x = #[trigger] b.cell_addr(r, c);
            pf_published(plan, gp, sp, w, x) && pf_published(plan, gp, sp, w, x + 1)
        } by {
            let x = b.cell_addr(r, c);
            let old = (sc / 4, 64 * r + c);
            lemma_pf_old_byte(rc, d, k, old, x);
            lemma_pf_old_byte(rc, d, k, old, x + 1);
        }
        lemma_pf_keep_chunk(rc, plan, gp, sp, w, sc);
    }
}

} // verus!
