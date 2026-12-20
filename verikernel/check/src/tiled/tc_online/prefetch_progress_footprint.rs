//! Bytes belonging to distinct warp stores are disjoint and lie beyond the ring.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_ring::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_epi_warp::*;
use super::tma_epi_stmatrix::*;
use super::tma_epi_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix::*;
use vstd::prelude::*;

verus! {

proof fn lemma_row_byte(d: EpiStMatrixArgs, x: int) -> (lane: int)
    requires
        d.box_b.valid(),
        d.box_b.box_rows == 64,
        d.row0 == 16 * d.g,
        0 <= d.g < 4,
        0 <= d.chunk < 4,
        pf_written(d).contains(x),
    ensures
        0 <= lane < 32,
        d.box_b.st_row_addr(d.row0, d.chunk, lane) <= x < d.box_b.st_row_addr(d.row0, d.chunk, lane)
            + 16,
        d.box_b.smem_base <= x < d.box_b.smem_base + 8192,
{
    let rows = Seq::new(32, |j: int| d.box_b.st_row_addr(d.row0, d.chunk, j));
    let fp = footprint(rows);
    let y = if fp.contains(x) {
        x
    } else {
        x - 1
    };
    if !fp.contains(x) {
        assert(fp.map(|u: int| u + 1).contains(x));
        let u = choose|u: int| fp.contains(u) && u + 1 == x;
        assert(u == y);
    }
    let j = choose|j: int| in_row(rows, j, y);
    lemma_tma_epi_st_rows_valid(d.box_b, d.row0, d.chunk);
    assert(rows[j] % 16 == 0);
    j
}

pub(super) proof fn lemma_in_box(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    a: CtaState,
    w: int,
    sc: int,
    x: int,
)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        pf_future(rc, plan, a, w, sc, x),
    ensures
        pf_epi_blk(&rc.l, rc.place, rc.lay, (sc / 4) as nat) <= x < pf_epi_blk(
            &rc.l,
            rc.place,
            rc.lay,
            (sc / 4) as nat,
        ) + 8192,
        forall|si: nat| !#[trigger] pf_slot_byte(rc, si, x),
{
    let k = sc / 4;
    lemma_pf_box_layout(rc, k);
    lemma_row_byte(pf_st_arg(rc, plan, w, sc), x);
    assert forall|si: nat| #[trigger] pf_slot_byte(rc, si, x) implies false by {
        lemma_pf_slot_before_box(rc, si, x, k);
    }
}

proof fn lemma_cell_byte(d: EpiStMatrixArgs, x: int) -> (pos: (int, int))
    requires
        d.box_b.valid(),
        d.box_b.box_rows == 64,
        d.row0 == 16 * d.g,
        0 <= d.g < 4,
        0 <= d.chunk < 4,
        pf_written(d).contains(x),
    ensures
        0 <= pos.0 < 64,
        0 <= pos.1 < 64,
        pos.0 / 16 == d.g,
        pos.1 / 16 == d.chunk,
        d.box_b.cell_addr(pos.0, pos.1) <= x < d.box_b.cell_addr(pos.0, pos.1) + 2,
        d.box_b.smem_base <= x < d.box_b.smem_base + 8192,
{
    let j = lemma_row_byte(d, x);
    let rows = Seq::new(32, |i: int| d.box_b.st_row_addr(d.row0, d.chunk, i));
    let col = (x - rows[j]) / 2;
    let lane = 4 * (j % 8) + col / 2;
    let i = j / 8;
    let h = col % 2;
    lemma_tma_epi_stmatrix_cell(d.box_b, d.row0, d.chunk, lane, i, h);
    let r = d.row0 + 8 * (i % 2) + lane / 4;
    let c = 16 * d.chunk + 8 * (i / 2) + 2 * (lane % 4) + h;
    assert(matrix_coord(false, lane, i, h) == (j, col));
    assert(matrix_addr(rows, false, lane, i, h) == rows[j] + 2 * col);
    assert(d.box_b.cell_addr(r, c) == rows[j] + 2 * col);
    (r, c)
}

pub(super) proof fn lemma_distinct_stores(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    u: (int, int),
    v: (int, int),
    x: int,
)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        0 <= u.0 < 4,
        0 <= v.0 < 4,
        0 <= u.1 < 4 * rc.lay.n_blks,
        0 <= v.1 < 4 * rc.lay.n_blks,
        pf_written(pf_st_arg(rc, plan, u.0, u.1)).contains(x),
        pf_written(pf_st_arg(rc, plan, v.0, v.1)).contains(x),
    ensures
        u == v,
{
    lemma_pf_box_layout(rc, u.1 / 4);
    lemma_pf_box_layout(rc, v.1 / 4);
    let (r, c) = lemma_cell_byte(pf_st_arg(rc, plan, u.0, u.1), x);
    let (i, j) = lemma_cell_byte(pf_st_arg(rc, plan, v.0, v.1), x);
    assert(u.1 / 4 == v.1 / 4);
    if r != i || c != j {
        lemma_tma_epi_cells_disjoint(pf_box(rc, u.1 / 4), r, c, i, j);
    }
}

proof fn lemma_outside_bars(rc: PfRingCtx, rs: PfRingState, a: CtaState, k: nat, x: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        pf_ring_bar_vis(rc, rs, a),
        k < rc.lay.n_blks,
        pf_epi_blk(&rc.l, rc.place, rc.lay, k) <= x < pf_epi_blk(&rc.l, rc.place, rc.lay, k) + 8192,
    ensures
        forall|mb: int| #[trigger] a.barriers.dom().contains(mb) ==> !(mb <= x < mb + 8),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    reveal(pf_ring_bar_vis);
    assert forall|mb: int| #[trigger] a.barriers.dom().contains(mb) implies !(mb <= x < mb + 8) by {
        if mb != pf_epi_bar(&rc.l, rc.place, rc.lay) {
            let i = choose|i: nat|
                i < rc.lay.stages && (mb == pf_full_bar(&rc.l, rc.place, rc.lay, i) || mb
                    == pf_empty_bar(&rc.l, rc.place, rc.lay, i));
            assert(mb == pf_full_bar(&rc.l, rc.place, rc.lay, i) || mb == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                i,
            ));
        }
    }
}

pub(super) proof fn lemma_rows_fresh(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
)
    requires
        pf_reached(se, p, plan, g, a),
        g.phase == 1,
        plan.flavor is WgmmaTmaEpi,
        0 <= w < 4,
        g.epi_st_done[w] < 4 * plan.lay.n_blks,
        a.threads[32 * w].pc == pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int).pc,
    ensures
        ({
            let bx = pf_epi_box(
                &se.rc.l,
                se.rc.place,
                se.rc.lay,
                se.rc.ctx0,
                (g.epi_st_done[w] as int / 4) as nat,
            );
            let vc = vclock_join_range(a.vclock, 32 * w, 32 * w + 32, 128);
            let acq = tma_acq_join_range(a.tma_acquired, 32 * w, 32 * w + 32);
            forall|lane: int|
                0 <= lane < 32 ==> {
                    let addr = #[trigger] bx.st_row_addr(16 * w, g.epi_st_done[w] as int % 4, lane);
                    forall|x: int|
                        addr <= x < addr + 16 ==> #[trigger] smem_byte_writable(
                            vc,
                            acq,
                            a,
                            x,
                            false,
                        )
                }
        }),
{
    lemma_pc_bounds(se, p, plan, g, a);
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(se.rc, plan, w, sc);
    let bx = pf_epi_box(&se.rc.l, se.rc.place, se.rc.lay, se.rc.ctx0, (sc / 4) as nat);
    lemma_pf_box_layout(se.rc, sc / 4);
    let rows = Seq::new(32, |j: int| d.box_b.st_row_addr(16 * w, d.chunk, j));
    let vc = vclock_join_range(a.vclock, 32 * w, 32 * w + 32, 128);
    let acq = tma_acq_join_range(a.tma_acquired, 32 * w, 32 * w + 32);
    lemma_tma_epi_st_rows_valid(d.box_b, 16 * w, d.chunk);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let addr = #[trigger] bx.st_row_addr(16 * w, g.epi_st_done[w] as int % 4, lane);
        forall|x: int| addr <= x < addr + 16 ==> #[trigger] smem_byte_writable(vc, acq, a, x, false)
    } by {
        let addr = rows[lane];
        assert(addr % 16 == 0 && d.box_b.smem_base <= addr && addr + 16 <= d.box_b.smem_base
            + 8192);
        assert forall|x: int| addr <= x < addr + 16 implies #[trigger] smem_byte_writable(
            vc,
            acq,
            a,
            x,
            false,
        ) by {
            let y = x - x % 2;
            assert(in_row(rows, lane, y));
            assert(footprint(rows).contains(y));
            if x != y {
                assert(footprint(rows).map(|z: int| z + 1).contains(x));
            }
            assert(pf_future(se.rc, plan, a, w, sc, x));
            lemma_outside_bars(se.rc, g.ring, a, (sc / 4) as nat, x);
        }
    }
}

} // verus!
