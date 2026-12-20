//! Assemble a 64-column staging box from the four warps and their completed chunks.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_stores::*;
use super::tma_epi_store::*;
use super::tma_epi_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_pf_box_layout(rc: PfRingCtx, blk: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        0 <= blk < rc.lay.n_blks,
    ensures
        ({
            let b = pf_box(rc, blk);
            let m = rc.l.tensor_maps@[rc.lay.c_map_id as int];
            let coords = seq![pf_col(rc, 64 * blk), pf_row(rc, 0)];
            &&& b.smem_base == pf_reg_base(&rc.l, rc.place, rc.lay.arena_region) + rc.lay.epi_off
                + 8192 * blk
            &&& b.valid() && b.box_rows == 64 && rc.lay.epi_blk_bytes == 8192
            &&& rc.lay.c_map_id < rc.l.tensor_maps@.len() && m.buf_id == rc.lay.out_buf
            &&& b.matches_map(m, coords)
            &&& buffer_dtype_at(&rc.s, m.buf_id as int) == Storage::Bf16
            &&& smem_span_bound(&rc.l, rc.place, b.smem_base, 8192)
            &&& b.smem_base + 8192 <= 4294967296
            &&& rc.lay.tile_n == 64 * rc.lay.n_blks
        }),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_pf_output_layout(rc);
    reveal(PrefetchLayout::valid);
    assert(pf_epi_blk(&rc.l, rc.place, rc.lay, blk as nat) % 1024 == 0);
    assert(blk * rc.lay.epi_blk_bytes == 8192 * blk) by (nonlinear_arith)
        requires
            rc.lay.epi_blk_bytes == 8192,
    ;
}

pub(super) open spec fn pf_box_staged(g: PrefetchGhost, blk: int) -> bool {
    forall|w: int| 0 <= w < 4 ==> (#[trigger] g.epi_st_done[w]) >= 4 * blk + 4
}

pub(super) open spec fn pf_box_data(rc: PfRingCtx, st: CtaState, blk: int) -> TmaEpiBoxData {
    let b = pf_box(rc, blk);
    TmaEpiBoxData {
        box_b: b,
        halves: |r: int, c: int|
            {
                let ma = b.cell_addr(r, c);
                (st.smem[ma] + 256 * st.smem[ma + 1]) as u16
            },
        ideals: |r: int, c: int|
            smem_ideal_typed(Storage::Bf16, st.smem_ideal, b.cell_addr(r, c))->Some_0,
    }
}

pub(super) open spec fn pf_box_bytes(d: TmaEpiBoxData, r: int, c: int) -> Seq<int> {
    let hv = (d.halves)(r, c);
    seq![(hv % 256) as int, (hv / 256) as int]
}

proof fn lemma_pf_half_bytes(lo: int, hi: int)
    requires
        0 <= lo < 256,
        0 <= hi < 256,
    ensures
        (lo + 256 * hi) as u16 % 256 == lo,
        (lo + 256 * hi) as u16 / 256 == hi,
{
}

pub(super) proof fn lemma_pf_box_contents(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    blk: int,
)
    requires
        pf_step_env_ok(se),
        se.rc.lay == plan.lay,
        plan.flavor is WgmmaTmaEpi,
        pf_epi_tma_smem_inv(se, plan, g, st),
        pf_box_staged(g, blk),
        0 <= blk < plan.lay.n_blks,
        plan.lay.is_tma_epi(),
    ensures
        ({
            let d = pf_box_data(se.rc, st, blk);
            &&& tma_epi_box_smem_ok(st, d)
            &&& forall|k: int|
                0 <= k < 4096 ==> pf_out_cell_ok(
                    se.rc,
                    #[trigger] d.box_b.global_pos(k / 64, k % 64),
                    pf_box_bytes(d, k / 64, k % 64),
                    (d.ideals)(k / 64, k % 64),
                )
        }),
{
    let rc = se.rc;
    lemma_pf_box_layout(rc, blk);
    let b = pf_box(rc, blk);
    let d = pf_box_data(rc, st, blk);
    assert forall|r: int, c: int| 0 <= r < 64 && 0 <= c < 64 implies {
        let ma = #[trigger] b.cell_addr(r, c);
        let hv = (d.halves)(r, c);
        &&& st.smem.dom().contains(ma) && st.smem.dom().contains(ma + 1)
        &&& st.smem[ma] == (hv % 256) as int && st.smem[ma + 1] == (hv / 256) as int
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, ma) == Some((d.ideals)(r, c))
        &&& pf_out_cell_ok(rc, b.global_pos(r, c), pf_box_bytes(d, r, c), (d.ideals)(r, c))
    } by {
        let w = r / 16;
        let sc = 4 * blk + c / 16;
        let f = plan.flavor;
        assert(pf_epi_st_chunk_ok(
            rc,
            g,
            st,
            f->WgmmaTmaEpi_epi_arrive_pc,
            f->WgmmaTmaEpi_epi_wait_pc,
            w,
            sc,
        )) by {
            reveal(pf_epi_tma_smem_inv);
            assert(g.epi_st_done[w] > sc);
        }
        let ma = b.cell_addr(r, c);
        let bytes = seq![st.smem[ma], st.smem[ma + 1]];
        assert(st.smem.dom().contains(ma) && st.smem.dom().contains(ma + 1) && smem_ideal_typed(
            Storage::Bf16,
            st.smem_ideal,
            ma,
        ) is Some && pf_out_cell_ok(rc, b.global_pos(r, c), bytes, (d.ideals)(r, c))) by {
            reveal(pf_epi_st_chunk_ok);
            assert(sc / 4 == blk && sc % 4 == c / 16);
        }
        assert(0 <= bytes[0] < 256 && 0 <= bytes[1] < 256) by {
            reveal(pf_out_cell_ok);
        }
        lemma_pf_half_bytes(bytes[0], bytes[1]);
        assert(pf_box_bytes(d, r, c) =~= bytes);
    }
    reveal(tma_epi_box_smem_ok);
    assert forall|k: int| 0 <= k < 4096 implies pf_out_cell_ok(
        rc,
        #[trigger] b.global_pos(k / 64, k % 64),
        pf_box_bytes(d, k / 64, k % 64),
        (d.ideals)(k / 64, k % 64),
    ) by {
        assert(st.smem.dom().contains(b.cell_addr(k / 64, k % 64)));
    }
}

pub(super) proof fn lemma_pf_box_readable(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    blk: int,
)
    requires
        pf_step_env_ok(se),
        se.rc.lay == plan.lay,
        plan.flavor is WgmmaTmaEpi,
        plan.lay.is_tma_epi(),
        pf_epi_tma_smem_inv(se, plan, g, st),
        pf_box_staged(g, blk),
        0 <= blk < plan.lay.n_blks,
        st.threads[0].pc > plan.flavor->WgmmaTmaEpi_epi_wait_pc + 1,
    ensures
        forall|x: int|
            pf_box(se.rc, blk).smem_base <= x < pf_box(se.rc, blk).smem_base + 8192
                ==> #[trigger] smem_byte_readable(st.vclock[0], st.tma_acquired[0], st, x, true),
{
    let rc = se.rc;
    lemma_pf_box_layout(rc, blk);
    let b = pf_box(rc, blk);
    assert forall|x: int|
        b.smem_base <= x < b.smem_base + 8192 implies #[trigger] smem_byte_readable(
        st.vclock[0],
        st.tma_acquired[0],
        st,
        x,
        true,
    ) by {
        let (r, c, off) = lemma_tma_epi_byte_in_tile(b, x);
        let w = r / 16;
        let sc = 4 * blk + c / 16;
        let f = plan.flavor;
        assert(pf_epi_st_chunk_ok(
            rc,
            g,
            st,
            f->WgmmaTmaEpi_epi_arrive_pc,
            f->WgmmaTmaEpi_epi_wait_pc,
            w,
            sc,
        )) by {
            reveal(pf_epi_tma_smem_inv);
            assert(g.epi_st_done[w] > sc);
        }
        reveal(pf_epi_st_chunk_ok);
        assert(sc / 4 == blk && sc % 4 == c / 16);
        assert(x == b.cell_addr(r, c) + off);
    }
}

} // verus!
