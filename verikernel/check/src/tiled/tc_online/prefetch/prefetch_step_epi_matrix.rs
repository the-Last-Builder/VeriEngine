//! Extract the full warp frame and the two bytes contributed by each source half.
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_warp::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring_control::*;
use super::tma_epi_stmatrix::*;
use super::tma_epi_stmatrix_ex::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_written(d: EpiStMatrixArgs) -> Set<int> {
    let rows = Seq::new(32, |p: int| d.box_b.st_row_addr(d.row0, d.chunk, p));
    epi_written_bytes(footprint(rows))
}

pub(super) open spec fn pf_matrix_cell(
    sp: PfStepPair,
    d: EpiStMatrixArgs,
    lane: int,
    i: int,
    h: int,
) -> bool {
    let a = sp.pre;
    let b = sp.post;
    let l = 32 * d.g;
    let t = l + lane;
    let r = d.row0 + 8 * (i % 2) + lane / 4;
    let c = 16 * d.chunk + 8 * (i / 2) + 2 * (lane % 4) + h;
    let x = d.box_b.cell_addr(r, c);
    let clk = b.vclock[l][l];
    &&& (spec_current_r(a.threads[t], d.vals_r4[i]) matches Ok(v) && {
        let hv = bf16_half(v as u32, h);
        &&& b.smem.get(x) == Some((hv % 256) as int) && b.smem.get(x + 1) == Some((hv / 256) as int)
    })
    &&& smem_ideal_typed(Storage::Bf16, b.smem_ideal, x) == a.packed_regs[t].get(
        (d.vals_r4[i].id, h),
    )
    &&& b.smem_last_write.get(x) == Some((l as nat, clk)) && b.smem_last_write.get(x + 1) == Some(
        (l as nat, clk),
    )
    &&& !b.smem_tma_sync.dom().contains(x) && !b.smem_tma_sync.dom().contains(x + 1)
}

pub(super) open spec fn pf_matrix_move(sp: PfStepPair, d: EpiStMatrixArgs) -> bool {
    let a = sp.pre;
    let b = sp.post;
    let l = 32 * d.g;
    &&& cta_state_shapes(b, 128)
    &&& pf_ring_history(sp)
    &&& b.consumer_cursor == a.consumer_cursor && b.next_bulk_group == a.next_bulk_group
    &&& b.events == a.events && b.ideal_regs == a.ideal_regs && b.packed_regs == a.packed_regs
        && b.global_ideal == a.global_ideal
    &&& b.barriers == a.barriers && b.barrier_init_owner == a.barrier_init_owner
    &&& b.barrier_released == a.barrier_released && b.barrier_release_clock
        == a.barrier_release_clock
    &&& b.barrier_phase_vclock == a.barrier_phase_vclock && b.barrier_phase_tma
        == a.barrier_phase_tma
    &&& b.pending_loads == a.pending_loads && b.pending_wgmmas == a.pending_wgmmas
        && b.pending_stores == a.pending_stores
    &&& (forall|u: int|
        0 <= u < 128 ==> {
            let th = #[trigger] b.threads[u];
            if l <= u < l + 32 {
                th == spec_with_pc(a.threads[u], d.pc + 1) && b.vclock[u][l] >= b.vclock[l][l]
            } else {
                th == a.threads[u] && b.vclock[u] == a.vclock[u] && b.tma_acquired[u]
                    == a.tma_acquired[u]
            }
        })
    &&& (forall|u: int, j: int|
        0 <= u < 128 && 0 <= j < 128 ==> (#[trigger] b.vclock[u][j]) >= a.vclock[u][j])
    &&& (forall|u: int, mb: int, k: nat|
        0 <= u < 128 && tma_has_acquired(a.tma_acquired[u], mb, k) ==> tma_has_acquired(
            b.tma_acquired[u],
            mb,
            k,
        ))
    &&& (forall|x: int|
        !(#[trigger] pf_written(d).contains(x)) ==> pf_kept(sp, x) && b.smem_last_reads.get(x)
            == a.smem_last_reads.get(x))
    &&& forall|lane: int, i: int, h: int|
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> #[trigger] pf_matrix_cell(sp, d, lane, i, h)
}

pub(super) open spec fn pf_matrix_step(se: PfStepEnv, sp: PfStepPair, d: EpiStMatrixArgs) -> bool {
    cta_step_warp(
        &se.rc.l,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        sp.pre,
        sp.post,
        d.g,
        d.pc,
    )
}

proof fn lemma_pf_matrix_shape(se: PfStepEnv, sp: PfStepPair, d: EpiStMatrixArgs)
    requires
        se.contexts.len() == 128,
        cta_state_shapes(sp.pre, 128),
        pf_warp_site(se, sp.pre, d),
        pf_matrix_step(se, sp, d),
        sp.post.threads.len() == 128,
    ensures
        cta_state_shapes(sp.post, 128),
        pf_ring_history(sp),
        sp.post.consumer_cursor == sp.pre.consumer_cursor,
        sp.post.next_bulk_group == sp.pre.next_bulk_group,
        forall|u: int|
            0 <= u < 128 ==> (#[trigger] sp.post.tma_acquired[u]) == if 32 * d.g <= u < 32 * d.g
                + 32 {
                tma_acq_join_range(sp.pre.tma_acquired, 32 * d.g, 32 * d.g + 32)
            } else {
                sp.pre.tma_acquired[u]
            },
{
    let l = 32 * d.g;
    lemma_vclock_join_ge_wf(sp.pre.vclock, l, l + 32, 128, l, l);
    reveal(cta_step_warp);
}

pub(super) proof fn lemma_pf_matrix_move(se: PfStepEnv, sp: PfStepPair, d: EpiStMatrixArgs)
    requires
        se.contexts.len() == 128,
        cta_state_shapes(sp.pre, 128),
        pf_warp_site(se, sp.pre, d),
        pf_matrix_step(se, sp, d),
        sp.post.threads.len() == 128,
    ensures
        pf_matrix_move(sp, d),
{
    let a = sp.pre;
    let b = sp.post;
    let l = 32 * d.g;
    lemma_pf_matrix_shape(se, sp, d);
    lemma_tma_epi_stmatrix_step(pf_epi_ctx(se), a, b, d);
    assert forall|u: int, j: int| 0 <= u < 128 && 0 <= j < 128 implies (#[trigger] b.vclock[u][j])
        >= a.vclock[u][j] by {}
    assert forall|u: int, mb: int, k: nat|
        0 <= u < 128 && tma_has_acquired(a.tma_acquired[u], mb, k) implies tma_has_acquired(
        b.tma_acquired[u],
        mb,
        k,
    ) by {
        if l <= u < l + 32 {
            lemma_tma_acq_join_dom_ge(a.tma_acquired, l, l + 32, u, mb);
        }
    }
    assert forall|u: int| 0 <= u < 128 implies {
        let th = #[trigger] b.threads[u];
        if l <= u < l + 32 {
            th == spec_with_pc(a.threads[u], d.pc + 1) && b.vclock[u][l] >= b.vclock[l][l]
        } else {
            th == a.threads[u] && b.vclock[u] == a.vclock[u] && b.tma_acquired[u]
                == a.tma_acquired[u]
        }
    } by {
        if l <= u < l + 32 {
            assert(b.threads[l + (u - l)] == spec_with_pc(a.threads[u], d.pc + 1));
        }
    }
    assert forall|x: int| !(#[trigger] pf_written(d).contains(x)) implies pf_kept(sp, x)
        && b.smem_last_reads.get(x) == a.smem_last_reads.get(x) by {
        let rows = Seq::new(32, |p: int| d.box_b.st_row_addr(d.row0, d.chunk, p));
        let fp = footprint(rows);
        assert(!fp.union(fp.map(|x: int| x + 1)).contains(x));
        assert(b.smem.get(x) == a.smem.get(x));
    }
    assert forall|lane: int, i: int, h: int|
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies #[trigger] pf_matrix_cell(
        sp,
        d,
        lane,
        i,
        h,
    ) by {
        let x = d.box_b.cell_addr(
            d.row0 + 8 * (i % 2) + lane / 4,
            16 * d.chunk + 8 * (i / 2) + 2 * (lane % 4) + h,
        );
        assert(b.smem.dom().contains(x));
    }
}

} // verus!
