//! Shared-memory updates for a warp storing a 16x16 tile.
use super::tma_epi_cvt::*;
use super::tma_epi_stmatrix::*;
use super::tma_epi_types::*;
use crate::model_proofs::warp_matrix::matrix as wm_proofs;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Named written-bytes set `fp U (fp + 1)` to avoid anonymous closure mismatch.
pub open spec fn epi_written_bytes(fp: Set<int>) -> Set<int> {
    fp.union(fp.map(|x: int| x + 1))
}

/// Write both bytes of each half and preserve the bytes outside the footprint.
proof fn lemma_stmatrix_bytes(
    smem: Map<int, int>,
    r: Seq<int>,
    next_halves: Map<int, u16>,
) -> (smem2: Map<int, int>)
    ensures
        ({
            let fp = warp_mat::footprint(r);
            &&& (forall|x: int| #[trigger]
                fp.contains(x) ==> smem2.get(x) == Some((next_halves[x] % 256) as int) && smem2.get(
                    x + 1,
                ) == Some((next_halves[x] / 256) as int))
            &&& (forall|x: int|
                !fp.contains(x) && !fp.contains(x - 1) ==> (#[trigger] smem2.get(x)) == smem.get(x))
        }),
{
    let fp = warp_mat::footprint(r);
    let wb = epi_written_bytes(fp);
    let smem2 = Map::new(
        smem.dom().union(wb),
        |x: int|
            if fp.contains(x) {
                (next_halves[x] % 256) as int
            } else if fp.contains(x - 1) {
                (next_halves[x - 1] / 256) as int
            } else {
                smem[x]
            },
    );
    assert forall|x: int| #[trigger] fp.contains(x) implies !fp.contains(x + 1) && smem2.get(x)
        == Some((next_halves[x] % 256) as int) && smem2.get(x + 1) == Some(
        (next_halves[x] / 256) as int,
    ) by {
        let p = choose|p: int| #[trigger] warp_mat::in_row(r, p, x);
        assert(x % 2 == 0);
        if fp.contains(x + 1) {
            let q = choose|q: int| 0 <= q < 32 && #[trigger] warp_mat::in_row(r, q, x + 1);
            assert((x + 1) % 2 == 0);
        }
        assert(fp.map(|y: int| y + 1).contains(x + 1));
    }
    assert forall|x: int| !fp.contains(x) && !fp.contains(x - 1) implies (#[trigger] smem2.get(x))
        == smem.get(x) by {
        assert(!wb.contains(x)) by {
            if fp.map(|y: int| y + 1).contains(x) {
                let y = choose|y: int| fp.contains(y) && y + 1 == x;
                assert(y == x - 1);
            }
        }
    }
    smem2
}

/// Recover the source register and half from the start address of a stored half.
#[verifier::opaque]
spec fn stmatrix_slot_at(r: Seq<int>, x: int) -> (int, int, int) {
    let p = choose|p: int| #[trigger] warp_mat::in_row(r, p, x);
    warp_mat::matrix_slot(false, p, (x - r[p]) / 2)
}

proof fn lemma_stmatrix_slot_at(
    a: EpiStMatrixArgs,
    w_ws: rounds::WarpState,
    r: Seq<int>,
    lane: int,
    i: int,
    h: int,
)
    requires
        r == warp_mat::rows(w_ws, a.addr_r),
        warp_mat::valid_rows(a.range, w_ws, a.addr_r),
        warp_mat::disjoint_rows(r),
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2,
    ensures
        ({
            let fp = warp_mat::footprint(r);
            let ma = warp_mat::matrix_addr(r, false, lane, i, h);
            &&& fp.contains(ma) && !fp.contains(ma + 1)
            &&& !fp.map(|x: int| x + 1).contains(ma)
            &&& fp.map(|x: int| x + 1).contains(ma + 1)
            &&& stmatrix_slot_at(r, ma) == (lane, i, h)
        }),
{
    let fp = warp_mat::footprint(r);
    wm_proofs::lemma_matrix_coord(a.range, w_ws, a.addr_r, false, lane, i, h);
    let ma = warp_mat::matrix_addr(r, false, lane, i, h);
    let (p, col) = warp_mat::matrix_coord(false, lane, i, h);
    assert(stmatrix_slot_at(r, ma) == (lane, i, h)) by {
        reveal(stmatrix_slot_at);
        wm_proofs::unique_provider(r, p, ma);
        assert((ma - r[p]) / 2 == col);
    }
    assert(!fp.contains(ma + 1) && !fp.map(|x: int| x + 1).contains(ma)) by {
        if fp.contains(ma + 1) {
            let q = choose|q: int| 0 <= q < 32 && #[trigger] warp_mat::in_row(r, q, ma + 1);
            assert((ma + 1) % 2 == 0 && ma % 2 == 0);
        }
        if fp.map(|x: int| x + 1).contains(ma) {
            let x0 = choose|x0: int| fp.contains(x0) && x0 + 1 == ma;
            let q = choose|q: int| 0 <= q < 32 && #[trigger] warp_mat::in_row(r, q, x0);
            assert(x0 % 2 == 0 && ma % 2 == 0);
        }
    }
    assert(fp.map(|x: int| x + 1).contains(ma + 1));
}

/// Construct the updated SMEM byte/ideal/unpublished maps for `StMatrixX4B16 { trans: false }`.
proof fn lemma_stmatrix_build_smem(
    pre: CtaState,
    a: EpiStMatrixArgs,
    w_ws: rounds::WarpState,
    r: Seq<int>,
) -> (out: (Map<int, int>, Map<int, (Storage, Cut)>, Map<int, nat>))
    requires
        0 <= a.g && 32 * a.g + 32 <= pre.threads.len(),
        cta_state_shapes(pre, pre.threads.len()),
        w_ws.threads == pre.threads.subrange(32 * a.g, 32 * a.g + 32),
        r == warp_mat::rows(w_ws, a.addr_r),
        warp_mat::valid_rows(a.range, w_ws, a.addr_r),
        warp_mat::disjoint_rows(r),
    ensures
        ({
            let leader = 32 * a.g;
            let fp = warp_mat::footprint(r);
            let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r, a.vals_r4, false);
            let (smem2, ideal2, unpub2) = out;
            &&& (forall|x: int| #[trigger]
                fp.contains(x) ==> smem2.get(x) == Some((next_halves[x] % 256) as int) && smem2.get(
                    x + 1,
                ) == Some((next_halves[x] / 256) as int))
            &&& (forall|x: int|
                !fp.contains(x) && !fp.contains(x - 1) ==> (#[trigger] smem2.get(x))
                    == pre.smem.get(x))
            &&& (forall|x: int|
                !fp.contains(x) && !fp.contains(x - 1) ==> (#[trigger] ideal2.get(x))
                    == pre.smem_ideal.get(x) && unpub2.get(x) == pre.smem_unpublished_generic.get(
                    x,
                ))
            &&& (forall|lane: int, i: int, h: int|
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, i, h);
                    &&& ideal2.get(ma) == Some(
                        (Storage::Bf16, pre.packed_regs[leader + lane][(a.vals_r4[i].id, h)]),
                    )
                    &&& ideal2.get(ma + 1) is None
                    &&& unpub2.get(ma) == Some((leader + lane) as nat)
                    &&& unpub2.get(ma + 1) == Some((leader + lane) as nat)
                })
        }),
{
    let leader = 32 * a.g;
    let fp = warp_mat::footprint(r);
    let wb = epi_written_bytes(fp);
    let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r, a.vals_r4, false);
    let smem2 = lemma_stmatrix_bytes(pre.smem, r, next_halves);
    let ideal2 = Map::new(
        pre.smem_ideal.dom().union(fp).difference(fp.map(|x: int| x + 1)),
        |x: int|
            if fp.contains(x) {
                let (lane, i, h) = stmatrix_slot_at(r, x);
                (Storage::Bf16, pre.packed_regs[leader + lane][(a.vals_r4[i].id, h)])
            } else {
                pre.smem_ideal[x]
            },
    );
    let unpub2 = Map::new(
        pre.smem_unpublished_generic.dom().union(wb),
        |x: int|
            if fp.contains(x) {
                let (lane, _, _) = stmatrix_slot_at(r, x);
                (leader + lane) as nat
            } else if fp.contains(x - 1) {
                let (lane, _, _) = stmatrix_slot_at(r, x - 1);
                (leader + lane) as nat
            } else {
                pre.smem_unpublished_generic[x]
            },
    );
    assert forall|x: int| !fp.contains(x) && !fp.contains(x - 1) implies (#[trigger] ideal2.get(x))
        == pre.smem_ideal.get(x) && unpub2.get(x) == pre.smem_unpublished_generic.get(x) by {
        assert(!wb.contains(x)) by {
            if fp.map(|y: int| y + 1).contains(x) {
                let y = choose|y: int| fp.contains(y) && y + 1 == x;
                assert(y == x - 1);
            }
        }
    }
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, i, h);
        &&& ideal2.get(ma) == Some(
            (Storage::Bf16, pre.packed_regs[leader + lane][(a.vals_r4[i].id, h)]),
        )
        &&& ideal2.get(ma + 1) is None
        &&& unpub2.get(ma) == Some((leader + lane) as nat)
        &&& unpub2.get(ma + 1) == Some((leader + lane) as nat)
    } by {
        lemma_stmatrix_slot_at(a, w_ws, r, lane, i, h);
    }
    (smem2, ideal2, unpub2)
}

/// Construct the `StMatrixX4B16` post-state and prove all SMEM/vclock/map postconditions.
pub(super) proof fn lemma_stmatrix_post_maps(
    pre: CtaState,
    a: EpiStMatrixArgs,
    w_ws: rounds::WarpState,
    r: Seq<int>,
) -> (post: CtaState)
    requires
        0 <= a.g && 32 * a.g + 32 <= pre.threads.len(),
        cta_state_shapes(pre, pre.threads.len()),
        w_ws.threads == pre.threads.subrange(32 * a.g, 32 * a.g + 32),
        r == warp_mat::rows(w_ws, a.addr_r),
        warp_mat::valid_rows(a.range, w_ws, a.addr_r),
        warp_mat::disjoint_rows(r),
    ensures
        cta_state_shapes(post, pre.threads.len()),
        vclock_join_range(pre.vclock, 32 * a.g, 32 * a.g + 32, pre.threads.len()).len()
            == pre.threads.len(),
        ({
            let n = pre.threads.len();
            let leader = 32 * a.g;
            let fp = warp_mat::footprint(r);
            let wb = epi_written_bytes(fp);
            let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r, a.vals_r4, false);
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            let clk_w = vc_w[leader] + 1;
            let vc_after = vc_w.update(leader, clk_w);
            let inst = KernelInst::StMatrixX4B16 {
                addr_r: a.addr_r,
                vals_r4: a.vals_r4,
                trans: false,
            };
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[leader + lane]) == spec_with_pc(
                    pre.threads[leader + lane],
                    a.pc + 1,
                ))
            &&& (forall|t: int|
                0 <= t < n && !(leader <= t < leader + 32) ==> (#[trigger] post.threads[t])
                    == pre.threads[t])
            &&& (forall|x: int| #[trigger]
                fp.contains(x) ==> post.smem.get(x) == Some((next_halves[x] % 256) as int)
                    && post.smem.get(x + 1) == Some((next_halves[x] / 256) as int))
            &&& (forall|x: int|
                !fp.contains(x) && !fp.contains(x - 1) ==> (#[trigger] post.smem.get(x))
                    == pre.smem.get(x))
            &&& (forall|x: int|
                !fp.contains(x) && !fp.contains(x - 1) ==> (#[trigger] post.smem_ideal.get(x))
                    == pre.smem_ideal.get(x) && post.smem_unpublished_generic.get(x)
                    == pre.smem_unpublished_generic.get(x))
            &&& (forall|lane: int, i: int, h: int|
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, i, h);
                    &&& post.smem_ideal.get(ma) == Some(
                        (Storage::Bf16, pre.packed_regs[leader + lane][(a.vals_r4[i].id, h)]),
                    )
                    &&& post.smem_ideal.get(ma + 1) is None
                    &&& post.smem_unpublished_generic.get(ma) == Some((leader + lane) as nat)
                    &&& post.smem_unpublished_generic.get(ma + 1) == Some((leader + lane) as nat)
                })
            &&& post.smem_last_write.dom() == pre.smem_last_write.dom().union(wb)
            &&& (forall|x: int|
                post.smem_last_write.dom().contains(x) ==> #[trigger] post.smem_last_write[x] == (
                if wb.contains(x) {
                    (leader as nat, clk_w)
                } else {
                    pre.smem_last_write[x]
                }))
            &&& post.smem_last_reads.dom() == pre.smem_last_reads.dom().difference(wb)
            &&& (forall|x: int|
                post.smem_last_reads.dom().contains(x) ==> #[trigger] post.smem_last_reads[x]
                    == pre.smem_last_reads[x])
            &&& post.smem_tma_sync.dom() == pre.smem_tma_sync.dom().difference(wb)
            &&& (forall|x: int|
                post.smem_tma_sync.dom().contains(x) ==> #[trigger] post.smem_tma_sync[x]
                    == pre.smem_tma_sync[x])
            &&& (forall|t: int|
                0 <= t < n ==> #[trigger] post.vclock[t] == (if leader <= t < leader + 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                }))
            &&& (forall|t: int|
                0 <= t < n ==> #[trigger] post.tma_acquired[t] == (if leader <= t < leader + 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                }))
            &&& post == (CtaState {
                threads: post.threads,
                smem: post.smem,
                smem_ideal: post.smem_ideal,
                smem_last_write: post.smem_last_write,
                smem_last_reads: post.smem_last_reads,
                smem_tma_sync: post.smem_tma_sync,
                smem_unpublished_generic: post.smem_unpublished_generic,
                vclock: post.vclock,
                tma_acquired: post.tma_acquired,
                wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst),
                ..pre
            })
        }),
{
    let n = pre.threads.len();
    let leader = 32 * a.g;
    let fp = warp_mat::footprint(r);
    let wb = epi_written_bytes(fp);
    let (smem2, ideal2, unpub2) = lemma_stmatrix_build_smem(pre, a, w_ws, r);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    crate::tiled::pipeline::cta_wf::lemma_vclock_join_ge_wf(
        pre.vclock,
        leader,
        leader + 32,
        n,
        leader,
        leader,
    );
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    let inst = KernelInst::StMatrixX4B16 { addr_r: a.addr_r, vals_r4: a.vals_r4, trans: false };
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    spec_with_pc(pre.threads[t], a.pc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        smem: smem2,
        smem_ideal: ideal2,
        smem_last_write: Map::new(
            pre.smem_last_write.dom().union(wb),
            |x: int|
                if wb.contains(x) {
                    (leader as nat, clk_w)
                } else {
                    pre.smem_last_write[x]
                },
        ),
        smem_last_reads: Map::new(
            pre.smem_last_reads.dom().difference(wb),
            |x: int| pre.smem_last_reads[x],
        ),
        smem_tma_sync: Map::new(
            pre.smem_tma_sync.dom().difference(wb),
            |x: int| pre.smem_tma_sync[x],
        ),
        smem_unpublished_generic: unpub2,
        vclock: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                },
        ),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst),
        ..pre
    };
    assert(cta_state_shapes(post, n));
    post
}

} // verus!
