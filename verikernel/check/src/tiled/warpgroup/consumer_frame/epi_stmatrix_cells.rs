//! Opaque `StMatrixX4B16` warp-step specs (`stmatrix_step_pre`, `stmatrix_post_state`),
//! row validity (`lemma_stmatrix_rows_ok`), and single-cell postcondition (`lemma_stmatrix_one_cell`).
use super::epi_geom::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds::WarpState;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Bundled precondition predicate for `StMatrixX4B16` warp step.
#[verifier::opaque]
pub open spec fn stmatrix_step_pre(
    sc: WgStMatStepCtx,
    pre: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
) -> bool {
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, sc.members.len());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    &&& sc.geom.valid()
    &&& cta_state_shapes(pre, sc.members.len())
    &&& 0 <= sc.cwg < sc.geom.cons_wgs && 0 <= sc.warp < 4 && 0 <= sc.chunk < sc.geom.tile_n / 16
    &&& 128 + 128 * sc.geom.cons_wgs <= sc.members.len()
    &&& sc.pc < sc.lines.len()
    &&& sc.lines[sc.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false },
    })
    &&& placement::general_binding(&sc.l, sc.place, sc.region_id) matches Some(range) && range.base
        <= sc.geom.epi_base && sc.geom.epi_base + sc.geom.epi_bytes() <= range.base + range.bytes
        && range.base + range.bytes <= 4294967296
    &&& (forall|lane: int|
        0 <= lane < 32 ==> {
            let th = pre.threads[leader + lane];
            &&& th.pc == sc.pc
            &&& pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader]
            &&& wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                leader + lane,
                KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false },
            )
            &&& spec_current_r(th, addr_r) == Ok(
                #[trigger] sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane),
            )
            &&& (forall|i: int|
                0 <= i < 4 ==> spec_current_r(th, #[trigger] vals_r4[i]) is Ok && (forall|h: int|
                    0 <= h < 2 ==> #[trigger] pre.packed_regs[leader + lane].dom().contains(
                        (vals_r4[i].id, h),
                    )))
        })
    &&& (forall|p: int|
        0 <= p < 32 ==> {
            let r = #[trigger] sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p);
            &&& smem_free_of_pending_loads(pre.pending_loads, r, 16)
            &&& smem_free_of_unread_stores(pre.pending_stores, r, 16)
            &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r, 16)
            &&& (forall|a: int|
                r <= a < r + 16 ==> #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false))
        })
}

/// Deterministic post-state constructor for `StMatrixX4B16`.
#[verifier::opaque]
pub open spec fn stmatrix_post_state(
    sc: WgStMatStepCtx,
    pre: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
) -> (CtaState, nat) {
    let n = sc.members.len();
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l2: int| IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
        ),
        traces: pre.events.subrange(leader, leader + 32),
    };
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let halves = smem_halves(pre.smem);
    let next_halves = warp_mat::stored(w_ws, halves, r_seq, vals_r4, false);
    let fp = warp_mat::footprint(r_seq);
    let written_bytes = fp.union(fp.map(|a: int| a + 1));
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    let inst = KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false };
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 32 {
                    spec_with_pc(pre.threads[t], sc.pc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        smem: Map::new(
            pre.smem.dom().union(written_bytes),
            |a: int|
                if fp.contains(a) {
                    (next_halves[a] % 256) as int
                } else if fp.contains(a - 1) {
                    (next_halves[a - 1] / 256) as int
                } else {
                    pre.smem[a]
                },
        ),
        smem_ideal: Map::new(
            pre.smem_ideal.dom().difference(fp.map(|a: int| a + 1)).union(fp),
            |a: int|
                if fp.contains(a) {
                    let p = choose|p: int| #[trigger] warp_mat::in_row(r_seq, p, a);
                    let (lane, i, h) = warp_mat::matrix_slot(false, p, (a - r_seq[p]) / 2);
                    (Storage::Bf16, pre.packed_regs[leader + lane][(vals_r4[i].id, h)])
                } else {
                    pre.smem_ideal[a]
                },
        ),
        smem_last_write: Map::new(
            pre.smem_last_write.dom().union(written_bytes),
            |a: int|
                if written_bytes.contains(a) {
                    (leader as nat, clk_w)
                } else {
                    pre.smem_last_write[a]
                },
        ),
        smem_last_reads: Map::new(
            pre.smem_last_reads.dom().difference(written_bytes),
            |a: int| pre.smem_last_reads[a],
        ),
        smem_tma_sync: Map::new(
            pre.smem_tma_sync.dom().difference(written_bytes),
            |a: int| pre.smem_tma_sync[a],
        ),
        smem_unpublished_generic: Map::new(
            pre.smem_unpublished_generic.dom().union(written_bytes),
            |a: int|
                if fp.contains(a) {
                    let p = choose|p: int| #[trigger] warp_mat::in_row(r_seq, p, a);
                    let (lane, _, _) = warp_mat::matrix_slot(false, p, (a - r_seq[p]) / 2);
                    (leader + lane) as nat
                } else if fp.contains(a - 1) {
                    let p = choose|p: int| #[trigger] warp_mat::in_row(r_seq, p, a - 1);
                    let (lane, _, _) = warp_mat::matrix_slot(false, p, (a - 1 - r_seq[p]) / 2);
                    (leader + lane) as nat
                } else {
                    pre.smem_unpublished_generic[a]
                },
        ),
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
    (post, clk_w)
}

/// Row validity, disjointness, and even-address footprint (no `stmatrix_post_state`).
pub proof fn lemma_stmatrix_rows_ok(
    sc: WgStMatStepCtx,
    pre: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
    ensures
        ({
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let w_ws = WarpState {
                threads: pre.threads.subrange(leader, leader + 32),
                ideals: Seq::new(
                    32,
                    |l2: int|
                        IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
                ),
                traces: pre.events.subrange(leader, leader + 32),
            };
            let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
            let fp = warp_mat::footprint(r_seq);
            let range = placement::general_binding(&sc.l, sc.place, sc.region_id)->Some_0;
            &&& placement::general_binding(&sc.l, sc.place, sc.region_id) is Some
            &&& warp_mat::rows(w_ws, addr_r) == r_seq
            &&& warp_mat::valid_rows(range, w_ws, addr_r)
            &&& warp_mat::disjoint_rows(r_seq)
            &&& warp_mat::sources(w_ws, vals_r4)
            &&& (forall|a: int| #[trigger]
                fp.contains(a) ==> a % 2 == 0 && !fp.contains(a + 1) && !fp.contains(a - 1))
        }),
{
    hide(WgEpiGeom::stmatrix_row);
    hide(wgmma_reg_hazard_free);
    hide(smem_byte_writable);
    reveal(stmatrix_step_pre);
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l2: int| IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
        ),
        traces: pre.events.subrange(leader, leader + 32),
    };
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let range = placement::general_binding(&sc.l, sc.place, sc.region_id)->Some_0;
    assert forall|p: int| 0 <= p < 32 implies {
        let a = #[trigger] r_seq[p];
        spec_current_r(w_pre[p], addr_r) == Ok(a) && a % 16 == 0 && range.base <= a && a + 16
            <= range.base + range.bytes
    } by {
        assert(w_pre[p] == pre.threads[leader + p]);
        assert(r_seq[p] == sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
        let l0 = 4 * (p % 8);
        let i0 = p / 8;
        assert(warp_mat::matrix_coord(false, l0, i0, 0) == (p, 0int));
        lemma_stmatrix_coord_bijection(sc.geom, sc.cwg, sc.warp, sc.chunk, l0, i0, 0);
    }
    assert(warp_mat::rows(w_ws, addr_r) =~= r_seq);
    assert(warp_mat::valid_rows(range, w_ws, addr_r));
    assert forall|p: int, q: int| 0 <= p < 32 && 0 <= q < 32 && p != q implies r_seq[p] + 16
        <= r_seq[q] || r_seq[q] + 16 <= r_seq[p] by {
        lemma_stmatrix_rows_disjoint(
            sc.geom,
            (sc.cwg, sc.warp, sc.chunk, p),
            (sc.cwg, sc.warp, sc.chunk, q),
        );
    }
    let fp = warp_mat::footprint(r_seq);
    assert forall|a: int| #[trigger] fp.contains(a) implies a % 2 == 0 && !fp.contains(a + 1)
        && !fp.contains(a - 1) by {
        let p = choose|p: int| #[trigger] warp_mat::in_row(r_seq, p, a);
        assert(a % 2 == 0);
    }
    assert forall|lane: int, i: int| 0 <= lane < 32 && 0 <= i < 4 implies #[trigger] spec_current_r(
        w_ws.threads[lane],
        vals_r4[i],
    ) is Ok by {
        assert(spec_current_r(pre.threads[leader + lane], addr_r) == Ok(
            sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane),
        ));
    }
}

/// Single-cell postcondition for one concrete `(lane, i, h)` (no nested `forall`).
pub proof fn lemma_stmatrix_one_cell(
    sc: WgStMatStepCtx,
    pre: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
    lane: int,
    i: int,
    h: int,
)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2,
    ensures
        ({
            let (post, clk_w) = stmatrix_post_state(sc, pre, addr_r, vals_r4);
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
            let fp = warp_mat::footprint(r_seq);
            let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
            let ai = 8 * sc.chunk + 2 * i + h;
            let (wg_row, col) = wg::d_coord(32 * sc.warp + lane, ai);
            let phys = sc.geom.elem_phys(64 * sc.cwg + wg_row, col);
            let hbits = bf16_half(
                spec_current_r(pre.threads[leader + lane], vals_r4[i])->Ok_0 as u32,
                h,
            ) as int;
            &&& sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p) + 2 * col8 == phys
            &&& warp_mat::matrix_addr(r_seq, false, lane, i, h) == phys
            &&& fp.contains(phys) && !fp.contains(phys + 1) && !fp.contains(phys - 1)
            &&& post.smem.get(phys) == Some(hbits % 256)
            &&& post.smem.get(phys + 1) == Some(hbits / 256)
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                pre.packed_regs[leader + lane][(vals_r4[i].id, h)],
            )
            &&& post.smem_ideal.get(phys) == Some(
                (Storage::Bf16, pre.packed_regs[leader + lane][(vals_r4[i].id, h)]),
            )
            &&& post.smem_ideal.get(phys + 1) is None
            &&& post.smem_last_write.get(phys) == Some((leader as nat, clk_w))
            &&& post.smem_last_write.get(phys + 1) == Some((leader as nat, clk_w))
            &&& !post.smem_tma_sync.dom().contains(phys)
            &&& !post.smem_tma_sync.dom().contains(phys + 1)
            &&& post.smem_unpublished_generic.get(phys) == Some((leader + lane) as nat)
            &&& post.smem_unpublished_generic.get(phys + 1) == Some((leader + lane) as nat)
        }),
{
    lemma_stmatrix_rows_ok(sc, pre, addr_r, vals_r4);
    reveal(stmatrix_step_pre);
    reveal(stmatrix_post_state);
    lemma_stmatrix_coord_bijection(sc.geom, sc.cwg, sc.warp, sc.chunk, lane, i, h);
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let fp = warp_mat::footprint(r_seq);
    let (p, _) = warp_mat::matrix_coord(false, lane, i, h);
    let ma = warp_mat::matrix_addr(r_seq, false, lane, i, h);
    assert(warp_mat::in_row(r_seq, p, ma));
    vstd::set_lib::lemma_int_range(0, 4294967296);
    assert(fp.contains(ma) && fp.map(|a: int| a + 1).contains(ma + 1));
    assert((choose|q: int| #[trigger] warp_mat::in_row(r_seq, q, ma)) == p);
    assert(warp_mat::matrix_slot(false, p, (ma - r_seq[p]) / 2) == (lane, i, h));
    let _ = sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane);
}

} // verus!
