//! Model-level `cta_step_warp` existence witness for `StMatrixX4B16`
//! at consumer warp `w = 4 + 4*cwg + warp`, avoiding `Map::new`/`Set::map` closure matching.
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use super::epi_stmatrix_frame::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Shared `WarpState` builder so callers and closers share one identical `Seq::new` closure.
spec fn stmatrix_warp_state(
    pre: CtaState,
    leader: int,
) -> verikernel_model::warp::rounds::WarpState {
    verikernel_model::warp::rounds::WarpState {
        threads: pre.threads.subrange(leader, leader + 32),
        ideals: Seq::new(
            32,
            |l2: int| IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
        ),
        traces: pre.events.subrange(leader, leader + 32),
    }
}

/// Isolated `cta_step_warp` closer using only flat facts (zero `stmatrix_step_pre`/`stmatrix_post_state`).
proof fn lemma_stmatrix_close_exists(
    sc: WgStMatStepCtx,
    pre: CtaState,
    post: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
    r: Seq<int>,
)
    requires
        cta_state_shapes(pre, sc.members.len()),
        cta_state_shapes(post, sc.members.len()),
        0 <= 4 + 4 * sc.cwg + sc.warp && 32 * (4 + 4 * sc.cwg + sc.warp) + 32 <= sc.members.len(),
        sc.pc < sc.lines.len(),
        ({
            let n = sc.members.len();
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_ws = stmatrix_warp_state(pre, leader);
            let fp = warp_mat::footprint(r);
            let wb = fp.union(fp.map(|a: int| a + 1));
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            let clk_w = vc_w[leader] + 1;
            let inst = KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false };
            let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r, vals_r4, false);
            &&& sc.lines[sc.pc as int] == (FlatPtxLine::Inst { inst })
            &&& r == warp_mat::rows(w_ws, addr_r)
            &&& placement::general_binding(&sc.l, sc.place, sc.region_id) matches Some(range)
                && warp_mat::valid_rows(range, w_ws, addr_r)
            &&& warp_mat::disjoint_rows(r) && warp_mat::sources(w_ws, vals_r4)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] w_pre[lane]).pc == sc.pc
                    && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader])
            &&& (forall|t: int|
                leader <= t < leader + 32 ==> #[trigger] wgmma_reg_hazard_free(
                    pre.pending_wgmmas,
                    t,
                    inst,
                ))
            &&& (forall|p: int|
                0 <= p < 32 ==> {
                    &&& smem_free_of_pending_loads(pre.pending_loads, #[trigger] r[p], 16)
                    &&& smem_free_of_unread_stores(pre.pending_stores, r[p], 16)
                    &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r[p], 16)
                    &&& (forall|a: int|
                        r[p] <= a < r[p] + 16 ==> #[trigger] smem_byte_writable(
                            vc_w,
                            acq_w,
                            pre,
                            a,
                            false,
                        ))
                })
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 32 {
                    spec_with_pc(pre.threads[t], sc.pc + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.vclock[t]) == (if leader <= t < leader + 32 {
                    vc_w.update(leader, clk_w)
                } else {
                    pre.vclock[t]
                }))
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.tma_acquired[t]) == (if leader <= t < leader + 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                }))
            &&& (forall|a: int| #[trigger]
                post.smem_last_write.dom().contains(a) <==> (pre.smem_last_write.dom().contains(a)
                    || wb.contains(a)))
            &&& (forall|a: int| #[trigger]
                post.smem_last_write.dom().contains(a) ==> post.smem_last_write[a] == (
                if wb.contains(a) {
                    (leader as nat, clk_w)
                } else {
                    pre.smem_last_write[a]
                }))
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) <==> (pre.smem_last_reads.dom().contains(a)
                    && !wb.contains(a)))
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) ==> post.smem_last_reads[a]
                    == pre.smem_last_reads[a])
            &&& (forall|a: int| #[trigger]
                post.smem_tma_sync.dom().contains(a) <==> (pre.smem_tma_sync.dom().contains(a)
                    && !wb.contains(a)))
            &&& (forall|a: int| #[trigger]
                post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a]
                    == pre.smem_tma_sync[a])
            &&& (forall|a: int| #[trigger]
                fp.contains(a) ==> post.smem.get(a) == Some((next_halves[a] % 256) as int)
                    && post.smem.get(a + 1) == Some((next_halves[a] / 256) as int))
            &&& (forall|a: int|
                !fp.contains(a) && !fp.contains(a - 1) ==> (#[trigger] post.smem.get(a))
                    == pre.smem.get(a))
            &&& (forall|a: int|
                !fp.contains(a) && !fp.contains(a - 1) ==> (#[trigger] post.smem_ideal.get(a))
                    == pre.smem_ideal.get(a) && post.smem_unpublished_generic.get(a)
                    == pre.smem_unpublished_generic.get(a))
            &&& (forall|lane: int, i: int, h: int|
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, i, h);
                    &&& pre.packed_regs[leader + lane].dom().contains((vals_r4[i].id, h))
                    &&& post.smem_ideal.get(ma) == Some(
                        (Storage::Bf16, pre.packed_regs[leader + lane][(vals_r4[i].id, h)]),
                    )
                    &&& post.smem_ideal.get(ma + 1) is None
                    &&& post.smem_unpublished_generic.get(ma) == Some((leader + lane) as nat)
                    &&& post.smem_unpublished_generic.get(ma + 1) == Some((leader + lane) as nat)
                })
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
    ensures
        cta_step_warp(
            &sc.l,
            sc.svc,
            sc.c,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            post,
            4 + 4 * sc.cwg + sc.warp,
            sc.pc,
        ),
{
    let n = sc.members.len();
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = stmatrix_warp_state(pre, leader);
    let w_iv = w_ws.ideals;
    let fp = warp_mat::footprint(r);
    let fp1 = fp.map(|a: int| a + 1);
    let wb = fp.union(fp1);
    let dom_lw = pre.smem_last_write.dom().union(wb);
    let dom_lr = pre.smem_last_reads.dom().difference(wb);
    let dom_ts = pre.smem_tma_sync.dom().difference(wb);
    assert(post.smem_last_write.dom() =~= dom_lw);
    assert(post.smem_last_reads.dom() =~= dom_lr);
    assert(post.smem_tma_sync.dom() =~= dom_ts);
    assert forall|f: spec_fn(int) -> IdealValues|
        (forall|k: int| 0 <= k < 32 ==> #[trigger] f(k) == w_iv[k]) implies (#[trigger] Seq::new(
        32,
        f,
    )) == w_iv by {
        assert(Seq::new(32, f) =~= w_iv);
    }
    assert forall|f: spec_fn(int) -> int| (forall|x: int| #[trigger] f(x) == x + 1) implies (
    #[trigger] fp.map(f)) == fp1 by {
        assert(fp.map(f) =~= fp1);
    }
    assert forall|f: spec_fn(int) -> Seq<nat>|
        (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == post.vclock[k]) implies (
    #[trigger] Seq::new(n, f)) == post.vclock by {
        assert(Seq::new(n, f) =~= post.vclock);
    }
    assert forall|f: spec_fn(int) -> Map<int, nat>|
        (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == post.tma_acquired[k]) implies (
    #[trigger] Seq::new(n, f)) == post.tma_acquired by {
        assert(Seq::new(n, f) =~= post.tma_acquired);
    }
    assert forall|f: spec_fn(int) -> (nat, nat)|
        (forall|a: int| dom_lw.contains(a) ==> #[trigger] f(a) == post.smem_last_write[a]) implies (
    #[trigger] Map::new(dom_lw, f)) == post.smem_last_write by {
        assert(Map::new(dom_lw, f) =~= post.smem_last_write);
    }
    assert forall|f: spec_fn(int) -> Map<nat, nat>|
        (forall|a: int| dom_lr.contains(a) ==> #[trigger] f(a) == post.smem_last_reads[a]) implies (
    #[trigger] Map::new(dom_lr, f)) == post.smem_last_reads by {
        assert(Map::new(dom_lr, f) =~= post.smem_last_reads);
    }
    assert forall|f: spec_fn(int) -> (int, nat)|
        (forall|a: int| dom_ts.contains(a) ==> #[trigger] f(a) == post.smem_tma_sync[a]) implies (
    #[trigger] Map::new(dom_ts, f)) == post.smem_tma_sync by {
        assert(Map::new(dom_ts, f) =~= post.smem_tma_sync);
    }
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] post.threads.subrange(
        leader,
        leader + 32,
    )[lane]) == spec_with_pc(w_pre[lane], sc.pc + 1) by {
        let _ = post.threads[leader + lane];
    }
    reveal(cta_step_warp);
    let _ = placement::general_binding(&sc.l, sc.place, sc.region_id);
}

/// Existence witness of `cta_step_warp` for `StMatrixX4B16` (for safety and canonical drain).
pub proof fn lemma_epi_stmatrix_exists(
    sc: WgStMatStepCtx,
    pre: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
) -> (post: CtaState)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
    ensures
        cta_step_warp(
            &sc.l,
            sc.svc,
            sc.c,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            post,
            4 + 4 * sc.cwg + sc.warp,
            sc.pc,
        ),
        cta_state_shapes(post, sc.members.len()),
{
    lemma_stmatrix_rows_ok(sc, pre, addr_r, vals_r4);
    lemma_stmatrix_post_frame(sc, pre, addr_r, vals_r4);
    let (post, _) = stmatrix_post_state(sc, pre, addr_r, vals_r4);
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let w_iv = stmatrix_warp_state(pre, leader).ideals;
    assert forall|f: spec_fn(int) -> IdealValues|
        (forall|k: int| 0 <= k < 32 ==> #[trigger] f(k) == w_iv[k]) implies (#[trigger] Seq::new(
        32,
        f,
    )) == w_iv by {
        assert(Seq::new(32, f) =~= w_iv);
    }
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let fp = warp_mat::footprint(r_seq);
    let n = sc.members.len();
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    let clk_w = vc_w[leader] + 1;
    assert forall|t: int| 0 <= t < n implies (#[trigger] post.vclock[t]) == (if leader <= t < leader
        + 32 {
        vc_w.update(leader, clk_w)
    } else {
        pre.vclock[t]
    }) by {
        let _ = post.threads[t];
    }
    assert forall|t: int| 0 <= t < n implies (#[trigger] post.tma_acquired[t]) == (if leader <= t
        < leader + 32 {
        acq_w
    } else {
        pre.tma_acquired[t]
    }) by {
        let _ = post.threads[t];
    }
    assert forall|a: int| !fp.contains(a) && !fp.contains(a - 1) implies (#[trigger] post.smem.get(
        a,
    )) == pre.smem.get(a) by {}
    assert forall|a: int| !fp.contains(a) && !fp.contains(a - 1) implies (
    #[trigger] post.smem_ideal.get(a)) == pre.smem_ideal.get(a)
        && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a) by {}
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(r_seq, false, lane, i, h);
        &&& pre.packed_regs[leader + lane].dom().contains((vals_r4[i].id, h))
        &&& post.smem_ideal.get(ma) == Some(
            (Storage::Bf16, pre.packed_regs[leader + lane][(vals_r4[i].id, h)]),
        )
        &&& post.smem_ideal.get(ma + 1) is None
        &&& post.smem_unpublished_generic.get(ma) == Some((leader + lane) as nat)
        &&& post.smem_unpublished_generic.get(ma + 1) == Some((leader + lane) as nat)
    } by {
        lemma_stmatrix_one_cell(sc, pre, addr_r, vals_r4, lane, i, h);
    }
    lemma_stmatrix_close_exists(sc, pre, post, addr_r, vals_r4, r_seq);
    post
}

} // verus!
