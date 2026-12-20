//! Existence / safety proof (`lemma_tma_epi_stmatrix_exists`) for warp
//! `StMatrixX4B16 { trans: false }` on a `Xor128B` `TmaEpiBox` 16x16 sub-tile.
use super::tma_epi_cvt::*;
use super::tma_epi_stmatrix::*;
pub use super::tma_epi_stmatrix_ex_maps::*;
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

/// Isolated `cta_step_warp` check for `StMatrixX4B16 { trans: false }` given a constructed `post`.
proof fn lemma_tma_epi_stmatrix_warp_check(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    a: EpiStMatrixArgs,
    w_ws: rounds::WarpState,
    r: Seq<int>,
)
    requires
        0 <= a.g && 32 * a.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        a.pc < ctx.lines.len(),
        ctx.lines[a.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: a.addr_r, vals_r4: a.vals_r4, trans: false },
        }),
        placement::general_binding(&ctx.l, ctx.place, a.rid) == Some(a.range),
        w_ws.threads == pre.threads.subrange(32 * a.g, 32 * a.g + 32),
        w_ws.ideals.len() == 32,
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] w_ws.ideals[l]) == (IdealValues {
                regs: pre.ideal_regs[32 * a.g + l],
                words: pre.global_ideal,
            }),
        w_ws.traces == pre.events.subrange(32 * a.g, 32 * a.g + 32),
        r == warp_mat::rows(w_ws, a.addr_r),
        warp_mat::valid_rows(a.range, w_ws, a.addr_r),
        warp_mat::disjoint_rows(r),
        warp_mat::sources(w_ws, a.vals_r4),
        vclock_join_range(pre.vclock, 32 * a.g, 32 * a.g + 32, ctx.contexts.len()).len()
            == ctx.contexts.len(),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * a.g + lane]).pc == a.pc
                && pre.warp_branch_history[32 * a.g + lane] == pre.warp_branch_history[32 * a.g]
                && post.threads[32 * a.g + lane] == spec_with_pc(
                pre.threads[32 * a.g + lane],
                a.pc + 1,
            ),
        forall|t: int|
            0 <= t < ctx.contexts.len() && !(32 * a.g <= t < 32 * a.g + 32) ==> (
            #[trigger] post.threads[t]) == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t]
                && post.packed_regs[t] == pre.packed_regs[t],
        forall|t: int|
            32 * a.g <= t < 32 * a.g + 32 ==> #[trigger] wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                t,
                KernelInst::StMatrixX4B16 { addr_r: a.addr_r, vals_r4: a.vals_r4, trans: false },
            ),
        ({
            let n = ctx.contexts.len();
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
            &&& (forall|p: int|
                0 <= p < 32 ==> smem_free_of_pending_loads(pre.pending_loads, #[trigger] r[p], 16)
                    && smem_free_of_unread_stores(pre.pending_stores, r[p], 16)
                    && smem_free_of_pending_wgmma(pre.pending_wgmmas, r[p], 16) && (forall|x: int|
                    r[p] <= x < r[p] + 16 ==> #[trigger] smem_byte_writable(
                        vc_w,
                        acq_w,
                        pre,
                        x,
                        false,
                    )))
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
                    &&& pre.packed_regs[leader + lane].dom().contains((a.vals_r4[i].id, h))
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
    ensures
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            a.g,
            a.pc,
        ),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
        ),
{
    let n = ctx.contexts.len();
    let leader = 32 * a.g;
    let fp = warp_mat::footprint(r);
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_post = post.threads.subrange(leader, leader + 32);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]) == pre.threads[leader
        + lane] && w_post[lane] == spec_with_pc(w_pre[lane], a.pc + 1) by {}
    assert forall|f: spec_fn(int) -> IdealValues|
        (forall|l: int| 0 <= l < 32 ==> #[trigger] f(l) == w_ws.ideals[l]) implies (
    #[trigger] Seq::new(32, f)) == w_ws.ideals by {
        assert(Seq::new(32, f) =~= w_ws.ideals);
    }
    assert forall|f: spec_fn(int) -> int|
        (forall|x: int| #[trigger] fp.contains(x) ==> f(x) == x + 1) implies fp.union(
        #[trigger] fp.map(f),
    ) == epi_written_bytes(fp) by {
        assert(fp.union(fp.map(f)) =~= epi_written_bytes(fp)) by {
            assert forall|y: int|
                fp.union(fp.map(f)).contains(y) <==> epi_written_bytes(fp).contains(y) by {
                if fp.map(f).contains(y) {
                    let x0 = choose|x0: int| fp.contains(x0) && f(x0) == y;
                    assert(fp.contains(x0) && x0 + 1 == y);
                }
                if fp.map(|x: int| x + 1).contains(y) {
                    let x0 = choose|x0: int| fp.contains(x0) && x0 + 1 == y;
                    assert(fp.contains(x0) && f(x0) == y);
                }
            }
        }
    }
    assert forall|d: Set<int>, f: spec_fn(int) -> (nat, nat)|
        d == post.smem_last_write.dom() && (forall|x: int| #[trigger]
            d.contains(x) ==> f(x) == post.smem_last_write[x]) implies (#[trigger] Map::new(d, f))
        == post.smem_last_write by {
        assert(Map::new(d, f) =~= post.smem_last_write);
    }
    assert forall|d: Set<int>, f: spec_fn(int) -> Map<nat, nat>|
        d == post.smem_last_reads.dom() && (forall|x: int| #[trigger]
            d.contains(x) ==> f(x) == post.smem_last_reads[x]) implies (#[trigger] Map::new(d, f))
        == post.smem_last_reads by {
        assert(Map::new(d, f) =~= post.smem_last_reads);
    }
    assert forall|d: Set<int>, f: spec_fn(int) -> (int, nat)|
        d == post.smem_tma_sync.dom() && (forall|x: int| #[trigger]
            d.contains(x) ==> f(x) == post.smem_tma_sync[x]) implies (#[trigger] Map::new(d, f))
        == post.smem_tma_sync by {
        assert(Map::new(d, f) =~= post.smem_tma_sync);
    }
    assert forall|f: spec_fn(int) -> Seq<nat>|
        (forall|t: int| 0 <= t < n ==> #[trigger] f(t) == post.vclock[t]) implies (
    #[trigger] Seq::new(n, f)) == post.vclock by {
        assert(Seq::new(n, f) =~= post.vclock);
    }
    assert forall|f: spec_fn(int) -> Map<int, nat>|
        (forall|t: int| 0 <= t < n ==> #[trigger] f(t) == post.tma_acquired[t]) implies (
    #[trigger] Seq::new(n, f)) == post.tma_acquired by {
        assert(Seq::new(n, f) =~= post.tma_acquired);
    }
    assert(cta_step_warp(
        &ctx.l,
        ctx.svc,
        ctx.c,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
        a.g,
        a.pc,
    )) by {
        reveal(cta_step_warp);
        assert(match placement::general_binding(&ctx.l, ctx.place, a.rid) {
            Some(range) => warp_mat::valid_rows(range, w_ws, a.addr_r),
            None => false,
        });
    }
    assert(cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
    )) by {
        reveal(cta_step);
    }
}

/// Existence / safety of `StMatrixX4B16 { trans: false }` on a `TmaEpiBox` 16x16 sub-tile.
pub proof fn lemma_tma_epi_stmatrix_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    a: EpiStMatrixArgs,
) -> (post: CtaState)
    requires
        a.box_b.valid(),
        0 <= a.g && 32 * a.g + 32 <= ctx.contexts.len(),
        0 <= a.row0 && a.row0 % 16 == 0 && a.row0 + 16 <= a.box_b.box_rows,
        0 <= a.chunk < 4,
        cta_state_shapes(pre, ctx.contexts.len()),
        a.pc < ctx.lines.len(),
        ctx.lines[a.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: a.addr_r, vals_r4: a.vals_r4, trans: false },
        }),
        placement::general_binding(&ctx.l, ctx.place, a.rid) == Some(a.range),
        a.range.base <= a.box_b.smem_base,
        a.box_b.smem_base + a.box_b.box_bytes() <= a.range.base + a.range.bytes,
        forall|lane: int|
            #![trigger pre.threads[32 * a.g + lane]]
            0 <= lane < 32 ==> {
                let tid = 32 * a.g + lane;
                &&& pre.threads[tid].pc == a.pc
                &&& pre.warp_branch_history[tid] == pre.warp_branch_history[32 * a.g]
                &&& spec_current_r(pre.threads[tid], a.addr_r) == Ok(
                    a.box_b.st_row_addr(a.row0, a.chunk, lane),
                )
                &&& (forall|i: int|
                    0 <= i < 4 ==> spec_current_r(pre.threads[tid], a.vals_r4[i]) is Ok
                        && pre.packed_regs[tid].dom().contains((a.vals_r4[i].id, 0int))
                        && pre.packed_regs[tid].dom().contains((a.vals_r4[i].id, 1int)))
            },
        ({
            let vc_w = vclock_join_range(pre.vclock, 32 * a.g, 32 * a.g + 32, ctx.contexts.len());
            let acq_w = tma_acq_join_range(pre.tma_acquired, 32 * a.g, 32 * a.g + 32);
            forall|p: int|
                #![trigger a.box_b.st_row_addr(a.row0, a.chunk, p)]
                0 <= p < 32 ==> {
                    let rp = a.box_b.st_row_addr(a.row0, a.chunk, p);
                    &&& smem_free_of_pending_loads(pre.pending_loads, rp, 16)
                    &&& smem_free_of_unread_stores(pre.pending_stores, rp, 16)
                    &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, rp, 16)
                    &&& forall|x: int|
                        rp <= x < rp + 16 ==> #[trigger] smem_byte_writable(
                            vc_w,
                            acq_w,
                            pre,
                            x,
                            false,
                        )
                }
        }),
        forall|t: int|
            32 * a.g <= t < 32 * a.g + 32 ==> #[trigger] wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                t,
                KernelInst::StMatrixX4B16 { addr_r: a.addr_r, vals_r4: a.vals_r4, trans: false },
            ),
    ensures
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            a.g,
            a.pc,
        ),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
        ),
{
    let n = ctx.contexts.len();
    let leader = 32 * a.g;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = rounds::WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l: int| IdealValues { regs: pre.ideal_regs[leader + l], words: pre.global_ideal },
        ),
        traces: pre.events.subrange(leader, leader + 32),
    };
    let r = warp_mat::rows(w_ws, a.addr_r);
    let r_addrs = Seq::new(32, |p: int| a.box_b.st_row_addr(a.row0, a.chunk, p));
    assert(r =~= r_addrs) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == r_addrs[p] by {
            assert(w_pre[p] == pre.threads[leader + p]);
        }
    }
    lemma_tma_epi_st_rows_valid(a.box_b, a.row0, a.chunk);
    assert(warp_mat::valid_rows(a.range, w_ws, a.addr_r) && warp_mat::sources(w_ws, a.vals_r4)) by {
        assert forall|p: int| 0 <= p < 32 implies (spec_current_r(
            #[trigger] w_ws.threads[p],
            a.addr_r,
        ) matches Ok(x) && x % 16 == 0 && a.range.base <= x && x + 16 <= a.range.base
            + a.range.bytes && (forall|i: int|
            0 <= i < 4 ==> spec_current_r(w_ws.threads[p], a.vals_r4[i]) is Ok)) by {
            assert(w_ws.threads[p] == pre.threads[leader + p]);
            assert(r_addrs[p] == a.box_b.st_row_addr(a.row0, a.chunk, p));
        }
    }
    let post = lemma_stmatrix_post_maps(pre, a, w_ws, r);
    assert forall|lane: int, i: int, h: int|
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies #[trigger] pre.packed_regs[leader
        + lane].dom().contains((a.vals_r4[i].id, h)) by {
        assert(pre.threads[leader + lane].pc == a.pc);
        if h == 0 {
        } else {
            assert(h == 1);
        }
    }
    lemma_tma_epi_stmatrix_warp_check(ctx, pre, post, a, w_ws, r);
    post
}

} // verus!
