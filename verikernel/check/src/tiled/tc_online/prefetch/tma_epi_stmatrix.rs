//! Isolated `StMatrixX4B16 { trans: false }` step extraction and existence proofs
//! into `Xor128B` `TmaEpiBox` 16x16 sub-tiles (with full causal metadata tracking).
use super::tma_epi_cvt::*;
use super::tma_epi_types::*;
use crate::model_proofs::warp_matrix::matrix as wm_proofs;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::matrix::SharedRange;
use verikernel_model::warp::rounds;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Bundled arguments for one `StMatrixX4B16 { trans: false }` step into `TmaEpiBox`.
pub ghost struct EpiStMatrixArgs {
    pub g: int,
    pub pc: nat,
    pub rid: u32,
    pub range: SharedRange,
    pub box_b: TmaEpiBox,
    pub row0: int,
    pub chunk: int,
    pub addr_r: Reg32,
    pub vals_r4: [Reg32; 4],
}

proof fn lemma_smem_byte_unpack(smem: Map<int, int>, ma: int, val: u16)
    requires
        0 <= ma && ma % 2 == 0 && ma + 2 <= 4294967296,
        smem.get(ma) == Some((val % 256) as int),
        smem.get(ma + 1) == Some((val / 256) as int),
    ensures
        smem.dom().contains(ma) && smem.dom().contains(ma + 1),
        smem[ma] == (val % 256) as int && smem[ma + 1] == (val / 256) as int,
        smem_halves(smem).dom().contains(ma) && smem_halves(smem)[ma] == val,
{
    assert(((val % 256) as int + 256 * (val / 256) as int) == val as int);
}

/// Isolated `cta_step_warp` extraction for `StMatrixX4B16 { trans: false }` into a `TmaEpiBox`
/// 16x16 sub-tile `(row0, 16 * chunk)`.
pub proof fn lemma_tma_epi_stmatrix_step(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    a: EpiStMatrixArgs,
)
    requires
        a.box_b.valid(),
        0 <= a.g && 32 * a.g + 32 <= ctx.contexts.len(),
        0 <= a.row0 && a.row0 % 16 == 0 && a.row0 + 16 <= a.box_b.box_rows,
        0 <= a.chunk < 4,
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        a.pc < ctx.lines.len(),
        ctx.lines[a.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: a.addr_r, vals_r4: a.vals_r4, trans: false },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] pre.threads[32 * a.g + p], a.addr_r) == Ok(
                a.box_b.st_row_addr(a.row0, a.chunk, p),
            ),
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
    ensures
        ({
            let leader = 32 * a.g;
            let r_addrs = Seq::new(32, |p: int| a.box_b.st_row_addr(a.row0, a.chunk, p));
            let fp = warp_mat::footprint(r_addrs);
            let wb = fp.union(fp.map(|x: int| x + 1));
            let clk_w = post.vclock[leader][leader];
            &&& (forall|lane: int, i: int, h: int|
                #![trigger a.box_b.cell_addr(a.row0 + 8 * (i % 2) + (lane / 4), 16 * a.chunk + 8 * (i / 2) + 2 * (lane % 4) + h)]
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                    let r_cell = a.row0 + 8 * (i % 2) + (lane / 4);
                    let c_cell = 16 * a.chunk + 8 * (i / 2) + 2 * (lane % 4) + h;
                    let ma = a.box_b.cell_addr(r_cell, c_cell);
                    let tid = leader + lane;
                    &&& fp.contains(ma) && wb.contains(ma) && wb.contains(ma + 1)
                    &&& (spec_current_r(pre.threads[tid], a.vals_r4[i]) matches Ok(w) && {
                        let hv = bf16_half(w as u32, h);
                        &&& post.smem.dom().contains(ma) && post.smem.dom().contains(ma + 1)
                        &&& post.smem[ma] == (hv % 256) as int && post.smem[ma + 1] == (hv
                            / 256) as int
                        &&& smem_halves(post.smem).dom().contains(ma)
                        &&& smem_halves(post.smem)[ma] == hv
                    })
                    &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, ma)
                        == pre.packed_regs[tid].get((a.vals_r4[i].id, h))
                    &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, ma) is Some
                    &&& post.smem_last_write.get(ma) == Some((leader as nat, clk_w))
                    &&& post.smem_last_write.get(ma + 1) == Some((leader as nat, clk_w))
                    &&& post.smem_unpublished_generic.get(ma) == Some(tid as nat)
                    &&& post.smem_unpublished_generic.get(ma + 1) == Some(tid as nat)
                    &&& !post.smem_tma_sync.dom().contains(ma)
                    &&& !post.smem_tma_sync.dom().contains(ma + 1)
                })
            &&& (forall|x: int|
                !wb.contains(x) ==> post.smem.get(x) == pre.smem.get(x) && post.smem_ideal.get(x)
                    == pre.smem_ideal.get(x) && post.smem_last_write.get(x)
                    == pre.smem_last_write.get(x) && post.smem_unpublished_generic.get(x)
                    == pre.smem_unpublished_generic.get(x) && post.smem_tma_sync.get(x)
                    == pre.smem_tma_sync.get(x) && post.smem_last_reads.get(x)
                    == pre.smem_last_reads.get(x))
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[leader + lane]) == spec_with_pc(
                    pre.threads[leader + lane],
                    a.pc + 1,
                ) && post.vclock[leader + lane][leader] >= clk_w)
            &&& (forall|u: int, r: int|
                0 <= u < ctx.contexts.len() && 0 <= r < ctx.contexts.len() ==> post.vclock[u][r]
                    >= pre.vclock[u][r])
            &&& (forall|u: int|
                0 <= u < ctx.contexts.len() && !(leader <= u < leader + 32) ==> post.threads[u]
                    == pre.threads[u] && post.vclock[u] == pre.vclock[u])
            &&& post.packed_regs == pre.packed_regs && post.ideal_regs == pre.ideal_regs
            &&& post.global_ideal == pre.global_ideal && post.events == pre.events
            &&& post.barriers == pre.barriers && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
            &&& post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released
            &&& post.barrier_release_clock == pre.barrier_release_clock
        }),
{
    reveal(cta_step_warp);
    let n = ctx.contexts.len();
    let leader = 32 * a.g;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_post = post.threads.subrange(leader, leader + 32);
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
    let fp = warp_mat::footprint(r);
    let wb = fp.union(fp.map(|x: int| x + 1));
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
    let clk_w = vc_w[leader] + 1;
    assert(post.vclock[leader][leader] == clk_w) by {
        assert(post.vclock[leader] == vclock_tick(vc_w, leader));
    }
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] post.threads[leader + lane])
        == spec_with_pc(pre.threads[leader + lane], a.pc + 1) && post.vclock[leader + lane][leader]
        >= clk_w by {
        assert(w_post[lane] == post.threads[leader + lane]);
        assert(w_pre[lane] == pre.threads[leader + lane]);
        assert(post.vclock[leader + lane] == vclock_tick(vc_w, leader));
    }
    assert forall|u: int, rr: int| 0 <= u < n && 0 <= rr < n implies post.vclock[u][rr]
        >= pre.vclock[u][rr] by {
        if leader <= u < leader + 32 {
            crate::tiled::pipeline::cta_wf::lemma_vclock_join_ge_wf(
                pre.vclock,
                leader,
                leader + 32,
                n,
                u,
                rr,
            );
            assert(post.vclock[u] == vclock_tick(vc_w, leader));
        }
    }
    let halves = smem_halves(pre.smem);
    let next_halves = warp_mat::stored(w_ws, halves, r, a.vals_r4, false);
    let rid = choose|rid: u32|
        match #[trigger] placement::general_binding(&ctx.l, ctx.place, rid) {
            Some(range) => warp_mat::valid_rows(range, w_ws, a.addr_r),
            None => false,
        };
    let range = placement::general_binding(&ctx.l, ctx.place, rid)->Some_0;
    assert forall|lane: int, i: int, h: int|
        #![trigger a.box_b.cell_addr(a.row0 + 8 * (i % 2) + (lane / 4), 16 * a.chunk + 8 * (i / 2) + 2 * (lane % 4) + h)]
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let r_cell = a.row0 + 8 * (i % 2) + (lane / 4);
        let c_cell = 16 * a.chunk + 8 * (i / 2) + 2 * (lane % 4) + h;
        let ma = a.box_b.cell_addr(r_cell, c_cell);
        let tid = leader + lane;
        &&& fp.contains(ma) && wb.contains(ma) && wb.contains(ma + 1)
        &&& (spec_current_r(pre.threads[tid], a.vals_r4[i]) matches Ok(w) && {
            let hv = bf16_half(w as u32, h);
            &&& post.smem.dom().contains(ma) && post.smem.dom().contains(ma + 1)
            &&& post.smem[ma] == (hv % 256) as int && post.smem[ma + 1] == (hv / 256) as int
            &&& smem_halves(post.smem).dom().contains(ma) && smem_halves(post.smem)[ma] == hv
        })
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, ma) == pre.packed_regs[tid].get(
            (a.vals_r4[i].id, h),
        )
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, ma) is Some
        &&& post.smem_last_write.get(ma) == Some((leader as nat, clk_w))
        &&& post.smem_last_write.get(ma + 1) == Some((leader as nat, clk_w))
        &&& post.smem_unpublished_generic.get(ma) == Some(tid as nat)
        &&& post.smem_unpublished_generic.get(ma + 1) == Some(tid as nat)
        &&& !post.smem_tma_sync.dom().contains(ma)
        &&& !post.smem_tma_sync.dom().contains(ma + 1)
    } by {
        lemma_tma_epi_stmatrix_cell(a.box_b, a.row0, a.chunk, lane, i, h);
        wm_proofs::lemma_matrix_coord(range, w_ws, a.addr_r, false, lane, i, h);
        let ma = warp_mat::matrix_addr(r, false, lane, i, h);
        let (p, col) = warp_mat::matrix_coord(false, lane, i, h);
        wm_proofs::unique_provider(r, p, ma);
        assert((ma - r[p]) / 2 == col);
        assert(w_pre[lane] == pre.threads[leader + lane]);
        let word = spec_current_r(pre.threads[leader + lane], a.vals_r4[i])->Ok_0;
        let hv = bf16_half(word as u32, h);
        assert(next_halves[ma] == hv);
        assert(fp.contains(ma) && wb.contains(ma));
        assert(fp.map(|x: int| x + 1).contains(ma + 1));
        lemma_smem_byte_unpack(post.smem, ma, hv);
    }
    assert forall|x: int| !wb.contains(x) implies post.smem.get(x) == pre.smem.get(x)
        && post.smem_ideal.get(x) == pre.smem_ideal.get(x) && post.smem_last_write.get(x)
        == pre.smem_last_write.get(x) && post.smem_unpublished_generic.get(x)
        == pre.smem_unpublished_generic.get(x) && post.smem_tma_sync.get(x)
        == pre.smem_tma_sync.get(x) && post.smem_last_reads.get(x) == pre.smem_last_reads.get(
        x,
    ) by {
        assert(!fp.contains(x));
        if fp.contains(x - 1) {
            assert(fp.map(|y: int| y + 1).contains((x - 1) + 1));
            assert(wb.contains(x));
        }
    }
}

} // verus!
pub use super::tma_epi_stmatrix_ex::*;
