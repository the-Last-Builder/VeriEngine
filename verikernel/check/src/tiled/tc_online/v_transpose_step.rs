//! Isolated `cta_step_warp` extraction lemmas for `LdMatrixX4B16` and
//! `StMatrixX4B16` supporting both Hopper (`sm_90a`) and Blackwell (`sm_120a`).
use super::types::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp_matrix::matrix as wm_proofs;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Bundled single-instruction `LdMatrixX4B16` step witness (both `trans: false` and `trans: true`).
pub ghost struct LdMatrixStepArgs {
    pub pre: CtaState,
    pub post: CtaState,
    pub pc: nat,
    pub dst_r4: [Reg32; 4],
    pub addr_r: Reg32,
    pub trans: bool,
    pub row_addrs: Seq<int>,
}

/// Bundled single-instruction `StMatrixX4B16` step witness (both `trans: false` and `trans: true`).
pub ghost struct StMatrixStepArgs {
    pub pre: CtaState,
    pub post: CtaState,
    pub pc: nat,
    pub vals_r4: [Reg32; 4],
    pub addr_r: Reg32,
    pub trans: bool,
    pub row_addrs: Seq<int>,
}

/// Reading destination register `args.dst_r4[i]` after `warp_mat::loaded` yields
/// `warp_mat::packed(..., i)`.
proof fn lemma_warp_loaded_reg(
    s: ThreadState,
    shared: Map<int, u16>,
    r: Seq<int>,
    args: LdMatrixStepArgs,
    l: int,
    i: int,
)
    requires
        0 <= i < 4,
        args.dst_r4[0].id != args.dst_r4[1].id && args.dst_r4[0].id != args.dst_r4[2].id
            && args.dst_r4[0].id != args.dst_r4[3].id,
        args.dst_r4[1].id != args.dst_r4[2].id && args.dst_r4[1].id != args.dst_r4[3].id
            && args.dst_r4[2].id != args.dst_r4[3].id,
        args.dst_r4[0].id < s.r.len() && args.dst_r4[1].id < s.r.len() && args.dst_r4[2].id
            < s.r.len() && args.dst_r4[3].id < s.r.len(),
    ensures
        spec_current_r(warp_mat::loaded(s, shared, r, args.dst_r4, args.trans, l), args.dst_r4[i])
            == Ok(warp_mat::packed(shared, r, args.trans, l, i)),
{
}

proof fn lemma_smem_halves_written_byte(smem: Map<int, int>, a: int, val: u16)
    requires
        0 <= a && a % 2 == 0 && a + 2 <= 4294967296,
        smem.get(a) == Some((val % 256) as int),
        smem.get(a + 1) == Some((val / 256) as int),
    ensures
        smem_halves(smem).dom().contains(a),
        smem_halves(smem)[a] == val,
{
    assert(smem.dom().contains(a) && smem.dom().contains(a + 1));
    assert(((val % 256) as int + 256 * (val / 256) as int) == val as int);
}

/// Isolated `cta_step_warp` extraction for any `LdMatrixX4B16` instruction.
pub proof fn lemma_cta_step_ldmatrix(ctx: TransposeWarpCtx, args: LdMatrixStepArgs)
    requires
        0 <= ctx.g && 32 * ctx.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(args.pre, ctx.contexts.len()),
        cta_state_shapes(args.post, ctx.contexts.len()),
        args.pc < ctx.lines.len(),
        args.row_addrs.len() == 32,
        ctx.lines[args.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 {
                dst_r4: args.dst_r4,
                addr_r: args.addr_r,
                trans: args.trans,
            },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] args.pre.threads[32 * ctx.g + p], args.addr_r)
                == Ok(args.row_addrs[p]),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            args.pre,
            args.post,
            ctx.g,
            args.pc,
        ),
    ensures
        forall|lane: int, i: int, h: int|
            0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] warp_mat::matrix_addr(args.row_addrs, args.trans, lane, i, h);
                let halves = smem_halves(args.pre.smem);
                let tid = 32 * ctx.g + lane;
                &&& halves.dom().contains(ma)
                &&& smem_ideal_typed(Storage::Bf16, args.pre.smem_ideal, ma) is Some
                &&& spec_current_r(args.post.threads[tid], args.dst_r4[i]) matches Ok(w) && 0 <= w
                    <= u32::MAX && bf16_half(w as u32, h) == halves[ma]
                &&& args.post.packed_regs[tid].get((args.dst_r4[i].id, h)) == smem_ideal_typed(
                    Storage::Bf16,
                    args.pre.smem_ideal,
                    ma,
                )
            },
{
    reveal(cta_step_warp);
    let leader = 32 * ctx.g;
    let w_pre = args.pre.threads.subrange(leader, leader + 32);
    let w_post = args.post.threads.subrange(leader, leader + 32);
    let w_ws = rounds::WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l: int|
                verikernel_model::ideal::IdealValues {
                    regs: args.pre.ideal_regs[leader + l],
                    words: args.pre.global_ideal,
                },
        ),
        traces: args.pre.events.subrange(leader, leader + 32),
    };
    let r = warp_mat::rows(w_ws, args.addr_r);
    let halves = smem_halves(args.pre.smem);
    let rid = choose|rid: u32|
        match #[trigger] placement::general_binding(&ctx.l, ctx.place, rid) {
            Some(range) => warp_mat::valid_rows(range, w_ws, args.addr_r),
            None => false,
        };
    let range = placement::general_binding(&ctx.l, ctx.place, rid)->Some_0;
    assert(r =~= args.row_addrs) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.row_addrs[p] by {
            assert(w_pre[p] == args.pre.threads[leader + p]);
        }
    }
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(args.row_addrs, args.trans, lane, i, h);
        let tid = leader + lane;
        &&& halves.dom().contains(ma)
        &&& smem_ideal_typed(Storage::Bf16, args.pre.smem_ideal, ma) is Some
        &&& spec_current_r(args.post.threads[tid], args.dst_r4[i]) matches Ok(w) && 0 <= w
            <= u32::MAX && bf16_half(w as u32, h) == halves[ma]
        &&& args.post.packed_regs[tid].get((args.dst_r4[i].id, h)) == smem_ideal_typed(
            Storage::Bf16,
            args.pre.smem_ideal,
            ma,
        )
    } by {
        wm_proofs::lemma_matrix_coord(range, w_ws, args.addr_r, args.trans, lane, i, 0);
        wm_proofs::lemma_matrix_coord(range, w_ws, args.addr_r, args.trans, lane, i, 1);
        assert(w_pre[lane] == args.pre.threads[leader + lane]);
        assert(w_post[lane] == args.post.threads[leader + lane]);
        lemma_warp_loaded_reg(w_pre[lane], halves, r, args, lane, i);
        let lo = halves[warp_mat::matrix_addr(r, args.trans, lane, i, 0)];
        let hi = halves[warp_mat::matrix_addr(r, args.trans, lane, i, 1)];
        let w = lo as int + 65536 * (hi as int);
        lemma_packed_pair(w as u32, lo, hi);
    }
}

/// Reading one stored halfword `matrix_addr(r, trans, lane, i, h)` after `warp_mat::stored`.
proof fn lemma_warp_stored_half(
    w_ws: rounds::WarpState,
    halves: Map<int, u16>,
    r: Seq<int>,
    args: StMatrixStepArgs,
    slot: (int, int, int),
)
    requires
        r.len() == 32,
        warp_mat::disjoint_rows(r),
        0 <= slot.0 < 32 && 0 <= slot.1 < 4 && 0 <= slot.2 < 2,
        ({
            let (p, col) = warp_mat::matrix_coord(args.trans, slot.0, slot.1, slot.2);
            let ma = warp_mat::matrix_addr(r, args.trans, slot.0, slot.1, slot.2);
            &&& 0 <= p < 32 && 0 <= col < 8
            &&& warp_mat::matrix_slot(args.trans, p, col) == slot
            &&& warp_mat::in_row(r, p, ma)
            &&& warp_mat::footprint(r).contains(ma)
            &&& ma == r[p] + 2 * col
        }),
    ensures
        ({
            let (lane, i, h) = slot;
            let ma = warp_mat::matrix_addr(r, args.trans, lane, i, h);
            let word = spec_current_r(w_ws.threads[lane], args.vals_r4[i])->Ok_0;
            warp_mat::stored(w_ws, halves, r, args.vals_r4, args.trans)[ma] == bf16_half(
                word as u32,
                h,
            )
        }),
{
    let (lane, i, h) = slot;
    let (p, col) = warp_mat::matrix_coord(args.trans, lane, i, h);
    let ma = warp_mat::matrix_addr(r, args.trans, lane, i, h);
    wm_proofs::unique_provider(r, p, ma);
    assert((ma - r[p]) / 2 == col);
}

/// Isolated `cta_step_warp` extraction for any `StMatrixX4B16` instruction.
#[verifier::rlimit(30)]
pub proof fn lemma_cta_step_stmatrix(ctx: TransposeWarpCtx, args: StMatrixStepArgs)
    requires
        0 <= ctx.g && 32 * ctx.g + 32 <= ctx.contexts.len(),
        cta_state_shapes(args.pre, ctx.contexts.len()),
        cta_state_shapes(args.post, ctx.contexts.len()),
        args.pc < ctx.lines.len(),
        args.row_addrs.len() == 32,
        ctx.lines[args.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 {
                addr_r: args.addr_r,
                vals_r4: args.vals_r4,
                trans: args.trans,
            },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] args.pre.threads[32 * ctx.g + p], args.addr_r)
                == Ok(args.row_addrs[p]),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            args.pre,
            args.post,
            ctx.g,
            args.pc,
        ),
    ensures
        forall|lane: int, i: int, h: int|
            0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] warp_mat::matrix_addr(args.row_addrs, args.trans, lane, i, h);
                let tid = 32 * ctx.g + lane;
                &&& smem_halves(args.post.smem).dom().contains(ma)
                &&& spec_current_r(args.pre.threads[tid], args.vals_r4[i]) matches Ok(w)
                    && smem_halves(args.post.smem)[ma] == bf16_half(w as u32, h)
                &&& smem_ideal_typed(Storage::Bf16, args.post.smem_ideal, ma)
                    == args.pre.packed_regs[tid].get((args.vals_r4[i].id, h))
            },
{
    reveal(cta_step_warp);
    let leader = 32 * ctx.g;
    let w_pre = args.pre.threads.subrange(leader, leader + 32);
    let w_ws = rounds::WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l: int|
                verikernel_model::ideal::IdealValues {
                    regs: args.pre.ideal_regs[leader + l],
                    words: args.pre.global_ideal,
                },
        ),
        traces: args.pre.events.subrange(leader, leader + 32),
    };
    let r = warp_mat::rows(w_ws, args.addr_r);
    let halves = smem_halves(args.pre.smem);
    let next_halves = warp_mat::stored(w_ws, halves, r, args.vals_r4, args.trans);
    let rid = choose|rid: u32|
        match #[trigger] placement::general_binding(&ctx.l, ctx.place, rid) {
            Some(range) => warp_mat::valid_rows(range, w_ws, args.addr_r),
            None => false,
        };
    let range = placement::general_binding(&ctx.l, ctx.place, rid)->Some_0;
    assert(r =~= args.row_addrs) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.row_addrs[p] by {
            assert(w_pre[p] == args.pre.threads[leader + p]);
        }
    }
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(args.row_addrs, args.trans, lane, i, h);
        let tid = leader + lane;
        &&& smem_halves(args.post.smem).dom().contains(ma)
        &&& spec_current_r(args.pre.threads[tid], args.vals_r4[i]) matches Ok(w) && smem_halves(
            args.post.smem,
        )[ma] == bf16_half(w as u32, h)
        &&& smem_ideal_typed(Storage::Bf16, args.post.smem_ideal, ma)
            == args.pre.packed_regs[tid].get((args.vals_r4[i].id, h))
    } by {
        wm_proofs::lemma_matrix_coord(range, w_ws, args.addr_r, args.trans, lane, i, h);
        let ma = warp_mat::matrix_addr(r, args.trans, lane, i, h);
        lemma_warp_stored_half(w_ws, halves, r, args, (lane, i, h));
        assert(w_pre[lane] == args.pre.threads[leader + lane]);
        let word = spec_current_r(args.pre.threads[leader + lane], args.vals_r4[i])->Ok_0;
        let expected_h = bf16_half(word as u32, h);
        assert(next_halves[ma] == expected_h);
        lemma_smem_halves_written_byte(args.post.smem, ma, expected_h);
        assert(args.post.smem_ideal.get(ma) == Some(
            (Storage::Bf16, args.pre.packed_regs[leader + lane][(args.vals_r4[i].id, h)]),
        ));
    }
}

} // verus!
