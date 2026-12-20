//! Isolated warp-level `LdMatrixX4B16` execution witness and arbitrary-post
//! characterization helpers (ZERO `tc_inv_*` or `tc_plan_valid`).
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp_matrix::matrix::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Bundled immutable CTA warp execution environment (`<= 6` args everywhere).
pub ghost struct MmaWarpEnv {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: placement::Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
}

/// Bundled `LdMatrixX4B16` arguments.
pub ghost struct MmaLdArgs {
    pub dst_r4: [Reg32; 4],
    pub addr_r: Reg32,
    pub trans: bool,
    pub rid: u32,
    pub row_addrs: Seq<int>,
}

/// Bundled `MmaSyncBf16M16N8K16` arguments (`c == d`).
pub ghost struct MmaSyncArgs {
    pub d_f4: [RegF32; 4],
    pub a_r4: [Reg32; 4],
    pub b_r2: [Reg32; 2],
}

/// Canonical warp-sliced `rounds::WarpState` for warp `gw` (single closure shared across MMA lemmas).
pub open spec fn mma_warp_ws(st: CtaState, gw: int) -> rounds::WarpState {
    let leader = 32 * gw;
    rounds::WarpState {
        threads: st.threads.subrange(leader, leader + 32),
        ideals: Seq::new(
            32,
            |l: int| IdealValues { regs: st.ideal_regs[leader + l], words: st.global_ideal },
        ),
        traces: st.events.subrange(leader, leader + 32),
    }
}

/// Clean trigger wrapper for 16-byte BF16 row presence in SMEM.
pub open spec fn mma_row_bf16_ok(st: CtaState, base: int, c: int) -> bool {
    smem_halves(st.smem).dom().contains(base + 2 * c) && smem_ideal_typed(
        Storage::Bf16,
        st.smem_ideal,
        base + 2 * c,
    ) is Some
}

/// A load row must be visible to the joined warp and contain eight typed halves.
pub open spec fn mma_ld_row_ok(pre: CtaState, gw: int, a: int) -> bool {
    let leader = 32 * gw;
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    &&& smem_free_of_pending_loads(pre.pending_loads, a, 16)
    &&& (forall|b: int|
        a <= b < a + 16 ==> #[trigger] smem_byte_readable(vc_w, acq_w, pre, b, false))
    &&& (forall|c: int| 0 <= c < 8 ==> #[trigger] mma_row_bf16_ok(pre, a, c))
}

/// Shared preconditions for `LdMatrixX4B16`.
pub open spec fn mma_ld_pre_ok(
    env: MmaWarpEnv,
    args: MmaLdArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
) -> bool {
    let leader = 32 * gw;
    &&& env.contexts.len() == 128 && cta_state_shapes(pre, 128)
    &&& 0 <= gw < 4 && pc < env.lines.len() && pre.pending_wgmmas.len() == 0
    &&& args.row_addrs.len() == 32
    &&& env.lines[pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 {
            dst_r4: args.dst_r4,
            addr_r: args.addr_r,
            trans: args.trans,
        },
    })
    &&& args.dst_r4[0].id != args.dst_r4[1].id && args.dst_r4[0].id != args.dst_r4[2].id
    &&& args.dst_r4[0].id != args.dst_r4[3].id && args.dst_r4[1].id != args.dst_r4[2].id
    &&& args.dst_r4[1].id != args.dst_r4[3].id && args.dst_r4[2].id != args.dst_r4[3].id
    &&& (forall|lane: int|
        0 <= lane < 32 ==> {
            let th = #[trigger] pre.threads[32 * gw + lane];
            &&& th.pc == pc && spec_state_well_formed(th)
            &&& pre.warp_branch_history[32 * gw + lane] == pre.warp_branch_history[32 * gw]
            &&& spec_current_r(th, args.addr_r) == Ok(args.row_addrs[lane])
            &&& args.dst_r4[0].id < th.r.len() && args.dst_r4[1].id < th.r.len()
            &&& args.dst_r4[2].id < th.r.len() && args.dst_r4[3].id < th.r.len()
        })
    &&& match placement::general_binding(&env.l, env.place, args.rid) {
        Some(range) => range.base + range.bytes <= 4294967296 && forall|p: int|
            0 <= p < 32 ==> {
                let a = #[trigger] args.row_addrs[p];
                a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
            },
        None => false,
    }
    &&& (forall|p: int| 0 <= p < 32 ==> mma_ld_row_ok(pre, gw, #[trigger] args.row_addrs[p]))
}

/// Canonical post-state witness of `LdMatrixX4B16`.
pub open spec fn mma_ld_post(
    env: MmaWarpEnv,
    args: MmaLdArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
) -> CtaState {
    let leader = 32 * gw;
    let inst = env.lines[pc as int]->Inst_inst;
    let halves = smem_halves(pre.smem);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    let r = args.row_addrs;
    let next_threads = Seq::new(
        128,
        |t: int|
            if leader <= t < leader + 32 {
                matrix::loaded(pre.threads[t], halves, r, args.dst_r4, args.trans, t - leader)
            } else {
                pre.threads[t]
            },
    );
    let next_packed = Seq::new(
        128,
        |t: int|
            if leader <= t < leader + 32 {
                let l = t - leader;
                pre.packed_regs[t].insert(
                    (args.dst_r4[0].id, 0int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 0, 0),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[0].id, 1int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 0, 1),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[1].id, 0int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 1, 0),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[1].id, 1int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 1, 1),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[2].id, 0int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 2, 0),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[2].id, 1int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 2, 1),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[3].id, 0int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 3, 0),
                    )->Some_0,
                ).insert(
                    (args.dst_r4[3].id, 1int),
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        matrix::matrix_addr(r, args.trans, l, 3, 1),
                    )->Some_0,
                )
            } else {
                pre.packed_regs[t]
            },
    );
    CtaState {
        threads: next_threads,
        packed_regs: next_packed,
        smem_last_reads: record_smem_reads_rows(
            pre.smem_last_reads,
            int_seq_set(r),
            leader as nat,
            clk_w,
        ),
        vclock: Seq::new(
            128,
            |t: int|
                if leader <= t < leader + 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            128,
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
    }
}

/// Shared post-state characterization for ANY `post` produced by `LdMatrixX4B16`.
pub open spec fn mma_ld_post_props(
    args: MmaLdArgs,
    pre: CtaState,
    post: CtaState,
    gw: int,
    pc: nat,
) -> bool {
    let leader = 32 * gw;
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    let halves = smem_halves(pre.smem);
    &&& cta_state_shapes(post, 128)
    &&& (forall|u: int|
        0 <= u < 128 && !(leader <= u < leader + 32) ==> (#[trigger] post.threads[u])
            == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
            == pre.packed_regs[u])
    &&& (forall|lane: int|
        0 <= lane < 32 ==> {
            let th0 = pre.threads[leader + lane];
            let th1 = #[trigger] post.threads[leader + lane];
            let u = leader + lane;
            &&& th1 == matrix::loaded(th0, halves, args.row_addrs, args.dst_r4, args.trans, lane)
            &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(
                th0,
                th1,
            )
            &&& th1.mem == th0.mem && th1.rd == th0.rd && th1.p == th0.p && th1.f == th0.f
            &&& post.ideal_regs[u] == pre.ideal_regs[u]
            &&& (forall|id: int|
                0 <= id < th0.r.len() && id != args.dst_r4[0].id && id != args.dst_r4[1].id && id
                    != args.dst_r4[2].id && id != args.dst_r4[3].id ==> th1.r[id] == th0.r[id])
            &&& (forall|k: (u32, int)|
                k.0 != args.dst_r4[0].id && k.0 != args.dst_r4[1].id && k.0 != args.dst_r4[2].id
                    && k.0 != args.dst_r4[3].id ==> #[trigger] post.packed_regs[u].get(k)
                    == pre.packed_regs[u].get(k))
            &&& (forall|i: int, h: int|
                0 <= i < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h);
                    &&& halves.dom().contains(ma)
                    &&& spec_current_r(th1, args.dst_r4[i]) matches Ok(w) && 0 <= w <= u32::MAX
                        && bf16_half(w as u32, h) == halves[ma]
                    &&& post.packed_regs[u].get((args.dst_r4[i].id, h)) == smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        ma,
                    )
                })
        })
    &&& post.events == pre.events && post.global_ideal == pre.global_ideal
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_last_write == pre.smem_last_write
    &&& post.smem_last_reads == record_smem_reads_rows(
        pre.smem_last_reads,
        int_seq_set(args.row_addrs),
        leader as nat,
        clk_w,
    )
    &&& post.smem_tma_sync == pre.smem_tma_sync
    &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released
    &&& post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
    &&& post.barrier_phase_tma == pre.barrier_phase_tma
    &&& post.consumer_cursor == pre.consumer_cursor
    &&& post.vclock == Seq::new(
        128,
        |t: int|
            if leader <= t < leader + 32 {
                vc_after
            } else {
                pre.vclock[t]
            },
    )
    &&& post.tma_acquired == Seq::new(
        128,
        |t: int|
            if leader <= t < leader + 32 {
                acq_w
            } else {
                pre.tma_acquired[t]
            },
    )
    &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
    &&& post.next_bulk_group == pre.next_bulk_group && post.pending_wgmmas == pre.pending_wgmmas
    &&& post.bar_epoch == pre.bar_epoch
    &&& post.block_branch_history == pre.block_branch_history
    &&& post.warp_branch_history == pre.warp_branch_history
    &&& post.wg_branch_history == pre.wg_branch_history
    &&& post.wg_reg_cap == pre.wg_reg_cap
}

} // verus!
