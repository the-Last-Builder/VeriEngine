//! Construct the matrix load and its packed ideal registers.
use super::cta_wgmma_vt_model::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Construct the per-lane ideal overrides for the four packed load results.
proof fn lemma_ld_ideals(
    pre: CtaState,
    leader: int,
    args: ([Reg32; 4], Reg32, Seq<int>),
) -> (packed: Seq<Map<(u32, int), Cut>>)
    requires
        0 <= leader && leader + 32 <= pre.packed_regs.len(),
        args.2.len() == 32,
        args.0[0].id != args.0[1].id && args.0[0].id != args.0[2].id && args.0[0].id != args.0[3].id
            && args.0[1].id != args.0[2].id && args.0[1].id != args.0[3].id && args.0[2].id
            != args.0[3].id,
        forall|p: int, c: int|
            0 <= p < 32 && 0 <= c < 8 ==> smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                #[trigger] (args.2[p] + 2 * c),
            ) is Some,
    ensures
        packed.len() == pre.packed_regs.len(),
        forall|t: int|
            0 <= t < packed.len() && !(leader <= t < leader + 32) ==> (#[trigger] packed[t])
                == pre.packed_regs[t],
        forall|l: int|
            #![trigger packed[leader + l]]
            0 <= l < 32 ==> {
                let r = args.2;
                &&& (forall|k: (u32, int)|
                    k.0 != args.0[0].id && k.0 != args.0[1].id && k.0 != args.0[2].id && k.0
                        != args.0[3].id ==> (#[trigger] packed[leader + l].get(k))
                        == pre.packed_regs[leader + l].get(k))
                &&& (forall|i: int, h: int|
                    0 <= i < 4 && 0 <= h < 2 ==> {
                        let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
                        smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some && packed[leader
                            + l].get((args.0[i].id, h)) == smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            ma,
                        )
                    })
            },
{
    hide(smem_ideal_typed);
    let r = args.2;
    let pk_lane = |l: int| -> Map<(u32, int), Cut>
        {
            let m0 = pre.packed_regs[leader + l];
            let d0 = args.0[0].id;
            let d1 = args.0[1].id;
            let d2 = args.0[2].id;
            let d3 = args.0[3].id;
            m0.insert(
                (d0, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 0, 0),
                )->Some_0,
            ).insert(
                (d0, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 0, 1),
                )->Some_0,
            ).insert(
                (d1, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 1, 0),
                )->Some_0,
            ).insert(
                (d1, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 1, 1),
                )->Some_0,
            ).insert(
                (d2, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 2, 0),
                )->Some_0,
            ).insert(
                (d2, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 2, 1),
                )->Some_0,
            ).insert(
                (d3, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 3, 0),
                )->Some_0,
            ).insert(
                (d3, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, l, 3, 1),
                )->Some_0,
            )
        };
    let packed = Seq::new(
        pre.packed_regs.len(),
        |t: int|
            if leader <= t < leader + 32 {
                pk_lane(t - leader)
            } else {
                pre.packed_regs[t]
            },
    );
    assert forall|l: int| #![trigger packed[leader + l]] 0 <= l < 32 implies {
        &&& (forall|k: (u32, int)|
            k.0 != args.0[0].id && k.0 != args.0[1].id && k.0 != args.0[2].id && k.0 != args.0[3].id
                ==> (#[trigger] packed[leader + l].get(k)) == pre.packed_regs[leader + l].get(k))
        &&& (forall|i: int, h: int|
            0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
                smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some && packed[leader
                    + l].get((args.0[i].id, h)) == smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    ma,
                )
            })
    } by {
        assert(packed[leader + l] == pk_lane(l));
        assert forall|k: (u32, int)|
            k.0 != args.0[0].id && k.0 != args.0[1].id && k.0 != args.0[2].id && k.0
                != args.0[3].id implies (#[trigger] packed[leader + l].get(k))
            == pre.packed_regs[leader + l].get(k) by {}
        assert forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 implies {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some && packed[leader + l].get(
                (args.0[i].id, h),
            ) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
        } by {
            let (p, c) = warp_mat::matrix_coord(false, l, i, h);
            assert(0 <= p < 32 && 0 <= c < 8 && args.2[p] + 2 * c == warp_mat::matrix_addr(
                r,
                false,
                l,
                i,
                h,
            ));
        }
    }
    packed
}

proof fn lemma_ld_footprint(rows: Seq<int>, halves: Map<int, u16>)
    requires
        rows.len() == 32,
        forall|p: int| 0 <= p < 32 ==> (#[trigger] rows[p]) % 16 == 0,
        forall|p: int, c: int|
            0 <= p < 32 && 0 <= c < 8 ==> halves.dom().contains(#[trigger] (rows[p] + 2 * c)),
    ensures
        warp_mat::footprint(rows).subset_of(halves.dom()),
{
    assert forall|a: int| warp_mat::footprint(rows).contains(a) implies halves.dom().contains(
        a,
    ) by {
        let p = choose|p: int| 0 <= p < 32 && warp_mat::in_row(rows, p, a);
        let c = (a - rows[p]) / 2;
        assert(0 <= c < 8 && rows[p] + 2 * c == a);
    }
}

/// Pure model constructive pack of `LdMatrixX4B16 { trans: false }` on warp `gw_pc.0`.
pub proof fn lemma_model_ldmatrix_pack(
    env: VtWarpEnv,
    pre: CtaState,
    gw_pc: (int, nat),
    rid: u32,
    args: ([Reg32; 4], Reg32, Seq<int>),
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n()),
        0 <= gw_pc.0 && 32 * gw_pc.0 + 32 <= env.n() && gw_pc.1 < env.lines.len(),
        args.2.len() == 32,
        env.lines[gw_pc.1 as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { dst_r4: args.0, addr_r: args.1, trans: false },
        }),
        placement::general_binding(&env.l, env.place, rid) is Some,
        warp_mat::valid_rows(
            placement::general_binding(&env.l, env.place, rid)->Some_0,
            env.warp_state(pre, gw_pc.0),
            args.1,
        ),
        warp_mat::destinations(env.warp_state(pre, gw_pc.0), args.0),
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw_pc.0 + l]).pc == gw_pc.1
                && spec_current_r(pre.threads[32 * gw_pc.0 + l], args.1) == Ok(args.2[l])
                && pre.warp_branch_history[32 * gw_pc.0 + l] == pre.warp_branch_history[32
                * gw_pc.0] && wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                32 * gw_pc.0 + l,
                env.lines[gw_pc.1 as int]->Inst_inst,
            ),
        forall|p: int|
            0 <= p < 32 ==> {
                let leader = 32 * gw_pc.0;
                let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
                let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
                &&& smem_free_of_pending_loads(pre.pending_loads, #[trigger] args.2[p], 16)
                &&& forall|a: int|
                    args.2[p] <= a < args.2[p] + 16 ==> #[trigger] smem_byte_readable(
                        vc_w,
                        acq_w,
                        pre,
                        a,
                        false,
                    )
            },
        forall|p: int, c: int|
            0 <= p < 32 && 0 <= c < 8 ==> {
                let ma = #[trigger] (args.2[p] + 2 * c);
                smem_halves(pre.smem).dom().contains(ma) && smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    ma,
                ) is Some
            },
    ensures
        env.step_warp(pre, post, gw_pc.0, gw_pc.1),
        cta_state_shapes(post, env.n()),
{
    hide(warp_mat::footprint);
    hide(warp_mat::matrix_addr);
    hide(smem_ideal_typed);
    hide(smem_halves);
    hide(mark_unfenced_f);
    hide(mark_unfenced_r);
    hide(wgmma_reg_hazard_free);
    hide(smem_free_of_pending_loads);
    hide(smem_byte_readable);
    hide(warp_mat::loaded);
    hide(record_smem_reads_rows);
    reveal(cta_step_warp);
    let leader = 32 * gw_pc.0;
    let inst = env.lines[gw_pc.1 as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = env.warp_state(pre, gw_pc.0);
    let r = warp_mat::rows(w_ws, args.1);
    let halves = smem_halves(pre.smem);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), leader, leader);
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    assert(r =~= args.2) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.2[p] by {
            assert(w_pre[p] == pre.threads[leader + p]);
        }
    }
    let packed = lemma_ld_ideals(pre, leader, args);
    let post = CtaState {
        threads: Seq::new(
            env.n(),
            |t: int|
                if leader <= t < leader + 32 {
                    warp_mat::loaded(pre.threads[t], halves, r, args.0, false, t - leader)
                } else {
                    pre.threads[t]
                },
        ),
        packed_regs: packed,
        smem_last_reads: record_smem_reads_rows(
            pre.smem_last_reads,
            int_seq_set(r),
            leader as nat,
            clk_w,
        ),
        vclock: Seq::new(
            env.n(),
            |t: int|
                if leader <= t < leader + 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            env.n(),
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
    lemma_ld_footprint(r, halves);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]).pc == gw_pc.1
        && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader] by {
        assert(w_pre[lane] == pre.threads[leader + lane]);
    }
    assert forall|t: int| leader <= t < leader + 32 implies #[trigger] wgmma_reg_hazard_free(
        pre.pending_wgmmas,
        t,
        inst,
    ) by {
        assert(w_pre[t - leader] == pre.threads[leader + (t - leader)]);
    }
    lemma_warp_mark_lengths(pre, leader, inst);
    assert(cta_state_shapes(post, env.n()));
    let range = placement::general_binding(&env.l, env.place, rid)->Some_0;
    assert(placement::general_binding(&env.l, env.place, rid) == Some(range));
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.threads.subrange(
        leader,
        leader + 32,
    )[l]) == warp_mat::loaded(w_pre[l], halves, r, args.0, false, l) && w_pre[l].pc == gw_pc.1
        && pre.warp_branch_history[leader + l] == pre.warp_branch_history[leader] && (forall|
        k: (u32, int),
    |
        k.0 != args.0[0].id && k.0 != args.0[1].id && k.0 != args.0[2].id && k.0 != args.0[3].id
            ==> (#[trigger] post.packed_regs[leader + l].get(k)) == pre.packed_regs[leader + l].get(
            k,
        )) && (forall|i: int, h: int|
        0 <= i < 4 && 0 <= h < 2 ==> {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some && post.packed_regs[leader
                + l].get((args.0[i].id, h)) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
        }) by {
        assert(w_pre[l] == pre.threads[leader + l] && post.threads.subrange(leader, leader + 32)[l]
            == post.threads[leader + l]);
        super::cta_wgmma_seq::touch(packed[leader + l]);
    }
    post
}

} // verus!
