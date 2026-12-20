//! Isolated warp-level `MmaSyncBf16M16N8K16` (`c == d`) execution and
//! uniqueness helpers (ZERO `tc_inv_*` or `tc_plan_valid`).
pub use super::cta_mma_dot_feas::*;
use super::cta_mma_warp::*;
pub use super::cta_mma_warp_mma_step::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use vstd::prelude::*;

verus! {

/// Isolated single-lane register & ideal postconditions of `mma_sync_post` (ZERO `cta_step_warp`).
proof fn lemma_mma_sync_lane_ok(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc_lane: (nat, int),
)
    requires
        mma_sync_pre_ok(env, args, pre, gw, pc_lane.0),
        0 <= pc_lane.1 < 32,
    ensures
        ({
            let (pc, lane) = pc_lane;
            let leader = 32 * gw;
            let u = leader + lane;
            let post = mma_sync_post(env, args, pre, gw, pc);
            let inst = env.lines[pc as int]->Inst_inst;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(pre, gw);
            let w_packed = pre.packed_regs.subrange(leader, leader + 32);
            let r = r_bank(w_pre);
            let f = f_bank(w_pre);
            let arch = env.contexts[leader].target_arch;
            let ord = pre.mma_ordinal[gw];
            let th0 = pre.threads[u];
            let th1 = post.threads[u];
            let iv1 = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
            &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(
                th0,
                th1,
            )
            &&& th1.mem == th0.mem && th1.r == th0.r && th1.rd == th0.rd && th1.p == th0.p
            &&& post.packed_regs[u] == pre.packed_regs[u]
            &&& mma_sync_f_frame(pre, post, u, args.d_f4)
            &&& (forall|i: int|
                0 <= i < 4 ==> {
                    let (row, col) = #[trigger] cd_coord(lane, i);
                    let dot = mma_dot(inst, r, f, row, col);
                    let word = resolve_bf16_dot(
                        dot,
                        arch,
                        (env.svc.mma_choices)(env.c, gw, ord, row, col),
                    )->Some_0;
                    &&& spec_current_f(th1, args.d_f4[i]) == Ok(word as int)
                    &&& ideal_reg(th1, iv1, args.d_f4[i]) == Some(
                        product::ideal_dot(inst, w_ws, w_packed, row, col),
                    )
                })
        }),
{
    hide(Bf16Dot::permits);
    hide(product::ideal_dot);
    hide(mma_dot);
    hide(cd_coord);
    let (pc, lane) = pc_lane;
    let leader = 32 * gw;
    let u = leader + lane;
    let inst = env.lines[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = mma_warp_ws(pre, gw);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let arch = env.contexts[leader].target_arch;
    let ord = pre.mma_ordinal[gw];
    let post = mma_sync_post(env, args, pre, gw, pc);
    let th0 = pre.threads[u];
    let th1 = post.threads[u];
    let iv0 = IdealValues { regs: pre.ideal_regs[u], words: pre.global_ideal };
    let iv1 = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
    assert(pre.threads[32 * gw + lane].pc == pc && spec_state_well_formed(th0));
    assert(spec_current_f(th0, args.d_f4[0]) is Ok && spec_current_f(th0, args.d_f4[1]) is Ok
        && spec_current_f(th0, args.d_f4[2]) is Ok && spec_current_f(th0, args.d_f4[3]) is Ok);
    assert(args.d_f4[0].id != args.d_f4[1].id && args.d_f4[0].id != args.d_f4[2].id
        && args.d_f4[0].id != args.d_f4[3].id && args.d_f4[1].id != args.d_f4[2].id
        && args.d_f4[1].id != args.d_f4[3].id && args.d_f4[2].id != args.d_f4[3].id);
    assert(inst is MmaSyncBf16M16N8K16);
    assert(inst->MmaSyncBf16M16N8K16_d_f4 == args.d_f4);
    assert(w_pre[lane] == th0 && w_ws.threads[lane] == th0 && w_ws.ideals[lane] == iv0);
    assert(spec_opt_seq_bounded(th1.f, 4294967296)) by {
        assert forall|id: int| 0 <= id < th1.f.len() implies match #[trigger] th1.f[id] {
            Some(v) => 0 <= v < 4294967296,
            None => true,
        } by {
            assert(th0.f[id] == pre.threads[u].f[id]);
        }
    }
    assert(th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(th0, th1));
    assert forall|id: int|
        0 <= id < th0.f.len() && id != args.d_f4[0].id && id != args.d_f4[1].id && id
            != args.d_f4[2].id && id != args.d_f4[3].id implies th1.f[id] == th0.f[id]
        && post.ideal_regs[u].get(id as u32) == pre.ideal_regs[u].get(id as u32) by {
        assert(id as u32 as int == id);
    }
    assert forall|i: int| 0 <= i < 4 implies {
        let (row, col) = #[trigger] cd_coord(lane, i);
        let dot = mma_dot(inst, r, f, row, col);
        let word = resolve_bf16_dot(
            dot,
            arch,
            (env.svc.mma_choices)(env.c, gw, ord, row, col),
        )->Some_0;
        &&& spec_current_f(th1, args.d_f4[i]) == Ok(word as int)
        &&& ideal_reg(th1, iv1, args.d_f4[i]) == Some(
            product::ideal_dot(inst, w_ws, w_packed, row, col),
        )
    } by {
        assert(args.d_f4[i].id < th0.f.len() && inst->MmaSyncBf16M16N8K16_d_f4 == args.d_f4);
        let (row, col) = cd_coord(lane, i);
        let dot = mma_dot(inst, r, f, row, col);
        let word = resolve_bf16_dot(
            dot,
            arch,
            (env.svc.mma_choices)(env.c, gw, ord, row, col),
        )->Some_0;
        assert(verimath_model::opspec::Storage::F32.finite(word as int)) by {
            lemma_lane_coverage(lane, i, 0);
            reveal(Bf16Dot::permits);
            assert(resolve_bf16_dot(
                dot,
                arch,
                (env.svc.mma_choices)(env.c, gw, ord, row, col),
            ) is Some);
        }
        if i == 0 {
            assert(th1.f[args.d_f4[0].id as int] == Some(word as int));
            assert(iv1.regs.get(args.d_f4[0].id) == Some(
                product::ideal_dot(inst, w_ws, w_packed, row, col),
            ));
        } else if i == 1 {
            assert(th1.f[args.d_f4[1].id as int] == Some(word as int));
            assert(iv1.regs.get(args.d_f4[1].id) == Some(
                product::ideal_dot(inst, w_ws, w_packed, row, col),
            ));
        } else if i == 2 {
            assert(th1.f[args.d_f4[2].id as int] == Some(word as int));
            assert(iv1.regs.get(args.d_f4[2].id) == Some(
                product::ideal_dot(inst, w_ws, w_packed, row, col),
            ));
        } else {
            assert(i == 3 && th1.f[args.d_f4[3].id as int] == Some(word as int));
            assert(iv1.regs.get(args.d_f4[3].id) == Some(
                product::ideal_dot(inst, w_ws, w_packed, row, col),
            ));
        }
    }
}

/// Construct and certify uniqueness + register postconditions of `MmaSyncBf16M16N8K16` (`c == d`).
#[verifier::rlimit(40)]
pub proof fn lemma_exec_mma_sync(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
) -> (post: CtaState)
    requires
        mma_sync_pre_ok(env, args, pre, gw, pc),
    ensures
        cta_step_warp(
            &env.l,
            env.svc,
            env.c,
            env.place,
            env.lines,
            env.contexts,
            pre,
            post,
            gw,
            pc,
        ),
        forall|p2: CtaState|
            cta_state_shapes(p2, 128) && #[trigger] cta_step_warp(
                &env.l,
                env.svc,
                env.c,
                env.place,
                env.lines,
                env.contexts,
                pre,
                p2,
                gw,
                pc,
            ) ==> p2 == post,
        cta_state_shapes(post, 128),
        ({
            let leader = 32 * gw;
            let inst = env.lines[pc as int]->Inst_inst;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(pre, gw);
            let w_packed = pre.packed_regs.subrange(leader, leader + 32);
            let r = r_bank(w_pre);
            let f = f_bank(w_pre);
            let arch = env.contexts[leader].target_arch;
            let ord = pre.mma_ordinal[gw];
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            let vc_after = vc_w.update(leader, vc_w[leader] + 1);
            &&& (forall|u: int|
                0 <= u < 128 && !(leader <= u < leader + 32) ==> (#[trigger] post.threads[u])
                    == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
                    && post.packed_regs[u] == pre.packed_regs[u])
            &&& (forall|lane: int|
                0 <= lane < 32 ==> {
                    let th0 = pre.threads[leader + lane];
                    let th1 = #[trigger] post.threads[leader + lane];
                    let u = leader + lane;
                    let iv1 = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
                    &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(
                        th0,
                        th1,
                    )
                    &&& th1.mem == th0.mem && th1.r == th0.r && th1.rd == th0.rd && th1.p == th0.p
                    &&& post.packed_regs[u] == pre.packed_regs[u]
                    &&& mma_sync_f_frame(pre, post, u, args.d_f4)
                    &&& (forall|i: int|
                        0 <= i < 4 ==> {
                            let (row, col) = #[trigger] cd_coord(lane, i);
                            let dot = mma_dot(inst, r, f, row, col);
                            let word = resolve_bf16_dot(
                                dot,
                                arch,
                                (env.svc.mma_choices)(env.c, gw, ord, row, col),
                            )->Some_0;
                            &&& spec_current_f(th1, args.d_f4[i]) == Ok(word as int)
                            &&& ideal_reg(th1, iv1, args.d_f4[i]) == Some(
                                product::ideal_dot(inst, w_ws, w_packed, row, col),
                            )
                        })
                })
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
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
            &&& post.next_bulk_group == pre.next_bulk_group && post.pending_wgmmas
                == pre.pending_wgmmas
            &&& post.bar_epoch == pre.bar_epoch
            &&& post.block_branch_history == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history
            &&& post.wg_branch_history == pre.wg_branch_history
            &&& post.wg_reg_cap == pre.wg_reg_cap
        }),
{
    hide(Bf16Dot::permits);
    hide(product::ideal_dot);
    lemma_mma_sync_step(env, args, pre, gw, pc);
    lemma_mma_sync_unique(env, args, pre, gw, pc);
    let leader = 32 * gw;
    let post = mma_sync_post(env, args, pre, gw, pc);
    lemma_vclock_join_ge(pre.vclock, leader, leader + 32, 128, leader, leader);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th0 = pre.threads[leader + lane];
        let th1 = #[trigger] post.threads[leader + lane];
        let u = leader + lane;
        let inst = env.lines[pc as int]->Inst_inst;
        let w_pre = pre.threads.subrange(leader, leader + 32);
        let w_ws = mma_warp_ws(pre, gw);
        let w_packed = pre.packed_regs.subrange(leader, leader + 32);
        let r = r_bank(w_pre);
        let f = f_bank(w_pre);
        let arch = env.contexts[leader].target_arch;
        let ord = pre.mma_ordinal[gw];
        let iv1 = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
        &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(th0, th1)
        &&& th1.mem == th0.mem && th1.r == th0.r && th1.rd == th0.rd && th1.p == th0.p
        &&& post.packed_regs[u] == pre.packed_regs[u]
        &&& mma_sync_f_frame(pre, post, u, args.d_f4)
        &&& (forall|i: int|
            0 <= i < 4 ==> {
                let (row, col) = #[trigger] cd_coord(lane, i);
                let dot = mma_dot(inst, r, f, row, col);
                let word = resolve_bf16_dot(
                    dot,
                    arch,
                    (env.svc.mma_choices)(env.c, gw, ord, row, col),
                )->Some_0;
                &&& spec_current_f(th1, args.d_f4[i]) == Ok(word as int)
                &&& ideal_reg(th1, iv1, args.d_f4[i]) == Some(
                    product::ideal_dot(inst, w_ws, w_packed, row, col),
                )
            })
    } by {
        lemma_mma_sync_lane_ok(env, args, pre, gw, (pc, lane));
    }
    post
}

} // verus!
