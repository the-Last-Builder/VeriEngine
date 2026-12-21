//! Blackwell warp-level MmaSyncBf16M16N8K16 step existence and uniqueness proofs.
pub use super::cta_mma_dot_feas::*;
use super::cta_mma_warp::*;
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

/// An instruction updates the four destination registers and their ideal values together.
pub open spec fn mma_sync_f_frame(pre: CtaState, post: CtaState, u: int, dst: [RegF32; 4]) -> bool {
    forall|id: int|
        0 <= id < pre.threads[u].f.len() && id != dst[0].id && id != dst[1].id && id != dst[2].id
            && id != dst[3].id ==> {
            &&& post.threads[u].f[id] == pre.threads[u].f[id]
            &&& post.ideal_regs[u].get(id as u32) == pre.ideal_regs[u].get(id as u32)
        }
}

/// Shared preconditions for `MmaSyncBf16M16N8K16` (`c == d`) execution.
pub open spec fn mma_sync_pre_ok(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
) -> bool {
    let leader = 32 * gw;
    let inst = env.lines[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let arch = env.contexts[leader].target_arch;
    let ord = pre.mma_ordinal[gw];
    &&& env.contexts.len() == 128 && cta_state_shapes(pre, 128)
    &&& 0 <= gw < 4 && pc < env.lines.len() && pre.pending_wgmmas.len() == 0
    &&& env.lines[pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MmaSyncBf16M16N8K16 {
            d_f4: args.d_f4,
            a_r4: args.a_r4,
            b_r2: args.b_r2,
            c_f4: args.d_f4,
        },
    })
    &&& args.d_f4@.no_duplicates()
    &&& (forall|lane: int|
        0 <= lane < 32 ==> {
            let th = #[trigger] pre.threads[32 * gw + lane];
            let u = 32 * gw + lane;
            let iv = IdealValues { regs: pre.ideal_regs[u], words: pre.global_ideal };
            &&& th.pc == pc && spec_state_well_formed(th)
            &&& th.f.len() <= u32::MAX
            &&& pre.warp_branch_history[u] == pre.warp_branch_history[32 * gw]
            &&& (forall|i: int|
                #![trigger args.a_r4[i]]
                #![trigger args.b_r2[i]]
                #![trigger args.d_f4[i]]
                0 <= i < 4 ==> {
                    &&& spec_current_r(th, args.a_r4[i]) is Ok
                    &&& product::packed_pair(pre.packed_regs[u], args.a_r4[i].id)
                    &&& (i < 2 ==> spec_current_r(th, args.b_r2[i]) is Ok && product::packed_pair(
                        pre.packed_regs[u],
                        args.b_r2[i].id,
                    ))
                    &&& spec_current_f(th, args.d_f4[i]) is Ok
                    &&& ideal_reg(th, iv, args.d_f4[i]) is Some
                })
        })
    &&& (forall|row: int, col: int|
        0 <= row < 16 && 0 <= col < 8 ==> #[trigger] resolve_bf16_dot(
            mma_dot(inst, r, f, row, col),
            arch,
            (env.svc.mma_choices)(env.c, gw, ord, row, col),
        ) is Some)
}

/// Canonical post-state of `MmaSyncBf16M16N8K16` (`c == d`).
pub open spec fn mma_sync_post(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
) -> CtaState {
    let leader = 32 * gw;
    let inst = env.lines[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = mma_warp_ws(pre, gw);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let arch = env.contexts[leader].target_arch;
    let ord = pre.mma_ordinal[gw];
    let w_writes = Seq::new(
        32,
        |lane: int|
            Seq::new(
                4,
                |i: int|
                    {
                        let (row, col) = cd_coord(lane, i);
                        let dot = mma_dot(inst, r, f, row, col);
                        (
                            args.d_f4[i],
                            resolve_bf16_dot(
                                dot,
                                arch,
                                (env.svc.mma_choices)(env.c, gw, ord, row, col),
                            )->Some_0,
                        )
                    },
            ),
    );
    let w_post = commit(w_pre, w_writes);
    let w_iv_post = product::ideal_commit(inst, w_ws, w_packed);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    let vc_after = vc_w.update(leader, vc_w[leader] + 1);
    CtaState {
        threads: Seq::new(
            128,
            |t: int|
                if leader <= t < leader + 32 {
                    w_post[t - leader]
                } else {
                    pre.threads[t]
                },
        ),
        ideal_regs: Seq::new(
            128,
            |t: int|
                if leader <= t < leader + 32 {
                    w_iv_post[t - leader].regs
                } else {
                    pre.ideal_regs[t]
                },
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
        mma_ordinal: pre.mma_ordinal.update(gw, ord + 1),
        ..pre
    }
}

/// Isolated `warp_ready` + `mma_operands` + `ideal_inputs` proof (BEFORE `reveal(cta_step_warp)`).
pub proof fn lemma_mma_sync_inputs_ok(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
)
    requires
        mma_sync_pre_ok(env, args, pre, gw, pc),
    ensures
        ({
            let leader = 32 * gw;
            let inst = env.lines[pc as int]->Inst_inst;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(pre, gw);
            let w_packed = pre.packed_regs.subrange(leader, leader + 32);
            &&& warp_ready(env.lines, w_pre)
            &&& mma_operands(inst, r_bank(w_pre), f_bank(w_pre))
            &&& product::ideal_inputs(inst, w_ws, w_packed)
        }),
{
    hide(Bf16Dot::permits);
    hide(product::ideal_dot);
    let leader = 32 * gw;
    let inst = env.lines[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = mma_warp_ws(pre, gw);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    assert(w_pre[0] == pre.threads[32 * gw + 0]);
    assert forall|l: int| 0 <= l < 32 implies #[trigger] w_pre[l].pc == w_pre[0].pc
        && spec_state_well_formed(w_pre[l]) by {
        assert(w_pre[l] == pre.threads[32 * gw + l]);
    }
    assert(mma_operands(inst, r, f)) by {
        assert forall|lane: int, i: int| 0 <= lane < 32 && 0 <= i < 4 implies {
            let _ = #[trigger] readable(r, lane, args.a_r4[i].id);
            readable(r, lane, args.a_r4[i].id) && (i < 2 ==> readable(r, lane, args.b_r2[i].id))
                && readable(f, lane, args.d_f4[i].id) && args.d_f4[i].id < f[lane].len()
        } by {
            let th = pre.threads[32 * gw + lane];
            assert(w_pre[lane] == th);
            let av = spec_current_r(th, args.a_r4[i])->Ok_0;
            lemma_word(th.r, args.a_r4[i].id as int, av as u32);
            if i < 2 {
                let bv = spec_current_r(th, args.b_r2[i])->Ok_0;
                lemma_word(th.r, args.b_r2[i].id as int, bv as u32);
            }
            let dv = spec_current_f(th, args.d_f4[i])->Ok_0;
            lemma_word(th.f, args.d_f4[i].id as int, dv as u32);
        }
    }
    assert(product::ideal_inputs(inst, w_ws, w_packed)) by {
        assert forall|l: int, i: int|
            #![trigger w_ws.threads[l], args.a_r4[i]]
            0 <= l < 32 && 0 <= i < 4 implies {
            product::packed_pair(w_packed[l], args.a_r4[i].id) && (i < 2 ==> product::packed_pair(
                w_packed[l],
                args.b_r2[i].id,
            )) && ideal_reg(w_ws.threads[l], w_ws.ideals[l], args.d_f4[i]) is Some
        } by {
            assert(w_ws.threads[l] == pre.threads[32 * gw + l]);
        }
    }
}

/// Isolated `cta_step_warp` existence for `mma_sync_post`.
pub proof fn lemma_mma_sync_step(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
)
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
            mma_sync_post(env, args, pre, gw, pc),
            gw,
            pc,
        ),
{
    hide(Bf16Dot::permits);
    hide(product::ideal_dot);
    hide(mma_dot);
    hide(cd_coord);
    lemma_mma_sync_inputs_ok(env, args, pre, gw, pc);
    let leader = 32 * gw;
    let inst = env.lines[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = mma_warp_ws(pre, gw);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let post = mma_sync_post(env, args, pre, gw, pc);
    lemma_vclock_join_ge(pre.vclock, leader, leader + 32, 128, leader, leader);
    reveal(cta_step_warp);
    let w_iv_step = Seq::new(
        32,
        |lane: int| IdealValues { regs: pre.ideal_regs[32 * gw + lane], words: pre.global_ideal },
    );
    let w_ws_step = rounds::WarpState {
        threads: w_pre,
        ideals: w_iv_step,
        traces: pre.events.subrange(32 * gw, 32 * gw + 32),
    };
    assert(w_ws.ideals =~= w_iv_step);
    assert(w_ws == w_ws_step);
    let w_writes_post = Seq::new(
        32,
        |lane: int|
            Seq::new(
                4,
                |i: int|
                    {
                        let (row, col) = cd_coord(lane, i);
                        let dot = mma_dot(inst, r, f, row, col);
                        (
                            args.d_f4[i],
                            resolve_bf16_dot(
                                dot,
                                env.contexts[leader].target_arch,
                                (env.svc.mma_choices)(env.c, gw, pre.mma_ordinal[gw], row, col),
                            )->Some_0,
                        )
                    },
            ),
    );
    let w_writes_step = Seq::new(
        32,
        |lane: int|
            Seq::new(
                4,
                |i: int|
                    {
                        let (row, col) = cd_coord(lane, i);
                        let dot = mma_dot(inst, r, f, row, col);
                        let word = resolve_bf16_dot(
                            dot,
                            env.contexts[leader].target_arch,
                            (env.svc.mma_choices)(env.c, gw, pre.mma_ordinal[gw], row, col),
                        )->Some_0;
                        (inst->MmaSyncBf16M16N8K16_d_f4[i], word)
                    },
            ),
    );
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_writes_post[lane])
        =~= w_writes_step[lane] by {}
    assert(w_writes_post =~= w_writes_step);
    assert(post.threads.subrange(leader, leader + 32) =~= commit(w_pre, w_writes_step));
    assert(Seq::new(
        32,
        |lane: int| IdealValues { regs: post.ideal_regs[32 * gw + lane], words: post.global_ideal },
    ) =~= product::ideal_commit(inst, w_ws_step, w_packed));
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    let vc_after = vc_w.update(leader, vc_w[leader] + 1);
    assert(post.vclock =~= Seq::new(
        128,
        |t: int|
            if leader <= t < leader + 32 {
                vc_after
            } else {
                pre.vclock[t]
            },
    ));
    assert(post.tma_acquired =~= Seq::new(
        128,
        |t: int|
            if leader <= t < leader + 32 {
                acq_w
            } else {
                pre.tma_acquired[t]
            },
    ));
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]).pc == pc
        && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader] by {
        assert(w_pre[lane] == pre.threads[32 * gw + lane]);
    }
}

/// Isolated `cta_step_warp` uniqueness for `mma_sync_post` given `cta_state_shapes(p2, 128)`.
pub proof fn lemma_mma_sync_unique(
    env: MmaWarpEnv,
    args: MmaSyncArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
)
    requires
        mma_sync_pre_ok(env, args, pre, gw, pc),
    ensures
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
            ) ==> p2 == mma_sync_post(env, args, pre, gw, pc),
{
    hide(Bf16Dot::permits);
    hide(product::ideal_dot);
    hide(mma_dot);
    hide(resolve_bf16_dot);
    hide(product::ideal_inputs);
    hide(product::ideal_commit);
    reveal(cta_step_warp);
    let leader = 32 * gw;
    let post = mma_sync_post(env, args, pre, gw, pc);
    assert forall|p2: CtaState|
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
        ) implies p2 == post by {
        assert forall|t: int| 0 <= t < 128 implies p2.threads[t] == post.threads[t]
            && p2.ideal_regs[t] == post.ideal_regs[t] by {
            if leader <= t < leader + 32 {
                assert(p2.threads.subrange(leader, leader + 32)[t - leader] == p2.threads[t]);
                assert(Seq::new(
                    32,
                    |l: int|
                        IdealValues { regs: p2.ideal_regs[leader + l], words: p2.global_ideal },
                )[t - leader].regs == p2.ideal_regs[t]);
            }
        }
        assert(p2.threads =~= post.threads && p2.ideal_regs =~= post.ideal_regs);
    }
}

} // verus!
