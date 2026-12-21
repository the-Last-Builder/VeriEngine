//! Blackwell warp-level LdMatrixX4B16 execution and arbitrary-post proofs.
use super::cta_mma_warp::*;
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

/// Isolated `warp_mat` input-validity proof BEFORE revealing `cta_step_warp`.
#[verifier::rlimit(40)]
pub proof fn lemma_ldmatrix_inputs_ok(
    env: MmaWarpEnv,
    args: MmaLdArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
)
    requires
        mma_ld_pre_ok(env, args, pre, gw, pc),
    ensures
        ({
            let leader = 32 * gw;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_ws = rounds::WarpState {
                threads: w_pre,
                ideals: Seq::new(
                    32,
                    |l: int|
                        IdealValues { regs: pre.ideal_regs[leader + l], words: pre.global_ideal },
                ),
                traces: pre.events.subrange(leader, leader + 32),
            };
            let r = matrix::rows(w_ws, args.addr_r);
            let range = placement::general_binding(&env.l, env.place, args.rid)->Some_0;
            &&& placement::general_binding(&env.l, env.place, args.rid) == Some(range)
            &&& r == args.row_addrs
            &&& matrix::valid_rows(range, w_ws, args.addr_r)
            &&& matrix::destinations(w_ws, args.dst_r4)
            &&& matrix::footprint(r).subset_of(smem_halves(pre.smem).dom())
        }),
{
    hide(vclock_join_range);
    hide(tma_acq_join_range);
    hide(smem_byte_readable);
    hide(smem_free_of_pending_loads);
    hide(smem_halves);
    hide(smem_ideal_typed);
    let leader = 32 * gw;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = rounds::WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l: int| IdealValues { regs: pre.ideal_regs[leader + l], words: pre.global_ideal },
        ),
        traces: pre.events.subrange(leader, leader + 32),
    };
    let r = matrix::rows(w_ws, args.addr_r);
    let range = placement::general_binding(&env.l, env.place, args.rid)->Some_0;
    assert(r =~= args.row_addrs) by {
        assert forall|lane: int| 0 <= lane < 32 implies #[trigger] r[lane]
            == args.row_addrs[lane] by {
            assert(w_pre[lane] == pre.threads[32 * gw + lane]);
        }
    }
    assert(matrix::valid_rows(range, w_ws, args.addr_r)) by {
        assert forall|p: int| 0 <= p < 32 implies {
            let a = #[trigger] matrix::rows(w_ws, args.addr_r)[p];
            &&& spec_current_r(w_ws.threads[p], args.addr_r) == Ok(a)
            &&& a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
        } by {
            assert(w_pre[p] == pre.threads[32 * gw + p]);
            assert(args.row_addrs[p] == r[p]);
        }
    }
    assert(matrix::destinations(w_ws, args.dst_r4)) by {
        assert forall|lane: int, i: int|
            #![trigger args.dst_r4[i], w_ws.threads[lane]]
            0 <= lane < 32 && 0 <= i < 4 implies args.dst_r4[i].id < w_ws.threads[lane].r.len() by {
            assert(w_pre[lane] == pre.threads[32 * gw + lane]);
        }
    }
    assert(matrix::footprint(r).subset_of(smem_halves(pre.smem).dom())) by {
        assert forall|a: int| #[trigger] matrix::footprint(r).contains(a) implies smem_halves(
            pre.smem,
        ).dom().contains(a) by {
            let p = choose|p: int| matrix::in_row(r, p, a);
            let c = (a - r[p]) / 2;
            assert(0 <= c < 8 && a == r[p] + 2 * c && args.row_addrs[p] == r[p] && mma_row_bf16_ok(
                pre,
                r[p],
                c,
            ));
        }
    }
}

/// Construct a canonical `LdMatrixX4B16` witness `post` satisfying `cta_step_warp` and `cta_state_shapes`.
pub proof fn lemma_exec_ldmatrix_x4(
    env: MmaWarpEnv,
    args: MmaLdArgs,
    pre: CtaState,
    gw: int,
    pc: nat,
) -> (post: CtaState)
    requires
        mma_ld_pre_ok(env, args, pre, gw, pc),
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
        cta_state_shapes(post, 128),
{
    lemma_ldmatrix_inputs_ok(env, args, pre, gw, pc);
    let leader = 32 * gw;
    let post = mma_ld_post(env, args, pre, gw, pc);
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let r = args.row_addrs;
    lemma_vclock_join_ge(pre.vclock, leader, leader + 32, 128, leader, leader);
    assert(forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] w_pre[lane]).pc == pc && pre.warp_branch_history[leader
            + lane] == pre.warp_branch_history[leader]) by {
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]).pc == pc
            && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader] by {
            assert(w_pre[lane] == pre.threads[32 * gw + lane]);
        }
    }
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] matrix::matrix_addr(r, args.trans, lane, i, h);
        smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some && post.packed_regs[leader
            + lane].get((args.dst_r4[i].id, h)) == smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            ma,
        )
    } by {
        let (p, c) = matrix::matrix_coord(args.trans, lane, i, h);
        assert(args.row_addrs[p] == r[p] && mma_row_bf16_ok(pre, r[p], c));
    }
    reveal(cta_step_warp);
    assert(post.threads.subrange(leader, leader + 32).len() == 32);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] post.threads.subrange(
        leader,
        leader + 32,
    )[lane]) == matrix::loaded(
        w_pre[lane],
        smem_halves(pre.smem),
        r,
        args.dst_r4,
        args.trans,
        lane,
    ) by {
        assert(post.threads.subrange(leader, leader + 32)[lane] == post.threads[leader + lane]);
        assert(w_pre[lane] == pre.threads[leader + lane]);
    }
    post
}

/// Isolated `matrix::loaded` single-lane extraction (ZERO `cta_step_warp`).
pub proof fn lemma_ldmatrix_lane_regs(
    th0: ThreadState,
    halves: Map<int, u16>,
    args: MmaLdArgs,
    lane: int,
    pc: nat,
)
    requires
        0 <= lane < 32,
        th0.pc == pc && spec_state_well_formed(th0),
        args.row_addrs.len() == 32,
        args.dst_r4[0].id != args.dst_r4[1].id && args.dst_r4[0].id != args.dst_r4[2].id
            && args.dst_r4[0].id != args.dst_r4[3].id && args.dst_r4[1].id != args.dst_r4[2].id
            && args.dst_r4[1].id != args.dst_r4[3].id && args.dst_r4[2].id != args.dst_r4[3].id,
        args.dst_r4[0].id < th0.r.len() && args.dst_r4[1].id < th0.r.len() && args.dst_r4[2].id
            < th0.r.len() && args.dst_r4[3].id < th0.r.len(),
        forall|i: int, h: int|
            0 <= i < 4 && 0 <= h < 2 ==> halves.dom().contains(
                #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h),
            ),
    ensures
        ({
            let th1 = matrix::loaded(th0, halves, args.row_addrs, args.dst_r4, args.trans, lane);
            &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(
                th0,
                th1,
            )
            &&& th1.mem == th0.mem && th1.rd == th0.rd && th1.p == th0.p && th1.f == th0.f
            &&& (forall|id: int|
                0 <= id < th0.r.len() && id != args.dst_r4[0].id && id != args.dst_r4[1].id && id
                    != args.dst_r4[2].id && id != args.dst_r4[3].id ==> th1.r[id] == th0.r[id])
            &&& (forall|i: int, h: int|
                0 <= i < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h);
                    spec_current_r(th1, args.dst_r4[i]) matches Ok(w) && 0 <= w <= u32::MAX
                        && bf16_half(w as u32, h) == halves[ma]
                })
        }),
{
    let th1 = matrix::loaded(th0, halves, args.row_addrs, args.dst_r4, args.trans, lane);
    assert(spec_opt_seq_bounded(th1.r, 4294967296));
    assert forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h);
        spec_current_r(th1, args.dst_r4[i]) matches Ok(w) && 0 <= w <= u32::MAX && bf16_half(
            w as u32,
            h,
        ) == halves[ma]
    } by {
        let lo = halves[matrix::matrix_addr(args.row_addrs, args.trans, lane, i, 0)];
        let hi = halves[matrix::matrix_addr(args.row_addrs, args.trans, lane, i, 1)];
        assert(spec_current_r(th1, args.dst_r4[i]) == Ok(lo as int + 65536 * (hi as int)));
        lemma_packed_pair((lo as int + 65536 * (hi as int)) as u32, lo, hi);
    }
}

/// Extract full register/packed/clock/SMEM properties from ANY valid `LdMatrixX4B16` step.
pub proof fn lemma_ldmatrix_any_post(
    env: MmaWarpEnv,
    args: MmaLdArgs,
    pre: CtaState,
    post: CtaState,
    gw: int,
    pc: nat,
)
    requires
        mma_ld_pre_ok(env, args, pre, gw, pc),
        cta_state_shapes(post, 128),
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
    ensures
        mma_ld_post_props(args, pre, post, gw, pc),
{
    lemma_ldmatrix_inputs_ok(env, args, pre, gw, pc);
    let leader = 32 * gw;
    let halves = smem_halves(pre.smem);
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = rounds::WarpState {
        threads: w_pre,
        ideals: Seq::new(
            32,
            |l: int| IdealValues { regs: pre.ideal_regs[leader + l], words: pre.global_ideal },
        ),
        traces: pre.events.subrange(leader, leader + 32),
    };
    let range = placement::general_binding(&env.l, env.place, args.rid)->Some_0;
    lemma_vclock_join_ge(pre.vclock, leader, leader + 32, 128, leader, leader);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th1 = #[trigger] post.threads[leader + lane];
        &&& th1 == matrix::loaded(
            pre.threads[leader + lane],
            halves,
            args.row_addrs,
            args.dst_r4,
            args.trans,
            lane,
        )
        &&& post.ideal_regs[leader + lane] == pre.ideal_regs[leader + lane]
        &&& (forall|k: (u32, int)|
            k.0 != args.dst_r4[0].id && k.0 != args.dst_r4[1].id && k.0 != args.dst_r4[2].id && k.0
                != args.dst_r4[3].id ==> #[trigger] post.packed_regs[leader + lane].get(k)
                == pre.packed_regs[leader + lane].get(k))
        &&& (forall|i: int, h: int|
            0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h);
                post.packed_regs[leader + lane].get((args.dst_r4[i].id, h)) == smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    ma,
                )
            })
    } by {
        reveal(cta_step_warp);
        assert(post.threads.subrange(leader, leader + 32)[lane] == post.threads[leader + lane]);
        assert(w_pre[lane] == pre.threads[leader + lane]);
    }
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th0 = pre.threads[leader + lane];
        let th1 = #[trigger] post.threads[leader + lane];
        &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(th0, th1)
        &&& th1.mem == th0.mem && th1.rd == th0.rd && th1.p == th0.p && th1.f == th0.f
        &&& (forall|id: int|
            0 <= id < th0.r.len() && id != args.dst_r4[0].id && id != args.dst_r4[1].id && id
                != args.dst_r4[2].id && id != args.dst_r4[3].id ==> th1.r[id] == th0.r[id])
        &&& (forall|i: int, h: int|
            0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h);
                &&& halves.dom().contains(ma)
                &&& spec_current_r(th1, args.dst_r4[i]) matches Ok(w) && 0 <= w <= u32::MAX
                    && bf16_half(w as u32, h) == halves[ma]
            })
    } by {
        assert(pre.threads[32 * gw + lane] == pre.threads[leader + lane]);
        assert forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 implies halves.dom().contains(
            #[trigger] matrix::matrix_addr(args.row_addrs, args.trans, lane, i, h),
        ) by {
            lemma_matrix_coord(range, w_ws, args.addr_r, args.trans, lane, i, h);
        }
        lemma_ldmatrix_lane_regs(pre.threads[leader + lane], halves, args, lane, pc);
    }
    reveal(cta_step_warp);
}

} // verus!
