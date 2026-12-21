//! Blackwell LdMatrixX4B16 thread-register preservation helpers.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
pub use super::cta_mma_wframe_aux::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// None of the load destinations alias persistent or loop-state registers.
pub proof fn lemma_mma_ld_disjoint(ctx: TcCtaCtx, dst_r4: [Reg32; 4])
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        ({
            let lsc = ctx.plan.lp.lsc@;
            dst_r4 == [lsc[0], lsc[1], lsc[2], lsc[3]] || dst_r4 == [lsc[4], lsc[5], lsc[6], lsc[7]]
                || dst_r4 == [lsc[8], lsc[9], lsc[10], lsc[11]]
        }),
    ensures
        ({
            let r = &ctx.plan.regs;
            forall|k: int|
                0 <= k < 4 ==> {
                    let id = (#[trigger] dst_r4[k]).id;
                    &&& id != r.head.id && id != r.batch.id && id != r.kv_head.id
                    &&& id != r.q_cta_row0.id && id != r.kv_limit.id && id != r.q_wg_row0.id
                    &&& id != r.arena_base.id && id != r.full_base.id && id != r.empty_base.id
                    &&& id != r.q_wg_smem.id && id != r.d0.id && id != r.row0_glob.id
                    &&& id != r.pair.id && id != r.lane_lo16.id && id != r.col_lane.id
                    &&& id != r.row1_glob->Some_0.id && id != r.warp_row->Some_0.id
                    &&& (r.d64 is Some ==> id != r.d64->Some_0.id)
                    &&& id != r.kv_j.id && id != r.c_slot.id && id != r.c_par.id
                    &&& id != r.p_slot.id && id != r.p_par.id && id != r.k_prod.id
                }
        }),
{
    lemma_mma_ctx_facts(ctx);
    let lsc = ctx.plan.lp.lsc@;
    let r = &ctx.plan.regs;
    lemma_mma_r_persist_disjoint(ctx);
    let pr = persist_r_ids(r);
    let ls = loop_state_r_ids(r);
    assert(pr.contains(r.head.id) && pr.contains(r.batch.id) && pr.contains(r.kv_head.id)
        && pr.contains(r.q_cta_row0.id) && pr.contains(r.kv_limit.id) && pr.contains(r.q_wg_row0.id)
        && pr.contains(r.arena_base.id) && pr.contains(r.full_base.id) && pr.contains(
        r.empty_base.id,
    ) && pr.contains(r.q_wg_smem.id) && pr.contains(r.d0.id) && pr.contains(r.row0_glob.id)
        && pr.contains(r.pair.id) && pr.contains(r.lane_lo16.id) && pr.contains(r.col_lane.id)
        && pr.contains(r.row1_glob->Some_0.id) && pr.contains(r.warp_row->Some_0.id));
    if r.d64 is Some {
        assert(pr.contains(r.d64->Some_0.id));
    }
    assert(ls.contains(r.kv_j.id) && ls.contains(r.c_slot.id) && ls.contains(r.c_par.id)
        && ls.contains(r.p_slot.id) && ls.contains(r.p_par.id) && ls.contains(r.k_prod.id));
    assert forall|k: int| 0 <= k < 4 implies !pr.contains((#[trigger] dst_r4[k]).id)
        && !ls.contains(dst_r4[k].id) by {
        assert(lsc[k].id < ctx.p.reg_r_count && lsc[4 + k].id < ctx.p.reg_r_count && lsc[8 + k].id
            < ctx.p.reg_r_count);
    }
}

/// Isolated per-lane `tc_th_persist_ok` + `tc_th_loop_ok` preservation for `LdMatrixX4B16`.
#[verifier::rlimit(65)]
pub proof fn lemma_mma_ld_lane_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    u: int,
    dst_r4: [Reg32; 4],
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        0 <= u < 128 && post.threads.len() == 128 && post.ideal_regs.len() == 128
            && post.packed_regs.len() == 128,
        tc_th_persist_ok(ctx, pre, g, u) && tc_th_loop_ok(ctx, pre, g, u),
        ({
            let pcs = ctx.plan.pcs;
            let pc = pre.threads[u].pc;
            let lsc = ctx.plan.lp.lsc@;
            let th0 = pre.threads[u];
            let th1 = post.threads[u];
            &&& (mma_in_s1(pcs, pc) && pc + 1 < pcs.after_s1_pc as nat && (dst_r4 == [
                lsc[0],
                lsc[1],
                lsc[2],
                lsc[3],
            ] || dst_r4 == [lsc[4], lsc[5], lsc[6], lsc[7]])) || (mma_in_s2(pcs, pc) && pc + 1
                < pcs.arrive_ce_pc as nat && dst_r4 == [lsc[8], lsc[9], lsc[10], lsc[11]])
            &&& th1.pc == pc + 1 && spec_same_register_shape(th0, th1)
            &&& th1.mem == th0.mem && th1.rd == th0.rd && th1.p == th0.p && th1.f == th0.f
            &&& post.ideal_regs[u] == pre.ideal_regs[u] && post.global_ideal == pre.global_ideal
            &&& (forall|id: int|
                0 <= id < th0.r.len() && id != dst_r4[0].id && id != dst_r4[1].id && id
                    != dst_r4[2].id && id != dst_r4[3].id ==> th1.r[id] == th0.r[id])
            &&& (forall|k: (u32, int)|
                k.0 != dst_r4[0].id && k.0 != dst_r4[1].id && k.0 != dst_r4[2].id && k.0
                    != dst_r4[3].id ==> #[trigger] post.packed_regs[u].get(k)
                    == pre.packed_regs[u].get(k))
        }),
    ensures
        tc_th_persist_ok(ctx, post, g, u),
        tc_th_loop_ok(ctx, post, g, u),
{
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::row_dot);
    hide(TcCtaCtx::row_vecs);
    hide(tc_weight_ideal);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(TcCtaCtx::q_cta_row0);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    reveal(tc_inv_shapes);
    assert(pre.threads[u].pc < ctx.lines().len());
    let lsc = ctx.plan.lp.lsc@;
    lemma_mma_ld_disjoint(ctx, dst_r4);
    assert(dst_r4[0].id < pre.threads[u].r.len() && dst_r4[1].id < pre.threads[u].r.len()
        && dst_r4[2].id < pre.threads[u].r.len() && dst_r4[3].id < pre.threads[u].r.len());
    assert(tc_th_persist_ok(ctx, post, g, u));
    assert(post.threads[u].r[lsc[14].id as int] == pre.threads[u].r[lsc[14].id as int]
        && post.threads[u].r[lsc[15].id as int] == pre.threads[u].r[lsc[15].id as int]);
    if mma_in_s1(ctx.plan.pcs, pre.threads[u].pc) {
        assert(post.threads[u].r[lsc[13].id as int] == pre.threads[u].r[lsc[13].id as int]);
    }
    if mma_in_s2(ctx.plan.pcs, pre.threads[u].pc) {
        assert forall|k: int| 0 <= k < 8 implies {
            let prk = #[trigger] lsc[k];
            spec_current_r(post.threads[u], prk) == spec_current_r(pre.threads[u], prk)
                && post.packed_regs[u].get((prk.id, 0int)) == pre.packed_regs[u].get((prk.id, 0int))
                && post.packed_regs[u].get((prk.id, 1int)) == pre.packed_regs[u].get((prk.id, 1int))
        } by {
            assert(post.threads[u].r[lsc[k].id as int] == pre.threads[u].r[lsc[k].id as int]);
        }
    }
}

/// Shared `tc_inv_threads` preservation for warp `LdMatrixX4B16` steps.
pub proof fn lemma_mma_warp_ld_threads_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    dst_r4: [Reg32; 4],
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        cta_state_shapes(post, 128),
        0 <= gw < 4,
        ({
            let leader = 32 * gw;
            let pcs = ctx.plan.pcs;
            let pc = pre.threads[leader].pc;
            let lsc = ctx.plan.lp.lsc@;
            &&& (mma_in_s1(pcs, pc) && pc + 1 < pcs.after_s1_pc as nat && (dst_r4 == [
                lsc[0],
                lsc[1],
                lsc[2],
                lsc[3],
            ] || dst_r4 == [lsc[4], lsc[5], lsc[6], lsc[7]])) || (mma_in_s2(pcs, pc) && pc + 1
                < pcs.arrive_ce_pc as nat && dst_r4 == [lsc[8], lsc[9], lsc[10], lsc[11]])
            &&& (forall|u: int|
                0 <= u < 128 && !(leader <= u < leader + 32) ==> (#[trigger] post.threads[u])
                    == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
                    && post.packed_regs[u] == pre.packed_regs[u])
            &&& (forall|lane: int|
                #![trigger post.threads[32 * gw + lane]]
                0 <= lane < 32 ==> {
                    let u = 32 * gw + lane;
                    let th0 = pre.threads[u];
                    let th1 = post.threads[u];
                    &&& th0.pc == pc && th1.pc == pc + 1 && spec_same_register_shape(th0, th1)
                    &&& th1.mem == th0.mem && th1.rd == th0.rd && th1.p == th0.p && th1.f == th0.f
                    &&& post.ideal_regs[u] == pre.ideal_regs[u]
                    &&& (forall|id: int|
                        0 <= id < th0.r.len() && id != dst_r4[0].id && id != dst_r4[1].id && id
                            != dst_r4[2].id && id != dst_r4[3].id ==> th1.r[id] == th0.r[id])
                    &&& (forall|k: (u32, int)|
                        k.0 != dst_r4[0].id && k.0 != dst_r4[1].id && k.0 != dst_r4[2].id && k.0
                            != dst_r4[3].id ==> #[trigger] post.packed_regs[u].get(k)
                            == pre.packed_regs[u].get(k))
                })
            &&& post.global_ideal == pre.global_ideal
        }),
    ensures
        tc_inv_threads(ctx, post, g),
{
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_ok);
    hide(tc_th_epi_ok);
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let leader = 32 * gw;
    let pcs = ctx.plan.pcs;
    let pc0 = pre.threads[leader].pc;
    assert forall|u: int| 0 <= u < 128 implies {
        let pc = (#[trigger] post.threads[u]).pc;
        if pc < pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g, u)
        } else if pc < pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g, u) && tc_th_loop_ok(ctx, post, g, u)
        } else {
            tc_th_persist_ok(ctx, post, g, u) && tc_th_epi_ok(ctx, post, g, u)
        }
    } by {
        if leader <= u < leader + 32 {
            let lane = u - leader;
            assert(post.threads[32 * gw + lane].pc == pc0 + 1);
            assert(pre.threads[u].pc == pc0);
            lemma_mma_ld_lane_ok(ctx, pre, post, g, u, dst_r4);
        } else {
            lemma_tc_th_unchanged(ctx, pre, post, g, g, u);
        }
    }
}

} // verus!
