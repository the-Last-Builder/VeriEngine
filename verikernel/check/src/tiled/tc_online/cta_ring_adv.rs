//! Ring slot/parity advance (`advance_pc .. loop_latch_pc`) and loop latch
//! (`loop_latch_pc .. loop_latch_pc + 2`) step preservation proofs.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_adv_slot::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Wrap-around arithmetic identity for `(slot, parity)` advancing from `k` to `k + 1`.
pub proof fn lemma_slot_par_step(stages: nat, k: nat)
    requires
        stages >= 2,
    ensures
        tc_c_slot(stages, k + 1) == (if tc_c_slot(stages, k) + 1 == stages {
            0nat
        } else {
            tc_c_slot(stages, k) + 1
        }),
        tc_c_par(stages, k + 1) == (if tc_c_slot(stages, k) + 1 == stages {
            if tc_c_par(stages, k) == 0 {
                1nat
            } else {
                0nat
            }
        } else {
            tc_c_par(stages, k)
        }),
{
    let q = k / stages;
    let r = k % stages;
    lemma_fundamental_div_mod(k as int, stages as int);
    if r + 1 == stages {
        assert((k + 1) as int == (q as int + 1) * (stages as int) + 0) by (nonlinear_arith)
            requires
                k as int == (stages as int) * (q as int) + (r as int),
                r + 1 == stages,
        ;
        lemma_fundamental_div_mod_converse((k + 1) as int, stages as int, q as int + 1, 0);
    } else {
        assert((k + 1) as int == (q as int) * (stages as int) + (r as int + 1)) by (nonlinear_arith)
            requires
                k as int == (stages as int) * (q as int) + (r as int),
        ;
        lemma_fundamental_div_mod_converse((k + 1) as int, stages as int, q as int, r as int + 1);
    }
}

/// Extract advance + latch plan facts and register disjointness (single reveal).
#[verifier::rlimit(20)]
pub(super) proof fn lemma_ring_adv_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        tc_loop_advance_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.advance_pc as int,
            ctx.plan.pcs.loop_latch_pc as int,
        ),
        tc_loop_bounds_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.loop_hdr_pc as int,
            ctx.plan.pcs.loop_latch_pc as int,
            ctx.plan.pcs.loop_exit_pc as int,
        ),
        verikernel_model::spec_labels_unique(ctx.lines()),
        ctx.plan.lp.lsc@.len() == 16,
        ({
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            let l0 = lp.lsc@[0];
            let l1 = lp.lsc@[1];
            &&& lp.loop_p.id != regs.is_leader.id
            &&& !loop_state_r_ids(regs).contains(l0.id) && !loop_state_r_ids(regs).contains(l1.id)
            &&& !persist_r_ids(regs).contains(l0.id) && !persist_r_ids(regs).contains(l1.id)
                && l0.id != l1.id
            &&& (l0.id as int) < ctx.p.reg_r_count as int && (l1.id as int)
                < ctx.p.reg_r_count as int
            &&& (lp.loop_p.id as int) < ctx.p.reg_p_count as int
            &&& regs.c_slot.id != regs.c_par.id && regs.p_slot.id != regs.p_par.id
            &&& regs.c_slot.id != regs.p_slot.id && regs.c_slot.id != regs.p_par.id
            &&& regs.c_par.id != regs.p_slot.id && regs.c_par.id != regs.p_par.id
            &&& regs.k_prod.id != regs.c_slot.id && regs.k_prod.id != regs.c_par.id
            &&& regs.k_prod.id != regs.p_slot.id && regs.k_prod.id != regs.p_par.id
            &&& regs.kv_j.id != regs.c_slot.id && regs.kv_j.id != regs.c_par.id
            &&& regs.kv_j.id != regs.p_slot.id && regs.kv_j.id != regs.p_par.id
            &&& regs.kv_j.id != regs.k_prod.id
            &&& regs.c_slot.id != regs.kv_limit.id && regs.c_par.id != regs.kv_limit.id
            &&& regs.p_slot.id != regs.kv_limit.id && regs.p_par.id != regs.kv_limit.id
            &&& regs.k_prod.id != regs.kv_limit.id && regs.kv_j.id != regs.kv_limit.id
            &&& !persist_r_ids(regs).contains(regs.c_slot.id) && !persist_r_ids(regs).contains(
                regs.c_par.id,
            )
            &&& !persist_r_ids(regs).contains(regs.p_slot.id) && !persist_r_ids(regs).contains(
                regs.p_par.id,
            )
            &&& !persist_r_ids(regs).contains(regs.k_prod.id) && !persist_r_ids(regs).contains(
                regs.kv_j.id,
            )
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_ring_reg_bounds(ctx);
    lemma_ring_program(ctx);
    reveal(tc_regs_disjoint);
    let r = &ctx.plan.regs;
    let ls = loop_state_r_ids(r);
    assert(ls.contains(r.c_slot.id) && ls.contains(r.c_par.id) && ls.contains(r.p_slot.id)
        && ls.contains(r.p_par.id) && ls.contains(r.k_prod.id) && ls.contains(r.kv_j.id));
}

/// Preserve `tc_ring_local_inv` across any `advance_pc .. loop_latch_pc + 2` step.
proof fn lemma_adv_ring_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_ring_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        g2.vt == g.vt && g2.q_phase == g.q_phase && g2.slots == g.slots && post.barriers
            == pre.barriers && post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            && post.barrier_phase_vclock == pre.barrier_phase_vclock,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u] && g2.th[u]
                == g.th[u],
        ctx.plan.pcs.advance_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
        if pre.threads[t].pc == (ctx.plan.pcs.loop_latch_pc + 1) as nat {
            post.threads[t].pc == ctx.plan.pcs.loop_hdr_pc as nat && g2.th[t] == (TcThreadGhost {
                iter: g.th[t].iter + 1,
                ..g.th[t]
            })
        } else {
            post.threads[t].pc == pre.threads[t].pc + 1 && g2.th[t] == g.th[t]
        },
        tc_ring_scratch_ok(ctx, post, g2, t),
    ensures
        tc_ring_local_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    reveal(tc_ring_local_inv);
    assert(tc_leader_issued_count(ctx, post, g2) == tc_leader_issued_count(ctx, pre, g));
    assert forall|u: int, s: nat|
        0 <= u < ctx.n_threads() && s < ctx.geo().stages implies #[trigger] tc_consumer_slot(
        ctx,
        post,
        g2,
        u,
        s,
    ) by {
        assert(tc_consumer_slot(ctx, pre, g, u, s));
        assert(tc_consumed(ctx, post, g2, u) == tc_consumed(ctx, pre, g, u));
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_ring_scratch_ok(
        ctx,
        post,
        g2,
        u,
    ) by {
        if u != t {
            assert(tc_ring_scratch_ok(ctx, pre, g, u));
        }
    }
    if post.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc as nat {
        assert forall|s: nat| s < ctx.geo().stages implies #[trigger] tc_producer_slot(
            ctx,
            post,
            g2,
            s,
        ) by {
            assert(tc_producer_slot(ctx, pre, g, s));
        }
    }
}

proof fn lemma_next_indices(ctx: TcCtaCtx, it: nat)
    requires
        ctx.wf(),
        it < ctx.num_iters(),
    ensures
        ({
            let n = ctx.geo().stages as nat;
            let bc = ctx.geo().bc as nat;
            &&& tc_k_prod(n, bc, it + 1) == tc_k_prod(n, bc, it) + bc
            &&& tc_k_prod(n, bc, it + 1) < 4294967296
            &&& (it + 1) * bc == it * bc + bc && (it + 1) * bc <= 4096
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_limit(ctx);
    let n = ctx.geo().stages as nat;
    let bc = ctx.geo().bc as nat;
    vstd::arithmetic::mul::lemma_mul_inequality(it as int + 1, ctx.num_iters() as int, bc as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(bc as int, it as int, 1);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(bc as int, it + n - 1, 1);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(bc as int, it as int, n as int);
    vstd::arithmetic::mul::lemma_mul_inequality(n as int, 8, bc as int);
}

#[verifier::rlimit(20)]
proof fn lemma_adv_latch(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.advance_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
        ctx.plan.pcs.advance_pc + 10 <= pre.threads[t].pc < ctx.plan.pcs.advance_pc + 15,
    ensures
        tc_ring_unique(ctx, pre, post, t),
        cta_nonbranch_frame(pre, post, t),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.threads[t].mem == pre.threads[t].mem,
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
        ({
            let latch = pre.threads[t].pc == (ctx.plan.pcs.loop_latch_pc + 1) as nat;
            let g2 = if latch {
                TcCtaGhost {
                    th: g.th.update(t, TcThreadGhost { iter: g.th[t].iter + 1, ..g.th[t] }),
                    ..g
                }
            } else {
                g
            };
            &&& post.threads[t].pc == (if latch {
                ctx.plan.pcs.loop_hdr_pc as nat
            } else {
                pre.threads[t].pc + 1
            })
            &&& tc_ring_registers(ctx, post, g2, t) && tc_ring_kept(ctx, pre, post, t)
                && tc_ring_scratch_ok(ctx, post, g2, t)
        }),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_ring_adv_plan(ctx);
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let stages = geo.stages as nat;
    let pc = pre.threads[t].pc as int;
    let apc = pcs.advance_pc as int;
    let it = g.th[t].iter;
    lemma_next_indices(ctx, it);
    let env = tc_step_env(ctx);
    if pc == pcs.loop_latch_pc as int + 1 {
        lemma_exec_branch(env, pre, t, pcs.loop_hdr_pc as nat)
    } else if pc == apc + 10 {
        let kp_nx = tc_k_prod(stages, geo.bc as nat, it + 1);
        assert(kp_nx == tc_k_prod(stages, geo.bc as nat, it) + (geo.bc as nat) && kp_nx
            < 4294967296) by {
            if geo.bc == 32 {
            } else {
            }
        }
        let p_det = lemma_exec_u32_alu(env, pre, t, regs.k_prod, (kp_nx as int) % 4294967296);
        lemma_small_mod(kp_nx, 4294967296nat);
        return p_det;
    } else {
        let j_nx = (it + 1) * (geo.bc as nat);
        assert(j_nx == it * (geo.bc as nat) + (geo.bc as nat) && j_nx <= 4096) by {
            if geo.bc == 32 {
            } else {
            }
        }
        let p_det = lemma_exec_u32_alu(env, pre, t, regs.kv_j, (j_nx as int) % 4294967296);
        lemma_small_mod(j_nx, 4294967296nat);
        return p_det;
    }
}

pub(super) proof fn lemma_adv_canonical(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.advance_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
    ensures
        tc_ring_unique(ctx, pre, out.0, t),
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
        out.1.q_phase == g.q_phase && out.1.slots == g.slots && out.1.vt == g.vt && out.1.epi
            == g.epi && out.1.row_scores == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> out.1.th[u] == #[trigger] g.th[u],
        out.1.th[t].o_acc == g.th[t].o_acc,
        if pre.threads[t].pc == ctx.plan.pcs.loop_latch_pc + 1 {
            out.0.threads[t].pc == ctx.plan.pcs.loop_hdr_pc && out.1.th[t].iter == g.th[t].iter + 1
        } else {
            out.0.threads[t].pc == pre.threads[t].pc + 1 && out.1.th[t].iter == g.th[t].iter
        },
{
    lemma_ring_layout(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_history_pre(ctx, pre, g, t);
    let post = if pre.threads[t].pc < ctx.plan.pcs.advance_pc + 5 {
        lemma_adv_cons(ctx, pre, g, t)
    } else if pre.threads[t].pc < ctx.plan.pcs.advance_pc + 10 {
        lemma_adv_prod(ctx, pre, g, t)
    } else {
        lemma_adv_latch(ctx, pre, g, t)
    };
    let g2 = if pre.threads[t].pc == (ctx.plan.pcs.loop_latch_pc + 1) as nat {
        TcCtaGhost { th: g.th.update(t, TcThreadGhost { iter: g.th[t].iter + 1, ..g.th[t] }), ..g }
    } else {
        g
    };
    lemma_ring_pure(ctx, pre, post, g, g2, t);
    lemma_ring_persist(ctx, pre, post, g, g2, t);
    lemma_ring_threads(ctx, pre, post, g, g2, t);
    lemma_adv_ring_preserve(ctx, pre, post, g, g2, t);
    (post, g2)
}

/// Top-level preservation for `advance_pc .. loop_latch_pc + 2` (13 instructions).
pub proof fn lemma_ring_adv_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_ring_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        ctx.plan.pcs.advance_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_ring_local_inv(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
            && g2.row_scores == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u],
{
    lemma_ring_layout(ctx);
    let out = lemma_adv_canonical(ctx, pre, g, t);
    assert(post == out.0);
    out.1
}

} // verus!
