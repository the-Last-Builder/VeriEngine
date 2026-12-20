//! Leader store control flow, address temporaries and bulk-group serialization.
use super::cta_ctx::*;
use super::cta_epi_frame::*;
use super::cta_epi_inv::*;
use super::cta_epi_issue::*;
use super::cta_epi_plan::*;
use super::cta_epi_store_plan::*;
use super::cta_epi_tail::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_sym_aux::*;
use super::cta_tma_tiles::*;
use super::cta_wgmma_frame::*;
use super::plan_epi::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::hardware::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_at_store(ctx: TcCtaCtx, st: CtaState, t: int) -> bool {
    0 <= t < ctx.n_threads() && ctx.plan.pcs.epi_store_if_pc as nat <= st.threads[t].pc
        <= ctx.plan.epi.store_end_pc as nat
}

pub open spec fn epi_store_ghost(ctx: TcCtaCtx, g: TcCtaGhost, pc: int) -> TcCtaGhost {
    if epi_issue_pc(ctx, pc) {
        TcCtaGhost { epi: TcEpiGhost { stores_issued: g.epi.stores_issued + 1, ..g.epi }, ..g }
    } else if pc == ctx.plan.epi.store_end_pc - 2 {
        TcCtaGhost { epi: TcEpiGhost { stores_committed: true, ..g.epi }, ..g }
    } else {
        g
    }
}

proof fn lemma_epi_add(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_first(ctx) <= pre.threads[0].pc < ctx.plan.epi.store_end_pc - 2,
        !epi_issue_pc(ctx, pre.threads[0].pc as int),
    ensures
        tc_step_env(ctx).step_single(pre, post, 0),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, 0) ==> p == post,
        cta_nonbranch_frame(pre, post, 0),
        post.threads[0].pc == pre.threads[0].pc + 1,
        post.threads[0].mem == pre.threads[0].mem,
        post.ideal_regs[0] == pre.ideal_regs[0],
        epi_regs(ctx, pre, post, 0),
        tc_epi_store_ok(ctx, post, g),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_epi_st_ok);
    hide(tc_epi_norm_ok);
    hide(smem_byte_readable);
    hide(epi_written);
    hide(epi_queue_data);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_geometry(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_store_plan(ctx);
    let pc = pre.threads[0].pc as int;
    lemma_epi_store_line(ctx, pc);
    let inst = ctx.lines()[pc]->Inst_inst;
    let e = ctx.plan.epi;
    let geo = ctx.geo();
    let dst = inst->AddU32_dst_r;
    assert(dst.id < ctx.p.reg_r_count) by {
        lemma_epi_lines(ctx);
        assert(spec_inst_regs_and_arch_ok(inst, &ctx.p, spec_hw_profile(ctx.l.target_arch)));
    }
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(tc_th_epi_ok(ctx, pre, g, 0) && tc_th_persist_ok(ctx, pre, g, 0));
    assert(g.q_phase is ReusedForO);
    assert(!persist_r_ids(&ctx.plan.regs).contains(dst.id) && dst.id != e.warp_row_r.id);
    let x = if pc == epi_second(ctx) {
        ctx.q_cta_row0() + 64
    } else if pc == epi_first(ctx) + 1 {
        ctx.arena_base() + 8192
    } else if pc == epi_second(ctx) + 1 {
        ctx.q_tile_addr(1, 0)
    } else {
        ctx.q_tile_addr(1, 1)
    };
    if pc == epi_second(ctx) {
        assert(x <= geo.seq_len);
    } else if pc == epi_first(ctx) + 1 {
        lemma_q_tile_geom(ctx, 0, 1);
    } else if pc == epi_second(ctx) + 1 {
        lemma_q_tile_geom(ctx, 1, 0);
    } else {
        lemma_q_tile_geom(ctx, 1, 1);
    }
    assert(0 <= x < 4294967296);
    lemma_small_mod(x as nat, 4294967296);
    assert(pre.pending_wgmmas.len() == 0);
    assert(spec_eval_add_u32(pre.threads[0], inst->AddU32_lhs_r, inst->AddU32_rhs_u32) == Ok(x));
    let post = lemma_exec_u32_alu(tc_step_env(ctx), pre, 0, dst, x);
    lemma_hopper_wf_set_reg(&ctx.p, pre.threads[0], dst, e.desc_o_r, x, (pc + 1) as nat);
    assert(spec_current_r(post.threads[0], dst) == Ok(x));
    if pc == epi_second(ctx) {
        assert(spec_current_r(post.threads[0], e.row_tmp_r) == Ok(ctx.q_cta_row0() + 64));
    } else {
        assert(spec_current_r(post.threads[0], e.src_tmp_r) == Ok(x));
    }
    assert(epi_regs(ctx, pre, post, 0));
    post
}

spec fn epi_peer(pre: CtaState, post: CtaState, u: int) -> bool {
    post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
}

proof fn lemma_epi_peers(pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < pre.threads.len(),
        cta_pure_frame(pre, post, t) || (post.ideal_regs == pre.ideal_regs && post.threads
            == pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1))),
    ensures
        forall|u: int| 0 <= u < pre.threads.len() && u != t ==> #[trigger] epi_peer(pre, post, u),
{
    assert forall|u: int| 0 <= u < pre.threads.len() && u != t implies #[trigger] epi_peer(
        pre,
        post,
        u,
    ) by {
        if !cta_pure_frame(pre, post, t) {
            assert(post.threads[u] == pre.threads[u]);
        }
    }
}

proof fn lemma_epi_labels(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        spec_labels_unique(ctx.lines()),
{
    lemma_prologue_geo_facts(ctx);
}

#[verifier::rlimit(25)]
proof fn lemma_epi_store_exec(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_at_store(ctx, pre, t),
        pre.threads[t].pc == ctx.plan.epi.store_end_pc - 1 ==> pre.pending_stores.len() == 0,
    ensures
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
            &&& epi_tail(ctx, pre, post) && epi_regs(ctx, pre, post, t)
            &&& post.threads[t].mem == pre.threads[t].mem
            &&& (forall|u: int|
                0 <= u < pre.threads.len() && u != t ==> #[trigger] epi_peer(pre, post, u))
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.threads[t].pc == (if t > 0 && pre.threads[t].pc
                == ctx.plan.pcs.epi_store_if_pc as nat {
                ctx.plan.epi.store_end_pc as nat
            } else {
                pre.threads[t].pc + 1
            })
            &&& tc_inv_pending(ctx, post, g2) && epi_queue(ctx, post, g2)
            &&& tc_epi_store_ok(ctx, post, g2)
            &&& post.threads[t].pc > pre.threads[t].pc
            &&& g2 == epi_store_ghost(ctx, g, pre.threads[t].pc as int)
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(spec_labels_unique);
    hide(epi_tma_stores_valid);
    hide(tma_store_4d_at);
    hide(tc_epi_st_ok);
    hide(tc_epi_norm_ok);
    hide(epi_bytes);
    hide(epi_queue_data);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_labels(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_store_plan(ctx);
    let e = ctx.plan.epi;
    let pc = pre.threads[t].pc as int;
    let end = e.store_end_pc as int;
    let start = epi_first(ctx);
    let env = tc_step_env(ctx);
    lemma_epi_store_line(ctx, pc);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t));
    assert(g.epi.bar1_done && g.q_phase is ReusedForO);
    assert(t == 0 || pc == start - 1 || pc == end);
    let g2 = epi_store_ghost(ctx, g, pc);
    let post = if pc == start - 1 {
        lemma_epi_branch_scopes(ctx);
        let p = lemma_exec_branch_if(env, pre, t, e.store_end_pc as nat, t == 0);
        assert(cta_nonbranch_frame(pre, p, t));
        assert(p.threads[t].pc == (if t == 0 {
            start
        } else {
            end
        }));
        p
    } else if pc == end {
        lemma_exec_label(env, pre, t)
    } else if pc >= end - 2 {
        lemma_epi_bulk(ctx, pre, g)
    } else if epi_issue_pc(ctx, pc) {
        lemma_epi_issue(ctx, pre, g)
    } else {
        lemma_epi_add(ctx, pre, g)
    };
    if pc == end - 1 {
        assert forall|u: int, v: int|
            0 <= u < ctx.n_threads() && 0 <= v
                < ctx.n_threads() implies #[trigger] post.vclock[u][v] >= pre.vclock[u][v] by {
            if u == 0 {
                assert(post.vclock[u] == vclock_tick(pre.vclock[0], 0));
            }
        }
    }
    assert(epi_tail(ctx, pre, post));
    assert(post.threads[t].pc == (if t > 0 && pc == start - 1 {
        end
    } else {
        pc + 1
    }));
    if start <= pc && (epi_issue_pc(ctx, pc) || pc == end - 2 || pc == end - 1) {
        assert(t == 0);
        assert(post.ideal_regs == pre.ideal_regs);
        assert(post.threads == pre.threads.update(
            t,
            spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        ));
    } else {
        assert(cta_pure_frame(pre, post, t));
    }
    lemma_epi_peers(pre, post, t);
    assert(env.step_single(pre, post, t));
    assert forall|p: CtaState| #[trigger] env.step_single(pre, p, t) implies p == post by {
        if start <= pc < end {
            assert(t == 0 && env.step_single(pre, p, 0));
        }
    }
    assert(post.events == pre.events && post.global_ideal == pre.global_ideal);
    assert(post.threads[t].mem == pre.threads[t].mem);
    assert(post.threads[t].pc > pre.threads[t].pc);
    if pc == start - 1 || pc == end || pc >= end - 2 || epi_issue_pc(ctx, pc) {
        assert(post.threads[t] == spec_with_pc(pre.threads[t], post.threads[t].pc));
    }
    assert(epi_regs(ctx, pre, post, t));
    assert(tc_epi_store_ok(ctx, post, g2)) by {
        if t != 0 {
            assert(post.threads[0] == pre.threads[0]);
        }
        if pc == end - 1 {
            assert(epi_count(ctx, pc) == ctx.geo().n_wgs * ctx.geo().d_halves);
        }
    }
    if epi_issue_pc(ctx, pc) || pc == end - 2 {
        lemma_epi_store_queue(ctx, pre, post, g, g2);
    } else {
        assert(g2 == g);
        assert(post.pending_stores == pre.pending_stores);
        reveal(tc_inv_pending);
        assert(tc_inv_pending(ctx, post, g2));
    }
    assert(epi_queue(ctx, post, g2));
    (post, g2)
}

pub proof fn lemma_epi_store_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_at_store(ctx, pre, t),
        pre.threads[t].pc == ctx.plan.epi.store_end_pc - 1 ==> pre.pending_stores.len() == 0,
    ensures
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
            &&& tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2)
            &&& post.threads[t].pc > pre.threads[t].pc
            &&& g2 == epi_store_ghost(ctx, g, pre.threads[t].pc as int)
            &&& post.pending_wgmmas == pre.pending_wgmmas
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> (#[trigger] post.threads[u])
                    == pre.threads[u])
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_epi_st_ok);
    hide(tc_epi_norm_ok);
    hide(epi_bytes);
    hide(epi_queue_data);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    let (post, g2) = lemma_epi_store_exec(ctx, pre, g, t);
    let end = ctx.plan.epi.store_end_pc as int;
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(tc_th_epi_ok(ctx, pre, g, t));
    assert(g.epi.bar1_done);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let x = (#[trigger] pre.threads[u]).pc;
        let y = post.threads[u].pc;
        &&& x <= y <= ctx.plan.pcs.ret_pc as nat
        &&& (u > 0 ==> !((ctx.plan.pcs.epi_store_if_pc as nat) < y < end))
        &&& epi_regs(ctx, pre, post, u)
        &&& post.threads[u].mem == pre.threads[u].mem
    } by {
        assert(tc_th_epi_ok(ctx, pre, g, u));
        assert(pre.threads[u].pc > ctx.plan.pcs.epi_bar1_pc as nat);
        if t != u {
            assert(epi_peer(pre, post, u));
            assert(post.threads[u] == pre.threads[u]);
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() && u != t implies (#[trigger] post.threads[u])
        == pre.threads[u] by {
        assert(epi_peer(pre, post, u));
    }
    lemma_epi_events(ctx, pre, post, g, g2);
    lemma_epi_tail(ctx, pre, post, g, g2);
    (post, g2)
}

pub proof fn lemma_epi_store_single_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_epi_live(ctx),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_at_store(ctx, pre, t),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
        g2 == epi_store_ghost(ctx, g, pre.threads[t].pc as int),
        post.threads[t].pc > pre.threads[t].pc,
{
    lemma_epi_layout(ctx);
    reveal(tc_inv_threads);
    if pre.threads[t].pc == ctx.plan.epi.store_end_pc - 1 {
        assert(tc_th_epi_ok(ctx, pre, g, t));
        assert(t == 0);
        lemma_epi_wait_empty(ctx, pre, post, g);
    }
    let (p, g2) = lemma_epi_store_next(ctx, pre, g, t);
    assert(p == post);
    g2
}

} // verus!
