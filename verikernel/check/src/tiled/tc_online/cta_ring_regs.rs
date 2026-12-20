//! Register and accumulator frames across loop control instructions.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_tma_kv::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_ring_registers(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let th = st.threads[t];
    let gt = g.th[t];
    let stages = ctx.geo().stages as nat;
    let bc = ctx.geo().bc as nat;
    let post_c = th.pc >= (pcs.advance_pc + 5) as nat && th.pc < pcs.loop_exit_pc as nat;
    let post_p = th.pc >= (pcs.advance_pc + 10) as nat && th.pc < pcs.loop_exit_pc as nat;
    let post_k = th.pc >= pcs.loop_latch_pc as nat && th.pc < pcs.loop_exit_pc as nat;
    let post_j = th.pc == (pcs.loop_latch_pc + 1) as nat;
    let c_it = if post_c {
        gt.iter + 1
    } else {
        gt.iter
    };
    let p_it = if post_p {
        gt.iter + 1
    } else {
        gt.iter
    };
    let k_it = if post_k {
        gt.iter + 1
    } else {
        gt.iter
    };
    let j_it = if post_j {
        gt.iter + 1
    } else {
        gt.iter
    };
    &&& (th.pc < pcs.loop_exit_pc as nat ==> {
        &&& (th.pc != (pcs.advance_pc + 3) as nat && th.pc != (pcs.advance_pc + 4) as nat
            ==> spec_current_r(th, regs.c_slot) == Ok(tc_c_slot(stages, c_it) as int)
            && spec_current_r(th, regs.c_par) == Ok(tc_c_par(stages, c_it) as int))
        &&& (th.pc != (pcs.advance_pc + 8) as nat && th.pc != (pcs.advance_pc + 9) as nat
            ==> spec_current_r(th, regs.p_slot) == Ok(tc_p_slot(stages, p_it) as int)
            && spec_current_r(th, regs.p_par) == Ok(tc_p_par(stages, p_it) as int))
        &&& spec_current_r(th, regs.k_prod) == Ok(tc_k_prod(stages, bc, k_it) as int)
        &&& spec_current_r(th, regs.kv_j) == Ok((j_it * bc) as int)
    })
}

pub open spec fn tc_ring_kept(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let before = pre.threads[t];
    let after = post.threads[t];
    let r = &ctx.plan.regs;
    &&& after.f == before.f && after.rd == before.rd && after.r.len() == before.r.len()
    &&& spec_current_p(after, r.is_leader) == spec_current_p(before, r.is_leader)
    &&& (forall|id: u32| #[trigger]
        persist_r_ids(r).contains(id) && id < before.r.len() ==> after.r[id as int]
            == before.r[id as int])
    &&& post.ideal_regs[t] == pre.ideal_regs[t] && post.global_ideal == pre.global_ideal
}

pub(super) proof fn lemma_ring_registers(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_th_persist_ok(ctx, st, g, t),
    ensures
        tc_ring_registers(ctx, st, g, t),
        ({
            let r = &ctx.plan.regs;
            let th = st.threads[t];
            &&& spec_current_p(th, r.is_leader) == Ok(t == 0)
            &&& spec_current_r(th, r.kv_limit) == Ok(ctx.kv_limit())
            &&& spec_current_r(th, r.arena_base) == Ok(ctx.arena_base())
            &&& spec_current_r(th, r.empty_base) == Ok(ctx.empty_bar_addr(0))
            &&& spec_current_r(th, r.full_base) == Ok(ctx.full_bar_addr(0))
        }),
{
}

pub(super) proof fn lemma_ring_persist(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_th_persist_ok(ctx, pre, g, t),
        tc_ring_kept(ctx, pre, post, t),
        tc_ring_registers(ctx, post, g2, t),
        g2.row_scores == g.row_scores,
        g2.th[t].o_acc == g.th[t].o_acc,
        g2.th[t].q_waited == g.th[t].q_waited,
        tc_ring_pc(ctx.plan.pcs, pre.threads[t].pc),
        ({
            let a = pre.threads[t].pc;
            let b = post.threads[t].pc;
            let p = ctx.plan.pcs;
            &&& (b <= p.stage1_pc as nat || p.advance_pc as nat <= b <= p.loop_exit_pc as nat)
            &&& g.th[t].iter + (if a >= p.advance_pc as nat {
                1nat
            } else {
                0nat
            }) == g2.th[t].iter + (if p.advance_pc as nat <= b < p.loop_exit_pc as nat {
                1nat
            } else {
                0nat
            })
        }),
    ensures
        tc_th_persist_ok(ctx, post, g2, t),
{
    lemma_ring_layout(ctx);
    let r = &ctx.plan.regs;
    let ids = persist_r_ids(r);
    assert(ids.contains(r.head.id) && ids.contains(r.batch.id) && ids.contains(r.kv_head.id)
        && ids.contains(r.q_cta_row0.id) && ids.contains(r.kv_limit.id) && ids.contains(
        r.q_wg_row0.id,
    ) && ids.contains(r.arena_base.id) && ids.contains(r.full_base.id) && ids.contains(
        r.empty_base.id,
    ) && ids.contains(r.q_wg_smem.id) && ids.contains(r.d0.id) && ids.contains(r.row0_glob.id)
        && ids.contains(r.pair.id) && ids.contains(r.lane_lo16.id) && ids.contains(r.col_lane.id));
    assert((r.warp is Some ==> ids.contains(r.warp->Some_0.id)) && (r.gwarp is Some
        ==> ids.contains(r.gwarp->Some_0.id)) && (r.d64 is Some ==> ids.contains(r.d64->Some_0.id))
        && (r.row1_glob is Some ==> ids.contains(r.row1_glob->Some_0.id)) && (r.dst_row_lane is Some
        ==> ids.contains(r.dst_row_lane->Some_0.id)) && (r.dst_col_lane is Some ==> ids.contains(
        r.dst_col_lane->Some_0.id,
    )) && (r.warp_row is Some ==> ids.contains(r.warp_row->Some_0.id)));
    assert forall|id: u32| #[trigger] persist_r_ids(r).contains(id) implies spec_current_r(
        post.threads[t],
        Reg32 { id },
    ) == spec_current_r(pre.threads[t], Reg32 { id }) by {}
}

/// Deterministic register and branch steps preceding the first computation stage.
pub open spec fn tc_ring_reg_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> bool {
    &&& tc_ring_unique(ctx, pre, post, t)
    &&& cta_nonbranch_frame(pre, post, t)
    &&& post.threads[t].mem == pre.threads[t].mem
    &&& spec_state_well_formed(post.threads[t])
    &&& spec_state_reg_counts_match(post.threads[t], &ctx.p)
    &&& tc_ring_registers(ctx, post, g, t)
    &&& tc_ring_kept(ctx, pre, post, t)
    &&& tc_ring_scratch_ok(ctx, post, g, t)
    &&& tc_th_loop_ok(ctx, post, g, t)
}

pub(super) proof fn lemma_finish_reg(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        tc_ring_lane(ctx, pre, g, t),
        tc_ring_reg_step(ctx, pre, post, g, t),
        ctx.plan.pcs.loop_body_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.stage1_pc as nat,
        ctx.plan.pcs.loop_body_pc as nat <= post.threads[t].pc <= ctx.plan.pcs.stage1_pc as nat,
    ensures
        tc_cta_inv(ctx, post, g),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_layout(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_history_pre(ctx, pre, g, t);
    lemma_ring_pure(ctx, pre, post, g, g, t);
    lemma_ring_persist(ctx, pre, post, g, g, t);
    lemma_ring_threads(ctx, pre, post, g, g, t);
}

proof fn lemma_ring_address_bounds(ctx: TcCtaCtx, s: nat)
    requires
        ctx.wf(),
        s < ctx.geo().stages,
    ensures
        spec_shl_b32(s as int, 3) == 8 * s,
        0 <= ctx.full_bar_addr(s) < 4294967296,
        0 <= ctx.empty_bar_addr(s) < 4294967296,
        ctx.full_bar_addr(s) == ctx.full_bar_addr(0) + 8 * s,
        ctx.empty_bar_addr(s) == ctx.empty_bar_addr(0) + 8 * s,
        0 <= ctx.arena_base() + ctx.geo().kv_ring_off < 4294967296,
        0 <= ctx.k_slot_addr(s, 0) < 4294967296,
        0 <= ctx.v_slot_addr(s, 0) < 4294967296,
        ctx.k_slot_addr(s, 0) == ctx.arena_base() + ctx.geo().kv_ring_off + s
            * ctx.geo().slot_stride,
        ctx.v_slot_addr(s, 0) == ctx.k_slot_addr(s, 0) + ctx.geo().kv_tile_bytes,
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_kv_offsets(ctx, 0, 0);
    lemma_kv_offsets(ctx, s, 0);
    lemma_kv_slot_geom(ctx, TcKvIssue { si: 0, ep: 0, iter: 0, dh: 0, is_v: false });
    lemma_kv_slot_geom(ctx, TcKvIssue { si: s, ep: 0, iter: s, dh: 0, is_v: true });
    assert(spec_shl_b32(s as int, 3) == 8 * s) by {
        reveal_with_fuel(spec_shl_iter, 4);
        assert((s * 2) % 4294967296 == s * 2);
        assert((s * 4) % 4294967296 == s * 4);
        assert((s * 8) % 4294967296 == s * 8);
    }
}

pub(super) proof fn lemma_ring_addresses(ctx: TcCtaCtx, s: nat)
    requires
        ctx.wf(),
        s < ctx.geo().stages,
    ensures
        spec_shl_b32(s as int, 3) == 8 * s,
        spec_wrap32(ctx.full_bar_addr(0) + 8 * s) == ctx.full_bar_addr(s),
        spec_wrap32(ctx.empty_bar_addr(0) + 8 * s) == ctx.empty_bar_addr(s),
        spec_wrap32(ctx.arena_base() + ctx.geo().kv_ring_off) == ctx.arena_base()
            + ctx.geo().kv_ring_off,
        spec_wrap32(s * ctx.geo().slot_stride + (ctx.arena_base() + ctx.geo().kv_ring_off))
            == ctx.k_slot_addr(s, 0),
        spec_wrap32(ctx.k_slot_addr(s, 0) + ctx.geo().kv_tile_bytes) == ctx.v_slot_addr(s, 0),
        0 <= ctx.full_bar_addr(s) < 4294967296,
        0 <= ctx.empty_bar_addr(s) < 4294967296,
        ctx.full_bar_addr(s) == ctx.full_bar_addr(0) + 8 * s,
        ctx.empty_bar_addr(s) == ctx.empty_bar_addr(0) + 8 * s,
        0 <= ctx.arena_base() + ctx.geo().kv_ring_off < 4294967296,
        0 <= ctx.k_slot_addr(s, 0) < 4294967296,
        0 <= ctx.v_slot_addr(s, 0) < 4294967296,
        ctx.k_slot_addr(s, 0) == ctx.arena_base() + ctx.geo().kv_ring_off + s
            * ctx.geo().slot_stride,
        ctx.v_slot_addr(s, 0) == ctx.k_slot_addr(s, 0) + ctx.geo().kv_tile_bytes,
{
    lemma_ring_address_bounds(ctx, s);
    lemma_small_mod(ctx.full_bar_addr(s) as nat, 4294967296nat);
    lemma_small_mod(ctx.empty_bar_addr(s) as nat, 4294967296nat);
    lemma_small_mod((ctx.arena_base() + ctx.geo().kv_ring_off) as nat, 4294967296nat);
    lemma_small_mod(ctx.k_slot_addr(s, 0) as nat, 4294967296nat);
    lemma_small_mod(ctx.v_slot_addr(s, 0) as nat, 4294967296nat);
}

pub open spec fn tc_address_dst(ctx: TcCtaCtx, dst: Reg32) -> bool {
    let r = &ctx.plan.regs;
    &&& dst.id < ctx.p.reg_r_count
    &&& !persist_r_ids(r).contains(dst.id)
    &&& dst.id != r.c_slot.id && dst.id != r.c_par.id
    &&& dst.id != r.p_slot.id && dst.id != r.p_par.id
    &&& dst.id != r.k_prod.id && dst.id != r.kv_j.id
}

/// Only a scratch register may be changed by a ring address instruction.
pub(super) proof fn lemma_address_write(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    dst: Reg32,
    val: int,
) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.loop_body_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.stage1_pc as nat,
        0 <= val < 4294967296,
        tc_address_dst(ctx, dst),
        ({
            let th = pre.threads[t];
            let line = ctx.lines()[th.pc as int];
            &&& line is Inst
            &&& match line->Inst_inst {
                KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => dst_r == dst && spec_eval_add_u32(
                    th,
                    lhs_r,
                    rhs_u32,
                ) == Ok(val),
                KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => dst_r == dst
                    && spec_eval_mad_lo_u32(th, a_r, b_u32, c_r) == Ok(val),
                KernelInst::ShlB32 { dst_r, src_r, shift } => dst_r == dst && spec_eval_shl_b32(
                    th,
                    src_r,
                    shift,
                ) == Ok(val),
                _ => false,
            }
        }),
    ensures
        tc_ring_unique(ctx, pre, post, t),
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], dst.id, val),
            pre.threads[t].pc + 1,
        ),
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
        tc_ring_registers(ctx, post, g, t),
        tc_ring_kept(ctx, pre, post, t),
        spec_current_r(post.threads[t], dst) == Ok(val),
        forall|r: Reg32|
            r.id != dst.id ==> #[trigger] spec_current_r(post.threads[t], r) == spec_current_r(
                pre.threads[t],
                r,
            ),
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_registers(ctx, pre, g, t);
    lemma_ring_layout(ctx);
    let post = lemma_exec_u32_alu(tc_step_env(ctx), pre, t, dst, val);
    assert forall|r: Reg32| r.id != dst.id implies #[trigger] spec_current_r(post.threads[t], r)
        == spec_current_r(pre.threads[t], r) by {}
    post
}

} // verus!
