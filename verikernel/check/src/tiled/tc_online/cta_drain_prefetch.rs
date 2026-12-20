//! Enable every instruction of the guarded prefetch for one initial ring slot.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_int::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_load::*;
use super::cta_prologue_prefetch::*;
use super::cta_prologue_slot::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use super::cta_tma_tiles::*;
use super::cta_tma_tx::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

spec fn at_prefetch(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: int) -> bool {
    &&& tc_full_cta_inv(ctx, st, g)
    &&& 0 <= s < ctx.geo().stages - 1
    &&& ctx.pm.q_load_end_pc < st.threads[0].pc < ctx.pm.q_wait_pc - 1
    &&& ctx.pm.kv_pref_pcs@[s] <= st.threads[0].pc <= ctx.pm.kv_pref_ends@[s]
}

spec fn prefetch_transfer(ctx: TcCtaCtx, pc: int, s: int) -> bool {
    let k = ctx.pm.kv_pref_pcs@[s] as int + if s == 0 {
        7int
    } else {
        8int
    };
    pc == k + 1 || pc == k + 2 || (ctx.geo().d_halves == 2 && (pc == k + 4 || pc == k + 6))
}

proof fn lemma_prefetch_guard(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: int) -> (post:
    CtaState)
    requires
        at_prefetch(ctx, st, g, s),
        st.threads[0].pc + 1 < ctx.pm.kv_pref_ends@[s],
        st.threads[0].pc < ctx.pm.kv_pref_pcs@[s] + 4,
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        st.threads[0].pc < post.threads[0].pc < ctx.pm.q_wait_pc,
{
    hide(persist_r_ids);
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    assert(ctx.pm.top_p.id < ctx.p.reg_p_count) by {
        lemma_load_block_plan(ctx);
    }
    assert(ctx.pm.kv_pref_ends@[s] < ctx.pm.q_wait_pc - 1) by {
        lemma_prefetch_layout(ctx);
        let _ = ctx.pm.kv_pref_pcs@[s];
    }
    lemma_kv_pref_regs_plan(ctx);
    lemma_prefetch_inst(ctx, s);
    reveal(tc_inv_shapes);
    lemma_tc_idle_group(ctx, st, g, 0);
    lemma_load_leader_regs(ctx, st, g);
    lemma_prefetch_input(ctx, st, g, s);
    reveal(kv_pref_slot_valid);
    let pm = ctx.pm;
    let th = st.threads[0];
    let pc = th.pc as int;
    let start = pm.kv_pref_pcs@[s] as int;
    let end = pm.kv_pref_ends@[s] as int;
    let env = tc_step_env(ctx);
    let test = s * (ctx.geo().bc as int) < ctx.kv_limit();
    if pc == start + 1 {
        assert(spec_current_r(th, pm.pref_j_r) == Ok(s * (ctx.geo().bc as int)));
        assert(spec_current_r(th, ctx.plan.regs.kv_limit) == Ok(ctx.kv_limit()));
        assert(spec_eval_setp_u32(
            th,
            CmpOp::Lt,
            pm.pref_j_r,
            U32Operand::Reg { reg: ctx.plan.regs.kv_limit },
        ) == Ok(test));
        lemma_exec_setp_u32(env, st, 0, pm.top_p, test)
    } else if pc == start + 2 {
        assert(spec_current_p(th, pm.top_p) == Ok(test));
        lemma_exec_branch_if(env, st, 0, end as nat, test)
    } else if pc == start {
        lemma_exec_u32_src(env, st, 0, pm.pref_j_r, (s as u32 * ctx.geo().bc) as u32 as int)
    } else {
        assert(pc == start + 3);
        lemma_exec_u32_src(env, st, 0, pm.pref_s_r, s)
    }
}

proof fn lemma_prefetch_address(ctx: TcCtaCtx, th: ThreadState, s: int) -> (out: (Reg32, int))
    requires
        ctx.wf(),
        0 <= s < ctx.geo().stages - 1,
        ctx.pm.kv_pref_pcs@[s] + 4 <= th.pc && th.pc + 1 < ctx.pm.kv_pref_ends@[s],
        !prefetch_transfer(ctx, th.pc as int, s),
        ({
            let pm = ctx.pm;
            let pc = th.pc as int;
            let start = pm.kv_pref_pcs@[s] as int;
            let k = start + if s == 0 {
                7int
            } else {
                8int
            };
            &&& spec_current_r(th, ctx.plan.regs.full_base) is Ok
            &&& spec_current_r(th, ctx.plan.regs.empty_base) is Ok
            &&& spec_current_r(th, pm.kv_ring_p_r) is Ok
            &&& (pc == start + 4 ==> spec_current_r(th, pm.pref_s_r) is Ok)
            &&& (pc == start + 5 || pc == start + 6 ==> spec_current_r(th, pm.pref_f_r) is Ok)
            &&& (s > 0 && pc >= start + 8 ==> spec_current_r(th, pm.pref_k_r) is Ok)
            &&& (pc > k ==> spec_current_r(th, pm.pref_v_r) is Ok)
        }),
    ensures
        out.0.id < ctx.p.reg_r_count,
        ctx.lines()[th.pc as int] is Inst,
        match ctx.lines()[th.pc as int]->Inst_inst {
            KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => dst_r == out.0 && spec_eval_add_u32(
                th,
                lhs_r,
                rhs_u32,
            ) == Ok(out.1),
            KernelInst::ShlB32 { dst_r, src_r, shift } => dst_r == out.0 && spec_eval_shl_b32(
                th,
                src_r,
                shift,
            ) == Ok(out.1),
            _ => false,
        },
{
    hide(persist_r_ids);
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    lemma_kv_pref_regs_plan(ctx);
    lemma_prefetch_inst(ctx, s);
    reveal(kv_pref_slot_valid);
    let pm = ctx.pm;
    let pc = th.pc as int;
    let start = pm.kv_pref_pcs@[s] as int;
    let k = start + if s == 0 {
        7int
    } else {
        8int
    };
    let inst = ctx.lines()[pc]->Inst_inst;
    if pc == start + 4 {
        (pm.pref_f_r, spec_eval_shl_b32(th, pm.pref_s_r, 3)->Ok_0)
    } else {
        let dst = if pc == start + 5 {
            pm.pref_e_r
        } else if pc == start + 6 {
            pm.pref_f_r
        } else if s > 0 && pc == start + 7 {
            pm.pref_k_r
        } else if pc == k {
            pm.pref_v_r
        } else {
            assert(ctx.geo().d_halves == 2 && (pc == k + 3 || pc == k + 5));
            pm.pref_h1_r
        };
        assert(inst is AddU32);
        let val = spec_eval_add_u32(th, inst->AddU32_lhs_r, inst->AddU32_rhs_u32);
        assert(val is Ok) by {
            if pc == k || pc == k + 3 {
                if s == 0 {
                    assert(inst->AddU32_lhs_r == pm.kv_ring_p_r);
                } else {
                    assert(inst->AddU32_lhs_r == pm.pref_k_r);
                }
            }
        }
        (dst, val->Ok_0)
    }
}

proof fn lemma_prefetch_register(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: int) -> (post:
    CtaState)
    requires
        at_prefetch(ctx, st, g, s),
        st.threads[0].pc + 1 < ctx.pm.kv_pref_ends@[s],
        !prefetch_transfer(ctx, st.threads[0].pc as int, s),
        st.threads[0].pc >= ctx.pm.kv_pref_pcs@[s] + 4,
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        st.threads[0].pc < post.threads[0].pc < ctx.pm.q_wait_pc,
{
    hide(persist_r_ids);
    hide(tma_load_4d_at);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_idle_group(ctx, st, g, 0);
    lemma_load_leader_regs(ctx, st, g);
    lemma_prefetch_input(ctx, st, g, s);
    let (dst, val) = lemma_prefetch_address(ctx, st.threads[0], s);
    lemma_exec_u32_alu(tc_step_env(ctx), st, 0, dst, val)
}

proof fn lemma_prefetch_expect(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: int) -> (post:
    CtaState)
    requires
        at_prefetch(ctx, st, g, s),
        st.threads[0].pc + 1 == ctx.pm.kv_pref_ends@[s],
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        post.threads[0].pc == st.threads[0].pc + 1,
{
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prefetch_layout(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_cta_ctx_coords(ctx);
    reveal(tc_inv_shapes);
    lemma_load_leader_regs(ctx, st, g);
    lemma_issue_thread(ctx, st, g);
    lemma_prefetch_input(ctx, st, g, s);
    lemma_tc_idle_group(ctx, st, g, 0);
    assert(st.pending_stores.len() == 0) by {
        reveal(tc_inv_pending);
        if st.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, st.pending_stores[0]));
        }
    }
    let geo = ctx.geo();
    let pc = st.threads[0].pc as int;
    let env = tc_step_env(ctx);
    let mb = ctx.full_bar_addr(s as nat);
    lemma_prefetch_bound(ctx, s);
    lemma_kv_offsets(ctx, s as nat, 0);
    assert(mb % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), mb, 8));
    lemma_prefetch_arrival_plan(ctx, s);
    lemma_kv_expect_tx_ready(ctx, st, g, s as nat);
    assert(st.barriers[mb].generation == 0) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_slot_ok(ctx, st, g, s as nat));
    }
    lemma_exec_mbar_expect_tx(env, st, 0, mb, (2 * geo.kv_tile_bytes) as u32)
}

#[verifier::rlimit(24)]
proof fn lemma_prefetch_transfer(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: int) -> (post:
    CtaState)
    requires
        at_prefetch(ctx, st, g, s),
        prefetch_transfer(ctx, st.threads[0].pc as int, s),
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        post.threads[0].pc == st.threads[0].pc + 1,
{
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prefetch_layout(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_cta_ctx_coords(ctx);
    reveal(tc_inv_shapes);
    lemma_load_leader_regs(ctx, st, g);
    lemma_issue_thread(ctx, st, g);
    lemma_prefetch_input(ctx, st, g, s);
    lemma_tc_idle_group(ctx, st, g, 0);
    assert(st.pending_stores.len() == 0) by {
        reveal(tc_inv_pending);
        if st.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, st.pending_stores[0]));
        }
    }
    let geo = ctx.geo();
    let pc = st.threads[0].pc as int;
    let env = tc_step_env(ctx);
    let mb = ctx.full_bar_addr(s as nat);
    lemma_prefetch_bound(ctx, s);
    lemma_kv_offsets(ctx, s as nat, 0);
    assert(mb % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), mb, 8));
    lemma_small_mod(s as nat, geo.stages as nat);
    lemma_basic_div(s, geo.stages as int);
    let info = lemma_prefetch_issue_plan(ctx, s, pc);
    lemma_kv_tma_load_ready(ctx, st, g, info);
    lemma_coordinate_limits(ctx);
    let coords = ctx.lines()[pc]->Inst_inst->TmaLoadG2S_coords@;
    lemma_coord_reads(st.threads[0], coords, info.ld(ctx, st).coords);
    lemma_exec_tma_load_g2s(env, st, 0, info.ld(ctx, st))
}

pub proof fn lemma_tc_prefetch_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        ctx.pm.q_load_end_pc < st.threads[0].pc < ctx.pm.q_wait_pc - 1,
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        st.threads[0].pc < post.threads[0].pc < ctx.pm.q_wait_pc,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_shapes);
    let pc = st.threads[0].pc as int;
    let s = lemma_kv_pref_slot_index(ctx, pc);
    if pc == ctx.pm.kv_pref_ends@[s] {
        lemma_prefetch_inst(ctx, s);
        reveal(kv_pref_slot_valid);
        lemma_exec_label(tc_step_env(ctx), st, 0)
    } else if pc + 1 == ctx.pm.kv_pref_ends@[s] {
        lemma_prefetch_expect(ctx, st, g, s)
    } else if pc < ctx.pm.kv_pref_pcs@[s] + 4 {
        lemma_prefetch_guard(ctx, st, g, s)
    } else if prefetch_transfer(ctx, pc, s) {
        lemma_prefetch_transfer(ctx, st, g, s)
    } else {
        lemma_prefetch_register(ctx, st, g, s)
    }
}

} // verus!
