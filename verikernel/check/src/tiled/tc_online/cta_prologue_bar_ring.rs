//! The leader initializes the Q barrier, each full and empty pair, then releases them.
use super::cta_ctx::*;
use super::cta_drain_effect::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_bar::*;
use super::cta_prologue_bar0::*;
use super::cta_prologue_inv::*;
use super::cta_sym_aux::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated other-thread frame for a pure leader (`t == 0`) instruction.
proof fn lemma_leader_alu_frame(pre: CtaState, post: CtaState, n: nat)
    requires
        cta_nonbranch_frame(pre, post, 0),
        pre.threads.len() == n,
    ensures
        forall|u: int|
            1 <= u < n ==> post.threads[u] == pre.threads[u] && post.ideal_regs[u]
                == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u] && post.vclock[u]
                == pre.vclock[u],
{
    assert forall|u: int| 1 <= u < n implies post.threads[u] == pre.threads[u] && post.ideal_regs[u]
        == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u] && post.vclock[u]
        == pre.vclock[u] by {
        assert(post.threads[u] == pre.threads[u]);
    }
}

/// Leader fixed-PC init steps: `q_bar` (`i_pc+1`), `full[0]` (`p_ring`), `empty[0]` (`p_ring+1`), fence (`bar0_pc-2`).
proof fn lemma_init_leader_fixed_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ({
            let pc = pre.threads[0].pc as int;
            let p_ring = ctx.pm.init_if_pc as int + 2;
            pc == ctx.pm.init_if_pc as int + 1 || pc == p_ring || pc == p_ring + 1 || pc
                == ctx.pm.bar0_pc as int - 2
        }),
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_qbar_binding(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_leader_pre_facts(ctx, pre, g);
    let geo = ctx.geo();
    let pc = pre.threads[0].pc as int;
    let p_ring = ctx.pm.init_if_pc as int + 2;
    let env = tc_step_env(ctx);
    if pc == ctx.pm.init_if_pc as int + 1 {
        lemma_exec_mbar_init(env, pre, post, 0, ctx.q_bar_addr(), 1);
        let g2 = TcCtaGhost { q_phase: TcQPhase::Init, ..g };
        lemma_init_qbar_barriers(ctx, pre, post, g, g2);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else if pc == p_ring {
        assert(ctx.lines()[p_ring] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::AddrReg { addr: ctx.plan.regs.full_base },
                expected_arrivals: 1,
            },
        })) by {
            reveal(init_ring_bars_at);
        }
        lemma_exec_mbar_init(env, pre, post, 0, ctx.full_bar_addr(0), 1);
        let g2 = TcCtaGhost { slots: g.slots.update(0, TcSlotPhase::HalfInit), ..g };
        lemma_init_fbar_barriers(ctx, pre, post, g, g2, 0nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else if pc == p_ring + 1 {
        assert(ctx.lines()[p_ring + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::AddrReg { addr: ctx.plan.regs.empty_base },
                expected_arrivals: geo.num_threads,
            },
        })) by {
            reveal(init_ring_bars_at);
        }
        lemma_exec_mbar_init(env, pre, post, 0, ctx.empty_bar_addr(0), geo.num_threads);
        let g2 = TcCtaGhost { slots: g.slots.update(0, TcSlotPhase::Empty { ep: 0 }), ..g };
        lemma_init_ebar_barriers(ctx, pre, post, g, g2, 0nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else {
        assert(ctx.lines()[ctx.pm.bar0_pc as int - 2] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        })) by {
            reveal(init_ring_bars_at);
        }
        lemma_exec_fence_mbar_init(env, pre, post, 0);
        lemma_init_fence_barriers(ctx, pre, post, g);
        lemma_init_leader_finish(ctx, pre, post, g, g);
        g
    }
}

/// Leader per-stage ring init steps (`p_ring + 2 .. bar0_pc - 2`, 4 ops per stage `s in 1..stages`).
proof fn lemma_init_leader_ring_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        (ctx.pm.init_if_pc as nat) + 4 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 2) as nat,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, 0),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_leader_pre_facts(ctx, pre, g);
    let geo = ctx.geo();
    let pm = &ctx.pm;
    let pc = pre.threads[0].pc as int;
    let p_ring = pm.init_if_pc as int + 2;
    let off = pc - (p_ring + 2);
    let s = 1 + off / 4;
    let rem = off % 4;
    assert(1 <= s < geo.stages as int && (s * 8) as u32 as int == s * 8);
    assert(ctx.lines()[p_ring + 2 + 4 * (s - 1)] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: pm.init_addr_r,
            lhs_r: ctx.plan.regs.full_base,
            rhs_u32: U32Operand::Imm { val: (s * 8) as u32 },
        },
    }) && ctx.lines()[p_ring + 2 + 4 * (s - 1) + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: pm.init_addr_r },
            expected_arrivals: 1,
        },
    }) && ctx.lines()[p_ring + 2 + 4 * (s - 1) + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: pm.init_addr_r,
            lhs_r: ctx.plan.regs.empty_base,
            rhs_u32: U32Operand::Imm { val: (s * 8) as u32 },
        },
    }) && ctx.lines()[p_ring + 2 + 4 * (s - 1) + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: pm.init_addr_r },
            expected_arrivals: geo.num_threads,
        },
    })) by {
        reveal(init_ring_bars_at);
        let _ = ctx.lines()[p_ring + 2 + 4 * (s - 1)];
    }
    let env = tc_step_env(ctx);
    if rem == 0 || rem == 2 {
        let base = if rem == 0 {
            ctx.full_bar_addr(0)
        } else {
            ctx.empty_bar_addr(0)
        };
        let p_det = lemma_exec_u32_alu(env, pre, 0, pm.init_addr_r, (base + s * 8) % 4294967296);
        assert(post == p_det);
        lemma_leader_alu_frame(pre, post, ctx.n_threads());
        lemma_small_mod((base + s * 8) as nat, 4294967296nat);
        assert forall|id: u32|
            persist_r_ids(&ctx.plan.regs).contains(id) && (id as int)
                < pre.threads[0].r.len() implies post.threads[0].r[id as int]
            == pre.threads[0].r[id as int] by {
            assert(id != pm.init_addr_r.id);
        }
        lemma_tc_barriers_cong(ctx, pre, post, g, g);
        lemma_init_leader_finish(ctx, pre, post, g, g);
        g
    } else if rem == 1 {
        lemma_exec_mbar_init(env, pre, post, 0, ctx.full_bar_addr(s as nat), 1);
        let g2 = TcCtaGhost { slots: g.slots.update(s, TcSlotPhase::HalfInit), ..g };
        lemma_init_fbar_barriers(ctx, pre, post, g, g2, s as nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    } else {
        lemma_exec_mbar_init(env, pre, post, 0, ctx.empty_bar_addr(s as nat), geo.num_threads);
        let g2 = TcCtaGhost { slots: g.slots.update(s, TcSlotPhase::Empty { ep: 0 }), ..g };
        lemma_init_ebar_barriers(ctx, pre, post, g, g2, s as nat);
        lemma_init_leader_finish(ctx, pre, post, g, g2);
        g2
    }
}

/// Preservation of `init_if_pc .. bar0_pc`.
pub proof fn lemma_prologue_init_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        ctx.pm.init_if_pc as nat <= pre.threads[t].pc < ctx.pm.bar0_pc as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_prologue_effect(ctx, pre, post, g, g2, t),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    let pc = pre.threads[t].pc as int;
    if pc == ctx.pm.init_if_pc || pc == ctx.pm.bar0_pc - 1 {
        lemma_init_control_step(ctx, pre, post, g, t);
        g
    } else {
        lemma_init_thread_read(ctx, pre, g, t);
        if pc < ctx.pm.init_if_pc + 4 || pc == ctx.pm.bar0_pc - 2 {
            lemma_init_leader_fixed_step(ctx, pre, post, g)
        } else {
            lemma_init_leader_ring_step(ctx, pre, post, g)
        }
    }
}

} // verus!
