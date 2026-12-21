//! Loop header execution, branch histories and transition to the epilogue.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_tma_tiles::*;
use super::plan_loop_shared::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Extract loop-header and prefetch-block plan facts and scratch register bounds (single reveal).
#[verifier::rlimit(20)]
pub(super) proof fn lemma_ring_pref_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        tc_loop_bounds_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.loop_hdr_pc as int,
            ctx.plan.pcs.loop_latch_pc as int,
            ctx.plan.pcs.loop_exit_pc as int,
        ),
        tc_loop_prefetch_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.loop_body_pc as int,
        ),
        (ctx.plan.pcs.loop_hdr_pc as int) + 3 == ctx.plan.pcs.loop_body_pc as int,
        (ctx.plan.lp.pref_if_end as int) + 1 == ctx.plan.pcs.wait_full_pc as int,
        verikernel_model::spec_labels_unique(ctx.lines()),
        ctx.plan.lp.lsc@.len() == 16,
        ({
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            &&& (lp.cond_pred.id as int) < ctx.p.reg_p_count as int && (lp.loop_p.id as int)
                < ctx.p.reg_p_count as int
            &&& lp.cond_pred.id != regs.is_leader.id && lp.loop_p.id != regs.is_leader.id
            &&& (forall|k: int|
                0 <= k < 6 ==> {
                    let r = #[trigger] lp.lsc@[k];
                    &&& !persist_r_ids(regs).contains(r.id) && (r.id as int)
                        < ctx.p.reg_r_count as int
                    &&& r.id != regs.c_slot.id && r.id != regs.c_par.id
                    &&& r.id != regs.p_slot.id && r.id != regs.p_par.id
                    &&& r.id != regs.k_prod.id && r.id != regs.kv_j.id
                })
            &&& (forall|i: int, j: int|
                #![trigger lp.lsc@[i],lp.lsc@[j]]
                0 <= i < j < 6 ==> lp.lsc@[i].id != lp.lsc@[j].id)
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

proof fn lemma_header_local(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_ring_lane(ctx, pre, g, t),
        cta_pure_frame(pre, post, t),
        ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_body_pc as nat,
        post.threads[t].pc == pre.threads[t].pc + 1 || (post.threads[t].pc
            == ctx.plan.pcs.loop_exit_pc as nat && g.th[t].iter == ctx.num_iters()),
    ensures
        tc_ring_local_inv(ctx, post, g),
{
    lemma_ring_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_ring_local_inv);
    assert(tc_leader_issued_count(ctx, post, g) == tc_leader_issued_count(ctx, pre, g));
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_ring_scratch_ok(
        ctx,
        post,
        g,
        u,
    ) by {
        if u != t {
            assert(tc_ring_scratch_ok(ctx, pre, g, u));
        }
    }
    assert forall|u: int, s: nat|
        0 <= u < ctx.n_threads() && s < ctx.geo().stages implies #[trigger] tc_consumer_slot(
        ctx,
        post,
        g,
        u,
        s,
    ) by {
        assert(tc_consumer_slot(ctx, pre, g, u, s));
    }
    if post.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc as nat {
        assert forall|s: nat| s < ctx.geo().stages implies #[trigger] tc_producer_slot(
            ctx,
            post,
            g,
            s,
        ) by {
            assert(tc_producer_slot(ctx, pre, g, s));
        }
    }
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_header_canonical(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_body_pc as nat,
    ensures
        tc_ring_unique(ctx, pre, post, t),
        tc_cta_inv(ctx, post, g),
        tc_ring_local_inv(ctx, post, g),
        post.threads[t].pc == pre.threads[t].pc + 1 || (pre.threads[t].pc
            == ctx.plan.pcs.loop_hdr_pc + 2 && post.threads[t].pc == ctx.plan.pcs.loop_exit_pc
            && g.th[t].iter == ctx.num_iters()),
{
    lemma_ring_layout(ctx);
    lemma_ring_exit_layout(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_pref_plan(ctx);
    lemma_ring_history_pre(ctx, pre, g, t);
    let pcs = ctx.plan.pcs;
    let pc = pre.threads[t].pc as int;
    let hdr = pcs.loop_hdr_pc as int;
    let it = g.th[t].iter;
    let env = tc_step_env(ctx);
    let post = if pc == hdr {
        lemma_exec_label(env, pre, t)
    } else if pc == hdr + 1 {
        lemma_prefetch_bound(ctx, it as int);
        lemma_exec_setp_u32(env, pre, t, ctx.plan.lp.cond_pred, it < ctx.num_iters())
    } else {
        let bpc = (hdr + 2) as nat;
        assert(Seq::new(it, |_: int| (bpc, false)).push((bpc, false)) =~= Seq::new(
            it + 1,
            |_: int| (bpc, false),
        ));
        lemma_exec_branch_if(env, pre, t, pcs.loop_exit_pc as nat, it < ctx.num_iters())
    };
    assert(tc_ring_history(ctx, post, g, t));
    lemma_ring_pure(ctx, pre, post, g, g, t);
    lemma_ring_threads(ctx, pre, post, g, g, t);
    lemma_header_local(ctx, pre, post, g, t);
    post
}

/// Preservation of loop header (`loop_hdr_pc .. loop_body_pc`: `Label`, `SetpU32`, `BranchIf`).
pub proof fn lemma_loop_hdr_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_body_pc as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g) && tc_ring_local_inv(ctx, post, g),
{
    let witness = lemma_header_canonical(ctx, pre, g, t);
    assert(post == witness);
}

/// Scratch registers and instruction forms used before the first load.
pub(super) proof fn lemma_pref_addr_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let body_pc = ctx.plan.pcs.loop_body_pc as int;
            let lp = &ctx.plan.lp;
            let regs = &ctx.plan.regs;
            let lsc = lp.lsc@;
            let geo = ctx.geo();
            let lines = ctx.lines();
            let mb_pe = MbarTarget::AddrReg { addr: lsc[1] };
            &&& lsc.len() == 16 && lp.loop_p.id < ctx.p.reg_p_count
            &&& lsc[0].id != lsc[1].id
            &&& tc_address_dst(ctx, lsc[0])
            &&& tc_address_dst(ctx, lsc[1])
            &&& tc_address_dst(ctx, lsc[2])
            &&& tc_address_dst(ctx, lsc[3])
            &&& tc_address_dst(ctx, lsc[4])
            &&& lsc[2].id != lsc[0].id && lsc[2].id != lsc[1].id
            &&& lsc[3].id != lsc[0].id && lsc[3].id != lsc[1].id && lsc[3].id != lsc[2].id
            &&& lsc[4].id != lsc[0].id && lsc[4].id != lsc[1].id && lsc[4].id != lsc[2].id
                && lsc[4].id != lsc[3].id
            &&& slot_bars_at(
                lines,
                body_pc + 3,
                lsc[0],
                lsc[1],
                regs.full_base,
                regs.empty_base,
                regs.p_slot,
            )
            &&& mbar_wait_loop_at(
                lines,
                body_pc + 6,
                mb_pe,
                ParityOperand::Reg { reg: regs.p_par },
                lp.loop_p,
            )
            &&& lines[body_pc + 9] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[2],
                    lhs_r: regs.arena_base,
                    rhs_u32: U32Operand::Imm { val: geo.kv_ring_off },
                },
            })
            &&& lines[body_pc + 10] == (FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: lsc[3],
                    a_r: regs.p_slot,
                    b_u32: U32Operand::Imm { val: geo.slot_stride },
                    c_r: lsc[2],
                },
            })
            &&& lines[body_pc + 11] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[4],
                    lhs_r: lsc[3],
                    rhs_u32: U32Operand::Imm { val: geo.kv_tile_bytes },
                },
            })
        }),
{
    hide(persist_r_ids);
    lemma_ring_pref_plan(ctx);
}

} // verus!
