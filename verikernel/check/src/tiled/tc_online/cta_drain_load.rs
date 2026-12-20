//! Existence of the leader's initial address, load and byte-credit steps.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_exec_int::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_load::*;
use super::cta_prologue_prefetch::*;
use super::cta_prologue_slot::*;
use super::cta_prologue_wait::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_q::*;
use super::cta_tma_q_tx::*;
use super::cta_tma_tiles::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_tc_load_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        ctx.pm.load_if_pc < st.threads[0].pc <= ctx.pm.q_load_end_pc,
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        post.threads[0].pc == st.threads[0].pc + 1,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prefetch_layout(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_cta_ctx_coords(ctx);
    reveal(tc_inv_shapes);
    lemma_load_leader_regs(ctx, st, g);
    lemma_issue_thread(ctx, st, g);
    lemma_tc_idle_group(ctx, st, g, 0);
    let env = tc_step_env(ctx);
    let pc = st.threads[0].pc as int;
    if tc_q_address_step(ctx, pc) {
        lemma_q_address_plan(ctx, st.threads[0]);
        let (dst, val) = tc_q_address(ctx, pc);
        lemma_exec_u32_alu(env, st, 0, dst, val % 4294967296)
    } else {
        lemma_q_bar_span(ctx);
        lemma_qbar_binding(ctx);
        reveal(tc_prologue_scratch_inv);
        let geo = ctx.geo();
        if pc + 1 == ctx.pm.q_load_end_pc {
            lemma_q_arrival_plan(ctx);
            assert(g.q_phase == (TcQPhase::Filling {
                issued: (geo.n_wgs * geo.d_halves) as nat,
                expect_done: false,
            }));
            lemma_q_expect_tx_ready(ctx, st, g);
            assert(st.barriers[ctx.q_bar_addr()].generation == 0) by {
                reveal(tc_inv_barriers);
            }
            lemma_exec_mbar_expect_tx(env, st, 0, ctx.q_bar_addr(), geo.q_bytes)
        } else {
            let (w, dh) = lemma_q_issue_plan(ctx, pc);
            let ld = lemma_q_tma_load_ready(ctx, st, g, w, dh);
            lemma_coordinate_limits(ctx);
            let inst = ctx.lines()[pc]->Inst_inst;
            lemma_coord_reads(st.threads[0], inst->TmaLoadG2S_coords@, ld.coords);
            let dst = inst->TmaLoadG2S_dst_smem;
            if w == 0 && dh == 0 {
                assert(dst == ctx.plan.regs.arena_base);
            } else {
                assert(dst == ctx.pm.q_dst_r);
                if w == 0 {
                    assert(dh == 1 && geo.d_halves == 2);
                } else if dh == 0 {
                    assert(w == 1 && geo.n_wgs == 2);
                } else {
                    assert(w == 1 && dh == 1 && geo.d_halves == 2);
                }
            }
            assert(spec_current_r(st.threads[0], dst) == Ok(ld.smem_addr));
            lemma_exec_tma_load_g2s(env, st, 0, ld)
        }
    }
}

} // verus!
