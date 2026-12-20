//! Preserve the ownership and lifetime of unpublished shared writes.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_drain_owner::*;
use super::cta_drain_phase::*;
use super::cta_drain_safe::*;
use super::cta_drain_step::*;
use super::cta_epi::*;
use super::cta_epi_bar::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_read::*;
use super::cta_epi_retire::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_sym_aux::*;
use super::cta_wgmma::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_rows::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::plan_wgmma_vt::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_unpub_single(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        0 <= t < ctx.n_threads(),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_unpub_ok(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc;
    if tc_vt_writer_pc(ctx, pc) {
        lemma_tc_writer_scope(ctx, pc);
        assert(!line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp)) by {
            reveal(cta_step_single_thread);
        }
        if pc == ctx.plan.lp.vt_fence_pc {
            lemma_extract_vt_valid(ctx);
            reveal(wgmma_vt_block_valid);
            assert(ctx.lines()[pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            }));
            assert(post.smem_unpublished_generic == spec_fence_next_unpub(pre, t)) by {
                reveal(cta_step_single_thread);
            }
        } else {
            let next = lemma_hopper_vt_alu_step(ctx, pre, g, t);
            assert(hopper_step_env(ctx).step_single(pre, post, t));
            assert(next == post);
            assert(post.threads[t].pc == pc + 1);
        }
    }
    reveal(tc_inv_smem);
    reveal(spec_fence_next_unpub);
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        &&& 0 <= o < ctx.n_threads()
        &&& tc_vt_writer_pc(ctx, post.threads[o].pc)
    } by {
        let o = post.smem_unpublished_generic[a] as int;
        assert(pre.smem_unpublished_generic.get(a) == Some(o as nat)) by {
            reveal(cta_step_single_thread);
        }
        assert(pre.smem_unpublished_generic.dom().contains(a));
        assert(tc_vt_writer_pc(ctx, pre.threads[o].pc));
        if t == o {
            assert(spec_smem_write_observed(pre, o, a));
        } else {
            assert(post.threads[o] == pre.threads[o]) by {
                reveal(cta_step_single_thread);
            }
        }
    }
}

proof fn lemma_unpub_warp(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    pc: nat,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        !(g.q_phase is ReusedForO),
        cta_state_shapes(post, ctx.members().len()),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
    ensures
        tc_unpub_ok(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_warp_scope(ctx, pre, post, w, pc);
    assert(pre.threads[32 * w + 0].pc == pc);
    lemma_mixed_pc(ctx, pre, g, 32 * w);
    lemma_tc_warp_owners(ctx, pre, post, w, pc);
    lemma_tc_warp_access(ctx, pc);
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        &&& 0 <= o < ctx.n_threads()
        &&& tc_vt_writer_pc(ctx, post.threads[o].pc)
    } by {
        let o = post.smem_unpublished_generic[a] as int;
        if pre.smem_unpublished_generic.get(a) == post.smem_unpublished_generic.get(a) {
            assert(pre.smem_unpublished_generic.dom().contains(a));
            assert(tc_vt_writer_pc(ctx, pre.threads[o].pc));
        }
        if 32 * w <= o < 32 * w + 32 {
            assert(pre.threads[32 * w + (o - 32 * w)].pc == pc);
            assert(tc_vt_writer_pc(ctx, pc));
        } else {
            assert(post.threads[o] == pre.threads[o]);
        }
    }
}

proof fn lemma_unpub_group(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    pc: nat,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        tc_group_step(ctx, pre, post, w, pc),
    ensures
        tc_unpub_ok(ctx, post, g),
{
    lemma_tc_group_scope(ctx, pre, post, w, pc);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    lemma_wg_step_pc_frame(hopper_wg_env(ctx), pre, post, w, pc);
    assert(post.smem_unpublished_generic == pre.smem_unpublished_generic) by {
        reveal(cta_step_warpgroup);
    }
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        &&& 0 <= o < ctx.n_threads()
        &&& tc_vt_writer_pc(ctx, post.threads[o].pc)
    } by {
        let o = pre.smem_unpublished_generic[a] as int;
        assert(tc_vt_writer_pc(ctx, pre.threads[o].pc));
        if 128 * w <= o < 128 * w + 128 {
            assert(pre.threads[128 * w + (o - 128 * w)].pc == pc);
            lemma_tc_writer_scope(ctx, pc);
        }
        assert(post.threads[o] == pre.threads[o]) by {
            reveal(cta_step_warpgroup);
        }
    }
}

proof fn lemma_unpub_block(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, pc: nat)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        cta_step_block(ctx, pre, post, pc),
    ensures
        tc_unpub_ok(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    assert forall|a: int| !#[trigger] pre.smem_unpublished_generic.dom().contains(a) by {
        if pre.smem_unpublished_generic.dom().contains(a) {
            let o = pre.smem_unpublished_generic[a] as int;
            assert(pre.threads[o].pc == pc);
            lemma_tc_writer_scope(ctx, pc);
        }
    }
}

proof fn lemma_unpub_service(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, i: int)
    requires
        tc_unpub_ok(ctx, pre, g),
        tc_service_step(ctx, pre, post, i),
    ensures
        tc_unpub_ok(ctx, post, g),
{
    reveal(cta_step_tma_service);
    assert forall|a: int| #[trigger]
        post.smem_unpublished_generic.dom().contains(a) implies pre.smem_unpublished_generic.get(a)
        == post.smem_unpublished_generic.get(a) by {}
}

pub proof fn lemma_tc_full_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        tc_step(ctx, pre, post),
        tc_cluster_inv(ctx, post, h),
    ensures
        tc_full_cta_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_tc_phase_step(ctx, pre, post);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_phase_clock_step(ctx, pre, post);
    }
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_epi_local_inv);
        lemma_epi_layout(ctx);
    }
    lemma_tc_step_cases(ctx, pre, post);
    assert forall|t: int|
        0 <= t < ctx.members().len() && #[trigger] tc_step_env(ctx).step_single(
            pre,
            post,
            t,
        ) implies tc_unpub_ok(ctx, post, g) by {
        lemma_unpub_single(ctx, pre, post, g, t);
    }
    assert forall|pc: nat| #[trigger] cta_step_block(ctx, pre, post, pc) implies tc_unpub_ok(
        ctx,
        post,
        g,
    ) by {
        lemma_unpub_block(ctx, pre, post, g, pc);
    }
    assert forall|i: int| #[trigger] tc_service_step(ctx, pre, post, i) implies tc_unpub_ok(
        ctx,
        post,
        g,
    ) by {
        lemma_unpub_service(ctx, pre, post, g, i);
    }
    assert forall|i: int| #[trigger] epi_read_step(ctx, pre, post, i) implies tc_unpub_ok(
        ctx,
        post,
        g,
    ) by {
        reveal(cta_step_tma_store_read);
    }
    assert forall|i: int| #[trigger] epi_retire_step(ctx, pre, post, i) implies tc_unpub_ok(
        ctx,
        post,
        g,
    ) by {
        reveal(cta_step_tma_retire);
    }
    assert forall|w: int, pc: nat| #[trigger]
        hopper_vt_env(ctx).step_warp(pre, post, w, pc) implies tc_unpub_ok(ctx, post, g) by {
        lemma_unpub_warp(ctx, pre, post, g, w, pc);
    }
    assert forall|w: int, pc: nat| #[trigger]
        tc_group_step(ctx, pre, post, w, pc) implies tc_unpub_ok(ctx, post, g) by {
        lemma_unpub_group(ctx, pre, post, g, w, pc);
    }
    assert(tc_unpub_ok(ctx, post, g));
}

} // verus!
