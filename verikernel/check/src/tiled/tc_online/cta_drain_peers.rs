//! Register and barrier effects on lanes outside the executing warp or warpgroup.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_drain_step::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_ring_frame::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_vt_rows::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_peer_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    r: (int, int),
) -> bool {
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() && !(r.0 <= u < r.0 + r.1) ==> {
            &&& (#[trigger] post.threads[u]) == pre.threads[u]
            &&& post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u]
        })
    &&& post.barriers == pre.barriers && post.barrier_phase_vclock == pre.barrier_phase_vclock
    &&& (r.0 > 0 ==> post.vclock[0] == pre.vclock[0] && post.tma_acquired[0] == pre.tma_acquired[0])
}

proof fn lemma_retire_other(p: Seq<PendingWgmma>, w: int, c: nat, x: Seq<Map<u32, Cut>>)
    ensures
        wgmma_retire_ideals(p, w, c, x).len() == x.len(),
        forall|u: int|
            0 <= u < x.len() && !(128 * w <= u < 128 * w + 128) ==> (#[trigger] wgmma_retire_ideals(
                p,
                w,
                c,
                x,
            )[u]) == x[u],
    decreases p.len(),
{
    if p.len() > 0 {
        lemma_retire_other(p.drop_last(), w, c, x);
    }
}

pub proof fn lemma_group_peers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, pc: nat)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        tc_group_step(ctx, pre, post, w, pc),
    ensures
        tc_peer_frame(ctx, pre, post, (128 * w, 128)),
{
    lemma_prologue_geo_facts(ctx);
    lemma_wg_step_pc_frame(hopper_wg_env(ctx), pre, post, w, pc);
    reveal(cta_step_warpgroup);
    if let FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } =
        ctx.lines()[pc as int] {
        let c = if pre.next_wgmma_group[w] > max_pending as nat {
            (pre.next_wgmma_group[w] - max_pending as nat) as nat
        } else {
            0nat
        };
        lemma_retire_other(pre.pending_wgmmas, w, c, pre.ideal_regs);
    }
}

#[verifier::rlimit(35)]
pub proof fn lemma_warp_peers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, pc: nat)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
    ensures
        tc_peer_frame(ctx, pre, post, (32 * w, 32)),
{
    lemma_prologue_geo_facts(ctx);
    assert(post.barriers == pre.barriers && post.barrier_phase_vclock == pre.barrier_phase_vclock)
        by {
        reveal(cta_step_warp);
    }
    if w > 0 {
        assert(post.vclock[0] == pre.vclock[0] && post.tma_acquired[0] == pre.tma_acquired[0]) by {
            reveal(cta_step_warp);
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() && !(32 * w <= u < 32 * w + 32) implies {
        &&& (#[trigger] post.threads[u]) == pre.threads[u]
        &&& post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u]
    } by {
        reveal(cta_step_warp);
    }
}

/// A successful wait may mark an existing phase observed. Arrivals record
/// clocks for the current generation, never the preceding one.
#[verifier::rlimit(30)]
proof fn lemma_prior_phase(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int, a: int)
    requires
        0 <= t < ctx.members().len(),
        tc_step_env(ctx).step_single(pre, post, t),
        pre.barriers.dom().contains(a),
        pre.barriers[a].generation > 0,
        post.barriers.dom().contains(a),
        pre.barriers[a].generation == post.barriers[a].generation,
    ensures
        pre.barriers[a].observed ==> post.barriers[a].observed,
        post.barrier_phase_vclock.get((a, (pre.barriers[a].generation - 1) as nat))
            == pre.barrier_phase_vclock.get((a, (pre.barriers[a].generation - 1) as nat)),
{
    reveal(cta_step_single_thread);
}

pub proof fn lemma_empty_peers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_cta_inv(ctx, post, h),
        0 < t < ctx.n_threads(),
        tc_step_env(ctx).step_single(pre, post, t),
        g.slots == h.slots,
    ensures
        forall|s: nat| s < ctx.geo().stages ==> #[trigger] tc_empty_frame(ctx, pre, post, g, s),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_barriers);
    assert(post.tma_acquired[0] == pre.tma_acquired[0] && post.vclock[0] == pre.vclock[0]) by {
        reveal(cta_step_single_thread);
    }
    assert forall|s: nat| s < ctx.geo().stages implies #[trigger] tc_empty_frame(
        ctx,
        pre,
        post,
        g,
        s,
    ) by {
        if g.slots[s as int] is Empty && g.slots[s as int]->Empty_ep > 0 {
            assert(tc_bar_slot_ok(ctx, pre, g, s));
            assert(tc_bar_slot_ok(ctx, post, h, s));
            lemma_prior_phase(ctx, pre, post, t, ctx.empty_bar_addr(s));
        }
    }
}

} // verus!
