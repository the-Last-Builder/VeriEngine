//! Isolated wrapper executing one `pure_line_at` step on a CTA thread.
//! Kept in its own module so `pure_step_valid`'s quantifier axioms do not
//! pollute SMT contexts in `plan`, `cta_common`, or `cta_inv`.
use super::plan::*;
use super::sym_step::*;
use super::sym_val::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::ThreadContext;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::OpSpec;
use verimath_model::opspec::semantics::InputState;
use vstd::prelude::*;

verus! {

/// Execute one `pure_line_at` step on CTA thread `t` without exposing `pure_step_valid` to callers.
pub proof fn lemma_pure_line_cta(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    t: int,
    env: SymEnv,
    ec: SymEvalCtx,
    pre_sym: SymRegFile,
    post_sym: SymRegFile,
    allow_mul: bool,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, contexts.len()),
        0 <= t < contexts.len(),
        pre.threads[t].pc < lines.len(),
        pure_line_at(l, env, lines[pre.threads[t].pc as int], pre_sym, post_sym, allow_mul),
        env.valid_at(s, l, inp, place, contexts[t], ec),
        pre_sym.agrees(
            s,
            l,
            inp,
            place,
            contexts[t],
            ec,
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
        ),
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, lines[pre.threads[t].pc as int]->Inst_inst),
        (ec.acc_words.len() as int) * (env.num_threads as int) == (env.tile_m as int) * (
            env.tile_n as int
        ),
        ec.acc_ideals.len() == ec.acc_words.len(),
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, t) ==> p2 == post,
        cta_state_shapes(post, contexts.len()),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].mem == pre.threads[t].mem,
        post.threads[t].r.len() == pre.threads[t].r.len(),
        post.threads[t].rd.len() == pre.threads[t].rd.len(),
        post.threads[t].p.len() == pre.threads[t].p.len(),
        post.threads[t].f.len() == pre.threads[t].f.len(),
        post.threads[t].h.len() == pre.threads[t].h.len(),
        post_sym.agrees(
            s,
            l,
            inp,
            place,
            contexts[t],
            ec,
            post.threads[t],
            IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
        ),
        forall|u: int|
            0 <= u < contexts.len() && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u],
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.vclock == pre.vclock,
        post.tma_acquired == pre.tma_acquired,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        post.wgmma_seen_fence == pre.wgmma_seen_fence,
        post.wgmma_unfenced_f == mark_unfenced_f(
            pre.wgmma_unfenced_f,
            t,
            lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        post.wgmma_unfenced_r == mark_unfenced_r(
            pre.wgmma_unfenced_r,
            t,
            lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        forall|rid: u32|
            (rid as int) < pre.threads[t].r.len() && inst_dst_r(
                lines[pre.threads[t].pc as int]->Inst_inst,
            ) != Some(rid) ==> post.threads[t].r[rid as int] == pre.threads[t].r[rid as int],
        forall|rid: u32, half: int|
            inst_dst_r(lines[pre.threads[t].pc as int]->Inst_inst) != Some(rid)
                ==> #[trigger] post.packed_regs[t].get((rid, half)) == pre.packed_regs[t].get((
                rid,
                half,
            )),
        post.mma_ordinal == pre.mma_ordinal && post.wgmma_ordinal == pre.wgmma_ordinal,
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
{
    let mid = lemma_pure_line_at_elim(
        l,
        env,
        lines[pre.threads[t].pc as int],
        pre_sym,
        post_sym,
        allow_mul,
    );
    let inst = lines[pre.threads[t].pc as int]->Inst_inst;
    let post = lemma_pure_step_cta(
        s,
        l,
        inp,
        place,
        lines,
        contexts,
        pre,
        t,
        env,
        ec,
        pre_sym,
        inst,
        mid,
    );
    lemma_sym_subsumes_agrees(
        mid,
        post_sym,
        s,
        l,
        inp,
        place,
        contexts[t],
        ec,
        post.threads[t],
        IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
    );
    post
}

/// A pure line with `allow_mul == false` that is not `MovF32` never touches any `%f` register.
pub proof fn lemma_pure_line_no_touch_f(
    l: &CoreLaunch,
    env: SymEnv,
    line: FlatPtxLine,
    pre_sym: SymRegFile,
    post_sym: SymRegFile,
)
    requires
        pure_line_at(l, env, line, pre_sym, post_sym, false),
        !line_is_mov_f32(line),
    ensures
        line is Inst,
        forall|id: u32| !#[trigger] inst_touches_f(line->Inst_inst, id),
{
    let _ = lemma_pure_line_at_elim(l, env, line, pre_sym, post_sym, false);
}

} // verus!
