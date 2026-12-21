//! Pure instruction symbolic transfer specification and `cta_step_single_thread`
//! soundness/existence bridge for single-WG/single-warp prefetched contractions.
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Whether `inst` takes the standard `spec_step` branch of `cta_step_single_thread`
/// without reading/writing global memory or touching async/sync CTA state.
pub open spec fn pf_is_pure_spec_inst(inst: KernelInst) -> bool {
    match inst {
        KernelInst::ReadSpecial { .. }
        | KernelInst::MovU32 { .. }
        | KernelInst::MovF32 { .. }
        | KernelInst::AddU32 { .. }
        | KernelInst::MulLoU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::ShlB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::XorB32 { .. }
        | KernelInst::SelpU32 { .. }
        | KernelInst::SetpU32 { .. }
        | KernelInst::LoadParamU64 { .. }
        | KernelInst::CvtU64U32 { .. }
        | KernelInst::OrB64Imm { .. }
        | KernelInst::AddU64 { .. }
        | KernelInst::AddU64Imm { .. }
        | KernelInst::MulWideU32 { .. } => true,
        _ => false,
    }
}

/// Soundness of executing one pure instruction `inst` at `(st -> next)`.
pub open spec fn pf_inst_step_ok(
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    ec: PfEvalCtx,
    inst: KernelInst,
    next: PfSymFile,
    th: ThreadState,
    iv: IdealValues,
) -> bool {
    let ac = PfAgreeCtx { l: *l, place, ctx, ec };
    match inst {
        KernelInst::SmemBase { dst_r, region_id } => match placement::general_binding(
            l,
            place,
            region_id,
        ) {
            Some(rg) => dst_r.id < th.r.len() && next.agrees(
                ac,
                spec_with_pc(spec_set_r(th, dst_r.id, rg.base as int), th.pc + 1),
                iv,
            ),
            None => false,
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => (param_id as int) < l.params@.len()
            && (l.params@[param_id as int].kind is TensorMap) && ctx.params_u64.dom().contains(
            param_id,
        ) && dst_rd.id < th.rd.len() && next.agrees(
            ac,
            spec_with_pc(spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int), th.pc + 1),
            iv,
        ),
        _ => pf_is_pure_spec_inst(inst) && match spec_exec_inst(inst, ctx, th) {
            Ok(th2) => match ideal_transfer(inst, th, iv) {
                Some(iv2) => th2.mem == th.mem && th2.pc == th.pc && iv2.words == iv.words
                    && next.agrees(ac, spec_with_pc(th2, th.pc + 1), iv2),
                None => false,
            },
            Err(_) => false,
        },
    }
}

/// Opaque soundness certificate for one pure `FlatPtxLine` (`Label` or pure `Inst`).
#[verifier::opaque]
pub open spec fn pf_pure_line_ok(
    l: &CoreLaunch,
    env: PfSymEnv,
    line: FlatPtxLine,
    st: PfSymFile,
    next: PfSymFile,
) -> bool {
    &&& next.r@.len() == st.r@.len() && next.rd@.len() == st.rd@.len()
    &&& next.p@.len() == st.p@.len() && next.f@.len() == st.f@.len()
    &&& match line {
        FlatPtxLine::Label { .. } => pf_sym_subsumes(st, next),
        FlatPtxLine::Inst { inst } => (inst is SmemBase || inst is LoadParamTensorMap
            || pf_is_pure_spec_inst(inst)) && forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) ==> pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv),
        _ => false,
    }
}

/// Bundled context for `lemma_pf_pure_cta_step`.
pub ghost struct PfPureStepCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub env: PfSymEnv,
    pub t: int,
    pub ec: PfEvalCtx,
}

/// Unified extraction AND existence for any `pf_pure_line_ok` step in `cta_step_single_thread`.
pub proof fn lemma_pf_pure_cta_step(
    sc: PfPureStepCtx,
    pre: CtaState,
    st: PfSymFile,
    next: PfSymFile,
) -> (post: CtaState)
    requires
        0 <= sc.t < sc.contexts.len(),
        cta_state_shapes(pre, sc.contexts.len()),
        pre.threads[sc.t].pc < sc.lines.len(),
        sc.env.valid_at(&sc.s, &sc.l, &sc.inp, sc.place, sc.contexts[sc.t], sc.ec),
        st.agrees(
            PfAgreeCtx { l: sc.l, place: sc.place, ctx: sc.contexts[sc.t], ec: sc.ec },
            pre.threads[sc.t],
            IdealValues { regs: pre.ideal_regs[sc.t], words: pre.global_ideal },
        ),
        pf_pure_line_ok(&sc.l, sc.env, sc.lines[pre.threads[sc.t].pc as int], st, next),
        match sc.lines[pre.threads[sc.t].pc as int] {
            FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(pre.pending_wgmmas, sc.t, inst),
            _ => true,
        },
    ensures
        cta_state_shapes(post, sc.contexts.len()),
        cta_step_single_thread(
            &sc.s,
            &sc.l,
            &sc.inp,
            sc.place,
            sc.lines,
            sc.contexts,
            pre,
            post,
            sc.t,
        ),
        cta_step(&sc.s, &sc.l, &sc.inp, sc.svc, sc.c, sc.place, sc.lines, sc.contexts, pre, post),
        forall|p2: CtaState|
            cta_step_single_thread(
                &sc.s,
                &sc.l,
                &sc.inp,
                sc.place,
                sc.lines,
                sc.contexts,
                pre,
                p2,
                sc.t,
            ) ==> p2 == post,
        next.agrees(
            PfAgreeCtx { l: sc.l, place: sc.place, ctx: sc.contexts[sc.t], ec: sc.ec },
            post.threads[sc.t],
            IdealValues { regs: post.ideal_regs[sc.t], words: post.global_ideal },
        ),
        post.threads[sc.t].pc == pre.threads[sc.t].pc + 1,
        post.threads[sc.t].mem == pre.threads[sc.t].mem,
        forall|u: int|
            0 <= u < sc.contexts.len() && u != sc.t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u],
        forall|rid: u32, h: int|
            (match sc.lines[pre.threads[sc.t].pc as int] {
                FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                _ => true,
            }) ==> post.packed_regs[sc.t].get((rid, h)) == pre.packed_regs[sc.t].get((rid, h)),
        forall|rid: u32|
            (match sc.lines[pre.threads[sc.t].pc as int] {
                FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                _ => true,
            }) ==> spec_current_r(post.threads[sc.t], Reg32 { id: rid }) == spec_current_r(
                pre.threads[sc.t],
                Reg32 { id: rid },
            ),
        (match sc.lines[pre.threads[sc.t].pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
            _ => true,
        }) ==> (post.threads[sc.t].f == pre.threads[sc.t].f && post.ideal_regs[sc.t]
            == pre.ideal_regs[sc.t] && post.wgmma_unfenced_f == pre.wgmma_unfenced_f),
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.next_wgmma_group
            == pre.next_wgmma_group && post.wg_reg_cap == pre.wg_reg_cap && post.wgmma_ordinal
            == pre.wgmma_ordinal && post.mma_ordinal == pre.mma_ordinal,
        post.events == pre.events && post.global_ideal == pre.global_ideal && post.smem == pre.smem
            && post.smem_ideal == pre.smem_ideal && post.smem_last_write == pre.smem_last_write
            && post.smem_last_reads == pre.smem_last_reads && post.smem_tma_sync
            == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired && post.barriers
            == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma && post.consumer_cursor
            == pre.consumer_cursor && post.pending_loads == pre.pending_loads && post.pending_stores
            == pre.pending_stores && post.pending_wgmmas == pre.pending_wgmmas && post.bar_epoch
            == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.next_bulk_group == pre.next_bulk_group,
{
    reveal(pf_pure_line_ok);
    reveal(cta_step_single_thread);
    reveal(cta_step);
    let th = pre.threads[sc.t];
    let ctx = sc.contexts[sc.t];
    let iv = IdealValues { regs: pre.ideal_regs[sc.t], words: pre.global_ideal };
    let ac = PfAgreeCtx { l: sc.l, place: sc.place, ctx, ec: sc.ec };
    assert(pre.events.update(sc.t, pre.events[sc.t]) =~= pre.events);
    assert(pre.ideal_regs.update(sc.t, pre.ideal_regs[sc.t]) =~= pre.ideal_regs);
    let post = match sc.lines[th.pc as int] {
        FlatPtxLine::Label { .. } => {
            lemma_pf_agrees_frame_misc(st, ac, th, spec_with_pc(th, th.pc + 1), iv, iv);
            lemma_pf_agrees_subsumes(st, next, ac, spec_with_pc(th, th.pc + 1), iv);
            CtaState { threads: pre.threads.update(sc.t, spec_with_pc(th, th.pc + 1)), ..pre }
        },
        FlatPtxLine::Inst { inst } => {
            assert(pf_inst_step_ok(&sc.l, sc.place, ctx, sc.ec, inst, next, th, iv));
            match inst {
                KernelInst::SmemBase { dst_r, region_id } => {
                    let rg = placement::general_binding(&sc.l, sc.place, region_id)->Some_0;
                    CtaState {
                        threads: pre.threads.update(
                            sc.t,
                            spec_with_pc(spec_set_r(th, dst_r.id, rg.base as int), th.pc + 1),
                        ),
                        packed_regs: pre.packed_regs.update(
                            sc.t,
                            clear_packed_reg(pre.packed_regs[sc.t], dst_r.id),
                        ),
                        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, sc.t, inst),
                        ..pre
                    }
                },
                KernelInst::LoadParamTensorMap { dst_rd, param_id } => CtaState {
                    threads: pre.threads.update(
                        sc.t,
                        spec_with_pc(
                            spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                            th.pc + 1,
                        ),
                    ),
                    ..pre
                },
                _ => {
                    let th2 = spec_exec_inst(inst, ctx, th)->Ok_0;
                    let iv2 = ideal_transfer(inst, th, iv)->Some_0;
                    assert(spec_step_mem_event(sc.lines, ctx, th, pre.events[sc.t].len()) is None);
                    if !(inst is MovF32) && 0 <= sc.t / 128 < pre.wgmma_unfenced_f.len() {
                        let wg = sc.t / 128;
                        assert(pre.wgmma_unfenced_f[wg].union(
                            all_u32_set().filter(|id: u32| inst_touches_f(inst, id)),
                        ) =~= pre.wgmma_unfenced_f[wg]);
                        assert(mark_unfenced_f(pre.wgmma_unfenced_f, sc.t, inst)
                            =~= pre.wgmma_unfenced_f);
                    }
                    let next_packed = match inst_dst_r(inst) {
                        Some(id) => pre.packed_regs.update(
                            sc.t,
                            clear_packed_reg(pre.packed_regs[sc.t], id),
                        ),
                        None => pre.packed_regs,
                    };
                    CtaState {
                        threads: pre.threads.update(sc.t, spec_with_pc(th2, th.pc + 1)),
                        ideal_regs: pre.ideal_regs.update(sc.t, iv2.regs),
                        packed_regs: next_packed,
                        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, sc.t, inst),
                        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, sc.t, inst),
                        ..pre
                    }
                },
            }
        },
        _ => pre,
    };
    assert(cta_state_shapes(post, sc.contexts.len()));
    assert(cta_step_single_thread(
        &sc.s,
        &sc.l,
        &sc.inp,
        sc.place,
        sc.lines,
        sc.contexts,
        pre,
        post,
        sc.t,
    ));
    post
}

/// Symbolic register files on either side of a pure instruction.
pub ghost struct PfSymPair {
    pub st: PfSymFile,
    pub next: PfSymFile,
}

/// Any non-`MovF32` pure instruction is WGMMA register-hazard free when all pending WGMMAs are SS (`a_reg_ids == empty`).
pub proof fn lemma_pf_pure_no_mov_f32_hazard(
    l: &CoreLaunch,
    env: PfSymEnv,
    line: FlatPtxLine,
    pair: PfSymPair,
    pending: Seq<PendingWgmma>,
    t: int,
)
    requires
        pf_pure_line_ok(l, env, line, pair.st, pair.next),
        match line {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
            _ => true,
        },
        forall|i: int|
            0 <= i < pending.len() ==> (#[trigger] pending[i]).a_reg_ids == Set::<u32>::empty(),
    ensures
        match line {
            FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(pending, t, inst),
            _ => true,
        },
{
    reveal(pf_pure_line_ok);
    if let FlatPtxLine::Inst { inst } = line {
        assert forall|id: u32| !inst_touches_f(inst, id) by {}
    }
}

/// No `pf_pure_line_ok` line is a collective instruction in any sync scope.
pub proof fn lemma_pf_pure_not_collective(
    l: &CoreLaunch,
    env: PfSymEnv,
    line: FlatPtxLine,
    st: PfSymFile,
    next: PfSymFile,
)
    requires
        pf_pure_line_ok(l, env, line, st, next),
    ensures
        !line_in_scope(line, CollectiveScope::Block),
        !line_in_scope(line, CollectiveScope::Warp),
        !line_in_scope(line, CollectiveScope::Warpgroup),
{
    reveal(pf_pure_line_ok);
}

} // verus!
