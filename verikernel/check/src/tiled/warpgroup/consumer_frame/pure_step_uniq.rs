//! Deterministic uniqueness & register/ideal/packed frame lemmas for pure
//! `wg_step_sym_inst` and control-flow (`Label`, `Branch`, `BranchIf`) single-thread steps.
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::WgLayout;
use crate::model_proofs::operational_step::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Whether `inst` is a deterministic pure ALU/param/smem-base instruction (handled by `wg_step_sym_inst`).
pub open spec fn is_wg_pure_inst(inst: KernelInst) -> bool {
    match inst {
        KernelInst::SmemBase { .. }
        | KernelInst::LoadParamTensorMap { .. }
        | KernelInst::LoadParamU64 { .. }
        | KernelInst::ReadSpecial { .. }
        | KernelInst::MovU32 { .. }
        | KernelInst::MovF32 { .. }
        | KernelInst::SetpU32 { .. }
        | KernelInst::AddU32 { .. }
        | KernelInst::SubU32 { .. }
        | KernelInst::MulLoU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::ShlB32 { .. }
        | KernelInst::XorB32 { .. }
        | KernelInst::SelpU32 { .. }
        | KernelInst::CvtU64U32 { .. }
        | KernelInst::OrB64Imm { .. }
        | KernelInst::AddU64Imm { .. }
        | KernelInst::MulWideU32 { .. }
        | KernelInst::AddU64 { .. } => true,
        _ => false,
    }
}

/// Pure symbolic step fact (zero `CtaState`): `wg_step_sym_inst` implies `is_wg_pure_inst`
/// and never writes `WgSymU32::PackedBf16`.
proof fn lemma_wg_pure_sym_props(
    lay: WgLayout,
    epi_off: u32,
    c_param_id: Option<u32>,
    pre_sym: WgSymFile,
    inst: KernelInst,
    post_sym: WgSymFile,
)
    requires
        wg_step_sym_inst(lay, epi_off, c_param_id, pre_sym, inst, post_sym),
    ensures
        is_wg_pure_inst(inst),
        match inst {
            KernelInst::MovF32 { src_f32, .. } => src_f32 == (F32Operand::Bits { bits: 0 }),
            _ => true,
        },
        post_sym.r.len() == pre_sym.r.len(),
        match inst_dst_r(inst) {
            Some(did) => (did as int) < post_sym.r.len() && !(post_sym.r[did as int] is PackedBf16),
            None => true,
        },
        forall|rid: int|
            0 <= rid < post_sym.r.len() && Some(#[verifier::truncate] (rid as u32)) != inst_dst_r(inst)
                ==> #[trigger] post_sym.r[rid] == pre_sym.r[rid],
{
    reveal(wg_step_sym_u32_alu);
}

/// Pure single-thread register & ideal frame for `spec_exec_inst` / `ideal_transfer` (zero `CtaState`).
proof fn lemma_wg_pure_exec_regs(
    inst: KernelInst,
    ctx: ThreadContext,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        is_wg_pure_inst(inst),
        !(inst is SmemBase || inst is LoadParamTensorMap),
        match inst {
            KernelInst::MovF32 { dst_f, src_f32 } =>
                src_f32 == (F32Operand::Bits { bits: 0 }) && (dst_f.id as int) < th.f.len(),
            _ => true,
        },
        spec_exec_inst(inst, ctx, th) is Ok,
        ideal_transfer(inst, th, iv) is Some,
    ensures
        ({
            let next_th = spec_exec_inst(inst, ctx, th)->Ok_0;
            let next_iv = ideal_transfer(inst, th, iv)->Some_0;
            match inst {
                KernelInst::MovF32 { dst_f, .. } => {
                    &&& next_th.f == th.f.update(dst_f.id as int, Some(0))
                    &&& next_iv.regs == iv.regs.remove(dst_f.id)
                },
                _ => {
                    &&& next_th.f == th.f
                    &&& next_iv.regs == iv.regs
                    &&& next_th.r.len() == th.r.len()
                    &&& (forall|rid: int|
                        0 <= rid < th.r.len() && Some(#[verifier::truncate] (rid as u32)) != inst_dst_r(inst)
                            ==> #[trigger] next_th.r[rid] == th.r[rid])
                },
            }
        }),
{
    match inst {
        KernelInst::MovF32 { dst_f, .. } => {
            assert(ideal_transfer(inst, th, iv) == Some(write_ideal_reg(iv, dst_f, None)));
        },
        KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::MovU32 { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. }
        | KernelInst::SelpU32 { dst_r, .. } => {
            assert(inst_dst_r(inst) == Some(dst_r.id));
        },
        _ => {
            assert(inst_dst_r(inst) is None);
        },
    }
}

/// Pure `cta_step_single_thread` determinism + direct field projection (zero `spec_state_well_formed`).
proof fn lemma_wg_pure_cta_only(
    c: WgSymStepCtx,
    pre: CtaState,
    post: CtaState,
    canon: CtaState,
)
    requires
        0 <= c.t < c.contexts.len(),
        c.contexts[c.t] == c.env.ctx,
        cta_state_shapes(pre, c.contexts.len()),
        pre.threads[c.t].pc < c.lines.len(),
        c.lines[pre.threads[c.t].pc as int] is Inst,
        is_wg_pure_inst(c.lines[pre.threads[c.t].pc as int]->Inst_inst),
        cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, post, c.t),
        cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, canon, c.t),
    ensures
        ({
            let n = c.contexts.len();
            let th = pre.threads[c.t];
            let inst = c.lines[th.pc as int]->Inst_inst;
            let iv = IdealValues { regs: pre.ideal_regs[c.t], words: pre.global_ideal };
            &&& post == canon
            &&& cta_state_shapes(post, n)
            &&& (forall|u: int| 0 <= u < n && u != c.t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u]
                && post.packed_regs[u] == pre.packed_regs[u])
            &&& match inst {
                KernelInst::SmemBase { dst_r, region_id } => {
                    &&& placement::general_binding(&c.l, c.place, region_id) is Some
                    &&& post.threads[c.t] == spec_with_pc(
                        spec_set_r(th, dst_r.id, placement::general_binding(&c.l, c.place, region_id)->Some_0.base as int),
                        th.pc + 1,
                    )
                    &&& post.ideal_regs == pre.ideal_regs
                    &&& post.packed_regs[c.t] == clear_packed_reg(pre.packed_regs[c.t], dst_r.id)
                    &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f
                },
                KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
                    &&& c.env.ctx.params_u64.dom().contains(param_id)
                    &&& post.threads[c.t] == spec_with_pc(
                        spec_set_rd(th, dst_rd.id, c.env.ctx.params_u64[param_id] as int),
                        th.pc + 1,
                    )
                    &&& post.ideal_regs == pre.ideal_regs
                    &&& post.packed_regs == pre.packed_regs
                    &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f
                },
                _ => {
                    &&& spec_exec_inst(inst, c.env.ctx, th) is Ok
                    &&& ideal_transfer(inst, th, iv) is Some
                    &&& spec_step(c.lines, c.env.ctx, th) == StepOutcome::Next(post.threads[c.t])
                    &&& post.threads[c.t] == spec_with_pc(spec_exec_inst(inst, c.env.ctx, th)->Ok_0, th.pc + 1)
                    &&& post.ideal_regs[c.t] == ideal_transfer(inst, th, iv)->Some_0.regs
                    &&& post.packed_regs[c.t] == match inst_dst_r(inst) {
                        Some(id) => clear_packed_reg(pre.packed_regs[c.t], id),
                        None => pre.packed_regs[c.t],
                    }
                    &&& (!(inst is MovF32) ==> post.wgmma_unfenced_f == pre.wgmma_unfenced_f)
                    &&& (forall|wg2: int| 0 <= wg2 < pre.wgmma_unfenced_f.len() && wg2 != c.t / 128
                        ==> #[trigger] post.wgmma_unfenced_f[wg2] == pre.wgmma_unfenced_f[wg2])
                },
            }
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[c.t];
    let inst = c.lines[th.pc as int]->Inst_inst;
    if !(inst is SmemBase || inst is LoadParamTensorMap || inst is MovF32) {
        let wg = c.t / 128;
        if 0 <= wg < pre.wgmma_unfenced_f.len() {
            assert(all_u32_set().filter(|id: u32| inst_touches_f(inst, id)) =~= Set::<u32>::empty());
            assert(pre.wgmma_unfenced_f[wg].union(Set::<u32>::empty()) =~= pre.wgmma_unfenced_f[wg]);
            assert(mark_unfenced_f(pre.wgmma_unfenced_f, c.t, inst) =~= pre.wgmma_unfenced_f);
        }
    }
}

/// Uniqueness of `cta_step_single_thread` for any pure `wg_step_sym_inst` instruction,
/// plus exact `f`/`ideal_regs`/`packed_regs`/`cta_threads_well_formed` frame facts.
pub proof fn lemma_wg_pure_step_uniq(
    c: WgSymStepCtx,
    pre: CtaState,
    pre_sym: WgSymFile,
    post_sym: WgSymFile,
    post: CtaState,
)
    requires
        c.wf(pre),
        wg_sym_file_wf(c.env.layout, c.env.epi_off, pre_sym),
        pre_sym.matches_thread(c.env, pre.threads[c.t]),
        pre.threads[c.t].pc < c.lines.len(),
        c.lines[pre.threads[c.t].pc as int] is Inst,
        ({
            let inst = c.lines[pre.threads[c.t].pc as int]->Inst_inst;
            &&& wg_step_sym_inst(c.env.layout, c.env.epi_off, c.c_param_id, pre_sym, inst, post_sym)
            &&& wgmma_reg_hazard_free(pre.pending_wgmmas, c.t, inst)
            &&& (inst is SubU32 ==> !c.env.is_producer)
            &&& (inst is MovF32 ==> match inst {
                KernelInst::MovF32 { dst_f, .. } => (dst_f.id as int) < pre.threads[c.t].f.len(),
                _ => true,
            })
        }),
        cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, post, c.t),
    ensures
        ({
            let n = c.contexts.len();
            let th = pre.threads[c.t];
            let inst = c.lines[th.pc as int]->Inst_inst;
            &&& cta_state_shapes(post, n) && cta_threads_well_formed(post)
            &&& post_sym.matches_thread(c.env, post.threads[c.t])
            &&& post.threads[c.t].pc == th.pc + 1
            &&& post.threads[c.t].mem == th.mem
            &&& post.threads[c.t].r.len() == th.r.len() && post.threads[c.t].rd.len() == th.rd.len()
            &&& post.threads[c.t].f.len() == th.f.len() && post.threads[c.t].h.len() == th.h.len()
            &&& post.threads[c.t].p.len() == th.p.len()
            &&& (forall|u: int| 0 <= u < n && u != c.t ==> post.threads[u] == pre.threads[u])
            &&& (forall|u: int| 0 <= u < n && u != c.t ==> post.ideal_regs[u] == pre.ideal_regs[u]
                && post.packed_regs[u] == pre.packed_regs[u])
            &&& match inst {
                KernelInst::MovF32 { dst_f, .. } => {
                    &&& (dst_f.id as int) < th.f.len()
                    &&& post.threads[c.t].f == th.f.update(dst_f.id as int, Some(0))
                    &&& post.ideal_regs[c.t] == pre.ideal_regs[c.t].remove(dst_f.id)
                    &&& post.packed_regs[c.t] == pre.packed_regs[c.t]
                },
                _ => {
                    &&& post.threads[c.t].f == th.f
                    &&& post.ideal_regs[c.t] == pre.ideal_regs[c.t]
                    &&& (forall|rid: u32, h: int|
                        Some(rid) != inst_dst_r(inst) ==> #[trigger] post.packed_regs[c.t].get((rid, h))
                            == pre.packed_regs[c.t].get((rid, h)))
                    &&& (forall|rid: int|
                        0 <= rid < post_sym.r.len() && Some(#[verifier::truncate] (rid as u32)) != inst_dst_r(inst)
                            ==> #[trigger] post.threads[c.t].r[rid] == th.r[rid]
                                && post_sym.r[rid] == pre_sym.r[rid])
                    &&& match inst_dst_r(inst) {
                        Some(did) => (did as int) < post_sym.r.len() && !(post_sym.r[did as int] is PackedBf16),
                        None => true,
                    }
                },
            }
            &&& post.events == pre.events && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.global_ideal == pre.global_ideal
            &&& (!(inst is MovF32) ==> post.wgmma_unfenced_f == pre.wgmma_unfenced_f)
            &&& (forall|wg2: int| 0 <= wg2 < pre.wgmma_unfenced_f.len() && wg2 != c.t / 128
                ==> #[trigger] post.wgmma_unfenced_f[wg2] == pre.wgmma_unfenced_f[wg2])
        }),
{
    let th = pre.threads[c.t];
    let inst = c.lines[th.pc as int]->Inst_inst;
    lemma_wg_pure_sym_props(c.env.layout, c.env.epi_off, c.c_param_id, pre_sym, inst, post_sym);
    let canon = lemma_wg_pure_step_cta(c, pre, pre_sym, post_sym);
    lemma_wg_pure_cta_only(c, pre, post, canon);
    reveal(WgSymFile::matches_thread);
    assert(spec_state_well_formed(th));
    match inst {
        KernelInst::SmemBase { region_id, .. } => {
            let r = placement::general_binding(&c.l, c.place, region_id)->Some_0;
            assert(0 <= (r.base as int) < 4294967296);
        },
        KernelInst::LoadParamTensorMap { .. } => {},
        _ => {
            let iv = IdealValues { regs: pre.ideal_regs[c.t], words: pre.global_ideal };
            lemma_wg_pure_exec_regs(inst, c.env.ctx, th, iv);
            lemma_step_result_well_formed(c.lines, c.env.ctx, th);
        },
    }
    assert forall|u: int| 0 <= u < c.contexts.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
}

/// Deterministic existence + uniqueness of `cta_step_single_thread` for `Label`, `Branch`,
/// and `BranchIf` (including runtime `WaitReady` predicates where `sym.p[pred]` is `WaitReady`).
pub proof fn lemma_wg_ctrl_step_model(
    c: WgSymStepCtx,
    pre: CtaState,
    sym: WgSymFile,
) -> (post: CtaState)
    requires
        c.wf(pre),
        sym.matches_thread(c.env, pre.threads[c.t]),
        pre.threads[c.t].pc < c.lines.len(),
        match c.lines[pre.threads[c.t].pc as int] {
            FlatPtxLine::Label { .. } => true,
            FlatPtxLine::Branch { target_label } => spec_find_label(c.lines, target_label) is Some,
            FlatPtxLine::BranchIf { pred, target_label, .. } => {
                (pred.id as int) < pre.threads[c.t].p.len()
                    && pre.threads[c.t].p[pred.id as int] is Some
                    && spec_find_label(c.lines, target_label) is Some
            },
            _ => false,
        },
    ensures
        ({
            let n = c.contexts.len();
            let th = pre.threads[c.t];
            let line = c.lines[th.pc as int];
            &&& cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, post, c.t)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(&c.s, &c.l, &c.inp, c.place, c.lines, c.contexts, pre, p2, c.t)
                    ==> p2 == post)
            &&& cta_state_shapes(post, n) && cta_threads_well_formed(post)
            &&& sym.matches_thread(c.env, post.threads[c.t])
            &&& post.threads[c.t].r == th.r && post.threads[c.t].rd == th.rd
            &&& post.threads[c.t].p == th.p && post.threads[c.t].f == th.f
            &&& post.threads[c.t].h == th.h && post.threads[c.t].mem == th.mem
            &&& (forall|u: int| 0 <= u < n && u != c.t ==> post.threads[u] == pre.threads[u])
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.events == pre.events && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
            &&& post.bar_epoch == pre.bar_epoch && post.global_ideal == pre.global_ideal
            &&& match line {
                FlatPtxLine::Label { .. } => {
                    &&& post.threads[c.t].pc == th.pc + 1
                    &&& post.block_branch_history == pre.block_branch_history
                    &&& post.warp_branch_history == pre.warp_branch_history
                    &&& post.wg_branch_history == pre.wg_branch_history
                },
                FlatPtxLine::Branch { target_label } => {
                    &&& post.threads[c.t].pc == spec_find_label(c.lines, target_label)->Some_0
                    &&& post.block_branch_history == pre.block_branch_history
                    &&& post.warp_branch_history == pre.warp_branch_history
                    &&& post.wg_branch_history == pre.wg_branch_history
                },
                FlatPtxLine::BranchIf { pred, negated, target_label } => {
                    let pval = th.p[pred.id as int]->Some_0;
                    let taken = if negated { !pval } else { pval };
                    &&& post.threads[c.t].pc == (if taken {
                        spec_find_label(c.lines, target_label)->Some_0
                    } else {
                        th.pc + 1
                    })
                    &&& post.block_branch_history == record_branch_history(c.lines, pre.block_branch_history, c.t, th.pc, taken, CollectiveScope::Block)
                    &&& post.warp_branch_history == record_branch_history(c.lines, pre.warp_branch_history, c.t, th.pc, taken, CollectiveScope::Warp)
                    &&& post.wg_branch_history == record_branch_history(c.lines, pre.wg_branch_history, c.t, th.pc, taken, CollectiveScope::Warpgroup)
                },
                _ => false,
            }
        }),
{
    reveal(cta_step_single_thread);
    reveal(WgSymFile::matches_thread);
    let th = pre.threads[c.t];
    let line = c.lines[th.pc as int];
    let (next_th, nb, nw, nwg) = match line {
        FlatPtxLine::Label { .. } => (
            spec_with_pc(th, th.pc + 1),
            pre.block_branch_history,
            pre.warp_branch_history,
            pre.wg_branch_history,
        ),
        FlatPtxLine::Branch { target_label } => (
            spec_with_pc(th, spec_find_label(c.lines, target_label)->Some_0),
            pre.block_branch_history,
            pre.warp_branch_history,
            pre.wg_branch_history,
        ),
        FlatPtxLine::BranchIf { pred, negated, target_label } => {
            let pval = th.p[pred.id as int]->Some_0;
            let taken = if negated { !pval } else { pval };
            (
                spec_with_pc(
                    th,
                    if taken {
                        spec_find_label(c.lines, target_label)->Some_0
                    } else {
                        th.pc + 1
                    },
                ),
                record_branch_history(c.lines, pre.block_branch_history, c.t, th.pc, taken, CollectiveScope::Block),
                record_branch_history(c.lines, pre.warp_branch_history, c.t, th.pc, taken, CollectiveScope::Warp),
                record_branch_history(c.lines, pre.wg_branch_history, c.t, th.pc, taken, CollectiveScope::Warpgroup),
            )
        },
        _ => (th, pre.block_branch_history, pre.warp_branch_history, pre.wg_branch_history),
    };
    assert(pre.events.update(c.t, pre.events[c.t]) =~= pre.events);
    assert(pre.ideal_regs.update(c.t, pre.ideal_regs[c.t]) =~= pre.ideal_regs);
    let post = CtaState {
        threads: pre.threads.update(c.t, next_th),
        block_branch_history: nb,
        warp_branch_history: nw,
        wg_branch_history: nwg,
        ..pre
    };
    assert(spec_state_well_formed(th));
    assert forall|u: int| 0 <= u < c.contexts.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
    post
}

} // verus!
