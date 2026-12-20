//! Isolated `CvtRnBf16x2F32` step extraction and existence proofs for `TmaEpiBox` epilogues.
use crate::model_proofs::hardware_packed::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Bundled context for isolated `tma_epi` single-thread / warp / TMA step lemmas.
pub ghost struct TmaEpiCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
}

/// Bundled arguments for one `CvtRnBf16x2F32` step.
pub ghost struct CvtBf16x2Args {
    pub t: int,
    pub dst_r: Reg32,
    pub hi_f: RegF32,
    pub lo_f: RegF32,
    pub hi_b: int,
    pub lo_b: int,
    pub hi_c: Cut,
    pub lo_c: Cut,
}

/// Isolated `cta_step_single_thread` extraction for `CvtRnBf16x2F32`.
pub proof fn lemma_cta_step_cvt_bf16x2(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    a: CvtBf16x2Args,
)
    requires
        0 <= a.t < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        pre.threads[a.t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r: a.dst_r, hi_f: a.hi_f, lo_f: a.lo_f },
        }),
        spec_current_f(pre.threads[a.t], a.hi_f) == Ok(a.hi_b),
        spec_current_f(pre.threads[a.t], a.lo_f) == Ok(a.lo_b),
        ideal_reg(
            pre.threads[a.t],
            IdealValues { regs: pre.ideal_regs[a.t], words: pre.global_ideal },
            a.hi_f,
        ) == Some(a.hi_c),
        ideal_reg(
            pre.threads[a.t],
            IdealValues { regs: pre.ideal_regs[a.t], words: pre.global_ideal },
            a.lo_f,
        ) == Some(a.lo_c),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            a.t,
        ),
    ensures
        ({
            let arch = ctx.contexts[a.t].target_arch;
            &&& (spec_current_r(post.threads[a.t], a.dst_r) matches Ok(word) && 0 <= word
                <= u32::MAX && {
                let lo_h = bf16_half(word as u32, 0);
                let hi_h = bf16_half(word as u32, 1);
                &&& cvt_rn_bf16_f32(arch, a.lo_b).allows(lo_h as int)
                &&& cvt_rn_bf16_f32(arch, a.hi_b).allows(hi_h as int)
            })
            &&& post.packed_regs[a.t] == pre.packed_regs[a.t].insert(
                (a.dst_r.id, 0int),
                a.lo_c,
            ).insert((a.dst_r.id, 1int), a.hi_c)
            &&& post.threads[a.t].pc == pre.threads[a.t].pc + 1
            &&& post.threads[a.t].f == pre.threads[a.t].f
            &&& post.threads[a.t].rd == pre.threads[a.t].rd
            &&& post.threads[a.t].p == pre.threads[a.t].p
            &&& post.threads[a.t].mem == pre.threads[a.t].mem
            &&& (forall|id: int|
                0 <= id < pre.threads[a.t].r.len() && id != a.dst_r.id as int
                    ==> post.threads[a.t].r[id] == pre.threads[a.t].r[id])
            &&& (forall|u: int|
                0 <= u < ctx.contexts.len() && u != a.t ==> post.threads[u] == pre.threads[u]
                    && post.packed_regs[u] == pre.packed_regs[u])
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write
            &&& post.smem_last_reads == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& post.barriers == pre.barriers && post.events == pre.events
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            &&& post.pending_wgmmas == pre.pending_wgmmas
        }),
{
    hide(cvt_rn_bf16_f32);
    reveal(cta_step_single_thread);
    let th = pre.threads[a.t];
    let arch = ctx.contexts[a.t].target_arch;
    let profile = cvt_rn_bf16x2_f32(arch, a.hi_b, a.lo_b);
    lemma_resolve_scalar(profile, (ctx.contexts[a.t].scalar_choices)(th.scalar_ordinal));
    let word = spec_resolve_scalar(
        profile,
        (ctx.contexts[a.t].scalar_choices)(th.scalar_ordinal),
    )->Ok_0;
    assert(profile.allows(word));
    assert(cvt_rn_bf16_f32(arch, a.hi_b).allows(word / 65536) && cvt_rn_bf16_f32(
        arch,
        a.lo_b,
    ).allows(word % 65536)) by {
        vstd::set_lib::lemma_int_range(0, 0x100000000);
        match (cvt_rn_bf16_f32(arch, a.hi_b), cvt_rn_bf16_f32(arch, a.lo_b)) {
            (ScalarResult::Finite(h), ScalarResult::Finite(l)) => {
                let s = Set::range(0, 0x100000000).filter(
                    |y: int| h.contains(y / 0x10000) && l.contains(y % 0x10000),
                );
                assert(profile == ScalarResult::from_codes(s));
                assert(s.contains(word));
            },
            _ => {},
        }
    }
}

/// Existence / safety of one `CvtRnBf16x2F32` step when both F32 operands are BF16-castable.
pub proof fn lemma_cta_step_cvt_bf16x2_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    a: CvtBf16x2Args,
) -> (post: CtaState)
    requires
        0 <= a.t < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        pre.threads[a.t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r: a.dst_r, hi_f: a.hi_f, lo_f: a.lo_f },
        }),
        a.dst_r.id < pre.threads[a.t].r.len(),
        spec_current_f(pre.threads[a.t], a.hi_f) == Ok(a.hi_b),
        spec_current_f(pre.threads[a.t], a.lo_f) == Ok(a.lo_b),
        ideal_reg(
            pre.threads[a.t],
            IdealValues { regs: pre.ideal_regs[a.t], words: pre.global_ideal },
            a.hi_f,
        ) == Some(a.hi_c),
        ideal_reg(
            pre.threads[a.t],
            IdealValues { regs: pre.ideal_regs[a.t], words: pre.global_ideal },
            a.lo_f,
        ) == Some(a.lo_c),
        Storage::F32.finite(a.hi_b) && Storage::Bf16.castable(Storage::F32.decode(a.hi_b)),
        Storage::F32.finite(a.lo_b) && Storage::Bf16.castable(Storage::F32.decode(a.lo_b)),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            KernelInst::CvtRnBf16x2F32 { dst_r: a.dst_r, hi_f: a.hi_f, lo_f: a.lo_f },
        ),
    ensures
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            a.t,
        ),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
        ),
{
    hide(cvt_rn_bf16_f32);
    reveal(cta_step_single_thread);
    reveal(cta_step);
    let th = pre.threads[a.t];
    let arch = ctx.contexts[a.t].target_arch;
    let w0 = lemma_packed_exists(arch, a.hi_b, a.lo_b);
    let profile = cvt_rn_bf16x2_f32(arch, a.hi_b, a.lo_b);
    let req = (ctx.contexts[a.t].scalar_choices)(th.scalar_ordinal);
    assert(profile is Finite && profile.allows(w0));
    lemma_resolve_scalar(profile, req);
    assert(spec_resolve_scalar(profile, req) is Ok) by {
        match profile {
            ScalarResult::Finite(codes) => {
                assert(codes.contains(w0));
            },
            _ => {},
        }
    }
    let word = spec_resolve_scalar(profile, req)->Ok_0;
    let inst = KernelInst::CvtRnBf16x2F32 { dst_r: a.dst_r, hi_f: a.hi_f, lo_f: a.lo_f };
    let post = CtaState {
        threads: pre.threads.update(
            a.t,
            ThreadState {
                scalar_ordinal: th.scalar_ordinal + 1,
                ..spec_with_pc(spec_set_r(th, a.dst_r.id, word), th.pc + 1)
            },
        ),
        packed_regs: pre.packed_regs.update(
            a.t,
            pre.packed_regs[a.t].insert((a.dst_r.id, 0int), a.lo_c).insert(
                (a.dst_r.id, 1int),
                a.hi_c,
            ),
        ),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, a.t, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, a.t, inst),
        ..pre
    };
    assert(cta_state_shapes(post, ctx.contexts.len()));
    assert(cta_step_single_thread(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
        a.t,
    ));
    post
}

} // verus!
