//! Packing each final accumulator pair and transporting its ideal values.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_local::*;
use super::prefetch_step_epi_output::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_ring::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::tma_epi_cvt::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

spec fn pf_cvt_args(plan: &PrefetchPlan, g: PrefetchGhost, t: int, i: int) -> CvtBf16x2Args {
    let cv = pf_cv_sites(plan)[i];
    CvtBf16x2Args {
        t,
        dst_r: cv.dst_r,
        hi_f: cv.hi_f,
        lo_f: cv.lo_f,
        hi_b: g.acc_words[t][2 * i + 1],
        lo_b: g.acc_words[t][2 * i],
        hi_c: g.acc_ideals[t][2 * i + 1],
        lo_c: g.acc_ideals[t][2 * i],
    }
}

spec fn pf_cv_input(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
    i: int,
) -> bool {
    let cv = pf_cv_sites(plan)[i];
    let iv = IdealValues { regs: a.ideal_regs[t], words: a.global_ideal };
    &&& se.lines[a.threads[t].pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::CvtRnBf16x2F32 { dst_r: cv.dst_r, hi_f: cv.hi_f, lo_f: cv.lo_f },
    })
    &&& a.threads[t].pc == cv.pc < pf_st_sites(plan)[i / 4].pc
        < plan.flavor->WgmmaTmaEpi_epi_fence_pc
    &&& cv.dst_r.id < a.threads[t].r.len()
    &&& spec_current_f(a.threads[t], cv.lo_f) == Ok(g.acc_words[t][2 * i]) && spec_current_f(
        a.threads[t],
        cv.hi_f,
    ) == Ok(g.acc_words[t][2 * i + 1])
    &&& ideal_reg(a.threads[t], iv, cv.lo_f) == Some(g.acc_ideals[t][2 * i]) && ideal_reg(
        a.threads[t],
        iv,
        cv.hi_f,
    ) == Some(g.acc_ideals[t][2 * i + 1])
}

proof fn lemma_pf_cv_tags(se: PfStepEnv, plan: &PrefetchPlan, sc: int, ri: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        0 <= sc < 4 * plan.lay.n_blks,
        0 <= ri < 4,
    ensures
        ({
            let i = 4 * sc + ri;
            let cv = pf_cv_sites(plan)[i];
            let prev = plan.sym_at@[cv.pc as int];
            let next = plan.sym_at@[cv.pc as int + 1];
            &&& next.rd@ == prev.rd@ && next.p@ == prev.p@ && next.f@ == prev.f@
            &&& forall|j: int|
                0 <= j < prev.r@.len() ==> next.r@[j] == PfSymU32::Unknown || (j != cv.dst_r.id
                    && next.r@[j] == prev.r@[j])
        }),
{
    let cv = pf_cv_sites(plan)[4 * sc + ri];
    let prev = plan.sym_at@[cv.pc as int];
    let next = plan.sym_at@[cv.pc as int + 1];
    reveal(pf_epi_valid);
    assert(pf_st_sites(plan)[sc].pc > cv.pc);
    assert forall|j: int| 0 <= j < prev.r@.len() implies next.r@[j] == PfSymU32::Unknown || (j
        != cv.dst_r.id && next.r@[j] == prev.r@[j]) by {
        // The plan's register rule is triggered by the previous tag.
        assert(next.r@[j] == PfSymU32::Unknown || next.r@[j] == prev.r@[j]);
    }
}

pub(super) proof fn lemma_pf_cv_site(se: PfStepEnv, plan: &PrefetchPlan, sc: int, ri: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        0 <= sc < 4 * plan.lay.n_blks,
        0 <= ri < 4,
    ensures
        ({
            let i = 4 * sc + ri;
            let cv = pf_cv_sites(plan)[i];
            let prev = plan.sym_at@[cv.pc as int];
            &&& cv.dst_r == pf_st_sites(plan)[sc].vals_r4[ri]
            &&& cv.dst_r.id < prev.r@.len()
            &&& cv.lo_f == plan.acc_regs()[2 * i] && cv.hi_f == plan.acc_regs()[2 * i + 1]
            &&& plan.loop_exit_pc < cv.pc < pf_st_sites(plan)[sc].pc
                < plan.flavor->WgmmaTmaEpi_epi_fence_pc
            &&& se.lines[cv.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 { dst_r: cv.dst_r, hi_f: cv.hi_f, lo_f: cv.lo_f },
            })
        }),
{
    reveal(pf_epi_valid);
    assert(pf_st_sites(plan)[sc].pc > pf_cv_sites(plan)[4 * sc + ri].pc);
}

proof fn lemma_pf_cv_input(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
    i: int,
)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_acc_regs_inv(se, plan, g, a),
        pf_sym_inv(se, plan, g, a),
        0 <= t < se.rc.lay.num_threads,
        plan.loop_hdr_pc <= a.threads[t].pc,
        0 <= i < pf_cv_sites(plan).len(),
        pf_cv_sites(plan)[i].pc == a.threads[t].pc,
        plan.lay.num_acc() == 32 * plan.lay.n_blks,
    ensures
        pf_cv_input(se, plan, g, a, t, i),
        2 * i + 1 < plan.lay.num_acc(),
        pf_acc_elem_ok(se.rc, plan, g, t, 2 * i),
        pf_acc_elem_ok(se.rc, plan, g, t, 2 * i + 1),
{
    lemma_pf_stage_order(se, plan);
    let cv = pf_cv_sites(plan)[i];
    lemma_pf_cv_site(se, plan, i / 4, i % 4);
    assert(i == 4 * (i / 4) + i % 4);
    lemma_pf_sym_extract(se, plan, g, a, t);
    assert(cv.dst_r.id < a.threads[t].r.len()) by {
        reveal(PfSymFile::agrees);
    }
    lemma_pf_acc_read(se, plan, g, a, t, 2 * i);
    lemma_pf_acc_read(se, plan, g, a, t, 2 * i + 1);
}

proof fn lemma_pf_cv_raw(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
    i: int,
)
    requires
        pf_cv_input(se, plan, g, sp.pre, t, i),
        cta_state_shapes(sp.pre, 128),
        cta_threads_well_formed(sp.pre),
        0 <= t < 128,
        se.contexts.len() == 128,
        sp.pre.threads[t].pc < se.lines.len(),
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
            t,
        ),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
        ),
    ensures
        pf_local_post(sp, t),
        pf_unwritten_regs(se, sp, t),
        pf_single_step(se, sp.pre, sp.post, t),
        sp.post.pending_stores == sp.pre.pending_stores,
        sp.post.next_bulk_group == sp.pre.next_bulk_group,
        sp.post.threads[t].r.len() == sp.pre.threads[t].r.len(),
        forall|j: int|
            0 <= j < sp.pre.threads[t].r.len() && j != pf_cv_sites(plan)[i].dst_r.id
                ==> sp.post.threads[t].r[j] == sp.pre.threads[t].r[j],
{
    let a = sp.pre;
    let b = sp.post;
    let cv = pf_cv_sites(plan)[i];
    let th = a.threads[t];
    assert(cta_state_shapes(b, 128) && b.threads[t].r.len() == th.r.len() && b.threads[t].h == th.h
        && pf_single_step(se, a, b, t)) by {
        reveal(cta_step_single_thread);
        assert(!(spec_step(se.lines, se.contexts[t], th) is Next));
    }
    lemma_cta_step_cvt_bf16x2(pf_epi_ctx(se), a, b, pf_cvt_args(plan, g, t, i));
    assert(spec_state_well_formed(th));
    assert(spec_state_well_formed(b.threads[t]));
    assert(pf_local_post(sp, t) && b.pending_stores == a.pending_stores && b.next_bulk_group
        == a.next_bulk_group) by {
        reveal(cta_step_single_thread);
        assert(!(spec_step(se.lines, se.contexts[t], th) is Next));
        assert(b.packed_regs == a.packed_regs.update(t, b.packed_regs[t]));
    }
}

proof fn lemma_pf_cv_sym(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    at: (int, int),
)
    requires
        pf_epi_entry(se, p, plan, g, sp.pre, at.0),
        plan.flavor is WgmmaTmaEpi,
        0 <= at.1 < pf_cv_sites(plan).len(),
        pf_cv_sites(plan)[at.1].pc == sp.pre.threads[at.0].pc < plan.ret_pc,
        pf_local_post(sp, at.0),
        sp.post.threads[at.0].r.len() == sp.pre.threads[at.0].r.len(),
        forall|j: int|
            0 <= j < sp.pre.threads[at.0].r.len() && j != pf_cv_sites(plan)[at.1].dst_r.id
                ==> sp.post.threads[at.0].r[j] == sp.pre.threads[at.0].r[j],
    ensures
        pf_sym_inv(se, plan, g, sp.post),
{
    let (t, i) = at;
    let a = sp.pre;
    let b = sp.post;
    let pc = a.threads[t].pc as int;
    let prev = plan.sym_at@[pc];
    let next = plan.sym_at@[pc + 1];
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_sym_extract(se, plan, g, a, t);
    assert(next.r@.len() == prev.r@.len()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    lemma_pf_cv_tags(se, plan, i / 4, i % 4);
    assert(i == 4 * (i / 4) + i % 4);
    let ac = PfAgreeCtx {
        l: se.rc.l,
        place: se.rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(se.rc, g, t),
    };
    assert(next.agrees(
        ac,
        b.threads[t],
        IdealValues { regs: b.ideal_regs[t], words: b.global_ideal },
    )) by {
        reveal(PfSymFile::agrees);
    }
    lemma_pf_sym_frame_single(se, plan, PfGhostPair { g, g2: g }, sp, t);
}

pub(super) proof fn lemma_pf_cvt_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (b: CtaState)
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        exists|i: int|
            0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc
                == a.threads[t].pc,
    ensures
        pf_ring_successor(se, plan, a, t, b, g),
{
    let i = choose|i: int|
        0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc == a.threads[t].pc;
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_output_layout(se.rc);
    lemma_pf_cv_input(se, plan, g, a, t, i);
    lemma_pf_output_value(se.rc, p, plan, se.lines, g, (t, 2 * i));
    lemma_pf_output_value(se.rc, p, plan, se.lines, g, (t, 2 * i + 1));
    let b = lemma_cta_step_cvt_bf16x2_exists(pf_epi_ctx(se), a, pf_cvt_args(plan, g, t, i));
    let sp = PfStepPair { pre: a, post: b };
    let gp = PfGhostPair { g, g2: g };
    lemma_pf_cv_raw(se, plan, g, sp, t, i);
    lemma_pf_cv_sym(se, p, plan, g, sp, (t, i));
    lemma_pf_local_frame(se, p, plan, gp, sp, t);
    lemma_pf_no_issue(se, plan, gp, sp);
    assert forall|j: int|
        0 <= j < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[j]).pc
            == a.threads[t].pc implies pf_packed_pair(se, g, b, t, pf_cv_sites(plan)[j], j) by {
        lemma_pf_cv_input(se, plan, g, a, t, j);
        lemma_cta_step_cvt_bf16x2(pf_epi_ctx(se), a, b, pf_cvt_args(plan, g, t, j));
    }
    lemma_pf_local_step(se, p, plan, gp, sp, t);
    assert(exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, b));
    b
}

} // verus!
