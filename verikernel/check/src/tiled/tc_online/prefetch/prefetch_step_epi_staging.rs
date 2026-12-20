//! Register lifetimes and per-warp progress through conversion, publication and store issue.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_st_sites(plan: &PrefetchPlan) -> Seq<PfStSite> {
    plan.flavor->WgmmaTmaEpi_epi_st_sites@
}

pub(super) open spec fn pf_cv_sites(plan: &PrefetchPlan) -> Seq<PfCvtSite> {
    plan.flavor->WgmmaTmaEpi_epi_cvt_sites@
}

pub(super) open spec fn pf_packed_pair(
    se: PfStepEnv,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
    cv: PfCvtSite,
    i: int,
) -> bool {
    let arch = se.contexts[t].target_arch;
    &&& (spec_current_r(a.threads[t], cv.dst_r) matches Ok(w) && 0 <= w <= u32::MAX && {
        let lo = bf16_half(w as u32, 0);
        let hi = bf16_half(w as u32, 1);
        cvt_rn_bf16_f32(arch, g.acc_words[t][2 * i]).allows(lo as int) && cvt_rn_bf16_f32(
            arch,
            g.acc_words[t][2 * i + 1],
        ).allows(hi as int)
    })
    &&& a.packed_regs[t].get((cv.dst_r.id, 0int)) == Some(g.acc_ideals[t][2 * i])
    &&& a.packed_regs[t].get((cv.dst_r.id, 1int)) == Some(g.acc_ideals[t][2 * i + 1])
}

pub(super) proof fn lemma_pf_stage_order(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
    ensures
        ({
            let f = plan.flavor;
            let n = plan.lay.n_blks as int;
            &&& plan.loop_exit_pc < f->WgmmaTmaEpi_epi_fence_pc < f->WgmmaTmaEpi_epi_arrive_pc
                < f->WgmmaTmaEpi_epi_wait_lbl_pc < f->WgmmaTmaEpi_epi_wait_pc
            &&& f->WgmmaTmaEpi_epi_wait_pc + 1 < f->WgmmaTmaEpi_epi_br_pc
                < f->WgmmaTmaEpi_epi_commit_pc < f->WgmmaTmaEpi_epi_bulk_wait_pc
                < f->WgmmaTmaEpi_epi_join_pc < plan.ret_pc
            &&& pf_st_sites(plan).len() == 4 * n && pf_cv_sites(plan).len() == 16 * n
            &&& f->WgmmaTmaEpi_epi_store_sites@.len() == n
            &&& (forall|sc: int|
                0 <= sc < 4 * n ==> {
                    let st = #[trigger] pf_st_sites(plan)[sc];
                    &&& plan.loop_exit_pc < st.pc < f->WgmmaTmaEpi_epi_fence_pc
                    &&& (sc > 0 ==> pf_st_sites(plan)[sc - 1].pc < st.pc)
                    &&& se.lines[st.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StMatrixX4B16 {
                            addr_r: st.addr_r,
                            vals_r4: st.vals_r4,
                            trans: false,
                        },
                    })
                    &&& forall|ri: int|
                        0 <= ri < 4 ==> {
                            let cv = #[trigger] pf_cv_sites(plan)[4 * sc + ri];
                            &&& plan.loop_exit_pc < cv.pc < st.pc && cv.dst_r == st.vals_r4[ri]
                            &&& se.lines[cv.pc as int] == (FlatPtxLine::Inst {
                                inst: KernelInst::CvtRnBf16x2F32 {
                                    dst_r: cv.dst_r,
                                    hi_f: cv.hi_f,
                                    lo_f: cv.lo_f,
                                },
                            })
                        }
                })
            &&& (forall|blk: int|
                0 <= blk < n ==> {
                    let site = #[trigger] f->WgmmaTmaEpi_epi_store_sites@[blk];
                    &&& f->WgmmaTmaEpi_epi_br_pc < site.pc < f->WgmmaTmaEpi_epi_commit_pc
                    &&& (blk > 0 ==> f->WgmmaTmaEpi_epi_store_sites@[blk - 1].pc < site.pc)
                })
        }),
{
    reveal(pf_epi_valid);
}

pub(super) open spec fn pf_stage_move(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
) -> bool {
    let f = plan.flavor;
    let a = sp.pre;
    let b = sp.post;
    let g = gp.g;
    let h = gp.g2;
    let fp = f->WgmmaTmaEpi_epi_fence_pc;
    let ap = f->WgmmaTmaEpi_epi_arrive_pc;
    let wp = f->WgmmaTmaEpi_epi_wait_pc;
    let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
    &&& pf_epi_shapes_inv(se.rc, h)
    &&& h.acc_words == g.acc_words && h.acc_ideals == g.acc_ideals
    &&& h.ring.epi_arrived == (128 - count_unarrived(
        Seq::new(128, |u: int| b.threads[u].pc > ap),
        128,
    )) as nat
    &&& (forall|u: int|
        0 <= u < 128 ==> {
            let pc = (#[trigger] b.threads[u]).pc;
            let prev = a.threads[u].pc;
            &&& h.epi_fenced[u] == (pc > fp)
            &&& (u > 0 ==> !(f->WgmmaTmaEpi_epi_br_pc < pc < f->WgmmaTmaEpi_epi_join_pc))
            &&& (pc == wp + 1 ==> spec_current_p(b.threads[u], f->WgmmaTmaEpi_epi_wait_pred) == Ok(
                h.th_ew_passed[u],
            ))
            &&& (if b.consumer_cursor[u].dom().contains(eb) {
                b.consumer_cursor[u][eb]
            } else {
                0nat
            }) == if pc == wp + 1 && h.th_ew_passed[u] || pc > wp + 1 {
                1nat
            } else {
                0nat
            }
            &&& (if pc == prev {
                b.threads[u].r == a.threads[u].r && b.packed_regs[u] == a.packed_regs[u]
            } else {
                pc == prev + 1 && pf_unwritten_regs(se, sp, u) && forall|i: int|
                    0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc == prev
                        ==> pf_packed_pair(se, h, b, u, pf_cv_sites(plan)[i], i)
            })
        })
    &&& forall|w: int|
        0 <= w < 4 ==> {
            &&& (#[trigger] h.epi_st_done[w]) <= 4 * plan.lay.n_blks
            &&& (forall|lane: int, sc: int|
                0 <= lane < 32 && 0 <= sc < 4 * plan.lay.n_blks ==> ((#[trigger] b.threads[32 * w
                    + lane]).pc > (#[trigger] pf_st_sites(plan)[sc]).pc <==> sc < h.epi_st_done[w]))
            &&& (forall|sc: int|
                0 <= sc < h.epi_st_done[w] ==> #[trigger] pf_epi_st_chunk_ok(
                    se.rc,
                    h,
                    b,
                    ap,
                    wp,
                    w,
                    sc,
                ))
        }
}

pub(super) proof fn lemma_pf_live_pair(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    t: int,
    at: (int, int),
)
    requires
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_epi_tma_smem_inv(se, plan, g, st),
        0 <= t < 128,
        0 <= at.0 < 4 * plan.lay.n_blks,
        0 <= at.1 < 4,
        pf_cv_sites(plan)[4 * at.0 + at.1].pc < st.threads[t].pc <= pf_st_sites(plan)[at.0].pc,
    ensures
        pf_packed_pair(se, g, st, t, pf_cv_sites(plan)[4 * at.0 + at.1], 4 * at.0 + at.1),
{
    reveal(pf_epi_tma_smem_inv);
    let i = 4 * at.0 + at.1;
    assert(2 * i == 8 * at.0 + 2 * at.1);
}

proof fn lemma_pf_no_clobber(se: PfStepEnv, plan: &PrefetchPlan, sc: int, ri: int, pc: nat)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        0 <= sc < 4 * plan.lay.n_blks,
        0 <= ri < 4,
        pf_cv_sites(plan)[4 * sc + ri].pc < pc < pf_st_sites(plan)[sc].pc,
    ensures
        match se.lines[pc as int] {
            FlatPtxLine::Inst { inst } => !inst_writes_r(
                inst,
                pf_cv_sites(plan)[4 * sc + ri].dst_r.id,
            ),
            _ => true,
        },
{
    reveal(pf_epi_valid);
    assert(pf_cv_sites(plan)[4 * sc + ri].pc < pf_st_sites(plan)[sc].pc);
}

proof fn lemma_pf_stage_pair(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    u: int,
    at: (int, int),
)
    requires
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        pf_stage_move(se, plan, gp, sp),
        0 <= u < 128,
        0 <= at.0 < 4 * plan.lay.n_blks,
        0 <= at.1 < 4,
        pf_cv_sites(plan)[4 * at.0 + at.1].pc < sp.post.threads[u].pc <= pf_st_sites(plan)[at.0].pc,
    ensures
        pf_packed_pair(se, gp.g2, sp.post, u, pf_cv_sites(plan)[4 * at.0 + at.1], 4 * at.0 + at.1),
{
    let (sc, ri) = at;
    let a = sp.pre;
    let b = sp.post;
    let h = gp.g2;
    let cvt = pf_cv_sites(plan);
    let sts = pf_st_sites(plan);
    lemma_pf_stage_order(se, plan);
    let i = 4 * sc + ri;
    let cv = cvt[i];
    if cv.pc < a.threads[u].pc {
        lemma_pf_live_pair(se, plan, gp.g, a, u, (sc, ri));
        if a.threads[u].pc != b.threads[u].pc {
            lemma_pf_no_clobber(se, plan, sc, ri, a.threads[u].pc);
            assert(cv.dst_r == Reg32 { id: cv.dst_r.id });
            assert(b.packed_regs[u].get((cv.dst_r.id, 0int)) == a.packed_regs[u].get(
                (cv.dst_r.id, 0int),
            ));
            assert(b.packed_regs[u].get((cv.dst_r.id, 1int)) == a.packed_regs[u].get(
                (cv.dst_r.id, 1int),
            ));
        }
        assert(spec_current_r(b.threads[u], cv.dst_r) == spec_current_r(a.threads[u], cv.dst_r));
    } else {
        assert(cv.pc == a.threads[u].pc);
    }
}

pub(super) proof fn lemma_pf_stage_finish(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        pf_stage_move(se, plan, gp, sp),
    ensures
        pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let h = gp.g2;
    let cvt = pf_cv_sites(plan);
    let sts = pf_st_sites(plan);
    lemma_pf_stage_order(se, plan);
    assert forall|u: int, sc: int, ri: int|
        #![trigger b.threads[u],cvt[4*sc+ri]]
        0 <= u < 128 && 0 <= sc < 4 * plan.lay.n_blks && 0 <= ri < 4 && cvt[4 * sc + ri].pc
            < b.threads[u].pc <= sts[sc].pc implies pf_packed_pair(
        se,
        h,
        b,
        u,
        cvt[4 * sc + ri],
        4 * sc + ri,
    ) by {
        lemma_pf_stage_pair(se, plan, gp, sp, u, (sc, ri));
    }
    reveal(pf_epi_tma_smem_inv);
}

} // verus!
