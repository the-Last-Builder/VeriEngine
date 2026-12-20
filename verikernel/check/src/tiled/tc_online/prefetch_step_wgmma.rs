//! Warpgroup compute steps for the prefetched ring.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_wgmma_clock::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_issue::*;
use super::prefetch_step_wgmma_model::*;
use super::prefetch_step_wgmma_sites::*;
use super::prefetch_step_wgmma_sync::*;
use super::prefetch_step_wgmma_wait::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Warpgroup-collective PCs of the compute zone.
pub open spec fn pf_is_wgmma_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            wgmma_fence_pc,
            issue_pcs,
            wgmma_commit_pc,
            wgmma_wait_pc,
            ..
        } => pc == wgmma_fence_pc || pc == wgmma_commit_pc || pc == wgmma_wait_pc || (exists|
            ks: int,
        |
            0 <= ks < 4 && #[trigger] issue_pcs@[ks] == pc),
        _ => false,
    }
}

/// A concrete collective successor and preservation for every model choice.
pub open spec fn pf_wgmma_successor(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    pre: CtaState,
    pc: nat,
    post: CtaState,
    g2: PrefetchGhost,
) -> bool {
    let rc = se.rc;
    &&& cta_step_warpgroup(&rc.l, se.svc, se.c, rc.place, se.lines, pre, post, 0, pc)
    &&& cta_step(&rc.s, &rc.l, &rc.inp, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post)
    &&& pf_cta_inv(se, plan, g2, post)
    &&& (forall|p2: CtaState| #[trigger]
        cta_step_warpgroup(&rc.l, se.svc, se.c, rc.place, se.lines, pre, p2, 0, pc) ==> exists|
            other: PrefetchGhost,
        |
            pf_cta_inv(se, plan, other, p2))
}

/// Classify every witness, including the PC and group of any alternative derivation.
pub proof fn lemma_pf_no_other_warpgroup_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    post: CtaState,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        exists|gi: int, pc: nat| #[trigger]
            cta_step_warpgroup(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, pre, post, gi, pc),
    ensures
        plan.flavor is WgmmaTmaEpi,
        g.phase == 1 && se.contexts.len() == 128 && pre.threads.len() == 128,
        pf_is_wgmma_pc(plan, pre.threads[0].pc),
        forall|t: int| 0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc == pre.threads[0].pc,
        forall|gi: int, pc: nat| #[trigger]
            cta_step_warpgroup(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, pre, post, gi, pc)
                ==> gi == 0 && pc == pre.threads[0].pc,
{
    assert((plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(se.contexts.len() == if se.rc.lay.is_tma_epi() {
        128nat
    } else {
        32nat
    }) by {
        reveal(PrefetchLayout::valid);
    }
    let pc0 = pre.threads[0].pc;
    assert(pre.threads.len() == se.contexts.len() && pc0 <= plan.ret_pc && (g.phase != 1 ==> pc0
        <= plan.barsync_pc)) by {
        reveal(pf_ctrl_inv);
    }
    assert forall|gi: int, pc: nat| #[trigger]
        cta_step_warpgroup(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            pre,
            post,
            gi,
            pc,
        ) implies gi == 0 && pc == pc0 && pre.threads.len() == 128 && line_in_scope(
        se.lines[pc as int],
        CollectiveScope::Warpgroup,
    ) && (forall|t: int| 0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc == pc) by {
        reveal(cta_step_warpgroup);
        assert(gi == 0);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] pre.threads[t]).pc == pc by {
            assert(pre.threads.subrange(0, 128)[t] == pre.threads[t]);
        }
    }
    let (gi, pc) = choose|gi: int, pc: nat| #[trigger]
        cta_step_warpgroup(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, pre, post, gi, pc);
    assert(pc0 == pc && gi == 0);
    lemma_pf_collective_site(se, p, plan, pc0);
}

/// Fence and commit step deterministically. Issue must preserve every model choice.
proof fn lemma_dispatch(x: PfWg, p: &KernelProgram) -> (res: (CtaState, PrefetchGhost))
    requires
        x.input(),
        x.plan.geo_valid(&x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        pf_is_wgmma_pc(&x.plan, x.pc()),
        !x.wait(),
    ensures
        pf_wgmma_successor(x.se, &x.plan, x.pre, x.pc(), res.0, res.1),
{
    let se = x.se;
    let rc = se.rc;
    if x.fence() || x.commit() {
        let post = x.sync_post();
        let g2 = x.g;
        if x.fence() {
            lemma_wg_fence(x);
        } else {
            lemma_wg_commit(x);
        }
        assert forall|p2: CtaState| #[trigger]
            cta_step_warpgroup(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                x.pre,
                p2,
                0,
                x.pc(),
            ) implies exists|other: PrefetchGhost| pf_cta_inv(se, &x.plan, other, p2) by {
            assert(x.step(p2));
            assert(p2 == post);
            assert(pf_cta_inv(se, &x.plan, g2, p2));
        }
        (post, g2)
    } else {
        let ks = choose|ks: int|
            0 <= ks < 4 && #[trigger] x.plan.flavor->WgmmaTmaEpi_issue_pcs@[ks] == x.pc();
        lemma_prepare(x, p, ks);
        let post = lemma_issue_exists(x, ks);
        lemma_issue_preserves(x, ks, post);
        assert forall|p2: CtaState| #[trigger]
            cta_step_warpgroup(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                x.pre,
                p2,
                0,
                x.pc(),
            ) implies exists|other: PrefetchGhost| pf_cta_inv(se, &x.plan, other, p2) by {
            lemma_issue_preserves(x, ks, p2);
        }
        (post, x.g)
    }
}

/// A warpgroup instruction always steps. Invariant preservation holds at every
/// reachable state, including waits where the ring permits earlier reads.
/// The unbounded ghost read clock alone does not establish the physical bound.
pub proof fn lemma_pf_phase1_wgmma_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1,
        pf_is_wgmma_pc(plan, pre.threads[0].pc),
        forall|t: int|
            0 <= t < se.contexts.len() ==> (#[trigger] pre.threads[t]).pc == pre.threads[0].pc,
    ensures
        cta_step_warpgroup(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            pre,
            res.0,
            0,
            pre.threads[0].pc,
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
            pre,
            res.0,
        ),
        pf_wgmma_successor(se, plan, pre, pre.threads[0].pc, res.0, res.1) || (pre.threads[0].pc
            == pf_comp_bounds(plan).1 && g.ring.cur_reading && g.ring.cur_read_vc
            > res.0.vclock[0][0] && !(exists|other: PrefetchGhost|
            pf_cta_inv(se, plan, other, res.0))),
        forall|states: Seq<CtaState>, i: int| #[trigger]
            cta_prefix(
                &se.rc.s,
                p,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.contexts,
                se.rc.mem,
                states,
            ) && 0 <= i < states.len() && #[trigger] states[i] == pre ==> pf_wgmma_successor(
                se,
                plan,
                pre,
                pre.threads[0].pc,
                res.0,
                res.1,
            ),
{
    let x = PfWg { se, plan: *plan, g, pre };
    lemma_wg_input(x, p);
    if x.wait() {
        let g2 = lemma_wg_wait(x);
        let post = x.sync_post();
        if pf_cta_inv(se, plan, g2, post) {
            assert forall|p2: CtaState| #[trigger]
                cta_step_warpgroup(
                    &se.rc.l,
                    se.svc,
                    se.c,
                    se.rc.place,
                    se.lines,
                    pre,
                    p2,
                    0,
                    x.pc(),
                ) implies exists|other: PrefetchGhost| pf_cta_inv(se, plan, other, p2) by {
                assert(x.step(p2));
                assert(post == p2);
                assert(pf_cta_inv(se, plan, g2, p2));
            }
            assert(pf_wgmma_successor(se, plan, pre, x.pc(), post, g2));
        } else {
            assert forall|states: Seq<CtaState>, i: int| #[trigger]
                cta_prefix(
                    &se.rc.s,
                    p,
                    &se.rc.l,
                    &se.rc.inp,
                    se.svc,
                    se.c,
                    se.contexts,
                    se.rc.mem,
                    states,
                ) && 0 <= i < states.len() implies #[trigger] states[i] != pre by {
                lemma_prefix_clock(se, p, states, i);
            }
        }
        (post, g2)
    } else {
        lemma_dispatch(x, p)
    }
}

} // verus!
