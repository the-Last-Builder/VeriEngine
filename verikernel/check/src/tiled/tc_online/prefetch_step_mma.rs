//! Warp collectives in the prefetched Blackwell compute loop.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma_acc::*;
use super::prefetch_step_mma_addr::*;
use super::prefetch_step_mma_clock::*;
use super::prefetch_step_mma_frame::*;
use super::prefetch_step_mma_load::*;
use super::prefetch_step_mma_operands::*;
use super::prefetch_step_mma_reads::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_step_mma_sym::*;
use super::prefetch_step_mma_sync::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Warp-collective PCs of the compute zone.
pub open spec fn pf_is_mma_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    match plan.flavor {
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            ||| exists|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc
            ||| exists|i: int| 0 <= i < 32 && (#[trigger] mma_sites@[i]).pc == pc
        },
        _ => false,
    }
}

/// Classify a warp step with `site = (warp index, PC)`.
pub proof fn lemma_pf_warp_step_classify(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    site: (int, nat),
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, sp.pre),
        plan.flavor is MmaScalarEpi,
        cta_step_warp(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
            site.0,
            site.1,
        ),
    ensures
        site.0 == 0 && pf_is_mma_pc(plan, site.1),
        se.contexts.len() == 32,
        forall|t: int| 0 <= t < 32 ==> (#[trigger] sp.pre.threads[t]).pc == site.1,
{
    assert(se.contexts.len() == 32) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(PrefetchLayout::valid);
    }
    assert(sp.pre.threads.len() == 32 && sp.pre.threads[0].pc <= plan.ret_pc) by {
        reveal(pf_ctrl_inv);
    }
    assert(site.0 == 0 && line_in_scope(se.lines[site.1 as int], CollectiveScope::Warp) && (forall|
        t: int,
    |
        0 <= t < 32 ==> (#[trigger] sp.pre.threads[t]).pc == site.1)) by {
        reveal(cta_step_warp);
        assert(sp.pre.threads.subrange(0, 32) =~= sp.pre.threads);
    }
    lemma_warp_pc(se, p, plan, site.1);
}

/// The warp relation constrains lane slices. The enclosing CTA relation
/// supplies the shape of each successor used by prefix induction.
pub open spec fn pf_mma_cta_successor(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    pre: CtaState,
    pc: nat,
    post: CtaState,
    g2: PrefetchGhost,
) -> bool {
    let rc = se.rc;
    &&& cta_step_warp(&rc.l, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post, 0, pc)
    &&& cta_step(&rc.s, &rc.l, &rc.inp, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post)
    &&& pf_cta_inv(se, plan, g2, post)
    &&& (forall|other: CtaState|
        cta_state_shapes(other, se.contexts.len()) && #[trigger] cta_step_warp(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            se.contexts,
            pre,
            other,
            0,
            pc,
        ) ==> exists|g: PrefetchGhost| pf_cta_inv(se, plan, g, other))
}

proof fn lemma_load_post(
    x: PfMmaCtx,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    li: int,
    post: CtaState,
) -> (g2: PrefetchGhost)
    requires
        x.ready(plan),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
        pf_matrix_ready(x, plan.flavor->MmaScalarEpi_ld_sites@[li]),
        cta_state_shapes(post, 32),
        x.step(post),
    ensures
        cta_step(
            &x.se.rc.s,
            &x.se.rc.l,
            &x.se.rc.inp,
            x.se.svc,
            x.se.c,
            x.se.rc.place,
            x.se.lines,
            x.se.contexts,
            x.pre,
            post,
        ),
        pf_cta_inv(x.se, plan, g2, post),
        g2.ring.cur_reading,
        (!x.g.ring.cur_reading || x.g.ring.cur_read_vc <= x.pre.vclock[0][0] || leader_reads_ok(
            x.pre,
        )) ==> g2.ring.cur_read_vc == post.vclock[0][0],
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
    lemma_site_order(x.se, plan);
    assert(x.pc() < pf_comp_bounds(plan).1);
    lemma_load_frame(x, plan, ld, post);
    let ring = lemma_load_ring(x, plan, post, ld);
    let g2 = PrefetchGhost { ring, ..x.g };
    lemma_load_acc(x, plan, post, g2, li);
    lemma_load_sym(x, plan, li, post, g2);
    lemma_warp_frame(x, p, plan, post, g2);
    g2
}

proof fn lemma_load(x: PfMmaCtx, p: &KernelProgram, plan: &PrefetchPlan, li: int) -> (res: (
    CtaState,
    PrefetchGhost,
))
    requires
        x.ready(plan),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
    ensures
        pf_mma_cta_successor(x.se, plan, x.pre, x.pc(), res.0, res.1),
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
    lemma_matrix_ready(x, plan, li);
    let post = lemma_load_exists(x, plan, ld);
    let g2 = lemma_load_post(x, p, plan, li, post);
    let se = x.se;
    assert forall|other: CtaState|
        cta_state_shapes(other, 32) && #[trigger] cta_step_warp(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            x.pre,
            other,
            0,
            x.pc(),
        ) implies exists|g: PrefetchGhost| pf_cta_inv(x.se, plan, g, other) by {
        let g = lemma_load_post(x, p, plan, li, other);
        assert(pf_cta_inv(x.se, plan, g, other));
    }
    (post, g2)
}

proof fn lemma_sync(x: PfMmaCtx, p: &KernelProgram, plan: &PrefetchPlan, i: int) -> (res: (
    CtaState,
    PrefetchGhost,
))
    requires
        x.ready(plan),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        x.pc() == pf_comp_bounds(plan).1 && x.g.ring.cur_reading ==> x.g.ring.cur_read_vc
            <= x.pre.vclock[0][0] || leader_reads_ok(x.pre),
        0 <= i < 32,
        plan.flavor->MmaScalarEpi_mma_sites@[i].pc == x.pc(),
    ensures
        pf_mma_cta_successor(x.se, plan, x.pre, x.pc(), res.0, res.1),
{
    lemma_sync_at(x, plan, i);
    let post = lemma_sync_exists(x, p, plan, i);
    let ring = lemma_sync_ring(x, plan, post);
    let g2 = pf_sync_ghost(x, i, ring);
    lemma_sync_regs(x, plan, i, post, g2);
    lemma_sync_sym(x, plan, i, post, g2);
    lemma_sync_acc(x, plan, post, g2, i);
    lemma_warp_frame(x, p, plan, post, g2);
    assert(pf_cta_inv(x.se, plan, g2, post));
    let se = x.se;
    assert forall|other: CtaState|
        cta_state_shapes(other, 32) && #[trigger] cta_step_warp(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            x.pre,
            other,
            0,
            x.pc(),
        ) implies exists|g: PrefetchGhost| pf_cta_inv(x.se, plan, g, other) by {
        assert(x.step(other));
        assert(other == post && pf_cta_inv(x.se, plan, g2, other));
    }
    (post, g2)
}

/// The raw warp obligation ranges over every result, including malformed
/// states. See `lemma_warp_requires_shape` and `pf_mma_cta_successor`.
pub open spec fn pf_mma_successor(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    pre: CtaState,
    pc: nat,
    post: CtaState,
    g2: PrefetchGhost,
) -> bool {
    let rc = se.rc;
    &&& cta_step_warp(&rc.l, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post, 0, pc)
    &&& cta_step(&rc.s, &rc.l, &rc.inp, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post)
    &&& pf_cta_inv(se, plan, g2, post)
    &&& (forall|p2: CtaState| #[trigger]
        cta_step_warp(&rc.l, se.svc, se.c, rc.place, se.lines, se.contexts, pre, p2, 0, pc)
            ==> exists|other: PrefetchGhost| pf_cta_inv(se, plan, other, p2))
}

/// The raw warp relation only reads threads 0..32. Appending a lane preserves
/// that relation but violates the shape required by the CTA invariant.
proof fn lemma_warp_requires_shape(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    sp: PfStepPair,
    pc: nat,
    g2: PrefetchGhost,
)
    requires
        pf_step_env_ok(se),
        se.contexts.len() == 32,
        pc < se.lines.len(),
        se.lines[pc as int] is Inst,
        se.lines[pc as int]->Inst_inst is LdMatrixX4B16
            || se.lines[pc as int]->Inst_inst is MmaSyncBf16M16N8K16,
    ensures
        !pf_mma_successor(se, plan, sp.pre, pc, sp.post, g2),
{
    if pf_mma_successor(se, plan, sp.pre, pc, sp.post, g2) {
        let rc = se.rc;
        let post = sp.post;
        assert(post.threads.len() == 32) by {
            reveal(pf_ctrl_inv);
        }
        let bad = CtaState { threads: post.threads.push(post.threads[0]), ..post };
        assert(bad.threads.subrange(0, 32) =~= post.threads.subrange(0, 32));
        assert(cta_step_warp(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            bad,
            0,
            pc,
        )) by {
            assert(cta_step_warp(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                sp.pre,
                post,
                0,
                pc,
            ));
            let gi = 0int;
            assert(Seq::new(
                32,
                |t: int| IdealValues { regs: bad.ideal_regs[32 * gi + t], words: bad.global_ideal },
            ) =~= Seq::new(
                32,
                |t: int|
                    IdealValues { regs: post.ideal_regs[32 * gi + t], words: post.global_ideal },
            ));
            reveal(cta_step_warp);
        }
        let g = choose|g: PrefetchGhost| pf_cta_inv(se, plan, g, bad);
        assert(bad.threads.len() == 32) by {
            reveal(pf_ctrl_inv);
        }
    }
}

/// Every synchronized warp can execute. The last instruction also closes
/// the ring slot, which needs a clock bound on earlier reads. A CTA prefix
/// supplies this bound even if the input ghost used a loose upper bound.
pub proof fn lemma_pf_phase1_mma_step(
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
        pf_is_mma_pc(plan, pre.threads[0].pc),
        forall|t: int|
            0 <= t < se.contexts.len() ==> (#[trigger] pre.threads[t]).pc == pre.threads[0].pc,
    ensures
        cta_step_warp(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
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
        pre.threads[0].pc != pf_comp_bounds(plan).1 || !g.ring.cur_reading || g.ring.cur_read_vc
            <= pre.vclock[0][0] || (forall|a: int|
            pre.smem_last_reads.dom().contains(a)
                && #[trigger] pre.smem_last_reads[a].dom().contains(0nat)
                ==> pre.smem_last_reads[a][0nat] <= pre.vclock[0][0]) ==> pf_mma_cta_successor(
            se,
            plan,
            pre,
            pre.threads[0].pc,
            res.0,
            res.1,
        ),
        forall|states: Seq<CtaState>, k: int|
            0 <= k < states.len() && (#[trigger] states[k]) == pre && cta_prefix(
                &se.rc.s,
                p,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.contexts,
                se.rc.mem,
                states,
            ) ==> pf_mma_cta_successor(se, plan, pre, pre.threads[0].pc, res.0, res.1),
{
    let x = PfMmaCtx { se, pre, g };
    let rc = se.rc;
    lemma_site_order(se, plan);
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    if exists|i: int| 0 <= i < 16 && (#[trigger] ld[i]).pc == x.pc() {
        let i = choose|i: int| 0 <= i < 16 && (#[trigger] ld[i]).pc == x.pc();
        assert(ld[0].pc <= x.pc() < mm[31].pc);
        lemma_mma_entry(x, p, plan);
        lemma_load(x, p, plan, i)
    } else {
        let i = choose|i: int| 0 <= i < 32 && (#[trigger] mm[i]).pc == x.pc();
        assert(ld[0].pc < x.pc() <= mm[31].pc);
        lemma_mma_entry(x, p, plan);
        if x.pc() == mm[31].pc && g.ring.cur_reading && g.ring.cur_read_vc > pre.vclock[0][0]
            && !leader_reads_ok(pre) {
            assert forall|states: Seq<CtaState>, k: int|
                0 <= k < states.len() && (#[trigger] states[k]) == pre implies !cta_prefix(
                &rc.s,
                p,
                &rc.l,
                &rc.inp,
                se.svc,
                se.c,
                se.contexts,
                rc.mem,
                states,
            ) by {
                if cta_prefix(&rc.s, p, &rc.l, &rc.inp, se.svc, se.c, se.contexts, rc.mem, states) {
                    lemma_prefix_clock(se, p, states, k);
                }
            }
            lemma_sync_at(x, plan, i);
            let post = lemma_sync_exists(x, p, plan, i);
            assert(cta_step(
                &rc.s,
                &rc.l,
                &rc.inp,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
            )) by {
                reveal(cta_step);
            }
            // Progress still holds outside the reachable states. The input has
            // a future timestamp here, so no ring invariant is claimed.
            (post, pf_sync_ghost(x, i, g.ring))
        } else {
            lemma_sync(x, p, plan, i)
        }
    }
}

} // verus!
