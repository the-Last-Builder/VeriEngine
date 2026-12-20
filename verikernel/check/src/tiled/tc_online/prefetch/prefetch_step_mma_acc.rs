//! Keep live packed fragments and count the per-subtile accumulation steps.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma_addr::*;
use super::prefetch_step_mma_frame::*;
use super::prefetch_step_mma_load::*;
use super::prefetch_step_mma_operands::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_step_mma_sync::*;
use super::prefetch_step_pure::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_before_steps(x: PfMmaCtx, plan: &PrefetchPlan)
    requires
        x.ready(plan),
    ensures
        forall|a: int|
            0 <= a < 32 ==> #[trigger] x.g.acc_steps[a] == 4 * x.g.ring.cons_k + pf_extra(
                plan.flavor->MmaScalarEpi_mma_sites@,
                x.pc(),
                a,
            ),
{
    reveal(pf_acc_mma_inv);
    if x.pc() == pf_comp_bounds(plan).0 {
        lemma_site_order(x.se, plan);
        let mm = plan.flavor->MmaScalarEpi_mma_sites@;
        assert forall|a: int| 0 <= a < 32 implies #[trigger] pf_extra(mm, x.pc(), a) == 0 by {
            assert(mm[a / 4].pc > x.pc());
            assert(mm[8 + a / 4].pc > x.pc());
            assert(mm[16 + a / 4].pc > x.pc());
            assert(mm[24 + a / 4].pc > x.pc());
        }
    }
}

proof fn lemma_load_steps(x: PfMmaCtx, plan: &PrefetchPlan, li: int)
    requires
        x.ready(plan),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
    ensures
        forall|a: int|
            0 <= a < 32 ==> #[trigger] x.g.acc_steps[a] == 4 * x.g.ring.cons_k + pf_extra(
                plan.flavor->MmaScalarEpi_mma_sites@,
                x.pc() + 1,
                a,
            ),
{
    lemma_before_steps(x, plan);
    lemma_site_order(x.se, plan);
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    assert forall|a: int| 0 <= a < 32 implies #[trigger] pf_extra(mm, x.pc() + 1, a) == pf_extra(
        mm,
        x.pc(),
        a,
    ) by {
        assert(mm[a / 4].pc != x.pc() && mm[8 + a / 4].pc != x.pc() && mm[16 + a / 4].pc != x.pc()
            && mm[24 + a / 4].pc != x.pc());
    }
}

proof fn lemma_sync_steps(x: PfMmaCtx, plan: &PrefetchPlan, i: int, g2: PrefetchGhost)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        g2 == pf_sync_ghost(x, i, g2.ring),
    ensures
        forall|a: int|
            0 <= a < 32 ==> #[trigger] g2.acc_steps[a] == 4 * x.g.ring.cons_k + pf_extra(
                plan.flavor->MmaScalarEpi_mma_sites@,
                x.pc() + 1,
                a,
            ),
{
    lemma_before_steps(x, plan);
    lemma_site_order(x.se, plan);
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    assert forall|a: int| 0 <= a < 32 implies #[trigger] g2.acc_steps[a] == 4 * x.g.ring.cons_k
        + pf_extra(mm, x.pc() + 1, a) by {
        let s = a / 4;
        assert(x.g.acc_steps[a] == 4 * x.g.ring.cons_k + pf_extra(mm, x.pc(), a));
        assert((mm[s].pc == x.pc()) == (s == i));
        assert((mm[8 + s].pc == x.pc()) == (8 + s == i));
        assert((mm[16 + s].pc == x.pc()) == (16 + s == i));
        assert((mm[24 + s].pc == x.pc()) == (24 + s == i));
        assert((s == i % 8) == (s == i || 8 + s == i || 16 + s == i || 24 + s == i));
    }
}

proof fn lemma_unwritten(x: PfMmaCtx, plan: &PrefetchPlan, ks: int, pi: int)
    requires
        x.ready(plan),
        0 <= ks < 4,
        0 <= pi < 4,
        plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi].pc < x.pc()
            < plan.flavor->MmaScalarEpi_mma_sites@[8 * ks + 7].pc,
    ensures
        forall|j: int|
            0 <= j < 4 ==> match x.se.lines[x.pc() as int] {
                FlatPtxLine::Inst { inst } => !inst_writes_r(
                    inst,
                    (#[trigger] plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi].dst_r4[j]).id,
                ),
                _ => true,
            },
{
    reveal(pf_compute_valid);
}

/// Only loads with remaining uses need to survive the register write.
proof fn lemma_keep_fragment(x: PfMmaCtx, plan: &PrefetchPlan, post: CtaState, ks: int, pi: int)
    requires
        x.ready(plan),
        0 <= ks < 4,
        0 <= pi < 4,
        plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi].pc < x.pc()
            < plan.flavor->MmaScalarEpi_mma_sites@[8 * ks + 7].pc,
        forall|t: int|
            0 <= t < 32 ==> #[trigger] pf_unwritten_regs(x.se, PfStepPair { pre: x.pre, post }, t),
    ensures
        pf_fragment(
            x.se.rc,
            x.g.ring.cons_k,
            post,
            plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi],
            ks,
            pi,
        ),
{
    lemma_site_order(x.se, plan);
    let ld = plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi];
    assert(pf_comp_bounds(plan).0 <= ld.pc);
    lemma_live_fragment(x, plan, ks, pi);
    lemma_unwritten(x, plan, ks, pi);
    assert forall|t: int, j: int, h: int| 0 <= t < 32 && 0 <= j < 4 && 0 <= h < 2 implies {
        let reg = ld.dst_r4[j];
        &&& spec_current_r(post.threads[t], reg) == spec_current_r(x.pre.threads[t], reg)
        &&& (#[trigger] post.packed_regs[t].get((ld.dst_r4[j].id, h))) == x.pre.packed_regs[t].get(
            (reg.id, h),
        )
    } by {
        assert(pf_unwritten_regs(x.se, PfStepPair { pre: x.pre, post }, t));
        assert(x.pre.threads[t].pc == x.pc());
    }
}

pub(super) proof fn lemma_load_acc(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    post: CtaState,
    g2: PrefetchGhost,
    li: int,
)
    requires
        x.ready(plan),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
        pf_matrix_ready(x, plan.flavor->MmaScalarEpi_ld_sites@[li]),
        pf_load_frame(x, post, plan.flavor->MmaScalarEpi_ld_sites@[li]),
        x.step(post),
        g2 == (PrefetchGhost { ring: g2.ring, ..x.g }),
        g2.ring.cons_k == x.g.ring.cons_k,
    ensures
        pf_acc_mma_inv(x.se, plan, g2, post),
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    let sp = PfStepPair { pre: x.pre, post };
    lemma_load_steps(x, plan, li);
    lemma_load_fragment(x, plan, ld[li], post);
    assert(ld[li].ks == li / 4 && ld[li].panel == (li % 4) % 2 && ld[li].is_b == (li % 4 >= 2)) by {
        reveal(pf_compute_valid);
    }
    assert forall|t: int| 0 <= t < 32 implies #[trigger] pf_unwritten_regs(x.se, sp, t) by {
        assert(x.pre.threads[t].pc == x.pc() && post.threads[t].pc == x.pc() + 1);
    }
    lemma_site_order(x.se, plan);
    assert(post.threads[0].pc == x.pc() + 1 && x.pc() < mm[31].pc);
    assert forall|ks: int, pi: int|
        0 <= ks < 4 && 0 <= pi < 4 && ld[4 * ks + pi].pc < post.threads[0].pc <= mm[8 * ks
            + 7].pc implies pf_fragment(
        x.se.rc,
        g2.ring.cons_k,
        post,
        #[trigger] ld[4 * ks + pi],
        ks,
        pi,
    ) by {
        if 4 * ks + pi == li {
            assert(ld[li].ks == ks && ld[li].panel as int + (if ld[li].is_b {
                2int
            } else {
                0int
            }) == pi);
        } else {
            assert(ld[4 * ks + pi].pc < x.pc());
            lemma_keep_fragment(x, plan, post, ks, pi);
        }
    }
    reveal(pf_acc_mma_inv);
}

pub(super) proof fn lemma_sync_acc(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    post: CtaState,
    g2: PrefetchGhost,
    i: int,
)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        pf_sync_frame(x, plan, i, post),
        g2 == pf_sync_ghost(x, i, g2.ring),
        pf_warp_ring(x, plan, post, g2.ring),
    ensures
        pf_acc_mma_inv(x.se, plan, g2, post),
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    let sp = PfStepPair { pre: x.pre, post };
    lemma_sync_steps(x, plan, i, g2);
    lemma_site_order(x.se, plan);
    assert(post.threads[0].pc == x.pc() + 1);
    if x.pc() == mm[31].pc {
        assert forall|a: int| 0 <= a < 32 implies #[trigger] g2.acc_steps[a] == 4
            * g2.ring.cons_k by {
            assert(mm[a / 4].pc <= x.pc() && mm[8 + a / 4].pc <= x.pc() && mm[16 + a / 4].pc
                <= x.pc() && mm[24 + a / 4].pc <= x.pc());
        }
    } else {
        assert forall|t: int| 0 <= t < 32 implies #[trigger] pf_unwritten_regs(x.se, sp, t) by {
            assert(post.threads[t].r == x.pre.threads[t].r);
        }
        assert forall|ks: int, pi: int|
            0 <= ks < 4 && 0 <= pi < 4 && ld[4 * ks + pi].pc < post.threads[0].pc <= mm[8 * ks
                + 7].pc implies pf_fragment(
            x.se.rc,
            g2.ring.cons_k,
            post,
            #[trigger] ld[4 * ks + pi],
            ks,
            pi,
        ) by {
            assert(ld[4 * ks + pi].pc != mm[i].pc);
            lemma_keep_fragment(x, plan, post, ks, pi);
        }
    }
    reveal(pf_acc_mma_inv);
}

} // verus!
