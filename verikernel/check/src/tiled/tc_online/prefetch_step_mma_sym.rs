//! Preserve symbolic registers across collective loads and floating-point writes.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma_load::*;
use super::prefetch_step_mma_operands::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_step_mma_sync::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_ld_symbols(se: PfStepEnv, plan: &PrefetchPlan, li: int)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
        0 <= li < 16,
    ensures
        ({
            let sym = plan.sym_at@[plan.flavor->MmaScalarEpi_ld_sites@[li].pc as int];
            let next = plan.sym_at@[plan.flavor->MmaScalarEpi_ld_sites@[li].pc as int + 1];
            let d = plan.flavor->MmaScalarEpi_ld_sites@[li].dst_r4;
            &&& sym.rd@ == next.rd@ && sym.f@ == next.f@ && sym.p@ == next.p@
            &&& (forall|r: int|
                0 <= r < sym.r@.len() ==> (#[trigger] next.r@[r]) == PfSymU32::Unknown || (r
                    != d[0].id && r != d[1].id && r != d[2].id && r != d[3].id && next.r@[r]
                    == sym.r@[r]))
        }),
{
    reveal(pf_compute_valid);
    let ld = plan.flavor->MmaScalarEpi_ld_sites@[li];
    let sym = plan.sym_at@[ld.pc as int];
    let next = plan.sym_at@[ld.pc as int + 1];
    let d = ld.dst_r4;
    assert(next.rd@ == sym.rd@ && next.p@ == sym.p@ && next.f@ == sym.f@);
    assert forall|r: int| 0 <= r < sym.r@.len() implies (#[trigger] next.r@[r]) == PfSymU32::Unknown
        || (r != d[0].id && r != d[1].id && r != d[2].id && r != d[3].id && next.r@[r]
        == sym.r@[r]) by {
        assert(next.r@[r] == PfSymU32::Unknown || next.r@[r] == sym.r@[r]);
    }
}

pub(super) proof fn lemma_load_sym(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    li: int,
    post: CtaState,
    g2: PrefetchGhost,
)
    requires
        x.ready(plan),
        0 <= li < 16,
        plan.flavor->MmaScalarEpi_ld_sites@[li].pc == x.pc(),
        pf_load_frame(x, post, plan.flavor->MmaScalarEpi_ld_sites@[li]),
        g2 == (PrefetchGhost { ring: g2.ring, ..x.g }),
    ensures
        pf_sym_inv(x.se, plan, g2, post),
        pf_acc_regs_inv(x.se, plan, g2, post),
{
    lemma_ld_symbols(x.se, plan, li);
    let rc = x.se.rc;
    let sym = plan.sym_at@[x.pc() as int];
    let next = plan.sym_at@[x.pc() as int + 1];
    assert(pf_acc_regs_inv(x.se, plan, g2, post)) by {
        reveal(pf_acc_regs_inv);
        assert forall|t: int| 0 <= t < 32 implies (#[trigger] post.threads[t]).f
            == x.pre.threads[t].f && plan.loop_hdr_pc < x.pre.threads[t].pc by {
            assert(x.pre.threads[t].pc == x.pc());
        }
        assert forall|t: int, a: int|
            #![trigger g2.acc_words[t],g2.acc_steps[a]]
            0 <= t < 32 && 0 <= a < 32 implies {
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            &&& spec_current_f(post.threads[t], plan.acc_regs()[a]) == Ok(g2.acc_words[t][a])
            &&& ideal_reg(post.threads[t], iv, plan.acc_regs()[a]) == Some(g2.acc_ideals[t][a])
        } by {
            assert(x.pre.threads[t].pc == x.pc());
            assert(post.threads[t].f == x.pre.threads[t].f);
            assert(x.g.acc_words[t].len() == 32 && x.g.acc_steps[a] == g2.acc_steps[a]);
        }
    }
    reveal(pf_sym_inv);
    assert forall|t: int| 0 <= t < 32 implies {
        let th = #[trigger] post.threads[t];
        let ac = PfAgreeCtx {
            l: rc.l,
            place: rc.place,
            ctx: x.se.contexts[t],
            ec: pf_eval_ctx(rc, g2, t),
        };
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        plan.sym_at@[th.pc as int].agrees(ac, th, iv)
    } by {
        let th = post.threads[t];
        let ac = PfAgreeCtx {
            l: rc.l,
            place: rc.place,
            ctx: x.se.contexts[t],
            ec: pf_eval_ctx(rc, g2, t),
        };
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        assert(ac.ec == pf_eval_ctx(rc, x.g, t));
        assert(x.pre.threads[t].pc == x.pc());
        assert(sym.agrees(ac, x.pre.threads[t], iv));
        reveal(PfSymFile::agrees);
        assert forall|r: int| 0 <= r < next.r@.len() implies match pf_eval_u32(
            &rc.l,
            rc.place,
            ac.ctx,
            ac.ec,
            #[trigger] next.r@[r],
        ) {
            Some(v) => 0 <= v < 4294967296 && th.r[r] == Some(v),
            None => true,
        } by {
            if next.r@[r] != PfSymU32::Unknown {
                assert(next.r@[r] == sym.r@[r] && th.r[r] == x.pre.threads[t].r[r]);
            }
        }
    }
}

proof fn lemma_sync_lane(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    i: int,
    post: CtaState,
    g2: PrefetchGhost,
    t: int,
)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        pf_sync_frame(x, plan, i, post),
        g2 == pf_sync_ghost(x, i, g2.ring),
        pf_acc_regs_inv(x.se, plan, g2, post),
        0 <= t < 32,
        forall|a: int| 0 <= a < 32 ==> #[trigger] pf_reg_ok(plan, g2, post, t, a),
    ensures
        ({
            let rc = x.se.rc;
            let ac = PfAgreeCtx {
                l: rc.l,
                place: rc.place,
                ctx: x.se.contexts[t],
                ec: pf_eval_ctx(rc, g2, t),
            };
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            plan.sym_at@[x.pc() as int].agrees(ac, post.threads[t], iv)
        }),
{
    let rc = x.se.rc;
    let sym = plan.sym_at@[x.pc() as int];
    let th = post.threads[t];
    let old = pf_eval_ctx(rc, x.g, t);
    let ec = pf_eval_ctx(rc, g2, t);
    let ctx = x.se.contexts[t];
    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    lemma_pf_sym_extract(x.se, plan, x.g, x.pre, t);
    assert(x.pre.threads[t].pc == x.pc());
    reveal(PfSymFile::agrees);
    assert forall|r: int| 0 <= r < sym.r@.len() implies pf_eval_u32(
        &rc.l,
        rc.place,
        ctx,
        ec,
        #[trigger] sym.r@[r],
    ) == pf_eval_u32(&rc.l, rc.place, ctx, old, sym.r@[r]) by {}
    assert forall|r: int| 0 <= r < sym.rd@.len() implies pf_eval_u64(
        &rc.l,
        rc.place,
        ctx,
        ec,
        #[trigger] sym.rd@[r],
    ) == pf_eval_u64(&rc.l, rc.place, ctx, old, sym.rd@[r]) by {}
    assert forall|r: int| 0 <= r < sym.p@.len() implies pf_eval_pred(ctx, ec, #[trigger] sym.p@[r])
        == pf_eval_pred(ctx, old, sym.p@[r]) by {}
    assert forall|r: int| 0 <= r < sym.f@.len() implies match pf_eval_f32(
        ec,
        #[trigger] sym.f@[r],
    ) {
        Some((w, cut)) => 0 <= w < 4294967296 && Storage::F32.finite(w) && th.f[r] == Some(w)
            && ideal_reg(th, iv, RegF32 { id: r as u32 }) == Some(cut) && (
        sym.f@[r] matches PfSymF32::Acc(a) && (a as int) < ec.acc_has_override.len()
            && ec.acc_has_override[a as int] ==> iv.regs.get(r as u32) == Some(cut)),
        None => true,
    } by {
        if let PfSymF32::Acc(a) = sym.f@[r] {
            let ai = a as int;
            assert(ai < 32 && plan.acc_regs()[ai].id == r as u32);
            assert(pf_reg_ok(plan, g2, post, t, ai));
            assert(pf_acc_elem_ok(rc, plan, g2, t, ai)) by {
                reveal(pf_acc_regs_inv);
                assert(g2.acc_words[t].len() == 32);
            }
            reveal(pf_acc_val_ok);
        }
    }
}

pub(super) proof fn lemma_sync_sym(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    i: int,
    post: CtaState,
    g2: PrefetchGhost,
)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        pf_sync_frame(x, plan, i, post),
        g2 == pf_sync_ghost(x, i, g2.ring),
        pf_acc_regs_inv(x.se, plan, g2, post),
        forall|t: int, a: int|
            0 <= t < 32 && 0 <= a < 32 ==> #[trigger] pf_reg_ok(plan, g2, post, t, a),
    ensures
        pf_sym_inv(x.se, plan, g2, post),
{
    let rc = x.se.rc;
    let sym = plan.sym_at@[x.pc() as int];
    let next = plan.sym_at@[x.pc() as int + 1];
    assert(pf_sym_subsumes(sym, next)) by {
        reveal(pf_compute_valid);
    }
    reveal(pf_sym_inv);
    assert forall|t: int| 0 <= t < 32 implies {
        let th = #[trigger] post.threads[t];
        let ac = PfAgreeCtx {
            l: rc.l,
            place: rc.place,
            ctx: x.se.contexts[t],
            ec: pf_eval_ctx(rc, g2, t),
        };
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        plan.sym_at@[th.pc as int].agrees(ac, th, iv)
    } by {
        let ac = PfAgreeCtx {
            l: rc.l,
            place: rc.place,
            ctx: x.se.contexts[t],
            ec: pf_eval_ctx(rc, g2, t),
        };
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        lemma_sync_lane(x, plan, i, post, g2, t);
        lemma_pf_agrees_subsumes(sym, next, ac, post.threads[t], iv);
    }
}

} // verus!
