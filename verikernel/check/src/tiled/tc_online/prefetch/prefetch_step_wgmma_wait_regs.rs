//! Accumulator words, ideal overrides and symbolic register agreement at retirement.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use super::prefetch_step_wgmma_retire::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_wait_value(x: PfWg, post: CtaState, rs: PfRingState, t: int, i: int)
    requires
        x.input(),
        x.wait(),
        x.wait_frame(post),
        0 <= t < 128,
        0 <= i < x.plan.acc_regs().len(),
    ensures
        ({
            let g2 = x.retired(rs);
            let th = post.threads[t];
            let reg = x.plan.acc_regs()[i];
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            let w = g2.acc_words[t][i];
            let id = g2.acc_ideals[t][i];
            &&& pf_acc_val_ok(x.se.rc, &x.plan, g2.acc_steps[i], t, i, w, id)
            &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
            &&& th.f[reg.id as int] == Some(w) && spec_current_f(th, reg) == Ok(w)
            &&& iv.regs.get(reg.id) == Some(id) && ideal_reg(th, iv, reg) == Some(id)
        }),
{
    let reg = x.plan.acc_regs()[i];
    let g2 = x.retired(rs);
    let pw = x.pre.pending_wgmmas.last();
    let w = pw.result_words[t][reg.id];
    let id = pw.result_ideals[t][reg.id];
    assert(reg.id < x.pre.threads[t].f.len()) by {
        reveal(pf_acc_regs_inv);
        assert(x.g.acc_words[t].len() == x.plan.acc_regs().len());
        assert(pf_acc_elem_ok(x.se.rc, &x.plan, x.g, t, i));
        assert(spec_current_f(x.pre.threads[t], reg) is Ok);
    }
    assert(post.threads[t].f[reg.id as int] == Some(w));
    assert(pf_acc_val_ok(x.se.rc, &x.plan, g2.acc_steps[i], t, i, w, id));
    reveal(pf_acc_val_ok);
}

proof fn lemma_wait_agrees(x: PfWg, post: CtaState, rs: PfRingState, t: int)
    requires
        x.input(),
        x.wait(),
        x.wait_frame(post),
        0 <= t < 128,
    ensures
        ({
            let th = post.threads[t];
            let se = x.se;
            let ec = pf_eval_ctx(se.rc, x.retired(rs), t);
            let ctx = PfAgreeCtx { l: se.rc.l, place: se.rc.place, ctx: se.contexts[t], ec };
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            x.plan.sym_at@[th.pc as int].agrees(ctx, th, iv)
        }),
{
    let se = x.se;
    let rc = se.rc;
    let plan = &x.plan;
    let g2 = x.retired(rs);
    let regs = plan.acc_regs();
    let sym = plan.sym_at@[x.pc() as int];
    let th = post.threads[t];
    let ec = pf_eval_ctx(rc, g2, t);
    let ac = PfAgreeCtx { l: rc.l, place: rc.place, ctx: se.contexts[t], ec };
    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    lemma_pf_sym_extract(se, plan, x.g, x.pre, t);
    assert(x.pre.threads[t].pc == x.pc());
    assert(pf_f_exact_acc(sym, regs)) by {
        reveal(pf_compute_valid);
    }
    assert(sym.agrees(ac, th, iv)) by {
        reveal(PfSymFile::agrees);
        let old = pf_eval_ctx(rc, x.g, t);
        assert forall|i: int| 0 <= i < sym.r@.len() implies pf_eval_u32(
            &rc.l,
            rc.place,
            ac.ctx,
            ec,
            #[trigger] sym.r@[i],
        ) == pf_eval_u32(&rc.l, rc.place, ac.ctx, old, sym.r@[i]) by {}
        assert forall|i: int| 0 <= i < sym.rd@.len() implies pf_eval_u64(
            &rc.l,
            rc.place,
            ac.ctx,
            ec,
            #[trigger] sym.rd@[i],
        ) == pf_eval_u64(&rc.l, rc.place, ac.ctx, old, sym.rd@[i]) by {}
        assert forall|i: int| 0 <= i < sym.p@.len() implies pf_eval_pred(
            ac.ctx,
            ec,
            #[trigger] sym.p@[i],
        ) == pf_eval_pred(ac.ctx, old, sym.p@[i]) by {}
        assert forall|i: int| 0 <= i < sym.f@.len() implies match pf_eval_f32(
            ec,
            #[trigger] sym.f@[i],
        ) {
            Some((w, id)) => 0 <= w < 4294967296 && Storage::F32.finite(w) && th.f[i] == Some(w)
                && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(id) && iv.regs.get(i as u32)
                == Some(id),
            None => true,
        } by {
            if let PfSymF32::Acc(k) = sym.f@[i] {
                lemma_wait_value(x, post, rs, t, k as int);
                assert(regs[k as int] == (RegF32 { id: i as u32 }));
                assert(i == i as u32 as int);
            }
        }
    }
    lemma_pf_agrees_subsumes(sym, plan.sym_at@[th.pc as int], ac, th, iv);
}

pub(super) proof fn lemma_wait_regs(x: PfWg, post: CtaState, rs: PfRingState)
    requires
        x.input(),
        x.wait(),
        x.wait_frame(post),
        rs.cons_k == x.g.ring.cons_k + 1,
    ensures
        pf_acc_inv(x.se, &x.plan, x.retired(rs), post),
        pf_sym_inv(x.se, &x.plan, x.retired(rs), post),
{
    let g2 = x.retired(rs);
    let se = x.se;
    let plan = &x.plan;
    assert(pf_acc_mma_inv(se, plan, g2, post)) by {
        reveal(pf_acc_mma_inv);
    }
    assert(pf_acc_wgmma_inv(se, plan, g2, post)) by {
        reveal(pf_acc_wgmma_inv);
    }
    assert(pf_acc_regs_inv(se, plan, g2, post)) by {
        reveal(pf_acc_regs_inv);
        assert forall|t: int, i: int|
            #![trigger g2.acc_words[t],g2.acc_steps[i]]
            0 <= t < 128 && 0 <= i < plan.acc_regs().len() implies {
            let th = post.threads[t];
            let reg = plan.acc_regs()[i];
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            &&& pf_acc_elem_ok(se.rc, plan, g2, t, i)
            &&& spec_current_f(th, reg) == Ok(g2.acc_words[t][i])
            &&& ideal_reg(th, iv, reg) == Some(g2.acc_ideals[t][i])
        } by {
            lemma_wait_value(x, post, rs, t, i);
        }
    }
    reveal(pf_sym_inv);
    assert forall|t: int| 0 <= t < 128 implies {
        let th = #[trigger] post.threads[t];
        let ec = pf_eval_ctx(se.rc, g2, t);
        let ac = PfAgreeCtx { l: se.rc.l, place: se.rc.place, ctx: se.contexts[t], ec };
        let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
        plan.sym_at@[th.pc as int].agrees(ac, th, iv)
    } by {
        lemma_wait_agrees(x, post, rs, t);
    }
}

} // verus!
