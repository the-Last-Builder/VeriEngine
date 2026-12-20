//! Construct the synchronous warp step and update the four destination accumulators.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma_cell::*;
use super::prefetch_step_mma_frame::*;
use super::prefetch_step_mma_operands::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_mma_inv::*;
use crate::tiled::pipeline::cta_mma_sync_pre::*;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp;
use verikernel_model::warp::product;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_sync_frame(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    i: int,
    post: CtaState,
) -> bool {
    let pre = x.pre;
    let d = plan.flavor->MmaScalarEpi_mma_sites@[i].d_f4;
    &&& pf_warp_frame(x, post)
    &&& post.packed_regs == pre.packed_regs && post.smem_last_reads == pre.smem_last_reads
    &&& (forall|t: int|
        0 <= t < 32 ==> {
            let th = #[trigger] post.threads[t];
            &&& th.r == pre.threads[t].r && th.rd == pre.threads[t].rd && th.p == pre.threads[t].p
            &&& th.f.len() == pre.threads[t].f.len()
            &&& (forall|r: int|
                0 <= r < th.f.len() && r != d[0].id && r != d[1].id && r != d[2].id && r != d[3].id
                    ==> #[trigger] th.f[r] == pre.threads[t].f[r])
            &&& (forall|r: u32|
                r != d[0].id && r != d[1].id && r != d[2].id && r != d[3].id ==> (
                #[trigger] post.ideal_regs[t].get(r)) == pre.ideal_regs[t].get(r))
            &&& (forall|j: int|
                0 <= j < 4 ==> {
                    let (row, col) = cd_coord(t, j);
                    let id = (#[trigger] d[j]).id;
                    &&& th.f[id as int] == Some(x.result(row, col)->Some_0 as int)
                    &&& post.ideal_regs[t].get(id) == Some(x.ideal(row, col))
                })
        })
}

pub(super) proof fn lemma_sync_exists(
    x: PfMmaCtx,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    i: int,
) -> (post: CtaState)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
    ensures
        x.step(post),
        pf_sync_frame(x, plan, i, post),
        forall|other: CtaState|
            cta_state_shapes(other, 32) && #[trigger] x.step(other) ==> other == post,
        forall|row: int, col: int|
            0 <= row < 16 && 0 <= col < 8 ==> #[trigger] pf_cell_result(x, plan, i, row, col),
{
    reveal(PfMmaCtx::dot);
    reveal(PfMmaCtx::result);
    reveal(PfMmaCtx::ideal);
    let se = x.se;
    let rc = se.rc;
    let pre = x.pre;
    let ws = mma_warp0_ws(pre);
    let r = warp::r_bank(ws.threads);
    let f = warp::f_bank(ws.threads);
    let inst = se.lines[x.pc() as int]->Inst_inst;
    lemma_operands(x, plan, i);
    assert forall|row: int, col: int|
        #![trigger mma_dot(inst,r,f,row,col)]
        #![trigger pf_cell_result(x,plan,i,row,col)]
        0 <= row < 16 && 0 <= col < 8 implies pf_cell_result(x, plan, i, row, col)
        && resolve_bf16_dot(
        mma_dot(inst, r, f, row, col),
        rc.l.target_arch,
        (se.svc.mma_choices)(se.c, 0, pre.mma_ordinal[0], row, col),
    ) is Some by {
        lemma_cell(x, p, plan, i, row, col);
    }
    let post = lemma_mma_sync_step_warp(
        &rc.l,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        pre,
        x.pc(),
    );
    post
}

/// Preserve other sub-tiles using their exact physical register identities.
pub(super) open spec fn pf_sync_ghost(x: PfMmaCtx, i: int, rs: PfRingState) -> PrefetchGhost {
    let g = x.g;
    PrefetchGhost {
        ring: rs,
        acc_steps: Seq::new(
            32,
            |a: int|
                g.acc_steps[a] + if a / 4 == i % 8 {
                    1nat
                } else {
                    0nat
                },
        ),
        acc_words: Seq::new(
            32,
            |t: int|
                Seq::new(
                    32,
                    |a: int|
                        {
                            let (row, col) = cd_coord(t, a % 4);
                            if a / 4 == i % 8 {
                                x.result(row, col)->Some_0 as int
                            } else {
                                g.acc_words[t][a]
                            }
                        },
                ),
        ),
        acc_ideals: Seq::new(
            32,
            |t: int|
                Seq::new(
                    32,
                    |a: int|
                        {
                            let (row, col) = cd_coord(t, a % 4);
                            if a / 4 == i % 8 {
                                x.ideal(row, col)
                            } else {
                                g.acc_ideals[t][a]
                            }
                        },
                ),
        ),
        ..g
    }
}

pub(super) open spec fn pf_reg_ok(
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    post: CtaState,
    t: int,
    a: int,
) -> bool {
    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    let reg = plan.acc_regs()[a];
    &&& spec_current_f(post.threads[t], reg) == Ok(g.acc_words[t][a])
    &&& ideal_reg(post.threads[t], iv, reg) == Some(g.acc_ideals[t][a])
    &&& (g.acc_steps[a] > 0 ==> iv.regs.get(reg.id) == Some(g.acc_ideals[t][a]))
}

proof fn lemma_register_before(x: PfMmaCtx, plan: &PrefetchPlan, i: int, t: int, a: int)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        0 <= t < 32,
        0 <= a < 32,
    ensures
        pf_reg_ok(plan, x.g, x.pre, t, a),
        pf_acc_elem_ok(x.se.rc, plan, x.g, t, a),
        x.g.acc_steps[a] == 0 ==> x.g.acc_words[t][a] == 0,
{
    let rc = x.se.rc;
    let sym = plan.sym_at@[x.pc() as int];
    let ac = PfAgreeCtx {
        l: rc.l,
        place: rc.place,
        ctx: x.se.contexts[t],
        ec: pf_eval_ctx(rc, x.g, t),
    };
    let iv = IdealValues { regs: x.pre.ideal_regs[t], words: x.pre.global_ideal };
    lemma_pf_sym_extract(x.se, plan, x.g, x.pre, t);
    assert(x.pre.threads[t].pc == x.pc());
    reveal(pf_acc_regs_inv);
    assert(x.g.acc_words[t].len() == 32 && x.g.acc_ideals[t].len() == 32);
    let reg = plan.acc_regs()[a];
    assert(sym.f@[reg.id as int] == PfSymF32::Acc(a as u32));
    reveal(PfSymFile::agrees);
    assert(ac.ec.acc_has_override[a] == (x.g.acc_steps[a] > 0));
}

proof fn lemma_sync_one(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    i: int,
    post: CtaState,
    g2: PrefetchGhost,
    pos: (int, int),
)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        pf_sync_frame(x, plan, i, post),
        g2 == pf_sync_ghost(x, i, g2.ring),
        0 <= pos.0 < 32,
        0 <= pos.1 < 32,
        forall|row: int, col: int|
            0 <= row < 16 && 0 <= col < 8 ==> #[trigger] pf_cell_result(x, plan, i, row, col),
    ensures
        pf_reg_ok(plan, g2, post, pos.0, pos.1),
        pf_acc_elem_ok(x.se.rc, plan, g2, pos.0, pos.1),
        g2.acc_steps[pos.1] == 0 ==> g2.acc_words[pos.0][pos.1] == 0,
{
    let (t, a) = pos;
    let pre = x.pre;
    let d = plan.flavor->MmaScalarEpi_mma_sites@[i].d_f4;
    let reg = plan.acc_regs()[a];
    lemma_register_before(x, plan, i, t, a);
    assert(post.threads[t].f.len() == pre.threads[t].f.len());
    assert(reg.id < post.threads[t].f.len());
    if a / 4 == i % 8 {
        let j = a % 4;
        let (row, col) = cd_coord(t, j);
        assert(cd_slot(row, col) == (t, j));
        assert(pf_cell_result(x, plan, i, row, col));
        assert(d[j] == reg && x.g.acc_steps[a] == 4 * x.g.ring.cons_k + i / 8);
        assert(post.ideal_regs[t].get(reg.id) == Some(x.ideal(row, col)));
        assert(post.threads[t].f[reg.id as int] == Some(x.result(row, col)->Some_0 as int));
        assert(pf_acc_elem_ok(x.se.rc, plan, g2, t, a));
        assert(Storage::F32.finite(g2.acc_words[t][a])) by {
            reveal(pf_acc_val_ok);
        }
    } else {
        assert forall|j: int| 0 <= j < 4 implies (#[trigger] d[j]).id != reg.id by {
            assert(d[j] == plan.acc_regs()[4 * (i % 8) + j]);
        }
        assert(post.threads[t].f[reg.id as int] == pre.threads[t].f[reg.id as int]);
        assert(post.ideal_regs[t].get(reg.id) == pre.ideal_regs[t].get(reg.id));
    }
}

pub(super) proof fn lemma_sync_regs(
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
        forall|row: int, col: int|
            0 <= row < 16 && 0 <= col < 8 ==> #[trigger] pf_cell_result(x, plan, i, row, col),
    ensures
        pf_acc_regs_inv(x.se, plan, g2, post),
        forall|t: int, a: int|
            0 <= t < 32 && 0 <= a < 32 ==> #[trigger] pf_reg_ok(plan, g2, post, t, a),
{
    assert forall|t: int, a: int|
        #![trigger pf_reg_ok(plan,g2,post,t,a)]
        #![trigger g2.acc_words[t],g2.acc_steps[a]]
        0 <= t < 32 && 0 <= a < 32 implies pf_reg_ok(plan, g2, post, t, a) && pf_acc_elem_ok(
        x.se.rc,
        plan,
        g2,
        t,
        a,
    ) && (g2.acc_steps[a] == 0 ==> g2.acc_words[t][a] == 0) by {
        lemma_sync_one(x, plan, i, post, g2, (t, a));
    }
    assert(pf_acc_regs_inv(x.se, plan, g2, post)) by {
        reveal(pf_acc_regs_inv);
        assert(x.se.rc.lay.num_threads == 32 && x.se.rc.lay.num_acc() == 32);
    }
}

} // verus!
