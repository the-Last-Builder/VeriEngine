//! Relate the scheduled load panels and accumulator slots to the physical warp banks.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_mma_load::*;
use super::prefetch_step_mma_sites::*;
use crate::tiled::pipeline::cta_mma_inv::*;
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

pub(super) open spec fn pf_extra(mm: Seq<PfMmaSite>, pc: nat, ai: int) -> nat {
    let sub = ai / 4;
    (if mm[sub].pc < pc {
        1nat
    } else {
        0nat
    }) + (if mm[8 + sub].pc < pc {
        1nat
    } else {
        0nat
    }) + (if mm[16 + sub].pc < pc {
        1nat
    } else {
        0nat
    }) + (if mm[24 + sub].pc < pc {
        1nat
    } else {
        0nat
    })
}

pub(super) open spec fn pf_sync_at(x: PfMmaCtx, plan: &PrefetchPlan, i: int) -> bool {
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let m = plan.flavor->MmaScalarEpi_mma_sites@[i];
    let base = 4 * (i % 8);
    let acc = plan.acc_regs();
    let a = ld[4 * (i / 8) + (i % 8) / 4];
    let b = ld[4 * (i / 8) + 2 + (i % 4) / 2];
    &&& 0 <= i < 32 && m.pc == x.pc() && m.ks == i / 8 && m.mp == (i % 8) / 4 && m.np == i % 4
    &&& x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MmaSyncBf16M16N8K16 {
            d_f4: m.d_f4,
            c_f4: m.d_f4,
            a_r4: m.a_r4,
            b_r2: m.b_r2,
        },
    })
    &&& m.a_r4 == a.dst_r4
    &&& (forall|j: int| 0 <= j < 2 ==> #[trigger] m.b_r2[j] == b.dst_r4[2 * j + i % 2])
    &&& (forall|j: int| 0 <= j < 4 ==> #[trigger] m.d_f4[j] == acc[base + j])
    &&& pf_f_exact_acc(plan.sym_at@[x.pc() as int], acc)
    &&& (forall|j: int|
        0 <= j < 4 ==> #[trigger] x.g.acc_steps[base + j] == 4 * x.g.ring.cons_k + i / 8)
    &&& pf_fragment(x.se.rc, x.g.ring.cons_k, x.pre, a, i / 8, (i % 8) / 4)
    &&& pf_fragment(x.se.rc, x.g.ring.cons_k, x.pre, b, i / 8, 2 + (i % 4) / 2)
}

proof fn lemma_sync_tags(se: PfStepEnv, plan: &PrefetchPlan, i: int)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        plan.flavor is MmaScalarEpi,
        0 <= i < 32,
    ensures
        ({
            let ld = plan.flavor->MmaScalarEpi_ld_sites@;
            let m = plan.flavor->MmaScalarEpi_mma_sites@[i];
            let ks = (i / 8) as u32;
            let mp = ((i % 8) / 4) as u32;
            let np = ((i % 8) % 4) as u32;
            let base = 4 * (i % 8);
            let acc = plan.flavor->MmaScalarEpi_acc_regs@;
            let a = ld[4 * (ks as int) + mp as int];
            let b = ld[4 * (ks as int) + 2 + (np as int) / 2];
            &&& m.ks == ks && m.mp == mp && m.np == np
            &&& se.lines[m.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: m.d_f4,
                    c_f4: m.d_f4,
                    a_r4: m.a_r4,
                    b_r2: m.b_r2,
                },
            })
            &&& m.a_r4 == a.dst_r4
            &&& m.b_r2 == if np % 2 == 0 {
                [b.dst_r4[0], b.dst_r4[2]]
            } else {
                [b.dst_r4[1], b.dst_r4[3]]
            }
            &&& m.d_f4 == [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]]
            &&& pf_f_exact_acc(plan.sym_at@[m.pc as int], acc)
        }),
{
    reveal(pf_compute_valid);
}

pub(super) proof fn lemma_live_fragment(x: PfMmaCtx, plan: &PrefetchPlan, ks: int, pi: int)
    requires
        x.ready(plan),
        0 <= ks < 4,
        0 <= pi < 4,
        pf_comp_bounds(plan).0 < x.pc() <= pf_comp_bounds(plan).1,
        plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi].pc < x.pc()
            <= plan.flavor->MmaScalarEpi_mma_sites@[8 * ks + 7].pc,
    ensures
        pf_fragment(
            x.se.rc,
            x.g.ring.cons_k,
            x.pre,
            plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi],
            ks,
            pi,
        ),
{
    reveal(pf_acc_mma_inv);
    assert(plan.flavor->MmaScalarEpi_ld_sites@[4 * ks + pi].pc < x.pc());
}

pub(super) proof fn lemma_sync_at(x: PfMmaCtx, plan: &PrefetchPlan, i: int)
    requires
        x.ready(plan),
        0 <= i < 32,
        plan.flavor->MmaScalarEpi_mma_sites@[i].pc == x.pc(),
    ensures
        pf_sync_at(x, plan, i),
{
    lemma_sync_tags(x.se, plan, i);
    assert((i % 8) % 4 == i % 4 && (i % 4) % 2 == i % 2);
    lemma_site_order(x.se, plan);
    let mm = plan.flavor->MmaScalarEpi_mma_sites@;
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    let m = mm[i];
    let base = 4 * (i % 8);
    let b = ld[4 * (i / 8) + 2 + (i % 4) / 2];
    assert forall|j: int| 0 <= j < 2 implies #[trigger] m.b_r2[j] == b.dst_r4[2 * j + i % 2] by {
        if j != 0 {
            assert(j == 1);
        }
    }
    assert forall|j: int| 0 <= j < 4 implies #[trigger] m.d_f4[j] == plan.acc_regs()[base + j] by {
        if j != 0 && j != 1 && j != 2 {
            assert(j == 3);
        }
    }
    reveal(pf_acc_mma_inv);
    assert(ld[0].pc < x.pc() <= mm[31].pc);
    assert forall|j: int| 0 <= j < 4 implies #[trigger] x.g.acc_steps[base + j] == 4
        * x.g.ring.cons_k + i / 8 by {
        let sub = (base + j) / 4;
        assert(x.g.acc_steps[base + j] == 4 * x.g.ring.cons_k + pf_extra(mm, x.pc(), base + j));
        assert((mm[sub].pc < x.pc()) == (i / 8 > 0));
        assert((mm[8 + sub].pc < x.pc()) == (i / 8 > 1));
        assert((mm[16 + sub].pc < x.pc()) == (i / 8 > 2));
        assert((mm[24 + sub].pc < x.pc()) == (i / 8 > 3));
    }
    let ks = i / 8;
    assert(ld[4 * ks + (i % 8) / 4].pc < x.pc() <= mm[8 * ks + 7].pc);
    assert(ld[4 * ks + 2 + (i % 4) / 2].pc < x.pc());
    lemma_live_fragment(x, plan, ks, (i % 8) / 4);
    lemma_live_fragment(x, plan, ks, 2 + (i % 4) / 2);

}

pub(super) open spec fn pf_operand_half(
    x: PfMmaCtx,
    reg: Reg32,
    t: int,
    h: int,
    frag: (int, int, int),
) -> bool {
    let r = warp::r_bank(mma_warp0_ws(x.pre).threads);
    let packed = x.pre.packed_regs.subrange(0, 32);
    let (ks, pi, j) = frag;
    let (bits, ideal) = pf_ld_frag_cell(x.se.rc, x.g.ring.cons_k, ks, pi, t, j, h);
    &&& readable(r, t, reg.id)
    &&& bf16_half(r[t][reg.id as int]->Some_0, h) as int == bits
    &&& packed[t].dom().contains((reg.id, h))
    &&& packed[t][(reg.id, h)] == ideal
}

proof fn lemma_operand_half(x: PfMmaCtx, ld: PfLdSite, t: int, h: int, frag: (int, int, int))
    requires
        cta_state_shapes(x.pre, 32),
        0 <= t < 32,
        0 <= frag.2 < 4,
        0 <= h < 2,
        pf_fragment(x.se.rc, x.g.ring.cons_k, x.pre, ld, frag.0, frag.1),
    ensures
        pf_operand_half(x, ld.dst_r4[frag.2], t, h, frag),
{
    let reg = ld.dst_r4[frag.2];
    let (bits, ideal) = pf_ld_frag_cell(x.se.rc, x.g.ring.cons_k, frag.0, frag.1, t, frag.2, h);
    assert(x.pre.packed_regs[t].get((reg.id, h)) == Some(ideal));
    assert(mma_warp0_ws(x.pre).threads[t] == x.pre.threads[t]);
    assert(x.pre.packed_regs.subrange(0, 32)[t] == x.pre.packed_regs[t]);
}

pub(super) proof fn lemma_ab(x: PfMmaCtx, plan: &PrefetchPlan, i: int, t: int, j: int, h: int)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        0 <= t < 32,
        0 <= j < 4,
        0 <= h < 2,
    ensures
        ({
            let m = plan.flavor->MmaScalarEpi_mma_sites@[i];
            &&& pf_operand_half(x, m.a_r4[j], t, h, (i / 8, (i % 8) / 4, j))
            &&& (j < 2 ==> pf_operand_half(
                x,
                m.b_r2[j],
                t,
                h,
                (i / 8, 2 + (i % 4) / 2, 2 * j + i % 2),
            ))
        }),
{
    let ld = plan.flavor->MmaScalarEpi_ld_sites@;
    lemma_operand_half(x, ld[4 * (i / 8) + (i % 8) / 4], t, h, (i / 8, (i % 8) / 4, j));
    if j < 2 {
        lemma_operand_half(
            x,
            ld[4 * (i / 8) + 2 + (i % 4) / 2],
            t,
            h,
            (i / 8, 2 + (i % 4) / 2, 2 * j + i % 2),
        );
    }
}

pub(super) proof fn lemma_c(x: PfMmaCtx, plan: &PrefetchPlan, i: int, t: int, j: int)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        0 <= t < 32,
        0 <= j < 4,
    ensures
        ({
            let ws = mma_warp0_ws(x.pre);
            let f = warp::f_bank(ws.threads);
            let reg = plan.flavor->MmaScalarEpi_mma_sites@[i].d_f4[j];
            let ai = 4 * (i % 8) + j;
            &&& readable(f, t, reg.id)
            &&& f[t][reg.id as int]->Some_0 as int == x.g.acc_words[t][ai]
            &&& ideal_reg(ws.threads[t], ws.ideals[t], reg) == Some(x.g.acc_ideals[t][ai])
            &&& pf_acc_elem_ok(x.se.rc, plan, x.g, t, ai)
        }),
{
    let ai = 4 * (i % 8) + j;
    let reg = plan.flavor->MmaScalarEpi_mma_sites@[i].d_f4[j];
    assert(reg == plan.acc_regs()[ai]);
    assert(x.pre.threads[t].pc == x.pc());
    assert(mma_warp0_ws(x.pre).threads[t] == x.pre.threads[t]);
    reveal(pf_acc_regs_inv);
    assert(x.g.acc_words[t].len() == 32);
    assert(x.g.acc_steps[ai] == 4 * x.g.ring.cons_k + i / 8);
    assert(pf_acc_elem_ok(x.se.rc, plan, x.g, t, ai));
    assert(spec_current_f(x.pre.threads[t], reg) == Ok(x.g.acc_words[t][ai]));
    assert(0 <= x.g.acc_words[t][ai] < 4294967296) by {
        reveal(pf_acc_val_ok);
    }
}

pub(super) proof fn lemma_operands(x: PfMmaCtx, plan: &PrefetchPlan, i: int)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
    ensures
        ({
            let ws = mma_warp0_ws(x.pre);
            let inst = x.se.lines[x.pc() as int]->Inst_inst;
            &&& warp::warp_ready(x.se.lines, ws.threads)
            &&& mma_operands(inst, warp::r_bank(ws.threads), warp::f_bank(ws.threads))
            &&& product::ideal_inputs(inst, ws, x.pre.packed_regs.subrange(0, 32))
        }),
{
    let ws = mma_warp0_ws(x.pre);
    let r = warp::r_bank(ws.threads);
    let f = warp::f_bank(ws.threads);
    let packed = x.pre.packed_regs.subrange(0, 32);
    let m = plan.flavor->MmaScalarEpi_mma_sites@[i];
    let d = m.d_f4;
    assert(ws.threads =~= x.pre.threads);
    assert forall|a: int, b: int| 0 <= a < 4 && 0 <= b < 4 && a != b implies (#[trigger] d@[a]) != (
    #[trigger] d@[b]) by {
        assert(d[a] == plan.acc_regs()[4 * (i % 8) + a] && d[b] == plan.acc_regs()[4 * (i % 8)
            + b]);
    }
    assert(d@.no_duplicates());
    assert forall|t: int, j: int|
        #![trigger readable(r,t,m.a_r4[j].id)]
        #![trigger product::packed_pair(packed[t],m.a_r4[j].id)]
        0 <= t < 32 && 0 <= j < 4 implies {
        &&& readable(r, t, m.a_r4[j].id) && product::packed_pair(packed[t], m.a_r4[j].id)
        &&& (j < 2 ==> readable(r, t, m.b_r2[j].id) && product::packed_pair(
            packed[t],
            m.b_r2[j].id,
        ))
        &&& readable(f, t, d[j].id) && ideal_reg(ws.threads[t], ws.ideals[t], d[j]) is Some
        &&& d[j].id < f[t].len()
    } by {
        lemma_ab(x, plan, i, t, j, 0);
        lemma_ab(x, plan, i, t, j, 1);
        lemma_c(x, plan, i, t, j);
    }
}

} // verus!
