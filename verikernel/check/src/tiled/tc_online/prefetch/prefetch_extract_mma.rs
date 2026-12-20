//! Verified executable Blackwell `sm_120a` compute-body driver
//! (`pf_extract_mma_body`), looping 4 K-steps via `pf_extract_mma_kstep`
//! and scanning pure lines up to `MbarrierArrive`.
use super::prefetch_extract_body_aux::*;
use super::prefetch_extract_mma_kstep::*;
use super::prefetch_extract_mma_sites::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Extract complete Blackwell `MmaScalarEpi` compute zone `[body_lo .. arrive_empty_pc]`.
pub(super) fn pf_extract_mma_body(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    body_lo: usize,
    lim: usize,
    cur_in: PfSymFile,
) -> (out: Option<PfMmaBodyOut>)
    requires
        body_lo < lim <= lines@.len() <= usize::MAX,
        old(sym_at)@.len() == body_lo,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            &&& body_lo <= o.arrive_empty_pc < lim
            &&& sa.len() == o.arrive_empty_pc
            &&& pf_sym_dims_ok(o.cur_at_arrive, p)
            &&& (forall|k: int| 0 <= k < body_lo ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                body_lo <= k < o.arrive_empty_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[body_lo as int] == cur_in
            &&& o.ld_sites@.len() == 16 && o.mma_sites@.len() == 32
            &&& (forall|i: int|
                0 <= i < 16 ==> {
                    let ld = #[trigger] o.ld_sites@[i];
                    &&& body_lo <= ld.pc && ld.pc + 1 < o.arrive_empty_pc
                    &&& (i > 0 ==> o.ld_sites@[i - 1].pc < ld.pc)
                    &&& pf_ld_site_ok(*lay, lines@, sa[ld.pc as int], sa[ld.pc as int + 1], ld, i)
                })
            &&& (forall|i: int|
                0 <= i < 32 ==> {
                    let mm = #[trigger] o.mma_sites@[i];
                    let k0 = pf_mma_k0(i);
                    &&& body_lo <= mm.pc < o.arrive_empty_pc
                    &&& o.ld_sites@[4 * k0 + 3].pc < mm.pc
                    &&& (k0 < 3 ==> mm.pc < o.ld_sites@[4 * (k0 + 1)].pc)
                    &&& (i > 0 ==> o.mma_sites@[i - 1].pc < mm.pc)
                    &&& pf_mma_site_ok(
                        lines@,
                        sa[mm.pc as int],
                        if mm.pc + 1 == o.arrive_empty_pc {
                            o.cur_at_arrive
                        } else {
                            sa[mm.pc as int + 1]
                        },
                        acc_regs@,
                        o.ld_sites@[pf_mma_a_idx(i)],
                        o.ld_sites@[pf_mma_b_idx(i)],
                        mm,
                        i,
                    )
                })
            &&& (forall|pc: int|
                body_lo <= pc < o.arrive_empty_pc && !(exists|i: int|
                    0 <= i < 16 && #[trigger] o.ld_sites@[i].pc == pc) && !(exists|i: int|
                    0 <= i < 32 && #[trigger] o.mma_sites@[i].pc == pc) ==> pf_pure_line_ok(
                    l,
                    *env,
                    lines@[pc],
                    sa[pc],
                    if pc + 1 == o.arrive_empty_pc {
                        o.cur_at_arrive
                    } else {
                        sa[pc + 1]
                    },
                ))
            &&& (forall|ks: int, p_idx: int, pc: int, k: int|
                #![trigger o.ld_sites@[4 * ks + p_idx].dst_r4[k], lines@[pc]]
                0 <= ks < 4 && 0 <= p_idx < 4 && 0 <= k < 4 && o.ld_sites@[4 * ks + p_idx].pc < pc
                    < o.mma_sites@[8 * ks + 7].pc ==> {
                    let rid = o.ld_sites@[4 * ks + p_idx].dst_r4[k].id;
                    match lines@[pc] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                })
            &&& lines@[o.arrive_empty_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: o.arrive_empty_target },
            })
        },
{
    let mut ld_sites: Vec<PfLdSite> = Vec::with_capacity(16);
    let mut mma_sites: Vec<PfMmaSite> = Vec::with_capacity(32);
    let mut pc = body_lo;
    let mut cur = cur_in;
    let mut ks: u32 = 0;
    proof {
        assert(pf_mma_sites_inv(
            *lay,
            lines@,
            sym_at@,
            acc_regs@,
            ld_sites@,
            mma_sites@,
            body_lo,
            pc,
            cur,
        )) by {
            reveal(pf_mma_sites_inv);
        }
        assert(pf_mma_pure_except(
            l,
            *env,
            lines@,
            sym_at@,
            ld_sites@,
            mma_sites@,
            body_lo as int,
            pc as int,
            cur,
        )) by {
            reveal(pf_mma_pure_except);
        }
        assert(pf_mma_noclobs_inv(lines@, ld_sites@, mma_sites@, 0)) by {
            reveal(pf_mma_noclobs_inv);
        }
    }
    while ks < 4
        invariant
            0 <= ks <= 4,
            body_lo <= pc <= lim <= lines@.len() <= usize::MAX,
            old(sym_at)@.len() == body_lo && sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
            forall|k: int| 0 <= k < body_lo ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| body_lo <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            ks == 0 ==> pc == body_lo && cur == cur_in,
            ks > 0 ==> body_lo < pc && sym_at@[body_lo as int] == cur_in && mma_sites@[8 * (
            ks as int) - 1].pc + 1 == pc,
            ld_sites@.len() == 4 * (ks as int) && mma_sites@.len() == 8 * (ks as int),
            pf_mma_sites_inv(
                *lay,
                lines@,
                sym_at@,
                acc_regs@,
                ld_sites@,
                mma_sites@,
                body_lo,
                pc,
                cur,
            ),
            pf_mma_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                ld_sites@,
                mma_sites@,
                body_lo as int,
                pc as int,
                cur,
            ),
            pf_mma_noclobs_inv(lines@, ld_sites@, mma_sites@, ks as int),
        decreases 4 - ks,
    {
        let ghost old_lds = ld_sites@;
        let ghost old_mmas = mma_sites@;
        let (next_pc, next_cur) = pf_extract_mma_kstep(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            &mut ld_sites,
            &mut mma_sites,
            acc_regs,
            ks,
            body_lo,
            pc,
            lim,
            cur,
        )?;
        proof {
            assert(pf_mma_noclobs_inv(lines@, ld_sites@, mma_sites@, ks as int + 1)) by {
                reveal(pf_mma_noclobs_inv);
                assert forall|k0: int, pi: int, q: int, j: int|
                    #![trigger ld_sites@[4 * k0 + pi].dst_r4[j], lines@[q]]
                    0 <= k0 < ks as int + 1 && 0 <= pi < 4 && 0 <= j < 4 && ld_sites@[4 * k0
                        + pi].pc < q < mma_sites@[8 * k0 + 7].pc implies {
                    let rid = ld_sites@[4 * k0 + pi].dst_r4[j].id;
                    match lines@[q] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                } by {
                    if k0 < ks as int {
                        assert(ld_sites@[4 * k0 + pi] == old_lds[4 * k0 + pi]);
                        assert(mma_sites@[8 * k0 + 7] == old_mmas[8 * k0 + 7]);
                    }
                }
            }
        }
        pc = next_pc;
        cur = next_cur;
        ks += 1;
    }
    let ghost snap_end = sym_at@;
    let ghost pc_end = pc;
    let ghost cur_end = cur;
    while pc < lim
        invariant
            body_lo < pc_end <= pc <= lim <= lines@.len(),
            old(sym_at)@.len() == body_lo && sym_at@.len() == pc && snap_end.len() == pc_end,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < body_lo ==> snap_end[k] == old(sym_at)@[k],
            forall|k: int| body_lo <= k < pc_end ==> pf_sym_dims_ok(#[trigger] snap_end[k], p),
            snap_end[body_lo as int] == cur_in,
            forall|k: int| 0 <= k < pc_end ==> sym_at@[k] == snap_end[k],
            forall|k: int| pc_end <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            pc == pc_end ==> cur == cur_end,
            pc > pc_end ==> sym_at@[pc_end as int] == cur_end,
            forall|q: int|
                pc_end <= q < pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == pc {
                        cur
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases lim - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { .. } }) {
            break;
        }
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    if pc >= lim {
        return None;
    }
    let arrive_empty_target = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => target,
        _ => return None,
    };
    proof {
        assert forall|k: int| 0 <= k < body_lo implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == snap_end[k]);
        }
        assert forall|k: int| body_lo <= k < pc implies pf_sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < pc_end {
                assert(sym_at@[k] == snap_end[k]);
            }
        }
        assert(sym_at@[body_lo as int] == snap_end[body_lo as int]);
        let step = PfScanStep {
            lines: lines@,
            before: snap_end,
            after: sym_at@,
            lo: body_lo,
            pc: pc_end,
            cur: cur_end,
            next: cur,
        };
        lemma_mma_finish_sites(*lay, step, acc_regs@, ld_sites@, mma_sites@, pc);
        lemma_mma_finish_pure(l, *env, step, ld_sites@, mma_sites@, pc);
        reveal(pf_mma_noclobs_inv);
    }
    Some(
        PfMmaBodyOut {
            ld_sites,
            mma_sites,
            arrive_empty_pc: pc,
            arrive_empty_target,
            cur_at_arrive: cur,
        },
    )
}

} // verus!
