//! Extract the fence, issue sequence and commit of one WGMMA group.
use super::prefetch_extract_body_aux::*;
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

type PfWgmmaIssues = (usize, Vec<usize>, Vec<Reg64>, Vec<Reg64>, usize, PfSymFile);

/// Extract `WgmmaFence`, 4 `WgmmaMmaAsyncSsBf16` issues, and `WgmmaCommitGroup`.
pub(super) fn pf_extract_wgmma_issues(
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
) -> (out: Option<PfWgmmaIssues>)
    requires
        body_lo < lim <= lines@.len(),
        old(sym_at)@.len() == body_lo,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() <= u32::MAX as usize && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let (fence_pc, issue_pcs, desc_a_regs, desc_b_regs, commit_pc, after_commit) =
                out->Some_0;
            let sa = final(sym_at)@;
            &&& body_lo <= fence_pc < commit_pc && commit_pc + 1 < lim
            &&& sa.len() == commit_pc + 1
            &&& pf_sym_dims_ok(after_commit, p)
            &&& pf_sym_subsumes(sa[commit_pc as int], after_commit)
            &&& (forall|k: int| 0 <= k < body_lo ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| body_lo <= k <= commit_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[body_lo as int] == cur_in
            &&& issue_pcs@.len() == 4 && desc_a_regs@.len() == 4 && desc_b_regs@.len() == 4
            &&& (forall|pc: int|
                body_lo <= pc < fence_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[fence_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
            &&& pf_sym_subsumes(sa[fence_pc as int], sa[fence_pc as int + 1])
            &&& pf_f_exact_acc(sa[fence_pc as int], acc_regs@)
            &&& (forall|ks: int|
                0 <= ks < 4 ==> {
                    let ipc = #[trigger] issue_pcs@[ks] as int;
                    let da = desc_a_regs@[ks];
                    let db = desc_b_regs@[ks];
                    &&& fence_pc < ipc < commit_pc
                    &&& (ks > 0 ==> issue_pcs@[ks - 1] < ipc)
                    &&& (lines@[ipc] matches FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                            n_dim,
                            d_regs,
                            desc_a,
                            desc_b,
                            scale_d,
                            trans_a,
                            trans_b,
                        },
                    } && n_dim == lay.tile_n && d_regs@ == acc_regs@ && desc_a == da && desc_b == db
                        && scale_d && !trans_a && !trans_b)
                    &&& (da.id as int) < sa[ipc].rd@.len() && (db.id as int) < sa[ipc].rd@.len()
                    &&& sa[ipc].rd@[da.id as int] == (PfSymU64::GmmaDesc {
                        region: lay.arena_region,
                        slot_kind: 1,
                        stride: lay.slot_stride,
                        off: 0,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& sa[ipc].rd@[db.id as int] == (PfSymU64::GmmaDesc {
                        region: lay.arena_region,
                        slot_kind: 1,
                        stride: lay.slot_stride,
                        off: lay.b_off,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& pf_f_exact_acc(sa[ipc], acc_regs@)
                    &&& pf_sym_subsumes(sa[ipc], sa[ipc + 1])
                })
            &&& (forall|pc: int|
                fence_pc < pc < commit_pc && !(exists|ks: int|
                    0 <= ks < 4 && #[trigger] issue_pcs@[ks] == pc) ==> pf_pure_line_ok(
                    l,
                    *env,
                    lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            })
        },
{
    let mut pc = body_lo;
    let mut cur = cur_in;
    while pc < lim
        invariant
            body_lo <= pc <= lim <= lines@.len(),
            old(sym_at)@.len() == body_lo,
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < body_lo ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| body_lo <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            body_lo < pc ==> sym_at@[body_lo as int] == cur_in,
            body_lo == pc ==> cur == cur_in,
            forall|q: int|
                body_lo <= q < pc ==> pf_pure_line_ok(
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }) {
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
    if pc >= lim || !matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
        || !pf_check_f_exact_acc(&cur, acc_regs) {
        return None;
    }
    let fence_pc = pc;
    let after_fence = cur.clone_file();
    sym_at.push(cur);
    cur = after_fence;
    pc += 1;
    let mut issue_pcs: Vec<usize> = Vec::with_capacity(4);
    let mut desc_a_regs: Vec<Reg64> = Vec::with_capacity(4);
    let mut desc_b_regs: Vec<Reg64> = Vec::with_capacity(4);
    let ghost snap1 = sym_at@;
    proof {
        reveal(pf_wgmma_pure_except);
        assert(forall|k: int| 0 <= k < body_lo ==> snap1[k] == old(sym_at)@[k]);
        assert(forall|k: int| body_lo <= k <= fence_pc ==> pf_sym_dims_ok(#[trigger] snap1[k], p));
        assert(snap1[body_lo as int] == cur_in);
    }
    while pc < lim
        invariant
            body_lo <= fence_pc < pc <= lim <= lines@.len(),
            old(sym_at)@.len() == body_lo,
            sym_at@.len() == pc,
            snap1.len() == fence_pc + 1,
            pf_sym_dims_ok(cur, p),
            acc_regs@.len() <= u32::MAX as usize && p.reg_f_count <= u32::MAX,
            forall|k: int| 0 <= k < body_lo ==> snap1[k] == old(sym_at)@[k],
            forall|k: int| body_lo <= k <= fence_pc ==> pf_sym_dims_ok(#[trigger] snap1[k], p),
            snap1[body_lo as int] == cur_in,
            forall|k: int| 0 <= k <= fence_pc ==> sym_at@[k] == snap1[k],
            forall|k: int| fence_pc < k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            pc == fence_pc + 1 ==> pf_sym_subsumes(sym_at@[fence_pc as int], cur),
            pc > fence_pc + 1 ==> pf_sym_subsumes(
                sym_at@[fence_pc as int],
                sym_at@[fence_pc as int + 1],
            ),
            issue_pcs@.len() <= 4 && desc_a_regs@.len() == issue_pcs@.len() && desc_b_regs@.len()
                == issue_pcs@.len(),
            forall|ks: int|
                0 <= ks < issue_pcs@.len() ==> {
                    let ipc = #[trigger] issue_pcs@[ks] as int;
                    let da = desc_a_regs@[ks];
                    let db = desc_b_regs@[ks];
                    &&& fence_pc < ipc < pc
                    &&& (ks > 0 ==> issue_pcs@[ks - 1] < ipc)
                    &&& (lines@[ipc] matches FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                            n_dim,
                            d_regs,
                            desc_a,
                            desc_b,
                            scale_d,
                            trans_a,
                            trans_b,
                        },
                    } && n_dim == lay.tile_n && d_regs@ == acc_regs@ && desc_a == da && desc_b == db
                        && scale_d && !trans_a && !trans_b)
                    &&& (da.id as int) < sym_at@[ipc].rd@.len()
                    &&& (db.id as int) < sym_at@[ipc].rd@.len()
                    &&& sym_at@[ipc].rd@[da.id as int] == (PfSymU64::GmmaDesc {
                        region: lay.arena_region,
                        slot_kind: 1,
                        stride: lay.slot_stride,
                        off: 0,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& sym_at@[ipc].rd@[db.id as int] == (PfSymU64::GmmaDesc {
                        region: lay.arena_region,
                        slot_kind: 1,
                        stride: lay.slot_stride,
                        off: lay.b_off,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& pf_f_exact_acc(sym_at@[ipc], acc_regs@)
                    &&& pf_sym_subsumes(
                        sym_at@[ipc],
                        if ipc + 1 == pc {
                            cur
                        } else {
                            sym_at@[ipc + 1]
                        },
                    )
                },
            pf_wgmma_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                issue_pcs@,
                fence_pc as int,
                pc as int,
                cur,
            ),
        decreases lim - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup }) {
            break;
        }
        if let FlatPtxLine::Inst {
            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                n_dim,
                ref d_regs,
                desc_a,
                desc_b,
                scale_d,
                trans_a,
                trans_b,
            },
        } = lines[pc] {
            let ks = issue_pcs.len();
            if ks >= 4 || n_dim != lay.tile_n || !scale_d || trans_a || trans_b || !eq_regf32_slice(
                d_regs,
                acc_regs,
            ) || (desc_a.id as usize) >= cur.rd.len() || (desc_b.id as usize) >= cur.rd.len()
                || !eq_pf_u64(
                cur.rd[desc_a.id as usize],
                PfSymU64::GmmaDesc {
                    region: lay.arena_region,
                    slot_kind: 1,
                    stride: lay.slot_stride,
                    off: 0,
                    sub_off: (32 * ks) as u32,
                },
            ) || !eq_pf_u64(
                cur.rd[desc_b.id as usize],
                PfSymU64::GmmaDesc {
                    region: lay.arena_region,
                    slot_kind: 1,
                    stride: lay.slot_stride,
                    off: lay.b_off,
                    sub_off: (32 * ks) as u32,
                },
            ) || !pf_check_f_exact_acc(&cur, acc_regs) {
                return None;
            }
            let next = cur.clone_file();
            proof {
                lemma_wgmma_pure_push_issue(
                    l,
                    *env,
                    PfScanPrefix { lines: lines@, sa: sym_at@, lo: fence_pc, pc, cur },
                    issue_pcs@,
                    next,
                );
            }
            issue_pcs.push(pc);
            desc_a_regs.push(desc_a);
            desc_b_regs.push(desc_b);
            sym_at.push(cur);
            cur = next;
        } else {
            let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
            proof {
                reveal(pf_pure_line_ok);
                lemma_wgmma_pure_push_pure(
                    l,
                    *env,
                    PfScanPrefix { lines: lines@, sa: sym_at@, lo: fence_pc, pc, cur },
                    issue_pcs@,
                    next,
                );
            }
            sym_at.push(cur);
            cur = next;
        }
        pc += 1;
    }
    if pc >= lim || pc + 1 >= lim
        || !matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
        || issue_pcs.len() != 4 {
        return None;
    }
    let commit_pc = pc;
    let after_commit = cur.clone_file();
    sym_at.push(cur);
    proof {
        reveal(pf_wgmma_pure_except);
        assert forall|k: int| 0 <= k < body_lo implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == snap1[k]);
        }
        assert forall|k: int| body_lo <= k <= commit_pc implies pf_sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k <= fence_pc {
                assert(sym_at@[k] == snap1[k]);
            }
        }
        assert forall|q: int| body_lo <= q < fence_pc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
        ) by {
            assert(sym_at@[q] == snap1[q] && sym_at@[q + 1] == snap1[q + 1]);
        }
        assert(sym_at@[body_lo as int] == snap1[body_lo as int]);
    }
    Some((fence_pc, issue_pcs, desc_a_regs, desc_b_regs, commit_pc, after_commit))
}

} // verus!
