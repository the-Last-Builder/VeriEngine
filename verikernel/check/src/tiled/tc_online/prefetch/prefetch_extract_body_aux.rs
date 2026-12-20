//! Output types, opaque pure-line predicate, and helpers for compute-body extraction.
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Verified structural equality for `Vec<RegF32>` views.
pub(super) fn eq_regf32_slice(a: &Vec<RegF32>, b: &Vec<RegF32>) -> (ok: bool)
    ensures
        ok == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i].id != b[i].id {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Output of `pf_extract_wgmma_body`.
pub(super) struct PfWgmmaBodyOut {
    pub wgmma_fence_pc: usize,
    pub issue_pcs: Vec<usize>,
    pub desc_a_regs: Vec<Reg64>,
    pub desc_b_regs: Vec<Reg64>,
    pub wgmma_commit_pc: usize,
    pub wgmma_wait_pc: usize,
    pub arrive_empty_pc: usize,
    pub arrive_empty_target: MbarTarget,
    pub cur_at_arrive: PfSymFile,
}

/// Output of `pf_extract_mma_body`.
pub(super) struct PfMmaBodyOut {
    pub ld_sites: Vec<PfLdSite>,
    pub mma_sites: Vec<PfMmaSite>,
    pub arrive_empty_pc: usize,
    pub arrive_empty_target: MbarTarget,
    pub cur_at_arrive: PfSymFile,
}

#[verifier::opaque]
pub open spec fn pf_wgmma_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    issues: Seq<usize>,
    lo: int,
    hi: int,
    cur: PfSymFile,
) -> bool {
    forall|q: int|
        lo < q < hi && !(exists|ks: int| 0 <= ks < issues.len() && #[trigger] issues[ks] == q)
            ==> pf_pure_line_ok(
            l,
            env,
            lines[q],
            sa[q],
            if q + 1 == hi {
                cur
            } else {
                sa[q + 1]
            },
        )
}

pub proof fn lemma_wgmma_pure_push_issue(
    l: &CoreLaunch,
    env: PfSymEnv,
    pre: PfScanPrefix,
    issues: Seq<usize>,
    next: PfSymFile,
)
    requires
        pre.lo < pre.pc && pre.sa.len() == pre.pc,
        pf_wgmma_pure_except(
            l,
            env,
            pre.lines,
            pre.sa,
            issues,
            pre.lo as int,
            pre.pc as int,
            pre.cur,
        ),
    ensures
        pf_wgmma_pure_except(
            l,
            env,
            pre.lines,
            pre.sa.push(pre.cur),
            issues.push(pre.pc),
            pre.lo as int,
            pre.pc + 1,
            next,
        ),
{
    reveal(pf_wgmma_pure_except);
    let issues2 = issues.push(pre.pc);
    assert forall|q: int|
        pre.lo < q < pre.pc + 1 && !(exists|ks: int|
            0 <= ks < issues2.len() && #[trigger] issues2[ks] == q) implies pf_pure_line_ok(
        l,
        env,
        pre.lines[q],
        pre.sa.push(pre.cur)[q],
        if q + 1 == pre.pc + 1 {
            next
        } else {
            pre.sa.push(pre.cur)[q + 1]
        },
    ) by {
        if q == pre.pc {
            assert(issues2[issues.len() as int] == pre.pc);
        } else {
            assert(!(exists|ks: int| 0 <= ks < issues.len() && #[trigger] issues[ks] == q)) by {
                if exists|ks: int| 0 <= ks < issues.len() && #[trigger] issues[ks] == q {
                    let ks = choose|ks: int| 0 <= ks < issues.len() && #[trigger] issues[ks] == q;
                    assert(issues2[ks] == q);
                }
            }
        }
    }
}

pub proof fn lemma_wgmma_pure_push_pure(
    l: &CoreLaunch,
    env: PfSymEnv,
    pre: PfScanPrefix,
    issues: Seq<usize>,
    next: PfSymFile,
)
    requires
        pre.lo < pre.pc && pre.sa.len() == pre.pc,
        pf_wgmma_pure_except(
            l,
            env,
            pre.lines,
            pre.sa,
            issues,
            pre.lo as int,
            pre.pc as int,
            pre.cur,
        ),
        pf_pure_line_ok(l, env, pre.lines[pre.pc as int], pre.cur, next),
    ensures
        pf_wgmma_pure_except(
            l,
            env,
            pre.lines,
            pre.sa.push(pre.cur),
            issues,
            pre.lo as int,
            pre.pc + 1,
            next,
        ),
{
    reveal(pf_wgmma_pure_except);
}

/// Scan pure lines in `[start .. lim)` until `WgmmaWaitGroup(0)` then `MbarrierArrive`.
pub(super) fn pf_extract_wgmma_tail(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    wgmma_commit_pc: usize,
    lim: usize,
    cur_in: PfSymFile,
) -> (out: Option<(usize, usize, MbarTarget, PfSymFile)>)
    requires
        wgmma_commit_pc + 1 < lim <= lines@.len(),
        old(sym_at)@.len() == wgmma_commit_pc + 1,
        pf_sym_dims_ok(cur_in, p),
        pf_sym_subsumes(old(sym_at)@[wgmma_commit_pc as int], cur_in),
        acc_regs@.len() <= u32::MAX as usize && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let (wait_pc, arr_pc, arr_tgt, cur_arr) = out->Some_0;
            let sa = final(sym_at)@;
            &&& wgmma_commit_pc < wait_pc < arr_pc < lim
            &&& sa.len() == arr_pc
            &&& pf_sym_dims_ok(cur_arr, p)
            &&& (forall|k: int| 0 <= k <= wgmma_commit_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                wgmma_commit_pc < k < arr_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& pf_sym_subsumes(sa[wgmma_commit_pc as int], sa[wgmma_commit_pc as int + 1])
            &&& (forall|pc: int|
                wgmma_commit_pc < pc < wait_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            })
            &&& pf_f_exact_acc(sa[wait_pc as int], acc_regs@)
            &&& pf_sym_subsumes(
                sa[wait_pc as int],
                if wait_pc + 1 == arr_pc {
                    cur_arr
                } else {
                    sa[wait_pc as int + 1]
                },
            )
            &&& (forall|pc: int|
                wait_pc < pc < arr_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    if pc + 1 == arr_pc {
                        cur_arr
                    } else {
                        sa[pc + 1]
                    },
                ))
            &&& lines@[arr_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: arr_tgt },
            })
        },
{
    let mut pc = wgmma_commit_pc + 1;
    let mut cur = cur_in;
    while pc < lim
        invariant
            wgmma_commit_pc < pc <= lim <= lines@.len(),
            old(sym_at)@.len() == wgmma_commit_pc + 1,
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k <= wgmma_commit_pc ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| wgmma_commit_pc < k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            pc == wgmma_commit_pc + 1 ==> pf_sym_subsumes(sym_at@[wgmma_commit_pc as int], cur),
            pc > wgmma_commit_pc + 1 ==> pf_sym_subsumes(
                sym_at@[wgmma_commit_pc as int],
                sym_at@[wgmma_commit_pc as int + 1],
            ),
            forall|q: int|
                wgmma_commit_pc < q < pc ==> pf_pure_line_ok(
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
        if matches!(
            lines[pc],
            FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } }
        ) {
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
    if pc >= lim
        || !matches!(
        lines[pc],
        FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } }
    )
        || !pf_check_f_exact_acc(&cur, acc_regs) {
        return None;
    }
    let wait_pc = pc;
    let after_wait = cur.clone_file();
    sym_at.push(cur);
    cur = after_wait;
    pc += 1;
    let ghost snap_w = sym_at@;
    proof {
        assert(forall|k: int| 0 <= k <= wgmma_commit_pc ==> snap_w[k] == old(sym_at)@[k]);
        assert(forall|k: int|
            wgmma_commit_pc < k <= wait_pc ==> pf_sym_dims_ok(#[trigger] snap_w[k], p));
        assert(pf_sym_subsumes(snap_w[wgmma_commit_pc as int], snap_w[wgmma_commit_pc as int + 1]));
    }
    while pc < lim
        invariant
            wgmma_commit_pc < wait_pc < pc <= lim <= lines@.len(),
            old(sym_at)@.len() == wgmma_commit_pc + 1,
            sym_at@.len() == pc,
            snap_w.len() == wait_pc + 1,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k <= wgmma_commit_pc ==> snap_w[k] == old(sym_at)@[k],
            forall|k: int|
                wgmma_commit_pc < k <= wait_pc ==> pf_sym_dims_ok(#[trigger] snap_w[k], p),
            forall|k: int| 0 <= k <= wait_pc ==> sym_at@[k] == snap_w[k],
            forall|k: int| wait_pc < k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            pc == wait_pc + 1 ==> pf_sym_subsumes(sym_at@[wait_pc as int], cur),
            pc > wait_pc + 1 ==> pf_sym_subsumes(
                sym_at@[wait_pc as int],
                sym_at@[wait_pc as int + 1],
            ),
            forall|q: int|
                wait_pc < q < pc ==> pf_pure_line_ok(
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
    let arr_tgt = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => target,
        _ => return None,
    };
    proof {
        assert forall|k: int| 0 <= k <= wgmma_commit_pc implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == snap_w[k]);
        }
        assert forall|k: int| wgmma_commit_pc < k < pc implies pf_sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k <= wait_pc {
                assert(sym_at@[k] == snap_w[k]);
            }
        }
        assert(sym_at@[wgmma_commit_pc as int] == snap_w[wgmma_commit_pc as int]
            && sym_at@[wgmma_commit_pc as int + 1] == snap_w[wgmma_commit_pc as int + 1]);
        assert forall|q: int| wgmma_commit_pc < q < wait_pc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
        ) by {
            assert(sym_at@[q] == snap_w[q] && sym_at@[q + 1] == snap_w[q + 1]);
        }
        assert(sym_at@[wait_pc as int] == snap_w[wait_pc as int]);
    }
    Some((wait_pc, pc, arr_tgt, cur))
}

} // verus!
