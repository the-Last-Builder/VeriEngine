//! Scan the pure instructions before return in either epilogue.
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Append the pure epilogue suffix and the symbolic state at its return.
pub(super) fn pf_extract_epi_return(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
) -> (out: Option<usize>)
    requires
        start <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let ret_pc = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= ret_pc < lines@.len()
            &&& lines@[ret_pc as int] == FlatPtxLine::Ret
            &&& sa.len() == ret_pc + 1
            &&& sa[start as int] == cur_in
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k <= ret_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& (forall|q: int|
                start <= q < ret_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    sa[q + 1],
                ))
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lines.len()
        invariant
            start <= pc <= lines@.len(),
            old(sym_at)@.len() == start && sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|j: int| 0 <= j < start ==> sym_at@[j] == old(sym_at)@[j],
            forall|j: int| start <= j < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[j], p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            forall|q: int|
                start <= q < pc ==> pf_pure_line_ok(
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
        decreases lines@.len() - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Ret) {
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
    if pc >= lines.len() || !matches!(lines[pc], FlatPtxLine::Ret) {
        return None;
    }
    sym_at.push(cur);
    Some(pc)
}

} // verus!
