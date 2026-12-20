//! Extract the Hopper compute body through the empty-barrier arrival.
use super::prefetch_extract_body_aux::*;
pub(super) use super::prefetch_extract_body_aux::{PfMmaBodyOut, PfWgmmaBodyOut};
use super::prefetch_extract_body_issue::*;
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

/// Extract Hopper WGMMA compute zone `[body_lo .. arrive_empty_pc]`.
pub(super) fn pf_extract_wgmma_body(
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
) -> (out: Option<PfWgmmaBodyOut>)
    requires
        body_lo < lim <= lines@.len(),
        old(sym_at)@.len() == body_lo,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() <= u32::MAX as usize && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            &&& body_lo <= o.wgmma_fence_pc < o.wgmma_commit_pc < o.wgmma_wait_pc
                < o.arrive_empty_pc < lim
            &&& sa.len() == o.arrive_empty_pc
            &&& pf_sym_dims_ok(o.cur_at_arrive, p)
            &&& (forall|k: int| 0 <= k < body_lo ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                body_lo <= k < o.arrive_empty_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[body_lo as int] == cur_in
            &&& o.issue_pcs@.len() == 4 && o.desc_a_regs@.len() == 4 && o.desc_b_regs@.len() == 4
            &&& (forall|pc: int|
                body_lo <= pc < o.wgmma_fence_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[o.wgmma_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaFence,
            })
            &&& pf_sym_subsumes(sa[o.wgmma_fence_pc as int], sa[o.wgmma_fence_pc as int + 1])
            &&& pf_f_exact_acc(sa[o.wgmma_fence_pc as int], acc_regs@)
            &&& (forall|ks: int|
                0 <= ks < 4 ==> {
                    let ipc = #[trigger] o.issue_pcs@[ks] as int;
                    let da = o.desc_a_regs@[ks];
                    let db = o.desc_b_regs@[ks];
                    &&& o.wgmma_fence_pc < ipc < o.wgmma_commit_pc
                    &&& (ks > 0 ==> o.issue_pcs@[ks - 1] < ipc)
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
                o.wgmma_fence_pc < pc < o.wgmma_commit_pc && !(exists|ks: int|
                    0 <= ks < 4 && #[trigger] o.issue_pcs@[ks] == pc) ==> pf_pure_line_ok(
                    l,
                    *env,
                    lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[o.wgmma_commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            })
            &&& pf_sym_subsumes(sa[o.wgmma_commit_pc as int], sa[o.wgmma_commit_pc as int + 1])
            &&& (forall|pc: int|
                o.wgmma_commit_pc < pc < o.wgmma_wait_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines@[o.wgmma_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            })
            &&& pf_f_exact_acc(sa[o.wgmma_wait_pc as int], acc_regs@)
            &&& pf_sym_subsumes(
                sa[o.wgmma_wait_pc as int],
                if o.wgmma_wait_pc + 1 == o.arrive_empty_pc {
                    o.cur_at_arrive
                } else {
                    sa[o.wgmma_wait_pc as int + 1]
                },
            )
            &&& (forall|pc: int|
                o.wgmma_wait_pc < pc < o.arrive_empty_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    if pc + 1 == o.arrive_empty_pc {
                        o.cur_at_arrive
                    } else {
                        sa[pc + 1]
                    },
                ))
            &&& lines@[o.arrive_empty_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: o.arrive_empty_target },
            })
        },
{
    let (wgmma_fence_pc, issue_pcs, desc_a_regs, desc_b_regs, wgmma_commit_pc, after_commit) =
        pf_extract_wgmma_issues(p, l, lay, env, lines, sym_at, acc_regs, body_lo, lim, cur_in)?;
    let (wgmma_wait_pc, arrive_empty_pc, arrive_empty_target, cur_at_arrive) =
        pf_extract_wgmma_tail(
        p,
        l,
        env,
        lines,
        sym_at,
        acc_regs,
        wgmma_commit_pc,
        lim,
        after_commit,
    )?;
    Some(
        PfWgmmaBodyOut {
            wgmma_fence_pc,
            issue_pcs,
            desc_a_regs,
            desc_b_regs,
            wgmma_commit_pc,
            wgmma_wait_pc,
            arrive_empty_pc,
            arrive_empty_target,
            cur_at_arrive,
        },
    )
}

} // verus!
