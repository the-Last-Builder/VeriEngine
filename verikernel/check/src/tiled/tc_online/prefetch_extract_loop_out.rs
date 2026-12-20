//! Loop control and compute witnesses returned by the main loop extractor.
use super::prefetch_extract_loop_prod::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Compact WGMMA compute-body sites (moving `cur_at_arrive` directly into `sym_at`).
pub(super) struct PfWgmmaSites {
    pub wgmma_fence_pc: usize,
    pub issue_pcs: Vec<usize>,
    pub desc_a_regs: Vec<Reg64>,
    pub desc_b_regs: Vec<Reg64>,
    pub wgmma_commit_pc: usize,
    pub wgmma_wait_pc: usize,
}

/// Compact MMA compute-body sites (moving `cur_at_arrive` directly into `sym_at`).
pub(super) struct PfMmaSites {
    pub ld_sites: Vec<PfLdSite>,
    pub mma_sites: Vec<PfMmaSite>,
}

/// Compute-body extraction result (either Hopper WGMMA or Blackwell MMA).
pub(super) enum PfBodyKind {
    Wgmma(PfWgmmaSites),
    Mma(PfMmaSites),
}

/// Complete output of `pf_extract_loop`.
pub(super) struct PfLoopOut {
    pub loop_br_pc: usize,
    pub loop_br_pred: Pred,
    pub prod: PfLoopProdSites,
    pub wait_full_lbl_pc: usize,
    pub wait_full_pc: usize,
    pub wait_full_target: MbarTarget,
    pub wait_full_par: ParityOperand,
    pub wait_full_pred: Pred,
    pub arrive_empty_pc: usize,
    pub arrive_empty_target: MbarTarget,
    pub loop_back_pc: usize,
    pub loop_exit_pc: usize,
    pub acc_regs: Vec<RegF32>,
    pub body: PfBodyKind,
    pub cur_at_exit: PfSymFile,
}

/// Opaque control-flow part of `pf_loop_out_ok`.
#[verifier::opaque]
pub(super) open spec fn pf_loop_ctrl_out_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    loop_hdr_pc: usize,
    o: PfLoopOut,
) -> bool {
    let pr = o.prod;
    &&& exists|hlbl: u32|
        lines[loop_hdr_pc as int] == (FlatPtxLine::Label { id: hlbl }) && spec_find_label(
            lines,
            hlbl,
        ) == Some(loop_hdr_pc as nat) && lines[o.loop_back_pc as int] == (FlatPtxLine::Branch {
            target_label: hlbl,
        })
    &&& (forall|pc: int|
        loop_hdr_pc <= pc < o.loop_br_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (o.loop_br_pred.id as int) < sa[o.loop_br_pc as int].p@.len()
    &&& sa[o.loop_br_pc as int].p@[o.loop_br_pred.id as int] == PfSymPred::LoopCond
    &&& pf_branch_if_neg(lines, o.loop_br_pc as int, o.loop_br_pred, o.loop_exit_pc as int)
    &&& pf_sym_subsumes(sa[o.loop_br_pc as int], sa[o.loop_br_pc as int + 1])
    &&& pf_sym_subsumes(sa[o.loop_br_pc as int], o.cur_at_exit)
    &&& pf_loop_prod_ok(
        l,
        lay,
        env,
        lines,
        sa,
        pr,
        (o.loop_br_pc + 1) as usize,
        sa[pr.outer_join_pc as int + 1],
    )
    &&& (forall|pc: int|
        pr.outer_join_pc < pc < o.wait_full_lbl_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (exists|lbl: u32|
        lines[o.wait_full_lbl_pc as int] == (FlatPtxLine::Label { id: lbl }) && spec_find_label(
            lines,
            lbl,
        ) == Some(o.wait_full_lbl_pc as nat) && lines[o.wait_full_lbl_pc as int + 2] == (
        FlatPtxLine::BranchIf { pred: o.wait_full_pred, negated: true, target_label: lbl }))
    &&& lines[o.wait_full_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity {
            target: o.wait_full_target,
            parity: o.wait_full_par,
            pred: o.wait_full_pred,
        },
    })
    &&& (o.wait_full_pred.id as int) < sa[o.wait_full_pc as int].p@.len()
    &&& pf_sym_subsumes(sa[o.wait_full_lbl_pc as int], sa[o.wait_full_pc as int])
    &&& (forall|i: int|
        0 <= i < sa[o.wait_full_pc as int].r@.len() ==> (#[trigger] sa[o.wait_full_pc as int
            + 1].r@[i]) == sa[o.wait_full_pc as int].r@[i])
    &&& (forall|i: int|
        0 <= i < sa[o.wait_full_pc as int].rd@.len() ==> (#[trigger] sa[o.wait_full_pc as int
            + 1].rd@[i]) == sa[o.wait_full_pc as int].rd@[i])
    &&& (forall|i: int|
        0 <= i < sa[o.wait_full_pc as int].f@.len() ==> (#[trigger] sa[o.wait_full_pc as int
            + 1].f@[i]) == sa[o.wait_full_pc as int].f@[i])
    &&& (forall|i: int|
        0 <= i < sa[o.wait_full_pc as int].p@.len() ==> (#[trigger] sa[o.wait_full_pc as int
            + 1].p@[i]) == if i == o.wait_full_pred.id as int {
            PfSymPred::Unknown
        } else {
            sa[o.wait_full_pc as int].p@[i]
        })
    &&& pf_sym_subsumes(sa[o.wait_full_pc as int + 1], sa[o.wait_full_lbl_pc as int])
    &&& pf_sym_subsumes(sa[o.wait_full_pc as int + 1], sa[o.wait_full_pc as int + 2])
    &&& pf_mbar_matches(sa[o.wait_full_pc as int], o.wait_full_target, lay.full_region, 1, 8, 0)
    &&& (o.wait_full_par matches ParityOperand::Reg { reg } && (reg.id as int)
        < sa[o.wait_full_pc as int].r@.len() && sa[o.wait_full_pc as int].r@[reg.id as int]
        == PfSymU32::CPar)
    &&& lines[o.arrive_empty_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: o.arrive_empty_target },
    })
    &&& pf_mbar_matches(
        sa[o.arrive_empty_pc as int],
        o.arrive_empty_target,
        lay.empty_region,
        1,
        8,
        0,
    )
    &&& pf_sym_subsumes(sa[o.arrive_empty_pc as int], sa[o.arrive_empty_pc as int + 1])
    &&& (forall|pc: int|
        o.arrive_empty_pc < pc < o.loop_back_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
}

/// Opaque compute-body part of `pf_loop_out_ok`.
#[verifier::opaque]
pub(super) open spec fn pf_loop_body_out_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    o: PfLoopOut,
) -> bool {
    match o.body {
        PfBodyKind::Wgmma(w) => {
            &&& o.wait_full_pc + 2 <= w.wgmma_fence_pc < w.wgmma_commit_pc < w.wgmma_wait_pc
                < o.arrive_empty_pc
            &&& w.issue_pcs@.len() == 4 && w.desc_a_regs@.len() == 4 && w.desc_b_regs@.len() == 4
            &&& (forall|pc: int|
                o.wait_full_pc + 2 <= pc < w.wgmma_fence_pc ==> pf_pure_line_ok(
                    l,
                    env,
                    #[trigger] lines[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines[w.wgmma_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaFence,
            })
            &&& pf_sym_subsumes(sa[w.wgmma_fence_pc as int], sa[w.wgmma_fence_pc as int + 1])
            &&& pf_f_exact_acc(sa[w.wgmma_fence_pc as int], o.acc_regs@)
            &&& (forall|ks: int|
                0 <= ks < 4 ==> {
                    let ipc = #[trigger] w.issue_pcs@[ks] as int;
                    let da = w.desc_a_regs@[ks];
                    let db = w.desc_b_regs@[ks];
                    &&& w.wgmma_fence_pc < ipc < w.wgmma_commit_pc
                    &&& (ks > 0 ==> w.issue_pcs@[ks - 1] < ipc)
                    &&& (lines[ipc] matches FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                            n_dim,
                            d_regs,
                            desc_a,
                            desc_b,
                            scale_d,
                            trans_a,
                            trans_b,
                        },
                    } && n_dim == lay.tile_n && d_regs@ == o.acc_regs@ && desc_a == da && desc_b
                        == db && scale_d && !trans_a && !trans_b)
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
                    &&& pf_f_exact_acc(sa[ipc], o.acc_regs@)
                    &&& pf_sym_subsumes(sa[ipc], sa[ipc + 1])
                })
            &&& (forall|pc: int|
                w.wgmma_fence_pc < pc < w.wgmma_commit_pc && !(exists|ks: int|
                    0 <= ks < 4 && #[trigger] w.issue_pcs@[ks] == pc) ==> pf_pure_line_ok(
                    l,
                    env,
                    lines[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines[w.wgmma_commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            })
            &&& pf_sym_subsumes(sa[w.wgmma_commit_pc as int], sa[w.wgmma_commit_pc as int + 1])
            &&& (forall|pc: int|
                w.wgmma_commit_pc < pc < w.wgmma_wait_pc ==> pf_pure_line_ok(
                    l,
                    env,
                    #[trigger] lines[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& lines[w.wgmma_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            })
            &&& pf_f_exact_acc(sa[w.wgmma_wait_pc as int], o.acc_regs@)
            &&& pf_sym_subsumes(sa[w.wgmma_wait_pc as int], sa[w.wgmma_wait_pc as int + 1])
            &&& (forall|pc: int|
                w.wgmma_wait_pc < pc < o.arrive_empty_pc ==> pf_pure_line_ok(
                    l,
                    env,
                    #[trigger] lines[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
        },
        PfBodyKind::Mma(m) => {
            &&& m.ld_sites@.len() == 16 && m.mma_sites@.len() == 32
            &&& (forall|i: int|
                0 <= i < 16 ==> {
                    let ld = #[trigger] m.ld_sites@[i];
                    &&& o.wait_full_pc + 2 <= ld.pc < o.arrive_empty_pc
                    &&& (i > 0 ==> m.ld_sites@[i - 1].pc < ld.pc)
                    &&& pf_ld_site_ok(lay, lines, sa[ld.pc as int], sa[ld.pc as int + 1], ld, i)
                })
            &&& (forall|i: int|
                0 <= i < 32 ==> {
                    let mm = #[trigger] m.mma_sites@[i];
                    let k0 = pf_mma_k0(i);
                    &&& o.wait_full_pc + 2 <= mm.pc < o.arrive_empty_pc
                    &&& m.ld_sites@[4 * k0 + 3].pc < mm.pc
                    &&& (k0 < 3 ==> mm.pc < m.ld_sites@[4 * (k0 + 1)].pc)
                    &&& (i > 0 ==> m.mma_sites@[i - 1].pc < mm.pc)
                    &&& pf_mma_site_ok(
                        lines,
                        sa[mm.pc as int],
                        sa[mm.pc as int + 1],
                        o.acc_regs@,
                        m.ld_sites@[pf_mma_a_idx(i)],
                        m.ld_sites@[pf_mma_b_idx(i)],
                        mm,
                        i,
                    )
                })
            &&& (forall|pc: int|
                o.wait_full_pc + 2 <= pc < o.arrive_empty_pc && !(exists|i: int|
                    0 <= i < 16 && #[trigger] m.ld_sites@[i].pc == pc) && !(exists|i: int|
                    0 <= i < 32 && #[trigger] m.mma_sites@[i].pc == pc) ==> pf_pure_line_ok(
                    l,
                    env,
                    lines[pc],
                    sa[pc],
                    sa[pc + 1],
                ))
            &&& (forall|ks: int, p_idx: int, pc: int, k: int|
                #![trigger m.ld_sites@[4 * ks + p_idx].dst_r4[k], lines[pc]]
                0 <= ks < 4 && 0 <= p_idx < 4 && 0 <= k < 4 && m.ld_sites@[4 * ks + p_idx].pc < pc
                    < m.mma_sites@[8 * ks + 7].pc ==> {
                    let rid = m.ld_sites@[4 * ks + p_idx].dst_r4[k].id;
                    match lines[pc] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                })
        },
    }
}

/// Transparent conjunction of `pf_loop_ctrl_out_ok` and `pf_loop_body_out_ok`.
pub(super) open spec fn pf_loop_out_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    loop_hdr_pc: usize,
    o: PfLoopOut,
) -> bool {
    pf_loop_ctrl_out_ok(l, lay, env, lines, sa, loop_hdr_pc, o) && pf_loop_body_out_ok(
        l,
        lay,
        env,
        lines,
        sa,
        o,
    )
}

} // verus!
