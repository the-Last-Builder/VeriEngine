//! Assemble the control and compute proofs for a completed loop.
use super::prefetch_extract_loop_out::*;
use super::prefetch_extract_loop_prod::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_extract_scan::*;
use super::prefetch_layout::*;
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

/// Fixed inputs and the completed symbolic table shared by all loop witnesses.
pub ghost struct PfLoopTrace {
    pub lay: PrefetchLayout,
    pub env: PfSymEnv,
    pub lines: Seq<FlatPtxLine>,
    pub sa: Seq<PfSymFile>,
}

/// Isolated WGMMA `pf_loop_body_out_ok` assembly for `pf_extract_loop`.
pub(super) proof fn lemma_pf_loop_pack_wgmma(
    l: &CoreLaunch,
    trace: PfLoopTrace,
    sa_pre_arr: Seq<PfSymFile>,
    m_cur_arr: PfSymFile,
    res: PfLoopOut,
)
    requires
        res.wait_full_pc + 1 < res.arrive_empty_pc < res.loop_exit_pc < trace.lines.len(),
        sa_pre_arr.len() == res.arrive_empty_pc && trace.sa.len() == res.loop_exit_pc,
        forall|k: int| 0 <= k < res.arrive_empty_pc ==> trace.sa[k] == sa_pre_arr[k],
        trace.sa[res.arrive_empty_pc as int] == m_cur_arr,
        res.body matches PfBodyKind::Wgmma(w) && {
            &&& res.wait_full_pc + 2 <= w.wgmma_fence_pc < w.wgmma_commit_pc < w.wgmma_wait_pc
                < res.arrive_empty_pc
            &&& w.issue_pcs@.len() == 4 && w.desc_a_regs@.len() == 4 && w.desc_b_regs@.len() == 4
            &&& (forall|pc: int|
                res.wait_full_pc + 2 <= pc < w.wgmma_fence_pc ==> pf_pure_line_ok(
                    l,
                    trace.env,
                    #[trigger] trace.lines[pc],
                    sa_pre_arr[pc],
                    sa_pre_arr[pc + 1],
                ))
            &&& trace.lines[w.wgmma_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaFence,
            })
            &&& pf_sym_subsumes(
                sa_pre_arr[w.wgmma_fence_pc as int],
                sa_pre_arr[w.wgmma_fence_pc as int + 1],
            )
            &&& pf_f_exact_acc(sa_pre_arr[w.wgmma_fence_pc as int], res.acc_regs@)
            &&& (forall|ks: int|
                0 <= ks < 4 ==> {
                    let ipc = #[trigger] w.issue_pcs@[ks] as int;
                    let da = w.desc_a_regs@[ks];
                    let db = w.desc_b_regs@[ks];
                    &&& w.wgmma_fence_pc < ipc < w.wgmma_commit_pc
                    &&& (ks > 0 ==> w.issue_pcs@[ks - 1] < ipc)
                    &&& (trace.lines[ipc] matches FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                            n_dim,
                            d_regs,
                            desc_a,
                            desc_b,
                            scale_d,
                            trans_a,
                            trans_b,
                        },
                    } && n_dim == trace.lay.tile_n && d_regs@ == res.acc_regs@ && desc_a == da
                        && desc_b == db && scale_d && !trans_a && !trans_b)
                    &&& (da.id as int) < sa_pre_arr[ipc].rd@.len() && (db.id as int)
                        < sa_pre_arr[ipc].rd@.len()
                    &&& sa_pre_arr[ipc].rd@[da.id as int] == (PfSymU64::GmmaDesc {
                        region: trace.lay.arena_region,
                        slot_kind: 1,
                        stride: trace.lay.slot_stride,
                        off: 0,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& sa_pre_arr[ipc].rd@[db.id as int] == (PfSymU64::GmmaDesc {
                        region: trace.lay.arena_region,
                        slot_kind: 1,
                        stride: trace.lay.slot_stride,
                        off: trace.lay.b_off,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& pf_f_exact_acc(sa_pre_arr[ipc], res.acc_regs@)
                    &&& pf_sym_subsumes(sa_pre_arr[ipc], sa_pre_arr[ipc + 1])
                })
            &&& (forall|pc: int|
                w.wgmma_fence_pc < pc < w.wgmma_commit_pc && !(exists|ks: int|
                    0 <= ks < 4 && #[trigger] w.issue_pcs@[ks] == pc) ==> pf_pure_line_ok(
                    l,
                    trace.env,
                    trace.lines[pc],
                    sa_pre_arr[pc],
                    sa_pre_arr[pc + 1],
                ))
            &&& trace.lines[w.wgmma_commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            })
            &&& pf_sym_subsumes(
                sa_pre_arr[w.wgmma_commit_pc as int],
                sa_pre_arr[w.wgmma_commit_pc as int + 1],
            )
            &&& (forall|pc: int|
                w.wgmma_commit_pc < pc < w.wgmma_wait_pc ==> pf_pure_line_ok(
                    l,
                    trace.env,
                    #[trigger] trace.lines[pc],
                    sa_pre_arr[pc],
                    sa_pre_arr[pc + 1],
                ))
            &&& trace.lines[w.wgmma_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            })
            &&& pf_f_exact_acc(sa_pre_arr[w.wgmma_wait_pc as int], res.acc_regs@)
            &&& pf_sym_subsumes(
                sa_pre_arr[w.wgmma_wait_pc as int],
                if w.wgmma_wait_pc + 1 == res.arrive_empty_pc {
                    m_cur_arr
                } else {
                    sa_pre_arr[w.wgmma_wait_pc as int + 1]
                },
            )
            &&& (forall|pc: int|
                w.wgmma_wait_pc < pc < res.arrive_empty_pc ==> pf_pure_line_ok(
                    l,
                    trace.env,
                    #[trigger] trace.lines[pc],
                    sa_pre_arr[pc],
                    if pc + 1 == res.arrive_empty_pc {
                        m_cur_arr
                    } else {
                        sa_pre_arr[pc + 1]
                    },
                ))
        },
    ensures
        pf_loop_body_out_ok(l, trace.lay, trace.env, trace.lines, trace.sa, res),
{
    reveal(pf_loop_body_out_ok);
    if let PfBodyKind::Wgmma(w) = res.body {
        assert(trace.sa[w.wgmma_fence_pc as int] == sa_pre_arr[w.wgmma_fence_pc as int]
            && trace.sa[w.wgmma_fence_pc as int + 1] == sa_pre_arr[w.wgmma_fence_pc as int + 1]
            && trace.sa[w.wgmma_commit_pc as int] == sa_pre_arr[w.wgmma_commit_pc as int]
            && trace.sa[w.wgmma_commit_pc as int + 1] == sa_pre_arr[w.wgmma_commit_pc as int + 1]
            && trace.sa[w.wgmma_wait_pc as int] == sa_pre_arr[w.wgmma_wait_pc as int]
            && trace.sa[w.wgmma_wait_pc as int + 1] == (if w.wgmma_wait_pc + 1
            == res.arrive_empty_pc {
            m_cur_arr
        } else {
            sa_pre_arr[w.wgmma_wait_pc as int + 1]
        }));
    }
}

/// Isolated MMA `pf_loop_body_out_ok` assembly for `pf_extract_loop`.
pub(super) proof fn lemma_pf_loop_pack_mma(
    l: &CoreLaunch,
    trace: PfLoopTrace,
    sa_pre_arr: Seq<PfSymFile>,
    m_cur_arr: PfSymFile,
    res: PfLoopOut,
)
    requires
        res.wait_full_pc + 1 < res.arrive_empty_pc < res.loop_exit_pc < trace.lines.len(),
        sa_pre_arr.len() == res.arrive_empty_pc && trace.sa.len() == res.loop_exit_pc,
        forall|k: int| 0 <= k < res.arrive_empty_pc ==> trace.sa[k] == sa_pre_arr[k],
        trace.sa[res.arrive_empty_pc as int] == m_cur_arr,
        res.body matches PfBodyKind::Mma(m) && {
            &&& m.ld_sites@.len() == 16 && m.mma_sites@.len() == 32
            &&& (forall|i: int|
                0 <= i < 16 ==> {
                    let ld = #[trigger] m.ld_sites@[i];
                    &&& res.wait_full_pc + 2 <= ld.pc && ld.pc + 1 < res.arrive_empty_pc
                    &&& (i > 0 ==> m.ld_sites@[i - 1].pc < ld.pc)
                    &&& pf_ld_site_ok(
                        trace.lay,
                        trace.lines,
                        sa_pre_arr[ld.pc as int],
                        sa_pre_arr[ld.pc as int + 1],
                        ld,
                        i,
                    )
                })
            &&& (forall|i: int|
                0 <= i < 32 ==> {
                    let mm = #[trigger] m.mma_sites@[i];
                    let k0 = pf_mma_k0(i);
                    &&& res.wait_full_pc + 2 <= mm.pc < res.arrive_empty_pc
                    &&& m.ld_sites@[4 * k0 + 3].pc < mm.pc
                    &&& (k0 < 3 ==> mm.pc < m.ld_sites@[4 * (k0 + 1)].pc)
                    &&& (i > 0 ==> m.mma_sites@[i - 1].pc < mm.pc)
                    &&& pf_mma_site_ok(
                        trace.lines,
                        sa_pre_arr[mm.pc as int],
                        if mm.pc + 1 == res.arrive_empty_pc {
                            m_cur_arr
                        } else {
                            sa_pre_arr[mm.pc as int + 1]
                        },
                        res.acc_regs@,
                        m.ld_sites@[pf_mma_a_idx(i)],
                        m.ld_sites@[pf_mma_b_idx(i)],
                        mm,
                        i,
                    )
                })
            &&& (forall|pc: int|
                res.wait_full_pc + 2 <= pc < res.arrive_empty_pc && !(exists|i: int|
                    0 <= i < 16 && #[trigger] m.ld_sites@[i].pc == pc) && !(exists|i: int|
                    0 <= i < 32 && #[trigger] m.mma_sites@[i].pc == pc) ==> pf_pure_line_ok(
                    l,
                    trace.env,
                    trace.lines[pc],
                    sa_pre_arr[pc],
                    if pc + 1 == res.arrive_empty_pc {
                        m_cur_arr
                    } else {
                        sa_pre_arr[pc + 1]
                    },
                ))
            &&& (forall|ks: int, p_idx: int, pc: int, k: int|
                #![trigger m.ld_sites@[4 * ks + p_idx].dst_r4[k], trace.lines[pc]]
                0 <= ks < 4 && 0 <= p_idx < 4 && 0 <= k < 4 && m.ld_sites@[4 * ks + p_idx].pc < pc
                    < m.mma_sites@[8 * ks + 7].pc ==> {
                    let rid = m.ld_sites@[4 * ks + p_idx].dst_r4[k].id;
                    match trace.lines[pc] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                })
        },
    ensures
        pf_loop_body_out_ok(l, trace.lay, trace.env, trace.lines, trace.sa, res),
{
    reveal(pf_loop_body_out_ok);
    if let PfBodyKind::Mma(m) = res.body {
        assert forall|i: int| 0 <= i < 16 implies {
            let ld = #[trigger] m.ld_sites@[i];
            trace.sa[ld.pc as int] == sa_pre_arr[ld.pc as int] && trace.sa[ld.pc as int + 1]
                == sa_pre_arr[ld.pc as int + 1]
        } by {}
        assert forall|i: int| 0 <= i < 32 implies {
            let mm = #[trigger] m.mma_sites@[i];
            trace.sa[mm.pc as int] == sa_pre_arr[mm.pc as int] && trace.sa[mm.pc as int + 1] == (
            if mm.pc + 1 == res.arrive_empty_pc {
                m_cur_arr
            } else {
                sa_pre_arr[mm.pc as int + 1]
            })
        } by {}
    }
}

/// Isolated `pf_loop_ctrl_out_ok` assembly for `pf_extract_loop`.
pub(super) proof fn lemma_pf_loop_pack_ctrl(
    l: &CoreLaunch,
    trace: PfLoopTrace,
    sa_after_prod: Seq<PfSymFile>,
    loop_hdr_pc: usize,
    cur_after_prod: PfSymFile,
    res: PfLoopOut,
)
    requires
        loop_hdr_pc < res.loop_br_pc < res.prod.outer_br_pc < res.prod.outer_join_pc
            < res.wait_full_lbl_pc && res.wait_full_pc == res.wait_full_lbl_pc + 1
            && res.wait_full_pc + 1 < res.arrive_empty_pc < res.loop_back_pc && res.loop_exit_pc
            == res.loop_back_pc + 1 && res.loop_exit_pc < trace.lines.len(),
        sa_after_prod.len() == res.prod.outer_join_pc + 1,
        trace.sa.len() == res.loop_exit_pc,
        forall|k: int| 0 <= k <= res.prod.outer_join_pc ==> trace.sa[k] == sa_after_prod[k],
        pf_sym_subsumes(cur_after_prod, trace.sa[res.prod.outer_join_pc as int + 1]),
        pf_loop_prod_ok(
            l,
            trace.lay,
            trace.env,
            trace.lines,
            sa_after_prod,
            res.prod,
            (res.loop_br_pc + 1) as usize,
            cur_after_prod,
        ),
        exists|hlbl: u32|
            trace.lines[loop_hdr_pc as int] == (FlatPtxLine::Label { id: hlbl }) && spec_find_label(
                trace.lines,
                hlbl,
            ) == Some(loop_hdr_pc as nat) && trace.lines[res.loop_back_pc as int] == (
            FlatPtxLine::Branch { target_label: hlbl }),
        forall|pc: int|
            loop_hdr_pc <= pc < res.loop_br_pc ==> pf_pure_line_ok(
                l,
                trace.env,
                #[trigger] trace.lines[pc],
                trace.sa[pc],
                trace.sa[pc + 1],
            ),
        (res.loop_br_pred.id as int) < trace.sa[res.loop_br_pc as int].p@.len(),
        trace.sa[res.loop_br_pc as int].p@[res.loop_br_pred.id as int] == PfSymPred::LoopCond,
        pf_branch_if_neg(
            trace.lines,
            res.loop_br_pc as int,
            res.loop_br_pred,
            res.loop_exit_pc as int,
        ),
        pf_sym_subsumes(trace.sa[res.loop_br_pc as int], trace.sa[res.loop_br_pc as int + 1]),
        pf_sym_subsumes(trace.sa[res.loop_br_pc as int], res.cur_at_exit),
        forall|pc: int|
            res.prod.outer_join_pc < pc < res.wait_full_lbl_pc ==> pf_pure_line_ok(
                l,
                trace.env,
                #[trigger] trace.lines[pc],
                trace.sa[pc],
                trace.sa[pc + 1],
            ),
        exists|lbl: u32|
            trace.lines[res.wait_full_lbl_pc as int] == (FlatPtxLine::Label { id: lbl })
                && spec_find_label(trace.lines, lbl) == Some(res.wait_full_lbl_pc as nat)
                && trace.lines[res.wait_full_lbl_pc as int + 2] == (FlatPtxLine::BranchIf {
                pred: res.wait_full_pred,
                negated: true,
                target_label: lbl,
            }),
        trace.lines[res.wait_full_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: res.wait_full_target,
                parity: res.wait_full_par,
                pred: res.wait_full_pred,
            },
        }),
        (res.wait_full_pred.id as int) < trace.sa[res.wait_full_pc as int].p@.len(),
        pf_sym_subsumes(trace.sa[res.wait_full_lbl_pc as int], trace.sa[res.wait_full_pc as int]),
        forall|i: int|
            0 <= i < trace.sa[res.wait_full_pc as int].r@.len() ==> (
            #[trigger] trace.sa[res.wait_full_pc as int + 1].r@[i])
                == trace.sa[res.wait_full_pc as int].r@[i],
        forall|i: int|
            0 <= i < trace.sa[res.wait_full_pc as int].rd@.len() ==> (
            #[trigger] trace.sa[res.wait_full_pc as int + 1].rd@[i])
                == trace.sa[res.wait_full_pc as int].rd@[i],
        forall|i: int|
            0 <= i < trace.sa[res.wait_full_pc as int].f@.len() ==> (
            #[trigger] trace.sa[res.wait_full_pc as int + 1].f@[i])
                == trace.sa[res.wait_full_pc as int].f@[i],
        forall|i: int|
            0 <= i < trace.sa[res.wait_full_pc as int].p@.len() ==> (
            #[trigger] trace.sa[res.wait_full_pc as int + 1].p@[i]) == if i
                == res.wait_full_pred.id as int {
                PfSymPred::Unknown
            } else {
                trace.sa[res.wait_full_pc as int].p@[i]
            },
        pf_sym_subsumes(
            trace.sa[res.wait_full_pc as int + 1],
            trace.sa[res.wait_full_lbl_pc as int],
        ),
        pf_sym_subsumes(
            trace.sa[res.wait_full_pc as int + 1],
            trace.sa[res.wait_full_pc as int + 2],
        ),
        pf_mbar_matches(
            trace.sa[res.wait_full_pc as int],
            res.wait_full_target,
            trace.lay.full_region,
            1,
            8,
            0,
        ),
        res.wait_full_par matches ParityOperand::Reg { reg } && (reg.id as int)
            < trace.sa[res.wait_full_pc as int].r@.len()
            && trace.sa[res.wait_full_pc as int].r@[reg.id as int] == PfSymU32::CPar,
        trace.lines[res.arrive_empty_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: res.arrive_empty_target },
        }),
        pf_mbar_matches(
            trace.sa[res.arrive_empty_pc as int],
            res.arrive_empty_target,
            trace.lay.empty_region,
            1,
            8,
            0,
        ),
        pf_sym_subsumes(
            trace.sa[res.arrive_empty_pc as int],
            trace.sa[res.arrive_empty_pc as int + 1],
        ),
        forall|pc: int|
            res.arrive_empty_pc < pc < res.loop_back_pc ==> pf_pure_line_ok(
                l,
                trace.env,
                #[trigger] trace.lines[pc],
                trace.sa[pc],
                trace.sa[pc + 1],
            ),
    ensures
        pf_loop_ctrl_out_ok(l, trace.lay, trace.env, trace.lines, trace.sa, loop_hdr_pc, res),
{
    assert(pf_loop_prod_ok(
        l,
        trace.lay,
        trace.env,
        trace.lines,
        trace.sa,
        res.prod,
        (res.loop_br_pc + 1) as usize,
        trace.sa[res.prod.outer_join_pc as int + 1],
    )) by {
        reveal(pf_loop_prod_ok);
        lemma_pf_pure_line_weaken(
            l,
            trace.env,
            trace.lines[res.prod.outer_join_pc as int],
            trace.sa[res.prod.outer_join_pc as int],
            cur_after_prod,
            trace.sa[res.prod.outer_join_pc as int + 1],
        );
    }
    reveal(pf_loop_ctrl_out_ok);
}

} // verus!
