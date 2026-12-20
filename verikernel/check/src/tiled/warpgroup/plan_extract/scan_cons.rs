//! Verified symbolic scanner for Consumer WG `1..W` mainloop
//! (`cons_label_pc..=cons_exit_label_pc`), delegating `cons_label_pc..=cons_wgmma_fence_pc`
//! to `scan_cons_head` and scanning WGMMA / commit / wait / arrive / backedge.
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::super::WgLayout;
use super::helpers::*;
use super::prescan::*;
use super::scan_cons_head::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Consumer mainloop output (`cons_acc_regs`, `cons_wgmma_pcs`).
pub(super) struct ConsMainResult {
    pub acc_regs: Vec<RegF32>,
    pub wgmma_pcs: Vec<usize>,
}

/// Verified postcondition for Consumer WG `1..W` mainloop (`cons_label_pc..=cons_exit_label_pc`).
#[verifier::opaque]
pub(super) open spec fn cons_main_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    sym: Seq<WgSymFile>,
    acc_wgmma: (Seq<RegF32>, Seq<usize>),
) -> bool {
    let lay = ctx.lay;
    let (acc_regs, wgmma_pcs) = acc_wgmma;
    &&& raw_pcs_ordered(r, lines.len())
    &&& sym.len() > r.cons_exit_label_pc as nat
    &&& (forall|pc: int|
        (r.cons_label_pc as int) <= pc <= (r.cons_exit_label_pc as int) ==> {
            &&& (#[trigger] sym[pc]).r.len() == p.reg_r_count as nat
            &&& sym[pc].rd.len() == p.reg_rd_count as nat
            &&& sym[pc].p.len() == p.reg_p_count as nat
            &&& wg_sym_file_wf(lay, ctx.epi_off, sym[pc])
        })
    &&& lines[r.cons_label_pc as int] is Label
    &&& sym[r.cons_inc_pc as int] == sym[r.cons_label_pc as int]
    &&& lines[r.cons_inc_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true },
    })
    &&& sym[r.cons_inc_pc as int + 1] == sym[r.cons_inc_pc as int]
    &&& acc_regs.len() == lay.num_acc()
    &&& (forall|a: int, b: int| 0 <= a < b < acc_regs.len() ==> acc_regs[a].id != acc_regs[b].id)
    &&& (forall|a: int| 0 <= a < acc_regs.len() ==> (acc_regs[a].id as int) < p.reg_f_count as int)
    &&& (forall|a: int|
        #![trigger acc_regs[a]]
        0 <= a < acc_regs.len() ==> exists|zpc: int|
            (r.cons_inc_pc as int) < zpc < (r.cons_hdr_pc as int) && #[trigger] lines[zpc] == (
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: acc_regs[a],
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            }))
    &&& (forall|pc: int|
        (r.cons_hdr_pc as int) <= pc < (r.done_label_pc as int) ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
            _ => true,
        })
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.cons_inc_pc as int + 1,
        r.cons_hdr_pc as int - 1,
    )
    &&& match lines[r.cons_hdr_pc as int - 1] {
        FlatPtxLine::Inst { inst } => exists|pre_hdr: WgSymFile| #[trigger]
            wg_step_sym_inst(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                sym[r.cons_hdr_pc as int - 1],
                inst,
                pre_hdr,
            ) && wg_loop_entry_ok(pre_hdr, sym[r.cons_hdr_pc as int], false),
        _ => false,
    }
    &&& lines[r.cons_hdr_pc as int] is Label
    &&& sym[r.cons_hdr_pc as int + 1] == sym[r.cons_hdr_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.cons_hdr_pc as int + 1,
        r.cons_cond_bra_pc as int,
    )
    &&& match lines[r.cons_cond_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[r.cons_cond_bra_pc as int].p.len()
            && sym[r.cons_cond_bra_pc as int].p[pred.id as int] == WgSymPred::KCond
            && spec_find_label(lines, target_label) == Some(r.cons_exit_label_pc as nat),
        _ => false,
    }
    &&& sym[r.cons_cond_bra_pc as int + 1] == sym[r.cons_cond_bra_pc as int]
    &&& wg_sym_subsumes(sym[r.cons_cond_bra_pc as int], sym[r.cons_exit_label_pc as int])
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.cons_cond_bra_pc as int + 1,
        r.cons_wait_label_pc as int,
    )
    &&& lines[r.cons_wait_label_pc as int] is Label
    &&& sym[r.cons_wait_pc as int] == sym[r.cons_wait_label_pc as int]
    &&& match (lines[r.cons_wait_pc as int], lines[r.cons_wait_bra_pc as int]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::AddrReg { addr },
                    parity: ParityOperand::Reg { reg: pr },
                    pred,
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
        ) => (addr.id as int) < sym[r.cons_wait_pc as int].r.len()
            && sym[r.cons_wait_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        } && (pr.id as int) < sym[r.cons_wait_pc as int].r.len()
            && sym[r.cons_wait_pc as int].r[pr.id as int] == WgSymU32::RingParity && bp == pred && (
        pred.id as int) < sym[r.cons_wait_pc as int].p.len() && spec_find_label(lines, target_label)
            == Some(r.cons_wait_label_pc as nat) && sym[r.cons_wait_bra_pc as int] == WgSymFile {
            p: sym[r.cons_wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
            ..sym[r.cons_wait_pc as int]
        } && wg_sym_subsumes(sym[r.cons_wait_bra_pc as int], sym[r.cons_wait_label_pc as int])
            && sym[r.cons_wait_bra_pc as int + 1] == sym[r.cons_wait_bra_pc as int],
        _ => false,
    }
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.cons_wait_bra_pc as int + 1,
        r.cons_wgmma_fence_pc as int,
    )
    &&& lines[r.cons_wgmma_fence_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
    &&& sym[r.cons_wgmma_fence_pc as int + 1] == sym[r.cons_wgmma_fence_pc as int]
    &&& wgmma_pcs.len() == lay.k_steps as nat
    &&& (forall|a: int, b: int| 0 <= a < b < wgmma_pcs.len() ==> wgmma_pcs[a] < wgmma_pcs[b])
    &&& (forall|ks: int|
        0 <= ks < wgmma_pcs.len() ==> {
            let wpc = (#[trigger] wgmma_pcs[ks]) as int;
            &&& (r.cons_wgmma_fence_pc as int) < wpc < (r.cons_commit_pc as int)
            &&& sym[wpc + 1] == sym[wpc]
            &&& match lines[wpc] {
                FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                        n_dim,
                        d_regs,
                        desc_a,
                        desc_b,
                        scale_d: true,
                        trans_a: false,
                        trans_b: false,
                    },
                } => n_dim == lay.tile_n && d_regs@ == acc_regs && (desc_a.id as int)
                    < sym[wpc].rd.len() && sym[wpc].rd[desc_a.id as int] == WgSymU64::GmmaDesc {
                    is_b: false,
                    byte_delta: (32 * ks) as u32,
                } && (desc_b.id as int) < sym[wpc].rd.len() && sym[wpc].rd[desc_b.id as int]
                    == WgSymU64::GmmaDesc { is_b: true, byte_delta: (32 * ks) as u32 },
                _ => false,
            }
        })
    &&& (forall|pc: int|
        (r.cons_wgmma_fence_pc as int) < pc < (r.cons_commit_pc as int) && (forall|ks: int|
            0 <= ks < wgmma_pcs.len() ==> wgmma_pcs[ks] as int != pc)
            ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                sym[pc],
                inst,
                sym[pc + 1],
            ),
            _ => false,
        })
    &&& lines[r.cons_commit_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
    &&& sym[r.cons_wgmma_wait_pc as int] == sym[r.cons_commit_pc as int]
    &&& lines[r.cons_wgmma_wait_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
    })
    &&& sym[r.cons_arr_empty_pc as int] == sym[r.cons_wgmma_wait_pc as int]
    &&& match lines[r.cons_arr_empty_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } },
        } => (addr.id as int) < sym[r.cons_arr_empty_pc as int].r.len()
            && sym[r.cons_arr_empty_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.empty_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& sym[r.cons_arr_empty_pc as int + 1] == sym[r.cons_arr_empty_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.cons_arr_empty_pc as int + 1,
        r.cons_back_bra_pc as int,
    )
    &&& match lines[r.cons_back_bra_pc as int] {
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            r.cons_hdr_pc as nat,
        ),
        _ => false,
    }
    &&& wg_loop_backedge_ok(sym[r.cons_back_bra_pc as int], sym[r.cons_hdr_pc as int])
    &&& lines[r.cons_exit_label_pc as int] is Label
    &&& !branch_controls_scope(lines, r.cons_cond_bra_pc as int, CollectiveScope::Block)
}

/// Lift `cons_main_ok` from a prefix `ss.0` to a longer `ss.1`.
pub(super) proof fn lemma_lift_cons_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    acc_wgmma: (Seq<RegF32>, Seq<usize>),
    ss: (Seq<WgSymFile>, Seq<WgSymFile>),
)
    requires
        cons_main_ok(ctx, p, lines, r, ss.0, acc_wgmma),
        ss.1.len() > r.cons_exit_label_pc as nat,
        forall|k: int| 0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] ss.1[k] == ss.0[k],
    ensures
        cons_main_ok(ctx, p, lines, r, ss.1, acc_wgmma),
{
    reveal(cons_main_ok);
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.cons_inc_pc as int + 1, r.cons_hdr_pc as int - 1),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.cons_hdr_pc as int + 1, r.cons_cond_bra_pc as int),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.cons_cond_bra_pc as int + 1, r.cons_wait_label_pc as int),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.cons_wait_bra_pc as int + 1, r.cons_wgmma_fence_pc as int),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.cons_arr_empty_pc as int + 1, r.cons_back_bra_pc as int),
    );
    assert(ss.1[r.cons_hdr_pc as int - 1] == ss.0[r.cons_hdr_pc as int - 1]
        && ss.1[r.cons_hdr_pc as int] == ss.0[r.cons_hdr_pc as int]);
    assert forall|pc: int|
        (r.cons_wgmma_fence_pc as int) < pc < (r.cons_commit_pc as int) && (forall|ks: int|
            0 <= ks < acc_wgmma.1.len() ==> acc_wgmma.1[ks] as int
                != pc) implies match #[trigger] lines[pc] {
        FlatPtxLine::Inst { inst } => wg_step_sym_inst(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            ss.1[pc],
            inst,
            ss.1[pc + 1],
        ),
        _ => false,
    } by {
        assert(ss.1[pc] == ss.0[pc] && ss.1[pc + 1] == ss.0[pc + 1]);
    };
}

fn vec_regf32_eq(a: &Vec<RegF32>, b: &Vec<RegF32>) -> (ok: bool)
    ensures
        ok == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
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

fn check_wgmma_inst(
    lay: &WgLayout,
    acc_regs: &Vec<RegF32>,
    line: &FlatPtxLine,
    cur: &ExecWgSymFile,
    ks: usize,
) -> (ok: bool)
    requires
        1 <= lay.k_steps <= 4,
    ensures
        ok ==> ks < lay.k_steps as nat && match *line {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    n_dim,
                    d_regs,
                    desc_a,
                    desc_b,
                    scale_d: true,
                    trans_a: false,
                    trans_b: false,
                },
            } => n_dim == lay.tile_n && d_regs@ == acc_regs@ && (desc_a.id as int) < cur.rd@.len()
                && cur.rd@[desc_a.id as int] == WgSymU64::GmmaDesc {
                is_b: false,
                byte_delta: (32 * ks) as u32,
            } && (desc_b.id as int) < cur.rd@.len() && cur.rd@[desc_b.id as int]
                == WgSymU64::GmmaDesc { is_b: true, byte_delta: (32 * ks) as u32 },
            _ => false,
        },
{
    let FlatPtxLine::Inst {
        inst: KernelInst::WgmmaMmaAsyncSsBf16 {
            n_dim,
            d_regs,
            desc_a,
            desc_b,
            scale_d: true,
            trans_a: false,
            trans_b: false,
        },
    } = line else {
        return false;
    };
    if ks >= lay.k_steps as usize || *n_dim != lay.tile_n || !vec_regf32_eq(d_regs, acc_regs) {
        return false;
    }
    let delta = (32 * ks) as u32;
    if (desc_a.id as usize) >= cur.rd.len() || !sym_u64_eq(
        cur.rd[desc_a.id as usize],
        WgSymU64::GmmaDesc { is_b: false, byte_delta: delta },
    ) {
        return false;
    }
    if (desc_b.id as usize) >= cur.rd.len() || !sym_u64_eq(
        cur.rd[desc_b.id as usize],
        WgSymU64::GmmaDesc { is_b: true, byte_delta: delta },
    ) {
        return false;
    }
    true
}

/// Verified scanner for Consumer WG `1..W` mainloop (`cons_label_pc..=cons_exit_label_pc`).
pub(super) fn verify_consumer_mainloop(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    at_split: ExecWgSymFile,
) -> (out: Option<ConsMainResult>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        old(syms)@.len() == r.cons_label_pc as nat,
        exec_sym_dims_wf(ctx, p, at_split),
    ensures
        out is Some ==> {
            let res = out->Some_0;
            &&& final(syms)@.len() == r.cons_exit_label_pc as nat + 1
            &&& (forall|k: int|
                0 <= k < r.cons_label_pc as int ==> #[trigger] final(syms)@[k] == old(syms)@[k])
            &&& final(syms)@[r.cons_label_pc as int]@ == at_split@
            &&& exec_sym_dims_wf(ctx, p, final(syms)@[r.cons_exit_label_pc as int])
            &&& res.acc_regs@.len() == ctx.lay.num_acc()
            &&& cons_main_ok(
                ctx,
                p,
                lines@,
                *r,
                sym_vec_view(final(syms)@),
                (res.acc_regs@, res.wgmma_pcs@),
            )
        },
{
    let lay = ctx.lay;
    let head = scan_cons_head(ctx, p, lines, r, syms, at_split)?;
    let ghost s_head = syms@;
    let mut cur = head.at_fence;
    let mut wgmma_pcs: Vec<usize> = Vec::with_capacity(lay.k_steps as usize);
    let mut pc: usize = r.cons_wgmma_fence_pc + 1;
    while pc < r.cons_commit_pc
        invariant
            scan_ctx_wf(ctx) && ctx.lay == lay,
            r.cons_label_pc < r.cons_wgmma_fence_pc,
            r.cons_wgmma_fence_pc + 1 <= pc <= r.cons_commit_pc < lines@.len(),
            syms@.len() == pc && s_head.len() == r.cons_wgmma_fence_pc as nat + 1,
            forall|k: int|
                0 <= k <= r.cons_wgmma_fence_pc as int ==> #[trigger] syms@[k] == s_head[k],
            exec_sym_dims_wf(ctx, p, cur),
            wgmma_pcs@.len() <= lay.k_steps as nat,
            pc == r.cons_wgmma_fence_pc + 1 ==> cur@ == syms@[r.cons_wgmma_fence_pc as int]@,
            pc > r.cons_wgmma_fence_pc + 1 ==> syms@[r.cons_wgmma_fence_pc as int + 1]@
                == syms@[r.cons_wgmma_fence_pc as int]@,
            forall|k: int|
                (r.cons_wgmma_fence_pc as int) < k < pc ==> exec_sym_dims_wf(
                    ctx,
                    p,
                    #[trigger] syms@[k],
                ),
            forall|a: int, b: int| 0 <= a < b < wgmma_pcs@.len() ==> wgmma_pcs@[a] < wgmma_pcs@[b],
            forall|ks: int|
                0 <= ks < wgmma_pcs@.len() ==> {
                    let wpc = (#[trigger] wgmma_pcs@[ks]) as int;
                    &&& (r.cons_wgmma_fence_pc as int) < wpc < pc
                    &&& (if wpc + 1 == pc {
                        cur@
                    } else {
                        syms@[wpc + 1]@
                    }) == syms@[wpc]@
                    &&& match lines@[wpc] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                                n_dim,
                                d_regs,
                                desc_a,
                                desc_b,
                                scale_d: true,
                                trans_a: false,
                                trans_b: false,
                            },
                        } => n_dim == lay.tile_n && d_regs@ == head.acc_regs@ && (desc_a.id as int)
                            < syms@[wpc].rd@.len() && syms@[wpc].rd@[desc_a.id as int]
                            == WgSymU64::GmmaDesc { is_b: false, byte_delta: (32 * ks) as u32 } && (
                        desc_b.id as int) < syms@[wpc].rd@.len() && syms@[wpc].rd@[desc_b.id as int]
                            == WgSymU64::GmmaDesc { is_b: true, byte_delta: (32 * ks) as u32 },
                        _ => false,
                    }
                },
            forall|j: int|
                (r.cons_wgmma_fence_pc as int) < j < pc && (forall|ks: int|
                    0 <= ks < wgmma_pcs@.len() ==> wgmma_pcs@[ks] as int != j)
                    ==> match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => sym_step_rel(
                        ctx,
                        syms@[j]@,
                        inst,
                        if j + 1 == pc {
                            cur@
                        } else {
                            syms@[j + 1]@
                        },
                    ),
                    _ => false,
                },
        decreases r.cons_commit_pc - pc,
    {
        let ghost (old_wp, old_pc) = (wgmma_pcs@, pc as int);
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { .. } }) {
            if !check_wgmma_inst(&lay, &head.acc_regs, &lines[pc], &cur, wgmma_pcs.len()) {
                return None;
            }
            wgmma_pcs.push(pc);
            syms.push(cur.clone_file());
            proof {
                let last_idx = wgmma_pcs@.len() - 1;
                assert(wgmma_pcs@[last_idx] as int == old_pc);
                assert forall|j: int|
                    (r.cons_wgmma_fence_pc as int) < j < old_pc + 1 && (forall|ks: int|
                        0 <= ks < wgmma_pcs@.len() ==> wgmma_pcs@[ks] as int
                            != j) implies match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => sym_step_rel(
                        ctx,
                        syms@[j]@,
                        inst,
                        if j + 1 == old_pc + 1 {
                            cur@
                        } else {
                            syms@[j + 1]@
                        },
                    ),
                    _ => false,
                } by {
                    if j == old_pc {
                        assert(wgmma_pcs@[last_idx] as int == j);
                    } else {
                        assert forall|ks: int| 0 <= ks < old_wp.len() implies old_wp[ks] as int
                            != j by {
                            assert(wgmma_pcs@[ks] == old_wp[ks]);
                        };
                    }
                };
            }
        } else {
            let next = match &lines[pc] {
                FlatPtxLine::Inst { inst } => exec_step_sym_wf(ctx, p, &cur, inst)?,
                _ => return None,
            };
            syms.push(cur);
            cur = next;
        }
        pc += 1;
    }
    if wgmma_pcs.len() != lay.k_steps as usize {
        return None;
    }
    proof {
        assert(r.cons_wgmma_fence_pc < wgmma_pcs@[0] && wgmma_pcs@[0] < r.cons_commit_pc);
    }
    let ghost s_wgmma = syms@;
    if !matches!(lines[r.cons_commit_pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup }) {
        return None;
    }
    if !matches!(lines[r.cons_wgmma_wait_pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } }) {
        return None;
    }
    match &lines[r.cons_arr_empty_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } },
        } => {
            let want_eb = WgSymU32::SmemAddr {
                region: lay.empty_region,
                slot_stride: 8,
                wg_a_off: false,
                const_off: 0,
            };
            if (addr.id as usize) >= cur.r.len() || !sym_u32_eq(cur.r[addr.id as usize], want_eb) {
                return None;
            }
        },
        _ => return None,
    }
    syms.push(cur.clone_file());
    syms.push(cur.clone_file());
    syms.push(cur.clone_file());
    let at_back = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        cur,
        (r.cons_arr_empty_pc + 1, r.cons_back_bra_pc),
    )?;
    match &lines[r.cons_back_bra_pc] {
        FlatPtxLine::Branch { target_label } if exec_find_label(lines, *target_label) == Some(
            r.cons_hdr_pc,
        ) => {},
        _ => return None,
    }
    if !exec_check_loop_backedge(&at_back, &head.cons_hdr_sym) {
        return None;
    }
    syms.push(at_back);
    let ghost s5 = syms@;
    proof {
        lemma_close_range(
            ctx,
            lines@,
            s5,
            (r.cons_arr_empty_pc as int + 1, r.cons_back_bra_pc as int),
        );
    }
    if !matches!(lines[r.cons_exit_label_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    if !exec_sym_subsumes(&head.at_exit, &head.at_exit) {
        return None;
    }
    syms.push(head.at_exit.clone_file());
    proof {
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s5,
            syms@,
            (r.cons_arr_empty_pc as int + 1, r.cons_back_bra_pc as int),
        );
        assert(forall|k: int|
            0 <= k <= r.cons_wgmma_fence_pc as int ==> #[trigger] sym_vec_view(syms@)[k]
                == sym_vec_view(s_head)[k]);
        assert(forall|k: int|
            0 <= k < r.cons_commit_pc as int ==> #[trigger] syms@[k] == s_wgmma[k]);
        assert(forall|k: int| 0 <= k <= r.cons_back_bra_pc as int ==> #[trigger] syms@[k] == s5[k]);
        assert(forall|pc: int|
            (r.cons_wgmma_fence_pc as int) < pc <= (r.cons_exit_label_pc as int)
                ==> exec_sym_dims_wf(ctx, p, #[trigger] syms@[pc]));
        lemma_lift_cons_head_ok(
            ctx,
            p,
            lines@,
            *r,
            head.acc_regs@,
            (sym_vec_view(s_head), sym_vec_view(syms@)),
        );
        reveal(cons_head_ok);
        reveal(sym_step_rel);
        reveal(cons_main_ok);
    }
    Some(ConsMainResult { acc_regs: head.acc_regs, wgmma_pcs })
}

} // verus!
