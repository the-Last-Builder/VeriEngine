//! Verified symbolic scanner for Consumer WG `1..W` head
//! (`cons_label_pc..=cons_wgmma_fence_pc`), collecting zeroed accumulators
//! and validating loop entry, condition, and `full[slot]` wait barrier.
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::helpers::*;
use super::prescan::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Output of `scan_cons_head` handed to `scan_cons::verify_consumer_mainloop`.
pub(super) struct ConsHeadResult {
    pub acc_regs: Vec<RegF32>,
    pub cons_hdr_sym: ExecWgSymFile,
    pub at_exit: ExecWgSymFile,
    pub at_fence: ExecWgSymFile,
}

/// Verified postcondition for Consumer WG `1..W` head (`cons_label_pc..=cons_wgmma_fence_pc`).
#[verifier::opaque]
pub(super) open spec fn cons_head_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    sym: Seq<WgSymFile>,
    acc_regs: Seq<RegF32>,
) -> bool {
    let lay = ctx.lay;
    &&& raw_pcs_ordered(r, lines.len())
    &&& sym.len() > r.cons_wgmma_fence_pc as nat
    &&& (forall|pc: int|
        (r.cons_label_pc as int) <= pc <= (r.cons_wgmma_fence_pc as int) ==> {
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
    &&& !branch_controls_scope(lines, r.cons_cond_bra_pc as int, CollectiveScope::Block)
}

/// Lift `cons_head_ok` from a prefix `ss.0` to a longer `ss.1`.
pub(super) proof fn lemma_lift_cons_head_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    acc_regs: Seq<RegF32>,
    ss: (Seq<WgSymFile>, Seq<WgSymFile>),
)
    requires
        cons_head_ok(ctx, p, lines, r, ss.0, acc_regs),
        ss.1.len() > r.cons_wgmma_fence_pc as nat,
        forall|k: int| 0 <= k <= r.cons_wgmma_fence_pc as int ==> #[trigger] ss.1[k] == ss.0[k],
    ensures
        cons_head_ok(ctx, p, lines, r, ss.1, acc_regs),
{
    reveal(cons_head_ok);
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
    assert(ss.1[r.cons_hdr_pc as int - 1] == ss.0[r.cons_hdr_pc as int - 1]
        && ss.1[r.cons_hdr_pc as int] == ss.0[r.cons_hdr_pc as int]);
}

fn collect_zero_accs(
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    lo: usize,
    hi: usize,
    want: usize,
) -> (out: Option<Vec<RegF32>>)
    requires
        lo <= hi <= lines@.len(),
    ensures
        out is Some ==> {
            let acc = out->Some_0@;
            &&& acc.len() == want as nat
            &&& (forall|a: int, b: int| 0 <= a < b < acc.len() ==> acc[a].id != acc[b].id)
            &&& (forall|a: int| 0 <= a < acc.len() ==> (acc[a].id as int) < p.reg_f_count as int)
            &&& (forall|a: int|
                #![trigger acc[a]]
                0 <= a < acc.len() ==> exists|zpc: int|
                    lo <= zpc < hi && #[trigger] lines@[zpc] == (FlatPtxLine::Inst {
                        inst: KernelInst::MovF32 {
                            dst_f: acc[a],
                            src_f32: F32Operand::Bits { bits: 0 },
                        },
                    }))
        },
{
    let mut acc: Vec<RegF32> = Vec::with_capacity(want);
    let mut pc = lo;
    while pc < hi
        invariant
            lo <= pc <= hi <= lines@.len(),
            forall|a: int, b: int| 0 <= a < b < acc@.len() ==> acc@[a].id != acc@[b].id,
            forall|a: int| 0 <= a < acc@.len() ==> (acc@[a].id as int) < p.reg_f_count as int,
            forall|a: int|
                #![trigger acc@[a]]
                0 <= a < acc@.len() ==> exists|zpc: int|
                    lo <= zpc < pc && #[trigger] lines@[zpc] == (FlatPtxLine::Inst {
                        inst: KernelInst::MovF32 {
                            dst_f: acc@[a],
                            src_f32: F32Operand::Bits { bits: 0 },
                        },
                    }),
        decreases hi - pc,
    {
        if let FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } },
        } = &lines[pc] {
            if dst_f.id >= p.reg_f_count {
                return None;
            }
            let mut j: usize = 0;
            while j < acc.len()
                invariant
                    0 <= j <= acc@.len(),
                    forall|k: int| 0 <= k < j ==> acc@[k].id != dst_f.id,
                decreases acc@.len() - j,
            {
                if acc[j].id == dst_f.id {
                    return None;
                }
                j += 1;
            }
            let zpc_w = pc;
            acc.push(*dst_f);
            proof {
                assert(lines@[zpc_w as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: *dst_f,
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                }));
            }
        }
        pc += 1;
    }
    if acc.len() != want {
        return None;
    }
    Some(acc)
}

fn check_no_mov_f32(lines: &Vec<FlatPtxLine>, lo: usize, hi: usize) -> (ok: bool)
    requires
        lo <= hi <= lines@.len(),
    ensures
        ok ==> forall|pc: int|
            lo <= pc < hi ==> match #[trigger] lines@[pc] {
                FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                _ => true,
            },
{
    let mut pc = lo;
    while pc < hi
        invariant
            lo <= pc <= hi <= lines@.len(),
            forall|k: int|
                lo <= k < pc ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                    _ => true,
                },
        decreases hi - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } }) {
            return false;
        }
        pc += 1;
    }
    true
}

/// Verified scanner for Consumer WG `1..W` head (`cons_label_pc..=cons_wgmma_fence_pc`).
pub(super) fn scan_cons_head(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    at_split: ExecWgSymFile,
) -> (out: Option<ConsHeadResult>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        old(syms)@.len() == r.cons_label_pc as nat,
        exec_sym_dims_wf(ctx, p, at_split),
    ensures
        out is Some ==> {
            let res = out->Some_0;
            &&& final(syms)@.len() == r.cons_wgmma_fence_pc as nat + 1
            &&& (forall|k: int|
                0 <= k < r.cons_label_pc as int ==> #[trigger] final(syms)@[k] == old(syms)@[k])
            &&& final(syms)@[r.cons_label_pc as int]@ == at_split@
            &&& res.cons_hdr_sym@ == final(syms)@[r.cons_hdr_pc as int]@
            &&& res.at_exit@ == final(syms)@[r.cons_cond_bra_pc as int]@
            &&& res.at_fence@ == final(syms)@[r.cons_wgmma_fence_pc as int]@
            &&& res.acc_regs@.len() == ctx.lay.num_acc()
            &&& exec_sym_dims_wf(ctx, p, res.at_exit)
            &&& exec_sym_dims_wf(ctx, p, res.at_fence)
            &&& cons_head_ok(ctx, p, lines@, *r, sym_vec_view(final(syms)@), res.acc_regs@)
        },
{
    let lay = ctx.lay;
    if !matches!(lines[r.cons_label_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    match &lines[r.cons_inc_pc] {
        FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc: true } } if *regs
            == lay.cons_regs => {},
        _ => return None,
    }
    if !check_no_mov_f32(lines, r.cons_hdr_pc, r.done_label_pc) {
        return None;
    }
    let acc_regs = collect_zero_accs(
        p,
        lines,
        r.cons_inc_pc + 1,
        r.cons_hdr_pc,
        (lay.tile_n / 2) as usize,
    )?;
    let ghost at_split_v = at_split@;
    syms.push(at_split.clone_file());
    syms.push(at_split.clone_file());
    let before_last = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        at_split,
        (r.cons_inc_pc + 1, r.cons_hdr_pc - 1),
    )?;
    let pre_hdr = match &lines[r.cons_hdr_pc - 1] {
        FlatPtxLine::Inst { inst } => exec_step_sym_wf(ctx, p, &before_last, inst)?,
        _ => return None,
    };
    let ghost (pre_hdr_v, before_last_v) = (pre_hdr@, before_last@);
    syms.push(before_last);
    let ghost s1 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s1, (r.cons_inc_pc as int + 1, r.cons_hdr_pc as int - 1));
    }
    if !matches!(lines[r.cons_hdr_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let cons_hdr_sym = exec_make_loop_hdr(ctx, &pre_hdr, r.cons_carries, false)?;
    let ghost cons_hdr_v = cons_hdr_sym@;
    syms.push(cons_hdr_sym.clone_file());
    let cur = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        cons_hdr_sym.clone_file(),
        (r.cons_hdr_pc + 1, r.cons_cond_bra_pc),
    )?;
    match &lines[r.cons_cond_bra_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => {
            if (pred.id as usize) >= cur.p.len() || !sym_pred_eq(
                cur.p[pred.id as usize],
                WgSymPred::KCond,
            ) {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(r.cons_exit_label_pc) {
                return None;
            }
        },
        _ => return None,
    }
    if !exec_check_no_scope(lines, r.cons_cond_bra_pc, CollectiveScope::Block) {
        return None;
    }
    let at_exit = cur.clone_file();
    let after_cond = cur.clone_file();
    syms.push(cur);
    let ghost s2 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s2, (r.cons_hdr_pc as int + 1, r.cons_cond_bra_pc as int));
    }
    let at_wait_lbl = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        after_cond,
        (r.cons_cond_bra_pc + 1, r.cons_wait_label_pc),
    )?;
    if !matches!(lines[r.cons_wait_label_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let wait_pred = match (&lines[r.cons_wait_pc], &lines[r.cons_wait_bra_pc]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::AddrReg { addr },
                    parity: ParityOperand::Reg { reg: pr },
                    pred,
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
        ) => {
            let want_mb = WgSymU32::SmemAddr {
                region: lay.full_region,
                slot_stride: 8,
                wg_a_off: false,
                const_off: 0,
            };
            if (addr.id as usize) >= at_wait_lbl.r.len() || !sym_u32_eq(
                at_wait_lbl.r[addr.id as usize],
                want_mb,
            ) {
                return None;
            }
            if (pr.id as usize) >= at_wait_lbl.r.len() || !sym_u32_eq(
                at_wait_lbl.r[pr.id as usize],
                WgSymU32::RingParity,
            ) {
                return None;
            }
            if bp.id != pred.id || (pred.id as usize) >= at_wait_lbl.p.len() {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(r.cons_wait_label_pc) {
                return None;
            }
            *pred
        },
        _ => return None,
    };
    let after_wait = exec_set_wait_ready(ctx, p, &at_wait_lbl, wait_pred);
    if !exec_sym_subsumes(&after_wait, &at_wait_lbl) {
        return None;
    }
    syms.push(at_wait_lbl.clone_file());
    let ghost s3 = syms@;
    proof {
        lemma_close_range(
            ctx,
            lines@,
            s3,
            (r.cons_cond_bra_pc as int + 1, r.cons_wait_label_pc as int),
        );
    }
    syms.push(at_wait_lbl);
    syms.push(after_wait.clone_file());
    let at_fence = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        after_wait,
        (r.cons_wait_bra_pc + 1, r.cons_wgmma_fence_pc),
    )?;
    if !matches!(lines[r.cons_wgmma_fence_pc], FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }) {
        return None;
    }
    let at_fence_out = at_fence.clone_file();
    syms.push(at_fence);
    let ghost s4 = syms@;
    proof {
        lemma_close_range(
            ctx,
            lines@,
            s4,
            (r.cons_wait_bra_pc as int + 1, r.cons_wgmma_fence_pc as int),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s1,
            syms@,
            (r.cons_inc_pc as int + 1, r.cons_hdr_pc as int - 1),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s2,
            syms@,
            (r.cons_hdr_pc as int + 1, r.cons_cond_bra_pc as int),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s3,
            syms@,
            (r.cons_cond_bra_pc as int + 1, r.cons_wait_label_pc as int),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s4,
            syms@,
            (r.cons_wait_bra_pc as int + 1, r.cons_wgmma_fence_pc as int),
        );
        assert(forall|k: int| 0 <= k < r.cons_hdr_pc as int ==> #[trigger] syms@[k] == s1[k]);
        assert(forall|k: int| 0 <= k <= r.cons_cond_bra_pc as int ==> #[trigger] syms@[k] == s2[k]);
        assert(forall|k: int|
            0 <= k <= r.cons_wait_label_pc as int ==> #[trigger] syms@[k] == s3[k]);
        assert(forall|pc: int|
            (r.cons_label_pc as int) <= pc <= (r.cons_wgmma_fence_pc as int) ==> exec_sym_dims_wf(
                ctx,
                p,
                #[trigger] syms@[pc],
            ));
        let sa = sym_vec_view(syms@);
        assert(sa[r.cons_label_pc as int] == at_split_v);
        assert(sa[r.cons_hdr_pc as int - 1] == before_last_v && sa[r.cons_hdr_pc as int]
            == cons_hdr_v);
        reveal(sym_step_rel);
        assert(match lines@[r.cons_hdr_pc as int - 1] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                sa[r.cons_hdr_pc as int - 1],
                inst,
                pre_hdr_v,
            ) && wg_loop_entry_ok(pre_hdr_v, sa[r.cons_hdr_pc as int], false),
            _ => false,
        });
        reveal(cons_head_ok);
    }
    Some(ConsHeadResult { acc_regs, cons_hdr_sym, at_exit, at_fence: at_fence_out })
}

} // verus!
