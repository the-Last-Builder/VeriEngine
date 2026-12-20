//! Verified symbolic scanner for Producer WG 0 head (`prod_dec_pc..=prod_wait_bra_pc`).
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::helpers::*;
use super::prescan::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub(super) open spec fn prod_head_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    sym: Seq<WgSymFile>,
) -> bool {
    let lay = ctx.lay;
    &&& sym.len() > r.prod_wait_bra_pc as nat
    &&& (forall|pc: int|
        (r.prod_dec_pc as int) <= pc <= (r.prod_wait_bra_pc as int) ==> {
            &&& (#[trigger] sym[pc]).r.len() == p.reg_r_count as nat
            &&& sym[pc].rd.len() == p.reg_rd_count as nat
            &&& sym[pc].p.len() == p.reg_p_count as nat
            &&& wg_sym_file_wf(lay, ctx.epi_off, sym[pc])
        })
    &&& sym[r.prod_dec_pc as int] == sym[r.split_bra_pc as int]
    &&& lines[r.prod_dec_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { regs: lay.prod_regs, is_inc: false },
    })
    &&& sym[r.prod_dec_pc as int + 1] == sym[r.prod_dec_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.prod_dec_pc as int + 1,
        r.prod_leader_bra_pc as int,
    )
    &&& match lines[r.prod_leader_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[r.prod_leader_bra_pc as int].p.len()
            && sym[r.prod_leader_bra_pc as int].p[pred.id as int] == WgSymPred::IsLeader
            && spec_find_label(lines, target_label) == Some(r.prod_skip_label_pc as nat),
        _ => false,
    }
    &&& sym[r.prod_leader_bra_pc as int + 1] == sym[r.prod_leader_bra_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.prod_leader_bra_pc as int + 1,
        r.prod_hdr_pc as int - 1,
    )
    &&& match lines[r.prod_hdr_pc as int - 1] {
        FlatPtxLine::Inst { inst } => exists|pre_hdr: WgSymFile| #[trigger]
            wg_step_sym_inst(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                sym[r.prod_hdr_pc as int - 1],
                inst,
                pre_hdr,
            ) && wg_loop_entry_ok(pre_hdr, sym[r.prod_hdr_pc as int], true),
        _ => false,
    }
    &&& lines[r.prod_hdr_pc as int] is Label
    &&& sym[r.prod_hdr_pc as int + 1] == sym[r.prod_hdr_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.prod_hdr_pc as int + 1,
        r.prod_cond_bra_pc as int,
    )
    &&& match lines[r.prod_cond_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[r.prod_cond_bra_pc as int].p.len()
            && sym[r.prod_cond_bra_pc as int].p[pred.id as int] == WgSymPred::KCond
            && spec_find_label(lines, target_label) == Some(r.prod_exit_label_pc as nat),
        _ => false,
    }
    &&& sym[r.prod_cond_bra_pc as int + 1] == sym[r.prod_cond_bra_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.prod_cond_bra_pc as int + 1,
        r.prod_wait_label_pc as int,
    )
    &&& lines[r.prod_wait_label_pc as int] is Label && sym[r.prod_wait_pc as int]
        == sym[r.prod_wait_label_pc as int]
    &&& match (lines[r.prod_wait_pc as int], lines[r.prod_wait_bra_pc as int]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::AddrReg { addr },
                    parity: ParityOperand::Reg { reg: pr },
                    pred,
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
        ) => (addr.id as int) < sym[r.prod_wait_pc as int].r.len()
            && sym[r.prod_wait_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.empty_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        } && (pr.id as int) < sym[r.prod_wait_pc as int].r.len()
            && sym[r.prod_wait_pc as int].r[pr.id as int] == WgSymU32::RingParity && bp == pred && (
        pred.id as int) < sym[r.prod_wait_pc as int].p.len() && spec_find_label(lines, target_label)
            == Some(r.prod_wait_label_pc as nat) && sym[r.prod_wait_bra_pc as int] == WgSymFile {
            p: sym[r.prod_wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
            ..sym[r.prod_wait_pc as int]
        } && wg_sym_subsumes(sym[r.prod_wait_bra_pc as int], sym[r.prod_wait_label_pc as int]),
        _ => false,
    }
}

pub(super) fn scan_prod_head(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    at_split: &ExecWgSymFile,
) -> (out: Option<(ExecWgSymFile, ExecWgSymFile)>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        old(syms)@.len() == r.split_bra_pc as nat + 1,
        at_split@ == old(syms)@[r.split_bra_pc as int]@,
        exec_sym_dims_wf(ctx, p, *at_split),
    ensures
        out is Some ==> {
            let (prod_hdr_sym, after_wait) = out->Some_0;
            &&& final(syms)@.len() == r.prod_wait_bra_pc as nat + 1
            &&& (forall|k: int|
                0 <= k <= r.split_bra_pc as int ==> #[trigger] final(syms)@[k] == old(syms)@[k])
            &&& prod_hdr_sym@ == final(syms)@[r.prod_hdr_pc as int]@
            &&& after_wait@ == final(syms)@[r.prod_wait_bra_pc as int]@
            &&& exec_sym_dims_wf(ctx, p, after_wait)
            &&& prod_head_ok(ctx, p, lines@, *r, sym_vec_view(final(syms)@))
        },
{
    let lay = ctx.lay;
    match &lines[r.prod_dec_pc] {
        FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs, is_inc: false } } if *regs
            == lay.prod_regs => {},
        _ => return None,
    }
    syms.push(at_split.clone_file());
    let cur = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        at_split.clone_file(),
        (r.prod_dec_pc + 1, r.prod_leader_bra_pc),
    )?;
    match &lines[r.prod_leader_bra_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => {
            if (pred.id as usize) >= cur.p.len() || !sym_pred_eq(
                cur.p[pred.id as usize],
                WgSymPred::IsLeader,
            ) {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(r.prod_skip_label_pc) {
                return None;
            }
        },
        _ => return None,
    }
    let after_leader = cur.clone_file();
    syms.push(cur);
    let ghost s1 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s1, (r.prod_dec_pc as int + 1, r.prod_leader_bra_pc as int));
    }
    let before_last = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        after_leader,
        (r.prod_leader_bra_pc + 1, r.prod_hdr_pc - 1),
    )?;
    let pre_hdr = match &lines[r.prod_hdr_pc - 1] {
        FlatPtxLine::Inst { inst } => exec_step_sym_wf(ctx, p, &before_last, inst)?,
        _ => return None,
    };
    let ghost pre_hdr_v = pre_hdr@;
    let ghost before_last_v = before_last@;
    syms.push(before_last);
    let ghost s2 = syms@;
    proof {
        lemma_close_range(
            ctx,
            lines@,
            s2,
            (r.prod_leader_bra_pc as int + 1, r.prod_hdr_pc as int - 1),
        );
    }
    if !matches!(lines[r.prod_hdr_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let prod_hdr_sym = exec_make_loop_hdr(ctx, &pre_hdr, r.prod_carries, true)?;
    let ghost prod_hdr_v = prod_hdr_sym@;
    syms.push(prod_hdr_sym.clone_file());
    let cur = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        prod_hdr_sym.clone_file(),
        (r.prod_hdr_pc + 1, r.prod_cond_bra_pc),
    )?;
    match &lines[r.prod_cond_bra_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => {
            if (pred.id as usize) >= cur.p.len() || !sym_pred_eq(
                cur.p[pred.id as usize],
                WgSymPred::KCond,
            ) {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(r.prod_exit_label_pc) {
                return None;
            }
        },
        _ => return None,
    }
    let after_cond = cur.clone_file();
    syms.push(cur);
    let ghost s3 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s3, (r.prod_hdr_pc as int + 1, r.prod_cond_bra_pc as int));
    }
    let at_wait_lbl = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        after_cond,
        (r.prod_cond_bra_pc + 1, r.prod_wait_label_pc),
    )?;
    if !matches!(lines[r.prod_wait_label_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let wait_pred = match (&lines[r.prod_wait_pc], &lines[r.prod_wait_bra_pc]) {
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
                region: lay.empty_region,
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
            if exec_find_label(lines, *target_label) != Some(r.prod_wait_label_pc) {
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
    let ghost s4 = syms@;
    proof {
        lemma_close_range(
            ctx,
            lines@,
            s4,
            (r.prod_cond_bra_pc as int + 1, r.prod_wait_label_pc as int),
        );
    }
    syms.push(at_wait_lbl);
    syms.push(after_wait.clone_file());
    proof {
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s1,
            syms@,
            (r.prod_dec_pc as int + 1, r.prod_leader_bra_pc as int),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s2,
            syms@,
            (r.prod_leader_bra_pc as int + 1, r.prod_hdr_pc as int - 1),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s3,
            syms@,
            (r.prod_hdr_pc as int + 1, r.prod_cond_bra_pc as int),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s4,
            syms@,
            (r.prod_cond_bra_pc as int + 1, r.prod_wait_label_pc as int),
        );
        assert(forall|k: int|
            0 <= k <= r.prod_leader_bra_pc as int ==> #[trigger] syms@[k] == s1[k]);
        assert(forall|k: int| 0 <= k < r.prod_hdr_pc as int ==> #[trigger] syms@[k] == s2[k]);
        assert(forall|k: int| 0 <= k <= r.prod_cond_bra_pc as int ==> #[trigger] syms@[k] == s3[k]);
        assert(forall|k: int|
            0 <= k <= r.prod_wait_label_pc as int ==> #[trigger] syms@[k] == s4[k]);
        assert(forall|pc: int|
            (r.prod_dec_pc as int) <= pc <= (r.prod_wait_bra_pc as int) ==> exec_sym_dims_wf(
                ctx,
                p,
                #[trigger] syms@[pc],
            ));
        let sa = sym_vec_view(syms@);
        assert(sa[r.prod_hdr_pc as int - 1] == before_last_v && sa[r.prod_hdr_pc as int]
            == prod_hdr_v);
        reveal(sym_step_rel);
        assert(match lines@[r.prod_hdr_pc as int - 1] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                sa[r.prod_hdr_pc as int - 1],
                inst,
                pre_hdr_v,
            ) && wg_loop_entry_ok(pre_hdr_v, sa[r.prod_hdr_pc as int], true),
            _ => false,
        });
        reveal(prod_head_ok);
    }
    Some((prod_hdr_sym, after_wait))
}

pub(super) proof fn lemma_lift_prod_head_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    ss: (Seq<WgSymFile>, Seq<WgSymFile>),
)
    requires
        raw_pcs_ordered(r, lines.len()),
        prod_head_ok(ctx, p, lines, r, ss.0),
        ss.1.len() > r.prod_wait_bra_pc as nat,
        forall|k: int| 0 <= k <= r.prod_wait_bra_pc as int ==> #[trigger] ss.1[k] == ss.0[k],
    ensures
        prod_head_ok(ctx, p, lines, r, ss.1),
{
    reveal(prod_head_ok);
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.prod_dec_pc as int + 1, r.prod_leader_bra_pc as int),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.prod_leader_bra_pc as int + 1, r.prod_hdr_pc as int - 1),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.prod_hdr_pc as int + 1, r.prod_cond_bra_pc as int),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.prod_cond_bra_pc as int + 1, r.prod_wait_label_pc as int),
    );
    assert(ss.1[r.prod_hdr_pc as int - 1] == ss.0[r.prod_hdr_pc as int - 1]
        && ss.1[r.prod_hdr_pc as int] == ss.0[r.prod_hdr_pc as int]);
}

} // verus!
