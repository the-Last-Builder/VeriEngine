//! Verified symbolic scanner for Producer WG 0 (`prod_dec_pc..cons_label_pc`),
//! split into entry/wait (`prod_dec_pc..=prod_wait_bra_pc`) and TMA/backedge
//! (`prod_wait_bra_pc+1..cons_label_pc`) for fast, zero-rlimit verification.
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::helpers::*;
use super::prescan::*;
use super::scan_prod_head::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Verified Producer WG 0 postcondition matching `wg_pcs_valid` on `prod_dec_pc..cons_label_pc`.
#[verifier::opaque]
pub(super) open spec fn prod_scan_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    sym: Seq<WgSymFile>,
) -> bool {
    let lay = ctx.lay;
    let tx_bytes = (lay.a_bytes + lay.b_bytes) as u32;
    &&& raw_pcs_ordered(r, lines.len())
    &&& sym.len() >= r.cons_label_pc as nat
    &&& (forall|pc: int|
        (r.prod_dec_pc as int) <= pc < (r.cons_label_pc as int) ==> {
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
        } && wg_sym_subsumes(sym[r.prod_wait_bra_pc as int], sym[r.prod_wait_label_pc as int])
            && sym[r.prod_wait_bra_pc as int + 1] == sym[r.prod_wait_bra_pc as int],
        _ => false,
    }
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.prod_wait_bra_pc as int + 1,
        r.prod_tma_a_pc as int,
    )
    &&& sym[r.prod_tma_b_pc as int] == sym[r.prod_tma_a_pc as int]
    &&& sym[r.prod_tx_pc as int] == sym[r.prod_tma_a_pc as int]
    &&& sym[r.prod_tx_pc as int + 1] == sym[r.prod_tx_pc as int]
    &&& match lines[r.prod_tma_a_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id,
                desc_rd,
                dst_smem,
                coords,
                mbar: MbarTarget::AddrReg { addr },
            },
        } => map_id == lay.a_map_id && coords@.len() == 2 && (desc_rd.id as int)
            < sym[r.prod_tma_a_pc as int].rd.len()
            && sym[r.prod_tma_a_pc as int].rd[desc_rd.id as int] == WgSymU64::TensorMap(
            lay.a_param_id,
        ) && (dst_smem.id as int) < sym[r.prod_tma_a_pc as int].r.len()
            && sym[r.prod_tma_a_pc as int].r[dst_smem.id as int] == WgSymU32::SmemAddr {
            region: lay.arena_region,
            slot_stride: lay.slot_stride,
            wg_a_off: false,
            const_off: 0,
        } && (coords@[0].id as int) < sym[r.prod_tma_a_pc as int].r.len()
            && sym[r.prod_tma_a_pc as int].r[coords@[0].id as int] == WgSymU32::LoopK && (
        coords@[1].id as int) < sym[r.prod_tma_a_pc as int].r.len()
            && sym[r.prod_tma_a_pc as int].r[coords@[1].id as int] == WgSymU32::MBase && (
        addr.id as int) < sym[r.prod_tma_a_pc as int].r.len()
            && sym[r.prod_tma_a_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& match lines[r.prod_tma_b_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id,
                desc_rd,
                dst_smem,
                coords,
                mbar: MbarTarget::AddrReg { addr },
            },
        } => map_id == lay.b_map_id && coords@.len() == 2 && (desc_rd.id as int)
            < sym[r.prod_tma_b_pc as int].rd.len()
            && sym[r.prod_tma_b_pc as int].rd[desc_rd.id as int] == WgSymU64::TensorMap(
            lay.b_param_id,
        ) && (dst_smem.id as int) < sym[r.prod_tma_b_pc as int].r.len()
            && sym[r.prod_tma_b_pc as int].r[dst_smem.id as int] == WgSymU32::SmemAddr {
            region: lay.arena_region,
            slot_stride: lay.slot_stride,
            wg_a_off: false,
            const_off: lay.b_off,
        } && (coords@[0].id as int) < sym[r.prod_tma_b_pc as int].r.len()
            && sym[r.prod_tma_b_pc as int].r[coords@[0].id as int] == WgSymU32::LoopK && (
        coords@[1].id as int) < sym[r.prod_tma_b_pc as int].r.len()
            && sym[r.prod_tma_b_pc as int].r[coords@[1].id as int] == WgSymU32::NBase && (
        addr.id as int) < sym[r.prod_tma_b_pc as int].r.len()
            && sym[r.prod_tma_b_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& match lines[r.prod_tx_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx {
                target: MbarTarget::AddrReg { addr },
                tx_bytes: tb,
            },
        } => tb == tx_bytes && (addr.id as int) < sym[r.prod_tx_pc as int].r.len()
            && sym[r.prod_tx_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.prod_tx_pc as int + 1,
        r.prod_back_bra_pc as int,
    )
    &&& match lines[r.prod_back_bra_pc as int] {
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            r.prod_hdr_pc as nat,
        ),
        _ => false,
    }
    &&& wg_loop_backedge_ok(sym[r.prod_back_bra_pc as int], sym[r.prod_hdr_pc as int])
    &&& lines[r.prod_exit_label_pc as int] is Label && lines[r.prod_skip_label_pc as int] is Label
    &&& match lines[r.prod_done_bra_pc as int] {
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            r.done_label_pc as nat,
        ),
        _ => false,
    }
    &&& lines[r.done_label_pc as int] is Label && lines[r.ret_pc as int] == FlatPtxLine::Ret
    &&& !branch_controls_scope(lines, r.prod_cond_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, r.prod_cond_bra_pc as int, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, r.prod_cond_bra_pc as int, CollectiveScope::Warpgroup)
    &&& !branch_controls_scope(lines, r.prod_leader_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, r.prod_leader_bra_pc as int, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, r.prod_leader_bra_pc as int, CollectiveScope::Warpgroup)
    &&& (forall|pc: int|
        0 <= pc < (r.cons_label_pc as int) ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst {
                inst: KernelInst::SubU32 { .. }
                | KernelInst::MovF32 { .. },
            } => false,
            _ => true,
        })
}

fn check_no_sub_or_mov_f32(lines: &Vec<FlatPtxLine>, hi: usize) -> (ok: bool)
    requires
        hi <= lines@.len(),
    ensures
        ok ==> forall|pc: int|
            0 <= pc < hi ==> match #[trigger] lines@[pc] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SubU32 { .. }
                    | KernelInst::MovF32 { .. },
                } => false,
                _ => true,
            },
{
    let mut pc: usize = 0;
    while pc < hi
        invariant
            0 <= pc <= hi <= lines@.len(),
            forall|k: int|
                0 <= k < pc ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::SubU32 { .. }
                        | KernelInst::MovF32 { .. },
                    } => false,
                    _ => true,
                },
        decreases hi - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::SubU32 { .. } | KernelInst::MovF32 { .. } }) {
            return false;
        }
        pc += 1;
    }
    true
}

/// Lift `prod_scan_ok` from a prefix `s1` to a longer `s2`.
pub(super) proof fn lemma_lift_prod_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    ss: (Seq<WgSymFile>, Seq<WgSymFile>),
)
    requires
        prod_scan_ok(ctx, p, lines, r, ss.0),
        ss.1.len() >= r.cons_label_pc as nat,
        forall|k: int| 0 <= k < r.cons_label_pc as int ==> #[trigger] ss.1[k] == ss.0[k],
    ensures
        prod_scan_ok(ctx, p, lines, r, ss.1),
{
    reveal(prod_scan_ok);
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
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.prod_wait_bra_pc as int + 1, r.prod_tma_a_pc as int),
    );
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.prod_tx_pc as int + 1, r.prod_back_bra_pc as int),
    );
    assert(ss.1[r.prod_hdr_pc as int - 1] == ss.0[r.prod_hdr_pc as int - 1]
        && ss.1[r.prod_hdr_pc as int] == ss.0[r.prod_hdr_pc as int]);
}

/// Verified scanner for Producer WG 0 (`prod_dec_pc..cons_label_pc`).
pub(super) fn verify_producer_loop(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    at_split: &ExecWgSymFile,
) -> (ok: bool)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        old(syms)@.len() == r.split_bra_pc as nat + 1,
        at_split@ == old(syms)@[r.split_bra_pc as int]@,
        exec_sym_dims_wf(ctx, p, *at_split),
    ensures
        ok ==> {
            &&& final(syms)@.len() == r.cons_label_pc as nat
            &&& (forall|k: int|
                0 <= k <= r.split_bra_pc as int ==> #[trigger] final(syms)@[k] == old(syms)@[k])
            &&& prod_scan_ok(ctx, p, lines@, *r, sym_vec_view(final(syms)@))
        },
{
    let lay = ctx.lay;
    let tx_bytes: u32 = lay.a_bytes + lay.b_bytes;
    let (prod_hdr_sym, after_wait) = match scan_prod_head(ctx, p, lines, r, syms, at_split) {
        Some(v) => v,
        None => return false,
    };
    let ghost s_head = syms@;
    let at_tma = match exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        after_wait,
        (r.prod_wait_bra_pc + 1, r.prod_tma_a_pc),
    ) {
        Some(v) => v,
        None => return false,
    };
    let want_full = WgSymU32::SmemAddr {
        region: lay.full_region,
        slot_stride: 8,
        wg_a_off: false,
        const_off: 0,
    };
    match &lines[r.prod_tma_a_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id,
                desc_rd,
                dst_smem,
                coords,
                mbar: MbarTarget::AddrReg { addr },
            },
        } => {
            let want_a = WgSymU32::SmemAddr {
                region: lay.arena_region,
                slot_stride: lay.slot_stride,
                wg_a_off: false,
                const_off: 0,
            };
            if *map_id != lay.a_map_id || coords.len() != 2 {
                return false;
            }
            if (desc_rd.id as usize) >= at_tma.rd.len() || !sym_u64_eq(
                at_tma.rd[desc_rd.id as usize],
                WgSymU64::TensorMap(lay.a_param_id),
            ) {
                return false;
            }
            if (dst_smem.id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[dst_smem.id as usize],
                want_a,
            ) {
                return false;
            }
            if (coords[0].id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[coords[0].id as usize],
                WgSymU32::LoopK,
            ) {
                return false;
            }
            if (coords[1].id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[coords[1].id as usize],
                WgSymU32::MBase,
            ) {
                return false;
            }
            if (addr.id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[addr.id as usize],
                want_full,
            ) {
                return false;
            }
        },
        _ => return false,
    }
    match &lines[r.prod_tma_b_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id,
                desc_rd,
                dst_smem,
                coords,
                mbar: MbarTarget::AddrReg { addr },
            },
        } => {
            let want_b = WgSymU32::SmemAddr {
                region: lay.arena_region,
                slot_stride: lay.slot_stride,
                wg_a_off: false,
                const_off: lay.b_off,
            };
            if *map_id != lay.b_map_id || coords.len() != 2 {
                return false;
            }
            if (desc_rd.id as usize) >= at_tma.rd.len() || !sym_u64_eq(
                at_tma.rd[desc_rd.id as usize],
                WgSymU64::TensorMap(lay.b_param_id),
            ) {
                return false;
            }
            if (dst_smem.id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[dst_smem.id as usize],
                want_b,
            ) {
                return false;
            }
            if (coords[0].id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[coords[0].id as usize],
                WgSymU32::LoopK,
            ) {
                return false;
            }
            if (coords[1].id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[coords[1].id as usize],
                WgSymU32::NBase,
            ) {
                return false;
            }
            if (addr.id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[addr.id as usize],
                want_full,
            ) {
                return false;
            }
        },
        _ => return false,
    }
    match &lines[r.prod_tx_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx {
                target: MbarTarget::AddrReg { addr },
                tx_bytes: tb,
            },
        } => {
            if *tb != tx_bytes || (addr.id as usize) >= at_tma.r.len() || !sym_u32_eq(
                at_tma.r[addr.id as usize],
                want_full,
            ) {
                return false;
            }
        },
        _ => return false,
    }
    syms.push(at_tma.clone_file());
    let ghost s5 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s5, (r.prod_wait_bra_pc as int + 1, r.prod_tma_a_pc as int));
    }
    syms.push(at_tma.clone_file());
    syms.push(at_tma.clone_file());
    let at_back = match exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        at_tma,
        (r.prod_tx_pc + 1, r.prod_back_bra_pc),
    ) {
        Some(v) => v,
        None => return false,
    };
    match &lines[r.prod_back_bra_pc] {
        FlatPtxLine::Branch { target_label } if exec_find_label(lines, *target_label) == Some(
            r.prod_hdr_pc,
        ) => {},
        _ => return false,
    }
    if !exec_check_loop_backedge(&at_back, &prod_hdr_sym) {
        return false;
    }
    syms.push(at_back);
    let ghost s6 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s6, (r.prod_tx_pc as int + 1, r.prod_back_bra_pc as int));
    }
    if !matches!(lines[r.prod_exit_label_pc], FlatPtxLine::Label { .. }) {
        return false;
    }
    if !matches!(lines[r.prod_skip_label_pc], FlatPtxLine::Label { .. }) {
        return false;
    }
    match &lines[r.prod_done_bra_pc] {
        FlatPtxLine::Branch { target_label } if exec_find_label(lines, *target_label) == Some(
            r.done_label_pc,
        ) => {},
        _ => return false,
    }
    if !matches!(lines[r.done_label_pc], FlatPtxLine::Label { .. })
        || !matches!(lines[r.ret_pc], FlatPtxLine::Ret) {
        return false;
    }
    syms.push(at_split.clone_file());
    syms.push(at_split.clone_file());
    syms.push(at_split.clone_file());
    if !check_no_sub_or_mov_f32(lines, r.cons_label_pc) {
        return false;
    }
    if !exec_check_no_scope(lines, r.prod_cond_bra_pc, CollectiveScope::Block)
        || !exec_check_no_scope(lines, r.prod_cond_bra_pc, CollectiveScope::Warp)
        || !exec_check_no_scope(lines, r.prod_cond_bra_pc, CollectiveScope::Warpgroup)
        || !exec_check_no_scope(lines, r.prod_leader_bra_pc, CollectiveScope::Block)
        || !exec_check_no_scope(lines, r.prod_leader_bra_pc, CollectiveScope::Warp)
        || !exec_check_no_scope(lines, r.prod_leader_bra_pc, CollectiveScope::Warpgroup) {
        return false;
    }
    proof {
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s5,
            syms@,
            (r.prod_wait_bra_pc as int + 1, r.prod_tma_a_pc as int),
        );
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s6,
            syms@,
            (r.prod_tx_pc as int + 1, r.prod_back_bra_pc as int),
        );
        assert(forall|k: int|
            0 <= k <= r.prod_wait_bra_pc as int ==> #[trigger] sym_vec_view(syms@)[k]
                == sym_vec_view(s_head)[k]);
        assert(forall|k: int| 0 <= k <= r.prod_tma_a_pc as int ==> #[trigger] syms@[k] == s5[k]);
        assert(forall|k: int| 0 <= k <= r.prod_back_bra_pc as int ==> #[trigger] syms@[k] == s6[k]);
        assert(forall|pc: int|
            (r.prod_wait_bra_pc as int) < pc < (r.cons_label_pc as int) ==> exec_sym_dims_wf(
                ctx,
                p,
                #[trigger] syms@[pc],
            ));
        lemma_lift_prod_head_ok(ctx, p, lines@, *r, (sym_vec_view(s_head), sym_vec_view(syms@)));
        reveal(prod_head_ok);
        reveal(prod_scan_ok);
    }
    true
}

} // verus!
