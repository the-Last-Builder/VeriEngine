//! Verified symbolic scanner for Consumer WG `1..W` epilogue
//! (`cons_exit_label_pc..=ret_pc`): `cons_epi_ok` spec, `GlobalStore` scanner,
//! and dispatch to `scan_epi_tma::scan_tma_s2g_epilogue`.
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::super::{WgEpiloguePlan, WgLayout, WgStoreSite};
use super::helpers::*;
use super::prescan::*;
use super::scan_epi_tma::scan_tma_s2g_epilogue;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Agreement between `RawWgSkeleton::epi_tma` and the constructed `WgEpiloguePlan`.
pub(super) open spec fn epi_matches_raw(raw_tma: Option<RawEpiTma>, epi: WgEpiloguePlan) -> bool {
    match (raw_tma, epi) {
        (None, WgEpiloguePlan::GlobalStore { .. }) => true,
        (
            Some(et),
            WgEpiloguePlan::TmaStoreS2g {
                epi_bar_region,
                epi_bar_init_pc,
                epi_off,
                epi_bytes,
                epi_swizzle,
                c_map_id,
                c_param_id,
                ..
            },
        ) => epi_bar_region == et.epi_bar_region && epi_bar_init_pc == et.epi_bar_init_pc && epi_off
            == et.epi_off && epi_bytes == et.epi_bytes && epi_swizzle == et.epi_swizzle && c_map_id
            == et.c_map_id && c_param_id == et.c_param_id,
        _ => false,
    }
}

/// Verified postcondition for Consumer WG `1..W` epilogue (`cons_exit_label_pc..=ret_pc`).
#[verifier::opaque]
pub(super) open spec fn cons_epi_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    sym: Seq<WgSymFile>,
    acc_epi: (Seq<RegF32>, WgEpiloguePlan),
) -> bool {
    let lay = ctx.lay;
    let (acc_regs, epi) = acc_epi;
    &&& raw_pcs_ordered(r, lines.len())
    &&& sym.len() == lines.len()
    &&& sym[r.cons_exit_label_pc as int + 1] == sym[r.cons_exit_label_pc as int]
    &&& (forall|pc: int|
        (r.cons_exit_label_pc as int) < pc < lines.len() ==> {
            &&& (#[trigger] sym[pc]).r.len() == p.reg_r_count as nat
            &&& sym[pc].rd.len() == p.reg_rd_count as nat
            &&& sym[pc].p.len() == p.reg_p_count as nat
            &&& wg_sym_file_wf(lay, ctx.epi_off, sym[pc])
        })
    &&& match epi {
        WgEpiloguePlan::GlobalStore { stores } => {
            &&& r.epi_tma is None
            &&& stores@.len() == lay.num_acc()
            &&& (forall|a: int, b: int|
                0 <= a < b < stores@.len() ==> stores@[a].pc < stores@[b].pc)
            &&& (forall|k: int|
                0 <= k < stores@.len() ==> {
                    let st = #[trigger] stores@[k];
                    &&& (r.cons_exit_label_pc as int) < (st.pc as int) < (r.done_label_pc as int)
                    &&& st.acc_idx == k as u32 && st.val_f == acc_regs[k]
                    &&& st.row_off == (8 * ((k % 4) / 2)) as u32
                    &&& st.col_off == (8 * (k / 4) + (k % 2)) as u32
                    &&& (st.addr_rd.id as int) < sym[st.pc as int].rd.len()
                    &&& sym[st.pc as int].rd[st.addr_rd.id as int] == WgSymU64::OutAddr {
                        row_off: st.row_off,
                        col_off: st.col_off,
                        elem_bytes: lay.elem_bytes(),
                    }
                    &&& sym[st.pc as int + 1] == sym[st.pc as int]
                    &&& match lines[st.pc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                        } => lay.out_dtype is F32 && addr_rd == st.addr_rd && val_f == st.val_f,
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. },
                        } => lay.out_dtype is Bf16 && addr_rd == st.addr_rd && val_f == st.val_f,
                        _ => false,
                    }
                })
            &&& (forall|pc: int|
                (r.cons_exit_label_pc as int) < pc < (r.done_label_pc as int) && (forall|k: int|
                    0 <= k < stores@.len() ==> stores@[k].pc as int != pc)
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
        },
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_bar_init_pc,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            c_param_id,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_label_pc,
            wait_pc,
            wait_bra_pc,
            leader_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            skip_label_pc,
        } => {
            &&& r.epi_tma == Some(
                RawEpiTma {
                    epi_bar_region,
                    epi_bar_init_pc,
                    epi_off,
                    epi_bytes,
                    epi_swizzle,
                    c_map_id,
                    c_param_id,
                    fence_pc,
                    arr_pc,
                    wait_label_pc,
                    wait_pc,
                    wait_bra_pc,
                    leader_bra_pc,
                    s2g_pc,
                    commit_pc,
                    bulk_wait_pc,
                    skip_label_pc,
                },
            )
            &&& (r.cons_exit_label_pc as int) < (fence_pc as int)
            &&& fence_pc + 1 == arr_pc && arr_pc + 1 == wait_label_pc
            &&& wait_label_pc + 1 == wait_pc && wait_pc + 1 == wait_bra_pc
            &&& wait_bra_pc < leader_bra_pc && leader_bra_pc + 1 == s2g_pc
            &&& s2g_pc + 1 == commit_pc && commit_pc + 1 == bulk_wait_pc
            &&& bulk_wait_pc + 1 == skip_label_pc && skip_label_pc + 1 == r.done_label_pc
            &&& stmatrix_sites@.len() == lay.num_acc() / 8
            &&& (forall|a: int, b: int|
                0 <= a < b < stmatrix_sites@.len() ==> stmatrix_sites@[a].pc
                    < stmatrix_sites@[b].pc)
            &&& (forall|ch: int|
                0 <= ch < stmatrix_sites@.len() ==> {
                    let sm = #[trigger] stmatrix_sites@[ch];
                    &&& (r.cons_exit_label_pc as int) < (sm.pc as int) < (fence_pc as int)
                    &&& sm.chunk == ch as u32
                    &&& (sm.addr_r.id as int) < sym[sm.pc as int].r.len()
                    &&& sym[sm.pc as int].r[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
                        col_off: (32 * ch) as u32,
                        swizzle: epi_swizzle,
                    }
                    &&& (forall|j: int|
                        0 <= j < 4 ==> (sm.vals[j].id as int) < sym[sm.pc as int].r.len()
                            && sym[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
                            lo_acc: (8 * ch + 2 * j) as u32,
                            hi_acc: (8 * ch + 2 * j + 1) as u32,
                        })
                    &&& lines[sm.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StMatrixX4B16 {
                            addr_r: sm.addr_r,
                            vals_r4: sm.vals,
                            trans: false,
                        },
                    })
                    &&& sym[sm.pc as int + 1] == sym[sm.pc as int]
                })
            &&& (forall|pc: int|
                (r.cons_exit_label_pc as int) < pc < (fence_pc as int) && (forall|ch: int|
                    0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as int != pc)
                    ==> match #[trigger] lines[pc] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
                    } => (dst_r.id as int) < sym[pc].r.len() && exists|k: int|
                        #![trigger acc_regs[2 * k]]
                        0 <= 2 * k + 1 < acc_regs.len() && acc_regs[2 * k] == lo_f && acc_regs[2 * k
                            + 1] == hi_f && sym[pc + 1] == WgSymFile {
                            r: sym[pc].r.update(
                                dst_r.id as int,
                                WgSymU32::PackedBf16 {
                                    lo_acc: (2 * k) as u32,
                                    hi_acc: (2 * k + 1) as u32,
                                },
                            ),
                            ..sym[pc]
                        },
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
            &&& lines[fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            })
            &&& sym[arr_pc as int] == sym[fence_pc as int]
            &&& lines[arr_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive {
                    target: MbarTarget::StaticRegion { region_id: epi_bar_region },
                },
            })
            &&& sym[wait_label_pc as int] == sym[arr_pc as int]
            &&& lines[wait_label_pc as int] is Label && sym[wait_pc as int]
                == sym[wait_label_pc as int]
            &&& match (lines[wait_pc as int], lines[wait_bra_pc as int]) {
                (
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierWaitParity {
                            target: MbarTarget::StaticRegion { region_id },
                            parity: ParityOperand::Imm { val: 0 },
                            pred,
                        },
                    },
                    FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
                ) => region_id == epi_bar_region && bp == pred && (pred.id as int)
                    < sym[wait_pc as int].p.len() && spec_find_label(lines, target_label) == Some(
                    wait_label_pc as nat,
                ) && sym[wait_bra_pc as int] == WgSymFile {
                    p: sym[wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
                    ..sym[wait_pc as int]
                } && wg_sym_subsumes(sym[wait_bra_pc as int], sym[wait_label_pc as int])
                    && sym[wait_bra_pc as int + 1] == sym[wait_bra_pc as int],
                _ => false,
            }
            &&& wg_pure_range_ok(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                lines,
                sym,
                wait_bra_pc as int + 1,
                leader_bra_pc as int,
            )
            &&& match lines[leader_bra_pc as int] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
                    < sym[leader_bra_pc as int].p.len()
                    && sym[leader_bra_pc as int].p[pred.id as int] == WgSymPred::IsConsLeader
                    && spec_find_label(lines, target_label) == Some(skip_label_pc as nat),
                _ => false,
            }
            &&& sym[s2g_pc as int] == sym[leader_bra_pc as int]
            &&& sym[commit_pc as int] == sym[s2g_pc as int]
            &&& sym[bulk_wait_pc as int] == sym[commit_pc as int]
            &&& sym[skip_label_pc as int] == sym[bulk_wait_pc as int]
            &&& match lines[s2g_pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
                } => map_id == c_map_id && coords@.len() == 2 && (desc_rd.id as int)
                    < sym[s2g_pc as int].rd.len() && sym[s2g_pc as int].rd[desc_rd.id as int]
                    == WgSymU64::TensorMap(c_param_id) && (coords@[0].id as int)
                    < sym[s2g_pc as int].r.len() && sym[s2g_pc as int].r[coords@[0].id as int]
                    == WgSymU32::NBase && (coords@[1].id as int) < sym[s2g_pc as int].r.len()
                    && sym[s2g_pc as int].r[coords@[1].id as int] == WgSymU32::MBase && (
                src_smem.id as int) < sym[s2g_pc as int].r.len()
                    && sym[s2g_pc as int].r[src_smem.id as int] == WgSymU32::SmemAddr {
                    region: lay.arena_region,
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: epi_off,
                },
                _ => false,
            }
            &&& lines[commit_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup })
            &&& lines[bulk_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            })
            &&& lines[skip_label_pc as int] is Label
            &&& !branch_controls_scope(lines, leader_bra_pc as int, CollectiveScope::Block)
            &&& !branch_controls_scope(lines, leader_bra_pc as int, CollectiveScope::Warp)
            &&& !branch_controls_scope(lines, leader_bra_pc as int, CollectiveScope::Warpgroup)
        },
    }
}

fn check_global_store_line(
    lay: &WgLayout,
    acc_regs: &Vec<RegF32>,
    line: &FlatPtxLine,
    cur: &ExecWgSymFile,
    pc: usize,
    k: usize,
) -> (out: Option<WgStoreSite>)
    requires
        lay.tile_n == 32 || lay.tile_n == 64,
        acc_regs@.len() == lay.num_acc(),
    ensures
        out is Some ==> {
            let st = out->Some_0;
            &&& k < lay.num_acc()
            &&& st.pc == pc && st.acc_idx == k as u32 && st.val_f == acc_regs@[k as int]
            &&& st.row_off == (8 * ((k % 4) / 2)) as u32
            &&& st.col_off == (8 * (k / 4) + (k % 2)) as u32
            &&& (st.addr_rd.id as int) < cur.rd@.len()
            &&& cur.rd@[st.addr_rd.id as int] == WgSymU64::OutAddr {
                row_off: st.row_off,
                col_off: st.col_off,
                elem_bytes: lay.elem_bytes(),
            }
            &&& match *line {
                FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                } => lay.out_dtype is F32 && addr_rd == st.addr_rd && val_f == st.val_f,
                FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. },
                } => lay.out_dtype is Bf16 && addr_rd == st.addr_rd && val_f == st.val_f,
                _ => false,
            }
        },
{
    let (addr_rd, val_f) = match line {
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
        } if matches!(lay.out_dtype, Storage::F32) => (*addr_rd, *val_f),
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. },
        } if matches!(lay.out_dtype, Storage::Bf16) => (*addr_rd, *val_f),
        _ => return None,
    };
    let num_acc = (lay.tile_n / 2) as usize;
    if k >= num_acc || val_f.id != acc_regs[k].id {
        return None;
    }
    let elem_bytes: u32 = match lay.out_dtype {
        Storage::Bf16 => 2u32,
        _ => 4u32,
    };
    let row_off = (8 * ((k % 4) / 2)) as u32;
    let col_off = (8 * (k / 4) + (k % 2)) as u32;
    let want = WgSymU64::OutAddr { row_off, col_off, elem_bytes };
    if (addr_rd.id as usize) >= cur.rd.len() || !sym_u64_eq(cur.rd[addr_rd.id as usize], want) {
        return None;
    }
    Some(WgStoreSite { pc, acc_idx: k as u32, row_off, col_off, addr_rd, val_f })
}

fn scan_global_epilogue(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    acc_regs: &Vec<RegF32>,
) -> (out: Option<WgEpiloguePlan>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        r.epi_tma is None,
        old(syms)@.len() == r.cons_exit_label_pc as nat + 1,
        exec_sym_dims_wf(ctx, p, old(syms)@[r.cons_exit_label_pc as int]),
        acc_regs@.len() == ctx.lay.num_acc(),
    ensures
        out is Some ==> {
            &&& final(syms)@.len() == lines@.len()
            &&& (forall|k: int|
                0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] final(syms)@[k] == old(
                    syms,
                )@[k])
            &&& epi_matches_raw(r.epi_tma, out->Some_0)
            &&& cons_epi_ok(
                ctx,
                p,
                lines@,
                *r,
                sym_vec_view(final(syms)@),
                (acc_regs@, out->Some_0),
            )
        },
{
    let lay = ctx.lay;
    let num_acc = (lay.tile_n / 2) as usize;
    let mut cur = syms[r.cons_exit_label_pc].clone_file();
    let mut stores: Vec<WgStoreSite> = Vec::with_capacity(num_acc);
    let mut pc: usize = r.cons_exit_label_pc + 1;
    while pc < r.done_label_pc
        invariant
            scan_ctx_wf(ctx) && ctx.lay == lay,
            r.cons_exit_label_pc + 1 <= pc <= r.done_label_pc < lines@.len(),
            syms@.len() == pc && old(syms)@.len() == r.cons_exit_label_pc as nat + 1,
            exec_sym_dims_wf(ctx, p, cur),
            num_acc as nat == lay.num_acc() && stores@.len() <= num_acc && acc_regs@.len()
                == lay.num_acc(),
            pc == r.cons_exit_label_pc + 1 ==> cur@ == syms@[r.cons_exit_label_pc as int]@,
            pc > r.cons_exit_label_pc + 1 ==> syms@[r.cons_exit_label_pc as int + 1]@
                == syms@[r.cons_exit_label_pc as int]@,
            forall|k: int|
                0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] syms@[k] == old(syms)@[k],
            forall|k: int|
                (r.cons_exit_label_pc as int) < k < pc ==> exec_sym_dims_wf(
                    ctx,
                    p,
                    #[trigger] syms@[k],
                ),
            forall|a: int, b: int| 0 <= a < b < stores@.len() ==> stores@[a].pc < stores@[b].pc,
            forall|k: int|
                0 <= k < stores@.len() ==> {
                    let st = #[trigger] stores@[k];
                    &&& (r.cons_exit_label_pc as int) < (st.pc as int) < pc
                    &&& st.acc_idx == k as u32 && st.val_f == acc_regs@[k]
                    &&& st.row_off == (8 * ((k % 4) / 2)) as u32
                    &&& st.col_off == (8 * (k / 4) + (k % 2)) as u32
                    &&& (st.addr_rd.id as int) < syms@[st.pc as int].rd@.len()
                    &&& syms@[st.pc as int].rd@[st.addr_rd.id as int] == WgSymU64::OutAddr {
                        row_off: st.row_off,
                        col_off: st.col_off,
                        elem_bytes: lay.elem_bytes(),
                    }
                    &&& (if st.pc + 1 == pc {
                        cur@
                    } else {
                        syms@[st.pc as int + 1]@
                    }) == syms@[st.pc as int]@
                    &&& match lines@[st.pc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                        } => lay.out_dtype is F32 && addr_rd == st.addr_rd && val_f == st.val_f,
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. },
                        } => lay.out_dtype is Bf16 && addr_rd == st.addr_rd && val_f == st.val_f,
                        _ => false,
                    }
                },
            forall|j: int|
                (r.cons_exit_label_pc as int) < j < pc && (forall|k: int|
                    0 <= k < stores@.len() ==> stores@[k].pc as int != j)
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
        decreases r.done_label_pc - pc,
    {
        let ghost (old_st, old_pc) = (stores@, pc as int);
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { .. } | KernelInst::StGlobalF32AsBf16 { .. } }) {
            let st = check_global_store_line(&lay, acc_regs, &lines[pc], &cur, pc, stores.len())?;
            stores.push(st);
            syms.push(cur.clone_file());
            proof {
                let last_idx = stores@.len() - 1;
                assert(stores@[last_idx].pc as int == old_pc);
                assert forall|j: int|
                    (r.cons_exit_label_pc as int) < j < old_pc + 1 && (forall|k: int|
                        0 <= k < stores@.len() ==> stores@[k].pc as int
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
                        assert(stores@[last_idx].pc as int == j);
                    } else {
                        assert forall|k: int| 0 <= k < old_st.len() implies old_st[k].pc as int
                            != j by {
                            assert(stores@[k] == old_st[k]);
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
    if stores.len() != num_acc {
        return None;
    }
    syms.push(cur.clone_file());
    syms.push(cur);
    let epi = WgEpiloguePlan::GlobalStore { stores };
    proof {
        reveal(sym_step_rel);
        reveal(cons_epi_ok);
    }
    Some(epi)
}

/// Dispatch to verified `GlobalStore` or `TmaStoreS2g` epilogue scanner.
pub(super) fn verify_consumer_epilogue(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    acc_regs: &Vec<RegF32>,
) -> (out: Option<WgEpiloguePlan>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        old(syms)@.len() == r.cons_exit_label_pc as nat + 1,
        exec_sym_dims_wf(ctx, p, old(syms)@[r.cons_exit_label_pc as int]),
        acc_regs@.len() == ctx.lay.num_acc(),
    ensures
        out is Some ==> {
            &&& final(syms)@.len() == lines@.len()
            &&& (forall|k: int|
                0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] final(syms)@[k] == old(
                    syms,
                )@[k])
            &&& epi_matches_raw(r.epi_tma, out->Some_0)
            &&& cons_epi_ok(
                ctx,
                p,
                lines@,
                *r,
                sym_vec_view(final(syms)@),
                (acc_regs@, out->Some_0),
            )
        },
{
    if r.epi_tma.is_some() {
        scan_tma_s2g_epilogue(ctx, p, lines, r, syms, acc_regs)
    } else {
        scan_global_epilogue(ctx, p, lines, r, syms, acc_regs)
    }
}

} // verus!
