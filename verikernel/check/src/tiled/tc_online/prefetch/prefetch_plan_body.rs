//! Opaque compute-body (`pf_compute_valid`) and epilogue (`pf_epi_valid`)
//! validity predicates for `PrefetchPlan` (Hopper WGMMA + TMA epilogue and
//! Blackwell MMA + scalar epilogue).
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Compute-zone validity between `wait_full_pc + 2` and `arrive_empty_pc`.
#[verifier::opaque]
pub open spec fn pf_compute_valid(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
) -> bool {
    let body_lo = plan.wait_full_pc as int + 2;
    let body_hi = plan.arrive_empty_pc as int;
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            acc_regs,
            wgmma_fence_pc,
            issue_pcs,
            desc_a_regs,
            desc_b_regs,
            wgmma_commit_pc,
            wgmma_wait_pc,
            ..
        } => {
            &&& body_lo <= wgmma_fence_pc && wgmma_fence_pc < wgmma_commit_pc
            &&& wgmma_commit_pc < wgmma_wait_pc && wgmma_wait_pc < body_hi
            &&& issue_pcs@.len() == 4 && desc_a_regs@.len() == 4 && desc_b_regs@.len() == 4
            &&& pf_pure_range(plan, l, lines, body_lo, wgmma_fence_pc as int)
            &&& lines[wgmma_fence_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
            &&& pf_sym_subsumes(
                plan.sym_at@[wgmma_fence_pc as int],
                plan.sym_at@[wgmma_fence_pc as int + 1],
            )
            &&& pf_f_exact_acc(plan.sym_at@[wgmma_fence_pc as int], acc_regs@)
            &&& (forall|ks: int|
                0 <= ks < 4 ==> {
                    let ipc = #[trigger] issue_pcs@[ks] as int;
                    let da = desc_a_regs@[ks];
                    let db = desc_b_regs@[ks];
                    &&& wgmma_fence_pc < ipc < wgmma_commit_pc
                    &&& (ks > 0 ==> issue_pcs@[ks - 1] < ipc)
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
                    } && n_dim == plan.lay.tile_n && d_regs@ == acc_regs@ && desc_a == da && desc_b
                        == db && scale_d && !trans_a && !trans_b)
                    &&& (da.id as int) < plan.sym_at@[ipc].rd@.len()
                    &&& (db.id as int) < plan.sym_at@[ipc].rd@.len()
                    &&& plan.sym_at@[ipc].rd@[da.id as int] == (PfSymU64::GmmaDesc {
                        region: plan.lay.arena_region,
                        slot_kind: 1,
                        stride: plan.lay.slot_stride,
                        off: 0,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& plan.sym_at@[ipc].rd@[db.id as int] == (PfSymU64::GmmaDesc {
                        region: plan.lay.arena_region,
                        slot_kind: 1,
                        stride: plan.lay.slot_stride,
                        off: plan.lay.b_off,
                        sub_off: (32 * ks) as u32,
                    })
                    &&& pf_f_exact_acc(plan.sym_at@[ipc], acc_regs@)
                    &&& pf_sym_subsumes(plan.sym_at@[ipc], plan.sym_at@[ipc + 1])
                })
            &&& (forall|pc: int|
                wgmma_fence_pc < pc < wgmma_commit_pc && !(exists|ks: int|
                    0 <= ks < 4 && #[trigger] issue_pcs@[ks] == pc) ==> pf_pure_line_ok(
                    l,
                    plan.env,
                    #[trigger] lines[pc],
                    plan.sym_at@[pc],
                    plan.sym_at@[pc + 1],
                ))
            &&& lines[wgmma_commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            })
            &&& pf_sym_subsumes(
                plan.sym_at@[wgmma_commit_pc as int],
                plan.sym_at@[wgmma_commit_pc as int + 1],
            )
            &&& pf_pure_range(plan, l, lines, wgmma_commit_pc as int + 1, wgmma_wait_pc as int)
            &&& lines[wgmma_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            })
            &&& pf_f_exact_acc(plan.sym_at@[wgmma_wait_pc as int], acc_regs@)
            &&& pf_sym_subsumes(
                plan.sym_at@[wgmma_wait_pc as int],
                plan.sym_at@[wgmma_wait_pc as int + 1],
            )
            &&& pf_pure_range(plan, l, lines, wgmma_wait_pc as int + 1, body_hi)
        },
        PrefetchFlavor::MmaScalarEpi { acc_regs, ld_sites, mma_sites, .. } => {
            &&& ld_sites@.len() == 16 && mma_sites@.len() == 32
            &&& (forall|i: int|
                0 <= i < 16 ==> {
                    let ld = #[trigger] ld_sites@[i];
                    let ks = (i / 4) as u32;
                    let is_b = (i % 4) >= 2;
                    let panel = ((i % 4) % 2) as u32;
                    let off = if is_b {
                        plan.lay.b_off
                    } else {
                        0u32
                    };
                    &&& body_lo <= ld.pc < body_hi
                    &&& ld.ks == ks && ld.is_b == is_b && ld.panel == panel
                    &&& (i > 0 ==> ld_sites@[i - 1].pc < ld.pc)
                    &&& lines[ld.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::LdMatrixX4B16 {
                            dst_r4: ld.dst_r4,
                            addr_r: ld.addr_r,
                            trans: false,
                        },
                    })
                    &&& (ld.addr_r.id as int) < plan.sym_at@[ld.pc as int].r@.len()
                    &&& plan.sym_at@[ld.pc as int].r@[ld.addr_r.id as int] == (PfSymU32::SwzAddr {
                        region: plan.lay.arena_region,
                        slot_kind: 1,
                        stride: plan.lay.slot_stride,
                        off,
                        row_mode: 0,
                        row_extra: (16 * (panel as int)) as u32,
                        col_off: (32 * (ks as int)) as u32,
                    })
                    &&& (forall|k: int|
                        0 <= k < 4 ==> (ld.dst_r4[k].id as int)
                            < plan.sym_at@[ld.pc as int].r@.len())
                    &&& ld.dst_r4[0].id != ld.dst_r4[1].id && ld.dst_r4[0].id != ld.dst_r4[2].id
                        && ld.dst_r4[0].id != ld.dst_r4[3].id && ld.dst_r4[1].id != ld.dst_r4[2].id
                        && ld.dst_r4[1].id != ld.dst_r4[3].id && ld.dst_r4[2].id != ld.dst_r4[3].id
                    &&& (forall|r: int|
                        0 <= r < plan.sym_at@[ld.pc as int].r@.len() ==> plan.sym_at@[ld.pc as int
                            + 1].r@[r] == PfSymU32::Unknown || (r != ld.dst_r4[0].id as int && r
                            != ld.dst_r4[1].id as int && r != ld.dst_r4[2].id as int && r
                            != ld.dst_r4[3].id as int && plan.sym_at@[ld.pc as int + 1].r@[r]
                            == plan.sym_at@[ld.pc as int].r@[r]))
                    &&& plan.sym_at@[ld.pc as int + 1].rd@ == plan.sym_at@[ld.pc as int].rd@
                    &&& plan.sym_at@[ld.pc as int + 1].p@ == plan.sym_at@[ld.pc as int].p@
                    &&& plan.sym_at@[ld.pc as int + 1].f@ == plan.sym_at@[ld.pc as int].f@
                })
            &&& (forall|i: int|
                0 <= i < 32 ==> {
                    let mm = #[trigger] mma_sites@[i];
                    let ks = (i / 8) as u32;
                    let sub = i % 8;
                    let mp = (sub / 4) as u32;
                    let np = (sub % 4) as u32;
                    let a_ld = ld_sites@[4 * (ks as int) + (mp as int)];
                    let b_ld = ld_sites@[4 * (ks as int) + 2 + ((np as int) / 2)];
                    let base = 4 * sub;
                    &&& body_lo <= mm.pc < body_hi
                    &&& mm.ks == ks && mm.mp == mp && mm.np == np
                    &&& ld_sites@[4 * (ks as int) + 3].pc < mm.pc
                    &&& (ks < 3 ==> mm.pc < ld_sites@[4 * (ks as int + 1)].pc)
                    &&& (i > 0 ==> mma_sites@[i - 1].pc < mm.pc)
                    &&& lines[mm.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::MmaSyncBf16M16N8K16 {
                            d_f4: mm.d_f4,
                            a_r4: mm.a_r4,
                            b_r2: mm.b_r2,
                            c_f4: mm.d_f4,
                        },
                    })
                    &&& mm.d_f4 == [
                        acc_regs@[base],
                        acc_regs@[base + 1],
                        acc_regs@[base + 2],
                        acc_regs@[base + 3],
                    ]
                    &&& mm.a_r4 == a_ld.dst_r4
                    &&& mm.b_r2 == if np % 2 == 0 {
                        [b_ld.dst_r4[0], b_ld.dst_r4[2]]
                    } else {
                        [b_ld.dst_r4[1], b_ld.dst_r4[3]]
                    }
                    &&& pf_f_exact_acc(plan.sym_at@[mm.pc as int], acc_regs@)
                    &&& pf_sym_subsumes(plan.sym_at@[mm.pc as int], plan.sym_at@[mm.pc as int + 1])
                })
            &&& (forall|pc: int|
                body_lo <= pc < body_hi && !(exists|i: int|
                    0 <= i < 16 && #[trigger] ld_sites@[i].pc == pc) && !(exists|i: int|
                    0 <= i < 32 && #[trigger] mma_sites@[i].pc == pc) ==> pf_pure_line_ok(
                    l,
                    plan.env,
                    #[trigger] lines[pc],
                    plan.sym_at@[pc],
                    plan.sym_at@[pc + 1],
                ))
            // Pure lines between `ld_sites[4*ks + ..]` and `mma_sites[8*ks + ..]` never clobber loaded `a_r4`/`b_r4`.
            &&& (forall|ks: int, p_idx: int, pc: int, k: int|
                #![trigger ld_sites@[4 * ks + p_idx].dst_r4[k], lines[pc]]
                0 <= ks < 4 && 0 <= p_idx < 4 && 0 <= k < 4 && ld_sites@[4 * ks + p_idx].pc < pc
                    < mma_sites@[8 * ks + 7].pc ==> {
                    let rid = ld_sites@[4 * ks + p_idx].dst_r4[k].id;
                    match lines[pc] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                })
        },
    }
}

/// Epilogue validity between `loop_exit_pc` and `ret_pc` (TMA epilogue OR scalar BF16 epilogue).
#[verifier::opaque]
pub open spec fn pf_epi_valid(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
) -> bool {
    let epi_lo = plan.loop_exit_pc as int;
    let epi_hi = plan.ret_pc as int;
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            acc_regs,
            epi_cvt_sites,
            epi_st_sites,
            epi_fence_pc,
            epi_arrive_pc,
            epi_arrive_target,
            epi_wait_lbl_pc,
            epi_wait_pc,
            epi_wait_target,
            epi_wait_pred,
            epi_br_pc,
            epi_br_pred,
            epi_store_sites,
            epi_commit_pc,
            epi_bulk_wait_pc,
            epi_join_pc,
            ..
        } => {
            let nb = plan.lay.n_blks as int;
            &&& epi_lo < epi_fence_pc < epi_arrive_pc < epi_wait_lbl_pc
            &&& epi_wait_pc == epi_wait_lbl_pc + 1 && epi_wait_pc + 1 < epi_br_pc
            &&& epi_br_pc < epi_commit_pc < epi_bulk_wait_pc < epi_join_pc < epi_hi
            &&& epi_cvt_sites@.len() == 16 * nb && epi_st_sites@.len() == 4 * nb
            &&& epi_store_sites@.len() == nb
            &&& (forall|sc: int|
                0 <= sc < 4 * nb ==> {
                    let st = #[trigger] epi_st_sites@[sc];
                    let blk = (sc / 4) as u32;
                    let chunk = (sc % 4) as u32;
                    let bi = 8 * sc;
                    &&& epi_lo < st.pc < epi_fence_pc
                    &&& (sc > 0 ==> epi_st_sites@[sc - 1].pc < st.pc)
                    &&& st.blk == blk && st.chunk == chunk
                    &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StMatrixX4B16 {
                            addr_r: st.addr_r,
                            vals_r4: st.vals_r4,
                            trans: false,
                        },
                    })
                    &&& (st.addr_r.id as int) < plan.sym_at@[st.pc as int].r@.len()
                    &&& plan.sym_at@[st.pc as int].r@[st.addr_r.id as int] == (PfSymU32::SwzAddr {
                        region: plan.lay.arena_region,
                        slot_kind: 0,
                        stride: 0,
                        off: ((plan.lay.epi_off as int) + (blk as int) * 8192) as u32,
                        row_mode: 1,
                        row_extra: 0,
                        col_off: (32 * (chunk as int)) as u32,
                    })
                    &&& pf_sym_subsumes(plan.sym_at@[st.pc as int], plan.sym_at@[st.pc as int + 1])
                    &&& (forall|ri: int|
                        0 <= ri < 4 ==> {
                            let cv = #[trigger] epi_cvt_sites@[4 * sc + ri];
                            &&& (sc > 0 ==> epi_st_sites@[sc - 1].pc < cv.pc)
                            &&& epi_lo < cv.pc < st.pc
                            &&& (ri > 0 ==> epi_cvt_sites@[4 * sc + ri - 1].pc < cv.pc)
                            &&& cv.blk == blk && cv.chunk == chunk && cv.reg_i == ri as u32
                            &&& cv.dst_r == st.vals_r4[ri]
                            &&& cv.lo_f == acc_regs@[bi + 2 * ri]
                            &&& cv.hi_f == acc_regs@[bi + 2 * ri + 1]
                            &&& lines[cv.pc as int] == (FlatPtxLine::Inst {
                                inst: KernelInst::CvtRnBf16x2F32 {
                                    dst_r: cv.dst_r,
                                    hi_f: cv.hi_f,
                                    lo_f: cv.lo_f,
                                },
                            })
                            &&& (cv.dst_r.id as int) < plan.sym_at@[cv.pc as int].r@.len()
                            &&& pf_f_exact_acc(plan.sym_at@[cv.pc as int], acc_regs@)
                            &&& (forall|r: int|
                                0 <= r < plan.sym_at@[cv.pc as int].r@.len()
                                    ==> plan.sym_at@[cv.pc as int + 1].r@[r] == PfSymU32::Unknown
                                    || (r != cv.dst_r.id as int && plan.sym_at@[cv.pc as int
                                    + 1].r@[r] == plan.sym_at@[cv.pc as int].r@[r]))
                            &&& plan.sym_at@[cv.pc as int + 1].rd@ == plan.sym_at@[cv.pc as int].rd@
                            &&& plan.sym_at@[cv.pc as int + 1].p@ == plan.sym_at@[cv.pc as int].p@
                            &&& plan.sym_at@[cv.pc as int + 1].f@ == plan.sym_at@[cv.pc as int].f@
                            &&& (forall|pc2: int|
                                cv.pc < pc2 < st.pc ==> match #[trigger] lines[pc2] {
                                    FlatPtxLine::Inst { inst } => !inst_writes_r(inst, cv.dst_r.id),
                                    _ => true,
                                })
                        })
                })
            &&& (forall|pc: int|
                epi_lo <= pc < epi_fence_pc && !(exists|i: int|
                    0 <= i < 16 * nb && #[trigger] epi_cvt_sites@[i].pc == pc) && !(exists|i: int|
                    0 <= i < 4 * nb && #[trigger] epi_st_sites@[i].pc == pc) ==> pf_pure_line_ok(
                    l,
                    plan.env,
                    #[trigger] lines[pc],
                    plan.sym_at@[pc],
                    plan.sym_at@[pc + 1],
                ))
            &&& lines[epi_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            })
            &&& pf_sym_subsumes(
                plan.sym_at@[epi_fence_pc as int],
                plan.sym_at@[epi_fence_pc as int + 1],
            )
            &&& pf_pure_range(plan, l, lines, epi_fence_pc as int + 1, epi_arrive_pc as int)
            &&& lines[epi_arrive_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: epi_arrive_target },
            })
            &&& pf_mbar_matches(
                plan.sym_at@[epi_arrive_pc as int],
                epi_arrive_target,
                plan.lay.epi_bar_region->Some_0,
                0,
                0,
                0,
            )
            &&& pf_sym_subsumes(
                plan.sym_at@[epi_arrive_pc as int],
                plan.sym_at@[epi_arrive_pc as int + 1],
            )
            &&& pf_pure_range(plan, l, lines, epi_arrive_pc as int + 1, epi_wait_lbl_pc as int)
            &&& pf_wait_triple_ok(
                plan,
                lines,
                epi_wait_lbl_pc as int,
                epi_wait_target,
                ParityOperand::Imm { val: 0 },
                epi_wait_pred,
            )
            &&& pf_mbar_matches(
                plan.sym_at@[epi_wait_pc as int],
                epi_wait_target,
                plan.lay.epi_bar_region->Some_0,
                0,
                0,
                0,
            )
            &&& pf_pure_range(plan, l, lines, epi_wait_pc as int + 2, epi_br_pc as int)
            &&& (epi_br_pred.id as int) < plan.sym_at@[epi_br_pc as int].p@.len()
            &&& plan.sym_at@[epi_br_pc as int].p@[epi_br_pred.id as int] == PfSymPred::IsLeader
            &&& pf_branch_if_neg(lines, epi_br_pc as int, epi_br_pred, epi_join_pc as int)
            &&& pf_sym_subsumes(plan.sym_at@[epi_br_pc as int], plan.sym_at@[epi_br_pc as int + 1])
            &&& pf_sym_subsumes(plan.sym_at@[epi_br_pc as int], plan.sym_at@[epi_join_pc as int])
            &&& (forall|blk: int|
                0 <= blk < nb ==> {
                    let ts = #[trigger] epi_store_sites@[blk];
                    &&& epi_br_pc < ts.pc < epi_commit_pc
                    &&& (blk > 0 ==> epi_store_sites@[blk - 1].pc < ts.pc)
                    &&& ts.blk == blk as u32
                    &&& (lines[ts.pc as int] matches FlatPtxLine::Inst {
                        inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
                    } && map_id == plan.lay.c_map_id && desc_rd == ts.desc_rd && coords@ == seq![
                        ts.n_coord,
                        ts.m_coord,
                    ] && src_smem == ts.src_smem)
                    &&& plan.sym_at@[ts.pc as int].rd@[ts.desc_rd.id as int] == (PfSymU64::TmaDesc {
                        param_id: plan.lay.c_param_id,
                        map_id: plan.lay.c_map_id,
                    })
                    &&& plan.sym_at@[ts.pc as int].r@[ts.n_coord.id as int] == (
                    PfSymU32::NBasePlus { tile_n: plan.lay.tile_n, off: (64 * blk) as u32 })
                    &&& plan.sym_at@[ts.pc as int].r@[ts.m_coord.id as int] == PfSymU32::MBase(
                        plan.lay.tile_m,
                    )
                    &&& plan.sym_at@[ts.pc as int].r@[ts.src_smem.id as int] == (
                    PfSymU32::SmemAddr {
                        region: plan.lay.arena_region,
                        slot_kind: 0,
                        stride: 0,
                        off: ((plan.lay.epi_off as int) + blk * 8192) as u32,
                    })
                    &&& pf_sym_subsumes(plan.sym_at@[ts.pc as int], plan.sym_at@[ts.pc as int + 1])
                })
            &&& (forall|pc: int|
                epi_br_pc < pc < epi_commit_pc && !(exists|blk: int|
                    0 <= blk < nb && #[trigger] epi_store_sites@[blk].pc == pc) ==> pf_pure_line_ok(
                    l,
                    plan.env,
                    #[trigger] lines[pc],
                    plan.sym_at@[pc],
                    plan.sym_at@[pc + 1],
                ))
            &&& lines[epi_commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkCommitGroup,
            })
            &&& pf_sym_subsumes(
                plan.sym_at@[epi_commit_pc as int],
                plan.sym_at@[epi_commit_pc as int + 1],
            )
            &&& pf_pure_range(plan, l, lines, epi_commit_pc as int + 1, epi_bulk_wait_pc as int)
            &&& lines[epi_bulk_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            })
            &&& pf_sym_subsumes(
                plan.sym_at@[epi_bulk_wait_pc as int],
                plan.sym_at@[epi_bulk_wait_pc as int + 1],
            )
            &&& pf_pure_range(plan, l, lines, epi_bulk_wait_pc as int + 1, epi_hi)
        },
        PrefetchFlavor::MmaScalarEpi { acc_regs, store_sites, .. } => {
            &&& store_sites@.len() == 32
            &&& (forall|k: int|
                0 <= k < 32 ==> {
                    let st = #[trigger] store_sites@[k];
                    let panel = k / 4;
                    let mp = (panel / 4) as u32;
                    let np = (panel % 4) as u32;
                    let li = (k % 4) as u32;
                    let r_extra = (16 * (mp as int) + 8 * ((li as int) / 2)) as u32;
                    let c_extra = (8 * (np as int) + ((li as int) % 2)) as u32;
                    &&& epi_lo < st.pc < epi_hi
                    &&& (k > 0 ==> store_sites@[k - 1].pc < st.pc)
                    &&& st.mp == mp && st.np == np && st.lane_i == li
                    &&& st.val_f == acc_regs@[k]
                    &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StGlobalF32AsBf16 {
                            addr_rd: st.addr_rd,
                            tmp_h: st.tmp_h,
                            val_f: st.val_f,
                        },
                    })
                    &&& (st.addr_rd.id as int) < plan.sym_at@[st.pc as int].rd@.len()
                    &&& plan.sym_at@[st.pc as int].rd@[st.addr_rd.id as int] == (
                    PfSymU64::GlobalOut {
                        buf_id: plan.lay.out_buf,
                        tile_m: plan.lay.tile_m,
                        tile_n: plan.lay.tile_n,
                        r_extra,
                        c_extra,
                        stride_n: plan.lay.n_val,
                    })
                    &&& pf_f_exact_acc(plan.sym_at@[st.pc as int], acc_regs@)
                    &&& pf_sym_subsumes(plan.sym_at@[st.pc as int], plan.sym_at@[st.pc as int + 1])
                })
            &&& (forall|pc: int|
                epi_lo <= pc < epi_hi && !(exists|k: int|
                    0 <= k < 32 && #[trigger] store_sites@[k].pc == pc) ==> pf_pure_line_ok(
                    l,
                    plan.env,
                    #[trigger] lines[pc],
                    plan.sym_at@[pc],
                    plan.sym_at@[pc + 1],
                ))
        },
    }
}

/// Complete structural validity of `PrefetchPlan` (conjunction of 5 opaque parts).
pub open spec fn pf_plan_valid(
    plan: &PrefetchPlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
) -> bool {
    &&& plan.geo_valid(s, p, l, lines)
    &&& pf_init_valid(plan, l, lines)
    &&& pf_pro_valid(plan, l, lines)
    &&& pf_loop_ctrl_valid(plan, l, lines)
    &&& pf_compute_valid(plan, l, lines)
    &&& pf_epi_valid(plan, l, lines)
}

} // verus!
