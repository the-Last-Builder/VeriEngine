//! Prologue specification (`TcPrologueMeta`, `tc_prologue_valid`) and
//! hint-free O(N) extractor for two-stage tensor-core online-rescaling kernels.
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_sym::*;
use super::plan_sym_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Extracted prologue layout metadata (barrier init, Q TMA load, KV prefetch,
/// and symbolic register snapshots at `init_if_pc`, `load_if_pc`, and `loop_hdr_pc`).
#[derive(Debug, PartialEq, Eq)]
pub struct TcPrologueMeta {
    pub desc_q: Reg64,
    pub top_p: Pred,
    pub init_addr_r: Reg32,
    pub q_row_r: Reg32,
    pub q_dst_r: Reg32,
    pub kv_ring_p_r: Reg32,
    pub pref_j_r: Reg32,
    pub pref_s_r: Reg32,
    pub pref_f_r: Reg32,
    pub pref_e_r: Reg32,
    pub pref_k_r: Reg32,
    pub pref_v_r: Reg32,
    pub pref_h1_r: Reg32,
    pub q_load_end_pc: usize,
    pub kv_pref_pcs: Vec<usize>,
    pub kv_pref_ends: Vec<usize>,
    pub init_if_pc: usize,
    pub bar0_pc: usize,
    pub load_if_pc: usize,
    pub q_wait_pc: usize,
    pub loop_hdr_pc: usize,
}

/// Bounds-checked symbolic register equality helpers (eliminate out-of-bounds spec indexing).
pub open spec fn sym_r_eq(sf: TcSymView, r: Reg32, exp: TcSymU32) -> bool {
    (r.id as int) < sf.r.len() && sf.r[r.id as int] == exp
}

pub open spec fn sym_rd_eq(sf: TcSymView, r: Reg64, exp: TcSymU64) -> bool {
    (r.id as int) < sf.rd.len() && sf.rd[r.id as int] == exp
}

pub open spec fn sym_p_eq(sf: TcSymView, p: Pred, exp: TcSymPred) -> bool {
    (p.id as int) < sf.p.len() && sf.p[p.id as int] == exp
}

pub open spec fn sym_f_eq(sf: TcSymView, f: RegF32, exp: TcSymF32) -> bool {
    (f.id as int) < sf.f.len() && sf.f[f.id as int] == exp
}

/// Symbolic snapshot after erasing top-level scratch `Reg32`/`Pred` overwritten
/// inside leader-only `if_then(is_leader, ...)` blocks.
#[verifier::opaque]
pub open spec fn tc_sym_retain_persist(geo: TcGeo, regs: &TcRegs, sf: TcSymView) -> TcSymView {
    let keep_r = persist_r_ids(regs);
    let keep_rd = persist_rd_ids(regs);
    TcSymView {
        r: Seq::new(
            sf.r.len(),
            |i: int|
                if keep_r.contains(i as u32) {
                    sf.r[i]
                } else {
                    TcSymU32::Unknown
                },
        ),
        rd: Seq::new(
            sf.rd.len(),
            |i: int|
                if keep_rd.contains(i as u32) {
                    sf.rd[i]
                } else {
                    TcSymU64::Unknown
                },
        ),
        p: Seq::new(
            sf.p.len(),
            |i: int|
                if i as u32 == regs.is_leader.id {
                    sf.p[i]
                } else {
                    TcSymPred::Unknown
                },
        ),
        f: sf.f,
    }
}

/// Exact Q TMA load sequence for `(w in 0..n_wgs, dh in 0..d_halves)` plus `ExpectTx`.
#[verifier::opaque]
pub open spec fn q_tma_loads_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    start_pc: int,
    end_pc: int,
) -> bool {
    let q_mb = MbarTarget::StaticRegion { region_id: geo.q_bar_region };
    let (p1, ok_w0) = if geo.d_halves == 1 {
        (
            start_pc + 1,
            tma_load_4d_at(
                lines,
                start_pc,
                geo.q_map_id,
                pm.desc_q,
                regs.arena_base,
                regs.d0,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                q_mb,
            ),
        )
    } else {
        let d64 = regs.d64->Some_0;
        (
            start_pc + 3,
            tma_load_4d_at(
                lines,
                start_pc,
                geo.q_map_id,
                pm.desc_q,
                regs.arena_base,
                regs.d0,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                q_mb,
            ) && start_pc + 2 < lines.len() && lines[start_pc + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: pm.q_dst_r,
                    lhs_r: regs.arena_base,
                    rhs_u32: U32Operand::Imm { val: 8192 },
                },
            }) && tma_load_4d_at(
                lines,
                start_pc + 2,
                geo.q_map_id,
                pm.desc_q,
                pm.q_dst_r,
                d64,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                q_mb,
            ),
        )
    };
    let (p2, ok_w1) = if geo.n_wgs == 1 {
        (p1, true)
    } else {
        let row_ok = 0 <= p1 < lines.len() && lines[p1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.q_row_r,
                lhs_r: regs.q_cta_row0,
                rhs_u32: U32Operand::Imm { val: 64 },
            },
        }) && p1 + 2 < lines.len() && lines[p1 + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.q_dst_r,
                lhs_r: regs.arena_base,
                rhs_u32: U32Operand::Imm { val: geo.q_wg_bytes },
            },
        }) && tma_load_4d_at(
            lines,
            p1 + 2,
            geo.q_map_id,
            pm.desc_q,
            pm.q_dst_r,
            regs.d0,
            pm.q_row_r,
            regs.head,
            regs.batch,
            q_mb,
        );
        if geo.d_halves == 1 {
            (p1 + 3, row_ok)
        } else {
            let d64 = regs.d64->Some_0;
            (
                p1 + 5,
                row_ok && p1 + 4 < lines.len() && lines[p1 + 3] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: pm.q_dst_r,
                        lhs_r: regs.arena_base,
                        rhs_u32: U32Operand::Imm { val: (geo.q_wg_bytes + 8192) as u32 },
                    },
                }) && tma_load_4d_at(
                    lines,
                    p1 + 4,
                    geo.q_map_id,
                    pm.desc_q,
                    pm.q_dst_r,
                    d64,
                    pm.q_row_r,
                    regs.head,
                    regs.batch,
                    q_mb,
                ),
            )
        }
    };
    &&& (geo.d_halves == 2 ==> regs.d64 is Some)
    &&& ok_w0 && ok_w1
    &&& end_pc == p2 + 1 && 0 <= p2 < lines.len()
    &&& lines[p2] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: q_mb, tx_bytes: geo.q_bytes },
    })
}

/// Exact guarded KV prologue prefetch slot `s in 0..stages - 1`.
#[verifier::opaque]
pub open spec fn kv_pref_slot_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    s: u32,
    pc: int,
    end_pc: int,
) -> bool {
    let mb = MbarTarget::AddrReg { addr: pm.pref_f_r };
    let k_smem = if s == 0 {
        pm.kv_ring_p_r
    } else {
        pm.pref_k_r
    };
    let p_k = if s == 0 {
        pc + 7
    } else {
        pc + 8
    };
    let p_after_v0 = p_k + 3;
    let p_tx = if geo.d_halves == 1 {
        p_after_v0
    } else {
        p_after_v0 + 4
    };
    &&& 0 <= pc && p_tx + 1 == end_pc && end_pc < lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MovU32 {
            dst_r: pm.pref_j_r,
            src_u32: U32Operand::Imm { val: (s * geo.bc) as u32 },
        },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: pm.top_p,
            op: CmpOp::Lt,
            lhs_r: pm.pref_j_r,
            rhs_u32: U32Operand::Reg { reg: regs.kv_limit },
        },
    })
    &&& if_block_bounds(lines, pc + 2, end_pc, pm.top_p)
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: pm.pref_s_r, src_u32: U32Operand::Imm { val: s } },
    })
    &&& slot_bars_at(
        lines,
        pc + 4,
        pm.pref_f_r,
        pm.pref_e_r,
        regs.full_base,
        regs.empty_base,
        pm.pref_s_r,
    )
    &&& (s > 0 ==> lines[pc + 7] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: pm.pref_k_r,
            lhs_r: pm.kv_ring_p_r,
            rhs_u32: U32Operand::Imm { val: (s * geo.slot_stride) as u32 },
        },
    }))
    &&& lines[p_k] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: pm.pref_v_r,
            lhs_r: k_smem,
            rhs_u32: U32Operand::Imm { val: geo.kv_tile_bytes },
        },
    })
    &&& tma_load_4d_at(
        lines,
        p_k + 1,
        geo.k_map_id,
        regs.desc_k,
        k_smem,
        regs.d0,
        pm.pref_j_r,
        regs.kv_head,
        regs.batch,
        mb,
    )
    &&& tma_load_4d_at(
        lines,
        p_k + 2,
        geo.v_map_id,
        regs.desc_v,
        pm.pref_v_r,
        regs.d0,
        pm.pref_j_r,
        regs.kv_head,
        regs.batch,
        mb,
    )
    &&& (geo.d_halves == 2 ==> {
        let d64 = regs.d64->Some_0;
        &&& regs.d64 is Some
        &&& lines[p_after_v0] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.pref_h1_r,
                lhs_r: k_smem,
                rhs_u32: U32Operand::Imm { val: geo.kv_half_bytes },
            },
        })
        &&& tma_load_4d_at(
            lines,
            p_after_v0 + 1,
            geo.k_map_id,
            regs.desc_k,
            pm.pref_h1_r,
            d64,
            pm.pref_j_r,
            regs.kv_head,
            regs.batch,
            mb,
        )
        &&& lines[p_after_v0 + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.pref_h1_r,
                lhs_r: pm.pref_v_r,
                rhs_u32: U32Operand::Imm { val: geo.kv_half_bytes },
            },
        })
        &&& tma_load_4d_at(
            lines,
            p_after_v0 + 3,
            geo.v_map_id,
            regs.desc_v,
            pm.pref_h1_r,
            d64,
            pm.pref_j_r,
            regs.kv_head,
            regs.batch,
            mb,
        )
    })
    &&& lines[p_tx] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx {
            target: mb,
            tx_bytes: (2 * geo.kv_tile_bytes) as u32,
        },
    })
}

/// Complete prologue specification `[0 .. loop_hdr_pc]` certifying all initial
/// register values, barrier inits, Q TMA load, KV ring prologue prefetch, and Q wait.
#[verifier::opaque]
pub open spec fn tc_prologue_valid(
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
) -> bool {
    let sf0 = TcSymView {
        r: Seq::new(p.reg_r_count as nat, |_: int| TcSymU32::Unknown),
        rd: Seq::new(p.reg_rd_count as nat, |_: int| TcSymU64::Unknown),
        p: Seq::new(p.reg_p_count as nat, |_: int| TcSymPred::Unknown),
        f: Seq::new(p.reg_f_count as nat, |_: int| TcSymF32::Unknown),
    };
    let pr = persist_r_ids(regs);
    let pref = (geo.stages as int) - 1;
    &&& 0 < pm.init_if_pc < pm.bar0_pc < pm.load_if_pc < pm.q_wait_pc
    &&& pm.q_wait_pc + 3 <= pm.loop_hdr_pc < lines.len()
    &&& !pr.contains(pm.init_addr_r.id) && pm.init_addr_r.id < p.reg_r_count
    &&& (geo.n_wgs == 2 ==> !pr.contains(pm.q_row_r.id) && pm.q_row_r.id < p.reg_r_count
        && pm.q_row_r.id != pm.q_dst_r.id)
    &&& ((geo.n_wgs == 2 || geo.d_halves == 2) ==> !pr.contains(pm.q_dst_r.id) && pm.q_dst_r.id
        < p.reg_r_count)
    &&& !pr.contains(pm.kv_ring_p_r.id) && !pr.contains(pm.pref_j_r.id) && !pr.contains(
        pm.pref_s_r.id,
    )
    &&& !pr.contains(pm.pref_f_r.id) && !pr.contains(pm.pref_e_r.id) && !pr.contains(pm.pref_v_r.id)
    &&& pm.kv_ring_p_r.id < p.reg_r_count && pm.pref_j_r.id < p.reg_r_count && pm.pref_s_r.id
        < p.reg_r_count
    &&& pm.pref_f_r.id < p.reg_r_count && pm.pref_e_r.id < p.reg_r_count && pm.pref_v_r.id
        < p.reg_r_count
    &&& pm.kv_ring_p_r.id != pm.pref_j_r.id && pm.kv_ring_p_r.id != pm.pref_s_r.id
    &&& pm.kv_ring_p_r.id != pm.pref_f_r.id && pm.kv_ring_p_r.id != pm.pref_e_r.id
    &&& pm.kv_ring_p_r.id != pm.pref_v_r.id
    &&& pm.pref_j_r.id != pm.pref_s_r.id && pm.pref_j_r.id != pm.pref_f_r.id
    &&& pm.pref_j_r.id != pm.pref_e_r.id && pm.pref_j_r.id != pm.pref_v_r.id
    &&& pm.pref_f_r.id != pm.pref_e_r.id && pm.pref_f_r.id != pm.pref_v_r.id
    &&& (geo.stages >= 3 ==> {
        &&& !pr.contains(pm.pref_k_r.id) && pm.pref_k_r.id < p.reg_r_count
        &&& pm.pref_k_r.id != pm.kv_ring_p_r.id && pm.pref_k_r.id != pm.pref_j_r.id
        &&& pm.pref_k_r.id != pm.pref_f_r.id && pm.pref_k_r.id != pm.pref_v_r.id
    })
    &&& (geo.d_halves == 2 ==> {
        &&& !pr.contains(pm.pref_h1_r.id) && pm.pref_h1_r.id < p.reg_r_count
        &&& pm.pref_h1_r.id != pm.kv_ring_p_r.id && pm.pref_h1_r.id != pm.pref_j_r.id
        &&& pm.pref_h1_r.id != pm.pref_f_r.id && pm.pref_h1_r.id != pm.pref_v_r.id
        &&& (geo.stages >= 3 ==> pm.pref_h1_r.id != pm.pref_k_r.id)
    })
    &&& pm.top_p.id != regs.is_leader.id && pm.top_p.id < p.reg_p_count
    &&& match tc_sym_run_spec(geo, lines, 0, pm.init_if_pc as int, sf0) {
        Some(sf1) => {
            let sf1_kept0 = tc_sym_retain_persist(geo, regs, sf1);
            let sf1_kept = TcSymView {
                rd: sf1_kept0.rd.update(pm.desc_q.id as int, sf1.rd[pm.desc_q.id as int]),
                ..sf1_kept0
            };
            &&& sym_rd_eq(sf1, pm.desc_q, TcSymU64::TensorMapParam { param_id: geo.q_param_id })
            &&& sym_rd_eq(sf1, regs.desc_k, TcSymU64::TensorMapParam { param_id: geo.k_param_id })
            &&& sym_rd_eq(sf1, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id })
            &&& sym_p_eq(sf1, regs.is_leader, TcSymPred::IsLeader)
            &&& sym_r_eq(sf1, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
            &&& sym_r_eq(
                sf1,
                regs.empty_base,
                TcSymU32::SmemOff { region: geo.empty_region, off: 0 },
            )
            &&& if_block_bounds(
                lines,
                pm.init_if_pc as int,
                (pm.bar0_pc - 1) as int,
                regs.is_leader,
            )
            &&& lines[pm.init_if_pc as int + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: geo.q_bar_region },
                    expected_arrivals: 1,
                },
            })
            &&& init_ring_bars_at(
                lines,
                pm.init_if_pc as int + 2,
                geo.stages,
                pm.init_addr_r,
                regs.full_base,
                regs.empty_base,
                1,
                geo.num_threads,
            )
            &&& pm.init_if_pc as int + 2 + init_ring_bars_len(geo.stages) == (pm.bar0_pc - 1) as int
            &&& lines[pm.bar0_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            &&& match tc_sym_run_spec(
                geo,
                lines,
                (pm.bar0_pc + 1) as int,
                pm.load_if_pc as int,
                sf1_kept,
            ) {
                Some(sf2) => {
                    let sf2_kept = tc_sym_retain_persist(geo, regs, sf2);
                    &&& sym_rd_eq(
                        sf2,
                        pm.desc_q,
                        TcSymU64::TensorMapParam { param_id: geo.q_param_id },
                    )
                    &&& sym_rd_eq(
                        sf2,
                        regs.desc_k,
                        TcSymU64::TensorMapParam { param_id: geo.k_param_id },
                    )
                    &&& sym_rd_eq(
                        sf2,
                        regs.desc_v,
                        TcSymU64::TensorMapParam { param_id: geo.v_param_id },
                    )
                    &&& sym_r_eq(
                        sf2,
                        regs.arena_base,
                        TcSymU32::SmemOff { region: geo.arena_region, off: 0 },
                    )
                    &&& sym_r_eq(
                        sf2,
                        regs.full_base,
                        TcSymU32::SmemOff { region: geo.full_region, off: 0 },
                    )
                    &&& sym_r_eq(
                        sf2,
                        regs.empty_base,
                        TcSymU32::SmemOff { region: geo.empty_region, off: 0 },
                    )
                    &&& sym_r_eq(sf2, regs.d0, TcSymU32::Const { val: 0 })
                    &&& (geo.d_halves == 2 ==> regs.d64 is Some && sym_r_eq(
                        sf2,
                        regs.d64->Some_0,
                        TcSymU32::Const { val: 64 },
                    ))
                    &&& sym_r_eq(sf2, regs.q_cta_row0, TcSymU32::QCtaRow0)
                    &&& sym_r_eq(sf2, regs.head, TcSymU32::Head)
                    &&& sym_r_eq(sf2, regs.batch, TcSymU32::Batch)
                    &&& sym_r_eq(
                        sf2,
                        regs.kv_head,
                        if geo.g_shift == 0 {
                            TcSymU32::Head
                        } else {
                            TcSymU32::KvHead
                        },
                    )
                    &&& sym_r_eq(sf2, regs.kv_limit, TcSymU32::KvLimit)
                    &&& if_block_bounds(
                        lines,
                        pm.load_if_pc as int,
                        (pm.q_wait_pc - 1) as int,
                        regs.is_leader,
                    )
                    &&& q_tma_loads_valid(
                        lines,
                        geo,
                        regs,
                        pm,
                        pm.load_if_pc as int + 1,
                        pm.q_load_end_pc as int,
                    )
                    &&& lines[pm.q_load_end_pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: pm.kv_ring_p_r,
                            lhs_r: regs.arena_base,
                            rhs_u32: U32Operand::Imm { val: geo.kv_ring_off },
                        },
                    })
                    &&& pm.kv_pref_pcs@.len() == pref && pm.kv_pref_ends@.len() == pref
                    &&& (pref > 0 ==> pm.kv_pref_pcs@[0] as int == pm.q_load_end_pc as int + 1
                        && pm.kv_pref_ends@[pref - 1] as int + 1 == (pm.q_wait_pc - 1) as int)
                    &&& (forall|s: int|
                        0 <= s < pref ==> {
                            &&& kv_pref_slot_valid(
                                lines,
                                geo,
                                regs,
                                pm,
                                s as u32,
                                (#[trigger] pm.kv_pref_pcs@[s]) as int,
                                pm.kv_pref_ends@[s] as int,
                            )
                            &&& (s + 1 < pref ==> pm.kv_pref_pcs@[s + 1] as int
                                == pm.kv_pref_ends@[s] as int + 1)
                        })
                    &&& mbar_wait_loop_at(
                        lines,
                        pm.q_wait_pc as int,
                        MbarTarget::StaticRegion { region_id: geo.q_bar_region },
                        ParityOperand::Imm { val: 0 },
                        pm.top_p,
                    )
                    &&& match tc_sym_run_spec(
                        geo,
                        lines,
                        (pm.q_wait_pc + 3) as int,
                        pm.loop_hdr_pc as int,
                        sf2_kept,
                    ) {
                        Some(sf3) => tc_loop_entry_regs_ok(geo, regs, sf3),
                        None => false,
                    }
                },
                None => false,
            }
        },
        None => false,
    }
}

/// Exact symbolic register expectations upon entering `loop_hdr_pc`.
#[verifier::opaque]
pub open spec fn tc_loop_entry_regs_ok(geo: TcGeo, regs: &TcRegs, sf: TcSymView) -> bool {
    let pref = (geo.stages - 1) as u32;
    &&& sym_r_eq(sf, regs.head, TcSymU32::Head)
    &&& sym_r_eq(sf, regs.batch, TcSymU32::Batch)
    &&& sym_r_eq(
        sf,
        regs.kv_head,
        if geo.g_shift == 0 {
            TcSymU32::Head
        } else {
            TcSymU32::KvHead
        },
    )
    &&& sym_r_eq(sf, regs.q_cta_row0, TcSymU32::QCtaRow0)
    &&& sym_r_eq(sf, regs.kv_limit, TcSymU32::KvLimit)
    &&& sym_r_eq(
        sf,
        regs.q_wg_row0,
        if geo.n_wgs == 1 {
            TcSymU32::QCtaRow0
        } else {
            TcSymU32::QWgRow0
        },
    )
    &&& sym_r_eq(sf, regs.arena_base, TcSymU32::SmemOff { region: geo.arena_region, off: 0 })
    &&& sym_r_eq(sf, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
    &&& sym_r_eq(sf, regs.empty_base, TcSymU32::SmemOff { region: geo.empty_region, off: 0 })
    &&& sym_r_eq(
        sf,
        regs.q_wg_smem,
        if geo.n_wgs == 1 {
            TcSymU32::SmemOff { region: geo.arena_region, off: 0 }
        } else {
            TcSymU32::QWgSmemOff { off: 0 }
        },
    )
    &&& sym_r_eq(sf, regs.d0, TcSymU32::Const { val: 0 })
    &&& (geo.d_halves == 2 ==> regs.d64 is Some && sym_r_eq(
        sf,
        regs.d64->Some_0,
        TcSymU32::Const { val: 64 },
    ))
    &&& sym_r_eq(sf, regs.row0_glob, TcSymU32::Row0Glob)
    &&& sym_r_eq(sf, regs.pair, TcSymU32::Pair)
    &&& sym_r_eq(sf, regs.lane_lo16, TcSymU32::LaneLo16)
    &&& sym_r_eq(sf, regs.col_lane, TcSymU32::ColLane)
    &&& (match geo.backend {
        TcBackend::Wgmma => {
            &&& regs.warp is Some && sym_r_eq(sf, regs.warp->Some_0, TcSymU32::Warp)
            &&& regs.gwarp is Some && sym_r_eq(
                sf,
                regs.gwarp->Some_0,
                if geo.n_wgs == 1 {
                    TcSymU32::Warp
                } else {
                    TcSymU32::Gwarp
                },
            )
            &&& regs.dst_row_lane is Some && sym_r_eq(
                sf,
                regs.dst_row_lane->Some_0,
                TcSymU32::DstRowLane,
            )
            &&& regs.dst_col_lane is Some && sym_r_eq(
                sf,
                regs.dst_col_lane->Some_0,
                TcSymU32::DstColLane,
            )
            &&& regs.dq0 is Some && sym_rd_eq(
                sf,
                regs.dq0->Some_0,
                TcSymU64::WgmmaDescQWg { off: 0 },
            )
            &&& (geo.d_halves == 2 ==> regs.dq1 is Some && sym_rd_eq(
                sf,
                regs.dq1->Some_0,
                TcSymU64::WgmmaDescQWg { off: 8192 },
            ))
            &&& regs.dvt0 is Some && sym_rd_eq(
                sf,
                regs.dvt0->Some_0,
                TcSymU64::WgmmaDescArena { off: geo.vt_off },
            )
        },
        TcBackend::MmaSync => {
            &&& regs.row1_glob is Some && sym_r_eq(sf, regs.row1_glob->Some_0, TcSymU32::Row1Glob)
            &&& regs.warp_row is Some && sym_r_eq(sf, regs.warp_row->Some_0, TcSymU32::WarpRow)
        },
    })
    &&& sym_rd_eq(sf, regs.desc_k, TcSymU64::TensorMapParam { param_id: geo.k_param_id })
    &&& sym_rd_eq(sf, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id })
    &&& sym_p_eq(sf, regs.is_leader, TcSymPred::IsLeader)
    &&& sym_r_eq(sf, regs.kv_j, TcSymU32::Const { val: 0 })
    &&& sym_r_eq(sf, regs.c_slot, TcSymU32::Const { val: 0 })
    &&& sym_r_eq(sf, regs.c_par, TcSymU32::Const { val: 0 })
    &&& sym_r_eq(sf, regs.p_slot, TcSymU32::Const { val: pref })
    &&& sym_r_eq(sf, regs.p_par, TcSymU32::Const { val: 1 })
    &&& sym_r_eq(sf, regs.k_prod, TcSymU32::Const { val: (pref * geo.bc) as u32 })
    &&& sym_f_eq(sf, regs.m0, TcSymF32::ConstBits { bits: 0xc180_0000 })
    &&& sym_f_eq(sf, regs.m1, TcSymF32::ConstBits { bits: 0xc180_0000 })
    &&& sym_f_eq(sf, regs.l0, TcSymF32::ConstBits { bits: 0 })
    &&& sym_f_eq(sf, regs.l1, TcSymF32::ConstBits { bits: 0 })
    &&& (forall|i: int|
        0 <= i < regs.o_regs@.len() ==> sym_f_eq(
            sf,
            #[trigger] regs.o_regs@[i],
            TcSymF32::ConstBits { bits: 0 },
        ))
}

} // verus!
