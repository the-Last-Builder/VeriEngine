//! Prologue matchers for Q loads and the KV prefetch sequence.
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

pub(super) fn match_q_tma_loads(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    start_pc: usize,
    end_pc: usize,
) -> (ok: bool)
    requires
        geo.d_halves == 1 || geo.d_halves == 2,
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.q_wg_bytes <= 1_048_576,
    ensures
        ok ==> q_tma_loads_valid(lines@, geo, regs, pm, start_pc as int, end_pc as int),
{
    let w0_len: usize = if geo.d_halves == 1 {
        1
    } else {
        3
    };
    let w1_len: usize = if geo.n_wgs == 1 {
        0
    } else if geo.d_halves == 1 {
        3
    } else {
        5
    };
    if end_pc > lines.len() || start_pc > end_pc || end_pc - start_pc != w0_len + w1_len + 1 {
        return false;
    }
    let q_mb = MbarTarget::StaticRegion { region_id: geo.q_bar_region };
    if !match_tma_load_4d(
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
    ) {
        return false;
    }
    if geo.d_halves == 2 {
        let Some(d64) = regs.d64 else {
            return false;
        };
        let ok =
            matches!(&lines[start_pc + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 8192 } } }
                if dst_r.id == pm.q_dst_r.id && lhs_r.id == regs.arena_base.id)
            && match_tma_load_4d(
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
        );
        if !ok {
            return false;
        }
    }
    let p1 = start_pc + w0_len;
    if geo.n_wgs == 2 {
        let ok1 =
            matches!(&lines[p1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 64 } } }
                if dst_r.id == pm.q_row_r.id && lhs_r.id == regs.q_cta_row0.id)
            && matches!(&lines[p1 + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == pm.q_dst_r.id && lhs_r.id == regs.arena_base.id && *val == geo.q_wg_bytes)
            && match_tma_load_4d(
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
        if !ok1 {
            return false;
        }
        if geo.d_halves == 2 {
            let Some(d64) = regs.d64 else {
                return false;
            };
            let off1 = geo.q_wg_bytes + 8192u32;
            let ok2 =
                matches!(&lines[p1 + 3], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                    if dst_r.id == pm.q_dst_r.id && lhs_r.id == regs.arena_base.id && *val == off1)
                && match_tma_load_4d(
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
            );
            if !ok2 {
                return false;
            }
        }
    }
    let p2 = p1 + w1_len;
    let ok_tx =
        matches!(
        &lines[p2],
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx { target: MbarTarget::StaticRegion { region_id }, tx_bytes }
        } if *region_id == geo.q_bar_region && *tx_bytes == geo.q_bytes
    );
    if ok_tx {
        proof {
            reveal(q_tma_loads_valid);
        }
    }
    ok_tx
}

fn match_kv_pref_slot(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    s: u32,
    pc: usize,
    end_pc: usize,
) -> (ok: bool)
    requires
        s < 8,
        geo.d_halves == 1 || geo.d_halves == 2,
        geo.bc <= 64,
        geo.slot_stride <= 1_048_576,
        geo.kv_tile_bytes <= 1_048_576,
    ensures
        ok ==> kv_pref_slot_valid(lines@, geo, regs, pm, s, pc as int, end_pc as int),
{
    let k_off: usize = if s == 0 {
        7
    } else {
        8
    };
    let h1_extra: usize = if geo.d_halves == 1 {
        0
    } else {
        4
    };
    let span: usize = k_off + 3 + h1_extra + 1;
    if end_pc >= lines.len() || pc > end_pc || end_pc - pc != span {
        return false;
    }
    let mb = MbarTarget::AddrReg { addr: pm.pref_f_r };
    let k_smem = if s == 0 {
        pm.kv_ring_p_r
    } else {
        pm.pref_k_r
    };
    let p_k = pc + k_off;
    let p_after = p_k + 3;
    let p_tx = p_after + h1_extra;
    let Some(j_val) = s.checked_mul(geo.bc) else {
        return false;
    };
    let ok0 =
        matches!(&lines[pc], FlatPtxLine::Inst { inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } }
            if dst_r.id == pm.pref_j_r.id && *val == j_val)
        && matches!(&lines[pc + 1], FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Lt, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_p.id == pm.top_p.id && lhs_r.id == pm.pref_j_r.id && reg.id == regs.kv_limit.id)
        && match_if_block(lines, pc + 2, end_pc, pm.top_p)
        && matches!(&lines[pc + 3], FlatPtxLine::Inst { inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } }
            if dst_r.id == pm.pref_s_r.id && *val == s)
        && match_slot_bars(
        lines,
        pc + 4,
        pm.pref_f_r,
        pm.pref_e_r,
        regs.full_base,
        regs.empty_base,
        pm.pref_s_r,
    );
    if !ok0 {
        return false;
    }
    if s > 0 {
        let Some(s_off) = s.checked_mul(geo.slot_stride) else {
            return false;
        };
        let ok_s =
            matches!(&lines[pc + 7], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
            if dst_r.id == pm.pref_k_r.id && lhs_r.id == pm.kv_ring_p_r.id && *val == s_off);
        if !ok_s {
            return false;
        }
    }
    let ok1 =
        matches!(&lines[p_k], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
            if dst_r.id == pm.pref_v_r.id && lhs_r.id == k_smem.id && *val == geo.kv_tile_bytes)
        && match_tma_load_4d(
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
    ) && match_tma_load_4d(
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
    );
    if !ok1 {
        return false;
    }
    if geo.d_halves == 2 {
        let Some(d64) = regs.d64 else {
            return false;
        };
        let ok_h1 =
            matches!(&lines[p_after], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == pm.pref_h1_r.id && lhs_r.id == k_smem.id && *val == geo.kv_half_bytes)
            && match_tma_load_4d(
            lines,
            p_after + 1,
            geo.k_map_id,
            regs.desc_k,
            pm.pref_h1_r,
            d64,
            pm.pref_j_r,
            regs.kv_head,
            regs.batch,
            mb,
        )
            && matches!(&lines[p_after + 2], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == pm.pref_h1_r.id && lhs_r.id == pm.pref_v_r.id && *val == geo.kv_half_bytes)
            && match_tma_load_4d(
            lines,
            p_after + 3,
            geo.v_map_id,
            regs.desc_v,
            pm.pref_h1_r,
            d64,
            pm.pref_j_r,
            regs.kv_head,
            regs.batch,
            mb,
        );
        if !ok_h1 {
            return false;
        }
    }
    let tx = 2u32 * geo.kv_tile_bytes;
    let ok_tx =
        matches!(
        &lines[p_tx],
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { target: MbarTarget::AddrReg { addr }, tx_bytes } }
            if addr.id == pm.pref_f_r.id && *tx_bytes == tx
    );
    if ok_tx {
        proof {
            reveal(kv_pref_slot_valid);
        }
    }
    ok_tx
}

pub(super) fn match_kv_pref_all(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
) -> (ok: bool)
    requires
        2 <= geo.stages <= 8,
        geo.d_halves == 1 || geo.d_halves == 2,
        geo.bc <= 64,
        geo.slot_stride <= 1_048_576,
        geo.kv_tile_bytes <= 1_048_576,
        0 < pm.q_wait_pc < lines@.len(),
    ensures
        ok ==> {
            let pref = (geo.stages as int) - 1;
            &&& pm.kv_pref_pcs@.len() == pref && pm.kv_pref_ends@.len() == pref
            &&& (pref > 0 ==> pm.kv_pref_pcs@[0] as int == pm.q_load_end_pc as int + 1
                && pm.kv_pref_ends@[pref - 1] as int + 1 == (pm.q_wait_pc - 1) as int)
            &&& (forall|s: int|
                0 <= s < pref ==> {
                    &&& kv_pref_slot_valid(
                        lines@,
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
        },
{
    let pref = (geo.stages - 1) as usize;
    if pm.kv_pref_pcs.len() != pref || pm.kv_pref_ends.len() != pref || pm.q_load_end_pc
        >= lines.len() {
        return false;
    }
    if pref > 0 {
        if pm.kv_pref_pcs[0] != pm.q_load_end_pc + 1 || pm.kv_pref_ends[pref - 1] >= lines.len()
            || pm.kv_pref_ends[pref - 1] + 1 != pm.q_wait_pc - 1 {
            return false;
        }
    }
    let mut s: usize = 0;
    while s < pref
        invariant
            s <= pref <= 7,
            pref as int == (geo.stages as int) - 1,
            geo.d_halves == 1 || geo.d_halves == 2,
            geo.bc <= 64,
            geo.slot_stride <= 1_048_576,
            geo.kv_tile_bytes <= 1_048_576,
            pm.kv_pref_pcs@.len() == pref,
            pm.kv_pref_ends@.len() == pref,
            lines@.len() <= usize::MAX,
            forall|k: int|
                0 <= k < s as int ==> kv_pref_slot_valid(
                    lines@,
                    geo,
                    regs,
                    pm,
                    k as u32,
                    (#[trigger] pm.kv_pref_pcs@[k]) as int,
                    pm.kv_pref_ends@[k] as int,
                ),
            forall|k: int|
                0 <= k < s as int && k + 1 < pref as int ==> (#[trigger] pm.kv_pref_pcs@[k
                    + 1]) as int == pm.kv_pref_ends@[k] as int + 1,
        decreases pref - s,
    {
        if !match_kv_pref_slot(
            lines,
            geo,
            regs,
            pm,
            s as u32,
            pm.kv_pref_pcs[s],
            pm.kv_pref_ends[s],
        ) {
            return false;
        }
        if s + 1 < pref && (pm.kv_pref_ends[s] >= lines.len() || pm.kv_pref_pcs[s + 1]
            != pm.kv_pref_ends[s] + 1) {
            return false;
        }
        s += 1;
    }
    true
}

} // verus!
