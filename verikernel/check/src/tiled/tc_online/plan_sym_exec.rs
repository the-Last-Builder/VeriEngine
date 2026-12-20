//! Executable straight-line symbolic stepper certifying `plan_sym::tc_sym_run_spec`.
use super::plan_pat::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Create an all-`Unknown` symbolic register file matching `p`'s register bank counts.
pub fn tc_sym_init(p: &KernelProgram) -> (sf: TcSymFile)
    ensures
        sf.r@.len() == p.reg_r_count as nat,
        sf.rd@.len() == p.reg_rd_count as nat,
        sf.p@.len() == p.reg_p_count as nat,
        sf.f@.len() == p.reg_f_count as nat,
        forall|i: int| 0 <= i < sf.r@.len() ==> sf.r@[i] == TcSymU32::Unknown,
        forall|i: int| 0 <= i < sf.rd@.len() ==> sf.rd@[i] == TcSymU64::Unknown,
        forall|i: int| 0 <= i < sf.p@.len() ==> sf.p@[i] == TcSymPred::Unknown,
        forall|i: int| 0 <= i < sf.f@.len() ==> sf.f@[i] == TcSymF32::Unknown,
{
    let mut r: Vec<TcSymU32> = Vec::new();
    let mut i: u32 = 0;
    while i < p.reg_r_count
        invariant
            i <= p.reg_r_count,
            r@.len() == i as nat,
            forall|k: int| 0 <= k < i as int ==> r@[k] == TcSymU32::Unknown,
        decreases p.reg_r_count - i,
    {
        r.push(TcSymU32::Unknown);
        i += 1;
    }
    let mut rd: Vec<TcSymU64> = Vec::new();
    let mut j: u32 = 0;
    while j < p.reg_rd_count
        invariant
            j <= p.reg_rd_count,
            rd@.len() == j as nat,
            forall|k: int| 0 <= k < j as int ==> rd@[k] == TcSymU64::Unknown,
        decreases p.reg_rd_count - j,
    {
        rd.push(TcSymU64::Unknown);
        j += 1;
    }
    let mut pv: Vec<TcSymPred> = Vec::new();
    let mut k: u32 = 0;
    while k < p.reg_p_count
        invariant
            k <= p.reg_p_count,
            pv@.len() == k as nat,
            forall|m: int| 0 <= m < k as int ==> pv@[m] == TcSymPred::Unknown,
        decreases p.reg_p_count - k,
    {
        pv.push(TcSymPred::Unknown);
        k += 1;
    }
    let mut fv: Vec<TcSymF32> = Vec::new();
    let mut m: u32 = 0;
    while m < p.reg_f_count
        invariant
            m <= p.reg_f_count,
            fv@.len() == m as nat,
            forall|q: int| 0 <= q < m as int ==> fv@[q] == TcSymF32::Unknown,
        decreases p.reg_f_count - m,
    {
        fv.push(TcSymF32::Unknown);
        m += 1;
    }
    TcSymFile { r, rd, p: pv, f: fv }
}

/// Execute one abstract symbolic step matching `tc_sym_step_spec`.
pub fn tc_sym_step_exec(geo: TcGeo, sf: &mut TcSymFile, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> tc_sym_step_spec(geo, old(sf).view_sym(), *inst) == Some(final(sf).view_sym()),
{
    let n_q: u32 = if geo.br == 0 {
        0
    } else {
        (geo.seq_len / (geo.br as u64)) as u32
    };
    match inst {
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            let idx = dst_rd.id as usize;
            if idx >= sf.rd.len() || (*param_id != geo.q_param_id && *param_id != geo.k_param_id
                && *param_id != geo.v_param_id) {
                return false;
            }
            sf.rd.set(idx, TcSymU64::TensorMapParam { param_id: *param_id });
            true
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            let idx = dst_r.id as usize;
            if idx >= sf.r.len() {
                return false;
            }
            let v = match reg {
                SpecialReg::TidX => TcSymU32::TidX,
                SpecialReg::LaneId => TcSymU32::LaneId,
                SpecialReg::CtaIdX => if geo.swap_grid_xy {
                    TcSymU32::Head
                } else {
                    TcSymU32::CtaQ
                },
                SpecialReg::CtaIdY => if geo.swap_grid_xy {
                    TcSymU32::CtaQ
                } else {
                    TcSymU32::Head
                },
                SpecialReg::CtaIdZ => TcSymU32::Batch,
                _ => return false,
            };
            sf.r.set(idx, v);
            true
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            let idx = dst_r.id as usize;
            if idx >= sf.r.len() {
                return false;
            }
            sf.r.set(idx, TcSymU32::Const { val: *val });
            true
        },
        KernelInst::SmemBase { dst_r, region_id } => {
            let idx = dst_r.id as usize;
            if idx >= sf.r.len() || (*region_id != geo.q_bar_region && *region_id != geo.full_region
                && *region_id != geo.empty_region && *region_id != geo.arena_region) {
                return false;
            }
            sf.r.set(idx, TcSymU32::SmemOff { region: *region_id, off: 0 });
            true
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let di = dst_r.id as usize;
            let si = src_r.id as usize;
            if di >= sf.r.len() || si >= sf.r.len() {
                return false;
            }
            let sv = sf.r[si];
            let v = match (sv, *shift) {
                (TcSymU32::Head, sh) if sh == geo.g_shift && sh > 0 => TcSymU32::KvHead,
                (TcSymU32::TidX, 7) => TcSymU32::WgId,
                (TcSymU32::TidX, 5) => if geo.n_wgs == 1 {
                    TcSymU32::Warp
                } else {
                    TcSymU32::Gwarp
                },
                (TcSymU32::WgTid, 5) => TcSymU32::Warp,
                (TcSymU32::LaneId, 2) => TcSymU32::Quad,
                (TcSymU32::LaneId, 4) => TcSymU32::LaneHi16,
                (TcSymU32::LaneId, 3) => TcSymU32::LaneB3T,
                (TcSymU32::QWgSmemOff { off }, 4) if off < geo.q_wg_bytes && off % 16
                    == 0 => TcSymU32::DescShrQWg { off },
                (TcSymU32::SmemOff { region, off }, 4) if region == geo.arena_region && off
                    < geo.arena_bytes && off % 16 == 0 => {
                    if geo.n_wgs == 1 && off < geo.q_bytes {
                        TcSymU32::DescShrQWg { off }
                    } else {
                        TcSymU32::DescShrArena { off }
                    }
                },
                _ => return false,
            };
            sf.r.set(di, v);
            true
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let di = dst_r.id as usize;
            let si = src_r.id as usize;
            if di >= sf.r.len() || si >= sf.r.len() {
                return false;
            }
            let sv = sf.r[si];
            let v = match (sv, *mask) {
                (TcSymU32::TidX, 127) => TcSymU32::WgTid,
                (TcSymU32::LaneId, 3) => TcSymU32::Lmod4,
                (TcSymU32::LaneId, 15) => TcSymU32::LaneLo16,
                (TcSymU32::LaneId, 7) => TcSymU32::LaneLo8,
                (TcSymU32::LaneB3T, 1) => TcSymU32::LaneB3,
                (TcSymU32::DescShrQWg { off }, 0x3fff) if off < geo.q_wg_bytes && off % 16
                    == 0 => TcSymU32::DescLoQWg { off },
                (TcSymU32::DescShrArena { off }, 0x3fff) if off < geo.arena_bytes && off % 16
                    == 0 => TcSymU32::DescLoArena { off },
                _ => return false,
            };
            sf.r.set(di, v);
            true
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            let di = dst_r.id as usize;
            let si = src_r.id as usize;
            if di >= sf.r.len() || si >= sf.r.len() {
                return false;
            }
            let sv = sf.r[si];
            let v = match (sv, *shift) {
                (TcSymU32::WgId, 6) => TcSymU32::WgRowOff,
                (TcSymU32::Lmod4, 1) => TcSymU32::Pair,
                (TcSymU32::LaneHi16, 4) => TcSymU32::ColLane,
                (TcSymU32::LaneHi16, 3) => TcSymU32::DstRowHi,
                (TcSymU32::LaneB3, 4) => TcSymU32::DstColLane,
                _ => return false,
            };
            sf.r.set(di, v);
            true
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } => {
            let di = dst_r.id as usize;
            let li = lhs_r.id as usize;
            let ri = reg.id as usize;
            if di >= sf.r.len() || li >= sf.r.len() || ri >= sf.r.len() || geo.br == 0 {
                return false;
            }
            let lv = sf.r[li];
            let rv = sf.r[ri];
            if !(geo.reversed_q && n_q > 0
                && matches!(lv, TcSymU32::Const { val } if val == n_q - 1)
                && matches!(rv, TcSymU32::CtaQ)) {
                return false;
            }
            sf.r.set(di, TcSymU32::QTile);
            true
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let di = dst_r.id as usize;
            let li = lhs_r.id as usize;
            if di >= sf.r.len() || li >= sf.r.len() {
                return false;
            }
            let lv = sf.r[li];
            if !(*val == geo.br && ((geo.reversed_q && matches!(lv, TcSymU32::QTile)) || (
            !geo.reversed_q && matches!(lv, TcSymU32::CtaQ)))) {
                return false;
            }
            sf.r.set(di, TcSymU32::QCtaRow0);
            true
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            let di = dst_r.id as usize;
            let li = lhs_r.id as usize;
            if di >= sf.r.len() || li >= sf.r.len() {
                return false;
            }
            let lv = sf.r[li];
            let v = match rhs_u32 {
                U32Operand::Imm { val } => match lv {
                    TcSymU32::QCtaRow0 if *val == geo.br => TcSymU32::KvLimit,
                    TcSymU32::Row0Glob if *val == 8 => TcSymU32::Row1Glob,
                    TcSymU32::SmemOff { region, off } if region == geo.arena_region && (off as u64)
                        + (*val as u64) < geo.arena_bytes as u64 && off % 16 == 0 && *val % 16
                        == 0 => TcSymU32::SmemOff { region, off: off + *val },
                    TcSymU32::QWgSmemOff { off } if (off as u64) + (*val as u64)
                        < geo.q_wg_bytes as u64 && off % 16 == 0 && *val % 16
                        == 0 => TcSymU32::QWgSmemOff { off: off + *val },
                    _ => return false,
                },
                U32Operand::Reg { reg } => {
                    let ri = reg.id as usize;
                    if ri >= sf.r.len() {
                        return false;
                    }
                    let rv = sf.r[ri];
                    match (lv, rv) {
                        (TcSymU32::QCtaRow0, TcSymU32::WgRowOff) => TcSymU32::QWgRow0,
                        (TcSymU32::QWgRow0, TcSymU32::Row0Loc) => TcSymU32::Row0Glob,
                        (TcSymU32::QCtaRow0, TcSymU32::Row0Loc) if geo.n_wgs
                            == 1 => TcSymU32::Row0Glob,
                        (TcSymU32::LaneLo8, TcSymU32::DstRowHi) => TcSymU32::DstRowLane,
                        _ => return false,
                    }
                },
            };
            sf.r.set(di, v);
            true
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            let di = dst_r.id as usize;
            let ai = a_r.id as usize;
            let ci = c_r.id as usize;
            if di >= sf.r.len() || ai >= sf.r.len() || ci >= sf.r.len() {
                return false;
            }
            let av = sf.r[ai];
            let cv = sf.r[ci];
            let v = match (av, *val, cv) {
                (TcSymU32::Warp, 16, TcSymU32::Quad) => TcSymU32::Row0Loc,
                (TcSymU32::Warp, 16, TcSymU32::LaneLo16) => TcSymU32::WarpRow,
                (TcSymU32::WgId, b, TcSymU32::SmemOff { region, off: 0 }) if b == geo.q_wg_bytes
                    && region == geo.arena_region => TcSymU32::QWgSmemOff { off: 0 },
                _ => return false,
            };
            sf.r.set(di, v);
            true
        },
        KernelInst::SetpU32 {
            dst_p,
            op: CmpOp::Eq,
            lhs_r,
            rhs_u32: U32Operand::Imm { val: 0 },
        } => {
            let di = dst_p.id as usize;
            let li = lhs_r.id as usize;
            if di >= sf.p.len() || li >= sf.r.len() || !matches!(sf.r[li], TcSymU32::TidX) {
                return false;
            }
            sf.p.set(di, TcSymPred::IsLeader);
            true
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            let di = dst_rd.id as usize;
            let si = src_r.id as usize;
            if di >= sf.rd.len() || si >= sf.r.len() {
                return false;
            }
            let dv = match sf.r[si] {
                TcSymU32::DescLoQWg { off } if off < geo.q_wg_bytes && off % 16
                    == 0 => TcSymU64::DescWideQWg { off },
                TcSymU32::DescLoArena { off } if off < geo.arena_bytes && off % 16
                    == 0 => TcSymU64::DescWideArena { off },
                _ => return false,
            };
            sf.rd.set(di, dv);
            true
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            let di = dst_rd.id as usize;
            let si = src_rd.id as usize;
            if di >= sf.rd.len() || si >= sf.rd.len() || *imm64 != WGMMA_XOR128B_UPPER {
                return false;
            }
            let dv = match sf.rd[si] {
                TcSymU64::DescWideQWg { off } if off < geo.q_wg_bytes && off % 16
                    == 0 => TcSymU64::WgmmaDescQWg { off },
                TcSymU64::DescWideArena { off } if off < geo.arena_bytes && off % 16
                    == 0 => TcSymU64::WgmmaDescArena { off },
                _ => return false,
            };
            sf.rd.set(di, dv);
            true
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            let di = dst_f.id as usize;
            if di >= sf.f.len() || (*bits != 0 && *bits != 0xc180_0000) {
                return false;
            }
            sf.f.set(di, TcSymF32::ConstBits { bits: *bits });
            true
        },
        _ => false,
    }
}

proof fn lemma_tc_sym_run_append(
    geo: TcGeo,
    lines: Seq<FlatPtxLine>,
    start: int,
    mid: int,
    end: int,
    sf0: TcSymView,
    sfm: TcSymView,
    sf2: TcSymView,
)
    requires
        0 <= start <= mid <= end <= lines.len(),
        tc_sym_run_spec(geo, lines, start, mid, sf0) == Some(sfm),
        tc_sym_run_spec(geo, lines, mid, end, sfm) == Some(sf2),
    ensures
        tc_sym_run_spec(geo, lines, start, end, sf0) == Some(sf2),
    decreases mid - start,
{
    if start < mid {
        match lines[start] {
            FlatPtxLine::Inst { inst } => {
                let s1 = tc_sym_step_spec(geo, sf0, inst)->Some_0;
                lemma_tc_sym_run_append(geo, lines, start + 1, mid, end, s1, sfm, sf2);
            },
            _ => {},
        }
    }
}

/// Execute `tc_sym_step_exec` across straight-line slice `lines[pc .. end]`.
pub fn tc_sym_run_exec(
    geo: TcGeo,
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    end: usize,
    sf: &mut TcSymFile,
) -> (ok: bool)
    ensures
        ok ==> pc <= end <= lines@.len() && tc_sym_run_spec(
            geo,
            lines@,
            pc as int,
            end as int,
            old(sf).view_sym(),
        ) == Some(final(sf).view_sym()),
{
    if pc > end || end > lines.len() {
        return false;
    }
    let ghost sf0 = sf.view_sym();
    let mut cur = pc;
    while cur < end
        invariant
            pc <= cur <= end <= lines@.len(),
            tc_sym_run_spec(geo, lines@, pc as int, cur as int, sf0) == Some(sf.view_sym()),
        decreases end - cur,
    {
        let ghost prev = sf.view_sym();
        match &lines[cur] {
            FlatPtxLine::Inst { inst } => {
                if !tc_sym_step_exec(geo, sf, inst) {
                    return false;
                }
                proof {
                    reveal_with_fuel(tc_sym_run_spec, 2);
                    assert(tc_sym_run_spec(geo, lines@, cur as int, (cur + 1) as int, prev) == Some(
                        sf.view_sym(),
                    ));
                    lemma_tc_sym_run_append(
                        geo,
                        lines@,
                        pc as int,
                        cur as int,
                        (cur + 1) as int,
                        sf0,
                        prev,
                        sf.view_sym(),
                    );
                }
                cur += 1;
            },
            _ => return false,
        }
    }
    true
}

} // verus!
