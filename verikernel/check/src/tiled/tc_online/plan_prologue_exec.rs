//! Executable O(N) prologue verifier and hint-free register/landmark discovery
//! certifying `tc_prologue_valid`.
use super::plan_disjoint::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_prologue::*;
pub use super::plan_prologue_load_exec::*;
use super::plan_prologue_regs::*;
use super::plan_sym::*;
use super::plan_sym_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Certify `tc_prologue_valid(p, lines@, geo, regs, pm)` via verified symbolic execution.
pub(crate) fn verify_tc_prologue(
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
) -> (ok: bool)
    requires
        2 <= geo.stages <= 8,
        geo.d_halves == 1 || geo.d_halves == 2,
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.bc <= 64,
        geo.q_wg_bytes <= 1_048_576,
        geo.slot_stride <= 1_048_576,
        geo.kv_tile_bytes <= 1_048_576,
    ensures
        ok ==> tc_prologue_valid(p, lines@, geo, regs, pm),
{
    if !(0 < pm.init_if_pc && pm.init_if_pc < pm.bar0_pc && pm.bar0_pc < pm.load_if_pc
        && pm.load_if_pc < pm.q_wait_pc && pm.loop_hdr_pc < lines.len() && pm.q_wait_pc
        <= pm.loop_hdr_pc && pm.loop_hdr_pc - pm.q_wait_pc >= 3) || !check_prologue_disjoint(
        p,
        geo,
        regs,
        pm,
    ) {
        return false;
    }
    let mut sf1 = tc_sym_init(p);
    proof {
        let sf0 = TcSymView {
            r: Seq::new(p.reg_r_count as nat, |_: int| TcSymU32::Unknown),
            rd: Seq::new(p.reg_rd_count as nat, |_: int| TcSymU64::Unknown),
            p: Seq::new(p.reg_p_count as nat, |_: int| TcSymPred::Unknown),
            f: Seq::new(p.reg_f_count as nat, |_: int| TcSymF32::Unknown),
        };
        assert(sf1.r@ =~= sf0.r && sf1.rd@ =~= sf0.rd && sf1.p@ =~= sf0.p && sf1.f@ =~= sf0.f);
        assert(sf1.view_sym() == sf0);
    }
    if !tc_sym_run_exec(geo, lines, 0, pm.init_if_pc, &mut sf1) || sf1.r.len() > u32::MAX as usize
        || sf1.rd.len() > u32::MAX as usize || sf1.p.len() > u32::MAX as usize {
        return false;
    }
    let ring_len: usize = 3 + 4 * ((geo.stages - 1) as usize);
    let ok1 = sym_rd_ok(&sf1, pm.desc_q, TcSymU64::TensorMapParam { param_id: geo.q_param_id })
        && sym_rd_ok(&sf1, regs.desc_k, TcSymU64::TensorMapParam { param_id: geo.k_param_id })
        && sym_rd_ok(&sf1, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id })
        && sym_r_ok(&sf1, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
        && sym_r_ok(&sf1, regs.empty_base, TcSymU32::SmemOff { region: geo.empty_region, off: 0 })
        && (regs.is_leader.id as usize) < sf1.p.len()
        && matches!(sf1.p[regs.is_leader.id as usize], TcSymPred::IsLeader) && match_if_block(
        lines,
        pm.init_if_pc,
        pm.bar0_pc - 1,
        regs.is_leader,
    )
        && matches!(&lines[pm.init_if_pc + 1], FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target: MbarTarget::StaticRegion { region_id }, expected_arrivals: 1 }
        } if *region_id == geo.q_bar_region)
        && match_init_ring_bars(
        lines,
        pm.init_if_pc + 2,
        geo.stages,
        pm.init_addr_r,
        regs.full_base,
        regs.empty_base,
        1,
        geo.num_threads,
    ) && pm.bar0_pc - 1 - pm.init_if_pc == 2 + ring_len
        && matches!(&lines[pm.bar0_pc], FlatPtxLine::Inst { inst: KernelInst::BarSync });
    if !ok1 {
        return false;
    }
    proof {
        assert(sym_p_eq(sf1.view_sym(), regs.is_leader, TcSymPred::IsLeader));
    }
    let mut sf2 = tc_sym_retain_with_q(geo, regs, pm.desc_q, &sf1);
    if !tc_sym_run_exec(geo, lines, pm.bar0_pc + 1, pm.load_if_pc, &mut sf2) || sf2.r.len()
        > u32::MAX as usize || sf2.rd.len() > u32::MAX as usize || sf2.p.len() > u32::MAX as usize {
        return false;
    }
    let ok2 = check_sf2_load_regs(geo, regs, pm, &sf2) && match_if_block(
        lines,
        pm.load_if_pc,
        pm.q_wait_pc - 1,
        regs.is_leader,
    ) && pm.q_load_end_pc < lines.len() && match_q_tma_loads(
        lines,
        geo,
        regs,
        pm,
        pm.load_if_pc + 1,
        pm.q_load_end_pc,
    )
        && matches!(&lines[pm.q_load_end_pc], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
            if dst_r.id == pm.kv_ring_p_r.id && lhs_r.id == regs.arena_base.id && *val == geo.kv_ring_off)
        && match_kv_pref_all(lines, geo, regs, pm) && match_mbar_wait_loop(
        lines,
        pm.q_wait_pc,
        MbarTarget::StaticRegion { region_id: geo.q_bar_region },
        ParityOperand::Imm { val: 0 },
        pm.top_p,
    );
    if !ok2 {
        return false;
    }
    let mut sf3 = tc_sym_retain_exec(geo, regs, &sf2);
    if !tc_sym_run_exec(geo, lines, pm.q_wait_pc + 3, pm.loop_hdr_pc, &mut sf3)
        || !check_loop_entry_regs(geo, regs, &sf3) {
        return false;
    }
    proof {
        reveal(tc_prologue_valid);
        assert(tc_prologue_valid(p, lines@, geo, regs, pm));
    }
    true
}

} // verus!
