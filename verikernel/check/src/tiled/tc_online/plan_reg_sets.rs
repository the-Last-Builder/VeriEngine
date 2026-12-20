//! Live register sets and disjointness requirements for the extracted plan.
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// Set of persistent `Reg32` IDs live across the entire KV loop.
pub open spec fn persist_r_ids(regs: &TcRegs) -> Set<u32> {
    let base = Set::<u32>::empty().insert(regs.head.id).insert(regs.batch.id).insert(
        regs.kv_head.id,
    ).insert(regs.q_cta_row0.id).insert(regs.kv_limit.id).insert(regs.q_wg_row0.id).insert(
        regs.arena_base.id,
    ).insert(regs.full_base.id).insert(regs.empty_base.id).insert(regs.q_wg_smem.id).insert(
        regs.d0.id,
    ).insert(regs.row0_glob.id).insert(regs.pair.id).insert(regs.lane_lo16.id).insert(
        regs.col_lane.id,
    );
    let b1 = match regs.warp {
        Some(r) => base.insert(r.id),
        None => base,
    };
    let b2 = match regs.gwarp {
        Some(r) => b1.insert(r.id),
        None => b1,
    };
    let b3 = match regs.d64 {
        Some(r) => b2.insert(r.id),
        None => b2,
    };
    let b4 = match regs.row1_glob {
        Some(r) => b3.insert(r.id),
        None => b3,
    };
    let b5 = match regs.dst_row_lane {
        Some(r) => b4.insert(r.id),
        None => b4,
    };
    let b6 = match regs.dst_col_lane {
        Some(r) => b5.insert(r.id),
        None => b5,
    };
    match regs.warp_row {
        Some(r) => b6.insert(r.id),
        None => b6,
    }
}

/// Set of loop-carried `Reg32` state IDs (`kv_j, c_slot, c_par, p_slot, p_par, k_prod`).
pub open spec fn loop_state_r_ids(regs: &TcRegs) -> Set<u32> {
    Set::<u32>::empty().insert(regs.kv_j.id).insert(regs.c_slot.id).insert(regs.c_par.id).insert(
        regs.p_slot.id,
    ).insert(regs.p_par.id).insert(regs.k_prod.id)
}

/// Set of persistent `Reg64` IDs live across the entire KV loop.
pub open spec fn persist_rd_ids(regs: &TcRegs) -> Set<u32> {
    let base = Set::<u32>::empty().insert(regs.desc_k.id).insert(regs.desc_v.id);
    let b1 = match regs.dq0 {
        Some(r) => base.insert(r.id),
        None => base,
    };
    let b2 = match regs.dq1 {
        Some(r) => b1.insert(r.id),
        None => b1,
    };
    match regs.dvt0 {
        Some(r) => b2.insert(r.id),
        None => b2,
    }
}

/// Pairwise distinctness of all register banks so loop scratch never aliases live state.
#[verifier::opaque]
pub open spec fn tc_regs_disjoint(
    p: &KernelProgram,
    geo: &TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    epi: &TcEpiPlan,
) -> bool {
    let pr = persist_r_ids(regs);
    let ls = loop_state_r_ids(regs);
    let prd = persist_rd_ids(regs);
    &&& pr.disjoint(ls)
    &&& regs.kv_j.id != regs.c_slot.id && regs.kv_j.id != regs.c_par.id
    &&& regs.kv_j.id != regs.p_slot.id && regs.kv_j.id != regs.p_par.id
    &&& regs.kv_j.id != regs.k_prod.id && regs.c_slot.id != regs.c_par.id
    &&& regs.c_slot.id != regs.p_slot.id && regs.c_slot.id != regs.p_par.id
    &&& regs.c_slot.id != regs.k_prod.id && regs.c_par.id != regs.p_slot.id
    &&& regs.c_par.id != regs.p_par.id && regs.c_par.id != regs.k_prod.id
    &&& regs.p_slot.id != regs.p_par.id && regs.p_slot.id != regs.k_prod.id
    &&& regs.p_par.id != regs.k_prod.id
    &&& lp.lsc@.len() == 16
    &&& (forall|i: int|
        0 <= i < 16 ==> {
            let id = (#[trigger] lp.lsc@[i]).id;
            id < p.reg_r_count && !pr.contains(id) && !ls.contains(id)
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < 16 ==> (#[trigger] lp.lsc@[i]).id != (#[trigger] lp.lsc@[j]).id)
    &&& regs.o_regs@.len() == geo.o_reg_count()
    &&& lp.s_regs@.len() == geo.s_reg_count()
    &&& regs.m0.id != regs.m1.id && regs.m0.id != regs.l0.id && regs.m0.id != regs.l1.id
    &&& regs.m1.id != regs.l0.id && regs.m1.id != regs.l1.id && regs.l0.id != regs.l1.id
    &&& lp.f_sc[0].id < p.reg_f_count && lp.f_sc[1].id < p.reg_f_count
    &&& lp.f_sc[2].id < p.reg_f_count && lp.f_sc[3].id < p.reg_f_count
    &&& lp.f_sc[0].id != lp.f_sc[1].id && lp.f_sc[0].id != lp.f_sc[2].id && lp.f_sc[0].id
        != lp.f_sc[3].id
    &&& lp.f_sc[1].id != lp.f_sc[2].id && lp.f_sc[1].id != lp.f_sc[3].id && lp.f_sc[2].id
        != lp.f_sc[3].id
    &&& lp.f_sc[0].id != regs.m0.id && lp.f_sc[0].id != regs.m1.id && lp.f_sc[0].id != regs.l0.id
        && lp.f_sc[0].id != regs.l1.id
    &&& lp.f_sc[1].id != regs.m0.id && lp.f_sc[1].id != regs.m1.id && lp.f_sc[1].id != regs.l0.id
        && lp.f_sc[1].id != regs.l1.id
    &&& lp.f_sc[2].id != regs.m0.id && lp.f_sc[2].id != regs.m1.id && lp.f_sc[2].id != regs.l0.id
        && lp.f_sc[2].id != regs.l1.id
    &&& lp.f_sc[3].id != regs.m0.id && lp.f_sc[3].id != regs.m1.id && lp.f_sc[3].id != regs.l0.id
        && lp.f_sc[3].id != regs.l1.id
    &&& (forall|i: int|
        0 <= i < regs.o_regs@.len() ==> {
            let id = (#[trigger] regs.o_regs@[i]).id;
            &&& id < p.reg_f_count
            &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
            &&& id != lp.f_sc[0].id && id != lp.f_sc[1].id && id != lp.f_sc[2].id && id
                != lp.f_sc[3].id
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < regs.o_regs@.len() ==> (#[trigger] regs.o_regs@[i]).id != (
        #[trigger] regs.o_regs@[j]).id)
    &&& (forall|i: int|
        0 <= i < lp.s_regs@.len() ==> {
            let id = (#[trigger] lp.s_regs@[i]).id;
            &&& id < p.reg_f_count
            &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
            &&& id != lp.f_sc[0].id && id != lp.f_sc[1].id && id != lp.f_sc[2].id && id
                != lp.f_sc[3].id
            &&& (forall|oi: int|
                0 <= oi < regs.o_regs@.len() ==> id != (#[trigger] regs.o_regs@[oi]).id)
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < lp.s_regs@.len() ==> (#[trigger] lp.s_regs@[i]).id != (
        #[trigger] lp.s_regs@[j]).id)
    &&& regs.is_leader.id != lp.cond_pred.id && regs.is_leader.id != lp.loop_p.id
    &&& lp.cond_pred.id != lp.loop_p.id
    &&& match lp.is_diag_p {
        Some(dp) => dp.id != regs.is_leader.id && dp.id != lp.cond_pred.id && dp.id != lp.loop_p.id,
        None => true,
    }
    &&& match lp.dk0 {
        Some(r) => !prd.contains(r.id),
        None => true,
    }
    &&& match lp.dk1 {
        Some(r) => !prd.contains(r.id) && lp.dk0 != Some(r),
        None => true,
    }
    &&& match lp.da_s {
        Some(r) => !prd.contains(r.id) && lp.dk0 != Some(r) && lp.dk1 != Some(r),
        None => true,
    }
    &&& match lp.db_s {
        Some(r) => !prd.contains(r.id) && lp.dk0 != Some(r) && lp.dk1 != Some(r) && lp.da_s != Some(
            r,
        ),
        None => true,
    }
    &&& epi.inv0_r.id != epi.inv1_r.id
    &&& epi.inv0_r.id != regs.l0.id && epi.inv0_r.id != regs.l1.id
    &&& epi.inv1_r.id != regs.l0.id && epi.inv1_r.id != regs.l1.id
    &&& (forall|oi: int|
        0 <= oi < regs.o_regs@.len() ==> {
            let id = (#[trigger] regs.o_regs@[oi]).id;
            id != epi.inv0_r.id && id != epi.inv1_r.id && id != regs.l0.id && id != regs.l1.id
        })
    &&& epi.desc_o_r.id < p.reg_rd_count && !prd.contains(epi.desc_o_r.id)
    &&& !pr.contains(epi.v_regs[0].id) && !pr.contains(epi.v_regs[1].id)
    &&& !pr.contains(epi.v_regs[2].id) && !pr.contains(epi.v_regs[3].id)
    &&& !pr.contains(epi.col_r.id)
    &&& !pr.contains(epi.st_addr_r.id) && !pr.contains(epi.lin_r.id) && !pr.contains(epi.swz_r.id)
    &&& (geo.d_halves == 2 ==> !pr.contains(epi.blk_r.id) && epi.blk_r.id != epi.lin_r.id
        && epi.blk_r.id != epi.swz_r.id && epi.blk_r.id != epi.col_r.id && epi.blk_r.id
        != epi.warp_row_r.id && epi.blk_r.id != epi.st_addr_r.id && epi.blk_r.id != epi.v_regs[0].id
        && epi.blk_r.id != epi.v_regs[1].id && epi.blk_r.id != epi.v_regs[2].id && epi.blk_r.id
        != epi.v_regs[3].id)
    &&& (geo.n_wgs == 2 ==> !pr.contains(epi.row_tmp_r.id) && epi.row_tmp_r.id != epi.src_tmp_r.id
        && epi.row_tmp_r.id != epi.warp_row_r.id)
    &&& ((geo.n_wgs == 2 || geo.d_halves == 2) ==> !pr.contains(epi.src_tmp_r.id)
        && epi.src_tmp_r.id != epi.warp_row_r.id)
    &&& (match geo.backend {
        TcBackend::Wgmma => !pr.contains(epi.warp_row_r.id),
        TcBackend::MmaSync => regs.warp_row == Some(epi.warp_row_r),
    })
    &&& epi.v_regs[0].id != epi.v_regs[1].id && epi.v_regs[0].id != epi.v_regs[2].id
    &&& epi.v_regs[0].id != epi.v_regs[3].id && epi.v_regs[1].id != epi.v_regs[2].id
    &&& epi.v_regs[1].id != epi.v_regs[3].id && epi.v_regs[2].id != epi.v_regs[3].id
    &&& epi.st_addr_r.id != epi.v_regs[0].id && epi.st_addr_r.id != epi.v_regs[1].id
    &&& epi.st_addr_r.id != epi.v_regs[2].id && epi.st_addr_r.id != epi.v_regs[3].id
    &&& epi.warp_row_r.id != epi.v_regs[0].id && epi.warp_row_r.id != epi.v_regs[1].id
    &&& epi.warp_row_r.id != epi.v_regs[2].id && epi.warp_row_r.id != epi.v_regs[3].id
    &&& epi.warp_row_r.id != epi.st_addr_r.id
    &&& epi.lin_r.id != epi.swz_r.id && epi.lin_r.id != epi.col_r.id && epi.swz_r.id != epi.col_r.id
    &&& epi.lin_r.id != epi.warp_row_r.id && epi.swz_r.id != epi.warp_row_r.id
    &&& epi.col_r.id != epi.warp_row_r.id
    &&& epi.lin_r.id != epi.v_regs[0].id && epi.lin_r.id != epi.v_regs[1].id
    &&& epi.lin_r.id != epi.v_regs[2].id && epi.lin_r.id != epi.v_regs[3].id
    &&& epi.swz_r.id != epi.v_regs[0].id && epi.swz_r.id != epi.v_regs[1].id
    &&& epi.swz_r.id != epi.v_regs[2].id && epi.swz_r.id != epi.v_regs[3].id
    &&& epi.col_r.id != epi.v_regs[0].id && epi.col_r.id != epi.v_regs[1].id
    &&& epi.col_r.id != epi.v_regs[2].id && epi.col_r.id != epi.v_regs[3].id
}

} // verus!
