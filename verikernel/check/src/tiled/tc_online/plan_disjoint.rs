//! Executable O(R^2) register-bank disjointness certifier (`check_regs_disjoint`)
//! proving `tc_regs_disjoint`.
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

pub fn check_in_persist_r(regs: &TcRegs, id: u32) -> (b: bool)
    ensures
        b == persist_r_ids(regs).contains(id),
{
    id == regs.head.id || id == regs.batch.id || id == regs.kv_head.id || id == regs.q_cta_row0.id
        || id == regs.kv_limit.id || id == regs.q_wg_row0.id || id == regs.arena_base.id || id
        == regs.full_base.id || id == regs.empty_base.id || id == regs.q_wg_smem.id || id
        == regs.d0.id || id == regs.row0_glob.id || id == regs.pair.id || id == regs.lane_lo16.id
        || id == regs.col_lane.id || matches!(regs.warp, Some(r) if r.id == id)
        || matches!(regs.gwarp, Some(r) if r.id == id) || matches!(regs.d64, Some(r) if r.id == id)
        || matches!(regs.row1_glob, Some(r) if r.id == id)
        || matches!(regs.dst_row_lane, Some(r) if r.id == id)
        || matches!(regs.dst_col_lane, Some(r) if r.id == id)
        || matches!(regs.warp_row, Some(r) if r.id == id)
}

fn check_in_loop_r(regs: &TcRegs, id: u32) -> (b: bool)
    ensures
        b == loop_state_r_ids(regs).contains(id),
{
    id == regs.kv_j.id || id == regs.c_slot.id || id == regs.c_par.id || id == regs.p_slot.id || id
        == regs.p_par.id || id == regs.k_prod.id
}

pub fn check_in_persist_rd(regs: &TcRegs, id: u32) -> (b: bool)
    ensures
        b == persist_rd_ids(regs).contains(id),
{
    id == regs.desc_k.id || id == regs.desc_v.id || matches!(regs.dq0, Some(r) if r.id == id)
        || matches!(regs.dq1, Some(r) if r.id == id) || matches!(regs.dvt0, Some(r) if r.id == id)
}

/// Certify `tc_regs_disjoint(p, geo, regs, lp, epi)`.
pub fn check_regs_disjoint(
    p: &KernelProgram,
    geo: &TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    epi: &TcEpiPlan,
) -> (ok: bool)
    ensures
        ok ==> tc_regs_disjoint(p, geo, regs, lp, epi),
{
    let ls_ok = !check_in_persist_r(regs, regs.kv_j.id) && !check_in_persist_r(regs, regs.c_slot.id)
        && !check_in_persist_r(regs, regs.c_par.id) && !check_in_persist_r(regs, regs.p_slot.id)
        && !check_in_persist_r(regs, regs.p_par.id) && !check_in_persist_r(regs, regs.k_prod.id)
        && regs.kv_j.id != regs.c_slot.id && regs.kv_j.id != regs.c_par.id && regs.kv_j.id
        != regs.p_slot.id && regs.kv_j.id != regs.p_par.id && regs.kv_j.id != regs.k_prod.id
        && regs.c_slot.id != regs.c_par.id && regs.c_slot.id != regs.p_slot.id && regs.c_slot.id
        != regs.p_par.id && regs.c_slot.id != regs.k_prod.id && regs.c_par.id != regs.p_slot.id
        && regs.c_par.id != regs.p_par.id && regs.c_par.id != regs.k_prod.id && regs.p_slot.id
        != regs.p_par.id && regs.p_slot.id != regs.k_prod.id && regs.p_par.id != regs.k_prod.id;
    let o_exp: usize = if geo.feat_dim == 64 {
        32
    } else {
        64
    };
    let s_exp: usize = if matches!(geo.backend, TcBackend::Wgmma) {
        32
    } else {
        16
    };
    if !ls_ok || lp.lsc.len() != 16 || regs.o_regs.len() != o_exp || lp.s_regs.len() != s_exp {
        return false;
    }
    let mut i: usize = 0;
    while i < 16
        invariant
            i <= 16,
            lp.lsc@.len() == 16,
            forall|k: int|
                0 <= k < i as int ==> {
                    let id = (#[trigger] lp.lsc@[k]).id;
                    id < p.reg_r_count && !persist_r_ids(regs).contains(id) && !loop_state_r_ids(
                        regs,
                    ).contains(id)
                },
            forall|a: int, b: int|
                0 <= a < b < i as int ==> (#[trigger] lp.lsc@[a]).id != (#[trigger] lp.lsc@[b]).id,
        decreases 16 - i,
    {
        let id = lp.lsc[i].id;
        if id >= p.reg_r_count || check_in_persist_r(regs, id) || check_in_loop_r(regs, id) {
            return false;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < 16,
                lp.lsc@.len() == 16,
                id == lp.lsc@[i as int].id,
                forall|a: int|
                    0 <= a < j as int ==> (#[trigger] lp.lsc@[a]).id != lp.lsc@[i as int].id,
            decreases i - j,
        {
            if lp.lsc[j].id == id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    let f_ok = regs.m0.id != regs.m1.id && regs.m0.id != regs.l0.id && regs.m0.id != regs.l1.id
        && regs.m1.id != regs.l0.id && regs.m1.id != regs.l1.id && regs.l0.id != regs.l1.id
        && lp.f_sc[0].id < p.reg_f_count && lp.f_sc[1].id < p.reg_f_count && lp.f_sc[2].id
        < p.reg_f_count && lp.f_sc[3].id < p.reg_f_count && lp.f_sc[0].id != lp.f_sc[1].id
        && lp.f_sc[0].id != lp.f_sc[2].id && lp.f_sc[0].id != lp.f_sc[3].id && lp.f_sc[1].id
        != lp.f_sc[2].id && lp.f_sc[1].id != lp.f_sc[3].id && lp.f_sc[2].id != lp.f_sc[3].id
        && lp.f_sc[0].id != regs.m0.id && lp.f_sc[0].id != regs.m1.id && lp.f_sc[0].id != regs.l0.id
        && lp.f_sc[0].id != regs.l1.id && lp.f_sc[1].id != regs.m0.id && lp.f_sc[1].id != regs.m1.id
        && lp.f_sc[1].id != regs.l0.id && lp.f_sc[1].id != regs.l1.id && lp.f_sc[2].id != regs.m0.id
        && lp.f_sc[2].id != regs.m1.id && lp.f_sc[2].id != regs.l0.id && lp.f_sc[2].id != regs.l1.id
        && lp.f_sc[3].id != regs.m0.id && lp.f_sc[3].id != regs.m1.id && lp.f_sc[3].id != regs.l0.id
        && lp.f_sc[3].id != regs.l1.id;
    if !f_ok {
        return false;
    }
    let mut oi: usize = 0;
    while oi < regs.o_regs.len()
        invariant
            oi <= regs.o_regs@.len(),
            forall|k: int|
                0 <= k < oi as int ==> {
                    let id = (#[trigger] regs.o_regs@[k]).id;
                    &&& id < p.reg_f_count
                    &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
                    &&& id != lp.f_sc[0].id && id != lp.f_sc[1].id && id != lp.f_sc[2].id && id
                        != lp.f_sc[3].id
                    &&& id != epi.inv0_r.id && id != epi.inv1_r.id
                },
            forall|a: int, b: int|
                0 <= a < b < oi as int ==> (#[trigger] regs.o_regs@[a]).id != (
                #[trigger] regs.o_regs@[b]).id,
        decreases regs.o_regs.len() - oi,
    {
        let id = regs.o_regs[oi].id;
        if id >= p.reg_f_count || id == regs.m0.id || id == regs.m1.id || id == regs.l0.id || id
            == regs.l1.id || id == lp.f_sc[0].id || id == lp.f_sc[1].id || id == lp.f_sc[2].id || id
            == lp.f_sc[3].id || id == epi.inv0_r.id || id == epi.inv1_r.id {
            return false;
        }
        let mut oj: usize = 0;
        while oj < oi
            invariant
                oj <= oi < regs.o_regs@.len(),
                id == regs.o_regs@[oi as int].id,
                forall|a: int|
                    0 <= a < oj as int ==> (#[trigger] regs.o_regs@[a]).id
                        != regs.o_regs@[oi as int].id,
            decreases oi - oj,
        {
            if regs.o_regs[oj].id == id {
                return false;
            }
            oj += 1;
        }
        oi += 1;
    }
    let mut si: usize = 0;
    while si < lp.s_regs.len()
        invariant
            si <= lp.s_regs@.len(),
            forall|k: int|
                0 <= k < si as int ==> {
                    let id = (#[trigger] lp.s_regs@[k]).id;
                    &&& id < p.reg_f_count
                    &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
                    &&& id != lp.f_sc[0].id && id != lp.f_sc[1].id && id != lp.f_sc[2].id && id
                        != lp.f_sc[3].id
                    &&& (forall|m: int|
                        0 <= m < regs.o_regs@.len() ==> id != (#[trigger] regs.o_regs@[m]).id)
                },
            forall|a: int, b: int|
                0 <= a < b < si as int ==> (#[trigger] lp.s_regs@[a]).id != (
                #[trigger] lp.s_regs@[b]).id,
        decreases lp.s_regs.len() - si,
    {
        let id = lp.s_regs[si].id;
        if id >= p.reg_f_count || id == regs.m0.id || id == regs.m1.id || id == regs.l0.id || id
            == regs.l1.id || id == lp.f_sc[0].id || id == lp.f_sc[1].id || id == lp.f_sc[2].id || id
            == lp.f_sc[3].id {
            return false;
        }
        let mut ok_o: usize = 0;
        while ok_o < regs.o_regs.len()
            invariant
                ok_o <= regs.o_regs@.len(),
                forall|m: int| 0 <= m < ok_o as int ==> id != (#[trigger] regs.o_regs@[m]).id,
            decreases regs.o_regs.len() - ok_o,
        {
            if regs.o_regs[ok_o].id == id {
                return false;
            }
            ok_o += 1;
        }
        let mut sj: usize = 0;
        while sj < si
            invariant
                sj <= si < lp.s_regs@.len(),
                id == lp.s_regs@[si as int].id,
                forall|a: int|
                    0 <= a < sj as int ==> (#[trigger] lp.s_regs@[a]).id
                        != lp.s_regs@[si as int].id,
            decreases si - sj,
        {
            if lp.s_regs[sj].id == id {
                return false;
            }
            sj += 1;
        }
        si += 1;
    }
    let tail_ok = regs.is_leader.id != lp.cond_pred.id && regs.is_leader.id != lp.loop_p.id
        && lp.cond_pred.id != lp.loop_p.id && match lp.is_diag_p {
        Some(dp) => dp.id != regs.is_leader.id && dp.id != lp.cond_pred.id && dp.id != lp.loop_p.id,
        None => true,
    } && match lp.dk0 {
        Some(r) => !check_in_persist_rd(regs, r.id),
        None => true,
    } && match lp.dk1 {
        Some(r) => !check_in_persist_rd(regs, r.id) && !matches!(lp.dk0, Some(x) if x.id == r.id),
        None => true,
    } && match lp.da_s {
        Some(r) => !check_in_persist_rd(regs, r.id) && !matches!(lp.dk0, Some(x) if x.id == r.id)
            && !matches!(lp.dk1, Some(x) if x.id == r.id),
        None => true,
    } && match lp.db_s {
        Some(r) => !check_in_persist_rd(regs, r.id) && !matches!(lp.dk0, Some(x) if x.id == r.id)
            && !matches!(lp.dk1, Some(x) if x.id == r.id)
            && !matches!(lp.da_s, Some(x) if x.id == r.id),
        None => true,
    } && epi.inv0_r.id != epi.inv1_r.id && epi.inv0_r.id != regs.l0.id && epi.inv0_r.id
        != regs.l1.id && epi.inv1_r.id != regs.l0.id && epi.inv1_r.id != regs.l1.id
        && epi.desc_o_r.id < p.reg_rd_count && !check_in_persist_rd(regs, epi.desc_o_r.id)
        && !check_in_persist_r(regs, epi.v_regs[0].id) && !check_in_persist_r(
        regs,
        epi.v_regs[1].id,
    ) && !check_in_persist_r(regs, epi.v_regs[2].id) && !check_in_persist_r(regs, epi.v_regs[3].id)
        && !check_in_persist_r(regs, epi.col_r.id) && !check_in_persist_r(regs, epi.st_addr_r.id)
        && !check_in_persist_r(regs, epi.lin_r.id) && !check_in_persist_r(regs, epi.swz_r.id) && (
    geo.d_halves != 2 || (!check_in_persist_r(regs, epi.blk_r.id) && epi.blk_r.id != epi.lin_r.id
        && epi.blk_r.id != epi.swz_r.id && epi.blk_r.id != epi.col_r.id && epi.blk_r.id
        != epi.warp_row_r.id && epi.blk_r.id != epi.st_addr_r.id && epi.blk_r.id != epi.v_regs[0].id
        && epi.blk_r.id != epi.v_regs[1].id && epi.blk_r.id != epi.v_regs[2].id && epi.blk_r.id
        != epi.v_regs[3].id)) && (geo.n_wgs != 2 || (!check_in_persist_r(regs, epi.row_tmp_r.id)
        && epi.row_tmp_r.id != epi.src_tmp_r.id && epi.row_tmp_r.id != epi.warp_row_r.id)) && ((
    geo.n_wgs != 2 && geo.d_halves != 2) || (!check_in_persist_r(regs, epi.src_tmp_r.id)
        && epi.src_tmp_r.id != epi.warp_row_r.id)) && match geo.backend {
        TcBackend::Wgmma => !check_in_persist_r(regs, epi.warp_row_r.id),
        TcBackend::MmaSync => matches!(regs.warp_row, Some(w) if w.id == epi.warp_row_r.id),
    } && epi.v_regs[0].id != epi.v_regs[1].id && epi.v_regs[0].id != epi.v_regs[2].id
        && epi.v_regs[0].id != epi.v_regs[3].id && epi.v_regs[1].id != epi.v_regs[2].id
        && epi.v_regs[1].id != epi.v_regs[3].id && epi.v_regs[2].id != epi.v_regs[3].id
        && epi.st_addr_r.id != epi.v_regs[0].id && epi.st_addr_r.id != epi.v_regs[1].id
        && epi.st_addr_r.id != epi.v_regs[2].id && epi.st_addr_r.id != epi.v_regs[3].id
        && epi.warp_row_r.id != epi.v_regs[0].id && epi.warp_row_r.id != epi.v_regs[1].id
        && epi.warp_row_r.id != epi.v_regs[2].id && epi.warp_row_r.id != epi.v_regs[3].id
        && epi.warp_row_r.id != epi.st_addr_r.id && epi.lin_r.id != epi.swz_r.id && epi.lin_r.id
        != epi.col_r.id && epi.swz_r.id != epi.col_r.id && epi.lin_r.id != epi.warp_row_r.id
        && epi.swz_r.id != epi.warp_row_r.id && epi.col_r.id != epi.warp_row_r.id && epi.lin_r.id
        != epi.v_regs[0].id && epi.lin_r.id != epi.v_regs[1].id && epi.lin_r.id != epi.v_regs[2].id
        && epi.lin_r.id != epi.v_regs[3].id && epi.swz_r.id != epi.v_regs[0].id && epi.swz_r.id
        != epi.v_regs[1].id && epi.swz_r.id != epi.v_regs[2].id && epi.swz_r.id != epi.v_regs[3].id
        && epi.col_r.id != epi.v_regs[0].id && epi.col_r.id != epi.v_regs[1].id && epi.col_r.id
        != epi.v_regs[2].id && epi.col_r.id != epi.v_regs[3].id;
    if !tail_ok {
        return false;
    }
    proof {
        reveal(tc_regs_disjoint);
        assert(persist_r_ids(regs).disjoint(loop_state_r_ids(regs)));
    }
    true
}

/// Certify prologue temporary register disjointness against persistent registers.
pub fn check_prologue_disjoint(
    p: &KernelProgram,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
) -> (ok: bool)
    ensures
        ok ==> {
            let pr = persist_r_ids(regs);
            &&& !pr.contains(pm.init_addr_r.id) && pm.init_addr_r.id < p.reg_r_count
            &&& (geo.n_wgs == 2 ==> !pr.contains(pm.q_row_r.id) && pm.q_row_r.id < p.reg_r_count
                && pm.q_row_r.id != pm.q_dst_r.id)
            &&& ((geo.n_wgs == 2 || geo.d_halves == 2) ==> !pr.contains(pm.q_dst_r.id)
                && pm.q_dst_r.id < p.reg_r_count)
            &&& !pr.contains(pm.kv_ring_p_r.id) && !pr.contains(pm.pref_j_r.id) && !pr.contains(
                pm.pref_s_r.id,
            )
            &&& !pr.contains(pm.pref_f_r.id) && !pr.contains(pm.pref_e_r.id) && !pr.contains(
                pm.pref_v_r.id,
            )
            &&& pm.kv_ring_p_r.id < p.reg_r_count && pm.pref_j_r.id < p.reg_r_count
                && pm.pref_s_r.id < p.reg_r_count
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
        },
{
    !check_in_persist_r(regs, pm.init_addr_r.id) && pm.init_addr_r.id < p.reg_r_count && (geo.n_wgs
        != 2 || (!check_in_persist_r(regs, pm.q_row_r.id) && pm.q_row_r.id < p.reg_r_count
        && pm.q_row_r.id != pm.q_dst_r.id)) && ((geo.n_wgs != 2 && geo.d_halves != 2) || (
    !check_in_persist_r(regs, pm.q_dst_r.id) && pm.q_dst_r.id < p.reg_r_count))
        && !check_in_persist_r(regs, pm.kv_ring_p_r.id) && !check_in_persist_r(regs, pm.pref_j_r.id)
        && !check_in_persist_r(regs, pm.pref_s_r.id) && !check_in_persist_r(regs, pm.pref_f_r.id)
        && !check_in_persist_r(regs, pm.pref_e_r.id) && !check_in_persist_r(regs, pm.pref_v_r.id)
        && pm.kv_ring_p_r.id < p.reg_r_count && pm.pref_j_r.id < p.reg_r_count && pm.pref_s_r.id
        < p.reg_r_count && pm.pref_f_r.id < p.reg_r_count && pm.pref_e_r.id < p.reg_r_count
        && pm.pref_v_r.id < p.reg_r_count && pm.kv_ring_p_r.id != pm.pref_j_r.id
        && pm.kv_ring_p_r.id != pm.pref_s_r.id && pm.kv_ring_p_r.id != pm.pref_f_r.id
        && pm.kv_ring_p_r.id != pm.pref_e_r.id && pm.kv_ring_p_r.id != pm.pref_v_r.id
        && pm.pref_j_r.id != pm.pref_s_r.id && pm.pref_j_r.id != pm.pref_f_r.id && pm.pref_j_r.id
        != pm.pref_e_r.id && pm.pref_j_r.id != pm.pref_v_r.id && pm.pref_f_r.id != pm.pref_e_r.id
        && pm.pref_f_r.id != pm.pref_v_r.id && (geo.stages < 3 || (!check_in_persist_r(
        regs,
        pm.pref_k_r.id,
    ) && pm.pref_k_r.id < p.reg_r_count && pm.pref_k_r.id != pm.kv_ring_p_r.id && pm.pref_k_r.id
        != pm.pref_j_r.id && pm.pref_k_r.id != pm.pref_f_r.id && pm.pref_k_r.id != pm.pref_v_r.id))
        && (geo.d_halves != 2 || (!check_in_persist_r(regs, pm.pref_h1_r.id) && pm.pref_h1_r.id
        < p.reg_r_count && pm.pref_h1_r.id != pm.kv_ring_p_r.id && pm.pref_h1_r.id != pm.pref_j_r.id
        && pm.pref_h1_r.id != pm.pref_f_r.id && pm.pref_h1_r.id != pm.pref_v_r.id && (geo.stages < 3
        || pm.pref_h1_r.id != pm.pref_k_r.id))) && pm.top_p.id != regs.is_leader.id && pm.top_p.id
        < p.reg_p_count
}

} // verus!
