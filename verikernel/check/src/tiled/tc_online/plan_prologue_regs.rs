//! Executable symbolic register retention and prologue landmark register checks.
use super::plan_disjoint::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_sym_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// Retain only persistent registers across a leader-only `if_then` block.
pub(crate) fn tc_sym_retain_exec(geo: TcGeo, regs: &TcRegs, sf: &TcSymFile) -> (out: TcSymFile)
    requires
        sf.r@.len() <= u32::MAX,
        sf.rd@.len() <= u32::MAX,
        sf.p@.len() <= u32::MAX,
    ensures
        out.view_sym() == tc_sym_retain_persist(geo, regs, sf.view_sym()),
{
    let mut r: Vec<TcSymU32> = Vec::new();
    let mut i: usize = 0;
    while i < sf.r.len()
        invariant
            i <= sf.r@.len() <= u32::MAX,
            r@.len() == i as int,
            forall|k: int|
                0 <= k < i as int ==> #[trigger] r@[k] == (if persist_r_ids(regs).contains(
                    k as u32,
                ) {
                    sf.r@[k]
                } else {
                    TcSymU32::Unknown
                }),
        decreases sf.r.len() - i,
    {
        r.push(
            if check_in_persist_r(regs, i as u32) {
                sf.r[i]
            } else {
                TcSymU32::Unknown
            },
        );
        i += 1;
    }
    let mut rd: Vec<TcSymU64> = Vec::new();
    let mut j: usize = 0;
    while j < sf.rd.len()
        invariant
            j <= sf.rd@.len() <= u32::MAX,
            rd@.len() == j as int,
            forall|k: int|
                0 <= k < j as int ==> #[trigger] rd@[k] == (if persist_rd_ids(regs).contains(
                    k as u32,
                ) {
                    sf.rd@[k]
                } else {
                    TcSymU64::Unknown
                }),
        decreases sf.rd.len() - j,
    {
        rd.push(
            if check_in_persist_rd(regs, j as u32) {
                sf.rd[j]
            } else {
                TcSymU64::Unknown
            },
        );
        j += 1;
    }
    let mut p: Vec<TcSymPred> = Vec::new();
    let mut m: usize = 0;
    while m < sf.p.len()
        invariant
            m <= sf.p@.len() <= u32::MAX,
            p@.len() == m as int,
            forall|k: int|
                0 <= k < m as int ==> #[trigger] p@[k] == (if k as u32 == regs.is_leader.id {
                    sf.p@[k]
                } else {
                    TcSymPred::Unknown
                }),
        decreases sf.p.len() - m,
    {
        p.push(
            if (m as u32) == regs.is_leader.id {
                sf.p[m]
            } else {
                TcSymPred::Unknown
            },
        );
        m += 1;
    }
    let mut f: Vec<TcSymF32> = Vec::new();
    let mut n: usize = 0;
    while n < sf.f.len()
        invariant
            n <= sf.f@.len(),
            f@.len() == n as int,
            forall|k: int| 0 <= k < n as int ==> #[trigger] f@[k] == sf.f@[k],
        decreases sf.f.len() - n,
    {
        f.push(sf.f[n]);
        n += 1;
    }
    let out = TcSymFile { r, rd, p, f };
    proof {
        reveal(tc_sym_retain_persist);
        let exp = tc_sym_retain_persist(geo, regs, sf.view_sym());
        assert(out.r@ =~= exp.r);
        assert(out.rd@ =~= exp.rd);
        assert(out.p@ =~= exp.p);
        assert(out.f@ =~= exp.f);
    }
    out
}

/// Retain persistent registers plus `desc_q` across the `init_if_pc` block.
pub(crate) fn tc_sym_retain_with_q(
    geo: TcGeo,
    regs: &TcRegs,
    desc_q: Reg64,
    sf: &TcSymFile,
) -> (out: TcSymFile)
    requires
        sf.r@.len() <= u32::MAX,
        sf.rd@.len() <= u32::MAX,
        sf.p@.len() <= u32::MAX,
        (desc_q.id as int) < sf.rd@.len(),
    ensures
        ({
            let k0 = tc_sym_retain_persist(geo, regs, sf.view_sym());
            out.view_sym() == TcSymView {
                rd: k0.rd.update(desc_q.id as int, sf.rd@[desc_q.id as int]),
                ..k0
            }
        }),
{
    let mut out = tc_sym_retain_exec(geo, regs, sf);
    proof {
        reveal(tc_sym_retain_persist);
    }
    out.rd[desc_q.id as usize] = sf.rd[desc_q.id as usize];
    out
}

pub fn sym_r_ok(sf: &TcSymFile, r: Reg32, exp: TcSymU32) -> (b: bool)
    ensures
        b ==> (r.id as int) < sf.r@.len() && sf.r@[r.id as int] == exp,
{
    (r.id as usize) < sf.r.len() && tc_sym_u32_eq(sf.r[r.id as usize], exp)
}

pub fn sym_rd_ok(sf: &TcSymFile, r: Reg64, exp: TcSymU64) -> (b: bool)
    ensures
        b ==> (r.id as int) < sf.rd@.len() && sf.rd@[r.id as int] == exp,
{
    (r.id as usize) < sf.rd.len() && tc_sym_u64_eq(sf.rd[r.id as usize], exp)
}

pub fn sym_f_ok(sf: &TcSymFile, r: RegF32, exp: TcSymF32) -> (b: bool)
    ensures
        b ==> (r.id as int) < sf.f@.len() && sf.f@[r.id as int] == exp,
{
    (r.id as usize) < sf.f.len() && tc_sym_f32_eq(sf.f[r.id as usize], exp)
}

pub fn check_sf2_load_regs(geo: TcGeo, regs: &TcRegs, pm: &TcPrologueMeta, sf: &TcSymFile) -> (ok:
    bool)
    ensures
        ok ==> {
            let v = sf.view_sym();
            &&& sym_rd_eq(v, pm.desc_q, TcSymU64::TensorMapParam { param_id: geo.q_param_id })
            &&& sym_rd_eq(v, regs.desc_k, TcSymU64::TensorMapParam { param_id: geo.k_param_id })
            &&& sym_rd_eq(v, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id })
            &&& sym_r_eq(v, regs.arena_base, TcSymU32::SmemOff { region: geo.arena_region, off: 0 })
            &&& sym_r_eq(v, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
            &&& sym_r_eq(v, regs.empty_base, TcSymU32::SmemOff { region: geo.empty_region, off: 0 })
            &&& sym_r_eq(v, regs.d0, TcSymU32::Const { val: 0 })
            &&& (geo.d_halves == 2 ==> regs.d64 is Some && sym_r_eq(
                v,
                regs.d64->Some_0,
                TcSymU32::Const { val: 64 },
            ))
            &&& sym_r_eq(v, regs.q_cta_row0, TcSymU32::QCtaRow0)
            &&& sym_r_eq(v, regs.head, TcSymU32::Head)
            &&& sym_r_eq(v, regs.batch, TcSymU32::Batch)
            &&& sym_r_eq(
                v,
                regs.kv_head,
                if geo.g_shift == 0 {
                    TcSymU32::Head
                } else {
                    TcSymU32::KvHead
                },
            )
            &&& sym_r_eq(v, regs.kv_limit, TcSymU32::KvLimit)
        },
{
    sym_rd_ok(sf, pm.desc_q, TcSymU64::TensorMapParam { param_id: geo.q_param_id }) && sym_rd_ok(
        sf,
        regs.desc_k,
        TcSymU64::TensorMapParam { param_id: geo.k_param_id },
    ) && sym_rd_ok(sf, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id })
        && sym_r_ok(sf, regs.arena_base, TcSymU32::SmemOff { region: geo.arena_region, off: 0 })
        && sym_r_ok(sf, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
        && sym_r_ok(sf, regs.empty_base, TcSymU32::SmemOff { region: geo.empty_region, off: 0 })
        && sym_r_ok(sf, regs.d0, TcSymU32::Const { val: 0 }) && (geo.d_halves != 2
        || matches!(regs.d64, Some(d) if sym_r_ok(sf, d, TcSymU32::Const { val: 64 }))) && sym_r_ok(
        sf,
        regs.q_cta_row0,
        TcSymU32::QCtaRow0,
    ) && sym_r_ok(sf, regs.head, TcSymU32::Head) && sym_r_ok(sf, regs.batch, TcSymU32::Batch)
        && sym_r_ok(
        sf,
        regs.kv_head,
        if geo.g_shift == 0 {
            TcSymU32::Head
        } else {
            TcSymU32::KvHead
        },
    ) && sym_r_ok(sf, regs.kv_limit, TcSymU32::KvLimit)
}

pub(crate) fn check_loop_entry_regs(geo: TcGeo, regs: &TcRegs, sf: &TcSymFile) -> (ok: bool)
    requires
        2 <= geo.stages <= 8,
        geo.bc <= 64,
    ensures
        ok ==> tc_loop_entry_regs_ok(geo, regs, sf.view_sym()),
{
    let pref = geo.stages - 1;
    let Some(kp_init) = pref.checked_mul(geo.bc) else {
        return false;
    };
    let base_ok = sym_r_ok(sf, regs.head, TcSymU32::Head) && sym_r_ok(
        sf,
        regs.batch,
        TcSymU32::Batch,
    ) && sym_r_ok(
        sf,
        regs.kv_head,
        if geo.g_shift == 0 {
            TcSymU32::Head
        } else {
            TcSymU32::KvHead
        },
    ) && sym_r_ok(sf, regs.q_cta_row0, TcSymU32::QCtaRow0) && sym_r_ok(
        sf,
        regs.kv_limit,
        TcSymU32::KvLimit,
    ) && sym_r_ok(
        sf,
        regs.q_wg_row0,
        if geo.n_wgs == 1 {
            TcSymU32::QCtaRow0
        } else {
            TcSymU32::QWgRow0
        },
    ) && sym_r_ok(sf, regs.arena_base, TcSymU32::SmemOff { region: geo.arena_region, off: 0 })
        && sym_r_ok(sf, regs.full_base, TcSymU32::SmemOff { region: geo.full_region, off: 0 })
        && sym_r_ok(sf, regs.empty_base, TcSymU32::SmemOff { region: geo.empty_region, off: 0 })
        && sym_r_ok(
        sf,
        regs.q_wg_smem,
        if geo.n_wgs == 1 {
            TcSymU32::SmemOff { region: geo.arena_region, off: 0 }
        } else {
            TcSymU32::QWgSmemOff { off: 0 }
        },
    ) && sym_r_ok(sf, regs.d0, TcSymU32::Const { val: 0 }) && (geo.d_halves != 2
        || matches!(regs.d64, Some(d) if sym_r_ok(sf, d, TcSymU32::Const { val: 64 }))) && sym_r_ok(
        sf,
        regs.row0_glob,
        TcSymU32::Row0Glob,
    ) && sym_r_ok(sf, regs.pair, TcSymU32::Pair) && sym_r_ok(sf, regs.lane_lo16, TcSymU32::LaneLo16)
        && sym_r_ok(sf, regs.col_lane, TcSymU32::ColLane);
    if !base_ok {
        return false;
    }
    let be_ok = match geo.backend {
        TcBackend::Wgmma => {
            matches!(regs.warp, Some(w) if sym_r_ok(sf, w, TcSymU32::Warp))
                && matches!(regs.gwarp, Some(g) if sym_r_ok(sf, g, if geo.n_wgs == 1 { TcSymU32::Warp } else { TcSymU32::Gwarp }))
                && matches!(regs.dst_row_lane, Some(r) if sym_r_ok(sf, r, TcSymU32::DstRowLane))
                && matches!(regs.dst_col_lane, Some(r) if sym_r_ok(sf, r, TcSymU32::DstColLane))
                && matches!(regs.dq0, Some(d) if sym_rd_ok(sf, d, TcSymU64::WgmmaDescQWg { off: 0 }))
                && (geo.d_halves != 2
                || matches!(regs.dq1, Some(d) if sym_rd_ok(sf, d, TcSymU64::WgmmaDescQWg { off: 8192 })))
                && matches!(regs.dvt0, Some(d) if sym_rd_ok(sf, d, TcSymU64::WgmmaDescArena { off: geo.vt_off }))
        },
        TcBackend::MmaSync => {
            matches!(regs.row1_glob, Some(r) if sym_r_ok(sf, r, TcSymU32::Row1Glob))
                && matches!(regs.warp_row, Some(r) if sym_r_ok(sf, r, TcSymU32::WarpRow))
        },
    };
    let tail_ok = be_ok && sym_rd_ok(
        sf,
        regs.desc_k,
        TcSymU64::TensorMapParam { param_id: geo.k_param_id },
    ) && sym_rd_ok(sf, regs.desc_v, TcSymU64::TensorMapParam { param_id: geo.v_param_id }) && (
    regs.is_leader.id as usize) < sf.p.len() && tc_sym_pred_eq(
        sf.p[regs.is_leader.id as usize],
        TcSymPred::IsLeader,
    ) && sym_r_ok(sf, regs.kv_j, TcSymU32::Const { val: 0 }) && sym_r_ok(
        sf,
        regs.c_slot,
        TcSymU32::Const { val: 0 },
    ) && sym_r_ok(sf, regs.c_par, TcSymU32::Const { val: 0 }) && sym_r_ok(
        sf,
        regs.p_slot,
        TcSymU32::Const { val: pref },
    ) && sym_r_ok(sf, regs.p_par, TcSymU32::Const { val: 1 }) && sym_r_ok(
        sf,
        regs.k_prod,
        TcSymU32::Const { val: kp_init },
    ) && sym_f_ok(sf, regs.m0, TcSymF32::ConstBits { bits: 0xc180_0000 }) && sym_f_ok(
        sf,
        regs.m1,
        TcSymF32::ConstBits { bits: 0xc180_0000 },
    ) && sym_f_ok(sf, regs.l0, TcSymF32::ConstBits { bits: 0 }) && sym_f_ok(
        sf,
        regs.l1,
        TcSymF32::ConstBits { bits: 0 },
    );
    if !tail_ok {
        return false;
    }
    let mut i: usize = 0;
    while i < regs.o_regs.len()
        invariant
            i <= regs.o_regs@.len(),
            forall|k: int|
                0 <= k < i as int ==> {
                    let id = (#[trigger] regs.o_regs@[k]).id as int;
                    id < sf.f@.len() && sf.f@[id] == (TcSymF32::ConstBits { bits: 0 })
                },
        decreases regs.o_regs.len() - i,
    {
        if !sym_f_ok(sf, regs.o_regs[i], TcSymF32::ConstBits { bits: 0 }) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(tc_loop_entry_regs_ok);
    }
    true
}

} // verus!
