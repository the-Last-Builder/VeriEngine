//! Per-slot prologue TMA extractor (`pf_extract_one_pro_slot`) and opaque
//! prologue slot/pure predicates (`pf_pro_slot_ok`, `pf_pro_pure_except`).
use super::prefetch_extract_tma::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Opaque single prologue-slot validity predicate to keep loops crisp in Z3.
#[verifier::opaque]
pub open spec fn pf_pro_slot_ok(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    ps: PfProSlot,
    s: int,
    pro_br_pc: usize,
    pro_join_pc: usize,
    next_after_e: PfSymFile,
) -> bool {
    &&& ps.slot == s as u32
    &&& pro_br_pc < ps.a_pc < ps.b_pc < ps.expect_pc < pro_join_pc
    &&& (lines[ps.a_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == lay.a_map_id && desc_rd == ps.a_desc && dst_smem == ps.a_dst && coords@ == seq![
        ps.a_c0,
        ps.a_c1,
    ] && mbar == ps.mbar)
    &&& (lines[ps.b_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == lay.b_map_id && desc_rd == ps.b_desc && dst_smem == ps.b_dst && coords@ == seq![
        ps.b_c0,
        ps.b_c1,
    ] && mbar == ps.mbar)
    &&& lines[ps.expect_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: ps.mbar, tx_bytes: lay.tx_bytes },
    })
    &&& (ps.a_desc.id as int) < sa[ps.a_pc as int].rd@.len()
    &&& sa[ps.a_pc as int].rd@[ps.a_desc.id as int] == (PfSymU64::TmaDesc {
        param_id: lay.a_param_id,
        map_id: lay.a_map_id,
    })
    &&& (ps.a_dst.id as int) < sa[ps.a_pc as int].r@.len()
    &&& sa[ps.a_pc as int].r@[ps.a_dst.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: 0,
        stride: 0,
        off: (s * (lay.slot_stride as int)) as u32,
    })
    &&& (ps.a_c0.id as int) < sa[ps.a_pc as int].r@.len()
    &&& sa[ps.a_pc as int].r@[ps.a_c0.id as int] == PfSymU32::Const((s * 64) as u32)
    &&& (ps.a_c1.id as int) < sa[ps.a_pc as int].r@.len()
    &&& sa[ps.a_pc as int].r@[ps.a_c1.id as int] == PfSymU32::MBase(lay.tile_m)
    &&& pf_mbar_matches(sa[ps.a_pc as int], ps.mbar, lay.full_region, 0, 0, (s * 8) as u32)
    &&& (ps.b_desc.id as int) < sa[ps.b_pc as int].rd@.len()
    &&& sa[ps.b_pc as int].rd@[ps.b_desc.id as int] == (PfSymU64::TmaDesc {
        param_id: lay.b_param_id,
        map_id: lay.b_map_id,
    })
    &&& (ps.b_dst.id as int) < sa[ps.b_pc as int].r@.len()
    &&& sa[ps.b_pc as int].r@[ps.b_dst.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: 0,
        stride: 0,
        off: (s * (lay.slot_stride as int) + (lay.b_off as int)) as u32,
    })
    &&& (ps.b_c0.id as int) < sa[ps.b_pc as int].r@.len()
    &&& sa[ps.b_pc as int].r@[ps.b_c0.id as int] == PfSymU32::Const((s * 64) as u32)
    &&& (ps.b_c1.id as int) < sa[ps.b_pc as int].r@.len()
    &&& sa[ps.b_pc as int].r@[ps.b_c1.id as int] == (PfSymU32::NBasePlus {
        tile_n: lay.tile_n,
        off: 0,
    })
    &&& pf_mbar_matches(sa[ps.b_pc as int], ps.mbar, lay.full_region, 0, 0, (s * 8) as u32)
    &&& pf_mbar_matches(sa[ps.expect_pc as int], ps.mbar, lay.full_region, 0, 0, (s * 8) as u32)
    &&& pf_sym_subsumes(sa[ps.a_pc as int], sa[ps.a_pc as int + 1])
    &&& pf_sym_subsumes(sa[ps.b_pc as int], sa[ps.b_pc as int + 1])
    &&& pf_sym_subsumes(sa[ps.expect_pc as int], next_after_e)
}

/// Symbolic tables before and after extending the leader's prologue.
pub ghost struct PfProTrace {
    pub lines: Seq<FlatPtxLine>,
    pub before: Seq<PfSymFile>,
    pub after: Seq<PfSymFile>,
    pub br_pc: usize,
}

pub proof fn lemma_pro_slot_ok_extend(
    lay: PrefetchLayout,
    trace: PfProTrace,
    ps: PfProSlot,
    s: int,
    pro_join_pc: usize,
    next_after_e: PfSymFile,
)
    requires
        ps.expect_pc < trace.before.len() <= trace.after.len(),
        forall|k: int| 0 <= k < trace.before.len() ==> trace.after[k] == trace.before[k],
        pf_pro_slot_ok(
            lay,
            trace.lines,
            trace.before,
            ps,
            s,
            trace.br_pc,
            pro_join_pc,
            next_after_e,
        ),
    ensures
        pf_pro_slot_ok(
            lay,
            trace.lines,
            trace.after,
            ps,
            s,
            trace.br_pc,
            pro_join_pc,
            next_after_e,
        ),
{
    reveal(pf_pro_slot_ok);
}

#[verifier::opaque]
pub open spec fn pf_pro_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    slots: Seq<PfProSlot>,
    lo: int,
    hi: int,
) -> bool {
    forall|q: int|
        lo < q < hi && !(exists|si: int|
            0 <= si < slots.len() && (slots[si].a_pc == q || slots[si].b_pc == q
                || slots[si].expect_pc == q)) ==> pf_pure_line_ok(
            l,
            env,
            lines[q],
            sa[q],
            sa[q + 1],
        )
}

pub proof fn lemma_pro_pure_extend(
    l: &CoreLaunch,
    env: PfSymEnv,
    trace: PfProTrace,
    slots: Seq<PfProSlot>,
    pc: int,
    ps: PfProSlot,
)
    requires
        trace.br_pc < pc <= ps.a_pc < ps.b_pc < ps.expect_pc,
        trace.before.len() == pc && trace.after.len() == ps.expect_pc + 1,
        forall|k: int| 0 <= k < pc ==> trace.after[k] == trace.before[k],
        slots.len() == 0 ==> pc == trace.br_pc as int + 1,
        slots.len() > 0 ==> slots[slots.len() as int - 1].expect_pc == pc - 1,
        forall|si: int| 0 <= si < slots.len() ==> slots[si].expect_pc < pc,
        pf_pro_pure_except(l, env, trace.lines, trace.before, slots, trace.br_pc as int, pc),
        forall|q: int|
            pc <= q <= ps.expect_pc && q != ps.a_pc && q != ps.b_pc && q != ps.expect_pc
                ==> pf_pure_line_ok(l, env, trace.lines[q], trace.after[q], trace.after[q + 1]),
    ensures
        pf_pro_pure_except(
            l,
            env,
            trace.lines,
            trace.after,
            slots.push(ps),
            trace.br_pc as int,
            ps.expect_pc + 1,
        ),
{
    reveal(pf_pro_pure_except);
    let slots2 = slots.push(ps);
    assert forall|q: int|
        trace.br_pc < q < ps.expect_pc + 1 && !(exists|si: int|
            0 <= si < slots2.len() && (slots2[si].a_pc == q || slots2[si].b_pc == q
                || slots2[si].expect_pc == q)) implies pf_pure_line_ok(
        l,
        env,
        trace.lines[q],
        trace.after[q],
        trace.after[q + 1],
    ) by {
        if q < pc {
            assert(q < pc - 1) by {
                if q == pc - 1 && slots.len() > 0 {
                    assert(slots2[slots.len() as int - 1] == slots[slots.len() as int - 1]);
                }
            }
            assert(!(exists|si: int|
                0 <= si < slots.len() && (slots[si].a_pc == q || slots[si].b_pc == q
                    || slots[si].expect_pc == q))) by {
                if exists|si: int|
                    0 <= si < slots.len() && (slots[si].a_pc == q || slots[si].b_pc == q
                        || slots[si].expect_pc == q) {
                    let si = choose|si: int|
                        0 <= si < slots.len() && (slots[si].a_pc == q || slots[si].b_pc == q
                            || slots[si].expect_pc == q);
                    assert(slots2[si] == slots[si]);
                }
            }
            assert(trace.after[q] == trace.before[q]);
            assert(trace.after[q + 1] == trace.before[q + 1]);
        } else {
            assert(q != ps.a_pc && q != ps.b_pc && q != ps.expect_pc) by {
                if q == ps.a_pc || q == ps.b_pc || q == ps.expect_pc {
                    assert(slots2[slots.len() as int] == ps);
                }
            }
        }
    }
}

/// Extract one prologue slot `(tma_load_a, tma_load_b, expect_tx)` starting at `pc`.
pub(super) fn pf_extract_one_pro_slot(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    s: usize,
    pro_br_pc: usize,
    pc: usize,
    pro_join_pc: usize,
) -> (out: Option<(PfProSlot, PfSymFile)>)
    requires
        pro_br_pc < pc < pro_join_pc < lines@.len(),
        old(sym_at)@.len() == pc,
        pf_sym_dims_ok(cur_in, p),
        s < lay.stages - 1 && 2 <= lay.stages <= 16,
        (lay.stages as int) * (lay.slot_stride as int) <= 1048576,
        lay.b_off < lay.slot_stride,
    ensures
        out is Some ==> {
            let (ps, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& pc <= ps.a_pc < ps.b_pc < ps.expect_pc < pro_join_pc
            &&& sa.len() == ps.expect_pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| pc <= k <= ps.expect_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[pc as int] == cur_in
            &&& pf_pro_slot_ok(*lay, lines@, sa, ps, s as int, pro_br_pc, pro_join_pc, cur_out)
            &&& (forall|q: int|
                pc <= q <= ps.expect_pc && q != ps.a_pc && q != ps.b_pc && q != ps.expect_pc
                    ==> pf_pure_line_ok(l, *env, lines@[q], sa[q], sa[q + 1]))
        },
{
    let s32 = s as u32;
    let a_off64 = pf_mul_u64(s32, lay.slot_stride);
    proof {
        assert((s32 as int) * (lay.slot_stride as int) + (lay.b_off as int) < (lay.stages as int)
            * (lay.slot_stride as int)) by (nonlinear_arith)
            requires
                0 <= s32 < lay.stages - 1,
                0 <= lay.b_off < lay.slot_stride,
        ;
    }
    let a_off = a_off64 as u32;
    let b_off = a_off + lay.b_off;
    let (a_pc, a_mid, a_desc, a_dst, a_c0, a_c1, mbar, cur_a) = pf_step_until_tma_load(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_in,
        pc,
        pro_join_pc,
    )?;
    if a_mid != lay.a_map_id || (a_desc.id as usize) >= cur_a.rd.len() || (a_dst.id as usize)
        >= cur_a.r.len() || (a_c0.id as usize) >= cur_a.r.len() || (a_c1.id as usize)
        >= cur_a.r.len() || !eq_pf_u64(
        cur_a.rd[a_desc.id as usize],
        PfSymU64::TmaDesc { param_id: lay.a_param_id, map_id: lay.a_map_id },
    ) || !eq_pf_u32(
        cur_a.r[a_dst.id as usize],
        PfSymU32::SmemAddr { region: lay.arena_region, slot_kind: 0, stride: 0, off: a_off },
    ) || !eq_pf_u32(cur_a.r[a_c0.id as usize], PfSymU32::Const(s32 * 64)) || !eq_pf_u32(
        cur_a.r[a_c1.id as usize],
        PfSymU32::MBase(lay.tile_m),
    ) || !pf_check_mbar(&cur_a, mbar, lay.full_region, 0, 0, s32 * 8) || a_pc + 1 >= pro_join_pc {
        return None;
    }
    let after_a = cur_a.clone_file();
    sym_at.push(cur_a);
    let (b_pc, b_mid, b_desc, b_dst, b_c0, b_c1, mbar_b, cur_b) = pf_step_until_tma_load(
        p,
        l,
        env,
        lines,
        sym_at,
        after_a,
        a_pc + 1,
        pro_join_pc,
    )?;
    if b_mid != lay.b_map_id || !eq_mbar_target(mbar_b, mbar) || (b_desc.id as usize)
        >= cur_b.rd.len() || (b_dst.id as usize) >= cur_b.r.len() || (b_c0.id as usize)
        >= cur_b.r.len() || (b_c1.id as usize) >= cur_b.r.len() || !eq_pf_u64(
        cur_b.rd[b_desc.id as usize],
        PfSymU64::TmaDesc { param_id: lay.b_param_id, map_id: lay.b_map_id },
    ) || !eq_pf_u32(
        cur_b.r[b_dst.id as usize],
        PfSymU32::SmemAddr { region: lay.arena_region, slot_kind: 0, stride: 0, off: b_off },
    ) || !eq_pf_u32(cur_b.r[b_c0.id as usize], PfSymU32::Const(s32 * 64)) || !eq_pf_u32(
        cur_b.r[b_c1.id as usize],
        PfSymU32::NBasePlus { tile_n: lay.tile_n, off: 0 },
    ) || !pf_check_mbar(&cur_b, mbar, lay.full_region, 0, 0, s32 * 8) || b_pc + 1 >= pro_join_pc {
        return None;
    }
    let after_b = cur_b.clone_file();
    sym_at.push(cur_b);
    let (expect_pc, e_tgt, e_tx, cur_e) = pf_step_until_expect_tx(
        p,
        l,
        env,
        lines,
        sym_at,
        after_b,
        b_pc + 1,
        pro_join_pc,
    )?;
    if !eq_mbar_target(e_tgt, mbar) || e_tx != lay.tx_bytes || !pf_check_mbar(
        &cur_e,
        mbar,
        lay.full_region,
        0,
        0,
        s32 * 8,
    ) {
        return None;
    }
    let after_e = cur_e.clone_file();
    sym_at.push(cur_e);
    let ps = PfProSlot {
        slot: s32,
        a_pc,
        b_pc,
        expect_pc,
        a_dst,
        b_dst,
        a_desc,
        b_desc,
        a_c0,
        a_c1,
        b_c0,
        b_c1,
        mbar,
    };
    proof {
        reveal(pf_pro_slot_ok);
    }
    Some((ps, after_e))
}

} // verus!
