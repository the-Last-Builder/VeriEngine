//! Decode the identical load and transaction sequence in the prologue and main loop.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_tma::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_step_ring_control::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// A load reads a descriptor and three integer registers. The symbolic tag
/// checks in the plan use these indices, so keep their bounds at the step boundary.
pub open spec fn pf_load_regs_ok(p: &KernelProgram, line: FlatPtxLine) -> bool {
    match line {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, .. },
        } => desc_rd.id < p.reg_rd_count && dst_smem.id < p.reg_r_count
            && verikernel_model::machine::spec_r_slice_ok(coords@, p),
        _ => true,
    }
}

pub(super) open spec fn pf_issue_pc(plan: &PrefetchPlan, pc: nat, slot: Option<int>) -> bool {
    match slot {
        Some(i) => 0 <= i < plan.pro_slots@.len() && {
            let ps = plan.pro_slots@[i];
            pc == ps.a_pc || pc == ps.b_pc || pc == ps.expect_pc
        },
        None => pc == plan.prod.a_pc || pc == plan.prod.b_pc || pc == plan.prod.expect_pc,
    }
}

/// Use the same slot record for the static prologue and the dynamic producer.
pub(super) open spec fn pf_issue_slot(
    plan: &PrefetchPlan,
    slot: Option<int>,
    si: nat,
) -> PfProSlot {
    let pr = plan.prod;
    match slot {
        Some(i) => plan.pro_slots@[i],
        None => PfProSlot {
            slot: si as u32,
            a_pc: pr.a_pc,
            b_pc: pr.b_pc,
            expect_pc: pr.expect_pc,
            a_dst: pr.a_dst,
            b_dst: pr.b_dst,
            a_desc: pr.a_desc,
            b_desc: pr.b_desc,
            a_c0: pr.a_c0,
            a_c1: pr.a_c1,
            b_c0: pr.b_c0,
            b_c1: pr.b_c1,
            mbar: pr.full_target,
        },
    }
}

pub(super) open spec fn pf_load_site(
    lay: PrefetchLayout,
    ps: PfProSlot,
    si: nat,
    is_b: bool,
) -> PfTmaIssueSite {
    PfTmaIssueSite {
        si,
        is_b,
        map_id: if is_b {
            lay.b_map_id
        } else {
            lay.a_map_id
        },
        desc_rd: if is_b {
            ps.b_desc
        } else {
            ps.a_desc
        },
        dst_smem: if is_b {
            ps.b_dst
        } else {
            ps.a_dst
        },
        coord_k: if is_b {
            ps.b_c0
        } else {
            ps.a_c0
        },
        coord_mn: if is_b {
            ps.b_c1
        } else {
            ps.a_c1
        },
        mbar: ps.mbar,
    }
}

/// The producer advances to the next tile exactly on the transaction arrival.
pub(super) proof fn lemma_pf_issue_index(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    slot: Option<int>,
)
    requires
        pf_ring_input(se, p, plan, g, pre, 0),
        pf_issue_pc(plan, pre.threads[0].pc, slot),
    ensures
        ({
            let pc = pre.threads[0].pc;
            let k = pf_prod_k_next(plan, g, pre);
            let stages = se.rc.lay.stages as nat;
            let ps = pf_issue_slot(plan, slot, k % stages);
            &&& k < pf_num_iters(se.rc.lay)
            &&& ps.a_pc < ps.b_pc < ps.expect_pc
            &&& pc < plan.wait_full_lbl_pc
            &&& pc == ps.a_pc || pc == ps.b_pc || pc == ps.expect_pc
            &&& match slot {
                Some(i) => {
                    &&& k == i && k % stages == k && k / stages == 0
                    &&& plan.pro_br_pc < ps.a_pc && ps.expect_pc < plan.pro_join_pc
                    &&& pf_pro_done_before(plan.pro_slots@, pc + 1) == k + if pc == ps.expect_pc {
                        1nat
                    } else {
                        0nat
                    }
                    &&& (i + 1 < plan.pro_slots@.len() ==> ps.expect_pc < plan.pro_slots@[i
                        + 1].a_pc < plan.pro_slots@[i + 1].b_pc < plan.pro_slots@[i + 1].expect_pc)
                    &&& plan.pro_slots@.len() == stages - 1
                },
                None => k == g.th_iter[0] + (stages - 1) as nat,
            }
        }),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, g, pre, 0);
    let pc = pre.threads[0].pc;
    if let Some(i) = slot {
        let stgs = se.rc.lay.stages as nat;
        let slots = plan.pro_slots@;
        assert(slots.len() == stgs - 1 && forall|j: int|
            0 <= j < slots.len() ==> plan.pro_br_pc < (#[trigger] slots[j]).a_pc < slots[j].b_pc
                < slots[j].expect_pc < plan.pro_join_pc && (j > 0 ==> slots[j - 1].expect_pc
                < slots[j].a_pc)) by {
            reveal(pf_pro_valid);
        }
        lemma_pf_pro_done_exact(slots, pc, i);
        lemma_fundamental_div_mod_converse(i, stgs as int, 0, i);
        if i + 1 < slots.len() {
            assert(slots[i].expect_pc < slots[i + 1].a_pc);
        }
    }
}

spec fn pf_load_tags(lay: PrefetchLayout, sym: PfSymFile, site: PfTmaIssueSite, pro: bool) -> bool {
    let b = site.is_b;
    let bias = if b {
        lay.b_off
    } else {
        0u32
    };
    let off = if pro {
        (site.si * (lay.slot_stride as nat) + bias) as u32
    } else {
        bias
    };
    &&& sym.rd@[site.desc_rd.id as int] == (PfSymU64::TmaDesc {
        param_id: if b {
            lay.b_param_id
        } else {
            lay.a_param_id
        },
        map_id: site.map_id,
    })
    &&& sym.r@[site.dst_smem.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: if pro {
            0u8
        } else {
            2u8
        },
        stride: if pro {
            0u32
        } else {
            lay.slot_stride
        },
        off,
    })
    &&& sym.r@[site.coord_k.id as int] == if pro {
        PfSymU32::Const((site.si * 64) as u32)
    } else {
        PfSymU32::LoopKProd
    }
    &&& sym.r@[site.coord_mn.id as int] == if b {
        PfSymU32::NBasePlus { tile_n: lay.tile_n, off: 0 }
    } else {
        PfSymU32::MBase(lay.tile_m)
    }
}

pub(super) open spec fn pf_load_line(line: FlatPtxLine, site: PfTmaIssueSite) -> bool {
    line matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == site.map_id && desc_rd == site.desc_rd && dst_smem == site.dst_smem && coords@
        == seq![site.coord_k, site.coord_mn] && mbar == site.mbar
}

pub(super) open spec fn pf_load_args(
    rc: PfRingCtx,
    th: ThreadState,
    site: PfTmaIssueSite,
    k: nat,
) -> bool {
    let lay = rc.lay;
    let b = site.is_b;
    let pid = if b {
        lay.b_param_id
    } else {
        lay.a_param_id
    };
    &&& spec_current_rd(th, site.desc_rd) == Ok(rc.ctx0.params_u64[pid] as int)
    &&& spec_current_r(th, site.dst_smem) == Ok(
        if b {
            pf_slot_b(&rc.l, rc.place, lay, site.si)
        } else {
            pf_slot_a(&rc.l, rc.place, lay, site.si)
        },
    )
    &&& spec_current_r(th, site.coord_k) == Ok((k as int) * 64)
    &&& spec_current_r(th, site.coord_mn) == Ok(
        if b {
            (rc.ctx0.coords.cta_x as int) * (lay.tile_n as int)
        } else {
            (rc.ctx0.coords.cta_y as int) * (lay.tile_m as int)
        },
    )
}

/// The selected descriptor exists and its slot offset fits a register.
proof fn lemma_pf_load_bounds(rc: PfRingCtx, site: PfTmaIssueSite)
    requires
        pf_ring_ctx_ok(rc),
        site.si < rc.lay.stages,
    ensures
        pf_reg_base_opt(&rc.l, rc.place, rc.lay.arena_region) == Some(
            pf_reg_base(&rc.l, rc.place, rc.lay.arena_region),
        ),
        rc.ctx0.params_u64.dom().contains(
            if site.is_b {
                rc.lay.b_param_id
            } else {
                rc.lay.a_param_id
            },
        ),
        site.si * (rc.lay.slot_stride as nat) + rc.lay.b_off <= u32::MAX,
{
    let lay = rc.lay;
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, lay);
    let pid = if site.is_b {
        lay.b_param_id
    } else {
        lay.a_param_id
    };
    assert(rc.ctx0.params_u64.dom().contains(pid)) by {
        reveal(PrefetchLayout::valid);
        reveal(binding);
        assert(rc.l.params@[pid as int].kind is TensorMap);
    }
    let stride = lay.slot_stride as int;
    let si = site.si as int;
    assert(si * stride + lay.b_off <= u32::MAX) by {
        assert(lay.b_off <= stride && (lay.stages as int) * stride <= 1048576) by {
            reveal(PrefetchLayout::valid);
        }
        assert(si * stride + lay.b_off <= (lay.stages as int) * stride) by (nonlinear_arith)
            requires
                si < lay.stages,
                lay.b_off <= stride,
        ;
    }
}

proof fn lemma_pf_load_args(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    load: (PfTmaIssueSite, bool),
)
    requires
        pf_ring_input(se, p, plan, g, pre, 0),
        ({
            let pc = pre.threads[0].pc as int;
            let (site, pro) = load;
            let stages = se.rc.lay.stages as nat;
            let k = pf_prod_k_next(plan, g, pre);
            &&& pf_load_regs_ok(p, se.lines[pc])
            &&& pf_load_line(se.lines[pc], site)
            &&& pf_load_tags(se.rc.lay, plan.sym_at@[pc], site, pro)
            &&& site.si == k % stages
            &&& k == if pro {
                site.si
            } else {
                g.th_iter[0] + (stages - 1) as nat
            }
        }),
    ensures
        pf_load_args(se.rc, pre.threads[0], load.0, pf_prod_k_next(plan, g, pre)),
{
    let site = load.0;
    let th = pre.threads[0];
    let pc = th.pc as int;
    let rc = se.rc;
    let lay = rc.lay;
    let sym = plan.sym_at@[pc];
    assert(0 <= pc <= plan.ret_pc) by {
        reveal(pf_ctrl_inv);
    }
    assert(2 <= lay.stages <= 16) by {
        reveal(PrefetchLayout::valid);
    }
    assert(pf_sym_dims_ok(sym, p)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(site.coord_k.id < p.reg_r_count && site.coord_mn.id < p.reg_r_count) by {
        if let FlatPtxLine::Inst { inst: KernelInst::TmaLoadG2S { coords, .. } } = se.lines[pc] {
            assert(coords@[0] == site.coord_k && coords@[1] == site.coord_mn);
        }
    }
    lemma_pf_load_bounds(rc, site);
    let ac = PfAgreeCtx { l: rc.l, place: rc.place, ctx: rc.ctx0, ec: pf_eval_ctx(rc, g, 0) };
    let iv = IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal };
    lemma_pf_sym_extract(se, plan, g, pre, 0);
    lemma_pf_agrees_rd(&sym, ac, th, iv, site.desc_rd);
    lemma_pf_agrees_r(&sym, ac, th, iv, site.dst_smem);
    lemma_pf_agrees_r(&sym, ac, th, iv, site.coord_k);
    lemma_pf_agrees_r(&sym, ac, th, iv, site.coord_mn);
}

/// Resolve the full barrier for a fixed prologue slot or the loop's producer slot.
proof fn lemma_pf_issue_barrier(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    target: MbarTarget,
    slot: (nat, bool),
)
    requires
        pf_step_env_ok(se),
        pf_sym_inv(se, plan, g, pre),
        0 < se.contexts.len() == g.th_iter.len(),
        2 <= se.rc.lay.stages <= 16 && slot.0 < se.rc.lay.stages,
        !slot.1 ==> slot.0 == (g.th_iter[0] + (se.rc.lay.stages - 1) as nat) % (
        se.rc.lay.stages as nat),
        pf_mbar_matches(
            plan.sym_at@[pre.threads[0].pc as int],
            target,
            se.rc.lay.full_region,
            if slot.1 {
                0u8
            } else {
                2u8
            },
            if slot.1 {
                0u32
            } else {
                8u32
            },
            if slot.1 {
                (slot.0 * 8) as u32
            } else {
                0u32
            },
        ),
    ensures
        resolve_mbar_target(&se.rc.l, se.rc.place, pre.threads[0], target) == Some(
            pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, slot.0),
        ),
{
    let rc = se.rc;
    let th = pre.threads[0];
    let sym = plan.sym_at@[th.pc as int];
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_pf_sym_extract(se, plan, g, pre, 0);
    let iv = IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal };
    lemma_pf_resolve_mbar(se, sym, g, th, iv, 0);
}

pub(super) proof fn lemma_pf_issue_operands(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    slot: Option<int>,
)
    requires
        pf_ring_input(se, p, plan, g, pre, 0),
        pf_issue_pc(plan, pre.threads[0].pc, slot),
        pf_load_regs_ok(p, se.lines[pre.threads[0].pc as int]),
    ensures
        ({
            let th = pre.threads[0];
            let pc = th.pc as int;
            let rc = se.rc;
            let k = pf_prod_k_next(plan, g, pre);
            let si = k % (rc.lay.stages as nat);
            let ps = pf_issue_slot(plan, slot, si);
            let site = pf_load_site(rc.lay, ps, si, pc == ps.b_pc);
            &&& pf_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[pc + 1])
            &&& resolve_mbar_target(&rc.l, rc.place, th, ps.mbar) == Some(
                pf_full_bar(&rc.l, rc.place, rc.lay, si),
            )
            &&& if pc == ps.expect_pc {
                se.lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArriveExpectTx {
                        target: ps.mbar,
                        tx_bytes: rc.lay.tx_bytes,
                    },
                })
            } else {
                pf_load_line(se.lines[pc], site) && pf_load_args(rc, th, site, k)
            }
        }),
{
    hide(pf_sym_subsumes);
    hide(pf_mbar_matches);
    let th = pre.threads[0];
    let pc = th.pc as int;
    let sym = plan.sym_at@[pc];
    let rc = se.rc;
    let k = pf_prod_k_next(plan, g, pre);
    let si = k % (rc.lay.stages as nat);
    let ps = pf_issue_slot(plan, slot, si);
    let site = pf_load_site(rc.lay, ps, si, pc == ps.b_pc);
    let pro = slot is Some;
    let (sk, stride, off) = if pro {
        (0u8, 0u32, (si * 8) as u32)
    } else {
        (2u8, 8u32, 0u32)
    };
    lemma_pf_ring_entry(se, p, plan, g, pre, 0);
    lemma_pf_issue_index(se, p, plan, g, pre, slot);
    assert(pf_sym_subsumes(sym, plan.sym_at@[pc + 1]) && pf_mbar_matches(
        sym,
        ps.mbar,
        rc.lay.full_region,
        sk,
        stride,
        off,
    ) && if pc == ps.expect_pc {
        se.lines[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx { target: ps.mbar, tx_bytes: rc.lay.tx_bytes },
        })
    } else {
        pf_load_line(se.lines[pc], site) && pf_load_tags(rc.lay, sym, site, pro)
    }) by {
        if let Some(i) = slot {
            reveal(pf_pro_valid);
            assert(plan.pro_slots@[i] == ps);
        } else {
            reveal(pf_loop_ctrl_valid);
        }
    }
    lemma_pf_issue_barrier(se, plan, g, pre, ps.mbar, (si, pro));
    if pc != ps.expect_pc {
        lemma_pf_load_args(se, p, plan, g, pre, (site, pro));
    }
}

} // verus!
