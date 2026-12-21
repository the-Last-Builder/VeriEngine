//! Proof that every Hopper (`TcBackend::Wgmma`) `tc_online` kernel contains zero
//! `SetMaxNReg` instructions, discharging `spec_wgmma_reg_cap_ok`.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_extract_plan_parts(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        tc_prologue_valid(&ctx.p, ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm),
        ctx.plan.pcs.bar0_pc == ctx.pm.bar0_pc && ctx.plan.pcs.loop_hdr_pc == ctx.pm.loop_hdr_pc,
        tc_wgmma_loop_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp),
        tc_epilogue_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.epi),
        ctx.geo().stages >= 2 && (ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2),
        ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2,
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
}

proof fn lemma_sym_no_smnr(
    geo: TcGeo,
    lines: Seq<FlatPtxLine>,
    start: int,
    end: int,
    sf: TcSymView,
    i: int,
)
    requires
        0 <= start <= i < end <= lines.len(),
        tc_sym_run_spec(geo, lines, start, end, sf) is Some,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
    decreases i - start,
{
    if i == start {
        assert(lines[start] is Inst);
    } else {
        lemma_sym_no_smnr(
            geo,
            lines,
            start + 1,
            end,
            tc_sym_step_spec(geo, sf, lines[start]->Inst_inst)->Some_0,
            i,
        );
    }
}

proof fn lemma_kv_pref_cover(pcs: Seq<usize>, ends: Seq<usize>, k: int, i: int)
    requires
        0 < k <= pcs.len() && k <= ends.len(),
        forall|s: int| 0 <= s < k - 1 ==> pcs[s + 1] as int == (#[trigger] ends[s]) as int + 1,
        pcs[0] as int <= i <= ends[k - 1] as int,
    ensures
        exists|s: int| 0 <= s < k && (#[trigger] pcs[s]) as int <= i <= ends[s] as int,
    decreases k,
{
    if i >= pcs[k - 1] as int {
        assert(pcs[k - 1] as int <= i <= ends[k - 1] as int);
    } else {
        assert(k >= 2);
        touch(ends[k - 2]);
        assert(i <= ends[k - 2] as int);
        lemma_kv_pref_cover(pcs, ends, k - 1, i);
    }
}

proof fn lemma_init_bars_no_smnr(
    lines: Seq<FlatPtxLine>,
    pc0: int,
    stages: u32,
    regs: (Reg32, Reg32, Reg32),
    arr: (u32, u32),
    i: int,
)
    requires
        init_ring_bars_at(lines, pc0, stages, regs.0, regs.1, regs.2, arr.0, arr.1),
        pc0 <= i < pc0 + init_ring_bars_len(stages),
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    reveal(init_ring_bars_at);
    if i >= pc0 + 2 && i < pc0 + init_ring_bars_len(stages) - 1 {
        let s = (i - (pc0 + 2)) / 4 + 1;
        touch(lines[pc0 + 2 + 4 * (s - 1)]);
    }
}

proof fn lemma_kv_pref_slot_no_smnr(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    cfg: (u32, int, int),
    i: int,
)
    requires
        geo.d_halves == 1 || geo.d_halves == 2,
        kv_pref_slot_valid(lines, geo, regs, pm, cfg.0, cfg.1, cfg.2),
        cfg.1 <= i <= cfg.2,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    reveal(kv_pref_slot_valid);
}

proof fn lemma_pro_no_smnr(
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    plan: &TcOnlinePlan,
    pm: &TcPrologueMeta,
    i: int,
)
    requires
        geo.stages >= 2 && (geo.d_halves == 1 || geo.d_halves == 2) && (geo.n_wgs == 1 || geo.n_wgs
            == 2),
        tc_prologue_valid(p, lines, geo, &plan.regs, pm),
        plan.pcs.loop_hdr_pc == pm.loop_hdr_pc,
        0 <= i < plan.pcs.loop_hdr_pc as int,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    reveal_with_fuel(tc_sym_run_spec, 0);
    reveal(tc_prologue_valid);
    if i < pm.init_if_pc as int {
        let sf = choose|sf: TcSymView| #[trigger]
            tc_sym_run_spec(geo, lines, 0, pm.init_if_pc as int, sf) is Some;
        lemma_sym_no_smnr(geo, lines, 0, pm.init_if_pc as int, sf, i);
    } else if pm.init_if_pc as int + 2 <= i < (pm.bar0_pc - 1) as int {
        lemma_init_bars_no_smnr(
            lines,
            pm.init_if_pc as int + 2,
            geo.stages,
            (pm.init_addr_r, plan.regs.full_base, plan.regs.empty_base),
            (1, geo.num_threads),
            i,
        );
    } else if (pm.bar0_pc + 1) as int <= i < pm.load_if_pc as int {
        let sf = choose|sf: TcSymView| #[trigger]
            tc_sym_run_spec(geo, lines, (pm.bar0_pc + 1) as int, pm.load_if_pc as int, sf) is Some;
        lemma_sym_no_smnr(geo, lines, (pm.bar0_pc + 1) as int, pm.load_if_pc as int, sf, i);
    } else if pm.load_if_pc as int + 1 <= i < pm.q_load_end_pc as int {
        reveal(q_tma_loads_valid);
    } else if pm.q_load_end_pc as int + 1 <= i < (pm.q_wait_pc - 1) as int {
        let pref = (geo.stages as int) - 1;
        assert forall|s: int| 0 <= s < pref - 1 implies pm.kv_pref_pcs@[s + 1] as int == (
        #[trigger] pm.kv_pref_ends@[s]) as int + 1 by {
            touch(pm.kv_pref_pcs@[s]);
        }
        lemma_kv_pref_cover(pm.kv_pref_pcs@, pm.kv_pref_ends@, pref, i);
        let s = choose|s: int|
            0 <= s < pref && (#[trigger] pm.kv_pref_pcs@[s]) as int <= i
                <= pm.kv_pref_ends@[s] as int;
        lemma_kv_pref_slot_no_smnr(
            lines,
            geo,
            &plan.regs,
            pm,
            (s as u32, pm.kv_pref_pcs@[s] as int, pm.kv_pref_ends@[s] as int),
            i,
        );
    } else if i >= (pm.q_wait_pc + 3) as int {
        let sf = choose|sf: TcSymView| #[trigger]
            tc_sym_run_spec(
                geo,
                lines,
                (pm.q_wait_pc + 3) as int,
                pm.loop_hdr_pc as int,
                sf,
            ) is Some;
        lemma_sym_no_smnr(geo, lines, (pm.q_wait_pc + 3) as int, pm.loop_hdr_pc as int, sf, i);
    }
}

proof fn lemma_vt_strip_no_smnr(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lsc: Seq<Reg32>,
    sr: Reg32,
    p0: int,
    i: int,
)
    requires
        vt_strip_valid(lines, regs, lsc, sr, p0),
        p0 <= i < p0 + 69,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    if i >= p0 + 7 {
        let j: int = if i < p0 + 21 {
            0
        } else if i < p0 + 37 {
            1
        } else if i < p0 + 53 {
            2
        } else {
            3
        };
        touch(vt_jtile_off(j));
    }
}

proof fn lemma_mask_no_smnr(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    cfg: (int, int, u32),
    i: int,
)
    requires
        wgmma_mask_block_valid(lines, regs, lp, cfg.0, cfg.1, cfg.2),
        cfg.0 <= i <= cfg.1,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    if cfg.0 + 3 <= i < cfg.1 {
        let d = i - (cfg.0 + 3);
        let idx: int = if d < 2 {
            0
        } else if d < 5 {
            1
        } else if d < 7 {
            2
        } else {
            3 + (d - 7) / 3
        };
        touch(wgmma_mask_elem_off(idx));
    }
}

proof fn lemma_loop_head_s1_vt_no_smnr(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    plan: &TcOnlinePlan,
    i: int,
)
    requires
        geo.backend == TcBackend::Wgmma && (geo.d_halves == 1 || geo.d_halves == 2) && (geo.n_wgs
            == 1 || geo.n_wgs == 2),
        tc_wgmma_loop_valid(lines, geo, &plan.regs, &plan.pcs, &plan.lp),
        plan.pcs.loop_hdr_pc as int <= i <= plan.pcs.arrive_ce_pc as int,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    reveal(tc_wgmma_loop_valid);
    let regs = &plan.regs;
    let pcs = plan.pcs;
    let lp = &plan.lp;
    if i < pcs.stage1_pc as int {
        assert(tc_loop_bounds_valid(
            lines,
            geo,
            regs,
            lp,
            pcs.loop_hdr_pc as int,
            pcs.loop_latch_pc as int,
            pcs.loop_exit_pc as int,
        ));
        assert(tc_loop_prefetch_valid(lines, geo, regs, lp, pcs.loop_body_pc as int));
        assert(tc_loop_wait_full_valid(lines, geo, regs, lp, pcs.wait_full_pc as int, lp.lsc@[2]));
    } else if i < pcs.after_s1_pc as int {
        let pf = wgmma_s1_fence_pc(geo, pcs.stage1_pc as int);
        if i >= pf + 2 && i < pf + 11 {
            let ks = (i - (pf + 2)) / 3 + 1;
            touch(lines[pf + 2 + 3 * (ks - 1)]);
        } else if geo.d_halves == 2 && i >= pf + 12 && i < pf + 21 {
            let ks = (i - (pf + 12)) / 3 + 1;
            touch(lines[pf + 12 + 3 * (ks - 1)]);
        }
    } else if i < lp.vt_fence_pc as int {
        let vt0 = lp.vt_start_pc as int;
        if i > vt0 {
            if tc_vt_spw(geo) == 1 {
                lemma_vt_strip_no_smnr(lines, regs, lp.lsc@, regs.gwarp->Some_0, vt0 + 1, i);
            } else if vt0 + 2 <= i < vt0 + 71 {
                lemma_vt_strip_no_smnr(lines, regs, lp.lsc@, lp.lsc@[11], vt0 + 2, i);
            } else if vt0 + 73 <= i < vt0 + 142 {
                lemma_vt_strip_no_smnr(lines, regs, lp.lsc@, lp.lsc@[11], vt0 + 73, i);
            }
        }
    }
}

proof fn lemma_loop_tail_no_smnr(lines: Seq<FlatPtxLine>, geo: TcGeo, plan: &TcOnlinePlan, i: int)
    requires
        geo.backend == TcBackend::Wgmma && (geo.d_halves == 1 || geo.d_halves == 2) && (geo.n_wgs
            == 1 || geo.n_wgs == 2),
        tc_wgmma_loop_valid(lines, geo, &plan.regs, &plan.pcs, &plan.lp),
        plan.pcs.scale_pc as int <= i <= plan.pcs.loop_exit_pc as int,
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    reveal(tc_wgmma_loop_valid);
    let regs = &plan.regs;
    let pcs = plan.pcs;
    let lp = &plan.lp;
    let sc = pcs.scale_pc as int;
    let ex = pcs.ex2_pc as int;
    let s2 = pcs.stage2_pc as int;
    if i < sc + 32 {
        touch(lines[sc + (i - sc)]);
    } else if sc + 33 <= i <= sc + 130 {
        lemma_mask_no_smnr(lines, regs, lp, (sc + 33, sc + 130, TC_NEG_16), i);
    } else if sc + 131 <= i < pcs.max_shfl0_pc as int {
        touch(lines[sc + 131 + (i - (sc + 131))]);
    } else if i < ex {
        if i >= pcs.rescale_pc as int + 12 {
            touch(lines[pcs.rescale_pc as int + 12 + (i - (pcs.rescale_pc as int + 12))]);
        }
    } else if i < ex + 96 {
        touch(lines[ex + 3 * ((i - ex) / 3)]);
    } else if ex + 96 <= i <= ex + 193 {
        lemma_mask_no_smnr(lines, regs, lp, (ex + 96, ex + 193, 0u32), i);
    } else if ex + 196 <= i < pcs.sum_shfl0_pc as int {
        touch(lines[ex + 196 + (i - (ex + 196))]);
    } else if i < s2 {
        if i >= pcs.pack_pc as int {
            touch(lines[pcs.pack_pc as int + (i - pcs.pack_pc as int)]);
        }
    } else if i < pcs.advance_pc as int {
        if s2 + 2 <= i < s2 + 8 {
            let kb = (i - (s2 + 2)) / 2 + 1;
            touch(lines[s2 + 2 + 2 * (kb - 1)]);
        }
    }
}

proof fn lemma_epi_no_smnr(lines: Seq<FlatPtxLine>, geo: TcGeo, plan: &TcOnlinePlan, i: int)
    requires
        geo.backend == TcBackend::Wgmma && (geo.d_halves == 1 || geo.d_halves == 2) && (geo.n_wgs
            == 1 || geo.n_wgs == 2),
        tc_epilogue_valid(lines, geo, &plan.regs, &plan.pcs, &plan.epi),
        plan.pcs.loop_exit_pc as int + 1 <= i < lines.len(),
    ensures
        !(lines[i] matches FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }),
{
    reveal(tc_epilogue_valid);
    let pcs = plan.pcs;
    let rcp = pcs.epi_rcp_pc as int;
    let st = pcs.epi_st_pc as int;
    if rcp + 3 <= i < pcs.epi_bar0_pc as int {
        touch(lines[rcp + 3 + (i - (rcp + 3))]);
    } else if st <= i < pcs.epi_fence_pc as int {
        let d = if i < st + 47 {
            i - st
        } else {
            i - (st + 48)
        };
        if d >= 0 {
            let ch: int = if d < 11 {
                0
            } else if d < 23 {
                1
            } else if d < 35 {
                2
            } else {
                3
            };
            touch(epi_chunk_off(ch));
        }
    }
}

/// Every Hopper `tc_online` kernel contains zero `SetMaxNReg` instructions.
pub proof fn lemma_hopper_no_setmaxnreg(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        !has_setmaxnreg(ctx.lines()),
        forall|cap: Map<nat, nat>, g: nat, nd: int| #[trigger]
            spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), cap, g, nd),
{
    lemma_hopper_pcs_order(ctx);
    lemma_extract_plan_parts(ctx);
    reveal(has_setmaxnreg_site);
    reveal(spec_wgmma_reg_cap_ok);
    let pcs = ctx.plan.pcs;
    assert forall|i: int| 0 <= i < ctx.lines().len() implies !(
    #[trigger] ctx.lines()[i] matches FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { .. },
    }) by {
        if i < pcs.loop_hdr_pc as int {
            lemma_pro_no_smnr(&ctx.p, ctx.lines(), ctx.geo(), &ctx.plan, &ctx.pm, i);
        } else if i <= pcs.arrive_ce_pc as int {
            lemma_loop_head_s1_vt_no_smnr(ctx.lines(), ctx.geo(), &ctx.plan, i);
        } else if i <= pcs.loop_exit_pc as int {
            lemma_loop_tail_no_smnr(ctx.lines(), ctx.geo(), &ctx.plan, i);
        } else {
            lemma_epi_no_smnr(ctx.lines(), ctx.geo(), &ctx.plan, i);
        }
    }
}

} // verus!
