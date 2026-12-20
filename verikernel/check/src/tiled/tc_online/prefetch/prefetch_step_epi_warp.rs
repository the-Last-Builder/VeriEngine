//! Warp staging operands and the link from a symbolic row to a physical row.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_box::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::tma_epi_stmatrix::*;
use super::tma_epi_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_st_arg(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    w: int,
    sc: int,
) -> EpiStMatrixArgs {
    let st = pf_st_sites(plan)[sc];
    EpiStMatrixArgs {
        g: w,
        pc: st.pc as nat,
        rid: rc.lay.arena_region,
        range: placement::general_binding(&rc.l, rc.place, rc.lay.arena_region)->Some_0,
        box_b: pf_box(rc, sc / 4),
        row0: 16 * w,
        chunk: sc % 4,
        addr_r: st.addr_r,
        vals_r4: st.vals_r4,
    }
}

pub(super) open spec fn pf_warp_entry(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
) -> bool {
    let sc = g.epi_st_done[w] as int;
    &&& pf_epi_entry(se, p, plan, g, a, 32 * w)
    &&& plan.flavor is WgmmaTmaEpi
    &&& 0 <= w < 4 && 0 <= sc < 4 * plan.lay.n_blks
    &&& !pf_leader_ready(plan.flavor->WgmmaTmaEpi_epi_wait_pc, g, a)
    &&& forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] a.threads[32 * w + lane]).pc == pf_st_sites(plan)[sc].pc
}

pub(super) open spec fn pf_warp_site(se: PfStepEnv, a: CtaState, d: EpiStMatrixArgs) -> bool {
    &&& d.box_b.valid() && d.box_b.box_rows == 64
    &&& 0 <= d.g < 4 && d.row0 == 16 * d.g && 0 <= d.chunk < 4
    &&& d.pc < se.lines.len()
    &&& se.lines[d.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { addr_r: d.addr_r, vals_r4: d.vals_r4, trans: false },
    })
    &&& placement::general_binding(&se.rc.l, se.rc.place, d.rid) == Some(d.range)
    &&& d.range.base <= d.box_b.smem_base && d.box_b.smem_base + 8192 <= d.range.base
        + d.range.bytes
    &&& (forall|lane: int|
        0 <= lane < 32 ==> {
            let t = 32 * d.g + lane;
            &&& (#[trigger] a.threads[32 * d.g + lane]).pc == d.pc
            &&& a.warp_branch_history[t] == a.warp_branch_history[32 * d.g]
            &&& spec_current_r(a.threads[t], d.addr_r) == Ok(
                d.box_b.st_row_addr(d.row0, d.chunk, lane),
            )
            &&& forall|i: int|
                0 <= i < 4 ==> spec_current_r(a.threads[t], d.vals_r4[i]) is Ok
                    && a.packed_regs[t].dom().contains((d.vals_r4[i].id, 0int))
                    && a.packed_regs[t].dom().contains((d.vals_r4[i].id, 1int))
        })
}

pub(super) proof fn lemma_pf_st_site(se: PfStepEnv, plan: &PrefetchPlan, sc: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        0 <= sc < 4 * plan.lay.n_blks,
    ensures
        ({
            let site = pf_st_sites(plan)[sc];
            let sym = plan.sym_at@[site.pc as int];
            let rid = site.addr_r.id;
            &&& rid < sym.r@.len()
            &&& sym.r@[rid as int] == (PfSymU32::SwzAddr {
                region: plan.lay.arena_region,
                slot_kind: 0,
                stride: 0,
                off: (plan.lay.epi_off + 8192 * (sc / 4)) as u32,
                row_mode: 1,
                row_extra: 0,
                col_off: (32 * (sc % 4)) as u32,
            })
            &&& pf_sym_subsumes(sym, plan.sym_at@[site.pc as int + 1])
        }),
{
    reveal(pf_epi_valid);
}

proof fn lemma_pf_st_row(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
    lane: int,
)
    requires
        pf_step_env_ok(se),
        pf_sym_inv(se, plan, g, a),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.lay == se.rc.lay,
        plan.flavor is WgmmaTmaEpi,
        plan.lay.is_tma_epi(),
        se.contexts.len() == 128,
        0 <= w < 4,
        0 <= lane < 32,
        g.epi_st_done[w] < 4 * plan.lay.n_blks,
        a.threads[32 * w + lane].pc == pf_st_sites(plan)[g.epi_st_done[w] as int].pc,
    ensures
        ({
            let d = pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int);
            spec_current_r(a.threads[32 * w + lane], d.addr_r) == Ok(
                d.box_b.st_row_addr(d.row0, d.chunk, lane),
            )
        }),
{
    let rc = se.rc;
    let t = 32 * w + lane;
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(rc, plan, w, sc);
    lemma_pf_st_site(se, plan, sc);
    lemma_pf_box_layout(rc, sc / 4);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_tma_epi_st_row_eq_swizzle(d.box_b, d.row0, d.chunk, lane);
    let ct = se.contexts[t];
    assert(ct.coords.lane_id == lane && ct.coords.tid_x == t);
    assert(pf_swz_lin_val(ct, 1, 0, (32 * (sc % 4)) as u32) == (16 * w + lane % 16) * 128 + 32 * (sc
        % 4) + 16 * (lane / 16));
    assert(rc.lay.epi_off + 8192 * (sc / 4) < 4294967296);
    let sym = plan.sym_at@[d.pc as int];
    assert(pf_reg_base_opt(&rc.l, rc.place, rc.lay.arena_region) == Some(
        pf_reg_base(&rc.l, rc.place, rc.lay.arena_region),
    ));
    assert(sym.r@[d.addr_r.id as int] == (PfSymU32::SwzAddr {
        region: rc.lay.arena_region,
        slot_kind: 0,
        stride: 0,
        off: (rc.lay.epi_off + 8192 * (sc / 4)) as u32,
        row_mode: 1,
        row_extra: 0,
        col_off: (32 * (sc % 4)) as u32,
    }));
    assert(pf_eval_u32(&rc.l, rc.place, ct, pf_eval_ctx(rc, g, t), sym.r@[d.addr_r.id as int])
        == Some(d.box_b.st_row_addr(d.row0, d.chunk, lane)));
    lemma_pf_sym_extract(se, plan, g, a, t);
    reveal(PfSymFile::agrees);
}

pub(super) proof fn lemma_pf_warp_site(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
)
    requires
        pf_warp_entry(se, p, plan, g, a, w),
    ensures
        pf_warp_site(se, a, pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int)),
        a.pending_stores.len() == 0,
{
    let rc = se.rc;
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(rc, plan, w, sc);
    lemma_pf_stage_order(se, plan);
    assert(a.threads[32 * w + 0].pc == d.pc);
    lemma_pf_epi_entry(se, p, plan, g, a, 32 * w);
    lemma_pf_box_layout(rc, sc / 4);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    if a.pending_stores.len() > 0 {
        lemma_pf_queue_entry(se, plan, g, a, 0);
        lemma_pf_stores(se, plan, g, a);
        lemma_pf_tma_before_zero_le(
            plan.flavor->WgmmaTmaEpi_epi_store_sites@,
            a.threads[0].pc,
            plan.flavor->WgmmaTmaEpi_epi_br_pc as nat,
        );
    }
    assert forall|lane: int| 0 <= lane < 32 implies {
        let t = 32 * w + lane;
        &&& (#[trigger] a.threads[32 * d.g + lane]).pc == d.pc
        &&& a.warp_branch_history[t] == a.warp_branch_history[32 * w]
        &&& spec_current_r(a.threads[t], d.addr_r) == Ok(d.box_b.st_row_addr(d.row0, d.chunk, lane))
        &&& forall|i: int|
            0 <= i < 4 ==> spec_current_r(a.threads[t], d.vals_r4[i]) is Ok
                && a.packed_regs[t].dom().contains((d.vals_r4[i].id, 0int))
                && a.packed_regs[t].dom().contains((d.vals_r4[i].id, 1int))
    } by {
        let t = 32 * w + lane;
        lemma_pf_st_row(se, plan, g, a, w, lane);
        assert(a.warp_branch_history[t] == a.warp_branch_history[32 * w]) by {
            reveal(pf_ctrl_inv);
            assert(g.th_iter[t] == g.th_iter[32 * w]);
        }
        assert forall|i: int| 0 <= i < 4 implies spec_current_r(a.threads[t], d.vals_r4[i]) is Ok
            && a.packed_regs[t].dom().contains((d.vals_r4[i].id, 0int))
            && a.packed_regs[t].dom().contains((d.vals_r4[i].id, 1int)) by {
            assert(pf_cv_sites(plan)[4 * sc + i].pc < d.pc);
            lemma_pf_live_pair(se, plan, g, a, t, (sc, i));
        }
    }
}

} // verus!
