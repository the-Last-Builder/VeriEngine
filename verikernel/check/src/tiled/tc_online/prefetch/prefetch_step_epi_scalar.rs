//! Blackwell scalar epilogue. Each lane appends one event for the next accumulator.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_counts::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_output::*;
use super::prefetch_step_epi_scalar_exec::*;
use super::prefetch_step_epi_write::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn pf_is_epi_scalar_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    match plan.flavor {
        PrefetchFlavor::MmaScalarEpi { store_sites, .. } => exists|i: int|
            0 <= i < store_sites@.len() && (#[trigger] store_sites@[i]).pc == pc,
        _ => false,
    }
}

proof fn lemma_pf_scalar_distinct(rc: PfRingCtx, t: int, k: int, u: int, i: int)
    requires
        pf_ring_ctx_ok(rc),
        !rc.lay.is_tma_epi(),
        0 <= u < 32,
        0 <= i < 32,
        0 <= t < 32,
        0 <= k < 32,
        u != t || i != k,
    ensures
        pf_scalar_addr(rc, t, k) != pf_scalar_addr(rc, u, i),
{
    lemma_pf_output_layout(rc);
    lemma_pf_local_coord_injective(rc.lay, t, k as nat);
    lemma_pf_local_coord_injective(rc.lay, u, i as nat);
    let (r, c) = pf_acc_local_coord(rc.lay, t, k as nat);
    let (x, y) = pf_acc_local_coord(rc.lay, u, i as nat);
    if pf_scalar_addr(rc, t, k) == pf_scalar_addr(rc, u, i) {
        lemma_pf_same_cell(rc, r, c, x, y);
    }
}

spec fn pf_scalar_next(g: PrefetchGhost, a: CtaState, t: int, k: int) -> PrefetchGhost {
    PrefetchGhost {
        scalar_stored: g.scalar_stored.update(t, (k + 1) as nat),
        scalar_ev_idx: g.scalar_ev_idx.update(
            t,
            g.scalar_ev_idx[t].update(k, a.events[t].len() as int),
        ),
        ..g
    }
}

proof fn lemma_pf_scalar_cells(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
    k: int,
)
    requires
        pf_step_env_ok(se),
        plan.lay == se.rc.lay,
        !plan.lay.is_tma_epi(),
        plan.flavor is MmaScalarEpi,
        pf_epi_inv(se, plan, g, sp.pre),
        pf_events_inv(se, plan, g, sp.pre),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        0 <= t < 32,
        0 <= k < 32,
        sp.pre.threads[t].pc == pf_scalar_site(plan, k).pc,
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        sp.post.pending_loads.len() == 0,
        sp.post.pending_stores.len() == 0,
        sp.post.pending_wgmmas.len() == 0,
        forall|u: int|
            #![trigger sp.post.threads[u]]
            #![trigger sp.post.events[u]]
            0 <= u < 32 && u != t ==> (sp.post.threads[u]) == sp.pre.threads[u] && sp.post.events[u]
                == sp.pre.events[u],
        ({
            let a = sp.pre;
            let b = sp.post;
            let e = b.events[t][a.events[t].len() as int];
            let (r, c) = pf_out_coord(se.rc.lay, se.rc.ctx0, t, k as nat);
            &&& pf_tile_addr(se.rc, e.addr) && e.addr == pf_scalar_addr(se.rc, t, k)
            &&& b.events[t] == a.events[t].push(e) && valid_event_data(e) && e.is_write && e.width
                == 2
            &&& b.global_ideal == a.global_ideal.insert(e.addr, g.acc_ideals[t][k])
            &&& pf_out_cell_ok(se.rc, seq![r, c], e.bytes, g.acc_ideals[t][k])
        }),
    ensures
        pf_epi_scalar_inv(se, plan, pf_scalar_next(g, sp.pre, t, k), sp.post),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let h = pf_scalar_next(g, a, t, k);
    let ss = plan.flavor->MmaScalarEpi_store_sites@;
    lemma_pf_output_layout(rc);
    assert(ss.len() == 32 && forall|i: int|
        0 < i < ss.len() ==> ss[i - 1].pc < (#[trigger] ss[i]).pc) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_scalar_count(ss, k);
    assert(g.scalar_stored[t] == k) by {
        reveal(pf_epi_scalar_inv);
    }
    assert(pf_epi_shapes_inv(rc, h));
    assert(pf_epi_scalar_inv(se, plan, h, b)) by {
        reveal(pf_epi_scalar_inv);
        assert forall|u: int| 0 <= u < 32 implies {
            &&& (#[trigger] h.scalar_stored[u]) == pf_scalar_before(ss, b.threads[u].pc)
            &&& h.scalar_stored[u] <= 32
            &&& forall|i: int|
                0 <= i < h.scalar_stored[u] ==> {
                    let (r, c) = pf_out_coord(rc.lay, rc.ctx0, u, i as nat);
                    let ga = pf_out_cell_addr(rc, r, c);
                    let j = #[trigger] h.scalar_ev_idx[u][i];
                    &&& 0 <= j < b.events[u].len() && (i > 0 ==> h.scalar_ev_idx[u][i - 1] < j)
                    &&& b.events[u][j].is_write && b.events[u][j].addr == ga && b.events[u][j].width
                        == 2
                    &&& b.global_ideal.dom().contains(ga)
                    &&& pf_out_cell_ok(rc, seq![r, c], b.events[u][j].bytes, b.global_ideal[ga])
                }
        } by {
            assert(g.scalar_stored[u] == pf_scalar_before(ss, a.threads[u].pc));
            assert forall|i: int| 0 <= i < h.scalar_stored[u] implies {
                let (r, c) = pf_out_coord(rc.lay, rc.ctx0, u, i as nat);
                let ga = pf_out_cell_addr(rc, r, c);
                let j = #[trigger] h.scalar_ev_idx[u][i];
                &&& 0 <= j < b.events[u].len() && (i > 0 ==> h.scalar_ev_idx[u][i - 1] < j)
                &&& b.events[u][j].is_write && b.events[u][j].addr == ga && b.events[u][j].width
                    == 2
                &&& b.global_ideal.dom().contains(ga)
                &&& pf_out_cell_ok(rc, seq![r, c], b.events[u][j].bytes, b.global_ideal[ga])
            } by {
                if u == t && i == k {
                    if k > 0 {
                        assert(g.scalar_ev_idx[t][k - 1] < a.events[t].len());
                    }
                } else {
                    lemma_pf_scalar_distinct(rc, t, k, u, i);
                    let j = g.scalar_ev_idx[u][i];
                    assert(0 <= j < a.events[u].len());
                    assert(b.events[u][j] == a.events[u][j]);
                }
            }
        }
    }
}

proof fn lemma_pf_scalar_update(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
    k: int,
)
    requires
        pf_step_env_ok(se),
        plan.lay == se.rc.lay,
        !plan.lay.is_tma_epi(),
        plan.flavor is MmaScalarEpi,
        pf_epi_inv(se, plan, g, sp.pre),
        pf_events_inv(se, plan, g, sp.pre),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        0 <= t < 32,
        0 <= k < 32,
        sp.pre.threads[t].pc == pf_scalar_site(plan, k).pc,
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        sp.post.pending_loads.len() == 0,
        sp.post.pending_stores.len() == 0,
        sp.post.pending_wgmmas.len() == 0,
        forall|u: int|
            #![trigger sp.post.threads[u]]
            #![trigger sp.post.events[u]]
            0 <= u < 32 && u != t ==> (sp.post.threads[u]) == sp.pre.threads[u] && sp.post.events[u]
                == sp.pre.events[u],
        ({
            let a = sp.pre;
            let b = sp.post;
            let e = b.events[t][a.events[t].len() as int];
            let (r, c) = pf_out_coord(se.rc.lay, se.rc.ctx0, t, k as nat);
            &&& pf_tile_addr(se.rc, e.addr) && e.addr == pf_scalar_addr(se.rc, t, k)
            &&& b.events[t] == a.events[t].push(e) && valid_event_data(e) && e.is_write && e.width
                == 2
            &&& b.global_ideal == a.global_ideal.insert(e.addr, g.acc_ideals[t][k])
            &&& pf_out_cell_ok(se.rc, seq![r, c], e.bytes, g.acc_ideals[t][k])
        }),
    ensures
        pf_epi_inv(se, plan, pf_scalar_next(g, sp.pre, t, k), sp.post),
        pf_events_inv(se, plan, pf_scalar_next(g, sp.pre, t, k), sp.post),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    let h = pf_scalar_next(g, a, t, k);
    let ss = plan.flavor->MmaScalarEpi_store_sites@;
    lemma_pf_output_layout(rc);
    assert(ss.len() == 32 && forall|i: int|
        0 < i < ss.len() ==> ss[i - 1].pc < (#[trigger] ss[i]).pc) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_scalar_count(ss, k);
    assert(g.scalar_stored[t] == k) by {
        reveal(pf_epi_scalar_inv);
    }
    assert(pf_epi_shapes_inv(rc, h));
    lemma_pf_scalar_cells(se, plan, g, sp, t, k);
    assert(pf_epi_tma_smem_inv(se, plan, h, b)) by {
        reveal(pf_epi_tma_smem_inv);
    }
    assert(pf_epi_tma_stores_inv(se, plan, h, b)) by {
        reveal(pf_epi_tma_stores_inv);
    }
    assert forall|u: int, i: int|
        0 <= u < 32 && 0 <= i < a.events[u].len() && #[trigger] pf_write_owner(
            g,
            plan,
            u,
            i,
        ) implies pf_write_owner(h, plan, u, i) by {
        let j = choose|j: int|
            0 <= j < g.scalar_stored[u] && (#[trigger] g.scalar_ev_idx[u][j]) == i;
        assert(h.scalar_ev_idx[u][j] == i);
    }
    assert(h.scalar_ev_idx[t][k] == a.events[t].len());
    assert(pf_write_owner(h, plan, t, a.events[t].len() as int));
    lemma_pf_write_events(se, plan, PfGhostPair { g, g2: h }, sp, t);
}

/// H16 scratch capacity is not represented in the symbolic register file.
proof fn lemma_pf_scalar_issue(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, int))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        plan.lay == se.rc.lay && plan.cs == se.rc.cs,
        pf_cta_inv(se, plan, g, a),
        g.phase == 1,
        0 <= t < se.contexts.len(),
        pf_is_epi_scalar_pc(plan, a.threads[t].pc),
        se.lines[a.threads[t].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. },
        } && tmp_h.id < a.threads[t].h.len(),
    ensures
        ({
            let (b, k) = res;
            let rc = se.rc;
            let sp = PfStepPair { pre: a, post: b };
            let e = b.events[t][a.events[t].len() as int];
            let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, k as nat);
            &&& pf_epi_entry(se, p, plan, g, a, t)
            &&& pf_single_step(se, a, b, t)
            &&& 0 <= k < 32 && plan.flavor is MmaScalarEpi && !plan.lay.is_tma_epi()
            &&& a.threads[t].pc == pf_scalar_site(plan, k).pc
            &&& b.threads[t].pc == a.threads[t].pc + 1 && b.threads[t].pc <= plan.ret_pc
            &&& pf_sym_subsumes(
                plan.sym_at@[a.threads[t].pc as int],
                plan.sym_at@[b.threads[t].pc as int],
            )
            &&& pf_write_frame(sp) && a.pending_stores.len() == 0 && b.pending_stores
                == a.pending_stores
            &&& b.threads[t].f == a.threads[t].f && b.threads[t].r == a.threads[t].r
                && b.threads[t].rd == a.threads[t].rd && b.threads[t].p == a.threads[t].p
            &&& (forall|u: int|
                #![trigger b.threads[u]]
                #![trigger b.events[u]]
                0 <= u < 32 && u != t ==> b.threads[u] == a.threads[u] && b.events[u]
                    == a.events[u])
            &&& pf_tile_addr(rc, e.addr) && e.addr == pf_scalar_addr(rc, t, k)
            &&& b.events[t] == a.events[t].push(e) && valid_event_data(e) && e.is_write && e.width
                == 2
            &&& b.global_ideal == a.global_ideal.insert(e.addr, g.acc_ideals[t][k])
            &&& pf_out_cell_ok(rc, seq![r, c], e.bytes, g.acc_ideals[t][k])
            &&& forall|z: int|
                z != e.addr && z != e.addr + 1 ==> (#[trigger] b.threads[t].mem.get(z))
                    == a.threads[t].mem.get(z)
        }),
{
    let rc = se.rc;
    let pc = a.threads[t].pc;
    let sites = plan.flavor->MmaScalarEpi_store_sites@;
    let k = choose|i: int| 0 <= i < sites.len() && (#[trigger] sites[i]).pc == pc;
    let s = sites[k];
    assert(0 <= k < 32 && plan.loop_exit_pc < pc < plan.ret_pc && s.val_f == plan.acc_regs()[k]
        && se.lines[pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StGlobalF32AsBf16 { addr_rd: s.addr_rd, tmp_h: s.tmp_h, val_f: s.val_f },
    }) && pf_sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[pc as int + 1])) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_acc_read(se, plan, g, a, t, k);
    lemma_pf_output_value(rc, p, plan, se.lines, g, (t, k));
    lemma_pf_scalar_addr(se, plan, g, a, t, k);
    assert(a.pending_stores.len() == 0) by {
        reveal(pf_epi_scalar_inv);
    }
    let ga = pf_scalar_addr(rc, t, k);
    let x = PfScalarValue { t, site: s, ga, w: g.acc_words[t][k], cut: g.acc_ideals[t][k] };
    let b = lemma_pf_scalar_exec(se, a, x);
    (b, k)
}

/// H16 scratch capacity is not represented in the symbolic register file.
pub(super) proof fn lemma_pf_scalar_step_at(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        plan.lay == se.rc.lay && plan.cs == se.rc.cs,
        pf_cta_inv(se, plan, g, a),
        g.phase == 1,
        0 <= t < se.contexts.len(),
        pf_is_epi_scalar_pc(plan, a.threads[t].pc),
        se.lines[a.threads[t].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. },
        } && tmp_h.id < a.threads[t].h.len(),
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    let rc = se.rc;
    let (b, k) = lemma_pf_scalar_issue(se, p, plan, g, a, t);
    let ga = pf_scalar_addr(rc, t, k);
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    let h = pf_scalar_next(g, a, t, k);
    let gp = PfGhostPair { g, g2: h };
    let sp = PfStepPair { pre: a, post: b };
    lemma_pf_scalar_update(se, plan, g, sp, t, k);

    lemma_cta_step_preserves_well_formed(
        &rc.s,
        &rc.l,
        &rc.inp,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        a,
        b,
    );
    assert(pf_epi_mem_frame(rc, sp)) by {
        let (r, c) = pf_acc_local_coord(rc.lay, t, k as nat);
        lemma_pf_output_layout(rc);
        lemma_pf_local_coord_injective(rc.lay, t, k as nat);
        assert(pf_local_addr(rc, r, c) == ga);
    }
    lemma_pf_write_finish(se, p, plan, gp, sp, t);
    (b, h)
}

} // verus!
