//! Preservation and queue effects of asynchronous loads, snapshots and retirements.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_progress_footprint::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_service::*;
use super::prefetch_step_epi_retire::*;
use super::prefetch_step_epi_ring::*;
use super::prefetch_step_epi_snapshot::*;
use super::prefetch_step_frame::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_service(se: PfStepEnv, sp: PfStepPair, i: int, ch: u32) -> bool {
    exists|ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            sp.pre,
            sp.post,
            i,
            ch,
            ev,
        )
}

pub(super) open spec fn pf_snapshot(se: PfStepEnv, sp: PfStepPair, i: int) -> bool {
    exists|sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&se.rc.s, &se.rc.l, sp.pre, sp.post, i, sb, si)
}

pub(super) open spec fn pf_retire(se: PfStepEnv, sp: PfStepPair, i: int) -> bool {
    exists|ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&se.rc.s, &se.rc.l, &se.rc.inp, se.contexts, sp.pre, sp.post, i, ev)
}

pub(super) proof fn lemma_service_witness(
    se: PfStepEnv,
    sp: PfStepPair,
    i: int,
    ch: u32,
    ev: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            sp.pre,
            sp.post,
            i,
            ch,
            ev,
        ),
    ensures
        pf_service(se, sp, i, ch),
{
}

pub(super) proof fn lemma_snapshot_witness(
    se: PfStepEnv,
    sp: PfStepPair,
    i: int,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
)
    requires
        cta_step_tma_store_read(&se.rc.s, &se.rc.l, sp.pre, sp.post, i, sb, si),
    ensures
        pf_snapshot(se, sp, i),
{
}

pub(super) proof fn lemma_retire_witness(
    se: PfStepEnv,
    sp: PfStepPair,
    i: int,
    ev: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_retire(&se.rc.s, &se.rc.l, &se.rc.inp, se.contexts, sp.pre, sp.post, i, ev),
    ensures
        pf_retire(se, sp, i),
{
}

proof fn lemma_service_byte(se: PfStepEnv, sp: PfStepPair, i: int, ch: u32, x: int)
    requires
        pf_service(se, sp, i, ch),
        pf_fresh(sp.pre, x),
        !(sp.pre.pending_loads[i].smem_addr <= x < sp.pre.pending_loads[i].smem_addr
            + sp.pre.pending_loads[i].total_bytes),
    ensures
        pf_fresh(sp.post, x),
{
    reveal(cta_step_tma_service);
}

pub(super) proof fn lemma_service_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    op: (int, u32),
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        pf_service(se, sp, op.0, op.1),
    ensures
        pf_side(se, p, plan, sp.post),
        exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, sp.post),
{
    let (i, ch) = op;
    let a = sp.pre;
    let b = sp.post;
    let rc = se.rc;
    lemma_pc_bounds(se, p, plan, g, a);
    let h = lemma_pf_step_tma_service_inv(se, plan, g, sp, i, ch);
    assert(pf_cta_inv(se, plan, h, b));
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    assert(pf_cursor_bound(a, eb) ==> pf_cursor_bound(b, eb)) by {
        reveal(cta_step_tma_service);
    }
    assert(a.threads == b.threads && 0 <= i < a.pending_loads.len()) by {
        reveal(cta_step_tma_service);
    }
    if plan.flavor is WgmmaTmaEpi {
        let (si, is_b) = lemma_pf_pending_owner(rc, g.ring, a, i);
        assert forall|w: int, sc: int, x: int| #[trigger]
            pf_future(rc, plan, b, w, sc, x) implies pf_fresh(b, x) by {
            assert(pf_future(rc, plan, a, w, sc, x));
            lemma_in_box(rc, plan, b, w, sc, x);
            assert(!pf_slot_byte(rc, si, x));
            lemma_service_byte(se, sp, i, ch, x);
        }
    }
}

pub(super) proof fn lemma_snapshot_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    i: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        pf_snapshot(se, sp, i),
    ensures
        pf_side(se, p, plan, sp.post),
        pf_cta_inv(se, plan, g, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let (sb, si) = choose|sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&se.rc.s, &se.rc.l, a, b, i, sb, si);
    assert(0 <= i < a.pending_stores.len() && !a.pending_stores[i].smem_read_done) by {
        reveal(cta_step_tma_store_read);
    }
    lemma_pending_store(se, p, plan, g, a, i);
    lemma_pf_tma_store_read_step(se, p, plan, g, a, i);
    reveal(cta_step_tma_store_read);
    assert forall|w: int, sc: int, x: int| #[trigger]
        pf_future(se.rc, plan, b, w, sc, x) implies pf_fresh(b, x) by {
        assert(pf_future(se.rc, plan, a, w, sc, x));
    }
}

pub(super) proof fn lemma_retire_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    i: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        pf_retire(se, sp, i),
    ensures
        pf_side(se, p, plan, sp.post),
        exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let ev = choose|ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&se.rc.s, &se.rc.l, &se.rc.inp, se.contexts, a, b, i, ev);
    assert(0 <= i < a.pending_stores.len() && a.pending_stores[i].smem_read_done
        && a.pending_stores[i].group_id is Some) by {
        reveal(cta_step_tma_retire);
    }
    lemma_pending_store(se, p, plan, g, a, i);
    lemma_pf_tma_retire_step(se, p, plan, g, a, i);
    lemma_pc_bounds(se, p, plan, g, a);
    reveal(cta_step_tma_retire);
    assert forall|w: int, sc: int, x: int| #[trigger]
        pf_future(se.rc, plan, b, w, sc, x) implies pf_fresh(b, x) by {
        assert(b.threads[32 * w].pc == a.threads[32 * w].pc);
        assert(pf_future(se.rc, plan, a, w, sc, x));
    }
}

} // verus!
