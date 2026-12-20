//! Publication clocks and per-byte visibility across the epilogue.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use super::tma_epi_fence::*;
use super::tma_epi_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_leader_ready(wp: usize, g: PrefetchGhost, a: CtaState) -> bool {
    (a.threads[0].pc == wp + 1 && g.th_ew_passed[0]) || a.threads[0].pc > wp + 1
}

pub(super) open spec fn pf_publish_clocks(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
) -> bool {
    let a = sp.pre;
    let b = sp.post;
    let key = (pf_epi_bar(&rc.l, rc.place, rc.lay), 0nat);
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
    &&& cta_state_shapes(a, 128) && cta_state_shapes(b, 128)
    &&& (forall|u: int, j: int|
        0 <= u < 128 && 0 <= j < 128 ==> (#[trigger] b.vclock[u][j]) >= a.vclock[u][j])
    &&& (forall|j: int|
        0 <= j < 128 ==> {
            &&& (a.barrier_phase_vclock.dom().contains(key)
                ==> b.barrier_phase_vclock.dom().contains(key) && (
            #[trigger] b.barrier_phase_vclock[key][j]) >= a.barrier_phase_vclock[key][j])
            &&& (a.threads[j].pc <= ap < (#[trigger] b.threads[j]).pc
                ==> b.barrier_phase_vclock.dom().contains(key) && b.barrier_phase_vclock[key][j]
                >= a.vclock[j][j])
        })
    &&& (pf_leader_ready(wp, gp.g2, b) && !pf_leader_ready(wp, gp.g, a) ==> {
        &&& (forall|j: int|
            0 <= j < 128 ==> (#[trigger] a.threads[j]).pc > ap && pf_fenced_set(
                gp.g.epi_fenced,
            ).contains(j))
        &&& (a.barrier_phase_vclock.dom().contains(key) ==> forall|j: int|
            0 <= j < 128 ==> (#[trigger] b.vclock[0][j]) >= a.barrier_phase_vclock[key][j])
    })
}

pub(super) open spec fn pf_kept(sp: PfStepPair, x: int) -> bool {
    let a = sp.pre;
    let b = sp.post;
    &&& b.smem.get(x) == a.smem.get(x)
    &&& b.smem_ideal.get(x) == a.smem_ideal.get(x)
    &&& b.smem_tma_sync.get(x) == a.smem_tma_sync.get(x)
    &&& b.smem_last_write.get(x) == a.smem_last_write.get(x)
    &&& b.smem_unpublished_generic.get(x) == a.smem_unpublished_generic.get(x)
}

pub(super) open spec fn pf_published(
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    w: int,
    x: int,
) -> bool {
    let a = sp.pre;
    let b = sp.post;
    &&& b.smem.get(x) == a.smem.get(x) && b.smem_ideal.get(x) == a.smem_ideal.get(x)
    &&& (tma_epi_byte_causal_ok(a, 0, 128, pf_fenced_set(gp.g.epi_fenced), w, x) ==> {
        &&& tma_epi_byte_causal_ok(b, 0, 128, pf_fenced_set(gp.g2.epi_fenced), w, x)
        &&& (if a.smem_unpublished_generic.dom().contains(x) {
            b.smem_last_write.get(x) == a.smem_last_write.get(x)
                || b.threads[b.smem_last_write[x].0 as int].pc
                <= plan.flavor->WgmmaTmaEpi_epi_arrive_pc
        } else {
            !b.smem_unpublished_generic.dom().contains(x) && b.smem_last_write.get(x)
                == a.smem_last_write.get(x)
        })
    })
}

pub(super) proof fn lemma_pf_kept_causal(plan: &PrefetchPlan, gp: PfGhostPair, sp: PfStepPair)
    requires
        gp.g.epi_fenced == gp.g2.epi_fenced,
        cta_state_shapes(sp.pre, 128),
        cta_state_shapes(sp.post, 128),
        forall|u: int, j: int|
            0 <= u < 128 && 0 <= j < 128 ==> (#[trigger] sp.post.vclock[u][j])
                >= sp.pre.vclock[u][j],
    ensures
        forall|w: int, x: int| pf_kept(sp, x) ==> #[trigger] pf_published(plan, gp, sp, w, x),
{
    assert forall|w: int, x: int| pf_kept(sp, x) implies #[trigger] pf_published(
        plan,
        gp,
        sp,
        w,
        x,
    ) by {
        lemma_tma_epi_causal_mono(sp.pre, sp.post, 0, 128, pf_fenced_set(gp.g.epi_fenced), w);
    }
}

spec fn pf_byte(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
    x: int,
) -> bool {
    let key = (pf_epi_bar(&rc.l, rc.place, rc.lay), 0nat);
    let j = a.smem_last_write[x].0 as int;
    &&& tma_epi_byte_causal_ok(a, 0, 128, pf_fenced_set(g.epi_fenced), w, x)
    &&& (a.smem_last_write.dom().contains(x) && a.threads[j].pc
        > plan.flavor->WgmmaTmaEpi_epi_arrive_pc ==> a.barrier_phase_vclock.dom().contains(key)
        && a.barrier_phase_vclock[key][j] >= a.smem_last_write[x].1)
    &&& (pf_leader_ready(plan.flavor->WgmmaTmaEpi_epi_wait_pc, g, a) ==> smem_byte_readable(
        a.vclock[0],
        a.tma_acquired[0],
        a,
        x,
        true,
    ))
}

proof fn lemma_pf_byte(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    w: int,
    x: int,
)
    requires
        pf_publish_clocks(rc, plan, gp, sp),
        pf_published(plan, gp, sp, w, x),
        pf_byte(rc, plan, gp.g, sp.pre, w, x),
    ensures
        pf_byte(rc, plan, gp.g2, sp.post, w, x),
{
    let a = sp.pre;
    let b = sp.post;
    let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
    let j = a.smem_last_write[x].0 as int;
    reveal(tma_epi_byte_causal_ok);
    let key = (pf_epi_bar(&rc.l, rc.place, rc.lay), 0nat);
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    if b.threads[b.smem_last_write[x].0 as int].pc > ap {
        assert(b.smem_last_write[x] == a.smem_last_write[x]);
        if a.threads[j].pc > ap {
            assert(b.barrier_phase_vclock[key][j] >= a.barrier_phase_vclock[key][j]);
        } else {
            assert(b.threads[j].pc > ap);
            assert(b.barrier_phase_vclock[key][j] >= a.vclock[j][j]);
        }
    }
    if pf_leader_ready(wp, gp.g2, b) && !pf_leader_ready(wp, gp.g, a) {
        assert(pf_fenced_set(gp.g.epi_fenced).contains(j));
        assert(!a.smem_unpublished_generic.dom().contains(x)) by {
            if a.smem_unpublished_generic.dom().contains(x) {
                assert(a.vclock[j][j] >= a.smem_last_write[x].1);
            }
        }
        assert(a.threads[j].pc > ap);
        assert(b.vclock[0][j] >= a.barrier_phase_vclock[key][j]);
    }
    if pf_leader_ready(wp, gp.g2, b) {
        assert(b.vclock[0][j] >= a.vclock[0][j]);
        assert(smem_byte_readable(b.vclock[0], b.tma_acquired[0], b, x, true));
    }
}

pub(super) open spec fn pf_chunk_frame(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    w: int,
    sc: int,
) -> bool {
    let bx = pf_box(rc, sc / 4);
    forall|r: int, c: int|
        16 * w <= r < 16 * w + 16 && 16 * (sc % 4) <= c < 16 * (sc % 4) + 16 ==> {
            let x = #[trigger] bx.cell_addr(r, c);
            pf_published(plan, gp, sp, w, x) && pf_published(plan, gp, sp, w, x + 1)
        }
}

pub(super) proof fn lemma_pf_keep_chunk(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    w: int,
    sc: int,
)
    requires
        pf_publish_clocks(rc, plan, gp, sp),
        pf_chunk_frame(rc, plan, gp, sp, w, sc),
        pf_epi_st_chunk_ok(
            rc,
            gp.g,
            sp.pre,
            plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
            plan.flavor->WgmmaTmaEpi_epi_wait_pc,
            w,
            sc,
        ),
    ensures
        pf_epi_st_chunk_ok(
            rc,
            gp.g2,
            sp.post,
            plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
            plan.flavor->WgmmaTmaEpi_epi_wait_pc,
            w,
            sc,
        ),
{
    let bx = pf_box(rc, sc / 4);
    reveal(pf_epi_st_chunk_ok);
    assert forall|r: int, c: int|
        16 * w <= r < 16 * w + 16 && 16 * (sc % 4) <= c < 16 * (sc % 4) + 16 implies {
        let x = #[trigger] bx.cell_addr(r, c);
        pf_byte(rc, plan, gp.g2, sp.post, w, x) && pf_byte(rc, plan, gp.g2, sp.post, w, x + 1)
    } by {
        let x = bx.cell_addr(r, c);
        lemma_pf_byte(rc, plan, gp, sp, w, x);
        lemma_pf_byte(rc, plan, gp, sp, w, x + 1);
    }
}

} // verus!
