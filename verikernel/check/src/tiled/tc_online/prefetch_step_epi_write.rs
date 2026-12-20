//! Memory and event ownership across scalar writes and bulk retirement.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym_file::*;
use super::prefetch_tiles::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_write_frame(sp: PfStepPair) -> bool {
    let a = sp.pre;
    let b = sp.post;
    &&& b == (CtaState {
        threads: b.threads,
        events: b.events,
        global_ideal: b.global_ideal,
        pending_stores: b.pending_stores,
        ..a
    })
    &&& b.threads.len() == a.threads.len() && b.events.len() == a.events.len()
}

pub(super) proof fn lemma_pf_write_ring(rc: PfRingCtx, rs: PfRingState, sp: PfStepPair)
    requires
        pf_ring_inv(rc, rs, sp.pre),
        pf_write_frame(sp),
    ensures
        pf_ring_inv(rc, rs, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    assert(pf_ring_bar_vis(rc, rs, b)) by {
        reveal(pf_ring_bar_vis);
        assert forall|t: int, mb: int| #[trigger]
            barrier_visible_to(b, t, mb) == barrier_visible_to(a, t, mb) by {}
    }
    assert(pf_ring_full_bars(rc, rs, b)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs, b)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_slot_tracking(rc, rs, b)) by {
        reveal(pf_ring_slot_tracking);
    }
    assert(pf_ring_slots_tiles(rc, rs, b)) by {
        let tc = PfTileCtx {
            s: rc.s,
            l: rc.l,
            inp: rc.inp,
            place: rc.place,
            ctx0: rc.ctx0,
            lay: rc.lay,
        };
        let n = rc.lay.stages as nat;
        assert forall|si: nat| si < n implies {
            let k = (#[trigger] rs.slots[si as int]).lap * n + si;
            &&& pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, b)
                == pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, a)
            &&& pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, b)
                == pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, a)
        } by {
            lemma_pf_tiles_eq_smem(tc, rs.slots[si as int].lap * n + si, a, b);
        }
        assert forall|x: int|
            smem_byte_writable(
                a.vclock[0],
                a.tma_acquired[0],
                a,
                x,
                true,
            ) implies #[trigger] smem_byte_writable(b.vclock[0], b.tma_acquired[0], b, x, true) by {
            assert(b.smem_unpublished_generic == a.smem_unpublished_generic && b.barriers
                == a.barriers);
            assert(b.smem_last_write == a.smem_last_write && b.smem_last_reads
                == a.smem_last_reads);
            assert(a.vclock == b.vclock && a.tma_acquired == b.tma_acquired);
        }
        reveal(pf_ring_slots_tiles);
    }
}

pub(super) open spec fn pf_write_owner(
    g: PrefetchGhost,
    plan: &PrefetchPlan,
    t: int,
    i: int,
) -> bool {
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { .. } => t == 0 && exists|blk: int|
            0 <= blk < plan.lay.n_blks && (#[trigger] g.epi_store_retired[blk])
                && g.epi_store_ev_base[blk] <= i < g.epi_store_ev_base[blk] + 4096,
        PrefetchFlavor::MmaScalarEpi { .. } => exists|k: int|
            0 <= k < g.scalar_stored[t] && (#[trigger] g.scalar_ev_idx[t][k]) == i,
    }
}

pub(super) open spec fn pf_tile_addr(rc: PfRingCtx, a: int) -> bool {
    exists|r: int, c: int|
        0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n && a == #[trigger] pf_out_cell_addr(
            rc,
            (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
            (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
        )
}

pub(super) proof fn lemma_pf_write_events(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_events_inv(se, plan, gp.g, sp.pre),
        se.rc.lay == plan.lay,
        0 <= t < se.rc.lay.num_threads,
        sp.post.pending_loads.len() == 0,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads && u != t ==> (#[trigger] sp.post.events[u])
                == sp.pre.events[u],
        forall|i: int|
            0 <= i < sp.pre.events[t].len() ==> (#[trigger] sp.post.events[t][i])
                == sp.pre.events[t][i],
        forall|u: int, i: int|
            0 <= u < se.rc.lay.num_threads && 0 <= i < sp.pre.events[u].len()
                && #[trigger] pf_write_owner(gp.g, plan, u, i) ==> pf_write_owner(
                gp.g2,
                plan,
                u,
                i,
            ),
        forall|i: int|
            sp.pre.events[t].len() <= i < sp.post.events[t].len() ==> {
                let e = #[trigger] sp.post.events[t][i];
                e.is_write && valid_event_data(e) && pf_write_owner(gp.g2, plan, t, i)
            },
        forall|x: int|
            (#[trigger] sp.post.global_ideal.dom().contains(x))
                && !sp.pre.global_ideal.dom().contains(x) ==> pf_tile_addr(se.rc, x),
        gp.g2.scalar_stored[t] > 0 || exists|blk: int|
            0 <= blk < se.rc.lay.n_blks && #[trigger] gp.g2.epi_store_retired[blk],
    ensures
        pf_events_inv(se, plan, gp.g2, sp.post),
{
    let rc = se.rc;
    let a = sp.pre;
    let b = sp.post;
    reveal(pf_events_inv);
    assert forall|u: int, i: int|
        0 <= u < rc.lay.num_threads && 0 <= i < b.events[u].len() implies {
        let e = #[trigger] b.events[u][i];
        &&& valid_event_data(e)
        &&& if !e.is_write {
            exists|rb: u32, rp: Shape|
                rb != rc.lay.out_buf && readable_buffer(&rc.s, rb as int) && event_at(
                    &rc.s,
                    &rc.inp,
                    rc.ctx0,
                    e,
                    rb,
                    rp,
                )
        } else {
            pf_write_owner(gp.g2, plan, u, i)
        }
    } by {
        if i < a.events[u].len() {
            assert(b.events[u][i] == a.events[u][i]);
            assert(a.events[u][i].is_write ==> pf_write_owner(gp.g, plan, u, i));
        } else {
            assert(u == t);
        }
    }
    assert forall|x: int| #[trigger] b.global_ideal.dom().contains(x) implies pf_tile_addr(
        rc,
        x,
    ) by {
        if a.global_ideal.dom().contains(x) {
            assert(pf_tile_addr(rc, x));
        }
    }
}

pub(super) proof fn lemma_pf_write_finish(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, t),
        pf_write_frame(sp),
        pf_epi_mem_frame(se.rc, sp),
        cta_threads_well_formed(sp.post),
        gp.g2 == (PrefetchGhost {
            epi_store_retired: gp.g2.epi_store_retired,
            epi_store_ev_base: gp.g2.epi_store_ev_base,
            scalar_stored: gp.g2.scalar_stored,
            scalar_ev_idx: gp.g2.scalar_ev_idx,
            ..gp.g
        }),
        forall|u: int|
            0 <= u < se.contexts.len() ==> {
                let x = sp.pre.threads[u];
                let y = #[trigger] sp.post.threads[u];
                &&& y.f == x.f && y.r == x.r && y.rd == x.rd && y.p == x.p
                &&& (y.pc == x.pc || (u == t && y.pc == x.pc + 1 && y.pc <= plan.ret_pc
                    && pf_sym_subsumes(plan.sym_at@[x.pc as int], plan.sym_at@[y.pc as int])))
            },
    ensures
        pf_ctrl_inv(se, plan, gp.g2, sp.post),
        pf_acc_inv(se, plan, gp.g2, sp.post),
        pf_sym_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_epi_entry(se, p, plan, gp.g, sp.pre, t);
    lemma_pf_write_ring(se.rc, gp.g.ring, sp);
    assert(gp.g2.th_ew_passed.len() == se.contexts.len()) by {
        reveal(pf_ctrl_inv);
    }
    assert(pf_epi_progress(se, plan, gp, sp));
    lemma_pf_epi_frame(se, p, plan, gp, sp, t);
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
}

} // verus!
