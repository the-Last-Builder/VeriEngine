//! Terminal return PCs and the two maps between in-tile cells and store events.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_terminal_grid::*;
use crate::tiled::ctx::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::tensor::Shape;
use vstd::prelude::*;

verus! {

/// All store sites precede the unique return in the checked prefix.
proof fn lemma_pf_all_scalar_sites(sites: Seq<PfScalarStoreSite>, pc: nat)
    requires
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc < pc,
    ensures
        pf_scalar_before(sites, pc) == sites.len(),
    decreases sites.len(),
{
    if sites.len() > 0 {
        let prev = sites.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies (#[trigger] prev[k]).pc < pc by {
            assert(prev[k] == sites[k]);
        }
        lemma_pf_all_scalar_sites(prev, pc);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

pub(super) open spec fn pf_returned(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let lay = plan.lay;
    &&& se.rc.lay == lay
    &&& pf_terminal_layout(lay)
    &&& (plan.flavor is WgmmaTmaEpi) == lay.is_tma_epi()
    &&& pf_cta_inv(se, plan, g, st)
    &&& st.events.len() == lay.num_threads
    &&& (forall|t: int| 0 <= t < lay.num_threads ==> (#[trigger] st.threads[t]).pc == plan.ret_pc)
    &&& if lay.is_tma_epi() {
        forall|b: int| 0 <= b < lay.n_blks ==> #[trigger] g.epi_store_retired[b]
    } else {
        forall|t: int| 0 <= t < 32 ==> #[trigger] g.scalar_stored[t] == 32
    }
}

proof fn lemma_pf_final_pc(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    c: int,
    g: PrefetchGhost,
    st: CtaState,
)
    requires
        pf_plan_valid(plan, &vc.s, &vc.p, &vc.l, vc.lines()),
        cta_terminal(vc.lines(), st),
        pf_ctrl_inv(pf_cta_env(vc, plan, c), plan, g, st),
    ensures
        st.events.len() == plan.lay.num_threads,
        forall|t: int|
            0 <= t < plan.lay.num_threads ==> (#[trigger] st.threads[t]).pc == plan.ret_pc,
{
    let n = plan.lay.num_threads;
    assert(st.threads.len() == n && st.events.len() == n && (forall|t: int|
        0 <= t < n ==> (#[trigger] st.threads[t]).pc <= plan.ret_pc)) by {
        reveal(pf_ctrl_inv);
    }
    assert forall|t: int| 0 <= t < n implies (#[trigger] st.threads[t]).pc == plan.ret_pc by {
        let pc = st.threads[t].pc;
        assert(vc.lines()[pc as int] is Ret);
        if pc < plan.ret_pc {
            reveal(PrefetchPlan::geo_valid);
            assert(false);
        }
    }
}

pub(super) proof fn lemma_pf_returned(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    c: int,
    g: PrefetchGhost,
    st: CtaState,
)
    requires
        pf_plan_valid(plan, &vc.s, &vc.p, &vc.l, vc.lines()),
        pf_terminal_grid(vc, plan),
        cta_terminal(vc.lines(), st),
        pf_cta_inv(pf_cta_env(vc, plan, c), plan, g, st),
    ensures
        pf_returned(pf_cta_env(vc, plan, c), plan, g, st),
{
    lemma_pf_final_pc(vc, plan, c, g, st);
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { epi_bulk_wait_pc, .. } => {
            assert(epi_bulk_wait_pc < plan.ret_pc) by {
                reveal(pf_epi_valid);
            }
            assert(st.threads[0].pc == plan.ret_pc);
            assert(g.epi_waited && (forall|b: int|
                0 <= b < plan.lay.n_blks ==> #[trigger] g.epi_store_retired[b])) by {
                reveal(pf_epi_tma_stores_inv);
            }
        },
        PrefetchFlavor::MmaScalarEpi { store_sites, .. } => {
            assert(store_sites@.len() == 32 && (forall|k: int|
                0 <= k < 32 ==> (#[trigger] store_sites@[k]).pc < plan.ret_pc)) by {
                reveal(pf_epi_valid);
            }
            lemma_pf_all_scalar_sites(store_sites@, plan.ret_pc as nat);
            assert forall|t: int| 0 <= t < 32 implies #[trigger] g.scalar_stored[t] == 32 by {
                assert(st.threads[t].pc == plan.ret_pc);
                reveal(pf_epi_scalar_inv);
            }
        },
    }
}

/// The issuer and index in its event list. TMA blocks may retire in any order.
pub open spec fn pf_local_owner(lay: PrefetchLayout, g: PrefetchGhost, r: int, j: int) -> (
    int,
    int,
) {
    if lay.is_tma_epi() {
        (0int, g.epi_store_ev_base[j / 64] as int + (64 * r + j % 64))
    } else {
        let (t, k) = pf_local_coord_owner(lay, r, j);
        (t, g.scalar_ev_idx[t][k as int])
    }
}

pub open spec fn pf_owner_of(lay: PrefetchLayout, ghosts: Seq<PrefetchGhost>, pos: Shape) -> (
    int,
    int,
    int,
) {
    let c = pf_output_cta(lay, pos);
    let (t, i) = pf_local_owner(
        lay,
        ghosts[c],
        pos[0] % (lay.tile_m as int),
        pos[1] % (lay.tile_n as int),
    );
    (c, t, i)
}

pub(super) open spec fn pf_stored_cell(
    se: PfStepEnv,
    g: PrefetchGhost,
    st: CtaState,
    r: int,
    j: int,
) -> bool {
    let rc = se.rc;
    let (t, i) = pf_local_owner(rc.lay, g, r, j);
    let e = st.events[t][i];
    let addr = pf_local_addr(rc, r, j);
    &&& 0 <= t < rc.lay.num_threads
    &&& 0 <= i < st.events[t].len()
    &&& e.is_write && e.addr == addr && e.width == 2
    &&& st.global_ideal.dom().contains(addr)
    &&& pf_out_cell_ok(rc, pf_tile_pos(rc, r, j), e.bytes, st.global_ideal[addr])
}

pub(super) proof fn lemma_pf_stored_cell(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    r: int,
    j: int,
)
    requires
        pf_returned(se, plan, g, st),
        pf_in_tile(se.rc, r, j),
    ensures
        pf_stored_cell(se, g, st, r, j),
{
    let rc = se.rc;
    let lay = rc.lay;
    let a = pf_local_addr(rc, r, j);
    if lay.is_tma_epi() {
        let blk = j / 64;
        let k = 64 * r + j % 64;
        let base = g.epi_store_ev_base[blk];
        assert(0 <= blk < lay.n_blks && 0 <= k < 4096 && g.epi_store_retired[blk]);
        assert(k / 64 == r && 64 * blk + k % 64 == j);
        let e = st.events[0][base as int + k];
        reveal(pf_epi_tma_stores_inv);
        assert(base + 4096 <= st.events[0].len());
        assert(e.is_write && e.addr == a && e.width == 2);
        assert(pf_out_cell_ok(rc, pf_tile_pos(rc, r, j), e.bytes, st.global_ideal[a]));
    } else {
        lemma_pf_local_coord_bijection(lay, r, j);
        let (t, k) = pf_local_coord_owner(lay, r, j);
        assert(g.scalar_stored[t] == 32);
        assert(pf_out_coord(lay, rc.ctx0, t, k) == (pf_row(rc, r), pf_col(rc, j)));
        let i = g.scalar_ev_idx[t][k as int];
        reveal(pf_epi_scalar_inv);
        assert(0 <= i < st.events[t].len());
        assert(st.events[t][i].addr == a);
    }
}

/// Lift the adjacent scalar-store order to any two indices on one thread.
proof fn lemma_pf_index_order(indices: Seq<int>, i: int, j: int)
    requires
        0 <= i < j < indices.len(),
        forall|k: int| 0 < k < indices.len() ==> indices[k - 1] < #[trigger] indices[k],
    ensures
        indices[i] < indices[j],
    decreases j,
{
    if i + 1 < j {
        lemma_pf_index_order(indices, i, j - 1);
    }
}

/// An event can occur in only one retired interval or one scalar store slot.
proof fn lemma_pf_local_owner_unique(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    x: (int, int),
    y: (int, int),
)
    requires
        pf_returned(se, plan, g, st),
        pf_in_tile(se.rc, x.0, x.1),
        pf_in_tile(se.rc, y.0, y.1),
        pf_local_owner(plan.lay, g, x.0, x.1) == pf_local_owner(plan.lay, g, y.0, y.1),
    ensures
        x == y,
{
    let lay = plan.lay;
    if lay.is_tma_epi() {
        let b = x.1 / 64;
        let d = y.1 / 64;
        assert(0 <= b < lay.n_blks && 0 <= d < lay.n_blks);
        assert(g.epi_store_retired[b] && g.epi_store_retired[d]);
        assert(b == d) by {
            if b != d {
                reveal(pf_epi_tma_stores_inv);
                assert(g.epi_store_ev_base[b] + 4096 <= g.epi_store_ev_base[d]
                    || g.epi_store_ev_base[d] + 4096 <= g.epi_store_ev_base[b]);
            }
        }
        assert(64 * x.0 + x.1 % 64 == 64 * y.0 + y.1 % 64);
    } else {
        lemma_pf_local_coord_bijection(lay, x.0, x.1);
        lemma_pf_local_coord_bijection(lay, y.0, y.1);
        let (t, i) = pf_local_coord_owner(lay, x.0, x.1);
        let (u, j) = pf_local_coord_owner(lay, y.0, y.1);
        let indices = g.scalar_ev_idx[t];
        assert(t == u && indices[i as int] == indices[j as int]);
        assert(g.scalar_stored[t] == 32 && indices.len() == 32);
        assert forall|k: int| 0 < k < indices.len() implies indices[k - 1]
            < #[trigger] indices[k] by {
            reveal(pf_epi_scalar_inv);
            assert(indices[k] == g.scalar_ev_idx[t][k]);
        }
        if i < j {
            lemma_pf_index_order(indices, i as int, j as int);
        } else if j < i {
            lemma_pf_index_order(indices, j as int, i as int);
        }
        assert(i == j);
    }
}

/// Invert the recorded block interval or scalar index for an arbitrary write.
/// The coordinate inverse recovers the very same event, even for reordered blocks.
pub(super) proof fn lemma_pf_write_cell(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    t: int,
    i: int,
) -> (cell: (int, int))
    requires
        pf_returned(se, plan, g, st),
        0 <= t < plan.lay.num_threads,
        0 <= i < st.events[t].len(),
        st.events[t][i].is_write,
    ensures
        pf_in_tile(se.rc, cell.0, cell.1),
        pf_local_owner(plan.lay, g, cell.0, cell.1) == (t, i),
        forall|r: int, j: int|
            pf_in_tile(se.rc, r, j) && #[trigger] pf_local_owner(plan.lay, g, r, j) == (t, i) ==> (
                r,
                j,
            ) == cell,
{
    let lay = plan.lay;
    let cell = if lay.is_tma_epi() {
        assert(t == 0 && exists|b: int|
            0 <= b < lay.n_blks && (#[trigger] g.epi_store_retired[b]) && g.epi_store_ev_base[b]
                <= i < g.epi_store_ev_base[b] + 4096) by {
            reveal(pf_events_inv);
        }
        let b = choose|b: int|
            0 <= b < lay.n_blks && (#[trigger] g.epi_store_retired[b]) && g.epi_store_ev_base[b]
                <= i < g.epi_store_ev_base[b] + 4096;
        let k = i - g.epi_store_ev_base[b];
        let j = 64 * b + k % 64;
        assert(j / 64 == b && 64 * (k / 64) + j % 64 == k);
        (k / 64, j)
    } else {
        assert(exists|k: int|
            0 <= k < g.scalar_stored[t] && (#[trigger] g.scalar_ev_idx[t][k]) == i) by {
            reveal(pf_events_inv);
        }
        let k = choose|k: int|
            0 <= k < g.scalar_stored[t] && (#[trigger] g.scalar_ev_idx[t][k]) == i;
        assert(g.scalar_stored[t] == 32);
        lemma_pf_local_coord_injective(lay, t, k as nat);
        pf_acc_local_coord(lay, t, k as nat)
    };
    assert forall|r: int, j: int|
        pf_in_tile(se.rc, r, j) && #[trigger] pf_local_owner(lay, g, r, j) == (t, i) implies (r, j)
        == cell by {
        lemma_pf_local_owner_unique(se, plan, g, st, (r, j), cell);
    }
    cell
}

} // verus!
