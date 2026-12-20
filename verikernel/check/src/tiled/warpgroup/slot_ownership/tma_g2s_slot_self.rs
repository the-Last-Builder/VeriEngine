//! Async TMA G2S `pending_loads` and single-slot (`wg_slot_clause`) projectors and
//! self-slot (`s0 == si`) preservation -- zero `reveal(wg_slots_inv)` mixed with
//! `pending_loads` or disjointness quantifiers (`<= 6` args/fn).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::tma_helpers::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::launch::placement;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Bundled G2S service step state for `<= 4`-arg single-slot preservation lemmas.
pub ghost struct G2sStep {
    pub pre: CtaState,
    pub post: CtaState,
    pub g: WgGhost,
    pub g2: WgGhost,
    pub idx: int,
    pub si: nat,
}

/// Compute the post-service `SlotPhase` for slot `si` after servicing `chunk` bytes of `is_a`.
pub open spec fn g2s_next_slot(
    old_slot: SlotPhase,
    cth: nat,
    is_a: bool,
    rem_zero: bool,
) -> SlotPhase {
    match old_slot {
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let na = a_done || (rem_zero && is_a);
            let nb = b_done || (rem_zero && !is_a);
            if rem_zero && tx_funded && na && nb {
                SlotPhase::Readable { epoch, arrived: Seq::new(cth, |_i: int| false) }
            } else {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done: na, b_done: nb, tx_funded }
            }
        },
        other => other,
    }
}

/// Opaque single-trigger SMEM metadata framing for a `rem == 0` TMA G2S completion.
#[verifier::opaque]
pub open spec fn g2s_rem0_smem_meta(pre: CtaState, post: CtaState, idx: int) -> bool {
    let ld = pre.pending_loads[idx];
    let lo = ld.smem_addr;
    let hi = ld.smem_addr + (ld.total_bytes as int);
    &&& (forall|a: int|
        !(lo <= a < hi) ==> #[trigger] post.smem.dom().contains(a) == pre.smem.dom().contains(a))
    &&& (forall|a: int|
        !(lo <= a < hi) && pre.smem.dom().contains(a) ==> (#[trigger] post.smem[a]) == pre.smem[a])
    &&& (forall|a: int|
        !(lo <= a < hi) ==> #[trigger] post.smem_ideal.dom().contains(a)
            == pre.smem_ideal.dom().contains(a))
    &&& (forall|a: int|
        !(lo <= a < hi) && pre.smem_ideal.dom().contains(a) ==> (#[trigger] post.smem_ideal[a])
            == pre.smem_ideal[a])
    &&& (forall|a: int| #[trigger]
        post.smem_last_write.dom().contains(a) == (!(lo <= a < hi)
            && pre.smem_last_write.dom().contains(a)))
    &&& (forall|a: int|
        !(lo <= a < hi) && pre.smem_last_write.dom().contains(a) ==> (
        #[trigger] post.smem_last_write[a]) == pre.smem_last_write[a])
    &&& (forall|a: int| #[trigger]
        post.smem_last_reads.dom().contains(a) == (!(lo <= a < hi)
            && pre.smem_last_reads.dom().contains(a)))
    &&& (forall|a: int|
        !(lo <= a < hi) && pre.smem_last_reads.dom().contains(a) ==> (
        #[trigger] post.smem_last_reads[a]) == pre.smem_last_reads[a])
    &&& (forall|a: int| #[trigger]
        post.smem_unpublished_generic.dom().contains(a) == (!(lo <= a < hi)
            && pre.smem_unpublished_generic.dom().contains(a)))
    &&& (forall|a: int|
        !(lo <= a < hi) && pre.smem_unpublished_generic.dom().contains(a) ==> (
        #[trigger] post.smem_unpublished_generic[a]) == pre.smem_unpublished_generic[a])
    &&& (forall|a: int| #[trigger]
        post.smem_tma_sync.dom().contains(a) == ((lo <= a < hi) || pre.smem_tma_sync.dom().contains(
            a,
        )))
    &&& (forall|a: int|
        (lo <= a < hi || pre.smem_tma_sync.dom().contains(a)) ==> (#[trigger] post.smem_tma_sync[a])
            == if lo <= a < hi {
            (ld.mbar_addr, ld.generation)
        } else {
            pre.smem_tma_sync[a]
        })
}

/// Existential-free structural summary of one `cta_step_tma_service` transition.
pub open spec fn g2s_slots_step(pre: CtaState, post: CtaState, idx: int) -> bool {
    0 <= idx < pre.pending_loads.len() && {
        let ld = pre.pending_loads[idx];
        let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
        &&& pre.barriers.dom().contains(ld.mbar_addr)
        &&& pre.barriers[ld.mbar_addr].generation == ld.generation
        &&& post.barriers.dom() == pre.barriers.dom()
        &&& (forall|a: int|
            a != ld.mbar_addr && pre.barriers.dom().contains(a) ==> (#[trigger] post.barriers[a])
                == pre.barriers[a])
        &&& post.threads == pre.threads
        &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
        &&& post.barrier_phase_tma == pre.barrier_phase_tma
        &&& post.tma_acquired == pre.tma_acquired
        &&& post.vclock == pre.vclock
        &&& post.pending_stores == pre.pending_stores
        &&& post.pending_wgmmas == pre.pending_wgmmas
        &&& if rem_zero {
            let chunk = ld.remaining_bytes as u32;
            &&& ld.remaining_bytes <= 1048575 && ld.remaining_bytes > 0
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
            &&& post.barriers[ld.mbar_addr] == phase::change(
                pre.barriers[ld.mbar_addr],
                phase::Change::Complete(chunk),
            )->Some_0
            &&& post.pending_loads == pre.pending_loads.remove(idx)
            &&& g2s_rem0_smem_meta(pre, post, idx)
        } else {
            &&& post.pending_loads.len() == pre.pending_loads.len()
            &&& (forall|i: int|
                0 <= i < pre.pending_loads.len() && i != idx ==> (#[trigger] post.pending_loads[i])
                    == pre.pending_loads[i])
            &&& post.pending_loads[idx] == PendingTmaLoad {
                remaining_bytes: post.pending_loads[idx].remaining_bytes,
                ..ld
            }
            &&& 0 < post.pending_loads[idx].remaining_bytes < ld.remaining_bytes
            &&& ld.remaining_bytes - post.pending_loads[idx].remaining_bytes <= 1048575
            &&& {
                let chunk = (ld.remaining_bytes - post.pending_loads[idx].remaining_bytes) as u32;
                &&& phase::change(
                    pre.barriers[ld.mbar_addr],
                    phase::Change::Complete(chunk),
                ) is Some
                &&& post.barriers[ld.mbar_addr] == phase::change(
                    pre.barriers[ld.mbar_addr],
                    phase::Change::Complete(chunk),
                )->Some_0
            }
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write
            &&& post.smem_last_reads == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
        }
    }
}

/// Pure tile-loading summary across one `cta_step_tma_service` transition.
pub open spec fn g2s_tiles_preserved(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    idx: int,
) -> bool {
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
    &&& (forall|k_o: nat|
        (!rem_zero || ld.smem_addr != lay.slot_a_addr(&ctx.l, ctx.place(), k_o % stgs))
            && #[trigger] wg_tile_a_loaded(ctx, plan, k_o, pre) ==> wg_tile_a_loaded(
            ctx,
            plan,
            k_o,
            post,
        ))
    &&& (forall|k_o: nat|
        (!rem_zero || ld.smem_addr != lay.slot_b_addr(&ctx.l, ctx.place(), k_o % stgs))
            && #[trigger] wg_tile_b_loaded(ctx, plan, k_o, pre) ==> wg_tile_b_loaded(
            ctx,
            plan,
            k_o,
            post,
        ))
    &&& (rem_zero ==> forall|si: nat|
        si < stgs && ld.mbar_addr == #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si) ==> {
            let k = ld.generation * stgs + si;
            &&& (ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si) ==> wg_tile_a_loaded(
                ctx,
                plan,
                k,
                post,
            ))
            &&& (ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si) ==> wg_tile_b_loaded(
                ctx,
                plan,
                k,
                post,
            ))
        })
}

/// Scalar intra-slot disjointness facts for slot `si`.
pub open spec fn g2s_self_disjoint(ctx: WgCtx, plan: WgPlan, si: nat) -> bool {
    let lay = plan.layout;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    &&& fm != em && sa != sb && lay.a_bytes > 0 && lay.b_bytes > 0
    &&& (sa + (lay.a_bytes as int) <= sb || sb + (lay.b_bytes as int) <= sa)
}

/// Scalar cross-slot disjointness facts between distinct slots `si != s0`.
pub open spec fn g2s_other_disjoint(ctx: WgCtx, plan: WgPlan, si: nat, s0: nat) -> bool {
    let lay = plan.layout;
    let fm_i = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa_i = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb_i = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let fm_0 = lay.full_bar_addr(&ctx.l, ctx.place(), s0);
    let em_0 = lay.empty_bar_addr(&ctx.l, ctx.place(), s0);
    let sa_0 = lay.slot_a_addr(&ctx.l, ctx.place(), s0);
    let sb_0 = lay.slot_b_addr(&ctx.l, ctx.place(), s0);
    &&& fm_0 != fm_i && em_0 != fm_i
    &&& sa_0 != sa_i && sa_0 != sb_i && sb_0 != sa_i && sb_0 != sb_i
    &&& (sa_0 + (lay.a_bytes as int) <= sa_i || sa_i + (lay.a_bytes as int) <= sa_0)
    &&& (sa_0 + (lay.a_bytes as int) <= sb_i || sb_i + (lay.b_bytes as int) <= sa_0)
    &&& (sb_0 + (lay.b_bytes as int) <= sa_i || sa_i + (lay.a_bytes as int) <= sb_0)
    &&& (sb_0 + (lay.b_bytes as int) <= sb_i || sb_i + (lay.b_bytes as int) <= sb_0)
}

/// Isolated `pending_loads` clauses of `wg_slots_inv` (open so `spinoff-all` splits its 3 conjuncts).
pub open spec fn wg_pending_loads_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    &&& g.slots.len() == stgs
    &&& (forall|i: int, j: int|
        #![trigger st.pending_loads[i], st.pending_loads[j]]
        0 <= i < j < st.pending_loads.len() ==> st.pending_loads[i].smem_addr
            != st.pending_loads[j].smem_addr)
    &&& (forall|i: int|
        0 <= i < st.pending_loads.len() ==> {
            let ld = #[trigger] st.pending_loads[i];
            exists|si: nat|
                #![trigger g.slots[si as int]]
                si < stgs && match g.slots[si as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                        let k = epoch * stgs + si;
                        &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(
                            &ctx.l,
                            ctx.place(),
                            si,
                        )
                        &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                        &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                            == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                            == lay.a_bytes as nat && ld.coords == seq![
                            (k as int) * (lay.tile_k as int),
                            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                        ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                            == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                            == lay.b_bytes as nat && ld.coords == seq![
                            (k as int) * (lay.tile_k as int),
                            (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                        ]))
                    },
                    _ => false,
                }
        })
}

/// Single-slot body of `wg_slots_inv` for one concrete slot `si` (opaque to prevent
/// duplicating the per-slot quantifier tree when projecting/assembling `wg_slots_inv`).
#[verifier::opaque]
pub open spec fn wg_slot_clause(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    si: nat,
) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let n = ctx.n_threads();
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let fb = st.barriers[fm];
    let eb = st.barriers[em];
    &&& fb.address == fm && fb.expected == 1
    &&& eb.address == em && eb.expected == cth && eb.debt == 0
    &&& (forall|ep: nat|
        #![trigger st.barrier_phase_vclock.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep))]
        #![trigger st.barrier_phase_tma.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep))]
        ep < eb.generation ==> {
            let key = (em, ep);
            &&& st.barrier_phase_vclock.dom().contains(key) && st.barrier_phase_vclock[key].len()
                == n
            &&& st.barrier_phase_tma.dom().contains(key) && tma_has_acquired(
                st.barrier_phase_tma[key],
                fm,
                ep,
            )
        })
    &&& (forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
            ==> !#[trigger] st.smem_last_write.dom().contains(a)
            && !st.smem_unpublished_generic.dom().contains(a))
    &&& match g.slots[si as int] {
        SlotPhase::Empty { epoch } => {
            &&& fb.generation == epoch && fb.pending == 1 && fb.debt == 0 && fb.observed
            &&& eb.generation == epoch && eb.pending == cth && (epoch == 0 ==> eb.observed)
            &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == epoch
            &&& (forall|ct: int|
                0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g, st, ct), stgs, si) == epoch)
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) ==> {
                    &&& (epoch == 0 ==> !#[trigger] st.smem_tma_sync.dom().contains(a)
                        && !st.smem_last_reads.dom().contains(a))
                    &&& (st.smem_tma_sync.dom().contains(a) ==> st.smem_tma_sync[a].0 == fm
                        && st.smem_tma_sync[a].1 < epoch)
                    &&& (st.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|r: nat|
                     #[trigger]
                        st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                            && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                            em,
                            (epoch - 1) as nat,
                        )][r as int])
                })
        },
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let k = epoch * stgs + si;
            &&& a_issued && (a_done ==> a_issued) && (b_done ==> b_issued) && (tx_funded
                ==> b_issued)
            &&& !(a_done && b_done && tx_funded)
            &&& fb.generation == epoch && eb.generation == epoch && eb.pending == cth && eb.observed
            &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == if tx_funded {
                epoch + 1
            } else {
                epoch
            }
            &&& (!tx_funded ==> g.prod_iter[0] < lay.trips() && si == g.prod_iter[0] % stgs && ((
            st.threads[0].pc == pcs.prod_tma_b_pc && !b_issued) || (st.threads[0].pc
                == pcs.prod_tx_pc && b_issued)))
            &&& (forall|ct: int|
                0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g, st, ct), stgs, si) == epoch)
            &&& (a_done ==> wg_tile_a_loaded(ctx, plan, k, st))
            &&& (b_done ==> wg_tile_b_loaded(ctx, plan, k, st))
            &&& (a_issued && !a_done ==> exists|ia: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa)
            &&& (b_issued && !b_done ==> exists|ib: int|
                0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                    == sb)
            &&& (forall|ia: int, ib: int|
                #![trigger st.pending_loads[ia], st.pending_loads[ib]]
                ((a_issued && !a_done) ==> (0 <= ia < st.pending_loads.len()
                    && st.pending_loads[ia].smem_addr == sa)) && ((b_issued && !b_done) ==> (0 <= ib
                    < st.pending_loads.len() && st.pending_loads[ib].smem_addr == sb)) ==> {
                    let rem_a: nat = if !a_issued {
                        lay.a_bytes as nat
                    } else if a_done {
                        0nat
                    } else {
                        st.pending_loads[ia].remaining_bytes
                    };
                    let rem_b: nat = if !b_issued {
                        lay.b_bytes as nat
                    } else if b_done {
                        0nat
                    } else {
                        st.pending_loads[ib].remaining_bytes
                    };
                    if !tx_funded {
                        fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int) - (
                        rem_a as int)) + ((lay.b_bytes as int) - (rem_b as int)))
                    } else {
                        fb.pending == 0 && fb.debt == (rem_a as int) + (rem_b as int) && fb.debt > 0
                    }
                })
            &&& (forall|a: int|
                sa <= a < sa + (lay.a_bytes as int) ==> {
                    &&& (a_done ==> !#[trigger] st.smem_last_reads.dom().contains(a))
                    &&& (!a_done ==> (epoch == 0 ==> !st.smem_tma_sync.dom().contains(a)
                        && !st.smem_last_reads.dom().contains(a)) && (
                    st.smem_tma_sync.dom().contains(a) ==> st.smem_tma_sync[a].0 == fm
                        && st.smem_tma_sync[a].1 < epoch) && (st.smem_last_reads.dom().contains(a)
                        ==> epoch > 0 && forall|r: nat| #[trigger]
                        st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                            && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                            em,
                            (epoch - 1) as nat,
                        )][r as int]))
                })
            &&& (forall|a: int|
                sb <= a < sb + (lay.b_bytes as int) ==> {
                    &&& (b_done ==> !#[trigger] st.smem_last_reads.dom().contains(a))
                    &&& (!b_done ==> (epoch == 0 ==> !st.smem_tma_sync.dom().contains(a)
                        && !st.smem_last_reads.dom().contains(a)) && (
                    st.smem_tma_sync.dom().contains(a) ==> st.smem_tma_sync[a].0 == fm
                        && st.smem_tma_sync[a].1 < epoch) && (st.smem_last_reads.dom().contains(a)
                        ==> epoch > 0 && forall|r: nat| #[trigger]
                        st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                            && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                            em,
                            (epoch - 1) as nat,
                        )][r as int]))
                })
        },
        SlotPhase::Readable { epoch, arrived } => {
            let k = epoch * stgs + si;
            let rem = wg_count_false(arrived);
            &&& arrived.len() == cth && rem > 0
            &&& fb.generation == epoch + 1 && fb.pending == 1 && fb.debt == 0
            &&& eb.generation == epoch && eb.pending == rem && eb.observed
            &&& wg_tile_a_loaded(ctx, plan, k, st) && wg_tile_b_loaded(ctx, plan, k, st)
            &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == epoch + 1
            &&& (forall|ct: int|
                0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g, st, ct), stgs, si)
                    == if arrived[ct] {
                    epoch + 1
                } else {
                    epoch
                })
            &&& (rem < cth ==> st.barrier_phase_vclock.dom().contains((em, epoch))
                && st.barrier_phase_tma.dom().contains((em, epoch)) && tma_has_acquired(
                st.barrier_phase_tma[(em, epoch)],
                fm,
                epoch,
            ))
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] st.smem_last_reads.dom().contains(a) ==> forall|r: nat|
                 #[trigger]
                    st.smem_last_reads[a].dom().contains(r) ==> 128 <= (r as int) < n
                        && if arrived[(r as int) - 128] {
                        st.barrier_phase_vclock.dom().contains((em, epoch))
                            && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                            em,
                            epoch,
                        )][r as int]
                    } else {
                        st.smem_last_reads[a][r] <= st.vclock[r as int][r as int]
                    })
        },
    }
}

/// Isolated intra-slot span and barrier disjointness for a single slot `si`.
pub proof fn lemma_g2s_self_slot_disjoint(ctx: WgCtx, plan: WgPlan, si: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        si < plan.layout.stages as nat,
    ensures
        g2s_self_disjoint(ctx, plan, si),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    let lay = plan.layout;
    assert(lay.a_bytes > 0 && lay.b_bytes > 0) by (nonlinear_arith)
        requires
            lay.tile_m >= 64 && lay.tile_n >= 32 && lay.tile_k >= 16,
            lay.a_bytes as int == 2 * (lay.tile_m as int) * (lay.tile_k as int),
            lay.b_bytes as int == 2 * (lay.tile_n as int) * (lay.tile_k as int),
    ;
    assert(placement::general_admissible(&ctx.l, ctx.place())) by {
        reveal(WgCtx::wf);
    };
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let _ = (
        lay.full_bar_addr(&ctx.l, ctx.place(), si),
        lay.empty_bar_addr(&ctx.l, ctx.place(), si),
        lay.slot_a_addr(&ctx.l, ctx.place(), si),
        lay.slot_b_addr(&ctx.l, ctx.place(), si),
    );
}

/// Isolated cross-slot span and barrier disjointness for two distinct slots `si != s0`.
pub proof fn lemma_g2s_other_slot_disjoint(ctx: WgCtx, plan: WgPlan, si: nat, s0: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        si < plan.layout.stages as nat && s0 < plan.layout.stages as nat && s0 != si,
    ensures
        g2s_other_disjoint(ctx, plan, si, s0),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    let lay = plan.layout;
    assert(lay.a_bytes > 0 && lay.b_bytes > 0) by (nonlinear_arith)
        requires
            lay.tile_m >= 64 && lay.tile_n >= 32 && lay.tile_k >= 16,
            lay.a_bytes as int == 2 * (lay.tile_m as int) * (lay.tile_k as int),
            lay.b_bytes as int == 2 * (lay.tile_n as int) * (lay.tile_k as int),
    ;
    assert(placement::general_admissible(&ctx.l, ctx.place())) by {
        reveal(WgCtx::wf);
    };
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let _ = (
        lay.full_bar_addr(&ctx.l, ctx.place(), si),
        lay.slot_a_addr(&ctx.l, ctx.place(), si),
        lay.slot_b_addr(&ctx.l, ctx.place(), si),
        lay.full_bar_addr(&ctx.l, ctx.place(), s0),
        lay.empty_bar_addr(&ctx.l, ctx.place(), s0),
        lay.slot_a_addr(&ctx.l, ctx.place(), s0),
        lay.slot_b_addr(&ctx.l, ctx.place(), s0),
    );
}

/// A nonempty queue has a filling slot. Keeping its index in scope lets
/// the nested load/slot quantifiers instantiate in either direction.
pub(crate) proof fn lemma_filling_witness(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
) -> (si: nat)
    requires
        st.pending_loads.len() > 0,
        (g.bar_done && wg_slots_inv(ctx, plan, st, g)) || wg_pending_loads_inv(ctx, plan, st, g),
    ensures
        si < plan.layout.stages as nat,
        g.slots[si as int] is Filling,
{
    reveal(wg_slots_inv);
    assert(st.pending_loads[0].issuer == 0);
    choose|i: nat| i < plan.layout.stages as nat && (#[trigger] g.slots[i as int]) is Filling
}

/// Project the queue without unfolding the geometry of individual slots.
pub proof fn lemma_project_pending_loads_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        g.bar_done,
        wg_slots_inv(ctx, plan, st, g),
    ensures
        wg_pending_loads_inv(ctx, plan, st, g),
{
    hide(super::super::WgLayout::full_bar_addr);
    hide(super::super::WgLayout::empty_bar_addr);
    hide(super::super::WgLayout::slot_a_addr);
    hide(super::super::WgLayout::slot_b_addr);
    hide(super::super::WgCtx::place);
    hide(super::super::WgCtx::ctx0);
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    if st.pending_loads.len() > 0 {
        lemma_filling_witness(ctx, plan, st, g);
    }
    reveal(wg_slots_inv);
}

/// Project `wg_slot_clause` for one slot `si` out of `wg_slots_inv`.
pub proof fn lemma_project_slot_clause(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, si: nat)
    requires
        g.bar_done,
        wg_slots_inv(ctx, plan, st, g),
        si < plan.layout.stages as nat,
    ensures
        wg_slot_clause(ctx, plan, st, g, si),
{
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    let lay = plan.layout;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    match g.slots[si as int] {
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            assert(a_issued && !a_done ==> exists|ia: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa) by {
                reveal(wg_slots_inv);
                let _ = fm;
            };
            assert(b_issued && !b_done ==> exists|ib: int|
                0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                    == sb) by {
                reveal(wg_slots_inv);
                let _ = fm;
            };
            assert(!tx_funded && (!a_issued || a_done) && (!b_issued || b_done) ==> {
                let ra: int = if !a_issued {
                    lay.a_bytes as int
                } else {
                    0
                };
                let rb: int = if !b_issued {
                    lay.b_bytes as int
                } else {
                    0
                };
                st.barriers[fm].observed && st.barriers[fm].pending == 1 && st.barriers[fm].debt
                    == -(((lay.a_bytes as int) - ra) + ((lay.b_bytes as int) - rb))
            }) by {
                reveal(wg_slots_inv);
                let _ = fm;
                let _ = (st.pending_loads[0], st.pending_loads[0]);
            };
            assert(forall|ia: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa && a_issued && !a_done && (!b_issued || b_done) ==> {
                    let ra = st.pending_loads[ia].remaining_bytes as int;
                    let rb: int = if !b_issued {
                        lay.b_bytes as int
                    } else {
                        0
                    };
                    if !tx_funded {
                        st.barriers[fm].observed && st.barriers[fm].pending == 1
                            && st.barriers[fm].debt == -(((lay.a_bytes as int) - ra) + ((
                        lay.b_bytes as int) - rb))
                    } else {
                        st.barriers[fm].pending == 0 && st.barriers[fm].debt == ra
                            && st.barriers[fm].debt > 0
                    }
                }) by {
                reveal(wg_slots_inv);
                let _ = fm;
                assert forall|ia: int|
                    0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                        == sa && a_issued && !a_done && (!b_issued || b_done) implies {
                    let ra = st.pending_loads[ia].remaining_bytes as int;
                    let rb: int = if !b_issued {
                        lay.b_bytes as int
                    } else {
                        0
                    };
                    if !tx_funded {
                        st.barriers[fm].observed && st.barriers[fm].pending == 1
                            && st.barriers[fm].debt == -(((lay.a_bytes as int) - ra) + ((
                        lay.b_bytes as int) - rb))
                    } else {
                        st.barriers[fm].pending == 0 && st.barriers[fm].debt == ra
                            && st.barriers[fm].debt > 0
                    }
                } by {
                    let _ = (st.pending_loads[ia], st.pending_loads[0]);
                };
            };
            assert(forall|ib: int|
                0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                    == sb && (!a_issued || a_done) && b_issued && !b_done ==> {
                    let ra: int = if !a_issued {
                        lay.a_bytes as int
                    } else {
                        0
                    };
                    let rb = st.pending_loads[ib].remaining_bytes as int;
                    if !tx_funded {
                        st.barriers[fm].observed && st.barriers[fm].pending == 1
                            && st.barriers[fm].debt == -(((lay.a_bytes as int) - ra) + ((
                        lay.b_bytes as int) - rb))
                    } else {
                        st.barriers[fm].pending == 0 && st.barriers[fm].debt == rb
                            && st.barriers[fm].debt > 0
                    }
                }) by {
                reveal(wg_slots_inv);
                let _ = fm;
                assert forall|ib: int|
                    0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                        == sb && (!a_issued || a_done) && b_issued && !b_done implies {
                    let ra: int = if !a_issued {
                        lay.a_bytes as int
                    } else {
                        0
                    };
                    let rb = st.pending_loads[ib].remaining_bytes as int;
                    if !tx_funded {
                        st.barriers[fm].observed && st.barriers[fm].pending == 1
                            && st.barriers[fm].debt == -(((lay.a_bytes as int) - ra) + ((
                        lay.b_bytes as int) - rb))
                    } else {
                        st.barriers[fm].pending == 0 && st.barriers[fm].debt == rb
                            && st.barriers[fm].debt > 0
                    }
                } by {
                    let _ = (st.pending_loads[0], st.pending_loads[ib]);
                };
            };
            assert(forall|a: int|
                sa <= a < sa + (lay.a_bytes as int) && #[trigger] st.smem_tma_sync.dom().contains(a)
                    && !a_done ==> (epoch > 0 && st.smem_tma_sync[a].0 == fm
                    && st.smem_tma_sync[a].1 < epoch)) by {
                reveal(wg_slots_inv);
                let _ = fm;
                assert forall|a: int|
                    sa <= a < sa + (lay.a_bytes as int)
                        && #[trigger] st.smem_tma_sync.dom().contains(a) && !a_done implies (epoch
                    > 0 && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch) by {
                    let _ = st.smem_last_reads.dom().contains(a);
                };
            };
            assert(forall|a: int|
                sb <= a < sb + (lay.b_bytes as int) && #[trigger] st.smem_tma_sync.dom().contains(a)
                    && !b_done ==> (epoch > 0 && st.smem_tma_sync[a].0 == fm
                    && st.smem_tma_sync[a].1 < epoch)) by {
                reveal(wg_slots_inv);
                let _ = fm;
                assert forall|a: int|
                    sb <= a < sb + (lay.b_bytes as int)
                        && #[trigger] st.smem_tma_sync.dom().contains(a) && !b_done implies (epoch
                    > 0 && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch) by {
                    let _ = st.smem_last_reads.dom().contains(a);
                };
            };
        },
        _ => {},
    }
    reveal(wg_slots_inv);
    reveal(wg_slot_clause);
    let _ = fm;
}

pub(crate) proof fn lemma_slot_clause_filling_bridge(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    si: nat,
)
    requires
        wg_slot_clause(ctx, plan, st, g, si),
    ensures
        ({
            let lay = plan.layout;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            match g.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
                    let fb = st.barriers[fm];
                    &&& (!tx_funded && (!a_issued || a_done) && (!b_issued || b_done) ==> {
                        let ra: int = if !a_issued {
                            lay.a_bytes as int
                        } else {
                            0
                        };
                        let rb: int = if !b_issued {
                            lay.b_bytes as int
                        } else {
                            0
                        };
                        fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int) - ra)
                            + ((lay.b_bytes as int) - rb))
                    })
                    &&& (forall|ia: int|
                        0 <= ia < st.pending_loads.len() && (
                        #[trigger] st.pending_loads[ia]).smem_addr == sa && a_issued && !a_done && (
                        !b_issued || b_done) ==> {
                            let ra = st.pending_loads[ia].remaining_bytes as int;
                            let rb: int = if !b_issued {
                                lay.b_bytes as int
                            } else {
                                0
                            };
                            if !tx_funded {
                                fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int)
                                    - ra) + ((lay.b_bytes as int) - rb))
                            } else {
                                fb.pending == 0 && fb.debt == ra && fb.debt > 0
                            }
                        })
                    &&& (forall|ib: int|
                        0 <= ib < st.pending_loads.len() && (
                        #[trigger] st.pending_loads[ib]).smem_addr == sb && (!a_issued || a_done)
                            && b_issued && !b_done ==> {
                            let ra: int = if !a_issued {
                                lay.a_bytes as int
                            } else {
                                0
                            };
                            let rb = st.pending_loads[ib].remaining_bytes as int;
                            if !tx_funded {
                                fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int)
                                    - ra) + ((lay.b_bytes as int) - rb))
                            } else {
                                fb.pending == 0 && fb.debt == rb && fb.debt > 0
                            }
                        })
                    &&& (forall|a: int|
                        sa <= a < sa + (lay.a_bytes as int) && !a_done
                            && #[trigger] st.smem_tma_sync.dom().contains(a) ==> (epoch > 0
                            && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch))
                    &&& (forall|a: int|
                        sb <= a < sb + (lay.b_bytes as int) && !b_done
                            && #[trigger] st.smem_tma_sync.dom().contains(a) ==> (epoch > 0
                            && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch))
                },
                _ => true,
            }
        }),
{
    hide(super::super::WgLayout::full_bar_addr);
    hide(super::super::WgLayout::empty_bar_addr);
    hide(super::super::WgLayout::slot_a_addr);
    hide(super::super::WgLayout::slot_b_addr);
    hide(super::super::WgCtx::place);
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    reveal(wg_slot_clause);
    let lay = plan.layout;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    match g.slots[si as int] {
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let _ = (st.pending_loads[0], st.pending_loads[0]);
            assert forall|ia: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa && a_issued && !a_done && (!b_issued || b_done) implies {
                let ra = st.pending_loads[ia].remaining_bytes as int;
                let rb: int = if !b_issued {
                    lay.b_bytes as int
                } else {
                    0
                };
                if !tx_funded {
                    st.barriers[fm].observed && st.barriers[fm].pending == 1 && st.barriers[fm].debt
                        == -(((lay.a_bytes as int) - ra) + ((lay.b_bytes as int) - rb))
                } else {
                    st.barriers[fm].pending == 0 && st.barriers[fm].debt == ra
                        && st.barriers[fm].debt > 0
                }
            } by {
                let _ = (st.pending_loads[ia], st.pending_loads[0]);
            };
            assert forall|ib: int|
                0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                    == sb && (!a_issued || a_done) && b_issued && !b_done implies {
                let ra: int = if !a_issued {
                    lay.a_bytes as int
                } else {
                    0
                };
                let rb = st.pending_loads[ib].remaining_bytes as int;
                if !tx_funded {
                    st.barriers[fm].observed && st.barriers[fm].pending == 1 && st.barriers[fm].debt
                        == -(((lay.a_bytes as int) - ra) + ((lay.b_bytes as int) - rb))
                } else {
                    st.barriers[fm].pending == 0 && st.barriers[fm].debt == rb
                        && st.barriers[fm].debt > 0
                }
            } by {
                let _ = (st.pending_loads[0], st.pending_loads[ib]);
            };
            assert forall|a: int|
                sa <= a < sa + (lay.a_bytes as int) && !a_done
                    && #[trigger] st.smem_tma_sync.dom().contains(a) implies (epoch > 0
                && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch) by {
                let _ = st.smem_last_reads.dom().contains(a);
            };
            assert forall|a: int|
                sb <= a < sb + (lay.b_bytes as int) && !b_done
                    && #[trigger] st.smem_tma_sync.dom().contains(a) implies (epoch > 0
                && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch) by {
                let _ = st.smem_last_reads.dom().contains(a);
            };
        },
        _ => {},
    }
}

/// Reading the empty-slot clause through the last-read map also covers
/// bytes with no TMA synchronization entry.
pub open spec fn empty_reads(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, si: nat) -> bool {
    let lay = plan.layout;
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let epoch = g.slots[si as int]->Empty_epoch;
    g.slots[si as int] is Empty ==> forall|a: int|
        (sa <= a < sa + lay.a_bytes || sb <= a < sb + lay.b_bytes)
            && #[trigger] st.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|r: nat|
         #[trigger]
            st.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                em,
                (epoch - 1) as nat,
            )][r as int]
}

pub proof fn lemma_empty_reads(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, si: nat)
    requires
        wg_slot_clause(ctx, plan, st, g, si),
    ensures
        empty_reads(ctx, plan, st, g, si),
{
    reveal(wg_slot_clause);
    let lay = plan.layout;
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    if let SlotPhase::Empty { epoch } = g.slots[si as int] {
        assert forall|a: int|
            (sa <= a < sa + lay.a_bytes || sb <= a < sb + lay.b_bytes)
                && #[trigger] st.smem_last_reads.dom().contains(a) implies epoch > 0 && forall|
            r: nat,
        | #[trigger]
            st.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                em,
                (epoch - 1) as nat,
            )][r as int] by {
            let _ = st.smem_tma_sync.dom().contains(a);
        };
    }
}

/// Re-assemble `wg_slots_inv` from `wg_pending_loads_inv` and per-slot `wg_slot_clause`.
#[verifier::rlimit(60)]
pub proof fn lemma_assemble_slots_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        g.bar_done,
        wg_pending_loads_inv(ctx, plan, st, g),
        forall|si: nat|
            si < plan.layout.stages as nat ==> #[trigger] wg_slot_clause(ctx, plan, st, g, si),
    ensures
        wg_slots_inv(ctx, plan, st, g),
{
    hide(super::super::WgLayout::trips);
    hide(super::super::WgLayout::full_bar_addr);
    hide(super::super::WgLayout::empty_bar_addr);
    hide(super::super::WgLayout::slot_a_addr);
    hide(super::super::WgLayout::slot_b_addr);
    hide(super::super::WgCtx::place);
    hide(super::super::WgCtx::ctx0);
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    assert forall|si: nat|
        #![trigger g.slots[si as int]]
        #![trigger lay.full_bar_addr(&ctx.l,ctx.place(),si)]
        si < stgs implies {
        let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
        let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
        &&& wg_slot_clause(ctx, plan, st, g, si)
        &&& empty_reads(ctx, plan, st, g, si)
        &&& match g.slots[si as int] {
            SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
                let fb = st.barriers[fm];
                &&& (!tx_funded && (!a_issued || a_done) && (!b_issued || b_done) ==> {
                    let ra: int = if !a_issued {
                        lay.a_bytes as int
                    } else {
                        0
                    };
                    let rb: int = if !b_issued {
                        lay.b_bytes as int
                    } else {
                        0
                    };
                    fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int) - ra) + ((
                    lay.b_bytes as int) - rb))
                })
                &&& (forall|ia: int|
                    0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                        == sa && a_issued && !a_done && (!b_issued || b_done) ==> {
                        let ra = st.pending_loads[ia].remaining_bytes as int;
                        let rb: int = if !b_issued {
                            lay.b_bytes as int
                        } else {
                            0
                        };
                        if !tx_funded {
                            fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int)
                                - ra) + ((lay.b_bytes as int) - rb))
                        } else {
                            fb.pending == 0 && fb.debt == ra && fb.debt > 0
                        }
                    })
                &&& (forall|ib: int|
                    0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                        == sb && (!a_issued || a_done) && b_issued && !b_done ==> {
                        let ra: int = if !a_issued {
                            lay.a_bytes as int
                        } else {
                            0
                        };
                        let rb = st.pending_loads[ib].remaining_bytes as int;
                        if !tx_funded {
                            fb.observed && fb.pending == 1 && fb.debt == -(((lay.a_bytes as int)
                                - ra) + ((lay.b_bytes as int) - rb))
                        } else {
                            fb.pending == 0 && fb.debt == rb && fb.debt > 0
                        }
                    })
                &&& (forall|a: int|
                    sa <= a < sa + (lay.a_bytes as int) && !a_done
                        && #[trigger] st.smem_tma_sync.dom().contains(a) ==> (epoch > 0
                        && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch))
                &&& (forall|a: int|
                    sb <= a < sb + (lay.b_bytes as int) && !b_done
                        && #[trigger] st.smem_tma_sync.dom().contains(a) ==> (epoch > 0
                        && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch))
            },
            _ => true,
        }
    } by {
        lemma_slot_clause_filling_bridge(ctx, plan, st, g, si);
        lemma_empty_reads(ctx, plan, st, g, si);
    };
    assert forall|si: nat, ep: nat|
        si < stgs && ep < st.barriers[lay.empty_bar_addr(
            &ctx.l,
            ctx.place(),
            si,
        )].generation implies #[trigger] tma_has_acquired(
        st.barrier_phase_tma[(lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep)],
        lay.full_bar_addr(&ctx.l, ctx.place(), si),
        ep,
    ) by {
        assert(wg_slot_clause(ctx, plan, st, g, si));
        reveal(wg_slot_clause);
        assert(st.barrier_phase_tma.dom().contains(
            (lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep),
        ));
    };
    reveal(wg_slot_clause);
    reveal(wg_slots_inv);
    if st.pending_loads.len() > 0 {
        let si = lemma_filling_witness(ctx, plan, st, g);
        assert(si < stgs && g.slots[si as int] is Filling);
        assert forall|s2: nat|
            #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), s2)]
            s2 < stgs implies {
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), s2);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), s2);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), s2);
            match g.slots[s2 as int] {
                SlotPhase::Filling { a_issued, b_issued, a_done, b_done, tx_funded, .. } => {
                    forall|ia: int, ib: int|
                        #![trigger st.pending_loads[ia], st.pending_loads[ib]]
                        ((a_issued && !a_done) ==> (0 <= ia < st.pending_loads.len()
                            && st.pending_loads[ia].smem_addr == sa)) && ((b_issued && !b_done)
                            ==> (0 <= ib < st.pending_loads.len() && st.pending_loads[ib].smem_addr
                            == sb)) ==> {
                            let rem_a: nat = if !a_issued {
                                lay.a_bytes as nat
                            } else if a_done {
                                0nat
                            } else {
                                st.pending_loads[ia].remaining_bytes
                            };
                            let rem_b: nat = if !b_issued {
                                lay.b_bytes as nat
                            } else if b_done {
                                0nat
                            } else {
                                st.pending_loads[ib].remaining_bytes
                            };
                            if !tx_funded {
                                st.barriers[fm].observed && st.barriers[fm].pending == 1
                                    && st.barriers[fm].debt == -(((lay.a_bytes as int) - (
                                rem_a as int)) + ((lay.b_bytes as int) - (rem_b as int)))
                            } else {
                                st.barriers[fm].pending == 0 && st.barriers[fm].debt == (
                                rem_a as int) + (rem_b as int) && st.barriers[fm].debt > 0
                            }
                        }
                },
                _ => true,
            }
        } by {
            let _ = g.slots[s2 as int];
        };
        assert(wg_slots_inv(ctx, plan, st, g));
    } else {
        assert(wg_slots_inv(ctx, plan, st, g));
    }
}

/// Preserve `wg_pending_loads_inv` across one G2S service step (ZERO `wg_slots_inv` reveal!).
pub proof fn lemma_tma_service_pending_loads(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (nat, bool, bool))
    requires
        g.bar_done,
        wg_pending_loads_inv(ctx, plan, pre, g),
        g2s_slots_step(pre, post, idx),
        forall|si: nat|
            si < plan.layout.stages as nat ==> #[trigger] g2s_self_disjoint(ctx, plan, si),
    ensures
        ({
            let (si, is_a, rem_zero) = res;
            let lay = plan.layout;
            let ld = pre.pending_loads[idx];
            let g2 = WgGhost {
                slots: g.slots.update(
                    si as int,
                    g2s_next_slot(g.slots[si as int], lay.cons_threads(), is_a, rem_zero),
                ),
                ..g
            };
            &&& si < lay.stages as nat && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& is_a == (ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si))
            &&& (!is_a ==> ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si))
            &&& rem_zero == (post.pending_loads.len() < pre.pending_loads.len())
            &&& wg_pending_loads_inv(ctx, plan, post, g2)
        }),
{
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let si = choose|si: nat|
        #![trigger g.slots[si as int]]
        si < stgs && match g.slots[si as int] {
            SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                let k = epoch * stgs + si;
                &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                    == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                    == lay.a_bytes as nat && ld.coords == seq![
                    (k as int) * (lay.tile_k as int),
                    (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                    == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                    == lay.b_bytes as nat && ld.coords == seq![
                    (k as int) * (lay.tile_k as int),
                    (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                ]))
            },
            _ => false,
        };
    assert(g2s_self_disjoint(ctx, plan, si));
    let is_a = ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
    let g2 = WgGhost {
        slots: g.slots.update(
            si as int,
            g2s_next_slot(g.slots[si as int], lay.cons_threads(), is_a, rem_zero),
        ),
        ..g
    };
    assert forall|i: int, j: int|
        0 <= i < j < post.pending_loads.len() implies post.pending_loads[i].smem_addr
        != post.pending_loads[j].smem_addr by {
        if !rem_zero {
            let _ = (pre.pending_loads[i], pre.pending_loads[j]);
        } else {
            let oi = if i < idx {
                i
            } else {
                i + 1
            };
            let oj = if j < idx {
                j
            } else {
                j + 1
            };
            let _ = (pre.pending_loads[oi], pre.pending_loads[oj]);
        }
    };
    assert forall|i: int| 0 <= i < post.pending_loads.len() implies {
        let pld = #[trigger] post.pending_loads[i];
        exists|s0: nat|
            #![trigger g2.slots[s0 as int]]
            s0 < stgs && match g2.slots[s0 as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    let k = epoch * stgs + s0;
                    &&& pld.issuer == 0 && pld.mbar_addr == lay.full_bar_addr(
                        &ctx.l,
                        ctx.place(),
                        s0,
                    )
                    &&& pld.generation == epoch && 0 < pld.remaining_bytes <= pld.total_bytes
                    &&& ((a_issued && !a_done && pld.map_id == lay.a_map_id && pld.smem_addr
                        == lay.slot_a_addr(&ctx.l, ctx.place(), s0) && pld.total_bytes
                        == lay.a_bytes as nat && pld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                    ]) || (b_issued && !b_done && pld.map_id == lay.b_map_id && pld.smem_addr
                        == lay.slot_b_addr(&ctx.l, ctx.place(), s0) && pld.total_bytes
                        == lay.b_bytes as nat && pld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                    ]))
                },
                _ => false,
            }
    } by {
        let oi = if !rem_zero || i < idx {
            i
        } else {
            i + 1
        };
        let old_ld = pre.pending_loads[oi];
        if oi == idx {
            assert(!rem_zero && g2.slots[si as int] == g.slots[si as int]);
        } else {
            let s0 = choose|s0: nat|
                #![trigger g.slots[s0 as int]]
                s0 < stgs && match g.slots[s0 as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                        let k = epoch * stgs + s0;
                        &&& old_ld.issuer == 0
                        &&& old_ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), s0)
                        &&& old_ld.generation == epoch
                        &&& 0 < old_ld.remaining_bytes <= old_ld.total_bytes
                        &&& ((a_issued && !a_done && old_ld.map_id == lay.a_map_id
                            && old_ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), s0)
                            && old_ld.total_bytes == lay.a_bytes as nat && old_ld.coords == seq![
                            (k as int) * (lay.tile_k as int),
                            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                        ]) || (b_issued && !b_done && old_ld.map_id == lay.b_map_id
                            && old_ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), s0)
                            && old_ld.total_bytes == lay.b_bytes as nat && old_ld.coords == seq![
                            (k as int) * (lay.tile_k as int),
                            (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                        ]))
                    },
                    _ => false,
                };
            let _ = (pre.pending_loads[oi], pre.pending_loads[idx]);
            assert(old_ld.smem_addr != ld.smem_addr);
            if s0 == si {
                if is_a {
                    assert(old_ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si));
                } else {
                    assert(old_ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si));
                }
            }
            assert(g2.slots[s0 as int] is Filling);
        }
    };
    (si, is_a, rem_zero)
}

} // verus!
