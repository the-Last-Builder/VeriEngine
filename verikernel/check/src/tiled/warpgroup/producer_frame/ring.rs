//! The producer leader owns one stage at a time. An issue appends at most one
//! load and an arrival updates only the full barrier of that stage.
use super::super::plan_geo::*;
use super::super::slot_ownership::tma_g2s_slot_self::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::WgEpiloguePlan;
use super::frame::*;
use super::pcs_facts::*;
use super::step::*;
use super::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use vstd::arithmetic::div_mod::*;

verus! {

impl Step {
    pub open spec fn ring(self) -> bool {
        self.valid() && self.g.bar_done && self.local() && !self.regular()
    }

    pub open spec fn stage(self) -> nat {
        self.g.prod_iter[0] % (self.plan.layout.stages as nat)
    }

    pub open spec fn epoch(self) -> nat {
        self.g.prod_iter[0] / (self.plan.layout.stages as nat)
    }

    pub open spec fn full(self) -> int {
        self.plan.layout.full_bar_addr(&self.ctx.l, self.ctx.place(), self.stage())
    }

    pub open spec fn empty(self) -> int {
        self.plan.layout.empty_bar_addr(&self.ctx.l, self.ctx.place(), self.stage())
    }

    pub open spec fn a_addr(self) -> int {
        self.plan.layout.slot_a_addr(&self.ctx.l, self.ctx.place(), self.stage())
    }

    pub open spec fn b_addr(self) -> int {
        self.plan.layout.slot_b_addr(&self.ctx.l, self.ctx.place(), self.stage())
    }

    pub open spec fn update(self, phase: SlotPhase) -> WgGhost {
        WgGhost { slots: self.g.slots.update(self.stage() as int, phase), ..self.g }
    }

    pub open spec fn ring_frame(self, post: CtaState, g2: WgGhost) -> bool {
        let (pre, g) = (self.pre, self.g);
        let lay = self.plan.layout;
        &&& g2 == self.update(g2.slots[self.stage() as int])
        &&& post == (CtaState {
            threads: pre.threads.update(0, post.threads[0]),
            wgmma_unfenced_r: post.wgmma_unfenced_r,
            vclock: pre.vclock.update(0, post.vclock[0]),
            consumer_cursor: pre.consumer_cursor.update(0, post.consumer_cursor[0]),
            tma_acquired: pre.tma_acquired.update(0, post.tma_acquired[0]),
            barriers: post.barriers,
            barrier_phase_vclock: post.barrier_phase_vclock,
            barrier_phase_tma: post.barrier_phase_tma,
            pending_loads: post.pending_loads,
            ..pre
        })
        &&& post.threads[0].pc == self.pc() + 1 && post.threads[0].mem == pre.threads[0].mem
        &&& post.barriers.dom() == pre.barriers.dom()
        &&& (forall|a: int|
            a != self.full() && a != self.empty() && pre.barriers.dom().contains(a)
                ==> #[trigger] post.barriers[a] == pre.barriers[a])
        &&& (forall|a: int, ep: nat|
            a != self.full() ==> {
                &&& #[trigger] post.barrier_phase_vclock.get((a, ep))
                    == pre.barrier_phase_vclock.get((a, ep))
                &&& post.barrier_phase_tma.get((a, ep)) == pre.barrier_phase_tma.get((a, ep))
            })
        &&& (forall|key: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(key) ==> post.barrier_phase_vclock[key].len()
                == self.ctx.n_threads())
        &&& (forall|u: int|
            0 <= u < self.ctx.n_threads() ==> #[trigger] post.vclock[0][u] >= pre.vclock[0][u])
        &&& pre.pending_loads.len() <= post.pending_loads.len() <= pre.pending_loads.len() + 1
        &&& (forall|i: int|
            0 <= i < pre.pending_loads.len() ==> #[trigger] post.pending_loads[i]
                == pre.pending_loads[i])
        &&& (pre.pending_loads.len() < post.pending_loads.len() ==> {
            let a = post.pending_loads[pre.pending_loads.len() as int].smem_addr;
            a == self.a_addr() || a == self.b_addr()
        })
        &&& (g.slots[self.stage() as int] is Readable ==> g2.slots[self.stage() as int]
            == g.slots[self.stage() as int] && post.barriers[self.full()]
            == pre.barriers[self.full()])
    }
}

pub proof fn lemma_ring(s: Step)
    requires
        s.ring(),
    ensures
        s.t == 0,
        s.pc() == s.plan.pcs.prod_wait_pc || s.plan.pcs.prod_tma_a_pc <= s.pc()
            <= s.plan.pcs.prod_tx_pc,
        s.iter() < s.plan.layout.trips(),
        s.stage() < s.plan.layout.stages as nat,
        s.epoch() * (s.plan.layout.stages as nat) + s.stage() == s.iter(),
        s.g.slots.len() == s.plan.layout.stages as nat,
        placement::general_admissible(&s.ctx.l, s.ctx.place()),
        barrier_visible_to(s.pre, 0, s.full()),
        barrier_visible_to(s.pre, 0, s.empty()),
        wg_slot_clause(s.ctx, s.plan, s.pre, s.g, s.stage()),
        g2s_self_disjoint(s.ctx, s.plan, s.stage()),
        wg_prod_issued_k(s.plan.pcs, s.g, s.pre, 0) == s.iter(),
        slot_laps_done(s.iter(), s.plan.layout.stages as nat, s.stage()) == s.epoch(),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let d = plan.layout.stages as nat;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_thread(s);
    lemma_wg_n_threads(ctx, plan);
    lemma_mod_bound(s.iter() as int, d as int);
    lemma_fundamental_div_mod(s.iter() as int, d as int);
    assert(s.epoch() * d == d * s.epoch()) by (nonlinear_arith);
    lemma_slot_laps_step(s.iter(), d, s.stage());
    reveal(wg_cta_inv);
    lemma_project_slot_clause(ctx, plan, pre, g, s.stage());
    lemma_g2s_self_slot_disjoint(ctx, plan, s.stage());
    reveal(wg_prologue_inv);
    assert(pre.barriers.dom().contains(s.full()) && pre.barriers.dom().contains(s.empty()));
    reveal(wg_slots_inv);
    reveal(WgCtx::wf);
}

pub proof fn lemma_ring_progress(s: Step, post: CtaState, g2: WgGhost)
    requires
        s.ring(),
        s.runs(post),
        s.ring_frame(post, g2),
    ensures
        s.framed(post, g2),
        wg_prologue_inv(s.ctx, s.plan, post, g2),
        g2.slots.len() == s.plan.layout.stages as nat,
        forall|ct: int|
            0 <= ct < s.plan.layout.cons_threads() ==> #[trigger] wg_cons_done_k(
                s.plan.pcs,
                g2,
                post,
                ct,
            ) == wg_cons_done_k(s.plan.pcs, s.g, s.pre, ct),
        forall|k: nat| #[trigger]
            wg_tile_a_loaded(s.ctx, s.plan, k, post) == wg_tile_a_loaded(s.ctx, s.plan, k, s.pre),
        forall|k: nat| #[trigger]
            wg_tile_b_loaded(s.ctx, s.plan, k, post) == wg_tile_b_loaded(s.ctx, s.plan, k, s.pre),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let lay = plan.layout;
    lemma_ring(s);
    lemma_thread(s);
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_tiles_frame_smem_eq(ctx, plan, pre, post);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    lemma_visibility(s, post, g2);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    if let WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } = plan.epilogue {
        let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
        assert(eb != s.full() && eb != s.empty() && pre.barriers.dom().contains(eb));
        assert(post.barrier_phase_vclock.get((eb, 0nat)) == pre.barrier_phase_vclock.get(
            (eb, 0nat),
        ));
    }
    assert forall|i: nat|
        i < lay.stages as nat && (#[trigger] g.slots[i as int]) is Readable implies {
        let fm = lay.full_bar_addr(&ctx.l, ctx.place(), i);
        g2.slots[i as int] == g.slots[i as int] && post.barriers[fm] == pre.barriers[fm]
    } by {
        let fm = lay.full_bar_addr(&ctx.l, ctx.place(), i);
        assert(pre.barriers.dom().contains(fm));
        if i != s.stage() {
            assert(fm != s.full() && fm != s.empty());
        }
    }
}

/// A full-barrier arrival never overwrites an empty-barrier release.
pub proof fn lemma_release(s: Step, post: CtaState, g2: WgGhost, i: nat)
    requires
        s.ring(),
        s.ring_frame(post, g2),
        i < s.plan.layout.stages as nat,
        wg_slot_clause(s.ctx, s.plan, s.pre, s.g, i),
    ensures
        ({
            let em = s.plan.layout.empty_bar_addr(&s.ctx.l, s.ctx.place(), i);
            let fm = s.plan.layout.full_bar_addr(&s.ctx.l, s.ctx.place(), i);
            forall|ep: nat|
                #![trigger tma_has_acquired(post.barrier_phase_tma[(em,ep)],fm,ep)]
                #![trigger post.barrier_phase_tma[(em,ep)]]
                #![trigger post.barrier_phase_vclock[(em,ep)]]
                #![trigger post.barrier_phase_tma.dom().contains((em,ep))]
                #![trigger post.barrier_phase_vclock.dom().contains((em,ep))]
                ep < s.pre.barriers[em].generation ==> {
                    &&& post.barrier_phase_vclock.dom().contains((em, ep))
                    &&& post.barrier_phase_vclock[(em, ep)].len() == s.ctx.n_threads()
                    &&& post.barrier_phase_vclock[(em, ep)] == s.pre.barrier_phase_vclock[(em, ep)]
                    &&& post.barrier_phase_tma.dom().contains((em, ep))
                    &&& tma_has_acquired(post.barrier_phase_tma[(em, ep)], fm, ep)
                }
        }),
{
    hide(tma_has_acquired);
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    let em = plan.layout.empty_bar_addr(&ctx.l, ctx.place(), i);
    let fm = plan.layout.full_bar_addr(&ctx.l, ctx.place(), i);
    lemma_ring(s);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    assert(em != s.full());
    reveal(wg_slot_clause);
    assert forall|ep: nat| ep < pre.barriers[em].generation implies {
        &&& #[trigger] post.barrier_phase_vclock.dom().contains((em, ep))
        &&& post.barrier_phase_vclock[(em, ep)].len() == ctx.n_threads()
        &&& post.barrier_phase_vclock[(em, ep)] == pre.barrier_phase_vclock[(em, ep)]
        &&& post.barrier_phase_tma.dom().contains((em, ep))
        &&& tma_has_acquired(post.barrier_phase_tma[(em, ep)], fm, ep)
    } by {
        assert(pre.barrier_phase_tma.dom().contains((em, ep)));
        assert(pre.barrier_phase_vclock.dom().contains((em, ep)));
        assert(post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep)));
    };
}

proof fn lemma_other(s: Step, post: CtaState, g2: WgGhost, i: nat)
    requires
        s.ring(),
        s.runs(post),
        s.ring_frame(post, g2),
        i < s.plan.layout.stages as nat,
        i != s.stage(),
    ensures
        wg_slot_clause(s.ctx, s.plan, post, g2, i),
{
    hide(slot_laps_done);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let lay = plan.layout;
    let d = lay.stages as nat;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), i);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), i);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), i);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), i);
    lemma_ring(s);
    lemma_ring_progress(s, post, g2);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    lemma_g2s_other_slot_disjoint(ctx, plan, s.stage(), i);
    reveal(wg_cta_inv);
    lemma_project_slot_clause(ctx, plan, pre, g, i);
    assert(pre.barriers.dom().contains(fm) && pre.barriers.dom().contains(em)) by {
        reveal(wg_prologue_inv);
    };
    assert(em != s.empty() && fm != s.empty()) by {
        lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    };
    assert(post.barriers[em] == pre.barriers[em] && post.barriers[fm] == pre.barriers[fm]);
    reveal(wg_slot_clause);
    lemma_release(s, post, g2, i);
    lemma_slot_laps_step(s.iter(), d, i);
    assert(slot_laps_done(wg_prod_issued_k(plan.pcs, g2, post, 0), d, i) == slot_laps_done(
        s.iter(),
        d,
        i,
    ));
    assert(g2.slots[i as int] == g.slots[i as int]);
    if let SlotPhase::Filling { a_done, b_done, .. } = g.slots[i as int] {
        lemma_slot_clause_filling_bridge(ctx, plan, pre, g, i);
        assert(g.slots[i as int]->Filling_tx_funded);
        if !a_done {
            let j = choose|j: int|
                0 <= j < pre.pending_loads.len() && (#[trigger] pre.pending_loads[j]).smem_addr
                    == sa;
            assert(post.pending_loads[j].smem_addr == sa);
        }
        if !b_done {
            let j = choose|j: int|
                0 <= j < pre.pending_loads.len() && (#[trigger] pre.pending_loads[j]).smem_addr
                    == sb;
            assert(post.pending_loads[j].smem_addr == sb);
        }
        assert forall|j: int|
            0 <= j < post.pending_loads.len() && {
                let a = (#[trigger] post.pending_loads[j]).smem_addr;
                a == sa || a == sb
            } implies j < pre.pending_loads.len() && post.pending_loads[j]
            == pre.pending_loads[j] by {};
        assert forall|ia: int, ib: int|
            #![trigger post.pending_loads[ia], post.pending_loads[ib]]
            (!a_done ==> 0 <= ia < post.pending_loads.len() && post.pending_loads[ia].smem_addr
                == sa) && (!b_done ==> 0 <= ib < post.pending_loads.len()
                && post.pending_loads[ib].smem_addr == sb) implies {
            let ra = if a_done {
                0nat
            } else {
                post.pending_loads[ia].remaining_bytes
            };
            let rb = if b_done {
                0nat
            } else {
                post.pending_loads[ib].remaining_bytes
            };
            post.barriers[fm].pending == 0 && post.barriers[fm].debt == ra + rb
                && post.barriers[fm].debt > 0
        } by {
            let _ = (pre.pending_loads[ia], pre.pending_loads[ib]);
        };
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    } else if g.slots[i as int] is Empty {
        lemma_empty_reads(ctx, plan, pre, g, i);
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    } else {
        let ep = g.slots[i as int]->Readable_epoch;
        assert(post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep)));
        assert(wg_slot_clause(ctx, plan, post, g2, i));
    }
}

pub proof fn lemma_ring_finish(s: Step, post: CtaState, g2: WgGhost)
    requires
        s.ring(),
        s.runs(post),
        s.ring_frame(post, g2),
        wg_prod_inv(s.ctx, s.plan, post, g2),
        wg_pending_loads_inv(s.ctx, s.plan, post, g2),
        wg_slot_clause(s.ctx, s.plan, post, g2, s.stage()),
    ensures
        wg_cta_inv(s.ctx, s.plan, post, g2),
{
    lemma_ring_progress(s, post, g2);
    assert forall|i: nat| i < s.plan.layout.stages as nat implies #[trigger] wg_slot_clause(
        s.ctx,
        s.plan,
        post,
        g2,
        i,
    ) by {
        if i != s.stage() {
            lemma_other(s, post, g2, i);
        }
    };
    lemma_assemble_slots_inv(s.ctx, s.plan, post, g2);
    lemma_finish(s, post, g2);
}

} // verus!
