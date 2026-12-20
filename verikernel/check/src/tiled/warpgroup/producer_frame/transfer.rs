//! Issuing a tile and arriving at its full barrier share the same leader
//! register frame. Only the arrival advances the logical issue count.
use super::super::slot_ownership::tma_g2s_facts::lemma_g2s_load_facts;
use super::super::slot_ownership::tma_g2s_slot_self::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::hazards::*;
use super::pcs_facts::*;
use super::ring::*;
use super::step::*;
use super::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::operational::*;

verus! {

impl Step {
    pub open spec fn after(self) -> CtaState {
        if self.funding() {
            self.tx_post()
        } else {
            self.load_post()
        }
    }

    pub open spec fn next_phase(self) -> SlotPhase {
        if self.funding() && self.complete() {
            SlotPhase::Readable {
                epoch: self.epoch(),
                arrived: Seq::new(self.plan.layout.cons_threads(), |_: int| false),
            }
        } else {
            SlotPhase::Filling {
                epoch: self.epoch(),
                a_issued: true,
                b_issued: !self.is_a(),
                a_done: !self.is_a() && self.current()->Filling_a_done,
                b_done: self.funding() && self.current()->Filling_b_done,
                tx_funded: self.funding(),
            }
        }
    }

    pub open spec fn next(self) -> WgGhost {
        self.update(self.next_phase())
    }
}

pub proof fn lemma_transfer_frame(s: Step)
    requires
        s.transfer(),
    ensures
        s.runs(s.after()),
        s.ring_frame(s.after(), s.next()),
        !(s.line() is Inst && s.line()->Inst_inst is MbarrierWaitParity),
        s.next().slots[s.stage() as int] == s.next_phase(),
        s.after().barriers[s.empty()] == s.pre.barriers[s.empty()],
        s.after().threads[0] == spec_with_pc(s.pre.threads[0], s.pre.threads[0].pc + 1),
        s.after().consumer_cursor == s.pre.consumer_cursor,
        s.after().tma_acquired == s.pre.tma_acquired,
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    lemma_ring(s);
    lemma_owner(s);
    lemma_thread(s);
    let post = s.after();
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    if s.funding() {
        super::fund::lemma_fund(s);
        assert(post.barriers.dom() =~= pre.barriers.dom());
        assert forall|key: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(
                key,
            ) implies post.barrier_phase_vclock[key].len() == ctx.n_threads() by {
            if key == (s.full(), s.epoch()) && pre.barrier_phase_vclock.dom().contains(key) {
                assert(pre.barrier_phase_vclock[key].len() == ctx.n_threads());
            }
        };
    } else {
        lemma_load(s);
    }
    assert(pre.consumer_cursor.update(0, post.consumer_cursor[0]) =~= post.consumer_cursor);
    assert(pre.tma_acquired.update(0, post.tma_acquired[0]) =~= post.tma_acquired);
    assert(pre.vclock.update(0, post.vclock[0]) =~= post.vclock);
}

pub proof fn lemma_transfer_prod(s: Step)
    requires
        s.transfer(),
    ensures
        wg_prod_inv(s.ctx, s.plan, s.after(), s.next()),
{
    hide(slot_laps_done);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let (post, g2) = (s.after(), s.next());
    lemma_ring(s);
    lemma_thread(s);
    lemma_owner(s);
    lemma_transfer_frame(s);
    lemma_release(s, post, g2, s.stage());
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    let th = post.threads[0];
    let p = plan.pcs;
    assert(wg_passed_wait(ctx.lines(), p.prod_wait_pc, p.prod_wait_bra_pc, p.prod_back_bra_pc, th));
    assert(plan.sym_at@[th.pc as int].matches_thread(s.env(), th)) by {
        reveal(WgSymFile::matches_thread);
    };
    reveal(wg_cta_inv);
    reveal(wg_prod_inv);
    if s.epoch() > 0 {
        let key = (s.empty(), (s.epoch() - 1) as nat);
        assert(post.barrier_phase_vclock[key] == pre.barrier_phase_vclock[key]);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] post.vclock[0][u])
            >= post.barrier_phase_vclock[key][u] by {
            assert(pre.vclock[0][u] >= pre.barrier_phase_vclock[key][u]);
        };
    }
    assert forall|t: int| 0 < t < 128 implies (#[trigger] post.threads[t]) == pre.threads[t] by {};
}

pub proof fn lemma_transfer_queue(s: Step)
    requires
        s.transfer(),
    ensures
        wg_pending_loads_inv(s.ctx, s.plan, s.after(), s.next()),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let (post, g2) = (s.after(), s.next());
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    lemma_ring(s);
    lemma_owner(s);
    lemma_transfer_frame(s);
    reveal(wg_cta_inv);
    lemma_project_pending_loads_inv(ctx, plan, pre, g);
    assert forall|i: int, j: int|
        #![trigger post.pending_loads[i],post.pending_loads[j]]
        0 <= i < j < post.pending_loads.len() implies post.pending_loads[i].smem_addr
        != post.pending_loads[j].smem_addr by {
        if j == pre.pending_loads.len() {
            lemma_prior_load(s, i);
        } else {
            assert(pre.pending_loads[i].smem_addr != pre.pending_loads[j].smem_addr);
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
        if i == pre.pending_loads.len() {
            assert(s.loading() && post.pending_loads[i] == s.load());
            assert(g2.slots[s.stage() as int] is Filling);
        } else {
            let (j, a, ep) = lemma_g2s_load_facts(ctx, plan, pre, g, i);
            if j == s.stage() {
                assert(g2.slots[j as int] is Filling);
            } else {
                assert(g2.slots[j as int] == g.slots[j as int]);
            }
        }
    };

    // Ground the nested slot witness even when funding releases this slot
    // and leaves only requests for other stages in the queue.
    if post.pending_loads.len() > 0 {
        if s.funding() {
            let (j, _, _) = lemma_g2s_load_facts(ctx, plan, pre, g, 0);
            assert(g2.slots[j as int] is Filling);
        } else {
            assert(g2.slots[s.stage() as int] is Filling);
        }
    }
}

} // verus!
