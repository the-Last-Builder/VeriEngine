//! A producer may reuse a slot only after acquiring its previous release.
//! Other pending reads and writes have disjoint shared-memory spans.
use super::super::plan_geo::*;
use super::super::slot_ownership::tma_g2s_facts::*;
use super::super::slot_ownership::tma_g2s_slot_self::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::barriers::*;
use super::pcs_facts::*;
use super::ring::*;
use super::step::*;
use super::*;
use verikernel_model::launch::placement;
use vstd::arithmetic::div_mod::lemma_mod_bound;

verus! {

impl Step {
    pub open spec fn transfer(self) -> bool {
        self.ring() && self.pc() != self.plan.pcs.prod_wait_pc
    }

    pub open spec fn current(self) -> SlotPhase {
        self.g.slots[self.stage() as int]
    }

    pub open spec fn funding(self) -> bool {
        self.pc() == self.plan.pcs.prod_tx_pc
    }
}

pub proof fn lemma_owner(s: Step)
    requires
        s.transfer(),
    ensures
        s.loading() == !s.funding(),
        s.pre.barriers[s.full()].generation == s.epoch(),
        s.pre.barriers[s.empty()].observed,
        s.pre.barriers[s.empty()].generation == s.epoch(),
        if s.is_a() {
            s.current() == (SlotPhase::Empty { epoch: s.epoch() })
        } else {
            match s.current() {
                SlotPhase::Filling { epoch, a_issued, b_issued, b_done, tx_funded, .. } => epoch
                    == s.epoch() && a_issued && b_issued == s.funding() && (b_done ==> b_issued)
                    && !tx_funded,
                _ => false,
            }
        },
{
    lemma_ring(s);
    lemma_wg_pcs_order(&s.ctx.s, &s.ctx.p, &s.ctx.l, s.plan);
    reveal(wg_cta_inv);
    reveal(wg_prod_inv);
    reveal(wg_slot_clause);
    assert(s.pre.threads[0].pc == s.pc());
}

/// An earlier request is either in another stage or for the other operand.
pub proof fn lemma_prior_load(s: Step, i: int)
    requires
        s.transfer(),
        0 <= i < s.pre.pending_loads.len(),
    ensures
        ({
            let ld = s.pre.pending_loads[i];
            let lay = s.plan.layout;
            &&& (s.loading() ==> !spans_overlap(
                ld.smem_addr,
                ld.total_bytes,
                s.load().smem_addr,
                s.load().total_bytes,
            ) && ld.smem_addr != s.load().smem_addr)
            &&& (ld.smem_addr == s.a_addr() ==> 0 < ld.remaining_bytes <= lay.a_bytes)
            &&& (ld.smem_addr == s.b_addr() ==> s.funding() && 0 < ld.remaining_bytes
                <= lay.b_bytes)
        }),
{
    lemma_ring(s);
    lemma_wg_pcs_order(&s.ctx.s, &s.ctx.p, &s.ctx.l, s.plan);
    lemma_owner(s);
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let (si, a, ep) = lemma_g2s_load_facts(ctx, plan, pre, g, i);
    if si != s.stage() {
        lemma_g2s_other_slot_disjoint(ctx, plan, s.stage(), si);
    }
}

proof fn lemma_consumer_row(s: Step, i: int, r: int)
    requires
        s.loading(),
        0 <= i < s.pre.pending_wgmmas.len(),
        s.pre.pending_wgmmas[i].smem_rows.contains(r),
    ensures
        !spans_overlap(r, 16, s.load().smem_addr, s.load().total_bytes),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let lay = plan.layout;
    let p = plan.pcs;
    lemma_ring(s);
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_pcs_order(&s.ctx.s, &s.ctx.p, &s.ctx.l, s.plan);
    lemma_owner(s);
    reveal(wg_cta_inv);
    reveal(wg_cons_inv);
    let pw = pre.pending_wgmmas[i];
    let cwg = pw.warpgroup as int - 1;
    let ct = 128 * cwg;
    let pred = |w: PendingWgmma| w.warpgroup == (1 + cwg) as nat;
    pre.pending_wgmmas.lemma_filter_contains(pred, i);
    let pending = pre.pending_wgmmas.filter(pred);
    let j = choose|j: int| 0 <= j < pending.len() && #[trigger] pending[j] == pw;
    assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
    assert(p.cons_wgmma_fence_pc < pre.threads[128 + ct].pc <= p.cons_wgmma_wait_pc);
    let stage = g.cons_iter[ct] % (lay.stages as nat);
    assert(g.slots[stage as int] is Readable);
    lemma_mod_bound(g.cons_iter[ct] as int, lay.stages as int);
    lemma_g2s_other_slot_disjoint(ctx, plan, s.stage(), stage);
    assert(pending[j].smem_rows.contains(r));
}

proof fn lemma_load_arena(s: Step)
    requires
        s.loading(),
    ensures
        ({
            let arena = placement::general_binding(
                &s.ctx.l,
                s.ctx.place(),
                s.plan.layout.arena_region,
            )->Some_0;
            &&& arena.base <= s.load().smem_addr
            &&& s.load().smem_addr + s.load().total_bytes <= arena.base + arena.bytes
        }),
{
    let lay = s.plan.layout;
    lemma_ring(s);
    lemma_env(s);
    reveal(WgEvalEnv::valid);
    let stride = lay.slot_stride as int;
    let d = lay.stages as int;
    let i = s.stage() as int;
    assert(0 <= i * stride && i * stride + stride <= d * stride) by (nonlinear_arith)
        requires
            0 <= i < d,
            stride >= 0,
    ;
}

proof fn lemma_writable(s: Step, a: int)
    requires
        s.loading(),
        s.load().smem_addr <= a < s.load().smem_addr + s.load().total_bytes,
    ensures
        smem_byte_writable(s.pre.vclock[0], s.pre.tma_acquired[0], s.pre, a, true),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    lemma_ring(s);
    lemma_thread(s);
    lemma_wg_pcs_order(&s.ctx.s, &s.ctx.p, &s.ctx.l, s.plan);
    lemma_owner(s);
    lemma_load_arena(s);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !(mb <= a < mb
        + 8) by {
        assert(barrier_addr(ctx, plan, mb));
        lemma_bar_addr(ctx, plan, mb);
    };
    reveal(wg_prod_inv);
    reveal(wg_slot_clause);
    lemma_empty_reads(ctx, plan, pre, g, s.stage());
    assert(!pre.smem_last_write.dom().contains(a));
    if pre.smem_last_reads.dom().contains(a) {
        assert(s.epoch() > 0);
        assert forall|r: nat| #[trigger] pre.smem_last_reads[a].dom().contains(r) implies (r as int)
            < ctx.n_threads() && pre.vclock[0][r as int] >= pre.smem_last_reads[a][r] by {
            let vc = pre.barrier_phase_vclock[(s.empty(), (s.epoch() - 1) as nat)];
            assert((r as int) < ctx.n_threads() && pre.smem_last_reads[a][r] <= vc[r as int]);
            assert(pre.vclock[0][r as int] >= vc[r as int]);
        };
    }
    if pre.smem_tma_sync.dom().contains(a) {
        assert(s.epoch() > 0 && pre.smem_tma_sync[a].0 == s.full() && pre.smem_tma_sync[a].1
            < s.epoch());
    }
}

pub proof fn lemma_load(s: Step)
    requires
        s.loading(),
    ensures
        s.runs(s.load_post()),
        s.line() is Inst,
        s.line()->Inst_inst is TmaLoadG2S,
{
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    let ld = s.load();
    lemma_ring(s);
    lemma_wg_pcs_order(&s.ctx.s, &s.ctx.p, &s.ctx.l, s.plan);
    lemma_owner(s);
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes implies #[trigger] smem_byte_writable(
        pre.vclock[0],
        pre.tma_acquired[0],
        pre,
        a,
        true,
    ) by {
        lemma_writable(s, a);
    };
    assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
        (#[trigger] pre.pending_loads[i]).smem_addr,
        pre.pending_loads[i].total_bytes,
        ld.smem_addr,
        ld.total_bytes,
    ) by {
        lemma_prior_load(s, i);
    };
    assert forall|i: int, r: int|
        0 <= i < pre.pending_wgmmas.len() && #[trigger] pre.pending_wgmmas[i].smem_rows.contains(
            r,
        ) implies !spans_overlap(r, 16, ld.smem_addr, ld.total_bytes) by {
        lemma_consumer_row(s, i, r);
    };
    assert(smem_free_of_unread_stores(pre.pending_stores, ld.smem_addr, ld.total_bytes)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
        if pre.pending_stores.len() > 0 {
            assert(pre.pending_stores.len() == 1);
        }
    };
    super::issue::lemma_issue(s);
}

} // verus!
