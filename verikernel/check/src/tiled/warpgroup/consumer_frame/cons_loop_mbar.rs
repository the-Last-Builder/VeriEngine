//! Consumer WG `1..W` `MbarrierArrive(empty[s])` step at `cons_arr_empty_pc` preserving `wg_cta_inv`.
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_inv::*;
use super::cons_loop_wait::lemma_cons_mbar_pc_info;
use super::epi_geom::WgCvtCtx;
use super::mbar_model::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: extract `MbarrierArrive(empty[si])` args at `cons_arr_empty_pc` for consumer `t = 128 + ct`.
pub proof fn lemma_cons_arrive_empty_args(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (a: WgMbarArriveArgs)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        pre.threads[t].pc == plan.pcs.cons_arr_empty_pc as nat,
    ensures
        ({
            let lay = plan.layout;
            let ct = t - 128;
            let k = g.cons_iter[ct];
            let si = k % (lay.stages as nat);
            let ep = k / (lay.stages as nat);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            &&& cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
            &&& k < lay.trips()
            &&& a.t == t && a.addr == em
            &&& ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: a.target },
            })
            &&& wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target: a.target })
            &&& resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], a.target) == Some(a.addr)
            &&& barrier_visible_to(pre, t, a.addr)
            &&& phase::change(pre.barriers[a.addr], phase::Change::Arrive(0)) == Some(a.next_b)
            &&& (pre.barrier_phase_vclock.dom().contains((a.addr, pre.barriers[a.addr].generation))
                ==> pre.barrier_phase_vclock[(a.addr, pre.barriers[a.addr].generation)].len() == ctx.n_threads())
            &&& match g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
                _ => false,
            }
        }),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_mbar_pc_info(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    let addr = match ctx.lines()[pcs.cons_arr_empty_pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } } } => addr,
        _ => Reg32 { id: 0 },
    };
    let target = MbarTarget::AddrReg { addr };
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g)
        && wg_cons_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    assert(k < lay.trips() && g.cons_iter.len() == lay.cons_threads()
        && plan.sym_at@[pcs.cons_arr_empty_pc as int].matches_thread(wg_eval_env(ctx, plan, t, k), pre.threads[t])
        && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0
        && match g.slots[si as int] { SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct], _ => false }) by {
        reveal(wg_cons_inv);
        let lt = ct % 128;
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t && 0 <= cwg < lay.cons_wgs as int && 0 <= lt < 128);
        assert(128 * (1 + cwg) + lt == t);
        assert(pre.threads[128 + ct].pc == pcs.cons_arr_empty_pc as nat);
        assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
        assert(pre.threads[128 * (1 + cwg) + lt].pc == pcs.cons_arr_empty_pc as nat);
        assert(pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_fence_pc || pre.threads[128 * (1 + cwg)].pc > pcs.cons_wgmma_wait_pc) by {
            if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc {
                assert(pre.threads[128 * (1 + cwg) + lt].pc <= pcs.cons_wgmma_wait_pc);
            }
        }
    }
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_ring_bar_bound(ctx, plan, si, false);
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target })) by {
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        assert((t / 128) as nat == wg);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, em)
        && (pre.barrier_phase_vclock.dom().contains((em, pre.barriers[em].generation))
            ==> pre.barrier_phase_vclock[(em, pre.barriers[em].generation)].len() == ctx.n_threads())) by {
        reveal(wg_prologue_inv);
        assert(pre.barriers.dom().contains(em));
    }
    assert(resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], target) == Some(em)) by {
        reveal(WgSymFile::matches_thread);
        let env = wg_eval_env(ctx, plan, t, k);
        assert(plan.sym_at@[pcs.cons_arr_empty_pc as int].r[addr.id as int].eval(env) == Some(em));
        assert(pre.threads[t].r[addr.id as int] == Some(em));
        assert(spec_current_r(pre.threads[t], addr) == Ok(em));
        assert(verikernel_model::launch::placement::general_binding(&ctx.l, ctx.place(), lay.empty_region) is Some);
    }
    let eb = pre.barriers[em];
    assert(phase::change(eb, phase::Change::Arrive(0)) is Some) by {
        reveal(wg_slots_inv);
        assert(pre.barriers[lay.full_bar_addr(&ctx.l, ctx.place(), si)].expected == 1);
        match g.slots[si as int] {
            SlotPhase::Readable { arrived, .. } => {
                lemma_wg_count_false_le(arrived);
                assert(lay.cons_wgs <= 16) by { reveal(wg_plan_valid); reveal(wg_layout_valid); }
                assert(eb.address == em && em % 8 == 0 && 0 < eb.expected <= 1048575
                    && eb.pending <= eb.expected && eb.pending > 0 && eb.debt == 0 && eb.observed);
                assert(phase::valid(eb));
            },
            _ => {},
        }
    }
    WgMbarArriveArgs { t, target, addr: em, next_b: phase::change(eb, phase::Change::Arrive(0))->Some_0 }
}

/// Shared precondition for `MbarrierArrive(empty[si])` slot-invariant preservation.
spec fn cons_arrive_slots_pre(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    t: int,
) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    &&& wg_slots_inv(ctx, plan, pre, g)
    &&& lay.stages >= 2 && lay.cons_wgs >= 1
    &&& g.bar_done && g2.bar_done && g2.prod_iter == g.prod_iter && g2.cons_iter == g.cons_iter
    &&& 128 <= t < ctx.n_threads() && ctx.n_threads() == 128 + lay.cons_threads()
    &&& pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads()
    &&& pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc && k < lay.trips()
    &&& pre.threads[t].pc == pcs.cons_arr_empty_pc as nat
    &&& post.threads == pre.threads.update(t, spec_with_pc(pre.threads[t], pcs.cons_arr_empty_pc as nat + 1))
    &&& post.pending_loads == pre.pending_loads
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
    &&& post.barriers[fm].observed
    &&& (forall|addr: int| (sa <= addr < sa + (lay.a_bytes as int) || sb <= addr < sb + (lay.b_bytes as int))
        ==> #[trigger] pre.smem_tma_sync.get(addr) == Some((fm, ep)))
    &&& (forall|r: int| 128 <= r < ctx.n_threads() ==> (#[trigger] post.vclock[r])[r] >= pre.vclock[r][r])
    &&& post.barrier_phase_vclock.dom().contains((em, ep)) && post.barrier_phase_vclock[(em, ep)].len() == ctx.n_threads()
    &&& (forall|r: int| 0 <= r < ctx.n_threads() ==> (#[trigger] post.barrier_phase_vclock[(em, ep)][r]) >= pre.vclock[t][r]
        && (pre.barrier_phase_vclock.dom().contains((em, ep)) ==> post.barrier_phase_vclock[(em, ep)][r] >= pre.barrier_phase_vclock[(em, ep)][r]))
    &&& post.barrier_phase_tma.dom().contains((em, ep)) && tma_has_acquired(post.barrier_phase_tma[(em, ep)], fm, ep)
    &&& (forall|key: (int, nat)| key != (em, ep) ==> #[trigger] post.barrier_phase_vclock.get(key) == pre.barrier_phase_vclock.get(key)
        && post.barrier_phase_tma.get(key) == pre.barrier_phase_tma.get(key))
    &&& (forall|s2: nat| s2 < stgs ==> {
        let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
        let e2 = lay.empty_bar_addr(&ctx.l, ctx.place(), s2);
        post.barriers[f2] == pre.barriers[f2] && (s2 != si ==> post.barriers[e2] == pre.barriers[e2])
    })
    &&& match g.slots[si as int] {
        SlotPhase::Readable { epoch, arrived } => {
            let rem = wg_count_false(arrived);
            let arrived2 = arrived.update(ct, true);
            &&& epoch == ep && arrived.len() == lay.cons_threads() && !arrived[ct] && rem > 0
            &&& wg_count_false(arrived2) == (rem - 1) as nat
            &&& post.barriers[em].address == em && post.barriers[em].expected == lay.cons_threads() && post.barriers[em].debt == 0
            &&& (rem > 1 ==> g2.slots == g.slots.update(si as int, SlotPhase::Readable { epoch: ep, arrived: arrived2 })
                && post.barriers[em].generation == ep && post.barriers[em].pending == (rem - 1) as nat && post.barriers[em].observed)
            &&& (rem == 1 ==> g2.slots == g.slots.update(si as int, SlotPhase::Empty { epoch: ep + 1 })
                && post.barriers[em].generation == ep + 1 && post.barriers[em].pending == lay.cons_threads()
                && (forall|ct2: int| 0 <= ct2 < lay.cons_threads() ==> arrived2[ct2]))
        },
        _ => false,
    }
}

/// Isolated `wg_slot_one_ok` for the updated slot `si` on `MbarrierArrive(empty[si])`.
proof fn lemma_cons_arrive_slot_si_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    t: int,
)
    requires
        cons_arrive_slots_pre(ctx, plan, pre, post, g, g2, t),
    ensures
        wg_slot_one_ok(ctx, plan, post, g2, g.cons_iter[t - 128] % (plan.layout.stages as nat)),
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    lemma_slot_laps_step(k, stgs, si);
    lemma_fundamental_div_mod_converse((ep * stgs + si) as int, stgs as int, ep as int, si as int);
    lemma_wg_tiles_preserved(ctx, plan, ep * stgs + si, pre, post);
    reveal(wg_slots_inv);
    assert(post.barriers[fm] == pre.barriers[fm] && pre.barriers[fm].expected == 1);
    assert(post.threads[0] == pre.threads[0]);
    assert(128 + ct == t && wg_cons_done_k(pcs, g2, post, ct) == k + 1 && slot_laps_done(k + 1, stgs, si) == ep + 1);
    assert forall|a: int| (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies
        !#[trigger] post.smem_last_write.dom().contains(a) by { assert(!pre.smem_last_write.dom().contains(a)); }
    assert forall|a: int| (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies
        !#[trigger] post.smem_unpublished_generic.dom().contains(a) by { assert(!pre.smem_last_write.dom().contains(a)); }
    assert forall|ep2: nat|
        #![trigger post.barrier_phase_vclock.dom().contains((em, ep2))]
        #![trigger post.barrier_phase_vclock[(em, ep2)]]
        ep2 < pre.barriers[em].generation implies {
        &&& post.barrier_phase_vclock.dom().contains((em, ep2))
        &&& post.barrier_phase_vclock[(em, ep2)] == pre.barrier_phase_vclock[(em, ep2)]
        &&& post.barrier_phase_vclock[(em, ep2)].len() == ctx.n_threads()
    } by {
        assert((em, ep2) != (em, ep));
        assert(pre.barrier_phase_vclock.dom().contains((em, ep2)));
        assert(post.barrier_phase_vclock.get((em, ep2)) == pre.barrier_phase_vclock.get((em, ep2)));
    }
    assert forall|ep2: nat|
        #![trigger post.barrier_phase_tma.dom().contains((em, ep2))]
        #![trigger post.barrier_phase_tma[(em, ep2)]]
        ep2 < pre.barriers[em].generation implies {
        &&& post.barrier_phase_tma.dom().contains((em, ep2))
        &&& post.barrier_phase_tma[(em, ep2)] == pre.barrier_phase_tma[(em, ep2)]
        &&& tma_has_acquired(post.barrier_phase_tma[(em, ep2)], fm, ep2)
    } by {
        assert((em, ep2) != (em, ep));
        assert(pre.barrier_phase_tma.dom().contains((em, ep2)));
        assert(post.barrier_phase_vclock.get((em, ep2)) == pre.barrier_phase_vclock.get((em, ep2)));
        assert(post.barrier_phase_tma.get((em, ep2)) == pre.barrier_phase_tma.get((em, ep2)));
    }
    let (arrived, rem) = match g.slots[si as int] {
        SlotPhase::Readable { arrived, .. } => (arrived, wg_count_false(arrived)),
        _ => (Seq::empty(), 0nat),
    };
    let arrived2 = arrived.update(ct, true);
    assert forall|ct2: int| #![trigger wg_cons_done_k(pcs, g2, post, ct2)] 0 <= ct2 < lay.cons_threads() implies
        slot_laps_done(wg_cons_done_k(pcs, g2, post, ct2), stgs, si)
            == if arrived2[ct2] { ep + 1 } else { ep } by {
        assert(0 <= 128 + ct2 < pre.threads.len());
        if ct2 == ct {
            assert(128 + ct == t && wg_cons_done_k(pcs, g2, post, ct) == k + 1 && arrived2[ct]);
        } else {
            assert(wg_cons_done_k(pcs, g2, post, ct2) == wg_cons_done_k(pcs, g, pre, ct2));
            assert(slot_laps_done(wg_cons_done_k(pcs, g, pre, ct2), stgs, si) == if arrived[ct2] { ep + 1 } else { ep });
        }
    }
    assert forall|a: int, r: nat|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
            && #[trigger] post.smem_last_reads.dom().contains(a)
            && #[trigger] post.smem_last_reads[a].dom().contains(r) implies {
        &&& 128 <= (r as int) < ctx.n_threads()
        &&& (rem > 1 ==> if arrived2[(r as int) - 128] {
                post.barrier_phase_vclock.dom().contains((em, ep))
                    && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(em, ep)][r as int]
            } else {
                post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
            })
        &&& (rem == 1 ==> post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(em, ep)][r as int])
    } by {
        let cr = (r as int) - 128;
        assert(pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(r));
        assert(128 <= (r as int) < ctx.n_threads() && 0 <= cr < lay.cons_threads());
        if cr == ct {
            assert(pre.smem_last_reads[a][r] <= pre.vclock[t][t] && post.barrier_phase_vclock[(em, ep)][t] >= pre.vclock[t][t]);
        } else if arrived[cr] {
            assert(pre.barrier_phase_vclock.dom().contains((em, ep)));
            assert(pre.smem_last_reads[a][r] <= pre.barrier_phase_vclock[(em, ep)][r as int]);
            assert(post.barrier_phase_vclock[(em, ep)][r as int] >= pre.barrier_phase_vclock[(em, ep)][r as int]);
        } else {
            lemma_wg_count_false_two(arrived, ct, cr);
            assert(!arrived2[cr] && rem > 1);
            assert(pre.smem_last_reads[a][r] <= pre.vclock[r as int][r as int] && post.vclock[r as int][r as int] >= pre.vclock[r as int][r as int]);
        }
    }
    assert forall|a: int| (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
        && #[trigger] post.smem_tma_sync.dom().contains(a) implies
        post.smem_tma_sync[a].0 == fm && post.smem_tma_sync[a].1 < ep + 1 by {
        assert(pre.smem_tma_sync.get(a) == Some((fm, ep)));
    }
}

/// Isolated `wg_slots_inv` preservation for `MbarrierArrive(empty[si])`.
proof fn lemma_cons_arrive_slots_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    t: int,
)
    requires
        cons_arrive_slots_pre(ctx, plan, pre, post, g, g2, t),
    ensures
        wg_slots_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    assert(g.slots.len() == stgs) by { reveal(wg_slots_inv); }
    assert forall|s2: nat| #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), s2)] s2 < stgs implies
        wg_slot_one_ok(ctx, plan, post, g2, s2) by {
        let _ = lay.full_bar_addr(&ctx.l, ctx.place(), s2);
        if s2 != si {
            let e2 = lay.empty_bar_addr(&ctx.l, ctx.place(), s2);
            assert forall|ep2: nat| #[trigger] post.barrier_phase_vclock.get((e2, ep2)) == pre.barrier_phase_vclock.get((e2, ep2))
                && post.barrier_phase_tma.get((e2, ep2)) == pre.barrier_phase_tma.get((e2, ep2)) by {
                assert((e2, ep2) != (em, ep));
            }
            assert forall|ct2: int| 0 <= ct2 < lay.cons_threads() implies
                slot_laps_done(wg_cons_done_k(pcs, g2, post, ct2), stgs, s2)
                    == slot_laps_done(wg_cons_done_k(pcs, g, pre, ct2), stgs, s2) by {
                assert(0 <= 128 + ct2 < pre.threads.len());
                if ct2 == ct { lemma_slot_laps_step(k, stgs, s2); }
            }
            lemma_cons_slot_one_preserved(ctx, plan, pre, post, g, g2, s2);
        } else {
            lemma_cons_arrive_slot_si_ok(ctx, plan, pre, post, g, g2, t);
        }
    }
    lemma_cons_pending_loads_preserved(ctx, plan, pre, post, g, g2);
    lemma_wg_slots_inv_intro(ctx, plan, post, g2);
}

/// Consumer `MbarrierArrive(empty[si])` step at `cons_arr_empty_pc` preserves `wg_cta_inv`,
/// transitioning `Readable -> Readable(arrived[ct]=true)` or `Readable -> Empty{epoch+1}` on last arrival.
pub proof fn lemma_cons_arrive_empty_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        pre.threads[t].pc == plan.pcs.cons_arr_empty_pc as nat,
        cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_mbar_pc_info(ctx, plan);
    let a = lemma_cons_arrive_empty_args(ctx, plan, pre, g, t);
    let mctx = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    let canon = lemma_wg_mbar_arrive_model(mctx, pre, a);
    assert(post == canon);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g)
        && wg_slots_inv(ctx, plan, pre, g) && wg_prod_inv(ctx, plan, pre, g)
        && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(g.wg_reg_done.len() > 0 && g.slots.len() == stgs) by {
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    }
    let (arrived, rem) = match g.slots[si as int] {
        SlotPhase::Readable { arrived, .. } => (arrived, wg_count_false(arrived)),
        _ => (Seq::empty(), 0nat),
    };
    assert(arrived.len() == lay.cons_threads() && pre.barriers[em].address == em && pre.barriers[em].generation == ep
        && pre.barriers[em].pending == rem && pre.barriers[em].observed
        && pre.barriers[em].expected == lay.cons_threads() && pre.barriers[em].debt == 0
        && (forall|s2: nat, ep2: nat| s2 < stgs && ep2 < pre.barriers[lay.empty_bar_addr(&ctx.l, ctx.place(), s2)].generation
            ==> #[trigger] pre.barrier_phase_vclock.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), s2), ep2)))) by {
        reveal(wg_slots_inv);
        assert(pre.barriers[fm].expected == 1);
    }
    let arrived2 = arrived.update(ct, true);
    lemma_wg_count_false_flip(arrived, ct);
    let next_slot = if rem > 1 {
        SlotPhase::Readable { epoch: ep, arrived: arrived2 }
    } else {
        lemma_wg_count_false_zero(arrived2);
        SlotPhase::Empty { epoch: ep + 1 }
    };
    let g2 = WgGhost { slots: g.slots.update(si as int, next_slot), ..g };
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert forall|s2: nat| s2 < stgs implies {
        let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
        let e2 = lay.empty_bar_addr(&ctx.l, ctx.place(), s2);
        &&& post.barriers[f2] == pre.barriers[f2]
        &&& (s2 != si ==> post.barriers[e2] == pre.barriers[e2])
        &&& post.barriers[e2].generation >= pre.barriers[e2].generation
        &&& (!(g.slots[s2 as int] is Readable) ==> (pre.barriers[e2].observed ==> post.barriers[e2].observed))
        &&& (forall|ep2: nat| ep2 < pre.barriers[e2].generation ==> #[trigger] post.barrier_phase_vclock[(e2, ep2)] == pre.barrier_phase_vclock[(e2, ep2)])
    } by {
        let e2 = lay.empty_bar_addr(&ctx.l, ctx.place(), s2);
        if s2 != si { assert(!spans_overlap(em, 8, e2, 8)); }
        assert(!spans_overlap(em, 8, lay.full_bar_addr(&ctx.l, ctx.place(), s2), 8));
        assert forall|ep2: nat| ep2 < pre.barriers[e2].generation implies #[trigger] post.barrier_phase_vclock[(e2, ep2)] == pre.barrier_phase_vclock[(e2, ep2)] by {
            assert((e2, ep2) != (em, ep) && pre.barrier_phase_vclock.dom().contains((e2, ep2)));
            assert(post.barrier_phase_vclock.get((e2, ep2)) == pre.barrier_phase_vclock.get((e2, ep2)));
        }
    }
    match plan.epilogue {
        super::super::WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => {
            let eb = crate::tiled::pipeline::sym_val::region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            assert(!spans_overlap(eb, 8, em, 8));
        },
        _ => {},
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    assert(tma_has_acquired(pre.tma_acquired[t], fm, ep) && pre.barriers[fm].observed) by {
        reveal(wg_cons_inv);
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t);
        assert(pre.threads[128 + ct].pc == pcs.cons_arr_empty_pc as nat);
    }
    assert(pre.tma_acquired[t].dom().contains(fm) && pre.tma_acquired[t][fm] >= ep);
    assert(tma_has_acquired(post.barrier_phase_tma[(em, ep)], fm, ep));
    lemma_fundamental_div_mod(k as int, stgs as int);
    assert forall|addr: int| (sa <= addr < sa + (lay.a_bytes as int) || sb <= addr < sb + (lay.b_bytes as int)) implies
        #[trigger] pre.smem_tma_sync.get(addr) == Some((fm, ep)) by {
        assert(wg_tile_a_loaded(ctx, plan, k, pre) && wg_tile_b_loaded(ctx, plan, k, pre)) by {
            reveal(wg_slots_inv);
            assert(ep * stgs + si == k && pre.barriers[fm].expected == 1);
        }
        reveal(wg_tile_a_loaded);
        reveal(wg_tile_b_loaded);
        assert(pre.smem.dom().contains(addr));
    }
    if rem > 1 {
        assert(post.barriers[em].generation == ep && post.barriers[em].pending == (rem - 1) as nat && post.barriers[em].observed);
    } else {
        assert(post.barriers[em].generation == ep + 1 && post.barriers[em].pending == lay.cons_threads());
    }
    lemma_cons_arrive_slots_inv(ctx, plan, pre, post, g, g2, t);
    lemma_cons_arrive_cons_inv(ctx, plan, pre, post, g, g2, t);
    assert(wg_cta_inv(ctx, plan, post, g2)) by { reveal(wg_cta_inv); }
    g2
}

} // verus!
