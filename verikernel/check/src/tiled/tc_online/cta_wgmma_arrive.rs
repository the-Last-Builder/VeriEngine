//! Empty-barrier arrival and slot recycling.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_wgmma_arrive_frame::*;
pub use super::cta_wgmma_arrive_smem::*;
use super::cta_wgmma_clocks::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn hopper_arrival(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let fm = ctx.full_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let last_arr = pre.barriers[em].pending == 1;
    let new_slot = if last_arr {
        TcSlotPhase::Empty { ep: ep + 1 }
    } else {
        TcSlotPhase::Readable { ep, iter, arrived: arrived.update(t, true) }
    };
    &&& g2 == (TcCtaGhost { slots: g.slots.update(cs as int, new_slot), ..g })
    &&& g.slots[cs as int] == (TcSlotPhase::Readable { ep, iter, arrived })
    &&& !arrived[t] && arrived.len() == n
    &&& pre.barriers[em].observed && pre.barriers[em].generation == ep && pre.barriers[em].expected
        == n
    &&& pre.barriers[em].pending == arrived.filter(|b: bool| !b).len() && pre.barriers[em].debt == 0
    &&& arrived.update(t, true).filter(|b: bool| !b).len() + 1 == pre.barriers[em].pending
    &&& (last_arr ==> forall|u: int| 0 <= u < n && u != t ==> arrived[u])
    &&& tma_has_acquired(pre.tma_acquired[t], fm, ep)
    &&& {
        let b = pre.barriers[em];
        let key = (em, b.generation);
        let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
            pre.barrier_phase_vclock[key]
        } else {
            Seq::new(n, |_: int| 0nat)
        };
        let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
            pre.barrier_phase_tma[key]
        } else {
            Map::empty()
        };
        let next_b = if b.pending == 1 {
            phase::Phase {
                generation: b.generation + 1,
                pending: b.expected,
                debt: 0,
                observed: false,
                ..b
            }
        } else {
            phase::Phase { pending: (b.pending - 1) as nat, debt: 0, ..b }
        };
        post == (CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
            barriers: pre.barriers.insert(em, next_b),
            barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                key,
                vclock_max_two(prev_pvc, pre.vclock[t]),
            ),
            barrier_phase_tma: pre.barrier_phase_tma.insert(
                key,
                map_max_nat(prev_pacq, pre.tma_acquired[t]),
            ),
            vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
            wgmma_unfenced_r: mark_unfenced_r(
                pre.wgmma_unfenced_r,
                t,
                ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
            ),
            ..pre
        })
    }
}

pub proof fn lemma_arrival_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        hopper_arrival(ctx, pre, post, g, g2, t),
        hopper_phase_clocks(pre, ctx.n_threads()),
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_pending_rem);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    reveal(hopper_arrival);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let fm = ctx.full_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    assert(pre.barriers.dom().contains(em)) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
    }
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(cta_state_shapes(pre, n) && cta_state_shapes(post, n) && g.slots.len() == geo.stages)
        by {
        reveal(tc_inv_shapes);
    }
    assert(cs < geo.stages && g.slots[cs as int] is Readable);
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {}
    lemma_hopper_empty_separate(ctx, cs);
    touch(ctx.full_bar_addr(cs));
    assert forall|u: int, mb: int|
        0 <= u < n && barrier_visible_to(pre, u, mb) implies #[trigger] barrier_visible_to(
        post,
        u,
        mb,
    ) by {
        let o = pre.barrier_init_owner[mb] as int;
        assert(0 <= o < n && post.vclock[u][o] >= pre.vclock[u][o]);
    }
    assert(tc_inv_barriers(ctx, post, g2)) by {
        reveal(tc_inv_barriers);
        touch(pre.threads[0]);
        touch(post.threads[0]);
        touch(ctx.full_bar_addr(cs));
        assert(tma_has_acquired(post.barrier_phase_tma[(em, ep)], fm, ep));
        assert forall|u: int| 0 <= u < n implies post.vclock[0][u] >= pre.vclock[0][u] by {}
        assert forall|si: nat| si < geo.stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            let em = ctx.empty_bar_addr(si);
            match g2.slots[si as int] {
                TcSlotPhase::Filling { ep, .. } if ep > 0 => (forall|u: int|
                    0 <= u < n ==> post.vclock[0][u] >= post.barrier_phase_vclock[(
                        em,
                        (ep - 1) as nat,
                    )][u]) && tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat),
                _ => true,
            }
        } by {
            let fm = ctx.full_bar_addr(si);
            touch(g.slots[si as int]);
            touch(ctx.full_bar_addr(si));
            match g2.slots[si as int] {
                TcSlotPhase::Filling { ep, .. } if ep > 0 => {
                    assert(pre.tma_acquired[0].dom().contains(fm));
                },
                _ => {},
            }
        }
        assert(post.barrier_phase_vclock[(em, ep)].len() == n);
        assert(post.threads[0].pc > ctx.plan.pcs.bar0_pc as nat);
        assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < geo.stages implies {
            let f = ctx.full_bar_addr(si);
            let e = ctx.empty_bar_addr(si);
            &&& post.barriers.get(f) == pre.barriers.get(f)
            &&& (si != cs ==> post.barriers.get(e) == pre.barriers.get(e) && g2.slots[si as int]
                == g.slots[si as int])
            &&& (forall|epoch: nat| #[trigger]
                post.barrier_phase_tma[(f, epoch)] == pre.barrier_phase_tma[(f, epoch)]
                    && post.barrier_phase_vclock[(f, epoch)] == pre.barrier_phase_vclock[(
                    f,
                    epoch,
                )])
            &&& (si != cs ==> forall|epoch: nat| #[trigger]
                post.barrier_phase_tma[(e, epoch)] == pre.barrier_phase_tma[(e, epoch)]
                    && post.barrier_phase_vclock[(e, epoch)] == pre.barrier_phase_vclock[(
                    e,
                    epoch,
                )])
        } by {
            touch(ctx.full_bar_addr(si));
        }
        assert(g.q_phase is Ready) by {
            reveal(tc_inv_threads);
            reveal(tc_wgmma_local_inv);
            assert(tc_th_persist_ok(ctx, pre, g, t));
        }
        lemma_barrier_cursors(ctx, pre, post, g);
    }
}

proof fn lemma_stage_register_sets(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        regf32_seq_set(ctx.plan.lp.s_regs@) != regf32_seq_set(ctx.plan.regs.o_regs@),
{
    lemma_hopper_regs_disjoint(ctx);
    reveal(tc_regs_disjoint);
    let s = ctx.plan.lp.s_regs@;
    let o = ctx.plan.regs.o_regs@;
    lemma_regf32_seq_set_contains(s, 0);
    if regf32_seq_set(o).contains(s[0].id) {
        let oi = lemma_regf32_seq_set_in(o, s[0].id);
        assert(s[0].id != o[oi].id);
    }
}

proof fn lemma_pending_s1_slot(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, pi: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        0 <= pi < pre.pending_wgmmas.len(),
        pre.pending_wgmmas[pi].warpgroup < ctx.geo().n_wgs,
        pre.pending_wgmmas[pi].d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@),
    ensures
        ({
            let pw = pre.pending_wgmmas[pi];
            let u = 128 * pw.warpgroup as int;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[u].iter);
            let q0 = ctx.q_wg_smem_base(pw.warpgroup as int);
            let k0 = ctx.k_slot_addr(cs, 0);
            &&& ctx.plan.pcs.stage1_pc <= pre.threads[u].pc <= ctx.plan.lp.wgmma_wait_s1_pc
            &&& (match g.slots[cs as int] {
                TcSlotPhase::Readable { arrived, .. } => !arrived[u],
                _ => false,
            })
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (q0 <= r && r + 16 <= q0 + ctx.geo().q_wg_bytes as int)
                    || (k0 <= r && r + 16 <= k0 + ctx.geo().kv_tile_bytes as int))
        }),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_hopper_global_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_stage_register_sets(ctx);
    let pw = pre.pending_wgmmas[pi];
    let wg = pw.warpgroup as int;
    let wgp = wg_pending(pre.pending_wgmmas, pw.warpgroup);
    lemma_filter_elem_in(pre.pending_wgmmas, pw.warpgroup, pi);
    let k = choose|k: int| 0 <= k < wgp.len() && wgp[k] == pw;
    let u = 128 * wg;
    let pc = pre.threads[u].pc;
    let iter = g.th[u].iter;
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    let ns = (4 * ctx.geo().d_halves) as nat;
    let sub = tc_wg_sub_epoch(ctx, pc);
    assert(tc_hopper_wg_ok(ctx, pre, g, wg)) by {
        reveal(tc_wgmma_local_inv);
    }
    assert(ctx.plan.pcs.loop_hdr_pc <= pc < ctx.plan.pcs.loop_exit_pc);
    assert(iter * wgc == wgc * iter) by (nonlinear_arith);
    lemma_mod_multiples_vanish(iter as int, sub as int, wgc as int);
    if sub == wgc {
        lemma_mod_multiples_basic(iter as int + 1, wgc as int);
        assert((iter + 1) * wgc == iter * wgc + wgc) by (nonlinear_arith);
        assert(tc_wg_epoch_of(ctx, iter, pc) % wgc == 0);
    }
    assert(sub < wgc);
    lemma_small_mod(sub, wgc);
    assert(tc_wg_epoch_of(ctx, iter, pc) % wgc == sub);
    touch(wgp[k]);
    assert(2 <= sub <= ns + 2);
    assert(ctx.plan.pcs.stage1_pc <= pc <= ctx.plan.lp.wgmma_wait_s1_pc);
    assert(tc_th_loop_ok(ctx, pre, g, u)) by {
        reveal(tc_inv_threads);
    }
}

pub proof fn lemma_arrival_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        hopper_arrival(ctx, pre, post, g, g2, t),
        hopper_phase_clocks(pre, ctx.n_threads()),
    ensures
        tc_inv_pending(ctx, post, g2),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    reveal(hopper_arrival);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let last_arr = pre.barriers[em].pending == 1;
    touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    assert(pre.barriers.dom().contains(em)) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
    }
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(cta_state_shapes(pre, n) && cta_state_shapes(post, n) && g.slots.len() == geo.stages)
        by {
        reveal(tc_inv_shapes);
    }
    assert(cs < geo.stages && g.slots[cs as int] is Readable);
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {}
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert(g.q_phase is Ready) by {
            reveal(tc_inv_threads);
            reveal(tc_wgmma_local_inv);
            assert(tc_th_persist_ok(ctx, pre, g, t));
        }
        assert(pre.pending_stores.len() == 0) by {
            if pre.pending_stores.len() > 0 {
                touch(pre.pending_stores[0]);
            }
        }
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            let pw = post.pending_wgmmas[pi];
            assert(tc_pending_wgmma_ok(ctx, g, pw));
            if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
                let q_wg = ctx.q_wg_smem_base(pw.warpgroup as int);
                let witness = if last_arr {
                    lemma_pending_s1_slot(ctx, pre, g, pi);
                    let u = 128 * pw.warpgroup as int;
                    let cs2 = tc_c_slot(geo.stages as nat, g.th[u].iter);
                    assert(u != t && arrived[u]);
                    assert(cs2 != cs && g2.slots[cs2 as int] is Readable);
                    cs2
                } else {
                    choose|x: nat|
                        x < geo.stages && g.slots[x as int] is Readable && (forall|r: int|
                         #[trigger]
                            pw.smem_rows.contains(r) ==> (q_wg <= r && r + 16 <= q_wg + (
                            geo.q_wg_bytes as int)) || (ctx.k_slot_addr(x, 0) <= r && r + 16
                                <= ctx.k_slot_addr(x, 0) + (geo.kv_tile_bytes as int)))
                };
                assert(g2.slots[witness as int] is Readable);
                assert(exists|x: nat|
                    x < geo.stages && g2.slots[x as int] is Readable && (forall|r: int| #[trigger]
                        pw.smem_rows.contains(r) ==> (q_wg <= r && r + 16 <= q_wg + (
                        geo.q_wg_bytes as int)) || (ctx.k_slot_addr(x, 0) <= r && r + 16
                            <= ctx.k_slot_addr(x, 0) + (geo.kv_tile_bytes as int)))) by {
                    touch(g2.slots[witness as int]);
                    touch(ctx.k_slot_addr(witness, 0));
                }
            }
        }
    }
}

} // verus!
