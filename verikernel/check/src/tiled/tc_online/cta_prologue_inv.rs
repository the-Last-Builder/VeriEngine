//! Scratch registers, phase progress and preservation across leader initialization steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_bar::*;
pub use super::cta_prologue_smem::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Closed-form count of Q `TmaLoadG2S` tiles issued at offset `off = pc0 - (load_if_pc + 1)`.
pub open spec fn tc_q_load_issued_at(geo: TcGeo, off: int) -> nat {
    let p1 = if geo.d_halves == 1 {
        1int
    } else {
        3int
    };
    if off <= 0 {
        0nat
    } else if geo.d_halves == 1 {
        if geo.n_wgs == 1 || off <= p1 + 2 {
            1nat
        } else {
            2nat
        }
    } else if off <= 2 {
        1nat
    } else if geo.n_wgs == 1 || off <= p1 + 2 {
        2nat
    } else if off <= p1 + 4 {
        3nat
    } else {
        4nat
    }
}

/// Instruction count before the arrival, including the address calculations.
pub(super) open spec fn tc_q_arrival_offset(geo: TcGeo) -> int {
    let first = if geo.d_halves == 1 {
        1int
    } else {
        3int
    };
    let second = if geo.n_wgs == 1 {
        0int
    } else if geo.d_halves == 1 {
        3int
    } else {
        5int
    };
    first + second
}

/// Each warpgroup issues one tile per half before the transaction arrival.
pub(super) proof fn lemma_q_arrival_count(geo: TcGeo)
    requires
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.d_halves == 1 || geo.d_halves == 2,
    ensures
        tc_q_load_issued_at(geo, tc_q_arrival_offset(geo)) == geo.n_wgs * geo.d_halves,
{
    if geo.n_wgs == 1 {
        assert(geo.n_wgs * geo.d_halves == geo.d_halves);
    } else {
        assert(geo.n_wgs * geo.d_halves == 2 * geo.d_halves);
    }
}

/// Closed-form count of KV `TmaLoadG2S` tiles issued inside `kv_pref_slot_valid(s)` at `pc0`.
pub open spec fn tc_kv_pref_issued_at(geo: TcGeo, s: int, spc: int, pc0: int) -> nat {
    let p_k = if s == 0 {
        spc + 7
    } else {
        spc + 8
    };
    let p_a = p_k + 3;
    if pc0 <= p_k + 1 {
        0nat
    } else if pc0 == p_k + 2 {
        1nat
    } else if geo.d_halves == 1 || pc0 <= p_a + 1 {
        2nat
    } else if pc0 <= p_a + 3 {
        3nat
    } else {
        4nat
    }
}

/// Opaque prologue leader scratch & phase-progress invariant (`pc0 < loop_hdr_pc`).
#[verifier::opaque]
pub open spec fn tc_prologue_scratch_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let pm = &ctx.pm;
    let geo = ctx.geo();
    let th0 = st.threads[0];
    let pc0 = th0.pc as int;
    let p_ring = pm.init_if_pc as int + 2;
    let p0 = pm.load_if_pc as int + 1;
    let q_end = pm.q_load_end_pc as int;
    let pref = (geo.stages as int) - 1;
    &&& (g.th[0].iter == 0 && pc0 < pm.loop_hdr_pc as int ==> !g.vt.ready)
    &&& (g.th[0].iter == 0 && pc0 <= pm.init_if_pc as int + 1 ==> g.q_phase is Uninit && (forall|
        si: nat,
    |
        si < geo.stages ==> g.slots[si as int] is Uninit))
    &&& (g.th[0].iter == 0 && pc0 == p_ring ==> g.q_phase is Init && (forall|si: nat|
        si < geo.stages ==> g.slots[si as int] is Uninit))
    &&& (g.th[0].iter == 0 && pc0 == p_ring + 1 ==> g.q_phase is Init && g.slots[0] is HalfInit && (
    forall|si: nat| 1 <= si < geo.stages ==> g.slots[si as int] is Uninit))
    &&& (g.th[0].iter == 0 && p_ring + 2 <= pc0 < pm.bar0_pc as int - 1 ==> {
        let off = pc0 - (p_ring + 2);
        let cur_s = 1 + off / 4;
        let rem = off % 4;
        &&& g.q_phase is Init
        &&& (forall|si: nat|
            si < geo.stages ==> {
                if (si as int) < cur_s {
                    g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })
                } else if (si as int) == cur_s && rem >= 2 {
                    g.slots[si as int] is HalfInit
                } else {
                    g.slots[si as int] is Uninit
                }
            })
        &&& (cur_s < geo.stages as int && rem == 1 ==> spec_current_r(th0, pm.init_addr_r) == Ok(
            ctx.full_bar_addr(cur_s as nat),
        ))
        &&& (cur_s < geo.stages as int && rem == 3 ==> spec_current_r(th0, pm.init_addr_r) == Ok(
            ctx.empty_bar_addr(cur_s as nat),
        ))
    })
    &&& (g.th[0].iter == 0 && pm.bar0_pc as int - 1 <= pc0 <= pm.bar0_pc as int ==> {
        &&& barrier_visible_to(st, 0, ctx.q_bar_addr())
        &&& (forall|si: nat|
            si < geo.stages ==> barrier_visible_to(st, 0, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(st, 0, ctx.empty_bar_addr(si)))
    })
    &&& (g.th[0].iter == 0 && pm.bar0_pc as int - 1 <= pc0 <= p0 ==> g.q_phase is Init)
    &&& (g.th[0].iter == 0 && pm.bar0_pc as int - 1 <= pc0 <= q_end ==> forall|si: nat|
        si < geo.stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }))
    &&& (g.th[0].iter == 0 && p0 < pc0 < q_end ==> g.q_phase == (TcQPhase::Filling {
        issued: tc_q_load_issued_at(geo, pc0 - p0),
        expect_done: false,
    }))
    &&& (g.th[0].iter == 0 && q_end <= pc0 < pm.loop_hdr_pc as int ==> (g.q_phase == (
    TcQPhase::Filling { issued: (geo.n_wgs * geo.d_halves) as nat, expect_done: true })
        || g.q_phase is Ready))
    &&& (g.th[0].iter == 0 && q_end < pc0 < pm.q_wait_pc as int ==> spec_current_r(
        th0,
        pm.kv_ring_p_r,
    ) == Ok(ctx.arena_base() + (geo.kv_ring_off as int)))
    &&& (g.th[0].iter == 0 && p0 <= pc0 <= q_end ==> {
        let p1 = p0 + (if geo.d_halves == 1 {
            1int
        } else {
            3int
        });
        &&& (geo.d_halves == 2 && pc0 == p0 + 2 ==> spec_current_r(th0, pm.q_dst_r) == Ok(
            ctx.q_tile_addr(0, 1),
        ))
        &&& (geo.n_wgs == 2 && pc0 > p1 ==> spec_current_r(th0, pm.q_row_r) == Ok(
            ctx.q_cta_row0() + 64,
        ))
        &&& (geo.n_wgs == 2 && pc0 == p1 + 2 ==> spec_current_r(th0, pm.q_dst_r) == Ok(
            ctx.q_tile_addr(1, 0),
        ))
        &&& (geo.n_wgs == 2 && geo.d_halves == 2 && pc0 == p1 + 4 ==> spec_current_r(
            th0,
            pm.q_dst_r,
        ) == Ok(ctx.q_tile_addr(1, 1)))
    })
    &&& (g.th[0].iter == 0 && pm.bar0_pc as int - 1 <= pc0 < pm.loop_hdr_pc as int ==> g.slots[pref]
        == (TcSlotPhase::Empty { ep: 0 }))
    &&& (g.th[0].iter == 0 && q_end < pc0 < pm.loop_hdr_pc as int ==> forall|s: int|
        0 <= s < pref ==> {
            let spc = (#[trigger] pm.kv_pref_pcs@[s]) as int;
            let epc = pm.kv_pref_ends@[s] as int;
            let p_k = if s == 0 {
                spc + 7
            } else {
                spc + 8
            };
            let p_a = p_k + 3;
            &&& (pc0 <= p_k + 1 ==> g.slots[s] == (TcSlotPhase::Empty { ep: 0 }))
            &&& (p_k + 1 < pc0 < epc ==> g.slots[s] == (TcSlotPhase::Filling {
                ep: 0,
                iter: s as nat,
                issued: tc_kv_pref_issued_at(geo, s, spc, pc0),
                expect_done: false,
            }))
            &&& (pc0 >= epc ==> if (s as nat) < ctx.num_iters() {
                g.slots[s] == (TcSlotPhase::Filling {
                    ep: 0,
                    iter: s as nat,
                    issued: (2 * geo.d_halves) as nat,
                    expect_done: true,
                }) || (g.slots[s] is Readable && g.slots[s]->Readable_ep == 0
                    && g.slots[s]->Readable_iter == s as nat)
            } else {
                g.slots[s] == (TcSlotPhase::Empty { ep: 0 })
            })
            &&& (spc < pc0 < epc ==> {
                &&& spec_current_r(th0, pm.pref_j_r) == Ok(s * (geo.bc as int))
                &&& (pc0 == spc + 2 ==> spec_current_p(th0, pm.top_p) == Ok(
                    s * (geo.bc as int) < ctx.kv_limit(),
                ))
                &&& (pc0 >= spc + 3 ==> s * (geo.bc as int) < ctx.kv_limit())
                &&& (pc0 == spc + 4 ==> spec_current_r(th0, pm.pref_s_r) == Ok(s))
                &&& (pc0 == spc + 5 || pc0 == spc + 6 ==> spec_current_r(th0, pm.pref_f_r) == Ok(
                    s * 8,
                ))
                &&& (pc0 >= spc + 7 ==> spec_current_r(th0, pm.pref_f_r) == Ok(
                    ctx.full_bar_addr(s as nat),
                ))
                &&& (s > 0 && pc0 >= spc + 8 ==> spec_current_r(th0, pm.pref_k_r) == Ok(
                    ctx.k_slot_addr(s as nat, 0),
                ))
                &&& (pc0 > p_k ==> spec_current_r(th0, pm.pref_v_r) == Ok(
                    ctx.v_slot_addr(s as nat, 0),
                ))
                &&& (geo.d_halves == 2 && pc0 == p_a + 1 ==> spec_current_r(th0, pm.pref_h1_r)
                    == Ok(ctx.k_slot_addr(s as nat, 1)))
                &&& (geo.d_halves == 2 && pc0 == p_a + 3 ==> spec_current_r(th0, pm.pref_h1_r)
                    == Ok(ctx.v_slot_addr(s as nat, 1)))
            })
        })
}

/// `tc_prologue_scratch_inv` holds on `cta_initial`.
pub proof fn lemma_prologue_scratch_init(ctx: TcCtaCtx, g0: TcCtaGhost)
    requires
        ctx.wf(),
        g0.th.len() == ctx.n_threads() && g0.slots.len() == ctx.geo().stages as nat,
        ctx.n_threads() > 0 && g0.th[0].iter == 0 && !g0.vt.ready,
        g0.q_phase is Uninit,
        forall|si: nat| si < ctx.geo().stages ==> g0.slots[si as int] is Uninit,
    ensures
        tc_prologue_scratch_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    lemma_prologue_pc_order(ctx);
    reveal(tc_prologue_scratch_inv);
}

/// The effect of one leader instruction on the slot phases and address register.
pub open spec fn tc_init_leader_progress(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
) -> bool {
    let pc = pre.threads[0].pc as int;
    let p_ring = ctx.pm.init_if_pc as int + 2;
    let off = pc - (p_ring + 2);
    let s = 1 + off / 4;
    let rem = off % 4;
    &&& (pc == ctx.pm.init_if_pc as int + 1 ==> g2.q_phase is Init && g2.slots == g.slots)
    &&& (pc == p_ring ==> g2.q_phase is Init && g2.slots == g.slots.update(
        0,
        TcSlotPhase::HalfInit,
    ))
    &&& (pc == p_ring + 1 ==> g2.q_phase is Init && g2.slots == g.slots.update(
        0,
        TcSlotPhase::Empty { ep: 0 },
    ))
    &&& (pc == ctx.pm.bar0_pc as int - 2 ==> g2.q_phase is Init && g2.slots == g.slots
        && super::cta_prologue_bar0::tc_ring_bars_visible(ctx, post, 0))
    &&& (p_ring + 2 <= pc < ctx.pm.bar0_pc as int - 2 ==> g2.q_phase is Init && (rem == 0
        ==> g2.slots == g.slots && spec_current_r(post.threads[0], ctx.pm.init_addr_r) == Ok(
        ctx.full_bar_addr(s as nat),
    )) && (rem == 1 ==> g2.slots == g.slots.update(s, TcSlotPhase::HalfInit)) && (rem == 2
        ==> g2.slots == g.slots && spec_current_r(post.threads[0], ctx.pm.init_addr_r) == Ok(
        ctx.empty_bar_addr(s as nat),
    )) && (rem == 3 ==> g2.slots == g.slots.update(s, TcSlotPhase::Empty { ep: 0 })))
}

/// Single-reveal `tc_prologue_scratch_inv` preservation for any leader init step `init_if_pc + 1 .. bar0_pc - 1`.
pub proof fn lemma_init_leader_scratch_post(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_prologue_scratch_inv(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
            && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.th[0].iter == 0,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat
            && g2.vt == g.vt,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
        post.threads[0].pc == pre.threads[0].pc + 1,
        ctx.pm.init_if_pc as int + 5 + 4 * ((ctx.geo().stages as int) - 1) == ctx.pm.bar0_pc as int
            - 1,
        tc_init_leader_progress(ctx, pre, post, g, g2),
    ensures
        tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_prologue_scratch_inv);
}

/// Isolated pre-state facts for leader init steps `init_if_pc + 1 .. bar0_pc - 1`.
pub(super) proof fn lemma_init_leader_pre_facts(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
    ensures
        cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.th[0].iter
            == 0,
        g.slots.len() == ctx.geo().stages as nat && !g.vt.ready && pre.pending_wgmmas.len() == 0,
        spec_state_well_formed(pre.threads[0]) && spec_state_reg_counts_match(
            pre.threads[0],
            &ctx.p,
        ),
        spec_current_r(pre.threads[0], ctx.plan.regs.full_base) == Ok(ctx.full_bar_addr(0)),
        spec_current_r(pre.threads[0], ctx.plan.regs.empty_base) == Ok(ctx.empty_bar_addr(0)),
        ({
            let pc = pre.threads[0].pc as int;
            let p_ring = ctx.pm.init_if_pc as int + 2;
            let off = pc - (p_ring + 2);
            let s = 1 + off / 4;
            let rem = off % 4;
            &&& (pc == ctx.pm.init_if_pc as int + 1 ==> g.q_phase is Uninit && (forall|si: nat|
                si < ctx.geo().stages ==> g.slots[si as int] is Uninit))
            &&& (pc == p_ring ==> g.q_phase is Init && (forall|si: nat|
                si < ctx.geo().stages ==> g.slots[si as int] is Uninit))
            &&& (pc == p_ring + 1 ==> g.q_phase is Init && g.slots[0] is HalfInit && (forall|
                si: nat,
            |
                1 <= si < ctx.geo().stages ==> g.slots[si as int] is Uninit))
            &&& (pc == ctx.pm.bar0_pc as int - 2 ==> g.q_phase is Init && (forall|si: nat|
                si < ctx.geo().stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })))
            &&& (p_ring + 2 <= pc < ctx.pm.bar0_pc as int - 2 ==> g.q_phase is Init && (rem == 1
                ==> spec_current_r(pre.threads[0], ctx.pm.init_addr_r) == Ok(
                ctx.full_bar_addr(s as nat),
            ) && g.slots[s] is Uninit) && (rem == 3 ==> spec_current_r(
                pre.threads[0],
                ctx.pm.init_addr_r,
            ) == Ok(ctx.empty_bar_addr(s as nat)) && g.slots[s] is HalfInit) && (forall|si: nat|
                si < ctx.geo().stages ==> g.slots[si as int] is Uninit
                    || g.slots[si as int] is HalfInit || g.slots[si as int] == (TcSlotPhase::Empty {
                    ep: 0,
                })))
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    lemma_init_thread_read(ctx, pre, g, 0);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.slots.len() == ctx.geo().stages as nat
        && spec_state_well_formed(pre.threads[0]) && spec_state_reg_counts_match(
        pre.threads[0],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
    }
    reveal(tc_prologue_scratch_inv);
    assert(pre.pending_wgmmas.len() == 0) by {
        reveal(tc_inv_pending);
        if pre.pending_wgmmas.len() > 0 {
            let _ = pre.pending_wgmmas[0];
        }
    }
}

/// Reassemble the CTA and scratch invariants after a leader instruction.
pub(super) proof fn lemma_init_leader_finish(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        tc_inv_barriers(ctx, post, g2),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
            && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.th[0].iter == 0,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
        post.threads[0].pc == pre.threads[0].pc + 1,
        ctx.pm.init_if_pc as int + 5 + 4 * ((ctx.geo().stages as int) - 1) == ctx.pm.bar0_pc as int
            - 1,
        forall|u: int|
            1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u] && post.ideal_regs[u]
                == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u] && post.vclock[u]
                == pre.vclock[u],
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u]).len() == ctx.n_threads() && (
            forall|k: int| 0 <= k < ctx.n_threads() ==> post.vclock[u][k] >= pre.vclock[u][k]),
        post.tma_acquired == pre.tma_acquired,
        post.wg_reg_cap == pre.wg_reg_cap,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.next_bulk_group == pre.next_bulk_group && post.pending_wgmmas
            == pre.pending_wgmmas,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            && post.bar_epoch == pre.bar_epoch,
        post.ideal_regs[0] == pre.ideal_regs[0] && post.threads[0].mem == pre.threads[0].mem,
        post.threads[0].rd == pre.threads[0].rd && post.threads[0].p == pre.threads[0].p
            && post.threads[0].f == pre.threads[0].f,
        post.threads[0].r.len() == pre.threads[0].r.len() && spec_state_well_formed(post.threads[0])
            && spec_state_reg_counts_match(post.threads[0], &ctx.p),
        forall|id: u32|
            persist_r_ids(&ctx.plan.regs).contains(id) && (id as int) < pre.threads[0].r.len()
                ==> post.threads[0].r[id as int] == pre.threads[0].r[id as int],
        g2.vt == g.vt && !g.vt.ready && g2.epi == g.epi && g2.row_scores == g.row_scores,
        (g.q_phase is Uninit || g.q_phase is Init) && g2.q_phase is Init,
        forall|si: nat|
            si < ctx.geo().stages ==> (g.slots[si as int] is Uninit
                || g.slots[si as int] is HalfInit || g.slots[si as int] == (TcSlotPhase::Empty {
                ep: 0,
            })) && (g2.slots[si as int] is Uninit || g2.slots[si as int] is HalfInit
                || g2.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })),
        tc_init_leader_progress(ctx, pre, post, g, g2),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_bar_addrs_disjoint(ctx);
    assert(pre.threads[0].r.len() == ctx.p.reg_r_count as nat && tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
    }
    assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies !spans_overlap(
        ctx.arena_base(),
        ctx.geo().arena_bytes as nat,
        mb,
        8,
    ) by {
        reveal(tc_inv_barriers);
        if mb != ctx.q_bar_addr() {
            let si = choose|si: nat|
                si < ctx.geo().stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(
                    si,
                ));
            assert(!spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                ctx.full_bar_addr(si),
                8,
            ) && !spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                ctx.empty_bar_addr(si),
                8,
            ));
        }
    }
    lemma_init_leader_smem_pending(ctx, pre, post, g, g2);
    lemma_init_threads_preserve(ctx, pre, post, g, g2, 0);
    lemma_init_leader_scratch_post(ctx, pre, post, g, g2);
}

} // verus!
